const std = @import("std");
const abi = @import("abi");
const build_options = @import("build_options");
const ace_music = @import("../model/ace_music/mod.zig");
const util_mod = @import("util");
const cli_args = @import("args.zig");
const hal = @import("../hal/hal.zig");
const vcn = @import("../hal/vcn.zig");
const gguf = @import("../loader/gguf.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const model_config = @import("../loader/model_config.zig");
const moe_adaptive_skip = @import("../model/moe_adaptive_skip.zig");
const tokenizer = @import("../loader/tokenizer.zig");
const kv_conv_pager = @import("../model/inkling2/kv_conv_pager.zig");
const kv_o1_mod = @import("../mem/kv_o1.zig");
const expert_pager = @import("../mem/expert_pager.zig");
const nvme_pager = @import("../mem/nvme_pager.zig");
const inkling2_expert_pager = @import("../model/inkling2/expert_pager.zig");
const inkling2_fitq2_loader = @import("../model/inkling2/fitq2_loader.zig");
const inkling2_hi2_v7_pack = @import("../model/inkling2/hi2_v7_pack.zig");
const cfg = @import("../model/inkling2/config.zig").Inkling2Config;
const prefill = @import("../model/inkling2/prefill.zig");
const batched_decode = @import("../model/inkling2/batched_decode.zig");
const dspark = @import("../model/inkling2/dspark.zig");
const vision = @import("../model/inkling2/vision.zig");
const lfm3_engine = @import("../model/lfm3/engine.zig");
const lfm3_runner = @import("../model/lfm3/runner.zig");
const lfm3_cfg = @import("../model/lfm3/config.zig");
const lfm3_loader = @import("../model/lfm3/loader.zig");
const spotlight_head_mod = @import("../model/spotlight_head.zig");
const mistral5_engine = @import("../model/mistral5/engine.zig");
const mistral5_weights = @import("../model/mistral5/weights.zig");
const glimmer_cfg = @import("../model/glimmer/config.zig");
const glimmer_types = @import("../model/glimmer/types.zig");
const glimmer_weights = @import("../model/glimmer/weights.zig");
const glimmer_engine = @import("../model/glimmer/engine.zig");
const hy41_engine = @import("../model/hy41/engine.zig");
const expert_profile_mod = @import("../sched/expert_profile.zig");
const tune_experts_mod = @import("tune_experts.zig");
const hy41_runner = @import("../model/hy41/runner.zig");
const ds41_cfg = @import("../model/deepseek41/config.zig");
const ds41_engine = @import("../model/deepseek41/engine.zig");
const ds41_fitq2_experts = @import("../model/deepseek41/fitq2_experts.zig");
const ds41_mtp = @import("../model/deepseek41/mtp.zig");
const ds41_weights = @import("../model/deepseek41/weights.zig");
const ds41_runner = @import("../model/deepseek41/runner.zig");
const ds41_kvstream = @import("../model/deepseek41/mla_kvstream.zig");
const modernbert_engine = @import("../model/modernbert/engine.zig");
const df_weights = @import("../loader/dflash2_weights.zig");
const qwen4_runner = @import("../model/qwen4/runner.zig");
const qwen4_pd_local = @import("../model/qwen4/pd_local.zig");
const local_sdma = @import("../pd/local_sdma.zig");
const pd_transport = @import("../pd/transport.zig");
const qwen4_types = @import("../model/qwen4/types.zig");
const glp_runtime = @import("../model/glp_runtime.zig");
const qwen4_e2e_test = @import("../model/qwen4/e2e_test.zig");
const backend_mod = @import("../model/backend.zig");
const spec = @import("../spec/spec.zig");
const io_uring_http = @import("../server/io_uring_http.zig");
const continuous_batch = @import("../model/inkling2/engine.zig");
const inkling2_engine_bench = @import("../model/inkling2/engine_bench.zig");
const ebpf_monitor = @import("../sched/ebpf_monitor.zig");
const chunk_policy = @import("../sched/chunk_policy.zig");
const pp_plan = @import("../sched/pp_plan.zig");
const pp_coord = @import("../sched/pp_coord.zig");
const telemetry = @import("../gpu/telemetry.zig");
const arch_spec = @import("../gpu/arch_spec.zig");
const live_autotune = @import("../gpu/live_autotune.zig");
const tp_policy = @import("../sched/tp_policy.zig");

comptime {
    if (telemetry.MAX_GPUS != abi.HIX2_TP_MAX_WORLD) {
        @compileError("telemetry.MAX_GPUS must match abi.HIX2_TP_MAX_WORLD");
    }
}

pub fn readDrmVramUsedBytes(io: std.Io, allocator: std.mem.Allocator, drm_render_minor: u32) ?u64 {
    var path_buf: [128]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "/sys/class/drm/renderD{d}/device/mem_info_vram_used", .{drm_render_minor}) catch return null;
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64)) catch return null;
    defer allocator.free(data);
    const trimmed = std.mem.trim(u8, data, " \t\r\n");
    return std.fmt.parseInt(u64, trimmed, 10) catch null;
}

pub fn waitForVramDrain(
    io: std.Io,
    allocator: std.mem.Allocator,
    drm_render_minor: u32,
    vram_total: u64,
    needed_bytes: u64,
    reserve_bytes: u64,
) ?u64 {
    var used = readDrmVramUsedBytes(io, allocator, drm_render_minor) orelse return null;
    var attempts: usize = 0;
    while ((vram_total -| used) < (needed_bytes +| reserve_bytes) and attempts < 40) : (attempts += 1) {
        util_mod.common.nanosleepNs(50 * 1000 * 1000);
        used = readDrmVramUsedBytes(io, allocator, drm_render_minor) orelse continue;
    }
    return used;
}

pub fn parseIpv4Host(host: []const u8) ![4]u8 {
    var ip_bytes = [4]u8{ 0, 0, 0, 0 };
    var it_ip = std.mem.splitScalar(u8, host, '.');
    var oct: usize = 0;
    while (it_ip.next()) |seg| : (oct += 1) {
        if (oct >= 4 or seg.len == 0) return error.InvalidServeHost;
        ip_bytes[oct] = std.fmt.parseInt(u8, seg, 10) catch return error.InvalidServeHost;
    }
    if (oct != 4) return error.InvalidServeHost;
    return ip_bytes;
}

pub const ServingSizingInput = struct {
    has_pack: bool,
    pack_payload_bytes: u64 = 0,
    pack_hi2_bytes: u64 = 0,
    pack_dense_i8_bytes: u64 = 0,
    pack_has_dspark: bool = false,
    pack_is_single_copy: bool = false,
    tp_world: u32 = 1,
    rank0_vram_bytes: u64 = 0,
    gpu_mem_utilization: f64 = 0.94,
    kv_mode: kv_conv_pager.KvCacheMode = .int8_per32,
    speculator_mode: continuous_batch.SpeculatorMode = .auto,
    max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS,
    vision_max_cells: ?usize = null,
    explicit_max_seq_len: ?usize = null,
    explicit_kv_blocks: ?usize = null,
    moe_offload_vram_mb: usize = 0,
    extra_prefill_scratch_bytes: u64 = 0,
    model_cfg: model_config.ModelConfig = .{},
    weights_per_rank_override: ?u64 = null,
    dspark_max_reqs: ?usize = null,
    avail_budget_override: ?u64 = null,
};

pub const ServingSizingResult = struct {
    max_seq_len: usize,
    blocks_per_visit: usize,
};

pub fn resolveServingSeqAndKvBlocks(in: ServingSizingInput) ServingSizingResult {
    const fallback_vram: u64 = 32 * @as(u64, 1024 * 1024 * 1024);
    const vram_bytes: u64 = if (in.rank0_vram_bytes > 0) in.rank0_vram_bytes else fallback_vram;
    const util = std.math.clamp(in.gpu_mem_utilization, 0.10, 0.98);
    const budget_bytes: u64 = in.avail_budget_override orelse @as(u64, @intFromFloat(@as(f64, @floatFromInt(vram_bytes)) * util));

    const w: u64 = @max(@as(u64, 1), in.tp_world);
    const mc = in.model_cfg;
    const nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.num_key_value_heads) / @as(usize, @intCast(w)));
    const full_visits: usize = @max(@as(usize, 1), @as(usize, mc.fullAttnVisits()));
    const full_blk_bytes_total: u64 = @intCast(full_visits * kv_conv_pager.bytesPerBlock(in.kv_mode, nkv_local, mc.head_dim, kv_conv_pager.BLOCK_SIZE));

    if (!in.has_pack) {
        const seq_len = in.explicit_max_seq_len orelse 4096;
        const default_blks = @max(@as(usize, 512), (seq_len + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16);
        return .{
            .max_seq_len = seq_len,
            .blocks_per_visit = in.explicit_kv_blocks orelse default_blks,
        };
    }

    const effective_pack: u64 = if (in.moe_offload_vram_mb > 0)
        (in.pack_payload_bytes -| in.pack_hi2_bytes)
    else blk: {
        const saved_hi2: u64 = if (!in.pack_is_single_copy)
            (if (in.pack_hi2_bytes > 0) (in.pack_hi2_bytes * 46) / 100 else (in.pack_payload_bytes * 38) / 100)
        else
            0;
        break :blk in.pack_payload_bytes -| saved_hi2;
    };
    const pack_per_rank: u64 = (effective_pack + w - 1) / w;
    const moe_pool_vram: u64 = if (in.moe_offload_vram_mb > 0) @as(u64, in.moe_offload_vram_mb) * 1024 * 1024 else 0;
    const dense_i8_est: u64 = if (in.pack_dense_i8_bytes > 0)
        in.pack_dense_i8_bytes
    else
        ((2_000 * @as(u64, 1024 * 1024)) / w + 200 * @as(u64, 1024 * 1024));
    const runtime_headroom: u64 = computeInkling2RuntimeHeadroom(mc, in.kv_mode, in.tp_world, in.max_active_seqs, in.vision_max_cells) +| in.extra_prefill_scratch_bytes;
    const static_est = if (in.weights_per_rank_override) |w_ov|
        w_ov + moe_pool_vram + runtime_headroom
    else
        pack_per_rank + moe_pool_vram + dense_i8_est + runtime_headroom;
    const avail_kv_bytes: u64 = if (budget_bytes > static_est) budget_bytes - static_est else 256 * @as(u64, 1024 * 1024);

    const use_dspark = in.pack_has_dspark and (in.speculator_mode != .none);
    const mtp_nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.mtp_num_key_value_heads));
    const dspark_reqs: u64 = @intCast(in.dspark_max_reqs orelse @min(in.max_active_seqs, 8));
    const dspark_blk_bytes: u64 = if (use_dspark)
        dspark_reqs * @as(u64, mtp_nkv_local) * 2 * kv_conv_pager.BLOCK_SIZE * @as(u64, mc.mtp_head_dim) * @sizeOf(u16)
    else
        0;

    if (in.explicit_max_seq_len) |exp_seq| {
        const needed_seq_blks = (exp_seq + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16;
        if (in.explicit_kv_blocks) |exp_blks| {
            return .{ .max_seq_len = exp_seq, .blocks_per_visit = exp_blks };
        }
        const dspark_reserve: u64 = @as(u64, @intCast(needed_seq_blks)) * dspark_blk_bytes;
        const kv_pool_avail: u64 = if (avail_kv_bytes > dspark_reserve) avail_kv_bytes - dspark_reserve else 0;
        const max_fit_blks: usize = @intCast(kv_pool_avail / @max(@as(u64, 1), full_blk_bytes_total));
        const blocks = @max(needed_seq_blks, @min(max_fit_blks, needed_seq_blks * in.max_active_seqs));
        return .{ .max_seq_len = exp_seq, .blocks_per_visit = blocks };
    }

    const per_seq_blk_total: u64 = full_blk_bytes_total + dspark_blk_bytes;
    const fit_blks_u64: u64 = avail_kv_bytes / @max(@as(u64, 1), per_seq_blk_total);
    const model_max_blks: u64 = (mc.max_position_embeddings + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE;
    const clamped_blks: usize = @intCast(std.math.clamp(fit_blks_u64, 32, model_max_blks + 16));
    const max_pos_fit: usize = @min(mc.max_position_embeddings, (clamped_blks -| 16) * kv_conv_pager.BLOCK_SIZE);
    const aligned_seq_len = @max(@as(usize, 128), (max_pos_fit / kv_conv_pager.BLOCK_SIZE) * kv_conv_pager.BLOCK_SIZE);

    if (in.explicit_kv_blocks) |exp_blks| {
        return .{ .max_seq_len = aligned_seq_len, .blocks_per_visit = exp_blks };
    }
    const dspark_reserve: u64 = @as(u64, @intCast(aligned_seq_len / kv_conv_pager.BLOCK_SIZE + 16)) * dspark_blk_bytes;
    const kv_pool_avail: u64 = if (avail_kv_bytes > dspark_reserve) avail_kv_bytes - dspark_reserve else 0;
    const pool_blks: usize = @intCast(@max(@as(u64, clamped_blks), kv_pool_avail / @max(@as(u64, 1), full_blk_bytes_total)));
    return .{
        .max_seq_len = aligned_seq_len,
        .blocks_per_visit = @min(pool_blks, (aligned_seq_len / kv_conv_pager.BLOCK_SIZE + 16) * in.max_active_seqs),
    };
}

fn applyEosTokens(
    eng: anytype,
    active_model_cfg: *const model_config.ModelConfig,
    tok_ptr: ?*const tokenizer.BpeTokenizer,
    default_eos_id: ?u32,
) void {
    if (active_model_cfg.eosTokenSlice().len > 0) {
        eng.setEosTokens(active_model_cfg.eosTokenSlice());
    } else if (tok_ptr) |t| {
        eng.setEosTokens(t.eosSlice());
    } else if (default_eos_id) |deid| {
        eng.setEosTokens(&.{deid});
    }
}

fn serveHttpLoop(
    allocator: std.mem.Allocator,
    serve_host: []const u8,
    serve_port: u16,
    engine_backend: backend_mod.EngineBackend,
    tok_ptr: ?*const tokenizer.BpeTokenizer,
    srv_cfg: io_uring_http.ServerConfig,
    out: anytype,
) !void {
    const ip_bytes = try parseIpv4Host(serve_host);
    var srv = try io_uring_http.IoUringHttpServer.initWithConfig(allocator, ip_bytes, serve_port, engine_backend, tok_ptr, srv_cfg);
    defer srv.deinit();
    try out.print("[hix2-serve] OpenAI + Anthropic io_uring HTTP/SSE listening on {s}:{d}\n", .{ serve_host, srv.bound_port });
    try out.flush();
    var stop_flag = std.atomic.Value(bool).init(false);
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
    try srv.run(&stop_flag);
}

fn buildPdHealthCaps(c: anytype, quant_format: ?model_config.QuantFormat, kv_dtype_opt: ?u16) @import("../server/openai_anthropic.zig").PdHealthCapabilities {
    const T = switch (@typeInfo(@TypeOf(c))) {
        .pointer => |p| p.child,
        else => @TypeOf(c),
    };
    var steer_salt: ?[16]u8 = @splat(0);
    if (comptime @hasField(T, "steer_file")) {
        if (c.steer_file != null) {
            // Never hash the steering filename (`c.steer_file`) — different files
            // can share a path and omitted alpha resolves from file contents.
            // Leave null until wired to the loaded runtime's `cacheSalt`.
            steer_salt = null;
        }
    }

    const tp_raw: usize = if (comptime @hasField(T, "tp_world"))
        @as(usize, @intCast(c.tp_world))
    else
        1;
    // Leave `model_fingerprint` null until a full-content checkpoint digest is
    // available (never emit a partial-header hash that can collide across
    // same-layout checkpoints with different weights).
    return .{
        .model_fingerprint = null,
        .quant_kind = if (quant_format) |qf| @backingInt(qf) else null,
        .kv_dtype = kv_dtype_opt,
        .tp_size = @intCast(@min(@max(@as(usize, 1), tp_raw), std.math.maxInt(u16))),
        .steer_salt = steer_salt,
    };
}

fn makeServerConfig(c: anytype, image_token_id: u32) io_uring_http.ServerConfig {
    return .{
        .max_conns = io_uring_http.MAX_CONNS,
        .max_header_bytes = io_uring_http.MAX_HEADER_BYTES,
        .max_body_bytes = io_uring_http.MAX_BODY_BYTES,
        .served_model_name = c.served_model_name,
        .chat_template = c.active_model_cfg.chat_template,
        .default_eos_id = c.default_eos_id,
        .image_token_id = image_token_id,
        .pd_health_caps = buildPdHealthCaps(c, null, null),
    };
}

pub fn requiresTokenizerForServe(is_real_weights: bool, pack_file_path: ?[]const u8) bool {
    if (is_real_weights) return true;
    if (pack_file_path) |p| {
        if (std.mem.endsWith(u8, p, ".fitq")) return true;
    }
    return false;
}

fn serveHttpWithModel(
    c: anytype,
    eng: anytype,
    tok_override: ?*const tokenizer.BpeTokenizer,
    image_token_id: u32,
    loopback_fn: anytype,
    banner_fn: anytype,
    out: anytype,
) !void {
    var owned_tok: ?tokenizer.BpeTokenizer = if (tok_override == null and c.tokenizer_path != null)
        try tokenizer.BpeTokenizer.loadFromFile(c.allocator, c.tokenizer_path.?)
    else if (tok_override == null and c.tokenizer_path == null and c.pack_file_path != null and std.mem.endsWith(u8, c.pack_file_path.?, ".hix2pack")) blk: {
        var pack_s = try hix2pack.Hix2PackStream.open(c.allocator, c.pack_file_path.?, false, false);
        defer pack_s.deinit();
        if (try pack_s.readEntryOptAlloc(c.allocator, "meta.tokenizer_json")) |tok_bytes| {
            defer c.allocator.free(tok_bytes);
            break :blk try tokenizer.BpeTokenizer.loadFromSlice(c.allocator, tok_bytes);
        }
        break :blk null;
    } else if (tok_override == null and c.tokenizer_path == null and c.pack_file_path != null and std.mem.endsWith(u8, c.pack_file_path.?, ".gguf")) blk: {
        var gf = try gguf.GgufFile.open(c.allocator, c.pack_file_path.?);
        defer gf.deinit();
        if (gguf.synthesizeTokenizerJson(c.allocator, &gf)) |tok_bytes| {
            defer c.allocator.free(tok_bytes);
            break :blk try tokenizer.BpeTokenizer.loadFromSlice(c.allocator, tok_bytes);
        } else |_| {}
        break :blk null;
    } else null;
    defer if (owned_tok) |*t| t.deinit();
    const tok_ptr: ?*const tokenizer.BpeTokenizer = tok_override orelse (if (owned_tok) |*t| t else null);
    if (tok_ptr == null and requiresTokenizerForServe(eng.backend().modelInfo().is_real_weights, c.pack_file_path)) {
        std.log.err(
            "Missing tokenizer for checkpoint '{s}' (expected tokenizer.json, tekken.json, tokenizer-compat/tokenizer.json, tiktoken.model, embedded meta.tokenizer_json, or --tokenizer <path>); refusing raw-byte fallback.",
            .{c.pack_file_path orelse "<unknown>"},
        );
        return error.MissingTokenizer;
    }

    applyEosTokens(eng, &c.active_model_cfg, tok_ptr, c.default_eos_id);
    const at_opts = resolveAutotuneOptsWithEnv(c);
    const active_sku = resolveServeSkuKey(c.topo, at_opts.autotune_mode != .off);
    var autotuner = live_autotune.LiveAutotuner.init(c.allocator, c.io, .{
        .mode = at_opts.autotune_mode,
        .sku = active_sku,
        .cache_dir = at_opts.tune_cache_dir,
    });
    defer autotuner.deinit();

    var srv_cfg = makeServerConfig(c, image_token_id);
    srv_cfg.pd_health_caps = buildPdHealthCaps(c, eng.backend().modelInfo().quant_format, null);
    if (c.active_model_cfg.arch == .deepseek41) {
        srv_cfg.accept_prompt_cache_key = true;
    }
    var opt_sampler: ?telemetry.GpuTelemetrySampler = null;
    defer if (opt_sampler) |*s| s.deinit();
    if (c.run_test_server or c.run_serve) {
        const active_gpus = @min(@as(usize, c.topo.num_gpus), c.topo.gpus.len);
        var targets_buf: [telemetry.MAX_GPUS]telemetry.GpuTarget = undefined;
        for (0..active_gpus) |gi| {
            targets_buf[gi] = .{
                .gpu_index = c.topo.gpus[gi].dev_idx,
                .drm_render_minor = c.topo.gpus[gi].drm_render_minor,
            };
        }
        opt_sampler = try telemetry.GpuTelemetrySampler.init(c.allocator, targets_buf[0..active_gpus]);
        srv_cfg.telemetry_sampler = &opt_sampler.?;
    }

    if (c.run_test_server) {
        if (@TypeOf(loopback_fn) != @TypeOf(null)) {
            try loopback_fn(c.allocator, eng, tok_ptr, srv_cfg, out);
        }
    }
    if (c.run_serve) {
        try banner_fn(c, eng, &autotuner, out);
        serveHttpLoop(c.allocator, c.serve_host, c.serve_port, eng.backend(), tok_ptr, srv_cfg, out) catch |err| {
            std.debug.print("[hix2-serve] fatal error from serveHttpLoop: {s}\n", .{@errorName(err)});
            return err;
        };
    }
}

pub const INKLING2_PREFILL_WS_BASE_BYTES: u64 = 32 * 1024 * 1024;
/// Portion of `computeInkling2RuntimeHeadroom`'s 896 MiB base covering the default `chunk=768` prefill workspace.
pub const INKLING2_BASELINE_PREFILL_WS_BYTES: u64 = 640 * 1024 * 1024;

pub fn computeInkling2RuntimeHeadroom(
    mc: model_config.ModelConfig,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    max_active_seqs: usize,
    vision_max_cells: ?usize,
) u64 {
    const w: u64 = @max(@as(u64, 1), tp_world);
    const nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.num_key_value_heads) / @as(usize, @intCast(w)));
    const swa_visits: usize = @intCast(mc.swaVisits());
    const vis_cells: u64 = @intCast(vision_max_cells orelse 2048);
    const swa_blk_bytes = kv_conv_pager.bytesPerBlock(kv_mode, nkv_local, mc.head_dim, kv_conv_pager.BLOCK_SIZE);
    const swa_per_seq = ((mc.sliding_window_size + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE) * swa_visits * swa_blk_bytes;
    const conv_and_ws_per_seq: usize = 6 * 1024 * 1024;
    return 576 * @as(u64, 1024 * 1024) +
        vis_cells * 128 * 1024 +
        @as(u64, @intCast(max_active_seqs * (swa_per_seq + conv_and_ws_per_seq)));
}

pub fn perRankRamBudgetMb(total_ram_budget_mb: usize, tp_world: u32) usize {
    if (total_ram_budget_mb == 0) return 0;
    if (tp_world <= 1) return total_ram_budget_mb;
    return @max(@as(usize, 1), total_ram_budget_mb / @as(usize, tp_world));
}

pub fn computeMinAvailVram(
    io: std.Io,
    allocator: std.mem.Allocator,
    topo: hal.TopologyInfo,
    active_gpus: usize,
    gpu_mem_util: f64,
    min_needed_bytes: u64,
) u64 {
    var min_avail: u64 = std.math.maxInt(u64);
    for (0..active_gpus) |r| {
        const g = topo.gpus[r];
        const util_budget: u64 = @intFromFloat(@as(f64, @floatFromInt(g.vram_bytes)) * gpu_mem_util);
        const avail_r: u64 = if (waitForVramDrain(
            io,
            allocator,
            g.drm_render_minor,
            g.vram_bytes,
            min_needed_bytes,
            512 * 1024 * 1024,
        )) |used|
            @min(util_budget, (g.vram_bytes -| used) -| (512 * 1024 * 1024))
        else
            util_budget;
        min_avail = @min(min_avail, avail_r);
    }
    return min_avail;
}

pub const AutoOffloadPlan = struct {
    can_fit: bool = true,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    kv_offload_ram_mb: usize = 0,
};

pub fn computeQwen4MoeOffloadBudget(
    mc: *const model_config.ModelConfig,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    moe_offload_pct: u8,
    measured_min_pool_bytes: u64,
) usize {
    if (moe_offload_pct == 0 or offloaded_weights_bytes >= full_weights_bytes) return 0;
    const moe_bytes = full_weights_bytes - offloaded_weights_bytes;
    const resident_pct: u64 = 100 - @min(@as(u64, moe_offload_pct), 100);
    const target_bytes = (moe_bytes * resident_pct) / 100;
    const n_layers: u64 = @max(@as(u64, 1), mc.num_hidden_layers);
    const n_exp: u64 = @max(@as(u64, 1), mc.n_routed_experts);
    const top_k: u64 = @max(@as(u64, 1), @min(n_exp, mc.allocMoeTopk()));
    const per_exp_bytes = (moe_bytes + (n_layers * n_exp - 1)) / (n_layers * n_exp);
    const min_pool_bytes = if (measured_min_pool_bytes > 0)
        measured_min_pool_bytes
    else
        @min(moe_bytes, @max(@as(u64, 64 * 1024 * 1024), n_layers * top_k * per_exp_bytes));
    const clamped_bytes = @max(target_bytes, min_pool_bytes);
    const mib: u64 = 1024 * 1024;
    return @intCast(@max(@as(u64, 1), (clamped_bytes + mib - 1) / mib));
}

pub fn requiredMoeOffloadRamBytes(offloaded_experts_bytes: u64, moe_offload_vram_mb: usize, non_inclusive: bool) u64 {
    if (!non_inclusive) return offloaded_experts_bytes;
    return offloaded_experts_bytes -| (@as(u64, moe_offload_vram_mb) * 1024 * 1024);
}

/// Computes minimum cold-expert host RAM required when `--spill-dir` is unset.
/// When `page_bytes_per_layer` is available, delegates directly to `MoeExpertPager.computeColdRamNoSpillBytes`
/// so uneven per-layer slab sizes and `planStagedLayout` slot rounding match the runtime pager;
/// otherwise floors `moe_offload_vram_mb` to uniform whole expert slots.
pub fn requiredMoeOffloadRamBytesPlanned(
    allocator: std.mem.Allocator,
    offloaded_experts_bytes: u64,
    moe_offload_vram_mb: usize,
    page_bytes_per_layer: ?[]const usize,
    num_layers: u32,
    num_experts: u32,
    min_slots_per_layer: usize,
    non_inclusive: bool,
) !u64 {
    if (page_bytes_per_layer) |pb_per_layer| {
        if (pb_per_layer.len > 0 and num_experts > 0) {
            return try expert_pager.MoeExpertPager.computeColdRamNoSpillBytes(
                allocator,
                pb_per_layer.len,
                @intCast(num_experts),
                pb_per_layer,
                .{
                    .vram_budget_mb = moe_offload_vram_mb,
                    .min_slots_per_layer = @max(@as(usize, 1), min_slots_per_layer),
                    .non_inclusive = non_inclusive,
                },
            );
        }
    }
    if (!non_inclusive or moe_offload_vram_mb == 0 or offloaded_experts_bytes == 0) {
        return offloaded_experts_bytes;
    }
    if (num_layers == 0 or num_experts == 0) {
        return requiredMoeOffloadRamBytes(offloaded_experts_bytes, moe_offload_vram_mb, true);
    }
    const total_experts = @as(u64, num_layers) * @as(u64, num_experts);
    const floor_page_bytes = offloaded_experts_bytes / total_experts;
    const ceil_page_bytes = floor_page_bytes + @intFromBool(offloaded_experts_bytes % total_experts != 0);
    const vram_pool_bytes = @as(u64, moe_offload_vram_mb) * 1024 * 1024;
    const whole_slots = @min(total_experts, vram_pool_bytes / ceil_page_bytes);
    const planned_resident_bytes = if (whole_slots >= total_experts)
        offloaded_experts_bytes
    else
        whole_slots * floor_page_bytes;
    return offloaded_experts_bytes -| planned_resident_bytes;
}

pub fn resolveExplicitMoeOffload(
    avail_vram_bytes: u64,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    fixed_overhead_bytes: u64,
    ram_budget_mb: usize,
    explicit_vram_mb: usize,
) AutoOffloadPlan {
    if (explicit_vram_mb == 0) {
        return .{
            .can_fit = (full_weights_bytes +| fixed_overhead_bytes <= avail_vram_bytes),
            .moe_offload_vram_mb = 0,
            .moe_offload_ram_mb = 0,
            .kv_offload_ram_mb = ram_budget_mb,
        };
    }
    const pool_bytes = @as(u64, explicit_vram_mb) * 1024 * 1024;
    if (offloaded_weights_bytes +| fixed_overhead_bytes +| pool_bytes > avail_vram_bytes) {
        return .{ .can_fit = false };
    }
    const moe_ram: usize = if (ram_budget_mb > 0) @max(@as(usize, 1), (ram_budget_mb * 3) / 4) else 0;
    return .{
        .can_fit = true,
        .moe_offload_vram_mb = explicit_vram_mb,
        .moe_offload_ram_mb = moe_ram,
        .kv_offload_ram_mb = ram_budget_mb -| moe_ram,
    };
}

pub fn resolveAutoOffload(
    avail_vram_bytes: u64,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    fixed_overhead_bytes: u64,
    ram_budget_mb: usize,
) AutoOffloadPlan {
    return resolveAutoOffloadEx(avail_vram_bytes, full_weights_bytes, offloaded_weights_bytes, fixed_overhead_bytes, ram_budget_mb, 512 * 1024 * 1024);
}

pub fn resolveAutoOffloadEx(
    avail_vram_bytes: u64,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    fixed_overhead_bytes: u64,
    ram_budget_mb: usize,
    min_moe_pool_floor_bytes: u64,
) AutoOffloadPlan {
    return resolveAutoOffloadExWithPct(
        avail_vram_bytes,
        full_weights_bytes,
        offloaded_weights_bytes,
        fixed_overhead_bytes,
        ram_budget_mb,
        min_moe_pool_floor_bytes,
        60,
    );
}

pub fn resolveAutoOffloadExWithPct(
    avail_vram_bytes: u64,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    fixed_overhead_bytes: u64,
    ram_budget_mb: usize,
    min_moe_pool_floor_bytes: u64,
    pool_pct_of_leftover: u64,
) AutoOffloadPlan {
    if (full_weights_bytes +| fixed_overhead_bytes <= avail_vram_bytes) {
        return .{
            .can_fit = true,
            .moe_offload_vram_mb = 0,
            .moe_offload_ram_mb = 0,
            .kv_offload_ram_mb = ram_budget_mb,
        };
    }
    const min_moe_pool: u64 = @max(@as(u64, 512 * 1024 * 1024), min_moe_pool_floor_bytes);
    if (offloaded_weights_bytes < full_weights_bytes and
        offloaded_weights_bytes +| fixed_overhead_bytes +| min_moe_pool <= avail_vram_bytes)
    {
        const leftover = avail_vram_bytes - (offloaded_weights_bytes + fixed_overhead_bytes);
        const max_experts = full_weights_bytes - offloaded_weights_bytes;
        const pct = std.math.clamp(pool_pct_of_leftover, 25, 99);
        const pool_bytes = @min(max_experts, @max(min_moe_pool, (leftover * pct) / 100));
        const moe_ram: usize = if (ram_budget_mb > 0) @max(@as(usize, 1), (ram_budget_mb * 3) / 4) else 0;
        return .{
            .can_fit = true,
            .moe_offload_vram_mb = @intCast(@max(@as(u64, 1), pool_bytes / (1024 * 1024))),
            .moe_offload_ram_mb = moe_ram,
            .kv_offload_ram_mb = ram_budget_mb -| moe_ram,
        };
    }
    return .{ .can_fit = false };
}

const SpillPaths = struct {
    allocator: std.mem.Allocator,
    instance_dir: ?[]u8 = null,
    kv_path: ?[]u8 = null,
    moe_path: ?[]u8 = null,

    fn deinit(self: *SpillPaths) void {
        if (self.kv_path) |p| self.allocator.free(p);
        if (self.moe_path) |p| self.allocator.free(p);
        if (self.instance_dir) |d| {
            if (self.allocator.allocSentinel(u8, d.len, 0)) |dz| {
                @memcpy(dz, d);
                util_mod.common.rmdirZ(dz.ptr);
                self.allocator.free(dz);
            } else |_| {}
            self.allocator.free(d);
        }
    }
};

fn resolveSpillPaths(allocator: std.mem.Allocator, io: std.Io, spill_dir: ?[]const u8) !SpillPaths {
    const dir = spill_dir orelse return .{ .allocator = allocator };
    if (dir.len == 0) return error.InvalidArgs;
    const clean = std.mem.trimEnd(u8, dir, "/");
    const base = if (clean.len > 0) clean else "/";
    try std.Io.Dir.cwd().createDirPath(io, base);
    const prefix = if (std.mem.eql(u8, base, "/"))
        try allocator.dupe(u8, "/hix2_spill")
    else
        try std.fmt.allocPrint(allocator, "{s}/hix2_spill", .{base});
    defer allocator.free(prefix);
    const inst_dir = try util_mod.common.createPrivateTmpDir(allocator, prefix);
    errdefer {
        if (allocator.allocSentinel(u8, inst_dir.len, 0)) |dz| {
            @memcpy(dz, inst_dir);
            util_mod.common.rmdirZ(dz.ptr);
            allocator.free(dz);
        } else |_| {}
        allocator.free(inst_dir);
    }
    const kv_p = try std.fmt.allocPrint(allocator, "{s}/kv_spill.bin", .{inst_dir});
    errdefer allocator.free(kv_p);
    const moe_p = try std.fmt.allocPrint(allocator, "{s}/moe_spill.bin", .{inst_dir});
    return .{ .allocator = allocator, .instance_dir = inst_dir, .kv_path = kv_p, .moe_path = moe_p };
}

pub fn resolveEffectiveNvmeOffloadDir(
    io: std.Io,
    moe_ssd_cache: ?[]const u8,
    nvme_offload_dir: ?[]const u8,
) !?[]const u8 {
    const dir = try nvme_pager.resolveNvmeDir(moe_ssd_cache, nvme_offload_dir);
    return try resolveMoeSsdCacheDir(io, dir);
}

fn resolveMoeSsdCacheDir(io: std.Io, moe_ssd_cache: ?[]const u8) !?[]const u8 {
    const dir = moe_ssd_cache orelse return null;
    if (dir.len == 0) return error.InvalidArgs;
    const clean = std.mem.trimEnd(u8, dir, "/");
    const base = if (clean.len > 0) clean else "/";
    try std.Io.Dir.cwd().createDirPath(io, base);
    return base;
}

fn attachVcnAuto(
    eng: anytype,
    c: CommonServeOpts,
    label: []const u8,
    out: anytype,
) void {
    if (c.backend_kind == .metal) {
        if (@hasDecl(@TypeOf(eng.*), "attachMetalMedia")) {
            eng.attachMetalMedia(c.io, c.hsaco_dir) catch |err| {
                out.print("[hix2-serve] {s} Apple Media Engine unavailable ({s}); using CPU fallback\n", .{
                    label, @errorName(err),
                }) catch {};
            };
        }
        return;
    }
    if (c.backend_kind != .kfd_aql or c.topo.num_gpus == 0 or c.topo.gpus[0].drm_render_minor == 0) return;
    eng.attachVcn(c.topo.gpus[0].drm_render_minor) catch |err| {
        out.print("[hix2-serve] {s} VCN unavailable on renderD{d} ({s}); using CPU fallback\n", .{
            label, c.topo.gpus[0].drm_render_minor, @errorName(err),
        }) catch {};
    };
}

pub const CommonServeOpts = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    backend_kind: hal.BackendKind = .kfd_aql,
    pack_file_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    served_model_name: []const u8,
    active_model_cfg: model_config.ModelConfig,
    default_eos_id: ?u32,
    tp_world: u32,
    pp_world: u32 = 1,
    pp_splits_csv: ?[]const u8 = null,
    pd_local: bool = false,
    pd_transport: pd_transport.PdTransportKind = .auto,
    pd_threshold_tokens: ?u64 = null,
    gpu_ids: []const u32 = &.{0},
    gpu_mem_util: f64,
    max_seq_len_opt: ?usize,
    prefill_chunk_opt: ?usize = null,
    prefill_chunk_explicit: bool = false,
    prefill_span_opt: ?usize = null,
    approx_prefill: bool = false,
    sdma_explicit: bool = false,
    max_active_seqs: usize,
    ram_budget_mb: usize = 0,
    moe_offload_pct: ?u8 = null,
    moe_offload_pct_explicit: bool = false,
    kv_resident_tokens: u32 = 0,
    kv_host_tokens: usize = 0,
    host_embed_opt: ?bool = null,
    host_vision_opt: ?bool = null,
    cpu_tail_opt: ?bool = null,
    wmma_mode: util_mod.common.WmmaMode = .auto,
    spill_dir: ?[]const u8 = null,
    moe_ssd_cache: ?[]const u8 = null,
    nvme_offload_dir: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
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
    serve_host: []const u8,
    serve_port: u16,
    run_test_server: bool,
    run_serve: bool,
    autotune_mode: live_autotune.AutotuneMode = .off,
    tune_cache_dir: ?[]const u8 = null,
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    capture_resid_dir: ?[]const u8 = null,
    expert_profile: ?[]const u8 = null,
    expert_profile_save: ?[]const u8 = null,
    no_expert_profile_save: bool = false,
    tune_experts_mode: bool = false,
    tune_corpus_path: ?[]const u8 = null,
    tune_out_path: ?[]const u8 = null,
    tune_max_tokens: u32 = 64,
    moe_topk: ?u32 = null,
    moe_token_alpha: model_config.MoeTokenAlphaMode = .auto,
    moe_token_alpha_explicit: bool = false,
    moe_adaptive_skip: moe_adaptive_skip.MoeAdaptiveSkipMode = .off,
    cpu_threads: usize = 0,
};

pub const AutotuneCliOpts = cli_args.AutotuneCliOpts;
pub const AUTOTUNE_HELP_LINES = cli_args.AUTOTUNE_HELP_LINES;
pub const parseAutotuneServeFlag = cli_args.parseAutotuneServeFlag;
pub const parseAutotuneServeArgs = cli_args.parseAutotuneServeArgs;

pub fn resolveAutotuneOptsWithEnv(c: anytype) AutotuneCliOpts {
    var mode = c.autotune_mode;
    if (mode == .off) {
        if (util_mod.env.getAutotuneRaw()) |s| {
            if (live_autotune.parseMode(s)) |parsed| mode = parsed;
        }
    }
    var dir = c.tune_cache_dir;
    if (dir == null) {
        if (util_mod.env.getTuneCacheDir()) |s| dir = s;
    }
    return .{ .autotune_mode = mode, .tune_cache_dir = dir };
}

pub fn resolveServeArchId(topo: hal.TopologyInfo) arch_spec.ArchId {
    if (topo.num_gpus == 0 or topo.backend == .cpu) return .gfx1030;
    const g = topo.gpus[0];
    if (g.gfx_target == 0 or g.gfx_target == hal.CPU_GFX_TARGET) return .gfx1030;
    var arch_buf: [16]u8 = undefined;
    const arch_name = hal.formatGfxArch(g.gfx_target, &arch_buf);
    return arch_spec.parseArchName(arch_name) orelse .gfx1030;
}

pub fn resolveServeSkuKey(topo: hal.TopologyInfo, query_kfd: bool) live_autotune.SkuKey {
    const arch_id = resolveServeArchId(topo);
    if (!query_kfd or topo.num_gpus == 0 or topo.backend == .cpu) {
        var sku = live_autotune.SkuKey.fromArchSpecDefault(arch_id);
        if (topo.num_gpus > 0 and topo.gpus[0].simd_count > 0) {
            const spc = @max(@as(u32, 1), topo.gpus[0].simd_per_cu);
            sku.cu_count = @max(@as(u32, 1), topo.gpus[0].simd_count / spc);
        }
        return sku;
    }
    const g = topo.gpus[0];
    const spc = @max(@as(u32, 1), g.simd_per_cu);
    const cus: u32 = if (g.simd_count > 0) @max(@as(u32, 1), g.simd_count / spc) else arch_spec.specFor(arch_id).default_cus;
    return live_autotune.queryKfdCacheTopologyWithFallback(g.drm_render_minor, arch_id, cus);
}

pub fn writeAutotuneBannerInfo(autotuner: *const live_autotune.LiveAutotuner, w: anytype) !void {
    if (autotuner.mode == .off) {
        try w.writeAll(" autotune=off");
    } else {
        try w.print(" autotune={s} l2_kb={d} l3_kb={d} power_cap_w={d}", .{
            @tagName(autotuner.mode),
            autotuner.sku.l2_kb,
            autotuner.sku.l3_kb,
            autotuner.sku.power_cap_w,
        });
    }
}

pub const Qwen4ServeOpts = struct {
    common: CommonServeOpts,
    sig: *hal.Signal,
    kv_cache_mode: kv_conv_pager.KvCacheMode = .fp16,
    auto_kv_mode: bool = false,
};

pub fn computeQwen4VramSnapshots(
    avail_vram: u64,
    used_vram: u64,
    snapshot_slot_bytes: u64,
    max_cap: usize,
) usize {
    if (snapshot_slot_bytes == 0 or max_cap == 0 or avail_vram <= used_vram) return 0;
    return @min(max_cap, @as(usize, @intCast((avail_vram - used_vram) / snapshot_slot_bytes)));
}

pub const Qwen4StreamSizing = struct {
    main: qwen4_runner.qsa_kvstream.StreamPlan,
    mtp: ?qwen4_runner.qsa_kvstream.StreamPlan,
    vram_bytes: u64,
    host_mirror_bytes: u64,
};

pub fn computeQwen4StreamSizing(
    mc: *const model_config.ModelConfig,
    max_seq: u32,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    kv_resident_tokens: u32,
    kv_host_tokens: usize,
    max_active_seqs: usize,
) ?Qwen4StreamSizing {
    return computeQwen4StreamSizingEx(mc, max_seq, kv_mode, tp_world, want_mtp, want_mtp, kv_resident_tokens, kv_host_tokens, max_active_seqs);
}

pub fn computeQwen4StreamSizingEx(
    mc: *const model_config.ModelConfig,
    max_seq: u32,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    has_spec_verify: bool,
    kv_resident_tokens: u32,
    kv_host_tokens: usize,
    max_active_seqs: usize,
) ?Qwen4StreamSizing {
    if (kv_resident_tokens == 0) return null;
    const counts = qwen4_runner.weights.countLayerKinds(mc);
    if (counts.qsa == 0) return null;
    const total_qsa = counts.qsa + @as(usize, if (want_mtp) 1 else 0);
    const tot_blk = qwen4_runner.weights.computeKvBytesPerBlockTp(mc, kv_mode, tp_world, want_mtp);
    const per_layer_blk_bytes: usize = @intCast(tot_blk / @max(total_qsa, 1));
    const main_plan = qwen4_runner.qsa_kvstream.planFromParamsEx(
        counts.qsa,
        total_qsa,
        max_seq,
        kv_resident_tokens,
        kv_host_tokens,
        max_active_seqs,
        mc.indexer_budget,
        mc.indexer_compress_ratio,
        16,
        per_layer_blk_bytes,
        tp_world,
        .{ .has_spec_verify = has_spec_verify },
    );
    const mtp_stage_bytes = qwen4_runner.qsa_kvstream.stageBytesFor(main_plan.stage_cap_blocks, per_layer_blk_bytes);
    const mtp_plan = if (want_mtp) qwen4_runner.qsa_kvstream.planFromParamsEx(
        1,
        total_qsa,
        max_seq,
        kv_resident_tokens,
        kv_host_tokens,
        max_active_seqs,
        mc.indexer_budget,
        mc.indexer_compress_ratio,
        16,
        per_layer_blk_bytes,
        tp_world,
        .{
            .has_spec_verify = true,
            .shares_external_stage = (main_plan.vram_pool_bytes >= mtp_stage_bytes),
        },
    ) else null;
    return .{
        .main = main_plan,
        .mtp = mtp_plan,
        .vram_bytes = main_plan.vram_bytes + (if (mtp_plan) |mp| mp.vram_bytes else 0),
        .host_mirror_bytes = main_plan.host_mirror_bytes + (if (mtp_plan) |mp| mp.host_mirror_bytes else 0),
    };
}

pub const Qwen4StreamHostFit = struct {
    allow: bool,
    max_slots: usize,
};

pub fn resolveQwen4StreamHostFit(
    mem_avail_bytes: ?u64,
    ple_ram_bytes: u64,
    host_embed_bytes: u64,
    moe_host_bytes: u64,
    kv_host_tokens: usize,
    per_slot_mirror_bytes: u64,
    headroom_bytes: u64,
    req_slots: usize,
) Qwen4StreamHostFit {
    const cap_req = @max(@as(usize, 1), req_slots);
    if (kv_host_tokens > 0 or per_slot_mirror_bytes == 0) {
        return .{ .allow = true, .max_slots = cap_req };
    }
    const avail = mem_avail_bytes orelse return .{ .allow = true, .max_slots = cap_req };
    const reserved = ple_ram_bytes +| host_embed_bytes +| moe_host_bytes +| headroom_bytes;
    if (avail < reserved +| per_slot_mirror_bytes) {
        return .{ .allow = false, .max_slots = 0 };
    }
    const fit_slots: usize = @intCast((avail -| reserved) / per_slot_mirror_bytes);
    return .{ .allow = true, .max_slots = @min(cap_req, @max(@as(usize, 1), fit_slots)) };
}

pub fn computeQwen4MaxSlots(
    mc: *const model_config.ModelConfig,
    est_per_slot_bytes: u64,
    avail_state_vram: u64,
    max_seq: u32,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    kv_resident_tokens: u32,
    kv_host_tokens: usize,
    user_max_active_seqs: usize,
) usize {
    return computeQwen4MaxSlotsEx(
        mc,
        est_per_slot_bytes,
        avail_state_vram,
        max_seq,
        kv_mode,
        tp_world,
        want_mtp,
        want_mtp,
        kv_resident_tokens,
        kv_host_tokens,
        user_max_active_seqs,
    );
}

pub fn computeQwen4MaxSlotsEx(
    mc: *const model_config.ModelConfig,
    est_per_slot_bytes: u64,
    avail_state_vram: u64,
    max_seq: u32,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    has_spec_verify: bool,
    kv_resident_tokens: u32,
    kv_host_tokens: usize,
    user_max_active_seqs: usize,
) usize {
    const q4_max_slots_cap: usize = if (kv_resident_tokens > 0)
        @max(@as(usize, 1), user_max_active_seqs)
    else if (tp_world >= 2 or user_max_active_seqs > 4)
        8
    else
        4;
    const num_blocks_per_seq: usize = (@as(usize, max_seq) + 15) / 16 + 2;
    const kv_blk_bytes = qwen4_runner.weights.computeKvBytesPerBlockTp(mc, kv_mode, tp_world, want_mtp);
    const full_kv_per_slot: u64 = @as(u64, num_blocks_per_seq) * kv_blk_bytes;
    const non_kv_per_slot: u64 = est_per_slot_bytes -| full_kv_per_slot;
    const max_req = @max(@as(usize, 1), @min(user_max_active_seqs, q4_max_slots_cap));
    const fitting_slots: usize = if (kv_resident_tokens > 0) blk_stream: {
        // Step down from max_req so stream ring/stage VRAM shrinks with slot count instead of
        // clamping a tight 1x24/32GiB card to 1 slot when 2 slots actually fit.
        var s: usize = max_req;
        while (s >= 1) : (s -= 1) {
            if (computeQwen4StreamSizingEx(mc, max_seq, kv_mode, tp_world, want_mtp, has_spec_verify, kv_resident_tokens, kv_host_tokens, s)) |ss| {
                if (non_kv_per_slot > 0 and avail_state_vram >= ss.vram_bytes +| (@as(u64, s) * non_kv_per_slot)) {
                    break :blk_stream s;
                }
            } else {
                break;
            }
        }
        break :blk_stream 1;
    } else if (est_per_slot_bytes > 0) blk: {
        if ((tp_world >= 2 or user_max_active_seqs > 4) and non_kv_per_slot > 0 and avail_state_vram >= full_kv_per_slot) {
            break :blk @intCast((avail_state_vram -| full_kv_per_slot) / non_kv_per_slot);
        }
        break :blk @intCast(avail_state_vram / est_per_slot_bytes);
    } else q4_max_slots_cap;
    return @max(@as(usize, 1), @min(max_req, fitting_slots));
}

pub fn resolveQwen4AutoMaxSeq(
    mc: *const model_config.ModelConfig,
    full_weights_bytes: u64,
    avail_vram: u64,
    target_chunk: u32,
    user_max_active_seqs: usize,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    extra_weights_bytes: u64,
    extra_per_slot_bytes: u64,
    extra_scratch_bytes: u64,
) u32 {
    const model_max: u32 = @intCast(@max(@as(usize, 4096), mc.max_position_embeddings));
    const default_multi_seq: u32 = if (tp_world >= 2)
        @min(@as(u32, 262_144), model_max)
    else
        @min(@as(u32, 131_072), model_max);
    const user_max_slots: usize = @max(@as(usize, 1), @min(user_max_active_seqs, 4));
    const Helper = struct {
        fn fits(
            m: *const model_config.ModelConfig,
            fw: u64,
            avail: u64,
            seq: u32,
            chunk: u32,
            slots: usize,
            km: kv_conv_pager.KvCacheMode,
            tw: u32,
            mtp: bool,
            ew: u64,
            ep: u64,
            es: u64,
        ) bool {
            const est = qwen4_runner.weights.estimateServingVramFromConfig(m, fw, seq, chunk, km, tw, mtp) catch return false;
            const snap_reserve: u64 = if (seq >= 16_384) est.snapshot_slot_bytes else 0;
            const slots_state: u64 = if (tw >= 2) blk_pool: {
                const kv_blk_bytes = qwen4_runner.weights.computeKvBytesPerBlockTp(m, km, tw, mtp);
                const full_kv_per_slot: u64 = ((@as(u64, seq) + 15) / 16 + 2) * kv_blk_bytes;
                const non_kv_per_slot: u64 = est.per_slot_bytes -| full_kv_per_slot;
                if (kv_blk_bytes > 0 and non_kv_per_slot > 0) {
                    break :blk_pool (@as(u64, slots) * (non_kv_per_slot +| ep)) +| full_kv_per_slot;
                }
                break :blk_pool @as(u64, slots) * (est.per_slot_bytes +| ep);
            } else @as(u64, slots) * (est.per_slot_bytes +| ep);
            const total = est.weights_bytes +| ew +| est.scratch_bytes +| es +| slots_state +| snap_reserve;
            return total <= avail;
        }
    };

    if (user_max_slots > 1 and
        Helper.fits(mc, full_weights_bytes, avail_vram, default_multi_seq, target_chunk, 2, kv_mode, tp_world, want_mtp, extra_weights_bytes, extra_per_slot_bytes, extra_scratch_bytes))
    {
        return default_multi_seq;
    }

    const search_chunks = [_]u32{ target_chunk, 256 };
    for (search_chunks) |chunk| {
        if (!Helper.fits(mc, full_weights_bytes, avail_vram, 4096, chunk, 1, kv_mode, tp_world, want_mtp, extra_weights_bytes, extra_per_slot_bytes, extra_scratch_bytes)) {
            continue;
        }
        var lo: u32 = 4;
        var hi: u32 = @max(@as(u32, 4), model_max / 1024);
        var best: u32 = 4096;
        while (lo <= hi) {
            const mid = lo + (hi - lo) / 2;
            const seq = @min(model_max, mid * 1024);
            if (Helper.fits(mc, full_weights_bytes, avail_vram, seq, chunk, 1, kv_mode, tp_world, want_mtp, extra_weights_bytes, extra_per_slot_bytes, extra_scratch_bytes)) {
                best = seq;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return best;
    }

    return @min(@as(u32, 32_768), model_max);
}

pub fn resolveQwen4AutoKvMode(
    mc: *const model_config.ModelConfig,
    full_weights_bytes: u64,
    avail_vram: u64,
    target_chunk: u32,
    user_max_active_seqs: usize,
    explicit_max_seq_len: ?usize,
    kv_resident_tokens: u32,
    tp_world: u32,
    want_mtp: bool,
    extra_weights_bytes: u64,
    extra_per_slot_bytes: u64,
    extra_scratch_bytes: u64,
) kv_conv_pager.KvCacheMode {
    if (kv_resident_tokens > 0) return .int8_per32;

    const seq_fp16: u32 = if (explicit_max_seq_len) |exp|
        @intCast(exp)
    else
        resolveQwen4AutoMaxSeq(
            mc,
            full_weights_bytes,
            avail_vram,
            target_chunk,
            user_max_active_seqs,
            .fp16,
            tp_world,
            want_mtp,
            extra_weights_bytes,
            extra_per_slot_bytes,
            extra_scratch_bytes,
        );
    const seq_i8: u32 = if (explicit_max_seq_len) |exp|
        @intCast(exp)
    else
        resolveQwen4AutoMaxSeq(
            mc,
            full_weights_bytes,
            avail_vram,
            target_chunk,
            user_max_active_seqs,
            .int8_per32,
            tp_world,
            want_mtp,
            extra_weights_bytes,
            extra_per_slot_bytes,
            extra_scratch_bytes,
        );
    if (seq_i8 > seq_fp16) return .int8_per32;

    const est_fp16 = qwen4_runner.weights.estimateServingVramFromConfig(
        mc,
        full_weights_bytes,
        seq_fp16,
        target_chunk,
        .fp16,
        tp_world,
        want_mtp,
    ) catch return .int8_per32;
    const est_i8 = qwen4_runner.weights.estimateServingVramFromConfig(
        mc,
        full_weights_bytes,
        seq_i8,
        target_chunk,
        .int8_per32,
        tp_world,
        want_mtp,
    ) catch return .fp16;

    const fixed_fp16 = est_fp16.weights_bytes +| extra_weights_bytes +| est_fp16.scratch_bytes +| extra_scratch_bytes;
    const fixed_i8 = est_i8.weights_bytes +| extra_weights_bytes +| est_i8.scratch_bytes +| extra_scratch_bytes;
    const slot_fp16 = est_fp16.per_slot_bytes +| extra_per_slot_bytes;
    const slot_i8 = est_i8.per_slot_bytes +| extra_per_slot_bytes;
    if (fixed_fp16 +| slot_fp16 > avail_vram) return .int8_per32;

    const avail_state_fp16 = avail_vram -| fixed_fp16;
    const avail_state_i8 = avail_vram -| fixed_i8;
    const slots_fp16 = computeQwen4MaxSlots(
        mc,
        slot_fp16,
        avail_state_fp16,
        seq_fp16,
        .fp16,
        tp_world,
        want_mtp,
        0,
        0,
        user_max_active_seqs,
    );
    const slots_i8 = computeQwen4MaxSlots(
        mc,
        slot_i8,
        avail_state_i8,
        seq_i8,
        .int8_per32,
        tp_world,
        want_mtp,
        0,
        0,
        user_max_active_seqs,
    );
    if (slots_i8 > slots_fp16) return .int8_per32;

    if (seq_fp16 >= 16_384) {
        const used_fp16 = fixed_fp16 +| (@as(u64, slots_fp16) * slot_fp16);
        const used_i8 = fixed_i8 +| (@as(u64, slots_i8) * slot_i8);
        const snaps_fp16 = computeQwen4VramSnapshots(avail_vram, used_fp16, est_fp16.snapshot_slot_bytes, 16);
        const snaps_i8 = computeQwen4VramSnapshots(avail_vram, used_i8, est_i8.snapshot_slot_bytes, 16);
        if (snaps_fp16 == 0 and snaps_i8 >= 1) return .int8_per32;
    }

    return .fp16;
}

pub fn resolveQwen4TestKvMode(
    allocator: std.mem.Allocator,
    io: std.Io,
    topo: hal.TopologyInfo,
    tp_world: u32,
    gpu_mem_util: f64,
    pack_path: []const u8,
    max_seq: u32,
    target_chunk: u32,
    want_mtp: bool,
    want_df2: bool,
    df2_spec_path: ?[]const u8,
    want_solospec: bool,
    solospec_adapter_spec: ?[]const u8,
    solospec_litetree: spec.LiteTreeMode,
    solospec_block: spec.SoloSpecBlockMode,
) !kv_conv_pager.KvCacheMode {
    const pack_info = try qwen4_runner.weights.readPackVramInfo(allocator, pack_path, tp_world);
    var df2_extra = qwen4_runner.Qwen4VramEstimate{
        .weights_bytes = 0,
        .per_slot_bytes = 0,
        .scratch_bytes = 0,
    };
    if (want_df2) {
        try qwen4_runner.weights.addDFlash2VramEstimate(allocator, &df2_extra, pack_path, max_seq, target_chunk, tp_world, df2_spec_path);
    }
    if (want_solospec) {
        try qwen4_runner.weights.addSoloSpecVramEstimate(allocator, io, &df2_extra, &pack_info.mc, tp_world, solospec_adapter_spec, solospec_litetree, solospec_block);
    }
    const min_est = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        max_seq,
        target_chunk,
        .int8_per32,
        tp_world,
        want_mtp,
    );
    const min_wait = min_est.weights_bytes +| df2_extra.weights_bytes +|
        min_est.scratch_bytes +| df2_extra.scratch_bytes +|
        min_est.per_slot_bytes +| df2_extra.per_slot_bytes;
    const pre_avail = computeMinAvailVram(io, allocator, topo, @intCast(tp_world), gpu_mem_util, min_wait);
    return resolveQwen4AutoKvMode(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        pre_avail,
        target_chunk,
        2,
        max_seq,
        0,
        tp_world,
        want_mtp,
        df2_extra.weights_bytes,
        df2_extra.per_slot_bytes,
        df2_extra.scratch_bytes,
    );
}

fn runQwen4PipelineServe(opts: Qwen4ServeOpts, pfp: []const u8, out: anytype) !void {
    const c = opts.common;
    const pp_w = c.pp_world;
    const tp_w = c.tp_world;
    if (tp_w == 0 or tp_w > abi.HIX2_TP_MAX_WORLD) {
        try out.print("Error: qwen4_moe supports TP=1..{d} per PP stage (got {d})\n", .{ abi.HIX2_TP_MAX_WORLD, tp_w });
        return error.InvalidArgs;
    }
    if (c.topo.num_gpus < tp_w * pp_w or c.gpu_ids.len < tp_w * pp_w) {
        try out.print("Error: TP={d} x PP={d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{
            tp_w,
            pp_w,
            tp_w * pp_w,
            c.topo.num_gpus,
            c.gpu_ids.len,
        });
        return error.InvalidArgs;
    }

    if (c.speculator_mode != .none and c.speculator_mode != .auto and c.speculator_mode != .mtp) {
        try out.print("Error: --speculator {s} is not supported with PP={d}; pass --speculator none or mtp\n", .{ @tagName(c.speculator_mode), pp_w });
        try out.flush();
        return error.InvalidArgs;
    }
    const want_pp_mtp: bool = (c.speculator_mode == .mtp);
    if (c.kv_resident_tokens > 0 or c.kv_host_tokens > 0) {
        try out.print("Error: --kv-resident / --kv-host-tokens streaming is not supported with PP={d}; omit them or use PP=1\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    if ((c.moe_offload_pct orelse 0) > 0 or c.moe_ssd_cache != null or c.nvme_offload_dir != null or c.spill_dir != null or c.ram_budget_mb > 0) {
        try out.print("Error: --moe-offload-pct / --moe-ssd-cache / --spill-dir / --ram-budget-mb are not supported with PP={d}; omit them or use PP=1\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.spotlight or c.spotlight_head_path != null) {
        try out.print("Error: --spotlight / --spotlight-head are not supported with PP={d}; omit them or use PP=1\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.dflash2_model_spec != null or c.solospec_adapter_spec != null or c.mtp_steps_explicit or
        c.solospec_lossy_topk > 0 or c.solospec_litetree != .auto or c.solospec_block != .auto)
    {
        try out.print("Error: external speculator model/steps flags are not supported with PP={d}; omit them or use PP=1\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.mtp_model_spec != null and !want_pp_mtp) {
        try out.print("Error: --mtp-model with PP={d} requires --speculator mtp\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    if (!c.no_vision) {
        try out.print("[hix2-pp] note: vision is not yet supported under PP={d}; disabling vision tower (--no-vision)\n", .{pp_w});
        try out.flush();
    }
    if (try spotlight_head_mod.autoDetectSpotlightHeadPath(c.allocator, c.io, pfp)) |auto_sh| {
        defer c.allocator.free(auto_sh);
        try out.print("[hix2-pp] note: Spotlight head '{s}' is not loaded under PP={d}; use PP=1 for /v1/spotlight\n", .{ auto_sh, pp_w });
        try out.flush();
    }
    if (c.speculator_mode == .auto) {
        try out.print("[hix2-pp] note: --speculator auto falls back to speculator=none under PP={d}\n", .{pp_w});
        try out.flush();
    }

    var pack_info = try qwen4_runner.weights.readPackVramInfoEx(c.allocator, pfp, tp_w, true);
    pack_info.mc.moe_topk_override = c.moe_topk;
    pack_info.mc.moe_token_alpha = c.moe_token_alpha;
    try pack_info.mc.validateMoeTopkOverride();

    const plan = try pp_coord.validateAndPlan(
        pack_info.mc.num_hidden_layers,
        tp_w,
        pp_w,
        c.gpu_ids,
        .{},
        c.pp_splits_csv,
    );

    const eff_kv_mode: kv_conv_pager.KvCacheMode = if (opts.auto_kv_mode) .int8_per32 else opts.kv_cache_mode;
    const q4_max_seq: u32 = if (c.max_seq_len_opt) |ms| @intCast(ms) else @min(@as(u32, 262_144), pack_info.mc.max_position_embeddings);
    const q4_chunk: u32 = if (c.prefill_chunk_opt) |pc|
        @intCast(std.math.clamp(pc, 64, 4096))
    else if (tp_w == 2 and pp_w == 2 and c.no_vision)
        2048
    else
        512;
    const q4_max_seqs: usize = @max(@as(usize, 1), c.max_active_seqs);
    const q4_host_embed: bool = c.host_embed_opt orelse true;
    const hc_count: usize = @max(@as(usize, 1), pack_info.mc.hc_count);
    const act_slot_bytes: usize = @as(usize, q4_chunk) * hc_count * @as(usize, pack_info.mc.hidden_size) * 2;

    const q4_pp_steer_vram: u64 = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            qwen4_types.glpHookTable(&pack_info.mc),
            pack_info.mc.num_hidden_layers,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;
    const mesh = try c.allocator.create(pp_coord.StageChannelMesh);
    var mesh_owned_by_coord = false;
    errdefer if (!mesh_owned_by_coord) c.allocator.destroy(mesh);
    mesh.* = try pp_coord.StageChannelMesh.init(
        c.allocator,
        c.io,
        c.device,
        c.hsaco_dir,
        pp_w,
        tp_w,
        act_slot_bytes,
        .device_uncached,
        false,
    );
    errdefer if (!mesh_owned_by_coord) mesh.deinit();

    try out.print(
        "[hix2-pp] qwen4_moe topology TP={d}xPP={d} transport={s} peer_mapped_all={} micro_chunk={d} slot_bytes={d} splits=",
        .{ tp_w, pp_w, @tagName(mesh.transport_summary), mesh.peer_mapped_all, q4_chunk, act_slot_bytes },
    );
    for (plan.slice(), 0..) |st, si| {
        if (si > 0) try out.writeAll(",");
        try out.print("{d}", .{st.layerCount()});
    }
    try out.writeAll("\n");
    try out.flush();

    var stage_devs: [pp_plan.MAX_PP_WORLD]pp_coord.StageDeviceView = undefined;
    var stage_qs: [pp_plan.MAX_PP_WORLD]hal.QueueHandle = undefined;
    var stage_sigs: [pp_plan.MAX_PP_WORLD]hal.Signal = undefined;
    var stage_handles: [pp_plan.MAX_PP_WORLD]pp_coord.StageHandle = undefined;
    var stage_inited: usize = 0;
    var coord_owns_stages = false;
    defer {
        for (0..stage_inited) |si| {
            if (!coord_owns_stages) stage_handles[si].deinit();
            const sdev = stage_devs[si].asHal();
            sdev.freeSignal(0, stage_sigs[si]);
            sdev.destroyQueue(stage_qs[si]);
        }
    }

    const q4_kv_blk_sz: usize = 16;
    const q4_num_blocks_per_seq: usize = (q4_max_seq + q4_kv_blk_sz - 1) / q4_kv_blk_sz;
    const q4_hc_shard_opt: ?bool = if (qwen4HcShardOverride()) |ov| ov else false;

    for (plan.slice(), 0..) |st, si| {
        const dev_base: u32 = @intCast(si * tp_w);
        const sub_topo = try pp_coord.subTopology(c.topo, dev_base, tp_w);
        const sub_gpus = try plan.stageGpus(c.gpu_ids, @intCast(si));

        // Count layer kinds owned by this stage and cap/validate its KV pool against its VRAM budget.
        var st_ple: usize = 0;
        var st_gdn: usize = 0;
        var st_qsa: usize = 0;
        for (st.layer_start..st.layer_end) |l_idx| {
            if (pack_info.mc.isPleLayer(@intCast(l_idx))) st_ple += 1;
            if (pack_info.mc.isFullAttnLayer(@intCast(l_idx))) st_qsa += 1 else st_gdn += 1;
        }
        const st_non_kv_per_slot = qwen4_types.computePerSlotStateBytesTp(&pack_info.mc, st_ple, st_gdn, 0, @intCast(q4_max_seq), eff_kv_mode, tp_w);
        const st_full_kv_per_slot = qwen4_types.computePerSlotStateBytesTp(&pack_info.mc, 0, 0, st_qsa, @intCast(q4_max_seq), eff_kv_mode, tp_w);
        const st_kv_blk_bytes: u64 = if (q4_num_blocks_per_seq > 0) st_full_kv_per_slot / q4_num_blocks_per_seq else 0;
        const st_weights_est: u64 = (try qwen4_runner.weights.estimateStageWeightsVramBytesEx(
            c.allocator,
            pfp,
            &pack_info.mc,
            st,
            tp_w,
            q4_host_embed,
            q4_hc_shard_opt orelse false,
            want_pp_mtp and st.has_head,
        )) orelse return error.InvalidArgs;
        // Include non-block KV arena metadata (block-table ints, per-layer trailers, 16 KiB reserve)
        // plus optional 7-bank speculative verify pools when --speculator mtp is enabled.
        const st_kv_meta_bytes: u64 = if (st_qsa > 0)
            @as(u64, st_qsa) *| ((@as(u64, q4_max_seqs) *| @as(u64, q4_num_blocks_per_seq) *| 4) +| 128 +| 256) +| 16384
        else
            0;
        const st_mtp_extra: qwen4_runner.weights.MtpVramExtra = if (want_pp_mtp and st.has_head)
            try qwen4_runner.weights.computeMtpVramExtraEx(
                &pack_info.mc,
                q4_max_seq,
                q4_chunk,
                eff_kv_mode,
                tp_w,
                q4_max_seqs,
                .{ .ple = st_ple, .gdn = st_gdn, .qsa = st_qsa },
            )
        else
            .{ .per_slot_bytes = 0, .scratch_bytes = 0 };
        const st_mtp_verify_bytes: u64 = if (want_pp_mtp)
            computeQwen4PpVerifyPoolBytes(
                &pack_info.mc,
                st_non_kv_per_slot,
                st_qsa,
                // computeMtpVramExtraEx already budgets 5 head-stage rollback banks;
                // charge the remaining runtime pools (max(7, max_seqs, min(max_seqs, 8)*4) - 5).
                if (st.has_head) computeQwen4PpHeadExtraSnapPools(q4_max_seqs) else 7,
            ) +|
                st_mtp_extra.scratch_bytes +|
                (st_mtp_extra.per_slot_bytes *| q4_max_seqs)
        else
            0;
        const st_scratch = qwen4_types.computeScratchVramBytesTpForPle(&pack_info.mc, @intCast(q4_max_seq), @intCast(q4_chunk), q4_max_seqs, tp_w, false, st_ple) +| st_kv_meta_bytes +| st_mtp_verify_bytes +| q4_pp_steer_vram;
        const st_avail = computeMinAvailVram(c.io, c.allocator, sub_topo, tp_w, c.gpu_mem_util, st_weights_est +| st_scratch);
        const q4_kv_blocks_per_layer = computeQwen4PpStageKvBlocks(
            st_avail,
            st_weights_est,
            st_scratch,
            st_non_kv_per_slot,
            st_kv_blk_bytes,
            q4_max_seqs,
            q4_num_blocks_per_seq,
        ) catch |err| {
            try out.print(
                "Error: insufficient VRAM for Qwen4 PP stage {d} (layers {d}..{d}): avail={d}MiB weights_est={d}MiB scratch={d}MiB non_kv={d}MiB kv_per_seq={d}MiB; pass smaller --max-seq-len or --max-active-seqs\n",
                .{
                    si,
                    st.layer_start,
                    st.layer_end,
                    st_avail / (1024 * 1024),
                    st_weights_est / (1024 * 1024),
                    st_scratch / (1024 * 1024),
                    (@as(u64, q4_max_seqs) *| st_non_kv_per_slot) / (1024 * 1024),
                    st_full_kv_per_slot / (1024 * 1024),
                },
            );
            try out.flush();
            return err;
        };
        if (st_kv_blk_bytes > 0 and q4_kv_blocks_per_layer < q4_max_seqs * q4_num_blocks_per_seq) {
            try out.print(
                "[hix2-pp] stage {d} capped kv_blocks_per_layer={d}/{d} to fit {d}MiB stage VRAM budget\n",
                .{ si, q4_kv_blocks_per_layer, q4_max_seqs * q4_num_blocks_per_seq, st_avail / (1024 * 1024) },
            );
            try out.flush();
        }

        stage_devs[si] = try pp_coord.StageDeviceView.init(c.device, dev_base, tp_w);
        const sdev = stage_devs[si].asHal();
        const sq = try sdev.createQueue(0, .normal);
        errdefer sdev.destroyQueue(sq);
        const ssig = try sdev.allocSignal(0);
        errdefer sdev.freeSignal(0, ssig);

        stage_qs[si] = sq;
        stage_sigs[si] = ssig;

        var s_eng = try qwen4_runner.Qwen4Engine.initFromPackTp(
            c.allocator,
            c.io,
            sdev,
            sq,
            &stage_sigs[si],
            c.hsaco_dir,
            c.mem_kind,
            pfp,
            .{
                .max_seq_len = q4_max_seq,
                .max_chunk = q4_chunk,
                .max_active_seqs = q4_max_seqs,
                .kv_blocks_per_layer = q4_kv_blocks_per_layer,
                .max_vram_snapshots = 0,
                .served_model_name = c.served_model_name,
                .ple_storage = .auto,
                .kv_mode = eff_kv_mode,
                .no_vision = true,
                .host_embed = q4_host_embed,
                .hc_sharded_opt = q4_hc_shard_opt,
                .enable_graphs = true,
                .enforce_zero_eager_decode = true,
                .enable_megakernel = false,
                .speculator_mode = if (want_pp_mtp and st.has_head) .mtp else .none,
                .mtp_model_path = if (want_pp_mtp and st.has_head) c.mtp_model_spec else null,
                .moe_topk_override = c.moe_topk,
                .moe_token_alpha = c.moe_token_alpha,
                .moe_adaptive_skip = c.moe_adaptive_skip,
                .steer_file = c.steer_file,
                .steer_alpha = c.steer_alpha,
                .steer_layers = c.steer_layers,
                .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
                .stage = st,
                .pp_alloc_verify_banks = want_pp_mtp,
            },
            tp_w,
            sub_topo,
            sub_gpus,
            null,
        );
        s_eng.setPpChannels(mesh.stageInChannels(@intCast(si)), mesh.stageOutChannels(@intCast(si)));
        stage_handles[si] = s_eng.asPpStage();
        stage_inited += 1;
    }

    var coord = try pp_coord.PpCoordinator.init(
        c.allocator,
        c.io,
        plan,
        stage_handles[0..pp_w],
        mesh,
        .{
            .max_chunk = q4_chunk,
            .micro_chunk = q4_chunk,
            .mixed_micro_chunk = if (pp_w <= 2) pp_coord.DEFAULT_MIXED_MICRO_CHUNK else 0,
            .max_active_seqs = q4_max_seqs,
            .owns_stages = true,
            .owns_mesh = true,
            .spec_verify_max_draft = if (want_pp_mtp) 5 else 0,
            .spec_verify_banks = 1,
        },
    );
    coord_owns_stages = true;
    mesh_owned_by_coord = true;
    defer coord.deinit();

    try serveHttpWithModel(
        c,
        coord,
        null,
        coord.modelInfo().image_token_id,
        qwen4_e2e_test.runQwen4ServerLoopbackCheck,
        struct {
            fn log(cmn: CommonServeOpts, cp: *pp_coord.PpCoordinator, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const integ = ebpf_monitor.checkHostIntegrity(null, false);
                const vm_t = ebpf_monitor.snapshotTelemetry(cmn.io, cmn.allocator);
                try w.print(
                    "[hix2-serve] arch=qwen4_moe model={s} tp={d} pp={d} layers={d} max_seq_len={d} chunk={d} max_seqs={d} transport={s} speculator={s} memlock_unlimited={} compact_unevictable={} evicted_ms={d}",
                    .{
                        cmn.served_model_name,
                        cmn.tp_world,
                        cmn.pp_world,
                        cp.plan.total_layers,
                        cp.modelInfo().max_seq_len,
                        cp.cfg.max_chunk,
                        cp.slots.len,
                        if (cp.mesh) |m| @tagName(m.transport_summary) else "none",
                        if (cp.spec_capable) "mtp" else "none",
                        integ.memlock_unlimited,
                        integ.compact_unevictable_allowed,
                        vm_t.evicted_ms,
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

fn runQwen4PdLocalServe(opts: Qwen4ServeOpts, pfp: []const u8, out: anytype) !void {
    const c = opts.common;
    const tp_w = c.tp_world;
    try local_sdma.validateTopology(tp_w, c.gpu_ids.len, c.pp_world);
    if (c.topo.num_gpus < tp_w * 2) {
        try out.print("Error: --pd-local requires {d} initialized GPUs (got {d})\n", .{ tp_w * 2, c.topo.num_gpus });
        return error.InvalidArgs;
    }
    if (c.speculator_mode == .dflash2 or c.speculator_mode == .solospec or c.speculator_mode == .dspark or c.speculator_mode == .dspine or c.speculator_mode == .dspine2) {
        try out.print("Error: --speculator {s} is not yet supported with --pd-local; pass --speculator none, auto, or mtp\n", .{@tagName(c.speculator_mode)});
        return error.InvalidArgs;
    }
    if (c.spotlight or c.spotlight_head_path != null or c.steer_file != null) {
        try out.print("Error: --spotlight / --steer-file are not yet supported with --pd-local\n", .{});
        return error.InvalidArgs;
    }

    var pack_info = try qwen4_runner.weights.readPackVramInfoEx(c.allocator, pfp, tp_w, true);
    pack_info.mc.moe_topk_override = c.moe_topk;
    pack_info.mc.moe_token_alpha = c.moe_token_alpha;
    try pack_info.mc.validateMoeTopkOverride();

    const has_mtp_src = (c.mtp_model_spec != null or pack_info.has_mtp);
    if (c.speculator_mode == .mtp and !has_mtp_src) {
        try out.print("Error: --speculator mtp requested but pack has no mtp.* entries and --mtp-model was not supplied\n", .{});
        return error.MissingMtpWeights;
    }
    const want_dec_mtp: bool = (c.speculator_mode == .mtp) or (c.speculator_mode == .auto and has_mtp_src);
    const dec_spec_mode: spec.SpeculatorMode = if (want_dec_mtp) .mtp else .none;

    const eff_kv_mode: kv_conv_pager.KvCacheMode = if (opts.auto_kv_mode) .int8_per32 else opts.kv_cache_mode;
    const q4_max_seq: u32 = if (c.max_seq_len_opt) |ms| @intCast(ms) else @min(@as(u32, 65_536), pack_info.mc.max_position_embeddings);
    const pf_chunk: u32 = if (c.prefill_chunk_opt) |pc|
        @intCast(std.math.clamp(pc, 256, 4096))
    else
        2048;
    const dec_chunk: u32 = @min(pf_chunk, 256);
    const dec_max_seqs: usize = @max(@as(usize, 1), c.max_active_seqs);
    const q4_host_embed: bool = c.host_embed_opt orelse true;
    const min_moe_pool_bytes = pack_info.minMoePoolBytes();
    const min_moe_pool_mb: usize = @intCast(@max(@as(u64, 1), (min_moe_pool_bytes + (1024 * 1024 - 1)) / (1024 * 1024)));
    const full_moe_bytes = pack_info.full_weights_bytes -| pack_info.offloaded_weights_bytes;
    const explicit_moe_mb: ?usize = if (c.moe_offload_pct) |pct|
        computeQwen4MoeOffloadBudget(&pack_info.mc, pack_info.full_weights_bytes, pack_info.offloaded_weights_bytes, pct, min_moe_pool_bytes)
    else
        null;

    // Role-specific VRAM planning against each half's own GPUs.
    const pf_topo = try pp_coord.subTopology(c.topo, 0, tp_w);
    const dec_topo = try pp_coord.subTopology(c.topo, tp_w, tp_w);
    const pf_est = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        q4_max_seq,
        pf_chunk,
        eff_kv_mode,
        tp_w,
        false,
    );
    const dec_est = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        q4_max_seq,
        dec_chunk,
        eff_kv_mode,
        tp_w,
        want_dec_mtp,
    );
    const dec_mtp_extra_w: u64 = dec_est.weights_bytes -| pack_info.full_weights_bytes;
    const emb_free: u64 = if (q4_host_embed) pack_info.embed_bytes else 0;
    const pf_avail = computeMinAvailVram(c.io, c.allocator, pf_topo, tp_w, c.gpu_mem_util, 0);
    const dec_avail = computeMinAvailVram(c.io, c.allocator, dec_topo, tp_w, c.gpu_mem_util, 0);

    const pf_fixed_need = (pack_info.offloaded_weights_bytes -| emb_free) +| pf_est.scratch_bytes +| pf_est.per_slot_bytes;
    const dec_num_blks_est: usize = (q4_max_seq + 15) / 16 + 2;
    const dec_kv_blk_bytes_est: u64 = qwen4_runner.weights.computeKvBytesPerBlockTp(&pack_info.mc, eff_kv_mode, tp_w, want_dec_mtp);
    const dec_full_kv_est: u64 = @as(u64, dec_num_blks_est) * dec_kv_blk_bytes_est;
    const dec_non_kv_est: u64 = dec_est.per_slot_bytes -| dec_full_kv_est;
    const dec_resident_state_total: u64 = @as(u64, dec_max_seqs) * dec_est.per_slot_bytes;

    var dec_kv_res_tokens: u32 = if (c.kv_resident_tokens > 0)
        c.kv_resident_tokens
    else if (c.kv_host_tokens > 0 and qwen4_runner.weights.countLayerKinds(&pack_info.mc).qsa > 0)
        16_384
    else
        0;
    var dec_state_bytes: u64 = dec_resident_state_total;
    if (dec_kv_res_tokens > 0) {
        if (computeQwen4StreamSizingEx(&pack_info.mc, q4_max_seq, eff_kv_mode, tp_w, want_dec_mtp, want_dec_mtp, dec_kv_res_tokens, c.kv_host_tokens, dec_max_seqs)) |ss| {
            dec_state_bytes = ss.vram_bytes +| (@as(u64, dec_max_seqs) * dec_non_kv_est);
        } else {
            dec_kv_res_tokens = 0;
        }
    } else if (qwen4_runner.weights.countLayerKinds(&pack_info.mc).qsa > 0 and
        q4_max_seq >= 65_536 and
        (pack_info.full_weights_bytes +| dec_mtp_extra_w -| emb_free) +| dec_est.scratch_bytes +| dec_resident_state_total > dec_avail)
    {
        const auto_res: u32 = 16_384;
        if (computeQwen4StreamSizingEx(&pack_info.mc, q4_max_seq, eff_kv_mode, tp_w, want_dec_mtp, want_dec_mtp, auto_res, c.kv_host_tokens, dec_max_seqs)) |ss| {
            const stream_state_bytes = ss.vram_bytes +| (@as(u64, dec_max_seqs) * dec_non_kv_est);
            const mem_avail = qwen4_runner.qsa_kvstream.readLinuxMemAvailableBytes();
            const stream_headroom: u64 = (qwen4_runner.qsa_kvstream.Config{
                .num_qsa_layers = 1,
                .n_host_blocks = 1,
                .n_ring_slots = 64,
                .stage_cap_blocks = 1,
                .block_bytes = 64,
                .max_items = 64,
            }).host_headroom_bytes;
            const moe_host_est: u64 = full_moe_bytes * 2;
            const ple_ram_est: u64 = qwen4_runner.weights.estimateAutoPleRamBytes(pack_info.ple_ngram_bytes, full_moe_bytes);
            const ss_1 = computeQwen4StreamSizingEx(&pack_info.mc, q4_max_seq, eff_kv_mode, tp_w, want_dec_mtp, want_dec_mtp, auto_res, c.kv_host_tokens, 1) orelse ss;
            const host_fit = resolveQwen4StreamHostFit(
                mem_avail,
                ple_ram_est,
                emb_free,
                moe_host_est,
                c.kv_host_tokens,
                ss_1.host_mirror_bytes *| @as(u64, tp_w),
                stream_headroom,
                dec_max_seqs,
            );
            if (host_fit.allow and host_fit.max_slots >= dec_max_seqs and stream_state_bytes +| (64 * 1024 * 1024) < dec_resident_state_total) {
                dec_kv_res_tokens = auto_res;
                dec_state_bytes = stream_state_bytes;
                try out.print("[hix2-pd-local] auto-enabled qsa_kvstream on decode (resident={d}tok kv_cache={s} ctx={d} TP={d} saved_mb={d})\n", .{
                    dec_kv_res_tokens,
                    @tagName(eff_kv_mode),
                    q4_max_seq,
                    tp_w,
                    (dec_resident_state_total -| stream_state_bytes) / (1024 * 1024),
                });
            }
        }
    }
    const dec_fixed_need = (pack_info.offloaded_weights_bytes +| dec_mtp_extra_w -| emb_free) +| dec_est.scratch_bytes +| dec_state_bytes;
    const pf_moe_mb: usize = if (explicit_moe_mb) |m| m else blk: {
        if ((pack_info.full_weights_bytes -| emb_free) +| pf_est.scratch_bytes +| pf_est.per_slot_bytes <= pf_avail) break :blk 0;
        const room_mb: usize = @intCast((pf_avail -| pf_fixed_need -| (256 * 1024 * 1024)) / (1024 * 1024));
        const max_mb: usize = @intCast(full_moe_bytes / (1024 * 1024));
        break :blk std.math.clamp(room_mb, min_moe_pool_mb, @max(min_moe_pool_mb, max_mb));
    };
    const dec_moe_mb: usize = if (explicit_moe_mb) |m| m else blk: {
        if ((pack_info.full_weights_bytes +| dec_mtp_extra_w -| emb_free) +| dec_est.scratch_bytes +| dec_state_bytes <= dec_avail) break :blk 0;
        const room_mb: usize = @intCast((dec_avail -| dec_fixed_need -| (256 * 1024 * 1024)) / (1024 * 1024));
        const max_mb: usize = @intCast(full_moe_bytes / (1024 * 1024));
        break :blk std.math.clamp(room_mb, min_moe_pool_mb, @max(min_moe_pool_mb, max_mb));
    };

    var spill = try resolveSpillPaths(c.allocator, c.io, c.spill_dir);
    defer spill.deinit();
    const nvme_dir = try resolveEffectiveNvmeOffloadDir(c.io, c.moe_ssd_cache, c.nvme_offload_dir);
    const threshold = c.pd_threshold_tokens orelse local_sdma.DEFAULT_PD_LOCAL_THRESHOLD_TOKENS;

    try out.print(
        "[hix2-pd-local] init 2xTP={d} prefill_gpus={any} decode_gpus={any} max_seq_len={d} kv={s} threshold={d} pf_chunk={d} dec_chunk={d} pf_moe_mb={d} dec_moe_mb={d} dec_max_seqs={d} dec_kv_res={d} dec_spec={s}\n",
        .{ tp_w, c.gpu_ids[0..tp_w], c.gpu_ids[tp_w .. tp_w * 2], q4_max_seq, @tagName(eff_kv_mode), threshold, pf_chunk, dec_chunk, pf_moe_mb, dec_moe_mb, dec_max_seqs, dec_kv_res_tokens, @tagName(dec_spec_mode) },
    );
    try out.flush();

    var coord = try qwen4_pd_local.Qwen4PdLocalCoordinator.init(c.allocator, c.io, c.device, .{
        .tp_world = tp_w,
        .threshold_tokens = threshold,
        .hsaco_dir = c.hsaco_dir,
        .mem_kind = c.mem_kind,
        .pack_path = pfp,
        .topo = c.topo,
        .gpu_ids = c.gpu_ids,
        .prefill_cfg = .{
            .max_seq_len = q4_max_seq,
            .max_chunk = pf_chunk,
            .max_active_seqs = 1,
            .kv_blocks_per_layer = 0,
            .max_vram_snapshots = 0,
            .served_model_name = c.served_model_name,
            .ple_storage = .auto,
            .kv_mode = eff_kv_mode,
            .moe_offload_vram_mb = pf_moe_mb,
            .moe_offload_disk_path = if (pf_moe_mb > 0) spill.moe_path else null,
            .moe_ssd_cache_dir = if (pf_moe_mb > 0) nvme_dir else null,
            .moe_ssd_offload = if (c.moe_ssd_cache != null or c.nvme_offload_dir != null) true else null,
            .moe_lookahead = true,
            .no_vision = true,
            .host_embed = q4_host_embed,
            .enable_graphs = true,
            .enforce_zero_eager_decode = true,
            .enable_megakernel = false,
            .speculator_mode = .none,
            .moe_topk_override = c.moe_topk,
            .moe_token_alpha = c.moe_token_alpha,
            .moe_adaptive_skip = c.moe_adaptive_skip,
        },
        .decode_cfg = .{
            .max_seq_len = q4_max_seq,
            .max_chunk = dec_chunk,
            .max_active_seqs = dec_max_seqs,
            .kv_blocks_per_layer = 0,
            .max_vram_snapshots = if (dec_moe_mb > 0) 0 else 1,
            .served_model_name = c.served_model_name,
            .ple_storage = .auto,
            .kv_mode = eff_kv_mode,
            .kv_resident_tokens = dec_kv_res_tokens,
            .kv_host_tokens = if (dec_kv_res_tokens > 0) c.kv_host_tokens else 0,
            .moe_offload_vram_mb = dec_moe_mb,
            .moe_offload_disk_path = if (dec_moe_mb > 0) spill.moe_path else null,
            .moe_ssd_cache_dir = if (dec_moe_mb > 0) nvme_dir else null,
            .moe_ssd_offload = if (c.moe_ssd_cache != null or c.nvme_offload_dir != null) true else null,
            .moe_lookahead = true,
            .no_vision = c.no_vision,
            .host_embed = q4_host_embed,
            .enable_graphs = true,
            .enforce_zero_eager_decode = true,
            .enable_megakernel = true,
            .speculator_mode = dec_spec_mode,
            .mtp_model_path = if (want_dec_mtp) c.mtp_model_spec else null,
            .moe_topk_override = c.moe_topk,
            .moe_token_alpha = c.moe_token_alpha,
            .moe_adaptive_skip = c.moe_adaptive_skip,
        },
    });
    defer coord.deinit();

    try serveHttpWithModel(
        c,
        coord,
        null,
        coord.modelInfo().image_token_id,
        null,
        struct {
            fn log(cmn: CommonServeOpts, pd: *qwen4_pd_local.Qwen4PdLocalCoordinator, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const integ = ebpf_monitor.checkHostIntegrity(null, false);
                const vm_t = ebpf_monitor.snapshotTelemetry(cmn.io, cmn.allocator);
                try w.print(
                    "[hix2-serve] arch=qwen4_moe mode=pd_local model={s} tp={d}x2 layers={d} max_seq_len={d} kv={s} threshold={d} pf_chunk={d} dec_chunk={d} max_seqs={d} speculator={s} memlock_unlimited={} compact_unevictable={} evicted_ms={d}",
                    .{
                        cmn.served_model_name,
                        pd.tp_world,
                        pd.decode_eng.w.layers.len,
                        pd.decode_eng.cfg.max_seq_len,
                        @tagName(pd.decode_eng.cfg.kv_mode),
                        pd.threshold_tokens,
                        pd.prefill_eng.cfg.max_chunk,
                        pd.decode_eng.cfg.max_chunk,
                        pd.decode_eng.slots.len,
                        @tagName(pd.decode_eng.cfg.speculator_mode),
                        integ.memlock_unlimited,
                        integ.compact_unevictable_allowed,
                        vm_t.evicted_ms,
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

pub fn rejectExcludedModel(model_name: []const u8, out: anytype) !void {
    try out.print("Error: model '{s}' was excluded at build time via -Donly-models (rebuild without -Donly-models or add '{s}')\n", .{ model_name, model_name });
    return error.UnsupportedModelArchitecture;
}

pub fn runQwen4ServeOrLoopback(opts: Qwen4ServeOpts, out: anytype) !void {
    if (comptime !build_options.enable_qwen4) {
        return rejectExcludedModel("qwen4", out);
    } else return runQwen4ServeOrLoopbackImpl(opts, out);
}

fn runQwen4ServeOrLoopbackImpl(opts: Qwen4ServeOpts, out: anytype) !void {
    const c = opts.common;
    try rejectMistral5OnlyServeOpts(false, c.mtp_steps_explicit, out);
    const pfp = c.pack_file_path orelse {
        try out.print("Error: qwen4_moe serving requires --model <dir|repo|pack>\n", .{});
        return error.InvalidArgs;
    };
    if (c.pd_local) {
        return runQwen4PdLocalServe(opts, pfp, out);
    }
    if (c.pp_world > 1) {
        return runQwen4PipelineServe(opts, pfp, out);
    }
    if (c.tp_world == 0 or c.tp_world > abi.HIX2_TP_MAX_WORLD) {
        try out.print("Error: qwen4_moe supports TP=1..{d} via --gpus/--tp (got {d})\n", .{ abi.HIX2_TP_MAX_WORLD, c.tp_world });
        return error.InvalidArgs;
    }
    if (c.topo.num_gpus < c.tp_world or c.gpu_ids.len < c.tp_world) {
        try out.print("Error: qwen4_moe --gpus count {d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{
            c.tp_world,
            c.tp_world,
            c.topo.num_gpus,
            c.gpu_ids.len,
        });
        return error.InvalidArgs;
    }
    if (c.ram_budget_mb > 0 and c.ram_budget_mb < c.tp_world) {
        try out.print("Error: --ram-budget-mb ({d}) must be >= TP world size ({d})\n", .{ c.ram_budget_mb, c.tp_world });
        return error.InvalidArgs;
    }
    const q4_probe_chunk: u32 = 256;
    const q4_cu_count: u32 = if (c.topo.num_gpus > 0 and c.topo.gpus[0].simd_count > 0)
        @max(@as(u32, 1), c.topo.gpus[0].simd_count / 2)
    else
        72;
    const q4_gpu0_tgt: u32 = if (c.topo.num_gpus > 0) c.device.gfxTarget(c.topo.gpus[0].dev_idx) else 0;
    const q4_is_rdna1: bool = (q4_gpu0_tgt >= 100100 and q4_gpu0_tgt < 100300);
    // RDNA1 TP>=4 with MoE offload benefits from 3072-token chunks to amortize PCIe cold misses across more tokens.
    const q4_eff_cu_count: u32 = if (q4_is_rdna1 and c.tp_world >= 4) @max(q4_cu_count, 54) else q4_cu_count;
    const q4_chunk_env: u32 = if (std.c.getenv("HIX2_QWEN4_PREFILL_CHUNK")) |raw|
        std.math.clamp(std.fmt.parseInt(u32, std.mem.sliceTo(raw, 0), 10) catch 0, 256, 8192)
    else if (c.prefill_chunk_opt) |pc|
        @intCast(std.math.clamp(pc, 256, 4096))
    else
        0;
    const want_q4_solospec: bool = (c.speculator_mode == .solospec) or (c.speculator_mode == .auto and c.solospec_adapter_spec != null);
    const want_q4_df2: bool = (c.speculator_mode == .dflash2);
    const df2_spec_path: ?[]const u8 = c.dflash2_model_spec orelse c.mtp_model_spec;
    var pack_info = try qwen4_runner.weights.readPackVramInfoEx(c.allocator, pfp, c.tp_world, c.no_vision);
    const q4_has_wmma_i8: bool = arch_spec.specForGfxTarget(q4_gpu0_tgt).has_wmma_i8;
    const q4_gpu0_vram_budget: u64 = if (c.topo.num_gpus > 0 and c.topo.gpus[0].vram_bytes > 0)
        @intFromFloat(@as(f64, @floatFromInt(c.topo.gpus[0].vram_bytes)) * c.gpu_mem_util)
    else
        0;
    const q4_explicit_offload: bool = ((c.moe_offload_pct orelse 0) > 0);
    const q4_rdna1_tp2_offload_2k: bool = q4_is_rdna1 and c.tp_world == 2 and q4_chunk_env == 0 and
        pack_info.offloaded_weights_bytes < pack_info.full_weights_bytes and c.no_vision;
    const q4_rdna3_tp1_1536_eligible: bool = q4_has_wmma_i8 and c.tp_world == 1 and q4_chunk_env == 0 and
        c.no_vision and !q4_explicit_offload and
        q4_gpu0_vram_budget >= 16 * @as(u64, 1024 * 1024 * 1024);
    const q4_target_chunk: u32 = if (q4_chunk_env > 0)
        q4_chunk_env
    else if (q4_rdna1_tp2_offload_2k)
        2048
    else if (q4_rdna3_tp1_1536_eligible)
        1536
    else
        selectQwen4PrefillChunk(q4_eff_cu_count, c.tp_world, 0, 0, 0);
    pack_info.mc.moe_topk_override = c.moe_topk;
    pack_info.mc.moe_token_alpha = c.moe_token_alpha;
    pack_info.mc.validateMoeTopkOverride() catch {
        try out.print(
            "Error: --moe-topk={d} is unsupported for this model (expected 1..{d}, n_routed_experts={d})\n",
            .{ pack_info.mc.activeMoeTopk(), model_config.MAX_MOE_TOPK_SUPPORTED, pack_info.mc.n_routed_experts },
        );
        return error.InvalidArgs;
    };
    const want_q4_mtp: bool = (!want_q4_solospec and !want_q4_df2) and (c.speculator_mode == .auto or c.speculator_mode == .mtp) and
        (c.mtp_model_spec != null or pack_info.has_mtp);
    if (c.speculator_mode == .solospec and c.solospec_adapter_spec == null) {
        try out.print("Error: --speculator solospec requires --solospec-adapter <dir>\n", .{});
        return error.MissingSoloSpecAdapter;
    }
    if (want_q4_df2 and df2_spec_path == null) {
        try out.print("Error: --speculator dflash2 requires --dflash2-model <dir|file>\n", .{});
        return error.MissingDFlash2Weights;
    }
    if (c.speculator_mode == .dspark) {
        try out.print("Error: --speculator dspark is only supported on Inkling-2-Mini (use auto, mtp, dflash2, solospec, or none on qwen4_moe)\n", .{});
        return error.UnsupportedSpeculator;
    }
    if (c.speculator_mode == .dspine or c.speculator_mode == .dspine2) {
        try out.print("Error: --speculator {s} GPU drafter runtime is not yet enabled on qwen4_moe (config/loader + HIX2-KIR zero-sync hooks are wired in src/spec/dspine.zig)\n", .{@tagName(c.speculator_mode)});
        return error.UnsupportedSpeculator;
    }
    if (c.speculator_mode == .mtp and !want_q4_mtp) {
        try out.print("Error: --speculator mtp requested but pack has no mtp.* entries and --mtp-model was not supplied\n", .{});
        return error.MissingMtpWeights;
    }
    const solospec_mask_tok: ?u32 = if (want_q4_solospec)
        qwen4_runner.weights.resolveSoloSpecMaskTokenId(c.allocator, c.io, pfp, c.tokenizer_path)
    else
        null;
    var df2_extra = qwen4_runner.Qwen4VramEstimate{
        .weights_bytes = 0,
        .per_slot_bytes = 0,
        .scratch_bytes = 0,
    };
    const df2_init_chunk: u32 = if (q4_rdna3_tp1_1536_eligible) 768 else q4_target_chunk;
    if (want_q4_df2) {
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &df2_extra, pfp, 4096, df2_init_chunk, c.tp_world, df2_spec_path);
    }
    if (want_q4_solospec) {
        try qwen4_runner.weights.addSoloSpecVramEstimate(c.allocator, c.io, &df2_extra, &pack_info.mc, c.tp_world, c.solospec_adapter_spec, c.solospec_litetree, c.solospec_block);
    }
    const q4_steer_vram: u64 = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            qwen4_types.glpHookTable(&pack_info.mc),
            pack_info.mc.num_hidden_layers,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;
    df2_extra.scratch_bytes +|= q4_steer_vram;
    const min_moe_pool_bytes = pack_info.minMoePoolBytes();
    const explicit_moe_mb: ?usize = if (c.moe_offload_pct) |pct|
        computeQwen4MoeOffloadBudget(&pack_info.mc, pack_info.full_weights_bytes, pack_info.offloaded_weights_bytes, pct, min_moe_pool_bytes)
    else
        null;
    const eff_base_weights: u64 = if (explicit_moe_mb) |mb|
        (if (mb > 0) pack_info.offloaded_weights_bytes +| @as(u64, mb) * 1024 * 1024 else pack_info.full_weights_bytes)
    else
        pack_info.full_weights_bytes;
    const need_pre_avail = opts.auto_kv_mode or (c.max_seq_len_opt == null);
    const pre_avail: u64 = if (need_pre_avail) blk_pa: {
        const probe_kv: kv_conv_pager.KvCacheMode = if (opts.auto_kv_mode) .int8_per32 else opts.kv_cache_mode;
        const min_est = try qwen4_runner.weights.estimateServingVramFromConfig(
            &pack_info.mc,
            eff_base_weights,
            4096,
            q4_probe_chunk,
            probe_kv,
            c.tp_world,
            want_q4_mtp,
        );
        const min_fixed = min_est.scratch_bytes +| df2_extra.scratch_bytes +| min_est.per_slot_bytes +| df2_extra.per_slot_bytes;
        const min_full = min_est.weights_bytes +| df2_extra.weights_bytes +| min_fixed;
        const min_off_w = pack_info.offloaded_weights_bytes +|
            (min_est.weights_bytes -| eff_base_weights) +|
            df2_extra.weights_bytes;
        const min_wait = if (explicit_moe_mb == null and pack_info.offloaded_weights_bytes < pack_info.full_weights_bytes)
            @min(min_full, min_off_w +| min_fixed +| @max(@as(u64, 512 * 1024 * 1024), min_moe_pool_bytes))
        else
            min_full;
        break :blk_pa computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(c.tp_world), c.gpu_mem_util, min_wait);
    } else 0;
    const auto_probe_weights: u64 = if (need_pre_avail and explicit_moe_mb == null and
        pack_info.offloaded_weights_bytes < pack_info.full_weights_bytes)
    blk_ap: {
        const emb_free: u64 = if (c.host_embed_opt != @as(?bool, false)) pack_info.embed_bytes else 0;
        const hc_free: u64 = if (q4_hc_shard_opt_pre: {
            break :q4_hc_shard_opt_pre if (qwen4HcShardOverride()) |ov| ov else false;
        }) pack_info.hc_shard_savings_bytes else 0;
        const min_full_est = try qwen4_runner.weights.estimateServingVramFromConfig(
            &pack_info.mc,
            pack_info.full_weights_bytes,
            4096,
            q4_probe_chunk,
            if (opts.auto_kv_mode) .int8_per32 else opts.kv_cache_mode,
            c.tp_world,
            want_q4_mtp,
        );
        const min_full_vram = (min_full_est.weights_bytes -| emb_free -| hc_free) +|
            min_full_est.scratch_bytes +| df2_extra.scratch_bytes +|
            min_full_est.per_slot_bytes +| df2_extra.per_slot_bytes +| df2_extra.weights_bytes;
        if (min_full_vram > pre_avail) {
            // 100% resident cannot fit even at 4K -> size auto KV/max_seq against the offloaded
            // footprint + target MoE pool (rather than dropping to a hardcoded 32K fallback).
            const moe_target_pool = @max(@as(u64, 2048 * 1024 * 1024), min_moe_pool_bytes);
            break :blk_ap @min(
                eff_base_weights,
                (pack_info.offloaded_weights_bytes -| emb_free) +| moe_target_pool,
            );
        }
        break :blk_ap eff_base_weights;
    } else eff_base_weights;
    const q4_auto_plan_chunk: u32 = resolveQwen4PlanningChunk(
        q4_target_chunk,
        q4_rdna3_tp1_1536_eligible,
        q4_eff_cu_count,
        c.tp_world,
        pre_avail,
        auto_probe_weights < eff_base_weights or (explicit_moe_mb orelse 0) > 0,
    );
    if (want_q4_df2 and q4_auto_plan_chunk != df2_init_chunk) {
        df2_extra = .{
            .weights_bytes = 0,
            .per_slot_bytes = 0,
            .scratch_bytes = q4_steer_vram,
        };
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &df2_extra, pfp, 4096, q4_auto_plan_chunk, c.tp_world, df2_spec_path);
    }
    const eff_kv_mode: kv_conv_pager.KvCacheMode = if (opts.auto_kv_mode)
        resolveQwen4AutoKvMode(
            &pack_info.mc,
            auto_probe_weights,
            pre_avail,
            q4_auto_plan_chunk,
            c.max_active_seqs,
            c.max_seq_len_opt,
            c.kv_resident_tokens,
            c.tp_world,
            want_q4_mtp,
            df2_extra.weights_bytes,
            df2_extra.per_slot_bytes,
            df2_extra.scratch_bytes,
        )
    else
        opts.kv_cache_mode;
    const q4_max_seq: u32 = if (c.max_seq_len_opt) |exp_seq|
        @intCast(exp_seq)
    else
        resolveQwen4AutoMaxSeq(
            &pack_info.mc,
            auto_probe_weights,
            pre_avail,
            q4_auto_plan_chunk,
            c.max_active_seqs,
            eff_kv_mode,
            c.tp_world,
            want_q4_mtp,
            df2_extra.weights_bytes,
            df2_extra.per_slot_bytes,
            df2_extra.scratch_bytes,
        );
    var q4_est_full = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        q4_max_seq,
        q4_probe_chunk,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
    );
    var q4_est_512 = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        q4_max_seq,
        512,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
    );
    var q4_est_off = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.offloaded_weights_bytes,
        q4_max_seq,
        q4_probe_chunk,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
    );
    if (want_q4_df2) {
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &q4_est_full, pfp, q4_max_seq, q4_probe_chunk, c.tp_world, df2_spec_path);
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &q4_est_512, pfp, q4_max_seq, 512, c.tp_world, df2_spec_path);
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &q4_est_off, pfp, q4_max_seq, q4_probe_chunk, c.tp_world, df2_spec_path);
    }
    if (want_q4_solospec) {
        try qwen4_runner.weights.addSoloSpecVramEstimate(c.allocator, c.io, &q4_est_full, &pack_info.mc, c.tp_world, c.solospec_adapter_spec, c.solospec_litetree, c.solospec_block);
        try qwen4_runner.weights.addSoloSpecVramEstimate(c.allocator, c.io, &q4_est_512, &pack_info.mc, c.tp_world, c.solospec_adapter_spec, c.solospec_litetree, c.solospec_block);
        try qwen4_runner.weights.addSoloSpecVramEstimate(c.allocator, c.io, &q4_est_off, &pack_info.mc, c.tp_world, c.solospec_adapter_spec, c.solospec_litetree, c.solospec_block);
    }
    if (q4_steer_vram > 0) {
        q4_est_full.scratch_bytes +|= q4_steer_vram;
        q4_est_512.scratch_bytes +|= q4_steer_vram;
        q4_est_off.scratch_bytes +|= q4_steer_vram;
    }
    const q4_per_tok_scratch: u64 = (q4_est_512.scratch_bytes -| q4_est_full.scratch_bytes) / 256;
    const q4_base_scratch: u64 = q4_est_full.scratch_bytes -| (256 * q4_per_tok_scratch);
    const base_off_weights = q4_est_off.weights_bytes;
    var eff_kv_resident_tokens: u32 = if (c.kv_resident_tokens > 0)
        c.kv_resident_tokens
    else if (c.kv_host_tokens > 0 and qwen4_runner.weights.countLayerKinds(&pack_info.mc).qsa > 0)
        16_384
    else
        0;
    const q4_num_blocks_per_seq_est: usize = (q4_max_seq + 15) / 16 + 2;
    const q4_kv_blk_bytes_est: u64 = qwen4_runner.weights.computeKvBytesPerBlockTp(&pack_info.mc, eff_kv_mode, c.tp_world, want_q4_mtp);
    const q4_full_kv_est: u64 = @as(u64, q4_num_blocks_per_seq_est) * q4_kv_blk_bytes_est;
    const q4_non_kv_est: u64 = q4_est_full.per_slot_bytes -| q4_full_kv_est;
    const has_q4_spec_verify: bool = (want_q4_mtp or want_q4_df2 or want_q4_solospec);
    const q4_init_stream = computeQwen4StreamSizingEx(
        &pack_info.mc,
        q4_max_seq,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
        has_q4_spec_verify,
        eff_kv_resident_tokens,
        c.kv_host_tokens,
        c.max_active_seqs,
    );
    const init_fixed_overflow: u64 = if (q4_init_stream) |ss| ss.vram_bytes +| q4_non_kv_est else q4_est_full.per_slot_bytes;
    const q4_init_target_scratch: u64 = q4_base_scratch + @as(u64, q4_target_chunk) * q4_per_tok_scratch;
    const init_raw_fixed_ovh = @max(q4_est_full.scratch_bytes, q4_init_target_scratch) +| init_fixed_overflow;
    const min_moe_pool: u64 = @max(@as(u64, 512 * 1024 * 1024), min_moe_pool_bytes);
    const probe_wait_full = if (c.host_embed_opt == @as(?bool, true))
        (q4_est_full.weights_bytes -| pack_info.embed_bytes) +| init_raw_fixed_ovh
    else
        q4_est_full.weights_bytes +| init_raw_fixed_ovh;
    const probe_wait_off = if (c.host_embed_opt == @as(?bool, true))
        (base_off_weights -| pack_info.embed_bytes) +| init_raw_fixed_ovh +| min_moe_pool
    else
        base_off_weights +| init_raw_fixed_ovh +| min_moe_pool;
    const wait_target = if (explicit_moe_mb) |mb|
        (if (mb > 0) (if (c.host_embed_opt == @as(?bool, true)) (base_off_weights -| pack_info.embed_bytes) else base_off_weights) +| init_raw_fixed_ovh +| (@as(u64, mb) * 1024 * 1024) else probe_wait_full)
    else if (base_off_weights < q4_est_full.weights_bytes)
        @min(probe_wait_full, probe_wait_off)
    else
        probe_wait_full;
    const q4_avail_vram = computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(c.tp_world), c.gpu_mem_util, wait_target);
    const q4_plan_emb_free: u64 = if (c.host_embed_opt != @as(?bool, false)) pack_info.embed_bytes else 0;
    const q4_plan_rem_vram: u64 = q4_avail_vram -| ((q4_est_full.weights_bytes -| q4_plan_emb_free) +| init_fixed_overflow);
    const q4_need_1536_sc: u64 = q4_base_scratch +| @as(u64, 1536) * q4_per_tok_scratch;
    const q4_plan_chunk: u32 = resolveQwen4PlanningChunk(
        q4_target_chunk,
        q4_rdna3_tp1_1536_eligible,
        q4_eff_cu_count,
        c.tp_world,
        q4_avail_vram,
        ((explicit_moe_mb orelse 0) > 0) or (q4_plan_rem_vram < q4_need_1536_sc),
    );
    const q4_target_scratch: u64 = q4_base_scratch + @as(u64, q4_plan_chunk) * q4_per_tok_scratch;
    const q4_hc_shard_override = qwen4HcShardOverride();
    var q4_stream_sizing = q4_init_stream;
    var fixed_overflow_state: u64 = init_fixed_overflow;
    const q4_mem_avail = qwen4_runner.qsa_kvstream.readLinuxMemAvailableBytes();
    const est_moe_host_off: u64 = q4_est_full.weights_bytes -| base_off_weights;
    const est_ple_ram_off: u64 = qwen4_runner.weights.estimateAutoPleRamBytes(pack_info.ple_ngram_bytes, est_moe_host_off);
    const q4_allow_offload_host_embed: bool = if (q4_mem_avail) |avail_ram|
        avail_ram >= est_ple_ram_off +| pack_info.embed_bytes +| est_moe_host_off +| (@as(u64, 4) * 1024 * 1024 * 1024)
    else
        true;
    var placement = resolveQwen4PlacementPlan(.{
        .avail_vram = q4_avail_vram,
        .full_weights_bytes = q4_est_full.weights_bytes,
        .offloaded_weights_bytes = base_off_weights,
        .embed_bytes = pack_info.embed_bytes,
        .hc_shard_savings_bytes = pack_info.hc_shard_savings_bytes,
        .fixed_overflow_state = fixed_overflow_state,
        .min_probe_scratch = q4_est_full.scratch_bytes,
        .target_scratch = q4_target_scratch,
        .base_scratch = q4_base_scratch,
        .per_tok_scratch = q4_per_tok_scratch,
        .target_chunk = q4_plan_chunk,
        .cu_count = q4_eff_cu_count,
        .tp_world = c.tp_world,
        .host_embed_opt = c.host_embed_opt,
        .hc_shard_opt = q4_hc_shard_override,
        .explicit_moe_mb = explicit_moe_mb,
        .allow_offload_host_embed = q4_allow_offload_host_embed,
    });
    const q4_stream_headroom: u64 = (qwen4_runner.qsa_kvstream.Config{
        .num_qsa_layers = 1,
        .n_host_blocks = 1,
        .n_ring_slots = 64,
        .stage_cap_blocks = 1,
        .block_bytes = 64,
        .max_items = 64,
    }).host_headroom_bytes;

    // On tight VRAM (e.g. 8 GiB TP=4 at 262K), All-VRAM QSA KV forces MoE offload or OOM;
    // auto-enable qsa_kvstream (16K resident ring + host mirror) only when it unlocks full
    // residency or prevents MoE-offload OOM AND host MemAvailable can fit at least 1 mirror slot.
    const q4_pool_pct_env: ?u64 = if (std.c.getenv("HIX2_QWEN4_AUTO_POOL_PCT")) |raw|
        std.math.clamp(std.fmt.parseInt(u64, std.mem.sliceTo(raw, 0), 10) catch 90, 25, 95)
    else
        null;
    var q4_stream_max_seqs_cap: ?usize = null;
    if (eff_kv_resident_tokens == 0 and qwen4_runner.weights.countLayerKinds(&pack_info.mc).qsa > 0 and
        placement.full_weights_bytes +| placement.fixed_overhead_bytes > q4_avail_vram)
    {
        const auto_res: u32 = 16_384;
        if (computeQwen4StreamSizingEx(&pack_info.mc, q4_max_seq, eff_kv_mode, c.tp_world, want_q4_mtp, has_q4_spec_verify, auto_res, c.kv_host_tokens, 1)) |ss_auto| {
            const auto_ovh = ss_auto.vram_bytes +| q4_non_kv_est;
            const auto_pl = resolveQwen4PlacementPlan(.{
                .avail_vram = q4_avail_vram,
                .full_weights_bytes = q4_est_full.weights_bytes,
                .offloaded_weights_bytes = base_off_weights,
                .embed_bytes = pack_info.embed_bytes,
                .hc_shard_savings_bytes = pack_info.hc_shard_savings_bytes,
                .fixed_overflow_state = auto_ovh,
                .min_probe_scratch = q4_est_full.scratch_bytes,
                .target_scratch = q4_target_scratch,
                .base_scratch = q4_base_scratch,
                .per_tok_scratch = q4_per_tok_scratch,
                .target_chunk = q4_plan_chunk,
                .cu_count = q4_eff_cu_count,
                .tp_world = c.tp_world,
                .host_embed_opt = c.host_embed_opt,
                .hc_shard_opt = q4_hc_shard_override,
                .explicit_moe_mb = explicit_moe_mb,
                .allow_offload_host_embed = q4_allow_offload_host_embed,
            });
            const auto_full_fits = (auto_pl.full_weights_bytes +| auto_pl.fixed_overhead_bytes <= q4_avail_vram);
            const auto_moe_host: u64 = if (auto_full_fits) 0 else (auto_pl.full_weights_bytes -| auto_pl.offloaded_weights_bytes);
            const auto_host_emb: u64 = if (auto_pl.host_embed) pack_info.embed_bytes else 0;
            const auto_ple_ram: u64 = qwen4_runner.weights.estimateAutoPleRamBytes(pack_info.ple_ngram_bytes, auto_moe_host);
            const host_fit = resolveQwen4StreamHostFit(
                q4_mem_avail,
                auto_ple_ram,
                auto_host_emb,
                auto_moe_host,
                c.kv_host_tokens,
                ss_auto.host_mirror_bytes,
                q4_stream_headroom,
                1,
            );
            const base_off_can_fit = (explicit_moe_mb == null) and
                resolveAutoOffloadExWithPct(
                    q4_avail_vram,
                    placement.full_weights_bytes,
                    placement.offloaded_weights_bytes,
                    placement.fixed_overhead_bytes,
                    perRankRamBudgetMb(c.ram_budget_mb, c.tp_world),
                    min_moe_pool,
                    60,
                ).can_fit;
            const stream_expands_moe = !auto_full_fits and
                (placement.offloaded_weights_bytes < placement.full_weights_bytes) and
                (explicit_moe_mb == null) and
                (q4_max_seq >= 65_536) and
                (q4_full_kv_est > ss_auto.vram_bytes +| (64 * 1024 * 1024));
            const auto_off_can_fit = (explicit_moe_mb == null) and
                resolveAutoOffloadExWithPct(
                    q4_avail_vram,
                    auto_pl.full_weights_bytes,
                    auto_pl.offloaded_weights_bytes,
                    auto_pl.fixed_overhead_bytes,
                    perRankRamBudgetMb(c.ram_budget_mb, c.tp_world),
                    min_moe_pool,
                    90,
                ).can_fit;
            if (host_fit.allow and (auto_full_fits or (!base_off_can_fit and auto_off_can_fit) or (stream_expands_moe and auto_off_can_fit))) {
                eff_kv_resident_tokens = auto_res;
                // Clamp stream ring sizing to the concurrent seqs that actually fit in VRAM+RAM
                // rather than raw DEFAULT_MAX_ACTIVE_SEQS (8), freeing the surplus directly into MoE VRAM.
                const est_pool_pct: u64 = q4_pool_pct_env orelse if (c.max_active_seqs == 1) @as(u64, 95) else 92;
                const est_off = if (explicit_moe_mb) |mb|
                    resolveExplicitMoeOffload(q4_avail_vram, auto_pl.full_weights_bytes, auto_pl.offloaded_weights_bytes, auto_pl.fixed_overhead_bytes, perRankRamBudgetMb(c.ram_budget_mb, c.tp_world), mb)
                else
                    resolveAutoOffloadExWithPct(q4_avail_vram, auto_pl.full_weights_bytes, auto_pl.offloaded_weights_bytes, auto_pl.fixed_overhead_bytes, perRankRamBudgetMb(c.ram_budget_mb, c.tp_world), min_moe_pool, est_pool_pct);
                const est_w_active = if (est_off.moe_offload_vram_mb > 0)
                    auto_pl.offloaded_weights_bytes +| (@as(u64, est_off.moe_offload_vram_mb) * 1024 * 1024)
                else
                    auto_pl.full_weights_bytes;
                var est_max_seqs = computeQwen4MaxSlotsEx(
                    &pack_info.mc,
                    q4_est_full.per_slot_bytes,
                    q4_avail_vram -| (est_w_active +| q4_target_scratch),
                    q4_max_seq,
                    eff_kv_mode,
                    c.tp_world,
                    want_q4_mtp,
                    has_q4_spec_verify,
                    eff_kv_resident_tokens,
                    c.kv_host_tokens,
                    c.max_active_seqs,
                );
                if (c.kv_host_tokens == 0) {
                    const est_moe_host: u64 = if (est_off.moe_offload_vram_mb > 0) (auto_pl.full_weights_bytes -| auto_pl.offloaded_weights_bytes) else 0;
                    const est_host_emb: u64 = if (auto_pl.host_embed) pack_info.embed_bytes else 0;
                    const est_ple_ram: u64 = qwen4_runner.weights.estimateAutoPleRamBytes(pack_info.ple_ngram_bytes, est_moe_host);
                    const est_hfit = resolveQwen4StreamHostFit(
                        q4_mem_avail,
                        est_ple_ram,
                        est_host_emb,
                        est_moe_host,
                        0,
                        ss_auto.host_mirror_bytes,
                        q4_stream_headroom,
                        est_max_seqs,
                    );
                    if (est_hfit.allow) est_max_seqs = @min(est_max_seqs, est_hfit.max_slots);
                }
                q4_stream_max_seqs_cap = est_max_seqs;
                q4_stream_sizing = computeQwen4StreamSizingEx(&pack_info.mc, q4_max_seq, eff_kv_mode, c.tp_world, want_q4_mtp, has_q4_spec_verify, eff_kv_resident_tokens, c.kv_host_tokens, est_max_seqs);
                fixed_overflow_state = (q4_stream_sizing orelse ss_auto).vram_bytes +| q4_non_kv_est;
                placement = resolveQwen4PlacementPlan(.{
                    .avail_vram = q4_avail_vram,
                    .full_weights_bytes = q4_est_full.weights_bytes,
                    .offloaded_weights_bytes = base_off_weights,
                    .embed_bytes = pack_info.embed_bytes,
                    .hc_shard_savings_bytes = pack_info.hc_shard_savings_bytes,
                    .fixed_overflow_state = fixed_overflow_state,
                    .min_probe_scratch = q4_est_full.scratch_bytes,
                    .target_scratch = q4_target_scratch,
                    .base_scratch = q4_base_scratch,
                    .per_tok_scratch = q4_per_tok_scratch,
                    .target_chunk = q4_plan_chunk,
                    .cu_count = q4_eff_cu_count,
                    .tp_world = c.tp_world,
                    .host_embed_opt = c.host_embed_opt,
                    .hc_shard_opt = q4_hc_shard_override,
                    .explicit_moe_mb = explicit_moe_mb,
                    .allow_offload_host_embed = q4_allow_offload_host_embed,
                });
                try out.print("[hix2-serve] qwen4 auto-enabled qsa_kvstream (resident={d}tok kv_cache={s} ctx={d} TP={d})\n", .{
                    eff_kv_resident_tokens,
                    @tagName(eff_kv_mode),
                    q4_max_seq,
                    c.tp_world,
                });
            }
        }
    }
    const full_w = placement.full_weights_bytes;
    const off_weights = placement.offloaded_weights_bytes;
    const fixed_overhead = placement.fixed_overhead_bytes;
    const per_rank_ram_mb = perRankRamBudgetMb(c.ram_budget_mb, c.tp_world);
    const q4_auto_pool_pct: u64 = q4_pool_pct_env orelse if (q4_stream_sizing != null)
        (if (c.max_active_seqs == 1) @as(u64, 95) else 92)
    else if (c.tp_world >= 2 or c.max_active_seqs == 1)
        85
    else
        60;
    const offload_plan = if (explicit_moe_mb) |mb|
        resolveExplicitMoeOffload(q4_avail_vram, full_w, off_weights, fixed_overhead, per_rank_ram_mb, mb)
    else
        resolveAutoOffloadExWithPct(q4_avail_vram, full_w, off_weights, fixed_overhead, per_rank_ram_mb, min_moe_pool, q4_auto_pool_pct);
    if (!offload_plan.can_fit) {
        try out.print(
            "Error: insufficient VRAM for Qwen4 context={d} tp={d} (need >= {d} MiB/GPU, budget={d} MiB at util={d:.2}); pass --max-seq-len <n>\n",
            .{
                q4_max_seq,
                c.tp_world,
                wait_target / (1024 * 1024),
                q4_avail_vram / (1024 * 1024),
                c.gpu_mem_util,
            },
        );
        return error.OutOfMemory;
    }
    const non_inc_env_set = (std.c.getenv("HIX2_MOE_NON_INCLUSIVE") != null);
    const moe_non_inclusive_opt: ?bool = if (!non_inc_env_set and offload_plan.moe_offload_vram_mb > 0 and c.spill_dir == null and c.moe_ssd_cache == null and c.nvme_offload_dir == null) blk_inc: {
        const offloaded_experts = full_w -| off_weights;
        const host_emb_b: u64 = if (placement.host_embed) pack_info.embed_bytes else 0;
        const ple_ram_b: u64 = qwen4_runner.weights.estimateAutoPleRamBytes(pack_info.ple_ngram_bytes, offloaded_experts);
        const kv_mirror_b: u64 = if (q4_stream_sizing) |ss| ss.host_mirror_bytes *| @as(u64, c.tp_world) else 0;
        const inc_ram_total: u64 = (offloaded_experts *| @as(u64, c.tp_world)) +| ple_ram_b +| host_emb_b +| kv_mirror_b +| (@as(u64, 16) * 1024 * 1024 * 1024);
        const ram_budget_ok = (offload_plan.moe_offload_ram_mb == 0) or (@as(u64, offload_plan.moe_offload_ram_mb) * 1024 * 1024 >= offloaded_experts);
        const host_avail_ok = if (q4_mem_avail) |avail| avail >= inc_ram_total else false;
        break :blk_inc if (ram_budget_ok and host_avail_ok) false else null;
    } else null;
    if (moe_non_inclusive_opt == @as(?bool, false)) {
        try out.print("[hix2-serve] qwen4 auto-enabled inclusive MoE RAM backing (zero D2H eviction + dual-stage prefill)\n", .{});
    }
    if (offload_plan.moe_offload_vram_mb > 0 and offload_plan.moe_offload_ram_mb > 0 and c.spill_dir == null and c.moe_ssd_cache == null and c.nvme_offload_dir == null) {
        const non_inc = moe_non_inclusive_opt orelse util_mod.env.isMoeNonInclusiveEnabled();
        const q4_min_slots = @max(@as(usize, 1), @as(usize, @intCast(pack_info.mc.allocMoeTopk())));
        const offloaded_experts = full_w -| off_weights;
        const needed_ram = (try qwen4_runner.weights.computePackColdRamNoSpillBytes(
            c.allocator,
            pfp,
            &pack_info.mc,
            c.tp_world,
            offload_plan.moe_offload_vram_mb,
            q4_min_slots,
            non_inc,
        )) orelse try requiredMoeOffloadRamBytesPlanned(
            c.allocator,
            offloaded_experts,
            offload_plan.moe_offload_vram_mb,
            null,
            pack_info.mc.num_hidden_layers,
            pack_info.mc.n_routed_experts,
            q4_min_slots,
            non_inc,
        );
        if (@as(u64, offload_plan.moe_offload_ram_mb) * 1024 * 1024 < needed_ram) {
            try out.print(
                "Error: MoE offload RAM share ({d} MiB/rank) is smaller than cold offloaded experts ({d} MiB/rank) and --spill-dir is unset; increase --ram-budget-mb or pass --spill-dir <dir>\n",
                .{ offload_plan.moe_offload_ram_mb, needed_ram / (1024 * 1024) },
            );
            return error.InvalidArgs;
        }
    }
    const eff_kv_offload_ram_mb: usize = if (eff_kv_resident_tokens > 0) 0 else offload_plan.kv_offload_ram_mb;
    var spill = if (c.spill_dir != null and (eff_kv_offload_ram_mb > 0 or offload_plan.moe_offload_vram_mb > 0))
        try resolveSpillPaths(c.allocator, c.io, c.spill_dir)
    else
        SpillPaths{ .allocator = c.allocator };
    defer spill.deinit();

    const q4_weights_active = if (offload_plan.moe_offload_vram_mb > 0)
        off_weights + @as(u64, offload_plan.moe_offload_vram_mb) * 1024 * 1024
    else
        full_w;
    const q4_fixed = q4_weights_active + q4_target_scratch;
    const q4_num_blocks_per_seq: usize = q4_num_blocks_per_seq_est;
    const q4_kv_blk_bytes: u64 = q4_kv_blk_bytes_est;
    const q4_full_kv_per_slot: u64 = q4_full_kv_est;
    const q4_non_kv_per_slot: u64 = q4_non_kv_est;
    const q4_avail_state: u64 = q4_avail_vram -| q4_fixed;
    var q4_max_seqs: usize = computeQwen4MaxSlotsEx(
        &pack_info.mc,
        q4_est_full.per_slot_bytes,
        q4_avail_state,
        q4_max_seq,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
        has_q4_spec_verify,
        eff_kv_resident_tokens,
        c.kv_host_tokens,
        c.max_active_seqs,
    );
    if (q4_stream_max_seqs_cap) |cap_s| {
        q4_max_seqs = @min(q4_max_seqs, cap_s);
    }
    if (eff_kv_resident_tokens > 0 and c.kv_host_tokens == 0) {
        if (computeQwen4StreamSizingEx(&pack_info.mc, q4_max_seq, eff_kv_mode, c.tp_world, want_q4_mtp, has_q4_spec_verify, eff_kv_resident_tokens, 0, 1)) |ss_1| {
            const final_moe_host: u64 = if (offload_plan.moe_offload_vram_mb > 0) (full_w -| off_weights) else 0;
            const final_host_emb: u64 = if (placement.host_embed) pack_info.embed_bytes else 0;
            const final_ple_ram: u64 = qwen4_runner.weights.estimateAutoPleRamBytes(pack_info.ple_ngram_bytes, final_moe_host);
            const fit_host = resolveQwen4StreamHostFit(
                q4_mem_avail,
                final_ple_ram,
                final_host_emb,
                final_moe_host,
                0,
                ss_1.host_mirror_bytes,
                q4_stream_headroom,
                q4_max_seqs,
            );
            if (fit_host.allow) {
                q4_max_seqs = @min(q4_max_seqs, fit_host.max_slots);
            }
        }
    }
    q4_stream_sizing = computeQwen4StreamSizingEx(
        &pack_info.mc,
        q4_max_seq,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
        has_q4_spec_verify,
        eff_kv_resident_tokens,
        c.kv_host_tokens,
        q4_max_seqs,
    );
    const q4_use_shared_kv_pool: bool = (c.tp_world >= 2 or c.max_active_seqs > 4);
    const q4_min_state_est: u64 = if (q4_stream_sizing) |ss|
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| ss.vram_bytes
    else if (q4_use_shared_kv_pool)
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| q4_full_kv_per_slot
    else
        @as(u64, q4_max_seqs) * q4_est_full.per_slot_bytes;
    const q4_rem_vram: u64 = q4_avail_vram -| (q4_weights_active + q4_min_state_est);
    const q4_chunk: u32 = selectQwen4RuntimePrefillChunk(
        q4_eff_cu_count,
        c.tp_world,
        q4_avail_vram,
        q4_rem_vram,
        q4_base_scratch,
        q4_per_tok_scratch,
        offload_plan.moe_offload_vram_mb,
        resolveQwen4ArchChunkCap(
            q4_has_wmma_i8,
            q4_rdna1_tp2_offload_2k,
            c.tp_world,
            q4_avail_vram,
            q4_rem_vram,
            q4_base_scratch,
            q4_per_tok_scratch,
            offload_plan.moe_offload_vram_mb,
            q4_chunk_env,
        ),
    );
    const q4_actual_scratch: u64 = q4_base_scratch + @as(u64, q4_chunk) * q4_per_tok_scratch;
    const q4_snap_reserve: u64 = if (q4_max_seq >= 16_384) q4_est_full.snapshot_slot_bytes else 0;
    const q4_kv_blocks_per_layer: usize = if (q4_stream_sizing) |ss|
        ss.main.n_host_blocks
    else if (q4_use_shared_kv_pool and q4_kv_blk_bytes > 0) blk: {
        const kv_budget = q4_avail_vram -| (q4_weights_active +| q4_actual_scratch +| (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| q4_snap_reserve);
        const fit_blocks: usize = @intCast(kv_budget / q4_kv_blk_bytes);
        break :blk @max(q4_num_blocks_per_seq, @min(q4_max_seqs * q4_num_blocks_per_seq, fit_blocks));
    } else 0;
    const q4_state_vram_used: u64 = if (q4_stream_sizing) |ss|
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| ss.vram_bytes
    else if (q4_kv_blocks_per_layer > 0)
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| (@as(u64, q4_kv_blocks_per_layer) * q4_kv_blk_bytes)
    else
        @as(u64, q4_max_seqs) * q4_est_full.per_slot_bytes;
    if (q4_stream_sizing) |ss| {
        try out.print(
            "info: qwen4 qsa kv-stream: resident_slots={d} ({d} tok) host_blocks={d} ({d} tok) stage_cap={d} vram={d}MiB/rank host_mirror={d}MiB/rank\n",
            .{
                ss.main.n_ring_slots,
                ss.main.n_ring_slots * 16,
                ss.main.n_host_blocks,
                ss.main.n_host_blocks * 16,
                ss.main.stage_cap_blocks,
                ss.vram_bytes / (1024 * 1024),
                ss.host_mirror_bytes / (1024 * 1024),
            },
        );
    }
    const q4_vram_snaps: usize = if (offload_plan.moe_offload_vram_mb > 0 and q4_stream_sizing != null)
        0
    else
        computeQwen4VramSnapshots(
            q4_avail_vram,
            q4_weights_active +| q4_state_vram_used +| q4_actual_scratch,
            q4_est_full.snapshot_slot_bytes,
            16,
        );
    const q4_auto_sh_path = if (c.spotlight_head_path == null)
        try spotlight_head_mod.autoDetectSpotlightHeadPath(c.allocator, c.io, pfp)
    else
        null;
    defer if (q4_auto_sh_path) |p| c.allocator.free(p);
    const q4_resolved_sh_path = c.spotlight_head_path orelse q4_auto_sh_path;
    var q4_eng = try qwen4_runner.Qwen4Engine.initFromPackTp(c.allocator, c.io, c.device, c.q, opts.sig, c.hsaco_dir, c.mem_kind, pfp, .{
        .max_seq_len = q4_max_seq,
        .max_chunk = q4_chunk,
        .max_active_seqs = q4_max_seqs,
        .kv_blocks_per_layer = q4_kv_blocks_per_layer,
        .max_vram_snapshots = q4_vram_snaps,
        .served_model_name = c.served_model_name,
        .ple_storage = .auto,
        .kv_mode = eff_kv_mode,
        .kv_offload_ram_mb = eff_kv_offload_ram_mb,
        .kv_offload_disk_path = if (eff_kv_offload_ram_mb > 0) spill.kv_path else null,
        .kv_resident_tokens = eff_kv_resident_tokens,
        .kv_host_tokens = c.kv_host_tokens,
        // Legacy qsa_ws is retired in serve; QSA KV offload uses qsa_kvstream.
        .qsa_ws_vram_slots = 0,
        .qsa_ws_indexer_budget_override = 0,
        .moe_offload_vram_mb = offload_plan.moe_offload_vram_mb,
        .moe_offload_ram_mb = offload_plan.moe_offload_ram_mb,
        .moe_offload_disk_path = if (offload_plan.moe_offload_vram_mb > 0) spill.moe_path else null,
        .moe_ssd_cache_dir = if (offload_plan.moe_offload_vram_mb > 0) try resolveEffectiveNvmeOffloadDir(c.io, c.moe_ssd_cache, c.nvme_offload_dir) else null,
        .moe_ssd_offload = if (c.moe_ssd_cache != null or c.nvme_offload_dir != null) true else null,
        .moe_non_inclusive = moe_non_inclusive_opt,
        .moe_lookahead = true,
        .moe_cpu_cold = if (std.c.getenv("HIX2_MOE_CPU_COLD")) |raw| !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0") else true,
        .no_vision = c.no_vision,
        .spotlight_head_path = q4_resolved_sh_path,
        .host_embed = placement.host_embed,
        .hc_sharded_opt = placement.hc_sharded_opt,
        .enable_graphs = true,
        .enforce_zero_eager_decode = true,
        .enable_megakernel = true,
        .speculator_mode = c.speculator_mode,
        .mtp_model_path = c.mtp_model_spec,
        .dflash2_model_path = df2_spec_path,
        .solospec_adapter_path = c.solospec_adapter_spec,
        .solospec_mask_token_id = solospec_mask_tok,
        .solospec_lossy_topk = c.solospec_lossy_topk,
        .solospec_litetree = c.solospec_litetree,
        .solospec_block_mode = c.solospec_block,
        .steer_file = c.steer_file,
        .steer_alpha = c.steer_alpha,
        .steer_layers = c.steer_layers,
        .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
        .moe_topk_override = c.moe_topk,
        .moe_token_alpha = c.moe_token_alpha,
        .moe_adaptive_skip = c.moe_adaptive_skip,
    }, c.tp_world, c.topo, c.gpu_ids, null);
    defer q4_eng.deinit();
    if (q4_eng.w.expert_pager) |*ep| {
        if (ep.ssdOffloadActive()) try ep.logP2pDmaDiagnostic(out);
    }
    if (q4_eng.vision != null) {
        attachVcnAuto(q4_eng, c, "Qwen4", out);
    }

    try serveHttpWithModel(
        c,
        q4_eng,
        null,
        q4_eng.modelInfo().image_token_id,
        qwen4_e2e_test.runQwen4ServerLoopbackCheck,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *qwen4_runner.Qwen4Engine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const integ = ebpf_monitor.checkHostIntegrity(null, false);
                const vm_t = ebpf_monitor.snapshotTelemetry(cmn.io, cmn.allocator);
                const vram_snaps_cnt: usize = if (eng_ptr.vram_snap) |vs| vs.num_slots else 0;
                const mtp_max_draft: u32 = if (eng_ptr.mtp) |*mt| mt.max_draft_cap else 0;
                const steer_mode_s: []const u8 = if (eng_ptr.steer) |*st| @tagName(st.plan.mode) else "off";
                const active_topk = eng_ptr.w.mc.activeMoeTopk();
                const trained_topk = eng_ptr.w.mc.num_experts_per_tok;
                const alpha_active = eng_ptr.w.mc.isMoeTokenAlphaActive() and (active_topk != trained_topk);
                const alpha_str: []const u8 = switch (eng_ptr.w.mc.moe_token_alpha) {
                    .auto => if (alpha_active) "auto(on)" else "auto(off)",
                    .on => if (active_topk == trained_topk) "on(1.0)" else "on",
                    .off => "off",
                };
                try w.print(
                    "[hix2-serve] arch=qwen4_moe model={s} tp={d} layers={d} max_seq_len={d} chunk={d} max_seqs={d} vram_snaps={d} kv={s} host_embed={} ple_storage={s} moe_offload_vram_mb={d} megakernel={} verify_mega={} steer={s} speculator={s} mtp_max_draft={d} moe_topk={d}/{d} moe_token_alpha={s} memlock_unlimited={} compact_unevictable={} evicted_ms={d}",
                    .{
                        cmn.served_model_name,
                        cmn.tp_world,
                        eng_ptr.w.layers.len,
                        eng_ptr.cfg.max_seq_len,
                        eng_ptr.cfg.max_chunk,
                        eng_ptr.slots.len,
                        vram_snaps_cnt,
                        @tagName(eng_ptr.cfg.kv_mode),
                        eng_ptr.w.host_embed,
                        @tagName(eng_ptr.w.ple_storage),
                        eng_ptr.cfg.moe_offload_vram_mb,
                        eng_ptr.mega_worker != null,
                        eng_ptr.verify_mega_worker != null,
                        steer_mode_s,
                        if (eng_ptr.solospec != null) "solospec" else if (eng_ptr.dflash2 != null) "dflash2" else if (eng_ptr.mtp != null) "mtp" else "none",
                        mtp_max_draft,
                        active_topk,
                        trained_topk,
                        alpha_str,
                        integ.memlock_unlimited,
                        integ.compact_unevictable_allowed,
                        vm_t.evicted_ms,
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

// FITQ2 double-buffering borrows space from the automatic expert pool.
// Shrinking the pool can increase the cold set, so reprice both banks
// after every reduction. Never let zero turn into a full-residency request.
fn fitq2StagedPoolMb(fp: anytype, initial_mb: usize, available: u64, floor: u64) !?usize {
    const mib = 1024 * 1024;
    var pool = initial_mb;
    while (pool > 0 and pool *| @as(u64, mib) >= floor) {
        const stage = try fp.fitq2StageBytes(pool);
        const room_mb = (available -| stage) / mib;
        if (room_mb >= pool) return pool;
        pool = @intCast(room_mb);
    }
    return null;
}

fn defaultSymmetricPresetOffloadPct(kv_mode: kv_conv_pager.KvCacheMode) u8 {
    return switch (kv_mode) {
        .hi4_kv, .hi2_4b, .hi2_5b, .hi2_6b, .hi2_8b, .fp8_e4m3, .fp8_e5m2 => 74,
        .int8_per32 => 75,
        .fp16 => 76,
    };
}

test "defaultSymmetricPresetOffloadPct reclaims freed KV VRAM for compact modes" {
    try std.testing.expectEqual(@as(u8, 76), defaultSymmetricPresetOffloadPct(.fp16));
    try std.testing.expectEqual(@as(u8, 75), defaultSymmetricPresetOffloadPct(.int8_per32));
    try std.testing.expectEqual(@as(u8, 74), defaultSymmetricPresetOffloadPct(.fp8_e4m3));
    try std.testing.expectEqual(@as(u8, 74), defaultSymmetricPresetOffloadPct(.fp8_e5m2));
    try std.testing.expectEqual(@as(u8, 74), defaultSymmetricPresetOffloadPct(.hi4_kv));
    try std.testing.expectEqual(@as(u8, 74), defaultSymmetricPresetOffloadPct(.hi2_4b));
    try std.testing.expectEqual(@as(u8, 74), defaultSymmetricPresetOffloadPct(.hi2_5b));
    try std.testing.expectEqual(@as(u8, 74), defaultSymmetricPresetOffloadPct(.hi2_6b));
    try std.testing.expectEqual(@as(u8, 74), defaultSymmetricPresetOffloadPct(.hi2_8b));
}

/// Auto-select the preferred layer-batched prefill span sub-chunk count (4 -> 2)
/// that fits cleanly alongside the FITQ2 expert pool, both staging banks, KV cache,
/// and chunk scratch on homogeneous RDNA2/offloaded DeepSeek V4.1 serves.
/// Empirically on 4x 175 W gfx1030, span=4 matches span=8 on 128K/200K prefill, beats
/// span=8 on 262K (+16.9%), and retains +642 MiB/GPU for resident experts and decode.
/// Explicit --prefill-span 8..16 remains available for manual tuning.
fn resolveFitq2AutoPrefillSpan(
    mc: *const model_config.ModelConfig,
    fp: anytype,
    max_chunk: u32,
    budget: u64,
    off_weights: u64,
    fixed_floor_no_span: u64,
    min_pool: u64,
) !u32 {
    const mib: u64 = 1024 * 1024;
    // Keep meaningful VRAM residency alongside span scratch (12 GiB default; 10 GiB when the
    // V620 TP4 preset already reserves ~8 GiB in its adaptive staging bank).
    const cap_gib: u64 = if (util_mod.env.fitq2_preset.active != .off) 10 else 12;
    const pref_pool_floor: u64 = @max(min_pool, @min(cap_gib * 1024 * mib, budget / 2));
    for ([_]u32{ 8, 4, 2 }) |cand| {
        const span_b: u64 = ds41_runner.Runner.estimateSpanScratchBytes(mc, max_chunk, cand);
        const floor = fixed_floor_no_span +| span_b;
        if (off_weights +| floor +| pref_pool_floor > budget) continue;
        const room = budget -| off_weights -| floor;
        const init_mb: usize = @intCast(room / mib);
        if (try fitq2StagedPoolMb(fp, init_mb, room, pref_pool_floor)) |_| {
            return cand;
        }
    }
    return 0;
}

test "DeepSeek FITQ2 auto placement accounts for both banks and a growing cold set" {
    const mib = 1024 * 1024;
    const model = struct {
        pub fn fitq2StageBytes(_: @This(), pool: usize) !usize {
            return (if (pool >= 9000) @as(usize, 2048) else 2560) * mib;
        }
    }{};
    const t = std.testing;
    try t.expectEqual(@as(?usize, 9500), try fitq2StagedPoolMb(model, 9500, 12000 * mib, 512 * mib));
    try t.expectEqual(@as(?usize, 7440), try fitq2StagedPoolMb(model, 9500, 10000 * mib, 512 * mib));
    try t.expectEqual(@as(?usize, 512), try fitq2StagedPoolMb(model, 4096, 3072 * mib, 512 * mib));
    try t.expectEqual(@as(?usize, null), try fitq2StagedPoolMb(model, 4096, 3072 * mib - 1, 512 * mib));
    try t.expectEqual(@as(?usize, null), try fitq2StagedPoolMb(model, 4096, 0, 512 * mib));
}

test "DeepSeek FITQ2 auto prefill span selects largest span fitting VRAM budget" {
    const mib: u64 = 1024 * 1024;
    var mc = model_config.ModelConfig{};
    mc.hidden_size = 5120;
    mc.hc_count = 4;
    mc.num_experts_per_tok = 6;
    const model = struct {
        pub fn fitq2StageBytes(_: @This(), _: usize) !usize {
            return 4974 * (1024 * 1024);
        }
    }{};
    // Match 4x32 GiB V620 budget: 28.19 GiB budget, ~3.43 GiB non-MoE weights, 2.56 GiB kv+base scratch, 4.86 GiB dual banks.
    const span_default = try resolveFitq2AutoPrefillSpan(&mc, model, 2048, 28866 * mib, 3512 * mib, 2619 * mib, 512 * mib);
    try std.testing.expectEqual(@as(u32, 8), span_default);
    // Tighter budget allows span=4 (~642 MiB) but not span=8 (~1284 MiB).
    const min_p = 12 * 1024 * mib;
    const tight_room: u64 = 3512 * mib + 2619 * mib + min_p + 4974 * mib + 800 * mib;
    const span_4 = try resolveFitq2AutoPrefillSpan(&mc, model, 2048, tight_room, 3512 * mib, 2619 * mib, min_p);
    try std.testing.expectEqual(@as(u32, 4), span_4);
    // Very tight budget disables span cleanly.
    const span_0 = try resolveFitq2AutoPrefillSpan(&mc, model, 2048, 3512 * mib + 2619 * mib + min_p + 4974 * mib, 3512 * mib, 2619 * mib, min_p);
    try std.testing.expectEqual(@as(u32, 0), span_0);
}

pub const DeepSeek41ServeOpts = struct {
    common: CommonServeOpts,
    sig: *hal.Signal,
    kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null,
};

const Ds41HostRamPlan = struct {
    ok: bool,
    total_cold_bytes: u64,
    usable_ram_bytes: u64,
    per_rank_ram_mb: usize,
};

pub fn resolveDs41HostRamCheck(
    mem_avail_bytes: ?u64,
    explicit_ram_budget_mb: usize,
    tp_world: u32,
    per_rank_cold_bytes: u64,
    host_embed_total_bytes: u64,
    has_spill_dir: bool,
) Ds41HostRamPlan {
    const w: u64 = @max(@as(u64, 1), tp_world);
    const total_cold = per_rank_cold_bytes *| w;
    const giB: u64 = 1024 * 1024 * 1024;
    const miB: u64 = 1024 * 1024;

    const host_usable: u64 = if (mem_avail_bytes) |avail| blk: {
        const headroom = @max(8 * giB, avail / 5);
        break :blk avail -| headroom;
    } else std.math.maxInt(u64);

    const explicit_total: u64 = if (explicit_ram_budget_mb > 0)
        @as(u64, explicit_ram_budget_mb) *| miB
    else
        std.math.maxInt(u64);

    const eff_usable = @min(host_usable, explicit_total);
    const embed_fits = host_embed_total_bytes <= eff_usable;
    const cold_usable: u64 = eff_usable -| host_embed_total_bytes;
    const per_rank_mb: usize = if (eff_usable == std.math.maxInt(u64))
        0
    else if (cold_usable == 0)
        1
    else
        @max(@as(usize, 1), @as(usize, @intCast((cold_usable / w) / miB)));

    const fits_without_spill = embed_fits and (total_cold <= cold_usable);
    return .{
        .ok = embed_fits and (has_spill_dir or fits_without_spill),
        .total_cold_bytes = total_cold,
        .usable_ram_bytes = eff_usable,
        .per_rank_ram_mb = per_rank_mb,
    };
}

pub const Hy41ServeOpts = struct {
    common: CommonServeOpts,
    kv_cache_mode: ?kv_conv_pager.KvCacheMode = null,
};

/// Resolve automatic KV mode (`null`) for Hy4.1 using estimated per-rank VRAM headroom
/// including chunk-scaled scratch buffers from `Hy41Runtime.estimateScratchBytes`.
pub fn resolveHy41KvMode(
    hy_cfg: *const @import("../model/hy41/config.zig").Hy41Config,
    tp_world: u32,
    device_vram_bytes: u64,
    max_seq: u32,
    max_chunk: u32,
    dfly_enabled: bool,
    requested: ?kv_conv_pager.KvCacheMode,
) !kv_conv_pager.KvCacheMode {
    if (requested) |m| return m;
    if (device_vram_bytes == 0) return .int8_per32;
    const hy_w = @import("../model/hy41/weights.zig");
    const plan = try hy_w.TpEpShardPlan.init(hy_cfg, tp_world, 0, tp_world, 0);
    const fp16_budget = hy_w.estimateRankVramBudget(hy_cfg, &plan, device_vram_bytes, max_seq, 1, 2, 2, dfly_enabled);
    const scratch_need: u64 = @intCast(hy41_runner.Hy41Runtime.estimateScratchBytes(hy_cfg, tp_world, max_seq, max_chunk));
    const min_headroom: u64 = @max(
        hy41_runner.Hy41Runtime.BASE_HEADROOM_RESERVE_BYTES,
        scratch_need + hy41_runner.Hy41Runtime.KV_ARENA_SLACK_BYTES + hy41_runner.Hy41Runtime.WEIGHT_ARENA_SLACK_BYTES,
    );
    return if (fp16_budget.headroom_bytes >= min_headroom) .fp16 else .int8_per32;
}

/// Return the smallest non-zero VRAM capacity across the first `tp_world` initialized GPUs.
pub fn minSelectedGpuVram(topo: hal.TopologyInfo, tp_world: usize) u64 {
    const active = @min(tp_world, @min(@as(usize, topo.num_gpus), topo.gpus.len));
    var min_vram: u64 = 0;
    for (topo.gpus[0..active]) |g| {
        if (g.vram_bytes > 0 and (min_vram == 0 or g.vram_bytes < min_vram)) {
            min_vram = g.vram_bytes;
        }
    }
    return min_vram;
}

/// Compute usable per-rank VRAM budget using the full `[0.10, 0.98]` utilization range
/// consistent with other serve paths.
pub fn computeHy41UsableVram(vram_bytes: u64, gpu_mem_util: f64) u64 {
    if (vram_bytes == 0) return 0;
    const util = std.math.clamp(gpu_mem_util, 0.10, 0.98);
    return @intFromFloat(@as(f64, @floatFromInt(vram_bytes)) * util);
}

/// Resolve VRAM- and runner-gated `max_active_seqs` for Hy4.1 continuous batching.
/// Safely clamps to `runner_kv_slots` (currently `Hy41Engine.RUNNER_KV_SLOTS = 1`
/// because `runner.zig` uses a flat single-slot KV arena).
pub fn resolveHy41MaxActiveSeqs(
    hy_cfg: *const @import("../model/hy41/config.zig").Hy41Config,
    tp_world: u32,
    usable_vram_bytes: u64,
    max_seq: u32,
    max_chunk: u32,
    kv_i8: bool,
    dfly_enabled: bool,
    requested_max_active_seqs: usize,
    runner_kv_slots: usize,
) !hy41_engine.KvBudgetDecision {
    return hy41_engine.computeMaxActiveSeqsForVram(
        hy_cfg,
        tp_world,
        usable_vram_bytes,
        max_seq,
        max_chunk,
        kv_i8,
        dfly_enabled,
        requested_max_active_seqs,
        runner_kv_slots,
    );
}

pub fn runHy41Serve(opts_in: Hy41ServeOpts, out: anytype) !void {
    if (comptime !build_options.enable_hy41) {
        return rejectExcludedModel("hy41", out);
    } else return runHy41ServeImpl(opts_in, out);
}

fn runHy41ServeImpl(opts_in: Hy41ServeOpts, out: anytype) !void {
    const opts = opts_in.common;
    try rejectNonQwen4MoeServeOpts(opts.moe_topk, opts.moe_token_alpha_explicit, out);
    try rejectNonQwen4AdaptiveSkip(opts.moe_adaptive_skip, out);
    try rejectUnsupportedMoeSsdCache(opts.moe_ssd_cache orelse opts.nvme_offload_dir, "hy41", out);
    if (opts.backend_kind != .kfd_aql) {
        try out.print("Error: hy41 production serving supports only KFD/AQL backend (got {s})\n", .{@tagName(opts.backend_kind)});
        return error.UnsupportedBackend;
    }
    if (opts.speculator_mode != .none and opts.speculator_mode != .auto) {
        try out.print("Error: hy41 supports only --speculator auto (DFly2.1) or none (got {s})\n", .{@tagName(opts.speculator_mode)});
        return error.InvalidArgs;
    }
    if (opts.run_test_server and !opts.run_serve) {
        try out.print("Error: 'hix2 test server' is not yet implemented for hy41\n", .{});
        return error.UnsupportedTestMode;
    }
    const pfp = opts.pack_file_path orelse {
        try out.print("Error: hy41 serving requires --model <dir>\n", .{});
        return error.InvalidArgs;
    };
    const tp_world: u32 = @intCast(opts.tp_world);
    if (tp_world != 1 and tp_world != 2 and tp_world != 4 and tp_world != 8) {
        try out.print("Error: hy41 supports TP=1, 2, 4, or 8 via --gpus (got {d})\n", .{tp_world});
        return error.InvalidArgs;
    }
    if (opts.topo.num_gpus < tp_world or opts.gpu_ids.len < tp_world) {
        try out.print("Error: hy41 --gpus count {d} requires {d} initialized GPUs\n", .{ tp_world, tp_world });
        return error.InvalidArgs;
    }

    const max_seq: u32 = @intCast(opts.max_seq_len_opt orelse @as(usize, 262_144));
    const max_chunk: u32 = @intCast(opts.prefill_chunk_opt orelse @as(usize, 2048));
    const load_dfly = (opts.speculator_mode == .auto);
    const hy_cfg_mod = @import("../model/hy41/config.zig");
    var probe_cfg = hy_cfg_mod.Hy41Config.initDefault();
    if (@import("../model/hy41/loader.zig").Hy41Manifest.open(opts.allocator, pfp)) |m_val| {
        var m = m_val;
        probe_cfg = m.config;
        m.deinit();
    } else |_| {}
    const hy_steer_mod = @import("../model/hy41/steer.zig");
    const hy_steer_vram: usize = if (opts.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            opts.allocator,
            opts.io,
            sf,
            hy_steer_mod.glpHookTable(&probe_cfg),
            probe_cfg.num_hidden_layers,
            opts.steer_allow_hook_mismatch,
            opts.steer_layers,
        )
    else
        0;
    const raw_usable_vram: u64 = computeHy41UsableVram(minSelectedGpuVram(opts.topo, tp_world), opts.gpu_mem_util);
    const usable_vram: u64 = raw_usable_vram -| @as(u64, hy_steer_vram);
    const kv_mode = try resolveHy41KvMode(&probe_cfg, tp_world, usable_vram, max_seq, max_chunk, load_dfly, opts_in.kv_cache_mode);
    const kv_i8 = (kv_mode == .int8_per32);
    const slot_decision = try resolveHy41MaxActiveSeqs(
        &probe_cfg,
        tp_world,
        usable_vram,
        max_seq,
        max_chunk,
        kv_i8,
        load_dfly,
        opts.max_active_seqs,
        hy41_engine.Hy41Engine.RUNNER_KV_SLOTS,
    );
    if (slot_decision.capped_by_runner) {
        try out.print(
            "[hy41-serve] note: runner single-slot KV layout clamps active decode concurrency {d} -> {d} (queued requests wait safely; no KV aliasing)\n",
            .{ opts.max_active_seqs, slot_decision.admitted_slots },
        );
    } else if (slot_decision.capped_by_vram) {
        try out.print(
            "[hy41-serve] note: VRAM budget clamps active decode concurrency {d} -> {d} ({d:.2} GiB/seq)\n",
            .{
                opts.max_active_seqs,
                slot_decision.admitted_slots,
                @as(f64, @floatFromInt(slot_decision.kv_bytes_per_seq)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
    }

    const rt = try hy41_runner.Hy41Runtime.init(
        opts.allocator,
        opts.io,
        opts.device,
        opts.hsaco_dir,
        opts.topo,
        opts.mem_kind,
        opts.gpu_ids[0..tp_world],
        pfp,
        max_seq,
        max_chunk,
        kv_i8,
        load_dfly,
        65_536,
        out,
    );
    if (opts.steer_file) |sf| {
        try rt.attachSteer(sf, opts.steer_alpha, opts.steer_layers, opts.steer_allow_hook_mismatch, opts.hsaco_dir, opts.mem_kind);
    }
    var eng = try hy41_engine.Hy41Engine.init(
        opts.allocator,
        .{
            .max_seq_len = max_seq,
            .max_chunk = max_chunk,
            .max_active_seqs = slot_decision.admitted_slots,
            .kv_budget_bytes = slot_decision.available_kv_bytes,
            .tp_world = tp_world,
            .ep_world = tp_world,
            .kv_i8 = kv_i8,
            .speculator_mode = opts.speculator_mode,
            .served_model_name = opts.served_model_name,
            .steer_file = opts.steer_file,
            .steer_alpha = opts.steer_alpha,
            .steer_layers = opts.steer_layers,
            .steer_allow_hook_mismatch = opts.steer_allow_hook_mismatch,
            .steer_vram_bytes = hy_steer_vram,
        },
        rt.cfg,
        0,
        0,
    );
    eng.runtime = rt;
    eng.owns_runtime = true;
    defer eng.deinit();

    const tok_path = opts.tokenizer_path orelse try std.fmt.allocPrint(opts.allocator, "{s}/tokenizer.json", .{pfp});
    defer if (opts.tokenizer_path == null) opts.allocator.free(tok_path);
    var tok = try tokenizer.BpeTokenizer.loadFromFile(opts.allocator, tok_path);
    defer tok.deinit();

    try out.print(
        "[hy41-serve] ready tp=ep={d} max_seq={d} chunk={d} kv_i8={} dfly21={} http={s}:{d}\n",
        .{ tp_world, max_seq, max_chunk, kv_i8, load_dfly, opts.serve_host, opts.serve_port },
    );

    if (opts.run_serve) {
        var srv_cfg = makeServerConfig(opts, rt.cfg.image_token_id);
        srv_cfg.pd_health_caps = buildPdHealthCaps(opts, eng.asBackend().modelInfo().quant_format, @intFromBool(kv_i8));
        try serveHttpLoop(opts.allocator, opts.serve_host, opts.serve_port, eng.asBackend(), &tok, srv_cfg, out);
    }
}

/// Auto-select vision encoder placement: GPU VRAM when the model fits 100% resident,
/// host RAM (streamed on demand for image requests) when MoE is offloaded and host RAM fits.
pub fn resolveHostVisionPlacement(opt: ?bool, moe_offloaded: bool, host_ram_ok: bool) bool {
    if (opt) |explicit| return explicit;
    return moe_offloaded and host_ram_ok;
}

pub fn runDeepSeek41Serve(opts: DeepSeek41ServeOpts, out: anytype) !void {
    if (comptime !build_options.enable_deepseek41) {
        return rejectExcludedModel("deepseek41", out);
    } else return runDeepSeek41ServeImpl(opts, out);
}

fn runDeepSeek41ServeImpl(opts: DeepSeek41ServeOpts, out: anytype) !void {
    const c = opts.common;
    ds41_fitq2_experts.cpu_tail_override = c.cpu_tail_opt;
    defer ds41_fitq2_experts.cpu_tail_override = null;
    try rejectQwen4OnlyServeOpts(null, c.moe_topk, c.moe_token_alpha_explicit, out);
    try rejectNonQwen4AdaptiveSkip(c.moe_adaptive_skip, out);
    try rejectUnsupportedMoeSsdCache(c.moe_ssd_cache orelse c.nvme_offload_dir, "deepseek41", out);
    try rejectMistral5OnlyServeOpts(c.no_vision, false, out);
    const pfp = c.pack_file_path orelse {
        try out.print("Error: deepseek41 serving requires --model <dir|repo|pack>\n", .{});
        return error.InvalidArgs;
    };
    if (ds41_weights.isUnsupportedContainerPath(pfp)) {
        try out.print("Error: deepseek41 serving does not support .fitq/.gguf inputs\n", .{});
        return error.UnsupportedPackFormat;
    }
    if (c.topo.backend == .metal and ds41_weights.isUnsupportedPackPath(pfp)) {
        try out.print("Error: deepseek41 Metal serving requires a safetensors directory or HF repo\n", .{});
        return error.UnsupportedPackFormat;
    }
    if (c.tp_world != 1 and c.tp_world != 2 and c.tp_world != 4 and c.tp_world != 8) {
        try out.print("Error: deepseek41 supports TP=1, 2, 4, or 8 via --gpus (got {d})\n", .{c.tp_world});
        return error.InvalidArgs;
    }
    if (c.topo.backend == .metal and c.tp_world > 1) {
        try out.print("Error: deepseek41 Metal currently supports 1 GPU only\n", .{});
        return error.InvalidArgs;
    }
    if (c.topo.num_gpus < c.tp_world or c.gpu_ids.len < c.tp_world) {
        try out.print("Error: deepseek41 --gpus count {d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{
            c.tp_world,
            c.tp_world,
            c.topo.num_gpus,
            c.gpu_ids.len,
        });
        return error.InvalidArgs;
    }
    if (c.run_test_server and !c.run_serve) {
        try out.print("Error: 'hix2 test server' is not yet implemented for deepseek41\n", .{});
        return error.UnsupportedTestMode;
    }

    const max_seq: u32 = @intCast(c.max_seq_len_opt orelse @min(@as(usize, 262_144), c.active_model_cfg.max_position_embeddings));
    const gpu0 = c.device.gpuInfo(0);
    const default_chunk: u32 = if (c.topo.backend == .metal)
        (if (c.active_model_cfg.quant_format.isMxfp() or gpu0.vram_bytes >= 128 * 1024 * 1024 * 1024) @as(u32, 4096) else 512)
    else
        2048;
    const explicit_chunk: ?u32 = if (c.prefill_chunk_opt) |pc| @intCast(pc) else null;
    var dsv41_chunk: u32 = explicit_chunk orelse default_chunk;
    const dsv41_kv_ring: u32 = if (c.topo.backend != .metal) c.kv_resident_tokens else 0;
    const req_kv_mode: kv_conv_pager.KvCacheMode = opts.kv_cache_mode_opt orelse .fp16;
    const dsv41_kv_rkv: bool = (dsv41_kv_ring == 0) and (c.topo.backend != .metal) and ds41_runner.isMlaRkvMode(req_kv_mode);
    if (dsv41_kv_rkv and !ds41_runner.isMlaRkvSupported(req_kv_mode, c.active_model_cfg.head_dim, c.active_model_cfg.qk_rope_head_dim)) {
        try out.print("Error: --kv-cache '{s}' requires (head_dim - rope_dim) % 64 == 0, rope_dim % 32 == 0, head_dim <= 512\n", .{@tagName(req_kv_mode)});
        return error.InvalidArgs;
    }
    if (ds41_runner.isMlaRkvMode(req_kv_mode) and !dsv41_kv_rkv) {
        try out.print("Error: --kv-cache '{s}' is not supported with Metal or --kv-resident ring streaming\n", .{@tagName(req_kv_mode)});
        return error.InvalidArgs;
    }
    // Measured on gfx1030 (131K compressed rows, cold IC): FP16 split-K MLA is 1.54x-1.92x faster than i8_g32
    // at M=1 K=2048 and M=8 K=512/2048 due to per-32 dequant in P@V; keep i8 opt-in via HIX2_DSV41_KV_I8=1 or --kv-cache int8.
    const dsv41_kv_i8: bool = (dsv41_kv_ring == 0) and (!dsv41_kv_rkv) and (c.topo.backend != .metal) and (req_kv_mode == .int8_per32 or util_mod.env.getDsv41KvI8Mode() == .on);
    const dsv41_kv_mode: kv_conv_pager.KvCacheMode = if (dsv41_kv_rkv) req_kv_mode else if (dsv41_kv_i8) .int8_per32 else .fp16;
    const is_fitq2 = c.active_model_cfg.quant_format == .fitq and c.active_model_cfg.quant_version == 2;
    const same_dspark_dir = if (c.mtp_model_spec) |mp|
        std.mem.eql(u8, std.mem.trimEnd(u8, mp, "/"), std.mem.trimEnd(u8, pfp, "/"))
    else
        false;
    const fitq2_has_bundled_dspark = is_fitq2 and c.topo.backend != .metal and (c.mtp_model_spec == null or same_dspark_dir) and c.speculator_mode != .none and
        ds41_mtp.MtpWeights.hasFitq2MtpInPath(c.allocator, c.io, pfp);
    if (util_mod.env.fitq2_preset.active != .off) {
        if (c.tp_world != 4 or c.gpu_ids.len != 4) return error.InvalidArgs;
        if (c.steer_file != null or c.capture_resid_dir != null or dsv41_kv_ring != 0 or dsv41_kv_i8) {
            try out.print("The experimental V620 preset requires full FP16 KV without steering or residual capture.\n", .{});
            return error.InvalidArgs;
        }
        try out.print("[hix2-serve] Experimental V620 TP4 preset enabled (pass --approx-prefill explicitly to opt into approximate prompt processing).\n", .{});
        for (c.gpu_ids) |id| {
            if (c.device.gfxTarget(id) != hal.parseGfxTarget("gfx1030")) {
                try out.print("The V620 TP4 preset requires four gfx1030 devices.\n", .{});
                return error.InvalidArgs;
            }
        }
    }
    if (c.speculator_mode == .dspine2 and !is_fitq2) {
        try out.print("Error: --speculator dspine2 requires deepseek41 FITQ2 TP=4 on KFD\n", .{});
        return error.InvalidArgs;
    }
    const dspine2_model_spec: ?[]const u8 = if (is_fitq2 and c.speculator_mode == .dspine2)
        (c.draft_model_spec orelse c.mtp_model_spec orelse c.dflash2_model_spec)
    else
        null;
    const fitq2_dspark_path = if (is_fitq2) switch (c.speculator_mode) {
        .dspine2 => blk: {
            if (c.topo.backend != .kfd_aql or c.tp_world != 4 or c.gpu_ids.len != 4) {
                try out.print("Error: --speculator dspine2 requires deepseek41 FITQ2 TP=4 on KFD\n", .{});
                return error.InvalidArgs;
            }
            if (c.approx_prefill and (util_mod.env.fitq2_preset.active == .off or
                !util_mod.env.parseBoolTrue(util_mod.env.getSlice(util_mod.env.Names.ds41_fitq2_greedy_order) orelse "0") or
                dsv41_kv_mode != .fp16 or !c.prefill_chunk_explicit or dsv41_chunk != 4096 or (c.prefill_span_opt orelse 0) != 1))
            {
                try out.print("Error: experimental DSpine2 approximate prefill requires the V620 TP4 preset, HIX2_DS41_FITQ2_GREEDY_ORDER=1, FP16 KV, --prefill-chunk 4096 and --prefill-span 1\n", .{});
                return error.InvalidArgs;
            }
            if (dsv41_kv_ring != 0 or dsv41_kv_i8 or (dsv41_kv_mode != .fp16 and dsv41_kv_mode != .hi2_8b)) {
                try out.print("Error: --speculator dspine2 supports --kv-cache fp16 or hi2-8b\n", .{});
                return error.InvalidArgs;
            }
            const dir = dspine2_model_spec orelse {
                try out.print("Error: --speculator dspine2 requires --draft-model <directory> (e.g. DeepSeek-V4.1-Flash-1214-DSpine2-b8)\n", .{});
                return error.InvalidArgs;
            };
            const cfg_path = try std.fs.path.join(c.allocator, &.{ dir, "config.json" });
            defer c.allocator.free(cfg_path);
            std.Io.Dir.cwd().access(c.io, cfg_path, .{}) catch {
                try out.print("Error: --speculator dspine2 draft directory missing config.json: {s}\n", .{dir});
                return error.InvalidArgs;
            };
            break :blk null;
        },
        .dspark => blk: {
            if (c.mtp_model_spec) |path| {
                if (same_dspark_dir and fitq2_has_bundled_dspark) break :blk null;
                const draft = (try model_config.loadFromDir(c.allocator, c.io, path)) orelse {
                    try out.print("Error: deepseek41 DSpark companion directory needs a model config\n", .{});
                    return error.InvalidArgs;
                };
                ds41_mtp.validateCompanionConfig(&c.active_model_cfg, &draft) catch {
                    try out.print("Error: deepseek41 DSpark companion geometry does not match the FITQ2 target\n", .{});
                    return error.InvalidArgs;
                };
                break :blk path;
            }
            if (fitq2_has_bundled_dspark) break :blk null;
            try out.print("Error: deepseek41 FITQ2 DSpark needs bundled FITQ2 mtp.* weights or --mtp-model <directory> with compatible MXFP4/MXFP8 draft weights\n", .{});
            return error.InvalidArgs;
        },
        .none, .auto => blk: {
            if (c.mtp_model_spec != null) {
                try out.print("Error: --mtp-model requires --speculator dspark for deepseek41 FITQ2\n", .{});
                return error.InvalidArgs;
            }
            break :blk null;
        },
        else => {
            try out.print("Error: deepseek41 FITQ2 supports --speculator none, auto, or dspark\n", .{});
            return error.InvalidArgs;
        },
    } else null;
    if (is_fitq2 and c.spill_dir != null) {
        try out.print("Error: deepseek41 FITQ2 supports RAM expert offload and local NVMe Engram; expert disk spill is unavailable\n", .{});
        return error.InvalidArgs;
    }
    const ds41_steer_vram: u64 = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            ds41_cfg.glpHookTable(&c.active_model_cfg),
            c.active_model_cfg.num_hidden_layers,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;
    if (c.approx_prefill) {
        try out.print("[hix2-serve] WARNING: --approx-prefill is LOSSY — skips upper layers on early prompt prefix; may alter outputs even at temperature=0; disables host prefix checkpoints.\n", .{});
    }
    // Auto-select symmetric 1152/1152 TP2 MoE pairs on symmetric 4-GPU PCIe switches
    // (preserving ASYM_PAIRS=1 on asymmetric hosts where inner ranks share uplink bandwidth).
    var eff_moe_offload_pct: ?u8 = c.moe_offload_pct;
    if (util_mod.env.fitq2_preset.active != .off and is_fitq2 and c.tp_world == 4 and
        c.topo.backend == .kfd_aql and c.topo.num_gpus >= 4 and
        std.c.getenv("HIX2_DS41_FITQ2_ASYM_PAIRS") == null)
    {
        var sw_ids: [4]u64 = @splat(0);
        var rp_ids: [4]u64 = @splat(0);
        for (0..4) |ri| {
            const info = tp_policy.probeSysfsGpuInfo(c.allocator, c.io, c.topo.gpus[ri].drm_render_minor);
            sw_ids[ri] = info.pcie_switch_id;
            rp_ids[ri] = info.pcie_root_port_id;
        }
        if (tp_policy.samePcieSwitch(&sw_ids, &rp_ids)) {
            util_mod.env.fitq2_preset.symmetric_pcie = true;
            if (!c.prefill_chunk_explicit and dsv41_chunk == 4096) dsv41_chunk = 2048;
            if (!c.moe_offload_pct_explicit and c.speculator_mode != .dspine2) {
                eff_moe_offload_pct = defaultSymmetricPresetOffloadPct(dsv41_kv_mode);
                try out.print("[hix2-serve] symmetric 4-GPU PCIe switch detected: auto-selected ASYM_PAIRS=0 (1152/1152) moe_offload_pct={d} chunk={d}\n", .{ eff_moe_offload_pct.?, dsv41_chunk });
            } else {
                try out.print("[hix2-serve] symmetric 4-GPU PCIe switch detected: auto-selected ASYM_PAIRS=0 (1152/1152) chunk={d}\n", .{dsv41_chunk});
            }
        }
    }
    var ecfg = ds41_engine.EngineConfig{
        .max_seq_len = max_seq,
        .max_chunk = dsv41_chunk,
        .max_active_seqs = std.math.clamp(c.max_active_seqs, 1, ds41_engine.max_batch_slots),
        .allow_no_engram = c.allow_no_engram,
        .moe_offload_pct = eff_moe_offload_pct,
        .tokenizer_path = c.tokenizer_path,
        .speculator_mode = if (is_fitq2 and c.speculator_mode == .auto and !fitq2_has_bundled_dspark) .none else c.speculator_mode,
        .mtp_model_path = fitq2_dspark_path,
        .dspine2_model_spec = dspine2_model_spec,
        .mtp_steps = c.mtp_steps,
        .served_model_name = c.served_model_name,
        .host_embed = (c.host_embed_opt == @as(?bool, true)),
        .kv_resident_tokens = dsv41_kv_ring,
        .kv_i8 = dsv41_kv_i8,
        .kv_mode = dsv41_kv_mode,
        .fitq2_request_depth = util_mod.env.fitq2_preset.active != .off,
        .approx_prefill = c.approx_prefill,
        .fitq2_stage_prefill = is_fitq2 and blk_sp: {
            const raw = util_mod.env.getSlice(util_mod.env.Names.ds41_fitq2_stage_prefill);
            if (raw == null or std.mem.eql(u8, raw.?, "auto")) {
                if (c.topo.backend == .metal or c.topo.num_gpus < c.tp_world or (c.tp_world != 2 and c.tp_world != 4)) break :blk_sp false;
                var hal_devs_sp: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                const dev_ids_sp = collectHalDevIndices(c.topo, c.tp_world, &hal_devs_sp);
                for (dev_ids_sp) |did| {
                    if (!hal.isRdna2GfxTarget(c.device.gfxTarget(did))) break :blk_sp false;
                }
                break :blk_sp true;
            }
            break :blk_sp util_mod.env.parseBoolTrue(raw.?);
        },
        // FITQ2 projections currently execute through the eager runner.
        .enforce_zero_eager_decode = c.topo.backend != .metal and !is_fitq2,
        .steer_file = c.steer_file,
        .steer_alpha = c.steer_alpha,
        .steer_layers = c.steer_layers,
        .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
        .steer_vram_bytes = @intCast(ds41_steer_vram),
        .capture_resid_dir = c.capture_resid_dir,
        .expert_profile = c.expert_profile,
        .expert_profile_save = c.expert_profile_save,
    };

    const stage_prefill_raw = util_mod.env.getSlice(util_mod.env.Names.ds41_fitq2_stage_prefill);
    const stage_prefill_auto = stage_prefill_raw == null or std.mem.eql(u8, stage_prefill_raw.?, "auto");
    var spill = SpillPaths{ .allocator = c.allocator };
    defer spill.deinit();

    if (c.topo.backend != .metal) {
        var fp = try ds41_weights.measureModelFootprintIoEx(c.allocator, c.io, pfp, c.active_model_cfg, @intCast(c.tp_world), 0, ecfg.allow_no_engram, ecfg.expert_profile, ecfg.expert_profile_save);
        defer fp.deinit(c.allocator);

        const qmode_hint = try ds41_weights.QuantMode.fromModelConfig(&c.active_model_cfg);
        const has_engram_hint = ((c.active_model_cfg.engram_layer_mask != 0 or c.active_model_cfg.engram_layer_ids_len > 0) and !ecfg.allow_no_engram);
        const has_mtp_hint = (ecfg.speculator_mode != .none and ecfg.speculator_mode != .dspine2 and c.active_model_cfg.mtp_num_hidden_layers > 0);
        // Reserve worst-case rank-3 VRAM for DSpine2 arenas (tail_mem 1520 MiB + 32 experts 1990 MiB).
        const dspine2_vram_bytes: u64 = if (ecfg.dspine2_model_spec != null) 3520 * 1024 * 1024 else 0;
        const ds41_extra_rt_vram: u64 = ds41_steer_vram +| dspine2_vram_bytes;
        const ds41_spec = arch_spec.specForGfxTarget(c.device.gfxTarget(c.gpu_ids[0]));
        const mtp_fp: ds41_mtp.MtpWeights.MtpFootprint = if (has_mtp_hint)
            try ds41_mtp.MtpWeights.estimateDirectoryFootprintWithIoEx(c.allocator, c.io, fitq2_dspark_path orelse pfp, &c.active_model_cfg, dsv41_chunk, @intCast(c.tp_world))
        else
            .{};
        const has_mtp_active = has_mtp_hint and (mtp_fp.weights_bytes > 0);
        if (fitq2_dspark_path != null and !has_mtp_active) {
            try out.print("Error: deepseek41 DSpark companion has no loadable draft weights\n", .{});
            return error.MissingMtpWeights;
        }
        const mem_avail = qwen4_runner.qsa_kvstream.readLinuxMemAvailableBytes();
        // Reserve worst-case per-rank host_embed bytes in the RAM planner: on multi-GPU KFD,
        // tryLoadSharedHostEmbed returns null if grantHostBufferAccess fails and falls back
        // to one host embedding allocation per rank.
        const host_embed_total_bytes: u64 = fp.embed_bytes *| @as(u64, c.tp_world);
        const host_embed_fits = resolveDs41HostRamCheck(
            mem_avail,
            c.ram_budget_mb,
            c.tp_world,
            0,
            host_embed_total_bytes,
            c.spill_dir != null,
        ).ok;

        const gpu_util = std.math.clamp(c.gpu_mem_util, 0.10, 0.98);
        const base_full_weights: u64 = fp.nonMoeBytes() +| fp.experts_resident_bytes +| mtp_fp.weights_bytes;
        const base_off_weights: u64 = fp.nonMoeBytes() +| mtp_fp.weights_bytes;

        var max_pb: u64 = 0;
        for (fp.layer_geoms) |g| max_pb = @max(max_pb, g.slot_stride_bytes);
        const min_slots_per_layer: u64 = @max(@as(u64, 8), c.active_model_cfg.num_experts_per_tok);
        const min_pool: u64 = @max(
            @as(u64, 512 * 1024 * 1024),
            @as(u64, fp.layer_geoms.len) * min_slots_per_layer * max_pb,
        );
        const explicit_moe_mb: ?usize = if (eff_moe_offload_pct) |pct|
            computeQwen4MoeOffloadBudget(&c.active_model_cfg, base_full_weights, base_off_weights, pct, min_pool)
        else
            null;
        var effective_ram_budget_mb: usize = blk_rb: {
            if (c.ram_budget_mb == 0) break :blk_rb 0;
            const host_embed_mb: usize = @intCast((host_embed_total_bytes + 1024 * 1024 - 1) / (1024 * 1024));
            if (ecfg.host_embed) break :blk_rb @max(@as(usize, 1), c.ram_budget_mb -| host_embed_mb);
            break :blk_rb c.ram_budget_mb;
        };
        var per_rank_ram_mb = perRankRamBudgetMb(effective_ram_budget_mb, c.tp_world);

        const ds41MemFloor = struct {
            fn calc(
                mc_ptr: *const model_config.ModelConfig,
                tp_world: u32,
                is_mtl: bool,
                engram_h: bool,
                mtp_h: bool,
                mtp_rt_b: u64,
                steer_b: u64,
                qm: ds41_weights.QuantMode,
                max_s: u32,
                chk: u32,
                span: u32,
                allow_no_eng: bool,
                kv_res_toks: u32,
                kv_i8_en: bool,
                kv_mode_val: kv_conv_pager.KvCacheMode,
                target_spec: arch_spec.ArchSpec,
                has_dspine2: bool,
            ) struct { kv: u64, scratch: u64, floor: u64 } {
                const tail_cone_en = util_mod.env.parseBoolTrue(util_mod.env.getSlice("HIX2_DS41_FITQ2_TAIL_CONE") orelse "0");
                const tail_borrow = ds41_runner.allowTailBorrow(
                    4,
                    tp_world,
                    chk,
                    !is_mtl and qm == .fitq2,
                    true,
                    tail_cone_en,
                );
                const rc = ds41_runner.RunnerConfig{
                    .fitq2_index_scratch = ds41_runner.fitq2IndexScratch(mc_ptr, tp_world, qm == .fitq2, !is_mtl and target_spec.id == .gfx1030, kv_res_toks, kv_i8_en),
                    .allow_tail_borrow = tail_borrow,
                    .min_verify_logits_cap = if (tp_world == 4 and qm == .fitq2 and util_mod.env.parseBoolTrue(util_mod.env.getSlice("HIX2_DS41_FITQ2_JOINT24") orelse "0")) 24 else if (has_dspine2) 24 else 1,
                    .max_seq_len = max_s,
                    .max_chunk = chk,
                    .prefill_span = span,
                    .allow_no_engram = allow_no_eng,
                    .kv_resident_tokens = kv_res_toks,
                    .kv_i8 = kv_i8_en,
                    .kv_mode = kv_mode_val,
                };
                const bk: hal.BackendKind = if (is_mtl) .metal else .kfd_aql;
                const kv = ds41_runner.KvState.estimateBytesForArch(mc_ptr, rc, target_spec, bk);
                const compact_cand_est = !is_mtl and qm == .fitq2 and target_spec.supportsPortableSdot4() and
                    mc_ptr.candidate_source_layer_id >= 0 and mc_ptr.candidate_topk_blocks > 0 and mc_ptr.candidate_block_size > 0 and
                    util_mod.env.getDsv41I8IdxMode() != .off and !tail_borrow;
                const scr = ds41_runner.Runner.estimateScratchBytesForInit(mc_ptr, rc, tp_world, 0, is_mtl, engram_h, mtp_h, qm, if (compact_cand_est) @as(usize, 0) else null);
                return .{ .kv = kv, .scratch = scr, .floor = kv +| scr +| mtp_rt_b +| steer_b };
            }
        }.calc;

        var kv_per_slot: u64 = 0;
        var scratch_b: u64 = 0;
        var wait_target: u64 = 0;
        var budget: u64 = 0;
        var offload_plan: AutoOffloadPlan = .{ .can_fit = false, .moe_offload_vram_mb = 0, .moe_offload_ram_mb = 0 };

        // Phase 1: residency-first search (prefer chunk=2048 dev_embed -> chunk=2048/1024 host_embed -> chunk=512)
        // before engaging Ds41MoePager.
        if (explicit_moe_mb == null) {
            const init_he = (c.host_embed_opt == @as(?bool, true));
            const init_full = if (init_he) base_full_weights -| fp.embed_bytes else base_full_weights;
            const probe_floor = ds41MemFloor(&c.active_model_cfg, @intCast(c.tp_world), false, has_engram_hint, has_mtp_active, mtp_fp.runtimeBytes(), ds41_extra_rt_vram, qmode_hint, ecfg.max_seq_len, default_chunk, 0, ecfg.allow_no_engram, ecfg.kv_resident_tokens, ecfg.kv_i8, ecfg.kv_mode, ds41_spec, ecfg.dspine2_model_spec != null);
            budget = computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(c.tp_world), gpu_util, @min(init_full +| probe_floor.floor, base_off_weights +| probe_floor.floor +| min_pool));

            const he_modes: []const bool = if (c.host_embed_opt != null or fp.embed_bytes == 0 or !host_embed_fits)
                &.{init_he}
            else
                &.{ false, true };
            const cand_chunks: []const u32 = if (explicit_chunk) |ec|
                &.{ec}
            else
                &.{ default_chunk, @min(default_chunk, 1024), @min(default_chunk, 512), @min(default_chunk, 256) };
            var found_resident = false;
            for (cand_chunks) |cand_chk| {
                const fl = ds41MemFloor(&c.active_model_cfg, @intCast(c.tp_world), false, has_engram_hint, has_mtp_active, mtp_fp.runtimeBytes(), ds41_extra_rt_vram, qmode_hint, ecfg.max_seq_len, cand_chk, 0, ecfg.allow_no_engram, ecfg.kv_resident_tokens, ecfg.kv_i8, ecfg.kv_mode, ds41_spec, ecfg.dspine2_model_spec != null);
                for (he_modes) |cand_he| {
                    // Only allow auto host_embed when moving embed.weight saves VRAM cleanly (check chunk=2048/1024 before chunk=512 dev).
                    if (cand_chk == dsv41_chunk or cand_he or he_modes.len == 1) {
                        const cand_full = if (cand_he) base_full_weights -| fp.embed_bytes else base_full_weights;
                        if (cand_full +| fl.floor <= budget) {
                            ecfg.max_chunk = cand_chk;
                            ecfg.host_embed = cand_he;
                            kv_per_slot = fl.kv;
                            scratch_b = fl.scratch;
                            offload_plan = .{ .can_fit = true, .moe_offload_vram_mb = 0, .moe_offload_ram_mb = 0 };
                            found_resident = true;
                            break;
                        }
                    }
                }
                if (found_resident) break;
                // Fallback for cand_chk=1024 with dev_embed if host_embed failed or skipped
                const fl_full = if (init_he) base_full_weights -| fp.embed_bytes else base_full_weights;
                if (fl_full +| fl.floor <= budget) {
                    ecfg.max_chunk = cand_chk;
                    ecfg.host_embed = init_he;
                    kv_per_slot = fl.kv;
                    scratch_b = fl.scratch;
                    offload_plan = .{ .can_fit = true, .moe_offload_vram_mb = 0, .moe_offload_ram_mb = 0 };
                    found_resident = true;
                    break;
                }
            }
            if (found_resident and c.host_embed_opt == null and ecfg.host_embed) {
                try out.print("[hix2-serve] deepseek41 auto-enabled --host-embed (saves {d} MiB/rank -> 100% MoE residency, chunk={d})\n", .{
                    fp.embed_bytes / (1024 * 1024),
                    ecfg.max_chunk,
                });
            }
        }

        // On offloaded DSv4.1, keeping embed.weight in pinned host RAM reclaims ~1.23 GiB/rank
        // for permanent resident experts with negligible decode lookup cost (one 10 KiB row/step).
        // When both --moe-offload-pct and --ram-budget are explicit, do not auto-enable host_embed
        // because host_embed_fits only checked embed bytes, not cold_experts + embed.
        if (!offload_plan.can_fit and c.host_embed_opt == null and !ecfg.host_embed and fp.embed_bytes > 0 and host_embed_fits and (explicit_moe_mb == null or c.ram_budget_mb == 0)) {
            ecfg.host_embed = true;
            if (c.ram_budget_mb > 0) {
                const host_embed_mb: usize = @intCast((host_embed_total_bytes + 1024 * 1024 - 1) / (1024 * 1024));
                effective_ram_budget_mb = @max(@as(usize, 1), c.ram_budget_mb -| host_embed_mb);
                per_rank_ram_mb = perRankRamBudgetMb(effective_ram_budget_mb, c.tp_world);
            }
            try out.print("[hix2-serve] deepseek41 auto-enabled --host-embed (saves {d} MiB/rank -> more resident experts)\n", .{
                fp.embed_bytes / (1024 * 1024),
            });
        }

        const full_weights: u64 = if (ecfg.host_embed) base_full_weights -| fp.embed_bytes else base_full_weights;
        const off_weights: u64 = if (ecfg.host_embed) base_off_weights -| fp.embed_bytes else base_off_weights;
        if (c.host_vision_opt) |hv| {
            const resolved_hv = resolveHostVisionPlacement(hv, !offload_plan.can_fit, host_embed_fits);
            try out.print("[hix2-serve] deepseek41 vision tower not loaded in this backend (0 B VRAM/RAM); requested host_vision={} (resolved={})\n", .{ hv, resolved_hv });
        }

        if (!offload_plan.can_fit) {
            ecfg.max_chunk = dsv41_chunk;
            const explicit_span_opt: ?usize = c.prefill_span_opt;
            const span_enabled_mode: bool = is_fitq2 and ecfg.fitq2_stage_prefill and (c.steer_file == null) and (c.capture_resid_dir == null);
            while (true) {
                const fl_base = ds41MemFloor(&c.active_model_cfg, @intCast(c.tp_world), false, has_engram_hint, has_mtp_active, mtp_fp.runtimeBytes(), ds41_extra_rt_vram, qmode_hint, ecfg.max_seq_len, ecfg.max_chunk, 0, ecfg.allow_no_engram, ecfg.kv_resident_tokens, ecfg.kv_i8, ecfg.kv_mode, ds41_spec, ecfg.dspine2_model_spec != null);
                const desired_kv_floor_base = fl_base.scratch +| mtp_fp.runtimeBytes() +| ds41_extra_rt_vram +| (@as(u64, ecfg.max_active_seqs) * fl_base.kv);
                wait_target = if (explicit_moe_mb) |mb|
                    (if (mb > 0) off_weights +| fl_base.floor +| (@as(u64, mb) * 1024 * 1024) else full_weights +| fl_base.floor)
                else
                    @min(full_weights +| fl_base.floor, off_weights +| fl_base.floor +| min_pool);

                budget = computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(c.tp_world), gpu_util, wait_target);
                const chosen_span: u32 = if (!span_enabled_mode)
                    0
                else if (explicit_span_opt) |es|
                    (if (es >= 2) @intCast(es) else 0)
                else
                    try resolveFitq2AutoPrefillSpan(&c.active_model_cfg, &fp, ecfg.max_chunk, budget, off_weights, desired_kv_floor_base, min_pool);
                ecfg.prefill_span = chosen_span;

                const fl = ds41MemFloor(&c.active_model_cfg, @intCast(c.tp_world), false, has_engram_hint, has_mtp_active, mtp_fp.runtimeBytes(), ds41_extra_rt_vram, qmode_hint, ecfg.max_seq_len, ecfg.max_chunk, ecfg.prefill_span, ecfg.allow_no_engram, ecfg.kv_resident_tokens, ecfg.kv_i8, ecfg.kv_mode, ds41_spec, ecfg.dspine2_model_spec != null);
                kv_per_slot = fl.kv;
                scratch_b = fl.scratch;
                const fixed_floor = fl.floor;
                const desired_kv_floor = scratch_b +| mtp_fp.runtimeBytes() +| ds41_extra_rt_vram +| (@as(u64, ecfg.max_active_seqs) * kv_per_slot);
                offload_plan = if (explicit_moe_mb) |mb|
                    resolveExplicitMoeOffload(budget, full_weights, off_weights, fixed_floor, per_rank_ram_mb, mb)
                else blk_auto: {
                    if (full_weights +| fixed_floor <= budget) {
                        break :blk_auto resolveAutoOffloadEx(budget, full_weights, off_weights, fixed_floor, per_rank_ram_mb, min_pool);
                    }
                    const pool_pct: u64 = if (ecfg.fitq2_stage_prefill) 99 else 95;
                    const with_multi_kv = resolveAutoOffloadExWithPct(budget, full_weights, off_weights, desired_kv_floor, per_rank_ram_mb, min_pool, pool_pct);
                    if (with_multi_kv.can_fit) break :blk_auto with_multi_kv;
                    break :blk_auto resolveAutoOffloadExWithPct(budget, full_weights, off_weights, fixed_floor, per_rank_ram_mb, min_pool, pool_pct);
                };
                if (offload_plan.can_fit and offload_plan.moe_offload_vram_mb > 0 and
                    ecfg.fitq2_stage_prefill and explicit_moe_mb == null and (c.tp_world == 2 or c.tp_world == 4))
                {
                    const room = budget -| off_weights -| desired_kv_floor;
                    if (try fitq2StagedPoolMb(&fp, offload_plan.moe_offload_vram_mb, room, min_pool)) |pool_mb| {
                        offload_plan.moe_offload_vram_mb = pool_mb;
                    } else if (explicit_chunk == null and ecfg.max_chunk > 512) {
                        // Otherwise retain the detailed staging error below.
                        offload_plan.can_fit = false;
                    } else if (stage_prefill_auto) {
                        ecfg.fitq2_stage_prefill = false;
                    }
                }
                if (offload_plan.can_fit or explicit_chunk != null or ecfg.max_chunk <= 512) break;
                ecfg.max_chunk = @max(@as(u32, 512), ecfg.max_chunk / 2);
            }
        }

        if (!offload_plan.can_fit) {
            try out.print("Error: insufficient VRAM per rank for deepseek41 context={d} TP={d} (need >= {d} MiB, budget {d} MiB at util={d:.2}); pass --max-seq-len <n> or more GPUs\n", .{
                ecfg.max_seq_len,
                c.tp_world,
                wait_target / (1024 * 1024),
                budget / (1024 * 1024),
                gpu_util,
            });
            return error.OutOfMemory;
        }
        const active_host_embed_bytes: u64 = if (ecfg.host_embed) host_embed_total_bytes else 0;
        var fitq2_stage_bytes: u64 = 0;
        if (offload_plan.moe_offload_vram_mb > 0) {
            if (ecfg.fitq2_stage_prefill) {
                const pack_loan = util_mod.env.parseBoolTrue(util_mod.env.getSlice("HIX2_DS41_FITQ2_PACK_LOAN") orelse "0");
                if (fp.tp_plan.fitq2PairBankEligible(pack_loan) and
                    util_mod.env.parseBoolTrue(util_mod.env.getSlice("HIX2_DS41_FITQ2_BANK_CREDIT") orelse "0"))
                {
                    ecfg.fitq2_bank_budget_bytes = try fp.fitq2BankBytes(offload_plan.moe_offload_vram_mb);
                }
                fitq2_stage_bytes = try fp.fitq2StageBytes(offload_plan.moe_offload_vram_mb);
                const min_required = off_weights +| scratch_b +| mtp_fp.runtimeBytes() +| ds41_extra_rt_vram +| kv_per_slot +|
                    (@as(u64, offload_plan.moe_offload_vram_mb) *| (1024 * 1024)) +| fitq2_stage_bytes;
                if (min_required > budget) {
                    try out.print("Error: FITQ2 prefill staging needs {d} MiB per rank including both VRAM banks and one slot, with {d} MiB available\n", .{ min_required / (1024 * 1024), budget / (1024 * 1024) });
                    return error.OutOfMemory;
                }
            }
            if (c.spill_dir != null) {
                spill = try resolveSpillPaths(c.allocator, c.io, c.spill_dir);
            }
            const min_vram_slots = @max(@as(usize, 8), c.active_model_cfg.num_experts_per_tok);
            const per_rank_cold_bytes = if (qmode_hint == .fitq2)
                (try fp.fitq2Placement(offload_plan.moe_offload_vram_mb)).ram_bytes
            else
                try expert_pager.Ds41MoePager.computeColdBackingBytes(
                    c.allocator,
                    fp.layer_geoms,
                    fp.tp_plan.n_experts_local,
                    .{
                        .vram_budget_mb = offload_plan.moe_offload_vram_mb,
                        .min_slots_per_layer = min_vram_slots,
                    },
                );
            const ram_check = resolveDs41HostRamCheck(
                mem_avail,
                c.ram_budget_mb,
                c.tp_world,
                per_rank_cold_bytes,
                active_host_embed_bytes,
                c.spill_dir != null,
            );
            if (!ram_check.ok) {
                try out.print(
                    "Error: deepseek41 host RAM requirement ({d:.2} GiB cold MoE + {d:.2} GiB host embed across TP={d}) " ++
                        "exceeds safe host RAM limit {d:.2} GiB (MemAvailable={d:.2} GiB); pass --spill-dir <path> and --ram-budget-mb <mb>\n",
                    .{
                        @as(f64, @floatFromInt(ram_check.total_cold_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(active_host_embed_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        c.tp_world,
                        @as(f64, @floatFromInt(ram_check.usable_ram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(mem_avail orelse ram_check.usable_ram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    },
                );
                return error.OutOfHostRam;
            }
            ecfg.moe_offload_vram_mb = offload_plan.moe_offload_vram_mb;
            ecfg.moe_offload_ram_mb = ram_check.per_rank_ram_mb;
            ecfg.moe_offload_disk_path = spill.moe_path;
            if (is_fitq2 and !c.sdma_explicit) {
                c.device.setSdmaEnabled(true);
                try out.print("[hix2-serve] deepseek41 FITQ2 offload auto-enabled SDMA (pass --no-sdma or HIX2_SDMA=0 to disable)\n", .{});
            }
            try out.print("[hix2-serve] deepseek41 enabled {s} (moe_offload_vram_mb={d} ram_mb={d} spill={s} span={d} TP={d} full_w={d:.2}GiB kv={d}MiB scr={d}MiB budget={d:.2}GiB)\n", .{
                if (is_fitq2) "FITQ2 static expert placement" else "Ds41MoePager",
                ecfg.moe_offload_vram_mb,
                ecfg.moe_offload_ram_mb,
                spill.moe_path orelse "none",
                ecfg.prefill_span,
                c.tp_world,
                @as(f64, @floatFromInt(full_weights)) / (1024.0 * 1024.0 * 1024.0),
                kv_per_slot / (1024 * 1024),
                scratch_b / (1024 * 1024),
                @as(f64, @floatFromInt(budget)) / (1024.0 * 1024.0 * 1024.0),
            });
        } else if (active_host_embed_bytes > 0) {
            const he_ram_check = resolveDs41HostRamCheck(
                mem_avail,
                c.ram_budget_mb,
                c.tp_world,
                0,
                active_host_embed_bytes,
                c.spill_dir != null,
            );
            if (!he_ram_check.ok) {
                try out.print(
                    "Error: deepseek41 host embeddings require {d:.2} GiB across TP={d}, " ++
                        "exceeding safe host RAM limit {d:.2} GiB (MemAvailable={d:.2} GiB)\n",
                    .{
                        @as(f64, @floatFromInt(active_host_embed_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        c.tp_world,
                        @as(f64, @floatFromInt(he_ram_check.usable_ram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(mem_avail orelse he_ram_check.usable_ram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    },
                );
                return error.OutOfHostRam;
            }
        }

        const w_active: u64 = (if (ecfg.moe_offload_vram_mb > 0)
            off_weights +| (@as(u64, ecfg.moe_offload_vram_mb) * 1024 * 1024)
        else
            full_weights) +| fitq2_stage_bytes;
        const ring_vram_budget = budget -| (w_active +| scratch_b +| mtp_fp.runtimeBytes() +| ds41_extra_rt_vram);
        const derived_slot_cap = ds41_engine.maxBatchSlotsFor(ds41_spec, &c.active_model_cfg, 2, ring_vram_budget);
        ecfg.max_active_seqs = @min(ecfg.max_active_seqs, derived_slot_cap);
        while (ecfg.max_active_seqs > 1 and
            (w_active +| scratch_b +| mtp_fp.runtimeBytes() +| ds41_steer_vram +| (@as(u64, ecfg.max_active_seqs) * kv_per_slot)) > budget)
        {
            ecfg.max_active_seqs -= 1;
        }
        if (ecfg.kv_resident_tokens > 0) {
            const ring_plan = try ds41_kvstream.planFromModelConfig(
                &c.active_model_cfg,
                ds41_spec,
                2,
                ecfg.max_seq_len,
                8,
                ecfg.kv_resident_tokens,
                1,
                true,
                c.topo.backend,
            );
            if (ring_plan.enabled) {
                const host_headroom: u64 = 8 * 1024 * 1024 * 1024;
                const per_slot_host_bytes: u64 = ring_plan.host_total_bytes *| @as(u64, c.tp_world);
                if (ds41_kvstream.readLinuxMemAvailableBytes()) |ring_mem_avail| {
                    while (ecfg.max_active_seqs > 1 and
                        (per_slot_host_bytes *| @as(u64, ecfg.max_active_seqs) +| host_headroom) > ring_mem_avail)
                    {
                        ecfg.max_active_seqs -= 1;
                    }
                    if ((per_slot_host_bytes +| host_headroom) > ring_mem_avail) {
                        try out.print(
                            "Error: deepseek41 --kv-resident={d} requires {d:.2} GiB host mirror across TP={d} (+8 GiB headroom), exceeding MemAvailable={d:.2} GiB\n",
                            .{
                                ecfg.kv_resident_tokens,
                                @as(f64, @floatFromInt(per_slot_host_bytes)) / (1024.0 * 1024.0 * 1024.0),
                                c.tp_world,
                                @as(f64, @floatFromInt(ring_mem_avail)) / (1024.0 * 1024.0 * 1024.0),
                            },
                        );
                        return error.OutOfHostRam;
                    }
                }
                try out.print(
                    "[hix2-serve] deepseek41 mla_kvstream enabled (kv_resident={d} owners={d} host_per_slot={d:.2}GiB vram_ring_per_slot={d:.1}MiB max_seqs={d})\n",
                    .{
                        ecfg.kv_resident_tokens,
                        ring_plan.n_owners,
                        @as(f64, @floatFromInt(ring_plan.host_total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(ring_plan.vram_total_bytes)) / (1024.0 * 1024.0),
                        ecfg.max_active_seqs,
                    },
                );
            }
        }
    } else if (ds41_steer_vram > 0 and gpu0.vram_bytes > 0) {
        const qmode_mtl = try ds41_weights.QuantMode.fromModelConfig(&c.active_model_cfg);
        const has_engram_mtl = ((c.active_model_cfg.engram_layer_mask != 0 or c.active_model_cfg.engram_layer_ids_len > 0) and !ecfg.allow_no_engram);
        const has_mtp_mtl = (ecfg.speculator_mode != .none and c.active_model_cfg.mtp_num_hidden_layers > 0);
        const mtl_spec = arch_spec.specForGfxTarget(c.device.gfxTarget(c.gpu_ids[0]));
        const mtl_rc = ds41_runner.RunnerConfig{
            .max_seq_len = ecfg.max_seq_len,
            .max_chunk = ecfg.max_chunk,
            .allow_no_engram = ecfg.allow_no_engram,
            .kv_resident_tokens = ecfg.kv_resident_tokens,
            .kv_i8 = ecfg.kv_i8,
        };
        const mtl_kv = ds41_runner.KvState.estimateBytesForArch(&c.active_model_cfg, mtl_rc, mtl_spec, .metal);
        const mtl_scr = ds41_runner.Runner.estimateScratchBytesEx(&c.active_model_cfg, mtl_rc, 1, 0, true, has_engram_mtl, has_mtp_mtl, qmode_mtl);
        const mtl_w: u64 = if (ds41_weights.measureModelFootprintIo(c.allocator, c.io, pfp, c.active_model_cfg, 1, 0, ecfg.allow_no_engram)) |fp_val| blk_mw: {
            var fp_mut = fp_val;
            defer fp_mut.deinit(c.allocator);
            const full_w = fp_mut.nonMoeBytes() +| fp_mut.experts_resident_bytes;
            break :blk_mw if (ecfg.host_embed) full_w -| fp_mut.embed_bytes else full_w;
        } else |_| 0;
        const mtl_mtp_rt: u64 = if (has_mtp_mtl) blk_mr: {
            const mtp_fp = ds41_mtp.MtpWeights.estimateDirectoryFootprintEx(c.allocator, fitq2_dspark_path orelse pfp, &c.active_model_cfg, ecfg.max_chunk, 1) catch break :blk_mr 0;
            break :blk_mr mtp_fp.runtimeBytes();
        } else 0;
        const gpu_util = std.math.clamp(c.gpu_mem_util, 0.10, 0.98);
        const mtl_fixed = mtl_w +| mtl_scr +| mtl_mtp_rt +| ds41_steer_vram;
        const mtl_budget = computeMinAvailVram(c.io, c.allocator, c.topo, 1, gpu_util, mtl_fixed +| mtl_kv);
        const planned = planMetalDs41SteerMaxSeqs(mtl_budget, mtl_fixed, mtl_kv, ecfg.max_active_seqs) orelse {
            try out.print("Error: insufficient Metal VRAM for deepseek41 with --steer-file (need >= {d} MiB incl. {d} MiB GLP buffers, budget {d} MiB at util={d:.2})\n", .{
                (mtl_fixed +| mtl_kv) / (1024 * 1024),
                ds41_steer_vram / (1024 * 1024),
                mtl_budget / (1024 * 1024),
                gpu_util,
            });
            return error.OutOfMemory;
        };
        ecfg.max_active_seqs = planned;
    }

    const ds41_auto_sh_path = if (c.spotlight_head_path == null)
        try spotlight_head_mod.autoDetectSpotlightHeadPath(c.allocator, c.io, pfp)
    else
        null;
    defer if (ds41_auto_sh_path) |p| c.allocator.free(p);
    ecfg.spotlight_head_path = c.spotlight_head_path orelse ds41_auto_sh_path;

    // Resolve default per-checkpoint sidecar path for `tune-experts` or auto-save when MoE offload is active.
    var auto_sidecar_path: ?[]u8 = null;
    defer if (auto_sidecar_path) |p| c.allocator.free(p);
    var tune_baseline_prof: ?expert_profile_mod.ExpertProfile = null;
    defer if (tune_baseline_prof) |*bp| bp.deinit();
    var tune_baseline_label: []const u8 = "natural";
    var tune_out_resolved: ?[]const u8 = null;
    const has_explicit_legacy_order = util_mod.env.getSlice("HIX2_DS41_FITQ2_EXPERT_ORDER") != null;
    if (c.tune_experts_mode or (c.topo.backend != .metal and c.expert_profile == null and c.expert_profile_save == null and !c.no_expert_profile_save and !has_explicit_legacy_order and ecfg.moe_offload_vram_mb > 0)) {
        const id_sc = try ds41_weights.checkpointIdentity(c.allocator, c.io, pfp, &c.active_model_cfg, try ds41_weights.QuantMode.fromModelConfig(&c.active_model_cfg));
        defer c.allocator.free(id_sc.checkpoint_fingerprint);
        if (c.tune_experts_mode and c.tune_out_path != null) {
            tune_out_resolved = c.tune_out_path.?;
        } else {
            auto_sidecar_path = try expert_profile_mod.resolveSidecarPathWithFallback(
                c.allocator,
                c.io,
                pfp,
                id_sc.checkpoint_fingerprint,
                util_mod.env.getSlice("XDG_CACHE_HOME"),
                util_mod.env.getSlice("HOME"),
            );
            tune_out_resolved = auto_sidecar_path.?;
        }
        if (c.tune_experts_mode) {
            const target_path = tune_out_resolved.?;
            if (expert_profile_mod.ExpertProfile.loadWithBootstrapForCheckpoint(c.allocator, c.io, target_path, target_path, id_sc)) |bp_opt| {
                if (bp_opt) |bp| {
                    tune_baseline_prof = bp;
                    tune_baseline_label = "prior-sidecar";
                }
            } else |err| {
                try out.print("[hix2-tune-experts] WARNING: ignoring existing sidecar {s} ({s})\n", .{ target_path, @errorName(err) });
            }
            ecfg.expert_profile = if (tune_baseline_prof != null) target_path else null;
            ecfg.expert_profile_save = target_path;
        } else if (auto_sidecar_path) |sc_path| {
            // Auto-load only if present & identity matches; mismatch warns and bootstraps cleanly.
            if (expert_profile_mod.ExpertProfile.loadWithBootstrapForCheckpoint(c.allocator, c.io, sc_path, sc_path, id_sc)) |existing_opt| {
                if (existing_opt) |existing_val| {
                    var ex = existing_val;
                    ex.deinit();
                    ecfg.expert_profile = sc_path;
                    ecfg.expert_profile_save = sc_path;
                    try out.print("[hix2-serve] deepseek41 auto-loaded expert profile sidecar: {s} (opt out: --no-expert-profile-save)\n", .{sc_path});
                } else {
                    ecfg.expert_profile = sc_path;
                    ecfg.expert_profile_save = sc_path;
                    try out.print("[hix2-serve] deepseek41 auto expert-profile sidecar enabled: {s} (bootstrap from fitq_stats.json; opt out: --no-expert-profile-save)\n", .{sc_path});
                }
            } else |err| {
                try out.print("[hix2-serve] WARNING: auto expert-profile sidecar {s} rejected ({s}); bootstrapping from fitq_stats.json\n", .{ sc_path, @errorName(err) });
                ecfg.expert_profile = null;
                ecfg.expert_profile_save = sc_path;
            }
        }
    }

    var hal_devs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
    const dev_indices = collectHalDevIndices(c.topo, c.tp_world, &hal_devs);
    const eng = try ds41_engine.DeepSeek41Engine.initEx(
        c.allocator,
        c.io,
        c.device,
        c.topo,
        dev_indices,
        c.q,
        opts.sig,
        c.hsaco_dir,
        c.mem_kind,
        pfp,
        c.active_model_cfg,
        ecfg,
        out,
    );
    defer eng.deinit();

    if (c.tune_experts_mode) {
        const tok_path = c.tokenizer_path orelse try std.fmt.allocPrint(c.allocator, "{s}/tokenizer.json", .{pfp});
        defer if (c.tokenizer_path == null) c.allocator.free(tok_path);
        const res_local = eng.w_ranks[0].fitq2_vram_slots_per_layer;
        const ep_world = eng.w.tp_plan.moe_ep_world;
        const res_global = tune_experts_mod.computeGlobalResidentSlots(res_local, ep_world, eng.w.mc.n_routed_experts);
        try tune_experts_mod.runTuneOnEngine(c.allocator, c.io, eng, .{
            .tokenizer_path = tok_path,
            .corpus_path = c.tune_corpus_path,
            .out_path = tune_out_resolved.?,
            .max_tokens = c.tune_max_tokens,
            .resident_per_layer = res_global,
            .ep_world = ep_world,
            .baseline_order = if (tune_baseline_prof) |*bp| bp.order() else null,
            .baseline_label = tune_baseline_label,
        }, out);
        return;
    }

    // Best-effort exact-range mlock() across distinct rank host_embed arenas outside the banner log callback.
    for (eng.w_ranks, 0..) |*rk_w, ri| {
        if (!rk_w.host_embed) continue;
        const ea = rk_w.embed_host_arena orelse continue;
        const hp = ea.buf.host_ptr orelse continue;
        const addr = @intFromPtr(hp);
        var dup = false;
        for (eng.w_ranks[0..ri]) |prev_w| {
            if (prev_w.embed_host_arena) |pea| {
                if (pea.buf.host_ptr) |php| {
                    if (@intFromPtr(php) == addr) {
                        dup = true;
                        break;
                    }
                }
            }
        }
        if (!dup) rk_w.host_embed_mlocked = ebpf_monitor.tryMlockRange(addr, ea.buf.size);
    }

    try serveHttpWithModel(
        c,
        eng,
        null,
        0,
        null,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *ds41_engine.DeepSeek41Engine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const integ = ebpf_monitor.checkHostIntegrity(null, false);
                const vm_t = ebpf_monitor.snapshotTelemetry(cmn.io, cmn.allocator);
                var he_mlocked = false;
                for (eng_ptr.w_ranks) |rk_w| {
                    if (rk_w.host_embed_mlocked) {
                        he_mlocked = true;
                        break;
                    }
                }
                const steer_mode_s: []const u8 = if (eng_ptr.rn.steer) |*st| @tagName(st.plan.mode) else if (eng_ptr.rn.act_prog != null) "asp" else "off";
                try w.print(
                    "[hix2-serve] arch=deepseek41 model={s} quant={s} tp={d} layers={d} engram={s} mtp={s} kv={s} max_seq_len={d} chunk={d} span={d} max_seqs={d} host_cache={d}MiB host_embed={} host_embed_mlocked={} offload_vram={d}MiB resident={d:.2}GiB steer={s} memlock_unlimited={} compact_unevictable={} evicted_ms={d}",
                    .{
                        cmn.served_model_name,
                        @tagName(eng_ptr.w.mc.quant_format),
                        eng_ptr.w_ranks.len,
                        eng_ptr.w.layers.len,
                        if (eng_ptr.w.engram != null) "nvme_mxfp8" else "off",
                        if (eng_ptr.mtp_rt) |*mr| (if (mr.mw.is_fitq2) "dspark_fitq2" else "dspark_mxfp") else "off",
                        if (eng_ptr.cfg.kv_resident_tokens > 0) "ring" else if (eng_ptr.cfg.kv_mode != .fp16) @tagName(eng_ptr.cfg.kv_mode) else if (eng_ptr.cfg.kv_i8) "i8_g32" else "f16",
                        eng_ptr.cfg.max_seq_len,
                        eng_ptr.cfg.max_chunk,
                        eng_ptr.cfg.prefill_span,
                        eng_ptr.slots.len,
                        eng_ptr.host_prefix_cache.max_bytes / (1024 * 1024),
                        eng_ptr.w.host_embed,
                        he_mlocked,
                        eng_ptr.cfg.moe_offload_vram_mb,
                        @as(f64, @floatFromInt(eng_ptr.w.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        steer_mode_s,
                        integ.memlock_unlimited,
                        integ.compact_unevictable_allowed,
                        vm_t.evicted_ms,
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
                if (eng_ptr.w.host_embed and !he_mlocked and !integ.memlock_unlimited) {
                    try w.print("[WARN] host_embed mlock() skipped/denied (memlock_unlimited={} compact_unevictable={})\n", .{
                        integ.memlock_unlimited, integ.compact_unevictable_allowed,
                    });
                }
            }
        }.log,
        out,
    );
}

fn planMetalDs41SteerMaxSeqs(budget: u64, fixed_bytes: u64, kv_per_slot: u64, requested: usize) ?usize {
    if (fixed_bytes +| kv_per_slot > budget) return null;
    var n = @max(@as(usize, 1), requested);
    while (n > 1 and (fixed_bytes +| (@as(u64, n) *| kv_per_slot)) > budget) {
        n -= 1;
    }
    return n;
}

fn collectHalDevIndices(topo: hal.TopologyInfo, tp_world: u32, out: *[abi.HIX2_TP_MAX_WORLD]u32) []const u32 {
    const n: usize = @intCast(tp_world);
    for (0..n) |ri| {
        out[ri] = topo.gpus[ri].dev_idx;
    }
    return out[0..n];
}

pub const Lfm3ServeOpts = struct {
    common: CommonServeOpts,
    sig: *hal.Signal,
    kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null,
};

pub fn runLfm3Serve(opts: Lfm3ServeOpts, out: anytype) !void {
    if (comptime !build_options.enable_lfm3) {
        return rejectExcludedModel("lfm3", out);
    } else return runLfm3ServeImpl(opts, out);
}

fn runLfm3ServeImpl(opts: Lfm3ServeOpts, out: anytype) !void {
    const c = opts.common;
    try rejectMistral5OnlyServeOpts(false, c.mtp_steps_explicit, out);
    const lfm3_kv_mode: kv_conv_pager.KvCacheMode = opts.kv_cache_mode_opt orelse .fp16;
    if (lfm3_kv_mode == .int8_per32) {
        try out.print("Error: lfm3_omni supports --kv-cache fp16 or hi2-8b|hi2-6b|hi2-5b|hi2-4b|hi4-kv (not int8)\n", .{});
        return error.InvalidArgs;
    }
    if (kv_conv_pager.isHi2Kv(lfm3_kv_mode) and c.active_model_cfg.is_d1) {
        try out.print("Error: --kv-cache '{s}' is not supported with LFM3 D1 attention\n", .{@tagName(lfm3_kv_mode)});
        return error.InvalidArgs;
    }
    const pfp = c.pack_file_path orelse {
        try out.print("Error: lfm3_omni serving requires --model <dir|repo|pack>\n", .{});
        return error.InvalidArgs;
    };
    if (c.tp_world > 1) {
        try out.print("Error: lfm3_omni currently supports 1 GPU only\n", .{});
        return error.InvalidArgs;
    }
    if (c.ram_budget_mb > 0 or c.spill_dir != null) {
        try out.print("Error: lfm3_omni does not support --ram-budget-mb or --spill-dir\n", .{});
        return error.InvalidArgs;
    }
    try rejectNonQwen4MoeServeOpts(c.moe_topk, c.moe_token_alpha_explicit, out);
    try rejectNonQwen4AdaptiveSkip(c.moe_adaptive_skip, out);
    try rejectUnsupportedMoeSsdCache(c.moe_ssd_cache orelse c.nvme_offload_dir, "lfm3", out);
    const lfm3_max_seq: u32 = @intCast(c.max_seq_len_opt orelse @min(@as(usize, 32768), c.active_model_cfg.max_position_embeddings));
    const lfm3_cu_count: u32 = if (c.topo.num_gpus > 0 and c.topo.gpus[0].simd_count > 0)
        @max(@as(u32, 1), c.topo.gpus[0].simd_count / 2)
    else
        72;
    var lfm3_has_vision = c.active_model_cfg.arch != .lfm3;
    var lfm3_has_audio = c.active_model_cfg.arch != .lfm3 and c.active_model_cfg.arch != .lfm3_vl;
    var lfm3_has_speech = c.active_model_cfg.arch != .lfm3 and c.active_model_cfg.arch != .lfm3_vl;
    var lfm3_weights_bytes: usize = 0;
    if (lfm3_loader.isFitq2Path(c.io, pfp)) {
        lfm3_has_vision = false;
        lfm3_has_audio = false;
        lfm3_has_speech = false;
        const est = try lfm3_loader.estimateFitq2TextBackboneVram(c.allocator, c.io, pfp);
        lfm3_weights_bytes = est.weights_bytes;
    } else if (hix2pack.Hix2PackStream.open(c.allocator, pfp, false, false)) |pf_val| {
        var pf = pf_val;
        defer pf.deinit();
        lfm3_has_vision = pf.getEntry("model.vision_tower.patchifier.weight") != null;
        lfm3_has_audio = pf.getEntry("model.audio_encoder.downsample.conv_in.weight") != null;
        lfm3_has_speech = pf.getEntry("model.depth_decoder.depth_linear.weight") != null and
            pf.getEntry("audio_tokenizer.decoder.lin.weight") != null;
        var text_bytes: usize = 32 * 1024 * 1024;
        for (pf.entries) |e| {
            if (std.mem.startsWith(u8, e.name, "model.vision_tower.") or
                std.mem.startsWith(u8, e.name, "model.audio_encoder.") or
                std.mem.startsWith(u8, e.name, "model.depth_decoder.") or
                std.mem.startsWith(u8, e.name, "audio_tokenizer.") or
                std.mem.startsWith(u8, e.name, "model.multi_modal_projector.")) continue;
            text_bytes += (@as(usize, @intCast(e.byte_len)) + 255) & ~@as(usize, 255);
        }
        if (text_bytes > 32 * 1024 * 1024) lfm3_weights_bytes = text_bytes;
    } else |_| {}
    const auto_sh_path = if (c.spotlight_head_path == null)
        try lfm3_loader.autoDetectSpotlightHeadPath(c.allocator, c.io, pfp)
    else
        null;
    defer if (auto_sh_path) |p| c.allocator.free(p);
    const resolved_sh_path = c.spotlight_head_path orelse auto_sh_path;

    var ecfg = lfm3_engine.EngineConfig{
        .max_seq_len = lfm3_max_seq,
        .max_chunk = if (c.active_model_cfg.is_d1) @min(lfm3_max_seq, 4096) else 256,
        .max_active_seqs = std.math.clamp(c.max_active_seqs, 1, lfm3_engine.max_batch_slots),
        .served_model_name = c.served_model_name,
        .vision = !c.no_vision and !c.spotlight and lfm3_has_vision,
        .lm_head_i8 = c.lm_head_i8,
        .audio = !c.spotlight and lfm3_has_audio,
        .speech = !c.spotlight and lfm3_has_speech,
        .enforce_zero_eager_decode = true,
        .weights_bytes_override = lfm3_weights_bytes,
        .steer_file = c.steer_file,
        .steer_alpha = c.steer_alpha,
        .steer_layers = c.steer_layers,
        .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
        .steer_vram_bytes = if (c.steer_file) |sf|
            try glp_runtime.probeFileDeviceVramBytes(
                c.allocator,
                c.io,
                sf,
                lfm3_runner.glpHookTable(),
                lfm3_cfg.Lfm3Config.layers,
                c.steer_allow_hook_mismatch,
                c.steer_layers,
            )
        else
            0,
        .spotlight_head_path = resolved_sh_path,
        .is_d1 = c.active_model_cfg.is_d1,
        .kv_mode = lfm3_kv_mode,
    };
    var min_lfm_cfg = ecfg;
    min_lfm_cfg.max_active_seqs = 1;
    if (min_lfm_cfg.is_d1 and min_lfm_cfg.max_chunk > 512) min_lfm_cfg.max_chunk = 512;
    const lfm_min_need = lfm3_engine.estimateVramBytes(min_lfm_cfg);
    const lfm_util = std.math.clamp(c.gpu_mem_util, 0.10, 0.98);
    const budget: u64 = if (c.topo.num_gpus > 0 and c.topo.gpus[0].vram_bytes > 0)
        computeMinAvailVram(c.io, c.allocator, c.topo, 1, lfm_util, lfm_min_need)
    else
        @intFromFloat(@as(f64, @floatFromInt(32 * @as(u64, 1024 * 1024 * 1024))) * lfm_util);
    while (ecfg.max_active_seqs > 1 and lfm3_engine.estimateVramBytes(ecfg) > budget) ecfg.max_active_seqs -= 1;
    if (ecfg.is_d1 and ecfg.max_chunk > 512) {
        const Lfm3FitCtx = struct {
            cfg: lfm3_engine.EngineConfig,
            budget_bytes: u64,
            fn fits(ctx: @This(), chunk: u32) bool {
                var c_try = ctx.cfg;
                c_try.max_chunk = chunk;
                return lfm3_engine.estimateVramBytes(c_try) <= ctx.budget_bytes;
            }
        };
        ecfg.max_chunk = chunk_policy.resolveChunkWithFallback(ecfg.max_chunk, 512, Lfm3FitCtx{
            .cfg = ecfg,
            .budget_bytes = budget,
        }, Lfm3FitCtx.fits);
    }
    if (lfm3_engine.estimateVramBytes(ecfg) > budget) {
        try out.print("Error: insufficient VRAM for lfm3_omni context={d} (need {d} MiB, budget {d} MiB); pass --max-seq-len <n>\n", .{
            ecfg.max_seq_len,
            lfm3_engine.estimateVramBytes(ecfg) / (1024 * 1024),
            budget / (1024 * 1024),
        });
        return error.OutOfMemory;
    }
    if (!ecfg.is_d1) {
        const lfm3_est_256 = lfm3_engine.estimateVramBytes(ecfg);
        const lfm3_rn_256 = lfm3_runner.Runner.bytes(256, @intCast(ecfg.max_active_seqs)) + 256 * lfm3_cfg.Lfm3Config.hidden * 2;
        const lfm3_rn_512 = lfm3_runner.Runner.bytes(512, @intCast(ecfg.max_active_seqs)) + 512 * lfm3_cfg.Lfm3Config.hidden * 2;
        const lfm3_per_tok: u64 = (lfm3_rn_512 - lfm3_rn_256) / 256;
        const lfm3_rem: u64 = budget -| (lfm3_est_256 -| (256 * lfm3_per_tok));
        ecfg.max_chunk = chunk_policy.selectPrefillChunk(.{
            .cu_count = lfm3_cu_count,
            .tp_world = 1,
            .avail_scratch_vram = lfm3_rem,
            .scratch_bytes_per_tok = lfm3_per_tok,
            .cu_tok_mult = if (lfm3_cu_count <= 40) 28 else 8,
        });
        while (ecfg.max_chunk > 256 and lfm3_engine.estimateVramBytes(ecfg) > budget) ecfg.max_chunk -= 64;
    }
    const eng = try lfm3_engine.Lfm3Engine.initFromPack(c.allocator, c.io, c.device, c.q, opts.sig, c.hsaco_dir, c.mem_kind, pfp, ecfg);
    defer eng.deinit();
    if (eng.calibration == null and ecfg.is_d1) {
        if (c.tokenizer_path) |tp| {
            if (std.fs.path.dirname(tp)) |dir| {
                const cp = std.fmt.allocPrint(c.allocator, "{s}/calibration.json", .{dir}) catch null;
                if (cp) |p| {
                    defer c.allocator.free(p);
                    eng.loadCalibrationFile(p) catch {};
                }
            }
        }
        if (eng.calibration == null) {
            if (std.fs.path.dirname(pfp)) |dir| {
                const cp = std.fmt.allocPrint(c.allocator, "{s}/calibration.json", .{dir}) catch null;
                if (cp) |p| {
                    defer c.allocator.free(p);
                    eng.loadCalibrationFile(p) catch {};
                }
            }
        }
    }
    attachVcnAuto(eng, c, "LFM3", out);

    try serveHttpWithModel(
        c,
        eng,
        null,
        lfm3_engine.image_token_id,
        null,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *lfm3_engine.Lfm3Engine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const mc = eng_ptr.cfg;
                try w.print("[hix2-serve] arch={s} model={s} max_seq_len={d} chunk={d} max_seqs={d} vram_est={d}MiB", .{
                    @tagName(cmn.active_model_cfg.arch),
                    cmn.served_model_name,
                    mc.max_seq_len,
                    mc.max_chunk,
                    mc.max_active_seqs,
                    lfm3_engine.estimateVramBytes(mc) / (1024 * 1024),
                });
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

/// Rejects serve options that are not supported by the selected model family.
fn rejectQwen4OnlyServeOpts(
    steer_file: ?[]const u8,
    moe_topk: ?u32,
    moe_token_alpha_explicit: bool,
    out: anytype,
) !void {
    if (steer_file != null) {
        try out.print("Error: --steer-file GLP steering is supported on qwen4_moe, mistral5, lfm3_omni, muse_glimmer, and deepseek41 only\n", .{});
        return error.InvalidArgs;
    }
    return rejectNonQwen4MoeServeOpts(moe_topk, moe_token_alpha_explicit, out);
}

pub fn rejectMistral5OnlyServeOpts(no_vision: bool, mtp_steps_explicit: bool, out: anytype) !void {
    if (no_vision) {
        try out.print("Error: --no-vision is currently supported on mistral5, qwen4, lfm3, and inkling2 only\n", .{});
        return error.InvalidArgs;
    }
    if (mtp_steps_explicit) {
        try out.print("Error: --mtp-steps is currently supported on mistral5 and deepseek41 only\n", .{});
        return error.InvalidArgs;
    }
}

fn rejectNonQwen4AdaptiveSkip(mode: moe_adaptive_skip.MoeAdaptiveSkipMode, out: anytype) !void {
    if (mode != .off) {
        try out.print("Error: --moe-adaptive-skip auto is currently supported on qwen4_moe only\n", .{});
        return error.InvalidArgs;
    }
}

fn rejectUnsupportedMoeSsdCache(moe_ssd_cache: ?[]const u8, arch_name: []const u8, out: anytype) !void {
    if (moe_ssd_cache != null) {
        try out.print("Error: --moe-ssd-cache is not yet supported on {s} (supported on qwen4, mistral5, and inkling2)\n", .{arch_name});
        return error.InvalidArgs;
    }
}

fn rejectNonQwen4MoeServeOpts(
    moe_topk: ?u32,
    moe_token_alpha_explicit: bool,
    out: anytype,
) !void {
    if (moe_topk != null or moe_token_alpha_explicit) {
        try out.print("Error: --moe-topk and --moe-token-alpha are currently supported on qwen4_moe only\n", .{});
        return error.InvalidArgs;
    }
}

const ResolvedSpotlightHead = struct {
    path: ?[]const u8 = null,
    owned_auto: ?[]u8 = null,

    fn deinit(self: *ResolvedSpotlightHead, allocator: std.mem.Allocator) void {
        if (self.owned_auto) |p| allocator.free(p);
        self.* = .{};
    }
};

fn rejectSpotlightForPp(
    spotlight: bool,
    spotlight_head_path: ?[]const u8,
    arch_name: []const u8,
    pp_w: u32,
    out: anytype,
) !void {
    if (spotlight or spotlight_head_path != null) {
        try out.print("Error: --spotlight / --spotlight-head are not supported with {s} PP={d}; omit them or use PP=1\n", .{ arch_name, pp_w });
        try out.flush();
        return error.InvalidArgs;
    }
}

fn rejectSpotlightForUnsupportedMode(
    spotlight: bool,
    spotlight_head_path: ?[]const u8,
    reason: []const u8,
    out: anytype,
) !void {
    if (spotlight or spotlight_head_path != null) {
        try out.print("Error: --spotlight / --spotlight-head are not supported with {s}\n", .{reason});
        return error.InvalidArgs;
    }
}

fn resolveSpotlightHeadPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    explicit_path: ?[]const u8,
    model_path: []const u8,
    allow_auto_detect: bool,
) !ResolvedSpotlightHead {
    if (explicit_path) |p| return .{ .path = p };
    if (!allow_auto_detect) return .{};
    const auto_p = try spotlight_head_mod.autoDetectSpotlightHeadPath(allocator, io, model_path);
    return .{ .path = auto_p, .owned_auto = auto_p };
}

pub const Mistral5ServeOpts = struct {
    common: CommonServeOpts,
    kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null,
    kv_o1_opts: ?kv_o1_mod.KvO1EngineOptions = null,
    mtp_swap_order: bool = true,
};

pub const GlimmerServeOpts = struct {
    common: CommonServeOpts,
    sig: *hal.Signal,
    kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null,
    kv_o1_opts: ?kv_o1_mod.KvO1EngineOptions = null,
};

const GlimmerBudget = struct {
    max_seq: u32,
    br: glimmer_types.VramEstimate,
    min_need: u64,
    kv_global_blocks: u32,
};

const GlimmerPlacement = struct {
    host_embed: bool,
    auto_host_embed: bool,
    budget: GlimmerBudget,
};

fn glimmerMinNeed(br: glimmer_types.VramEstimate) u64 {
    return br.weights_bytes + br.scratch_bytes + br.kv_swa_bytes + br.kv_o1_bytes + br.dflash2_bytes + br.steer_bytes +
        br.kv_global_per_block_bytes * @min(@as(u64, 64), br.kv_global_blocks);
}

fn resolveGlimmerBudget(
    mc: *const model_config.ModelConfig,
    w_est_override: u64,
    host_embed: bool,
    df2_est_bytes: u64,
    ecfg_init: glimmer_types.EngineConfig,
    explicit_max_seq: bool,
    avail_util: u64,
    avail_phys: u64,
) !GlimmerBudget {
    var ecfg = ecfg_init;
    var max_seq = ecfg.max_seq_len;
    var br = glimmer_types.estimateVramBreakdown(mc, w_est_override, host_embed, df2_est_bytes, ecfg);
    var min_need = glimmerMinNeed(br);

    if (!explicit_max_seq and !glimmer_types.isKvO1Tier0Active(ecfg.kv_o1)) {
        const min_contract_seq: u32 = @intCast(@min(@as(u32, 131_072), mc.max_position_embeddings));
        while (max_seq > min_contract_seq and br.total_bytes > avail_util) {
            max_seq = @max(min_contract_seq, max_seq / 2);
            ecfg.max_seq_len = max_seq;
            br = glimmer_types.estimateVramBreakdown(mc, w_est_override, host_embed, df2_est_bytes, ecfg);
            min_need = glimmerMinNeed(br);
        }
    }

    if (br.total_bytes > avail_phys) {
        return error.OutOfMemory;
    }

    const budget_for_kv = @max(avail_util, br.total_bytes);
    const headroom_budget = if (budget_for_kv > min_need) (budget_for_kv - min_need + br.kv_global_per_block_bytes * 64) else 0;
    const max_fit_blks: u32 = if (br.kv_global_per_block_bytes > 0)
        @intCast(@max(@as(u64, 64), headroom_budget / br.kv_global_per_block_bytes))
    else
        br.kv_global_blocks;
    const kv_global_blocks: u32 = if (glimmer_types.isKvO1Tier0Active(ecfg.kv_o1))
        br.kv_global_blocks
    else
        @max(br.kv_global_blocks, @min(max_fit_blks, br.kv_global_blocks + 2048));
    return .{
        .max_seq = max_seq,
        .br = br,
        .min_need = min_need,
        .kv_global_blocks = kv_global_blocks,
    };
}

fn resolveGlimmerPlacement(
    mc: *const model_config.ModelConfig,
    weights_dev_embed_bytes: u64,
    weights_host_embed_bytes: u64,
    host_embed_opt: ?bool,
    host_embed_recommended: bool,
    df2_est_bytes: u64,
    ecfg_init: glimmer_types.EngineConfig,
    explicit_max_seq: bool,
    avail_util: u64,
    avail_phys: u64,
) !GlimmerPlacement {
    const initial_host_embed = host_embed_opt orelse host_embed_recommended;
    const init_w = if (initial_host_embed) weights_host_embed_bytes else weights_dev_embed_bytes;
    var init_ecfg = ecfg_init;
    init_ecfg.host_embed = initial_host_embed;

    const dev_res = resolveGlimmerBudget(
        mc,
        init_w,
        initial_host_embed,
        df2_est_bytes,
        init_ecfg,
        explicit_max_seq,
        avail_util,
        avail_phys,
    );

    if (host_embed_opt == null and !initial_host_embed and weights_host_embed_bytes < weights_dev_embed_bytes) {
        const should_try_host = if (dev_res) |b|
            (!explicit_max_seq and b.max_seq < ecfg_init.max_seq_len)
        else |err|
            (err == error.OutOfMemory);

        if (should_try_host) {
            var host_ecfg = ecfg_init;
            host_ecfg.host_embed = true;
            if (resolveGlimmerBudget(
                mc,
                weights_host_embed_bytes,
                true,
                df2_est_bytes,
                host_ecfg,
                explicit_max_seq,
                avail_util,
                avail_phys,
            )) |host_budget| {
                const better_than_dev = if (dev_res) |b| host_budget.max_seq > b.max_seq else |_| true;
                if (better_than_dev) {
                    return .{
                        .host_embed = true,
                        .auto_host_embed = true,
                        .budget = host_budget,
                    };
                }
            } else |_| {}
        }
    }

    const budget = try dev_res;
    return .{
        .host_embed = initial_host_embed,
        .auto_host_embed = false,
        .budget = budget,
    };
}

const GlimmerChunkSelection = struct {
    chunk: u32,
    placement: GlimmerPlacement,
};

fn resolveGlimmerChunkFallback(
    ecfg_init: glimmer_types.EngineConfig,
    explicit_max_seq: bool,
    ctx: anytype,
    comptime evalPlacement: fn (@TypeOf(ctx), glimmer_types.EngineConfig) anyerror!GlimmerPlacement,
) !GlimmerChunkSelection {
    var best_shrunk: ?GlimmerChunkSelection = null;
    var chunk_cand: u32 = 1024;
    while (true) {
        var ecfg_try = ecfg_init;
        ecfg_try.max_chunk = chunk_cand;
        if (evalPlacement(ctx, ecfg_try)) |pl| {
            // Try smaller chunks (1024 -> 512 -> 256) before accepting a reduced auto max_seq.
            if (!explicit_max_seq and pl.budget.max_seq < ecfg_init.max_seq_len) {
                if (best_shrunk == null or pl.budget.max_seq > best_shrunk.?.placement.budget.max_seq) {
                    best_shrunk = .{ .chunk = chunk_cand, .placement = pl };
                }
                if (chunk_cand > 256) {
                    chunk_cand = @max(@as(u32, 256), chunk_cand / 2);
                    continue;
                }
                return best_shrunk.?;
            }
            return .{ .chunk = chunk_cand, .placement = pl };
        } else |err| {
            if (err == error.OutOfMemory) {
                if (best_shrunk) |best| return best;
                if (chunk_cand > 256) {
                    chunk_cand = @max(@as(u32, 256), chunk_cand / 2);
                    continue;
                }
            }
            return err;
        }
    }
}

fn runGlimmerPipelineServe(opts: GlimmerServeOpts, pfp: []const u8, out: anytype) !void {
    const c = opts.common;
    const pp_w = c.pp_world;
    const tp_w = c.tp_world;
    if (tp_w == 0 or tp_w > abi.HIX2_TP_MAX_WORLD) {
        try out.print("Error: muse_glimmer supports TP=1..{d} per PP stage (got {d})\n", .{ abi.HIX2_TP_MAX_WORLD, tp_w });
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.topo.num_gpus < tp_w * pp_w or c.gpu_ids.len < tp_w * pp_w) {
        try out.print("Error: TP={d} x PP={d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{
            tp_w,
            pp_w,
            tp_w * pp_w,
            c.topo.num_gpus,
            c.gpu_ids.len,
        });
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.speculator_mode != .none and c.speculator_mode != .auto) {
        try out.print("Error: --speculator {s} is not supported with muse_glimmer PP={d}; pass --speculator none\n", .{ @tagName(c.speculator_mode), pp_w });
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.mtp_steps_explicit or c.mtp_model_spec != null or c.dflash2_model_spec != null or c.solospec_adapter_spec != null or
        c.solospec_lossy_topk > 0 or c.solospec_litetree != .auto or c.solospec_block != .auto)
    {
        try out.print("Error: external speculator / --mtp-steps flags are not supported with muse_glimmer PP={d}; omit them or use PP=1\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.ram_budget_mb > 0 or c.moe_offload_pct != null or c.moe_ssd_cache != null or c.spill_dir != null or c.kv_host_tokens > 0) {
        try out.print("Error: --ram-budget-mb / --moe-offload-pct / --moe-ssd-cache / --spill-dir / --kv-host-tokens are not supported with muse_glimmer PP={d}\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    try rejectSpotlightForPp(c.spotlight, c.spotlight_head_path, "muse_glimmer", pp_w, out);
    if (try spotlight_head_mod.autoDetectSpotlightHeadPath(c.allocator, c.io, pfp)) |auto_sh| {
        defer c.allocator.free(auto_sh);
        try out.print("[hix2-pp] note: Spotlight head '{s}' is not loaded under PP={d}; use PP=1 for /v1/spotlight\n", .{ auto_sh, pp_w });
        try out.flush();
    }
    if (opts.kv_o1_opts) |ko| {
        if (ko.mode != .off) {
            try out.print("Error: --kv-o1 {s} is not supported with muse_glimmer PP={d}\n", .{ @tagName(ko.mode), pp_w });
            try out.flush();
            return error.InvalidArgs;
        }
    }
    if (c.speculator_mode == .auto) {
        try out.print("[hix2-pp] note: --speculator auto falls back to speculator=none under muse_glimmer PP={d}\n", .{pp_w});
        try out.flush();
    }

    const vinfo0 = try glimmer_weights.readVramInfoForTpStage(c.allocator, c.io, pfp, tp_w, 0, null);
    const gpu0: u32 = if (c.gpu_ids.len > 0) c.gpu_ids[0] else 0;
    const is_metal = (c.topo.backend == .metal) or (c.device.gfxTarget(gpu0) == hal.METAL_GFX_TARGET);
    if (is_metal) {
        try out.print("Error: muse_glimmer PP={d} is currently supported on GPU HAL backends only\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    const plan = try pp_coord.validateAndPlan(vinfo0.mc.num_hidden_layers, tp_w, pp_w, c.gpu_ids, .{}, c.pp_splits_csv);

    const g_max_seq: u32 = @intCast(c.max_seq_len_opt orelse @min(@as(usize, 262_144), vinfo0.mc.max_position_embeddings));
    const g_chunk: u32 = if (c.prefill_chunk_opt) |pc|
        @intCast(std.math.clamp(pc, 64, 4096))
    else
        512;
    const g_max_seqs: usize = std.math.clamp(c.max_active_seqs, 1, glimmer_types.max_batch_slots);
    const act_slot_bytes: usize = @as(usize, g_chunk) * @as(usize, vinfo0.mc.hidden_size) * 2;
    const gpu_util = std.math.clamp(c.gpu_mem_util, 0.10, 0.98);

    const mesh = try c.allocator.create(pp_coord.StageChannelMesh);
    var mesh_owned_by_coord = false;
    errdefer if (!mesh_owned_by_coord) c.allocator.destroy(mesh);
    mesh.* = try pp_coord.StageChannelMesh.init(
        c.allocator,
        c.io,
        c.device,
        c.hsaco_dir,
        pp_w,
        tp_w,
        act_slot_bytes,
        .device_uncached,
        false,
    );
    errdefer if (!mesh_owned_by_coord) mesh.deinit();

    const g_pp_steer_vram: u64 = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            glimmer_types.glpHookTable(&vinfo0.mc),
            vinfo0.mc.num_hidden_layers,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;

    // Auto KV mode probes after StageChannelMesh.init so channel VRAM allocations are accounted for.
    const g_kv_mode: glimmer_types.KvCacheMode = opts.kv_cache_mode_opt orelse blk_kv: {
        var fp16_fits_all = true;
        for (plan.slice(), 0..) |st, si| {
            const dev_base: u32 = @intCast(si * tp_w);
            const sub_topo = try pp_coord.subTopology(c.topo, dev_base, tp_w);
            const vinfo_s = try glimmer_weights.readVramInfoForTpStage(c.allocator, c.io, pfp, tp_w, 0, st);
            const host_emb_s = if (st.has_embed) (c.host_embed_opt orelse vinfo_s.host_embed_recommended) else false;
            const w_ov = if (host_emb_s) vinfo_s.weights_host_embed_bytes else vinfo_s.weights_dev_embed_bytes;
            const probe_cfg = glimmer_types.EngineConfig{
                .max_seq_len = g_max_seq,
                .max_chunk = g_chunk,
                .max_active_seqs = g_max_seqs,
                .served_model_name = c.served_model_name,
                .kv_mode = .fp16,
                .host_embed = host_emb_s,
                .wmma_mode = c.wmma_mode,
                .enforce_zero_eager_decode = true,
                .steer_file = c.steer_file,
                .steer_alpha = c.steer_alpha,
                .steer_layers = c.steer_layers,
                .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
                .steer_vram_bytes = g_pp_steer_vram,
                .stage = st,
                .tp_world = tp_w,
                .tp_rank = 0,
            };
            const fp16_br = glimmer_types.estimateVramBreakdown(&vinfo_s.mc, w_ov, host_emb_s, 0, probe_cfg);
            const avail = computeMinAvailVram(c.io, c.allocator, sub_topo, @intCast(tp_w), gpu_util, fp16_br.total_bytes);
            if (fp16_br.total_bytes > avail) {
                fp16_fits_all = false;
                break;
            }
        }
        break :blk_kv if (fp16_fits_all) .fp16 else .int8_per32;
    };

    try out.print(
        "[hix2-pp] muse_glimmer topology TP={d}xPP={d} transport={s} peer_mapped_all={} micro_chunk={d} slot_bytes={d} kv={s} splits=",
        .{ tp_w, pp_w, @tagName(mesh.transport_summary), mesh.peer_mapped_all, g_chunk, act_slot_bytes, @tagName(g_kv_mode) },
    );
    for (plan.slice(), 0..) |st, si| {
        if (si > 0) try out.writeAll(",");
        try out.print("{d}", .{st.layerCount()});
    }
    try out.writeAll("\n");
    try out.flush();

    var stage_devs: [pp_plan.MAX_PP_WORLD]pp_coord.StageDeviceView = undefined;
    var stage_qs: [pp_plan.MAX_PP_WORLD]hal.QueueHandle = undefined;
    var stage_sigs: [pp_plan.MAX_PP_WORLD]hal.Signal = undefined;
    var stage_handles: [pp_plan.MAX_PP_WORLD]pp_coord.StageHandle = undefined;
    var stage_inited: usize = 0;
    var coord_owns_stages = false;
    defer {
        for (0..stage_inited) |si| {
            if (!coord_owns_stages) stage_handles[si].deinit();
            const sdev = stage_devs[si].asHal();
            sdev.freeSignal(0, stage_sigs[si]);
            sdev.destroyQueue(stage_qs[si]);
        }
    }

    for (plan.slice(), 0..) |st, si| {
        const dev_base: u32 = @intCast(si * tp_w);
        const sub_topo = try pp_coord.subTopology(c.topo, dev_base, tp_w);
        const vinfo_s = try glimmer_weights.readVramInfoForTpStage(c.allocator, c.io, pfp, tp_w, 0, st);
        const host_emb_s = if (st.has_embed) (c.host_embed_opt orelse vinfo_s.host_embed_recommended) else false;
        const w_ov = if (host_emb_s) vinfo_s.weights_host_embed_bytes else vinfo_s.weights_dev_embed_bytes;
        var ecfg = glimmer_types.EngineConfig{
            .max_seq_len = g_max_seq,
            .max_chunk = g_chunk,
            .max_active_seqs = g_max_seqs,
            .served_model_name = c.served_model_name,
            .kv_mode = g_kv_mode,
            .host_embed = host_emb_s,
            .wmma_mode = c.wmma_mode,
            .enforce_zero_eager_decode = true,
            .steer_file = c.steer_file,
            .steer_alpha = c.steer_alpha,
            .steer_layers = c.steer_layers,
            .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
            .steer_vram_bytes = g_pp_steer_vram,
            .stage = st,
            .tp_world = tp_w,
            .tp_rank = 0,
        };
        const br_s = glimmer_types.estimateVramBreakdown(&vinfo_s.mc, w_ov, host_emb_s, 0, ecfg);
        const avail_s = computeMinAvailVram(c.io, c.allocator, sub_topo, @intCast(tp_w), gpu_util, br_s.total_bytes);
        if (br_s.total_bytes > avail_s) {
            try out.print(
                "Error: insufficient VRAM for muse_glimmer PP stage {d} (layers {d}..{d}): need {d} MiB, budget {d} MiB at util={d:.2}; pass smaller --max-seq-len or --max-active-seqs\n",
                .{ si, st.layer_start, st.layer_end, br_s.total_bytes / (1024 * 1024), avail_s / (1024 * 1024), gpu_util },
            );
            try out.flush();
            return error.OutOfMemory;
        }
        if (sub_topo.gpus[0].vram_bytes > ecfg.kfd_safety_reserve_bytes) {
            ecfg.vram_budget_bytes = sub_topo.gpus[0].vram_bytes;
        }
        const arb_cap: u64 = if (ecfg.vram_budget_bytes > ecfg.kfd_safety_reserve_bytes)
            ecfg.vram_budget_bytes - ecfg.kfd_safety_reserve_bytes
        else
            avail_s;
        const eff_avail = @min(avail_s, arb_cap);
        const extra_budget = eff_avail -| (br_s.total_bytes +| 64 * 1024 * 1024);
        const extra_blks: u32 = if (br_s.kv_global_per_block_bytes > 0)
            @intCast(extra_budget / br_s.kv_global_per_block_bytes)
        else
            0;
        const want_total_blks: u32 = std.math.mul(u32, br_s.kv_global_blocks, @intCast(g_max_seqs)) catch br_s.kv_global_blocks;
        const kv_global_blocks: u32 = @min(want_total_blks, br_s.kv_global_blocks +| extra_blks);
        try out.print("[hix2-pp] muse_glimmer stage={d}/{d} tp={d} layers={d}..{d} host_embed={} kv_blocks={d} est={d}MiB\n", .{
            si, pp_w, tp_w, st.layer_start, st.layer_end, host_emb_s, kv_global_blocks, br_s.total_bytes / (1024 * 1024),
        });
        try out.flush();

        stage_devs[si] = try pp_coord.StageDeviceView.init(c.device, dev_base, tp_w);
        const sdev = stage_devs[si].asHal();
        const sq = try sdev.createQueue(0, .normal);
        errdefer sdev.destroyQueue(sq);
        const ssig = try sdev.allocSignal(0);
        errdefer sdev.freeSignal(0, ssig);
        stage_qs[si] = sq;
        stage_sigs[si] = ssig;

        const s_eng = try glimmer_engine.GlimmerEngine.init(
            c.allocator,
            c.io,
            sdev,
            0,
            sq,
            &stage_sigs[si],
            c.hsaco_dir,
            c.mem_kind,
            pfp,
            ecfg,
            kv_global_blocks,
        );
        if (tp_w > 1) {
            var local_ids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            for (0..tp_w) |ri| local_ids[ri] = @intCast(ri);
            try s_eng.attachTpPeers(c.io, sub_topo, local_ids[0..tp_w], pfp, kv_global_blocks);
            const in_ch = mesh.stageInChannels(@intCast(si));
            const out_ch = mesh.stageOutChannels(@intCast(si));
            s_eng.setPpChannelsTp(&in_ch, &out_ch);
        } else {
            s_eng.setPpChannels(mesh.stageInChannels(@intCast(si))[0], mesh.stageOutChannels(@intCast(si))[0]);
        }
        stage_handles[si] = s_eng.asPpStage();
        stage_inited += 1;
    }

    var coord = try pp_coord.PpCoordinator.init(
        c.allocator,
        c.io,
        plan,
        stage_handles[0..pp_w],
        mesh,
        .{
            .max_chunk = g_chunk,
            .micro_chunk = g_chunk,
            .max_active_seqs = g_max_seqs,
            .owns_stages = true,
            .owns_mesh = true,
        },
    );
    coord_owns_stages = true;
    mesh_owned_by_coord = true;
    defer coord.deinit();

    try serveHttpWithModel(
        c,
        coord,
        null,
        0,
        null,
        struct {
            fn log(cmn: CommonServeOpts, cp: *pp_coord.PpCoordinator, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                try w.print(
                    "[hix2-serve] arch=muse_glimmer tp={d} pp={d} layers={d} model={s} max_seq_len={d} chunk={d} max_seqs={d} transport={s} dflash2=false steer=off",
                    .{
                        cmn.tp_world,
                        cmn.pp_world,
                        cp.plan.total_layers,
                        cmn.served_model_name,
                        cp.modelInfo().max_seq_len,
                        cp.cfg.max_chunk,
                        cp.slots.len,
                        if (cp.mesh) |m| @tagName(m.transport_summary) else "none",
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

pub fn runGlimmerServe(opts: GlimmerServeOpts, out: anytype) !void {
    if (comptime !build_options.enable_glimmer) {
        return rejectExcludedModel("glimmer", out);
    } else return runGlimmerServeImpl(opts, out);
}

fn runGlimmerServeImpl(opts: GlimmerServeOpts, out: anytype) !void {
    const c = opts.common;
    try rejectMistral5OnlyServeOpts(c.no_vision, false, out);
    try rejectNonQwen4MoeServeOpts(c.moe_topk, c.moe_token_alpha_explicit, out);
    try rejectNonQwen4AdaptiveSkip(c.moe_adaptive_skip, out);
    try rejectUnsupportedMoeSsdCache(c.moe_ssd_cache orelse c.nvme_offload_dir, "muse_glimmer", out);
    const pfp = c.pack_file_path orelse {
        try out.print("Error: muse_glimmer serving requires --model <dir|repo|file>\n", .{});
        return error.InvalidArgs;
    };
    if (c.pp_world > 1) {
        return runGlimmerPipelineServe(opts, pfp, out);
    }
    const tp_w = c.tp_world;
    if (tp_w == 0 or tp_w > abi.HIX2_TP_MAX_WORLD) {
        try out.print("Error: muse_glimmer supports TP=1..{d} (got {d})\n", .{ abi.HIX2_TP_MAX_WORLD, tp_w });
        return error.InvalidArgs;
    }
    if (tp_w > 1 and (c.topo.num_gpus < tp_w or c.gpu_ids.len < tp_w)) {
        try out.print("Error: TP={d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{ tp_w, tp_w, c.topo.num_gpus, c.gpu_ids.len });
        return error.InvalidArgs;
    }
    if (c.ram_budget_mb > 0 or c.moe_offload_pct != null or c.spill_dir != null) {
        try out.print("Error: muse_glimmer does not support --ram-budget-mb, --moe-offload-pct, or --spill-dir\n", .{});
        return error.InvalidArgs;
    }

    const gpu0: u32 = if (c.gpu_ids.len > 0) c.gpu_ids[0] else 0;
    const is_metal = (c.topo.backend == .metal) or (c.device.gfxTarget(gpu0) == hal.METAL_GFX_TARGET);
    const vinfo = try glimmer_weights.readVramInfoForTpStage(c.allocator, c.io, pfp, tp_w, 0, null);
    if (is_metal and (vinfo.format == .fitq_file or vinfo.format == .gguf_file)) {
        try out.print("Error: muse_glimmer on Metal supports FITQ 2.0, HI2BLOB7, and dense F16/BF16 safetensors only\n", .{});
        return error.UnsupportedFormatOnMetal;
    }
    const wmma_on: bool = if (is_metal) blk_m: {
        if (c.wmma_mode == .on) {
            try out.print("Error: --wmma on is not supported on Metal\n", .{});
            return error.UnsupportedWmmaTarget;
        }
        break :blk_m false;
    } else try glimmer_cfg.resolveWmmaEnabled(c.device.gfxTarget(gpu0), c.wmma_mode);

    const want_solospec: bool = (c.speculator_mode == .solospec) or (c.speculator_mode == .auto and c.solospec_adapter_spec != null);
    if (c.speculator_mode == .solospec and c.solospec_adapter_spec == null) {
        try out.print("Error: --speculator solospec requires --solospec-adapter <dir>\n", .{});
        return error.InvalidArgs;
    }
    const kvo1_tier0_on = opts.kv_o1_opts != null and opts.kv_o1_opts.?.mode == .active_fuse;
    if (kvo1_tier0_on) {
        try rejectSpotlightForUnsupportedMode(c.spotlight, c.spotlight_head_path, "muse_glimmer --kv-o1 on", out);
    }
    var g_sh_res = try resolveSpotlightHeadPath(c.allocator, c.io, c.spotlight_head_path, pfp, !kvo1_tier0_on);
    defer g_sh_res.deinit(c.allocator);
    const ss_adapter_raw: ?[]const u8 = if (want_solospec) c.solospec_adapter_spec else null;
    const df2_spec_raw: ?[]const u8 = switch (c.speculator_mode) {
        .none, .solospec => null,
        .dflash2 => c.dflash2_model_spec orelse c.mtp_model_spec orelse {
            try out.print("Error: --speculator dflash2 requires --dflash2-model <dir|file>\n", .{});
            return error.InvalidArgs;
        },
        .auto => if (is_metal or want_solospec) null else c.dflash2_model_spec,
        else => {
            try out.print("Error: muse_glimmer supports --speculator auto|dflash2|solospec|none only\n", .{});
            return error.InvalidArgs;
        },
    };
    const ss_adapter: ?[]const u8 = if (kvo1_tier0_on) null else ss_adapter_raw;
    const df2_spec: ?[]const u8 = if (kvo1_tier0_on) null else df2_spec_raw;
    if (kvo1_tier0_on and (ss_adapter_raw != null or df2_spec_raw != null)) {
        try out.print("[hix2-serve] muse_glimmer --kv-o1 on skips loading DFlash2/SoloSpec drafters to keep Tier-0 block tables coherent\n", .{});
    }

    const steer_vram: u64 = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            glimmer_types.glpHookTable(&vinfo.mc),
            vinfo.mc.num_hidden_layers,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;

    var max_seq: u32 = @intCast(c.max_seq_len_opt orelse @min(@as(usize, 262_144), vinfo.mc.max_position_embeddings));
    const max_active = std.math.clamp(c.max_active_seqs, 1, glimmer_types.max_batch_slots);
    const kv_mode = opts.kv_cache_mode_opt orelse .int8_per32;
    var eff_host_embed = c.host_embed_opt orelse vinfo.host_embed_recommended;
    const baseline_ecfg = glimmer_types.EngineConfig{
        .max_seq_len = max_seq,
        .max_chunk = 512,
        .max_active_seqs = max_active,
        .served_model_name = c.served_model_name,
        .kv_mode = kv_mode,
        .kv_o1 = opts.kv_o1_opts,
        .host_embed = eff_host_embed,
        .wmma_mode = c.wmma_mode,
        .dflash2_model_spec = df2_spec,
        .solospec_adapter_spec = ss_adapter,
        .solospec_block_mode = c.solospec_block,
        .enforce_zero_eager_decode = true,
        .steer_file = c.steer_file,
        .steer_alpha = c.steer_alpha,
        .steer_layers = c.steer_layers,
        .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
        .steer_vram_bytes = steer_vram,
        .tp_world = tp_w,
        .tp_rank = 0,
    };

    var ecfg = baseline_ecfg;
    const GlimmerEvalCtx = struct {
        c: CommonServeOpts,
        vinfo: *const @TypeOf(vinfo),
        df2_spec: ?[]const u8,
        ss_adapter: ?[]const u8,
        max_active: usize,
        eff_host_embed: bool,
        steer_vram: u64,
        last_avail_phys: *u64,
    };
    var last_avail_phys: u64 = 0;
    const eval_ctx = GlimmerEvalCtx{
        .c = c,
        .vinfo = &vinfo,
        .df2_spec = df2_spec,
        .ss_adapter = ss_adapter,
        .max_active = max_active,
        .eff_host_embed = eff_host_embed,
        .steer_vram = steer_vram,
        .last_avail_phys = &last_avail_phys,
    };
    const selection = resolveGlimmerChunkFallback(
        baseline_ecfg,
        c.max_seq_len_opt != null,
        eval_ctx,
        struct {
            fn eval(ctx: GlimmerEvalCtx, cfg_try: glimmer_types.EngineConfig) anyerror!GlimmerPlacement {
                const df2_est_bytes: u64 = if (ctx.df2_spec) |ds|
                    df_weights.DFlash2Weights.estimateTotalVramBytes(
                        ctx.c.allocator,
                        ctx.c.io,
                        ds,
                        ctx.vinfo.mc.hidden_size,
                        ctx.vinfo.mc.intermediate_size,
                        ctx.vinfo.mc.vocab_size,
                        cfg_try.max_chunk,
                        ctx.max_active,
                    )
                else if (ctx.ss_adapter) |sd|
                    @import("../model/glimmer/solospec.zig").estimateVramBytes(ctx.c.allocator, ctx.c.io, &ctx.vinfo.mc, sd)
                else
                    0;
                const w_est_override = if (ctx.eff_host_embed) ctx.vinfo.weights_host_embed_bytes else ctx.vinfo.weights_dev_embed_bytes;
                const budget_probe = glimmer_types.estimateVramBreakdown(&ctx.vinfo.mc, w_est_override, ctx.eff_host_embed, df2_est_bytes, cfg_try);
                const probe_min_need_init = glimmerMinNeed(budget_probe);
                const probe_min_need = if (ctx.c.host_embed_opt == null and !ctx.eff_host_embed) blk_pmn: {
                    var host_ecfg = cfg_try;
                    host_ecfg.host_embed = true;
                    const br_h = glimmer_types.estimateVramBreakdown(&ctx.vinfo.mc, ctx.vinfo.weights_host_embed_bytes, true, df2_est_bytes, host_ecfg);
                    break :blk_pmn @min(probe_min_need_init, glimmerMinNeed(br_h));
                } else probe_min_need_init;
                const avail_util = computeMinAvailVram(ctx.c.io, ctx.c.allocator, ctx.c.topo, @intCast(ctx.c.tp_world), ctx.c.gpu_mem_util, probe_min_need);
                const avail_phys = computeMinAvailVram(ctx.c.io, ctx.c.allocator, ctx.c.topo, @intCast(ctx.c.tp_world), 0.98, probe_min_need);
                ctx.last_avail_phys.* = avail_phys;
                return resolveGlimmerPlacement(
                    &ctx.vinfo.mc,
                    ctx.vinfo.weights_dev_embed_bytes,
                    ctx.vinfo.weights_host_embed_bytes,
                    ctx.c.host_embed_opt,
                    ctx.vinfo.host_embed_recommended,
                    df2_est_bytes,
                    cfg_try,
                    ctx.c.max_seq_len_opt != null,
                    avail_util,
                    avail_phys,
                );
            }
        }.eval,
    ) catch |err| {
        if (err == error.OutOfMemory) {
            std.log.err("muse_glimmer context preflight exceeded available GPU VRAM (~{d} MiB)", .{
                last_avail_phys / (1024 * 1024),
            });
        }
        return err;
    };
    ecfg.max_chunk = selection.chunk;
    const placement = selection.placement;
    var br: glimmer_types.VramEstimate = undefined;
    var min_need: u64 = 0;
    if (placement.auto_host_embed) {
        try out.print("[hix2-serve] muse_glimmer auto-enabled --host-embed to fit ctx={d} in VRAM\n", .{
            placement.budget.max_seq,
        });
    }
    eff_host_embed = placement.host_embed;
    ecfg.host_embed = eff_host_embed;
    const budget = placement.budget;
    max_seq = budget.max_seq;
    ecfg.max_seq_len = max_seq;
    br = budget.br;
    min_need = budget.min_need;
    const kv_global_blocks = budget.kv_global_blocks;
    if (ecfg.dflash2_vram_bytes == 0 and ecfg.dflash2_model_spec != null) {
        ecfg.dflash2_vram_bytes = br.dflash2_bytes;
    }
    if (ecfg.vram_budget_bytes == 0) {
        for (c.topo.gpus[0..c.topo.num_gpus]) |g| {
            if (g.dev_idx == gpu0 and g.vram_bytes > ecfg.kfd_safety_reserve_bytes) {
                ecfg.vram_budget_bytes = g.vram_bytes;
                break;
            }
        }
    }
    _ = wmma_on;

    const eng = try glimmer_engine.GlimmerEngine.init(
        c.allocator,
        c.io,
        c.device,
        gpu0,
        c.q,
        opts.sig,
        c.hsaco_dir,
        c.mem_kind,
        pfp,
        ecfg,
        kv_global_blocks,
    );
    defer eng.deinit();
    if (tp_w > 1) {
        try eng.attachTpPeers(c.io, c.topo, c.gpu_ids[0..tp_w], pfp, kv_global_blocks);
    }
    if (g_sh_res.path) |sh_path| {
        if (c.spotlight_head_path != null or eng.supportsSpotlight()) {
            try eng.loadSpotlightHead(c.io, sh_path);
            const sh = &eng.spotlight_head.?;
            try out.print(
                "[hix2-serve] muse_glimmer spotlight head loaded: {s} ({d}x{d}, mlp_hidden={d}, nonunit_temps={})\n",
                .{ sh_path, sh.n_global_layers, sh.n_q_heads, sh.mlp_hidden, sh.has_nonunit_temps },
            );
        }
    }

    try serveHttpWithModel(
        c,
        eng,
        null,
        0,
        null,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *glimmer_engine.GlimmerEngine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const steer_mode_s: []const u8 = if (eng_ptr.rn.steer) |*st| @tagName(st.plan.mode) else "off";
                const ko_mode_s: []const u8 = if (eng_ptr.cfg.kv_o1) |ko| switch (ko.mode) {
                    .off => "off",
                    .shadow_observe => "shadow",
                    .active_fuse => "on",
                } else "off";
                try w.print(
                    "[hix2-serve] arch=muse_glimmer tp={d} model={s} format={s} quant={s} wmma={} host_embed={} layers={d} max_seq_len={d} chunk={d} max_seqs={d} kv={s} kv_o1={s} dflash2={} steer={s}",
                    .{
                        cmn.tp_world,
                        cmn.served_model_name,
                        @tagName(eng_ptr.rn.w.format),
                        @tagName(eng_ptr.rn.w.mc.quant_format),
                        eng_ptr.rn.wmma_enabled,
                        eng_ptr.rn.w.embed != .fq4 and eng_ptr.rn.w.embed != .f16,
                        eng_ptr.rn.w.layers.len,
                        eng_ptr.cfg.max_seq_len,
                        eng_ptr.cfg.max_chunk,
                        eng_ptr.slots.len,
                        @tagName(eng_ptr.cfg.kv_mode),
                        ko_mode_s,
                        eng_ptr.df2 != null,
                        steer_mode_s,
                    },
                );
                if (eng_ptr.cfg.kv_o1) |ko| {
                    if (ko.mode != .off) {
                        const full_kv = glimmer_types.estimateKvBytes(&eng_ptr.rn.w.mc, eng_ptr.cfg.kv_mode, eng_ptr.cfg.max_seq_len, eng_ptr.slots.len);
                        const est_br = glimmer_types.estimateVramBreakdown(&eng_ptr.rn.w.mc, 0, true, 0, eng_ptr.cfg);
                        const save_mib: i64 = if (ko.mode == .active_fuse)
                            @divTrunc(@as(i64, @intCast(full_kv.global_bytes)) - @as(i64, @intCast(est_br.kv_global_bytes + est_br.kv_o1_bytes)), 1024 * 1024)
                        else
                            -@divTrunc(@as(i64, @intCast(est_br.kv_o1_bytes)), 1024 * 1024);
                        try w.print(
                            " kv_o1_budget={d} kv_o1_tier0_mib={d} kv_o1_state_mib={d} kv_o1_full_mib={d} kv_o1_save_mib={d}",
                            .{
                                ko.tier0_budget_tokens,
                                est_br.kv_global_bytes / (1024 * 1024),
                                est_br.kv_o1_bytes / (1024 * 1024),
                                full_kv.global_bytes / (1024 * 1024),
                                save_mib,
                            },
                        );
                    }
                }
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

const ModernBertServeHandle = struct {
    eng: *modernbert_engine.ModernBertEngine,

    pub fn setEosTokens(_: *@This(), _: []const u32) void {}

    pub fn backend(self: *@This()) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.fromSpotlightEncoder(modernbert_engine.ModernBertEngine, self.eng);
    }
};

pub const ModernBertServeOpts = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    topo: hal.TopologyInfo = .{ .backend = .cpu, .num_gpus = 0, .gpus = undefined },
    pack_file_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    served_model_name: []const u8,
    active_model_cfg: model_config.ModelConfig,
    default_eos_id: ?u32,
    no_vision: bool = false,
    lm_head_i8: bool = false,
    mtp_steps_explicit: bool = false,
    steer_file: ?[]const u8 = null,
    moe_topk: ?u32 = null,
    moe_token_alpha_explicit: bool = false,
    moe_adaptive_skip: moe_adaptive_skip.MoeAdaptiveSkipMode = .off,
    moe_ssd_cache: ?[]const u8 = null,
    nvme_offload_dir: ?[]const u8 = null,
    cpu_threads: usize = 0,
    serve_host: []const u8,
    serve_port: u16,
    run_test_server: bool,
    run_serve: bool,
    autotune_mode: live_autotune.AutotuneMode = .off,
    tune_cache_dir: ?[]const u8 = null,
};

fn runModernBertServerLoopbackCheck(
    allocator: std.mem.Allocator,
    handle: *ModernBertServeHandle,
    tok_ptr: ?*const tokenizer.BpeTokenizer,
    srv_cfg: io_uring_http.ServerConfig,
    out: anytype,
) !void {
    var srv = try io_uring_http.IoUringHttpServer.initWithConfig(
        allocator,
        .{ 127, 0, 0, 1 },
        0,
        handle.backend(),
        tok_ptr,
        srv_cfg,
    );
    defer srv.deinit();

    const ClientCtx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),

        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const alloc = std.heap.page_allocator;

            const probe_resp = io_uring_http.tcpExchange(
                alloc,
                c.port,
                "GET /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                "HTTP/1.1 204 No Content",
            ) catch return;
            defer alloc.free(probe_resp);

            const body =
                \\{"state":{"task":"Check failure"},"items":["def ok(): pass","AssertionError: failed"],"questions":{"q0":{"probe":"What failed?"}}}
            ;
            const req = std.fmt.allocPrint(
                alloc,
                "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ body.len, body },
            ) catch return;
            defer alloc.free(req);

            const resp = io_uring_http.tcpExchange(alloc, c.port, req, "\"answers\":{\"q0\":{\"scores\":[") catch return;
            defer alloc.free(resp);
            if (std.mem.indexOf(u8, resp, "Stencil-Cost-Usd: 0") == null) return;
            c.ok.store(true, .release);
        }
    };

    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = ClientCtx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, ClientCtx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    if (!ctx.ok.load(.acquire)) return error.ServerLoopbackFailed;
    try out.print("[PASS] modernbert server loopback (GET /v1/spotlight 204 + POST /v1/spotlight 200)\n", .{});
}

pub fn runModernBertServe(opts: ModernBertServeOpts, out: anytype) !void {
    try rejectMistral5OnlyServeOpts(opts.no_vision, opts.mtp_steps_explicit, out);
    try rejectQwen4OnlyServeOpts(opts.steer_file, opts.moe_topk, opts.moe_token_alpha_explicit, out);
    try rejectNonQwen4AdaptiveSkip(opts.moe_adaptive_skip, out);
    try rejectUnsupportedMoeSsdCache(opts.moe_ssd_cache orelse opts.nvme_offload_dir, "modernbert", out);
    const pfp = opts.pack_file_path orelse {
        try out.print("Error: modernbert serving requires --model <dir|repo>\n", .{});
        return error.InvalidArgs;
    };

    const owned_tok_path: ?[]u8 = if (opts.tokenizer_path == null)
        try std.fmt.allocPrint(opts.allocator, "{s}/tokenizer.json", .{std.mem.trimEnd(u8, pfp, "/")})
    else
        null;
    defer if (owned_tok_path) |p| opts.allocator.free(p);
    const tok_path = opts.tokenizer_path orelse owned_tok_path.?;

    var tok = try tokenizer.BpeTokenizer.loadFromFile(opts.allocator, tok_path);
    defer tok.deinit();

    const eng = try modernbert_engine.ModernBertEngine.initFromDir(opts.allocator, opts.io, pfp, opts.cpu_threads);
    defer eng.deinit();

    var handle = ModernBertServeHandle{ .eng = eng };
    try serveHttpWithModel(
        opts,
        &handle,
        &tok,
        0,
        runModernBertServerLoopbackCheck,
        struct {
            fn log(cmn: ModernBertServeOpts, h: *ModernBertServeHandle, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                _ = at;
                try w.print(
                    "[hix2-serve] arch=modernbert model={s} hidden={d} layers={d} heads={d} max_seq_len={d} local_attn={d} global_every={d} backend=cpu_simd\n",
                    .{
                        cmn.served_model_name,
                        h.eng.cfg.hidden_size,
                        h.eng.cfg.num_hidden_layers,
                        h.eng.cfg.num_attention_heads,
                        h.eng.cfg.max_position_embeddings,
                        h.eng.cfg.local_attention,
                        h.eng.cfg.global_attn_every_n_layers,
                    },
                );
            }
        }.log,
        out,
    );
}

pub fn parseMistral5ChunkOverride(raw_opt: ?[]const u8) struct { chunk: u32, is_auto: bool } {
    const default_chunk: u32 = 2048;
    if (raw_opt) |raw| {
        if (std.fmt.parseInt(u32, raw, 10)) |parsed| {
            return .{
                .chunk = @intCast(std.math.clamp(parsed, 64, 8192)),
                .is_auto = false,
            };
        } else |_| {}
    }
    return .{ .chunk = default_chunk, .is_auto = true };
}

pub fn selectInkling2RuntimePrefillChunk(
    cu_count: u32,
    tp_world: u32,
    avail_scratch_vram: u64,
    offload_ws_per_tok: u64,
    resident_per_tok: u64,
    use_offload_chunk: bool,
    offload_target_chunk: u32,
) usize {
    if (use_offload_chunk) {
        return chunk_policy.selectOffloadPrefillChunk(.{
            .cu_count = cu_count,
            .tp_world = tp_world,
            .avail_scratch_vram = avail_scratch_vram,
            .scratch_base_bytes = INKLING2_PREFILL_WS_BASE_BYTES,
            .scratch_bytes_per_tok = offload_ws_per_tok,
            .max_chunk_cap = 768,
            .cu_tok_mult = 11,
        }, true, offload_target_chunk, 29);
    }
    return chunk_policy.selectPrefillChunk(.{
        .cu_count = cu_count,
        .tp_world = tp_world,
        .avail_scratch_vram = avail_scratch_vram,
        .scratch_base_bytes = 32 * 1024 * 1024,
        .scratch_bytes_per_tok = resident_per_tok,
        .max_chunk_cap = 768,
        .cu_tok_mult = if (cu_count <= 40) 22 else 11,
    });
}

fn requiredMistral5PoolBlocks(cfg_try: mistral5_engine.EngineConfig, max_seq_len: u32) u32 {
    const m5_types = @import("../model/mistral5/types.zig");
    if (m5_types.isKvO1Tier0Active(cfg_try.kv_o1)) {
        const per_seq = cfg_try.kv_o1.?.perSeqTier0Blocks(cfg_try.max_chunk);
        return @intCast(@as(usize, per_seq) * @max(@as(usize, 1), cfg_try.max_active_seqs));
    }
    return std.math.divCeil(u32, max_seq_len, m5_types.KV_BLOCK_SIZE) catch unreachable;
}

fn shrinkMistral5ForBudget(
    info: *const mistral5_weights.PackVramInfo,
    ecfg: *mistral5_engine.EngineConfig,
    tp_world: u32,
    budget: u64,
    m5_chunk_auto: bool,
) void {
    while (ecfg.max_active_seqs > 1 and
        mistral5_engine.computePoolBlocksForBudget(info, ecfg.*, tp_world, budget) < requiredMistral5PoolBlocks(ecfg.*, ecfg.max_seq_len))
    {
        // When MoE offloading, keep max_active_seqs at <=4 before shrinking chunk below 4096
        // so long-prefill cold-expert transfer amortization isn't lost to extra decode slots.
        if (ecfg.moe_offload_vram_mb > 0 and ecfg.max_active_seqs > 4) {
            ecfg.max_active_seqs -= 1;
        } else if (ecfg.max_chunk > 512 and m5_chunk_auto) {
            ecfg.max_chunk = @max(@as(u32, 512), ecfg.max_chunk / 2);
        } else {
            ecfg.max_active_seqs -= 1;
        }
    }
}

fn mistral5CanOffloadMoe(info: *const mistral5_weights.PackVramInfo, full_weights: u64) bool {
    return (info.quant_mode == .hi2_v6 or info.quant_mode == .fitq2) and
        info.n_moe > 0 and
        info.non_moe_weights_bytes_per_rank > 0 and
        info.non_moe_weights_bytes_per_rank < full_weights;
}

fn runMistral5PipelineServe(opts: Mistral5ServeOpts, pfp: []const u8, out: anytype) !void {
    const c = opts.common;
    const pp_w = c.pp_world;
    const tp_w = c.tp_world;
    if (tp_w == 0 or tp_w > abi.HIX2_TP_MAX_WORLD) {
        try out.print("Error: mistral5 supports TP=1..{d} per PP stage (got {d})\n", .{ abi.HIX2_TP_MAX_WORLD, tp_w });
        return error.InvalidArgs;
    }
    if (c.topo.num_gpus < tp_w * pp_w or c.gpu_ids.len < tp_w * pp_w) {
        try out.print("Error: TP={d} x PP={d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{
            tp_w,
            pp_w,
            tp_w * pp_w,
            c.topo.num_gpus,
            c.gpu_ids.len,
        });
        return error.InvalidArgs;
    }
    if (c.speculator_mode != .none and c.speculator_mode != .auto) {
        try out.print("Error: --speculator {s} is not supported with PP={d}; pass --speculator none\n", .{ @tagName(c.speculator_mode), pp_w });
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.mtp_steps_explicit or c.mtp_model_spec != null or c.dflash2_model_spec != null or c.solospec_adapter_spec != null or
        c.solospec_lossy_topk > 0 or c.solospec_litetree != .auto or c.solospec_block != .auto)
    {
        try out.print("Error: external speculator / --mtp-steps flags are not supported with PP={d}; omit them or use PP=1\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    if (c.moe_offload_pct != null or c.moe_ssd_cache != null or c.nvme_offload_dir != null or c.spill_dir != null or c.kv_host_tokens > 0) {
        try out.print("Error: --moe-offload-pct / --moe-ssd-cache / --spill-dir / --kv-host-tokens are not supported with PP={d}; omit them or use PP=1\n", .{pp_w});
        try out.flush();
        return error.InvalidArgs;
    }
    try rejectSpotlightForPp(c.spotlight, c.spotlight_head_path, "mistral5", pp_w, out);
    if (try spotlight_head_mod.autoDetectSpotlightHeadPath(c.allocator, c.io, pfp)) |auto_sh| {
        defer c.allocator.free(auto_sh);
        try out.print("[hix2-pp] note: Spotlight head '{s}' is not loaded under PP={d}; use PP=1 for /v1/spotlight\n", .{ auto_sh, pp_w });
        try out.flush();
    }
    if (opts.kv_o1_opts) |ko| {
        if (ko.mode != .off) {
            try out.print("Error: --kv-o1 {s} is not supported with mistral5 PP={d}; omit it or use PP=1\n", .{ @tagName(ko.mode), pp_w });
            try out.flush();
            return error.InvalidArgs;
        }
    }
    if (c.speculator_mode == .auto) {
        try out.print("[hix2-pp] note: --speculator auto falls back to speculator=none under mistral5 PP={d}\n", .{pp_w});
        try out.flush();
    }
    if (!c.no_vision) {
        try out.print("[hix2-pp] note: vision is not yet supported under mistral5 PP={d}; disabling vision tower (--no-vision)\n", .{pp_w});
        try out.flush();
    }
    const info0 = try mistral5_weights.readPackVramInfoForStage(c.allocator, c.io, pfp, tp_w, null);
    const total_blocks: u32 = if (info0.n_blocks > 0) info0.n_blocks else info0.n_gdp + info0.n_dsa;
    const plan = try pp_coord.validateAndPlan(total_blocks, tp_w, pp_w, c.gpu_ids, .{}, c.pp_splits_csv);

    const m5_types = @import("../model/mistral5/types.zig");
    const m5_max_seq: u32 = @intCast(c.max_seq_len_opt orelse @min(@as(usize, 131_072), info0.mc.max_position_embeddings));
    const m5_chunk_env = std.c.getenv("HIX2_M5_CHUNK");
    const m5_chunk: u32 = if (m5_chunk_env) |raw|
        parseMistral5ChunkOverride(std.mem.sliceTo(raw, 0)).chunk
    else if (c.prefill_chunk_opt) |pc|
        @intCast(std.math.clamp(pc, 64, 4096))
    else
        512;
    const m5_max_seqs: usize = std.math.clamp(c.max_active_seqs, 1, mistral5_engine.max_batch_slots);
    const wide_s: usize = @max(@as(usize, 1), info0.mc.wide_residual_streams);
    const act_slot_bytes: usize = @as(usize, m5_chunk) * wide_s * @as(usize, info0.mc.hidden_size) * 2;
    const gpu_util = std.math.clamp(c.gpu_mem_util, 0.10, 0.98);
    const m5_res_toks: u32 = if (c.kv_resident_tokens > 0) c.kv_resident_tokens else if (m5_max_seq > 65_536) 65_536 else 0;

    const mesh = try c.allocator.create(pp_coord.StageChannelMesh);
    var mesh_owned_by_coord = false;
    errdefer if (!mesh_owned_by_coord) c.allocator.destroy(mesh);
    mesh.* = try pp_coord.StageChannelMesh.init(
        c.allocator,
        c.io,
        c.device,
        c.hsaco_dir,
        pp_w,
        tp_w,
        act_slot_bytes,
        .device_uncached,
        false,
    );
    errdefer if (!mesh_owned_by_coord) mesh.deinit();

    const m5_pp_steer_vram: usize = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            m5_types.glpHookTable(&info0.mc),
            total_blocks,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;

    // Auto KV mode probes after StageChannelMesh.init so channel VRAM allocations are accounted for.
    const m5_kv_mode: m5_types.KvCacheMode = opts.kv_cache_mode_opt orelse blk_kv: {
        var fp16_fits_all = true;
        for (plan.slice(), 0..) |st, si| {
            const dev_base: u32 = @intCast(si * tp_w);
            const sub_topo = try pp_coord.subTopology(c.topo, dev_base, tp_w);
            const info_s = try mistral5_weights.readPackVramInfoForStage(c.allocator, c.io, pfp, tp_w, st);
            const probe_cfg = mistral5_engine.EngineConfig{
                .max_seq_len = m5_max_seq,
                .max_chunk = m5_chunk,
                .max_active_seqs = m5_max_seqs,
                .served_model_name = c.served_model_name,
                .kv_mode = .fp16,
                .kv_resident_tokens = if (info_s.n_dsa > 0) m5_res_toks else 0,
                .use_mtp = false,
                .no_vision = true,
                .enforce_zero_eager_decode = true,
                .steer_file = c.steer_file,
                .steer_alpha = c.steer_alpha,
                .steer_layers = c.steer_layers,
                .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
                .steer_vram_bytes = m5_pp_steer_vram,
                .stage = st,
            };
            const fp16_br = mistral5_engine.estimateVramBreakdown(&info_s, probe_cfg, tp_w);
            const budget = computeMinAvailVram(c.io, c.allocator, sub_topo, @intCast(tp_w), gpu_util, fp16_br.total_bytes);
            if (fp16_br.total_bytes > budget) {
                fp16_fits_all = false;
                break;
            }
        }
        break :blk_kv if (fp16_fits_all) .fp16 else .int8_per32;
    };

    try out.print(
        "[hix2-pp] mistral5 topology TP={d}xPP={d} transport={s} peer_mapped_all={} micro_chunk={d} slot_bytes={d} splits=",
        .{ tp_w, pp_w, @tagName(mesh.transport_summary), mesh.peer_mapped_all, m5_chunk, act_slot_bytes },
    );
    for (plan.slice(), 0..) |st, si| {
        if (si > 0) try out.writeAll(",");
        try out.print("{d}", .{st.layerCount()});
    }
    try out.writeAll("\n");
    try out.flush();

    var stage_devs: [pp_plan.MAX_PP_WORLD]pp_coord.StageDeviceView = undefined;
    var stage_handles: [pp_plan.MAX_PP_WORLD]pp_coord.StageHandle = undefined;
    var stage_inited: usize = 0;
    var coord_owns_stages = false;
    defer if (!coord_owns_stages) {
        for (0..stage_inited) |si| stage_handles[si].deinit();
    };

    for (plan.slice(), 0..) |st, si| {
        const dev_base: u32 = @intCast(si * tp_w);
        const sub_topo = try pp_coord.subTopology(c.topo, dev_base, tp_w);
        const sub_gpus = try plan.stageGpus(c.gpu_ids, @intCast(si));
        stage_devs[si] = try pp_coord.StageDeviceView.init(c.device, dev_base, tp_w);
        const sdev = stage_devs[si].asHal();

        const info_s = try mistral5_weights.readPackVramInfoForStage(c.allocator, c.io, pfp, tp_w, st);
        var ecfg = mistral5_engine.EngineConfig{
            .max_seq_len = m5_max_seq,
            .max_chunk = m5_chunk,
            .max_active_seqs = m5_max_seqs,
            .served_model_name = c.served_model_name,
            .kv_mode = m5_kv_mode,
            .kv_resident_tokens = if (info_s.n_dsa > 0) m5_res_toks else 0,
            .use_mtp = false,
            .no_vision = true,
            .enforce_zero_eager_decode = true,
            .steer_file = c.steer_file,
            .steer_alpha = c.steer_alpha,
            .steer_layers = c.steer_layers,
            .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
            .steer_vram_bytes = m5_pp_steer_vram,
            .stage = st,
        };
        const full_br = mistral5_engine.estimateVramBreakdown(&info_s, ecfg, tp_w);
        const full_w = full_br.weights_bytes;
        const fixed_ov = full_br.total_bytes - full_w;
        const can_off = mistral5CanOffloadMoe(&info_s, full_w);
        if (can_off) {
            var ecfg_p = ecfg;
            ecfg_p.moe_offload_vram_mb = 1;
            const off_w = mistral5_engine.effectiveWeightsBytes(&info_s, ecfg_p) -| (1024 * 1024);
            const m5_min_slots: u64 = @max(@as(u64, 8), info_s.mc.num_experts_per_tok);
            const min_pool: u64 = @max(@as(u64, 512 * 1024 * 1024), @as(u64, info_s.n_moe) * m5_min_slots * info_s.max_moe_page_bytes);
            const wait_target = @min(full_w +| fixed_ov, off_w +| fixed_ov +| min_pool);
            const budget = computeMinAvailVram(c.io, c.allocator, sub_topo, @intCast(tp_w), gpu_util, wait_target);
            const per_rank_ram = perRankRamBudgetMb(c.ram_budget_mb, tp_w * pp_w);
            const plan_off = resolveAutoOffloadExWithPct(budget, full_w, off_w, fixed_ov, per_rank_ram, min_pool, 75);
            if (!plan_off.can_fit) {
                try out.print("Error: insufficient VRAM per rank for mistral5 PP stage {d} (need >= {d} MiB, budget {d} MiB at util={d:.2})\n", .{
                    si,
                    wait_target / (1024 * 1024),
                    budget / (1024 * 1024),
                    gpu_util,
                });
                return error.OutOfMemory;
            }
            if (plan_off.moe_offload_vram_mb > 0) {
                if (plan_off.moe_offload_ram_mb > 0) {
                    const non_inc = util_mod.env.isMoeNonInclusiveEnabled();
                    const offloaded_experts = full_w -| off_w;
                    const needed_ram = try requiredMoeOffloadRamBytesPlanned(
                        c.allocator,
                        offloaded_experts,
                        plan_off.moe_offload_vram_mb,
                        null,
                        info_s.n_moe,
                        info_s.mc.n_routed_experts,
                        @intCast(m5_min_slots),
                        non_inc,
                    );
                    if (@as(u64, plan_off.moe_offload_ram_mb) * 1024 * 1024 < needed_ram) {
                        try out.print("Error: mistral5 PP stage {d} MoE offload RAM share ({d} MiB/rank) is smaller than cold offloaded experts ({d} MiB/rank); increase --ram-budget-mb or use PP=1 with --spill-dir\n", .{
                            si,
                            plan_off.moe_offload_ram_mb,
                            needed_ram / (1024 * 1024),
                        });
                        return error.OutOfMemory;
                    }
                }
                ecfg.moe_offload_vram_mb = plan_off.moe_offload_vram_mb;
                ecfg.moe_offload_ram_mb = plan_off.moe_offload_ram_mb;
            }
        } else {
            const budget = computeMinAvailVram(c.io, c.allocator, sub_topo, @intCast(tp_w), gpu_util, full_br.total_bytes);
            if (full_br.total_bytes > budget) {
                try out.print("Error: insufficient VRAM per rank for mistral5 PP stage {d} (need {d} MiB, budget {d} MiB at util={d:.2})\n", .{
                    si,
                    full_br.total_bytes / (1024 * 1024),
                    budget / (1024 * 1024),
                    gpu_util,
                });
                return error.OutOfMemory;
            }
        }
        try out.print("[hix2-pp] mistral5 stage={d}/{d} blocks={d}..{d} (gdp={d},dsa={d},moe={d}) moe_offload_vram_mb={d}\n", .{
            si, pp_w, st.layer_start, st.layer_end, info_s.n_gdp, info_s.n_dsa, info_s.n_moe, ecfg.moe_offload_vram_mb,
        });
        try out.flush();

        var local_ids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        for (0..tp_w) |ri| local_ids[ri] = @intCast(ri);
        _ = sub_gpus;
        const s_eng = try mistral5_engine.Mistral5Engine.initFromPack(
            c.allocator,
            c.io,
            sdev,
            sub_topo,
            local_ids[0..tp_w],
            c.hsaco_dir,
            c.mem_kind,
            pfp,
            ecfg,
        );
        s_eng.setPpChannels(mesh.stageInChannels(@intCast(si)), mesh.stageOutChannels(@intCast(si)));
        stage_handles[si] = s_eng.asPpStage();
        stage_inited += 1;
    }

    var coord = try pp_coord.PpCoordinator.init(
        c.allocator,
        c.io,
        plan,
        stage_handles[0..pp_w],
        mesh,
        .{
            .max_chunk = m5_chunk,
            .micro_chunk = m5_chunk,
            .max_active_seqs = m5_max_seqs,
            .owns_stages = true,
            .owns_mesh = true,
        },
    );
    coord_owns_stages = true;
    mesh_owned_by_coord = true;
    defer coord.deinit();

    try serveHttpWithModel(
        c,
        coord,
        null,
        coord.modelInfo().image_token_id,
        null,
        struct {
            fn log(cmn: CommonServeOpts, cp: *pp_coord.PpCoordinator, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                try w.print("[hix2-serve] arch=mistral5 tp={d} pp={d} blocks={d} model={s} max_seq_len={d} chunk={d} max_seqs={d} transport={s} mtp=false", .{
                    cmn.tp_world,
                    cmn.pp_world,
                    cp.plan.total_layers,
                    cmn.served_model_name,
                    cp.modelInfo().max_seq_len,
                    cp.cfg.max_chunk,
                    cp.slots.len,
                    if (cp.mesh) |m| @tagName(m.transport_summary) else "none",
                });
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

pub fn runMistral5Serve(opts: Mistral5ServeOpts, out: anytype) !void {
    if (comptime !build_options.enable_mistral5) {
        return rejectExcludedModel("mistral5", out);
    } else return runMistral5ServeImpl(opts, out);
}

fn runMistral5ServeImpl(opts: Mistral5ServeOpts, out: anytype) !void {
    const c = opts.common;
    try rejectNonQwen4MoeServeOpts(c.moe_topk, c.moe_token_alpha_explicit, out);
    try rejectNonQwen4AdaptiveSkip(c.moe_adaptive_skip, out);
    const pfp = c.pack_file_path orelse {
        try out.print("Error: mistral5 serving requires --model <dir|repo|pack>\n", .{});
        return error.InvalidArgs;
    };
    if (c.pp_world > 1) {
        return runMistral5PipelineServe(opts, pfp, out);
    }
    if (c.tp_world == 0 or c.tp_world > abi.HIX2_TP_MAX_WORLD) {
        try out.print("Error: mistral5 supports TP=1..{d} via --gpus/--tp (got {d})\n", .{ abi.HIX2_TP_MAX_WORLD, c.tp_world });
        return error.InvalidArgs;
    }
    if (c.topo.num_gpus < c.tp_world or c.gpu_ids.len < c.tp_world) {
        try out.print("Error: mistral5 --gpus count {d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{
            c.tp_world,
            c.tp_world,
            c.topo.num_gpus,
            c.gpu_ids.len,
        });
        return error.InvalidArgs;
    }
    if (c.speculator_mode != .auto and c.speculator_mode != .mtp and c.speculator_mode != .solospec and c.speculator_mode != .none) {
        try out.print("Error: --speculator {s} is not supported for mistral5 (use auto, mtp, solospec, or none)\n", .{@tagName(c.speculator_mode)});
        return error.UnsupportedSpeculator;
    }
    const info = try mistral5_weights.readPackVramInfo(c.allocator, pfp, c.tp_world);
    if (c.speculator_mode == .solospec) {
        const ss_dir = c.solospec_adapter_spec orelse {
            try out.print("Error: --speculator solospec requires --solospec-adapter <dir>\n", .{});
            return error.MissingSoloSpecAdapter;
        };
        const m5_ss = @import("../model/mistral5/solospec.zig");
        const ss_est = try m5_ss.estimateVramBytes(c.allocator, c.io, &info.mc, ss_dir, c.tp_world, c.solospec_block);
        if (ss_est.metadata_loaded) {
            try out.print("Error: mistral5 SoloSpec GPU One-Pass kernel dispatch is not yet enabled (adapter validated & sized for MAX_BLOCK={d}, est={d} B)\n", .{ m5_ss.MAX_SOLOSPEC_BLOCK, ss_est.bytes });
        } else {
            try out.print("Error: mistral5 SoloSpec adapter metadata not found in '{s}' (fallback scratch sizing={d} B, MAX_BLOCK={d}; GPU One-Pass dispatch not yet enabled)\n", .{ ss_dir, ss_est.bytes, m5_ss.MAX_SOLOSPEC_BLOCK });
        }
        return error.UnsupportedSpeculator;
    }
    const kvo1_tier0_on = opts.kv_o1_opts != null and opts.kv_o1_opts.?.mode == .active_fuse;
    if (c.tp_world > 1) {
        try rejectSpotlightForUnsupportedMode(c.spotlight, c.spotlight_head_path, "mistral5 TP>1; use TP=1", out);
        if (try spotlight_head_mod.autoDetectSpotlightHeadPath(c.allocator, c.io, pfp)) |auto_sh| {
            defer c.allocator.free(auto_sh);
            try out.print("[hix2-serve] note: Spotlight head '{s}' is not loaded under mistral5 TP={d}; use TP=1 for /v1/spotlight\n", .{ auto_sh, c.tp_world });
        }
    } else if (kvo1_tier0_on) {
        try rejectSpotlightForUnsupportedMode(c.spotlight, c.spotlight_head_path, "mistral5 --kv-o1 on", out);
    }
    var m5_sh_res = try resolveSpotlightHeadPath(c.allocator, c.io, c.spotlight_head_path, pfp, c.tp_world == 1 and !kvo1_tier0_on);
    defer m5_sh_res.deinit(c.allocator);
    const want_mtp: bool = !kvo1_tier0_on and (c.speculator_mode == .auto or c.speculator_mode == .mtp) and info.has_mtp;
    if (c.speculator_mode == .mtp and !info.has_mtp) {
        try out.print("Error: --speculator mtp requested but pack has no mtp.* entries\n", .{});
        return error.MissingMtpWeights;
    }
    if (kvo1_tier0_on and (c.speculator_mode == .auto or c.speculator_mode == .mtp) and info.has_mtp) {
        try out.print("[hix2-serve] mistral5 --kv-o1 on disables MTP rollback to keep compacted Tier-0 block tables coherent\n", .{});
    }
    const m5_max_seq: u32 = @intCast(c.max_seq_len_opt orelse @min(@as(usize, 131_072), info.mc.max_position_embeddings));
    const m5_chunk_env = std.c.getenv("HIX2_M5_CHUNK");
    const m5_chunk_override = parseMistral5ChunkOverride(if (m5_chunk_env) |raw| std.mem.sliceTo(raw, 0) else null);
    const m5_chunk: u32 = m5_chunk_override.chunk;
    const m5_chunk_auto: bool = m5_chunk_override.is_auto;
    const mtp_swap_order = if (std.c.getenv("HIX2_MTP_SWAP_ORDER")) |raw|
        !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
    else
        opts.mtp_swap_order;
    const m5_types = @import("../model/mistral5/types.zig");
    const gpu_util = std.math.clamp(c.gpu_mem_util, 0.10, 0.98);
    var kv_mode: m5_types.KvCacheMode = opts.kv_cache_mode_opt orelse .fp16;
    const req_host_blocks: u32 = if (c.kv_host_tokens > 0)
        std.math.divCeil(u32, @intCast(c.kv_host_tokens), m5_types.KV_BLOCK_SIZE) catch unreachable
    else
        0;
    const auto_resident_default: u32 = 65_536;
    const steer_vram_b: usize = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            m5_types.glpHookTable(&info.mc),
            info.mc.num_hidden_layers,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;
    const has_vcn_jpeg = if (c.backend_kind == .kfd_aql and c.topo.num_gpus > 0 and c.topo.gpus[0].drm_render_minor != 0)
        vcn.VcnContext.probeRenderMinor(c.allocator, c.topo.gpus[0].drm_render_minor).hasHardwareJpeg()
    else
        false;
    var ecfg = mistral5_engine.EngineConfig{
        .max_seq_len = m5_max_seq,
        .max_chunk = m5_chunk,
        .max_active_seqs = std.math.clamp(c.max_active_seqs, 1, mistral5_engine.max_batch_slots),
        .served_model_name = c.served_model_name,
        .kv_mode = kv_mode,
        .steer_file = c.steer_file,
        .steer_alpha = c.steer_alpha,
        .steer_layers = c.steer_layers,
        .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
        .steer_vram_bytes = steer_vram_b,
        .kv_pool_blocks = req_host_blocks,
        .kv_resident_tokens = if (c.kv_resident_tokens > 0) c.kv_resident_tokens else if (c.kv_host_tokens > 0) auto_resident_default else 0,
        .kv_o1 = opts.kv_o1_opts,
        .use_mtp = want_mtp,
        .mtp_steps = c.mtp_steps,
        .no_vision = c.no_vision,
        .has_vcn_jpeg = has_vcn_jpeg,
        .mtp_swap_order = mtp_swap_order,
        .enforce_zero_eager_decode = true,
    };

    var ecfg_floor = ecfg;
    ecfg_floor.max_active_seqs = 1;
    if (ecfg_floor.max_chunk > 512 and m5_chunk_auto) {
        ecfg_floor.max_chunk = 512;
    }
    ecfg_floor.kv_mode = opts.kv_cache_mode_opt orelse .int8_per32;
    if (ecfg_floor.kv_resident_tokens == 0) ecfg_floor.kv_resident_tokens = auto_resident_default;
    ecfg_floor.kv_pool_blocks = requiredMistral5PoolBlocks(ecfg_floor, m5_max_seq);

    const full_br_floor = mistral5_engine.estimateVramBreakdown(&info, ecfg_floor, c.tp_world);
    const full_weights = full_br_floor.weights_bytes;
    const fixed_overhead = full_br_floor.total_bytes - full_weights;
    const can_offload_moe = mistral5CanOffloadMoe(&info, full_weights);
    var ecfg_off_probe = ecfg_floor;
    ecfg_off_probe.moe_offload_vram_mb = 1;
    const off_weights: u64 = if (can_offload_moe)
        (mistral5_engine.effectiveWeightsBytes(&info, ecfg_off_probe) -| (1024 * 1024))
    else
        full_weights;
    const m5_min_slots: u64 = @max(@as(u64, 8), info.mc.num_experts_per_tok);
    const measured_min_pool: u64 = if (can_offload_moe and info.max_moe_page_bytes > 0)
        @as(u64, info.n_moe) * m5_min_slots * info.max_moe_page_bytes
    else
        0;
    const min_moe_pool: u64 = @max(@as(u64, 512 * 1024 * 1024), measured_min_pool);
    const explicit_moe_mb: ?usize = if (c.moe_offload_pct) |pct|
        computeQwen4MoeOffloadBudget(&info.mc, full_weights, off_weights, pct, measured_min_pool)
    else
        null;
    const full_threshold = full_weights +| fixed_overhead;
    const moe_threshold = off_weights +| fixed_overhead +| min_moe_pool;
    const wait_target: u64 = if (explicit_moe_mb) |mb|
        (if (mb > 0) off_weights +| fixed_overhead +| (@as(u64, mb) * 1024 * 1024) else full_threshold)
    else if (can_offload_moe)
        @min(full_threshold, moe_threshold)
    else
        full_threshold;
    const budget: u64 = computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(c.tp_world), gpu_util, wait_target);
    const per_rank_ram_mb = perRankRamBudgetMb(c.ram_budget_mb, c.tp_world);
    const offload_plan = if (explicit_moe_mb) |mb|
        resolveExplicitMoeOffload(budget, full_weights, off_weights, fixed_overhead, per_rank_ram_mb, mb)
    else blk_m5_offload: {
        const plan_hi = resolveAutoOffloadExWithPct(budget, full_weights, off_weights, fixed_overhead, per_rank_ram_mb, min_moe_pool, 75);
        if (plan_hi.can_fit and plan_hi.moe_offload_vram_mb > 0) {
            var probe_hi = ecfg;
            probe_hi.moe_offload_vram_mb = plan_hi.moe_offload_vram_mb;
            probe_hi.max_chunk = if (m5_chunk_auto) @max(m5_chunk, @as(u32, 4096)) else m5_chunk;
            probe_hi.max_active_seqs = @min(ecfg.max_active_seqs, @as(usize, 4));
            if (probe_hi.kv_resident_tokens == 0) probe_hi.kv_resident_tokens = auto_resident_default;
            if (opts.kv_cache_mode_opt == null) probe_hi.kv_mode = .int8_per32;
            if (mistral5_engine.computePoolBlocksForBudget(&info, probe_hi, c.tp_world, budget) >= requiredMistral5PoolBlocks(probe_hi, m5_max_seq)) {
                break :blk_m5_offload plan_hi;
            }
        }
        break :blk_m5_offload resolveAutoOffloadEx(budget, full_weights, off_weights, fixed_overhead, per_rank_ram_mb, min_moe_pool);
    };
    if (!offload_plan.can_fit) {
        try out.print("Error: insufficient VRAM per rank for mistral5 context={d} TP={d} (need >= {d} MiB, budget {d} MiB at util={d:.2}); pass --max-seq-len <n> or more GPUs\n", .{
            ecfg.max_seq_len,
            c.tp_world,
            wait_target / (1024 * 1024),
            budget / (1024 * 1024),
            gpu_util,
        });
        return error.OutOfMemory;
    }
    if (offload_plan.moe_offload_vram_mb > 0 and offload_plan.moe_offload_ram_mb > 0 and c.spill_dir == null and c.moe_ssd_cache == null and c.nvme_offload_dir == null) {
        const non_inc = util_mod.env.isMoeNonInclusiveEnabled();
        const offloaded_experts = full_weights -| off_weights;
        const needed_ram = try requiredMoeOffloadRamBytesPlanned(
            c.allocator,
            offloaded_experts,
            offload_plan.moe_offload_vram_mb,
            null,
            info.n_moe,
            info.mc.n_routed_experts,
            @intCast(m5_min_slots),
            non_inc,
        );
        if (@as(u64, offload_plan.moe_offload_ram_mb) * 1024 * 1024 < needed_ram) {
            try out.print("Error: MoE offload RAM share ({d} MiB/rank) is smaller than cold offloaded experts ({d} MiB/rank) and --spill-dir is unset; increase --ram-budget-mb or pass --spill-dir <dir>\n", .{
                offload_plan.moe_offload_ram_mb,
                needed_ram / (1024 * 1024),
            });
            return error.InvalidArgs;
        }
    }
    var spill = if (c.spill_dir != null and offload_plan.moe_offload_vram_mb > 0)
        try resolveSpillPaths(c.allocator, c.io, c.spill_dir)
    else
        SpillPaths{ .allocator = c.allocator };
    defer spill.deinit();
    if (offload_plan.moe_offload_vram_mb > 0) {
        ecfg.moe_offload_vram_mb = offload_plan.moe_offload_vram_mb;
        ecfg.moe_offload_ram_mb = offload_plan.moe_offload_ram_mb;
        ecfg.moe_offload_disk_path = spill.moe_path;
        if (m5_chunk_auto and ecfg.max_chunk < 4096) {
            ecfg.max_chunk = 4096;
        }
        ecfg.moe_ssd_cache_dir = try resolveEffectiveNvmeOffloadDir(c.io, c.moe_ssd_cache, c.nvme_offload_dir);
        ecfg.moe_ssd_offload = if (c.moe_ssd_cache != null or c.nvme_offload_dir != null) true else null;
        try out.print("[hix2-serve] mistral5 auto-enabled MoeExpertPager (moe_offload_vram_mb={d} ram_mb={d} spill={s} TP={d})\n", .{
            ecfg.moe_offload_vram_mb,
            ecfg.moe_offload_ram_mb,
            spill.moe_path orelse "none",
            c.tp_world,
        });
    }

    const M5FitCtx = struct {
        info: *const mistral5_weights.PackVramInfo,
        ecfg: mistral5_engine.EngineConfig,
        tp_world: u32,
        budget: u64,
        fn fits(ctx: @This(), chunk: u32) bool {
            var cfg_try = ctx.ecfg;
            cfg_try.max_chunk = chunk;
            return mistral5_engine.computePoolBlocksForBudget(ctx.info, cfg_try, ctx.tp_world, ctx.budget) >= requiredMistral5PoolBlocks(cfg_try, cfg_try.max_seq_len);
        }
        fn resolveChunk(
            info_p: *const mistral5_weights.PackVramInfo,
            cfg_base: mistral5_engine.EngineConfig,
            tp_w: u32,
            b: u64,
            auto_chunk: bool,
        ) u32 {
            if (!auto_chunk or cfg_base.max_chunk <= 512) return cfg_base.max_chunk;
            return chunk_policy.resolveChunkWithFallback(cfg_base.max_chunk, 512, @This(){
                .info = info_p,
                .ecfg = cfg_base,
                .tp_world = tp_w,
                .budget = b,
            }, fits);
        }
    };

    if (opts.kv_cache_mode_opt == null) {
        const fp16_chunk = M5FitCtx.resolveChunk(&info, ecfg, c.tp_world, budget, m5_chunk_auto);
        var fp16_cfg = ecfg;
        fp16_cfg.max_chunk = fp16_chunk;
        const fp16_need = requiredMistral5PoolBlocks(fp16_cfg, m5_max_seq);
        const fp16_blocks = mistral5_engine.computePoolBlocksForBudget(&info, fp16_cfg, c.tp_world, budget);
        if (fp16_blocks < fp16_need) {
            kv_mode = .int8_per32;
            ecfg.kv_mode = .int8_per32;
            const i8_blocks = mistral5_engine.computePoolBlocksForBudget(&info, ecfg, c.tp_world, budget);
            try out.print("[hix2-serve] mistral5 auto-selected kv_cache=int8_per32 (fp16 fit {d}/{d}, int8 fit {d} blocks for ctx={d} TP={d} max_seqs={d})\n", .{
                fp16_blocks,
                fp16_need,
                i8_blocks,
                m5_max_seq,
                c.tp_world,
                ecfg.max_active_seqs,
            });
        } else {
            ecfg.max_chunk = fp16_chunk;
        }
    }

    if (ecfg.kv_resident_tokens == 0 and
        mistral5_engine.computePoolBlocksForBudget(&info, ecfg, c.tp_world, budget) < requiredMistral5PoolBlocks(ecfg, m5_max_seq))
    {
        const res_candidates = [_]u32{ auto_resident_default, 16_384 };
        for (res_candidates) |cand_res| {
            var stream_cfg = ecfg;
            stream_cfg.kv_resident_tokens = cand_res;
            if (stream_cfg.moe_offload_vram_mb > 0 and stream_cfg.max_active_seqs > 4) {
                stream_cfg.max_active_seqs = 4;
            }
            stream_cfg.max_chunk = M5FitCtx.resolveChunk(&info, stream_cfg, c.tp_world, budget, m5_chunk_auto);
            const stream_need = requiredMistral5PoolBlocks(stream_cfg, m5_max_seq);
            const stream_blocks = mistral5_engine.computePoolBlocksForBudget(&info, stream_cfg, c.tp_world, budget);
            if (stream_blocks >= stream_need or cand_res == res_candidates[res_candidates.len - 1] and opts.kv_cache_mode_opt != null) {
                ecfg.kv_resident_tokens = cand_res;
                try out.print("[hix2-serve] mistral5 auto-enabled dsa_kvstream (resident={d}tok kv_cache={s} ctx={d} TP={d})\n", .{
                    ecfg.kv_resident_tokens,
                    @tagName(ecfg.kv_mode),
                    m5_max_seq,
                    c.tp_world,
                });
                break;
            }
        }
    }

    shrinkMistral5ForBudget(&info, &ecfg, c.tp_world, budget, m5_chunk_auto);
    ecfg.max_chunk = M5FitCtx.resolveChunk(&info, ecfg, c.tp_world, budget, m5_chunk_auto);
    const req_min_blocks = requiredMistral5PoolBlocks(ecfg, m5_max_seq);
    const fit_blocks = mistral5_engine.computePoolBlocksForBudget(&info, ecfg, c.tp_world, budget);
    if (fit_blocks < req_min_blocks) {
        var fail_cfg = ecfg;
        fail_cfg.kv_pool_blocks = req_min_blocks;
        const br_fail = mistral5_engine.estimateVramBreakdown(&info, fail_cfg, c.tp_world);
        try out.print("Error: insufficient VRAM per rank for mistral5 context={d} TP={d} kv_cache={s} (need {d} MiB, budget {d} MiB); pass --max-seq-len <n>, --kv-cache int8, --kv-resident <tokens>, or more GPUs\n", .{
            ecfg.max_seq_len,
            c.tp_world,
            @tagName(ecfg.kv_mode),
            br_fail.total_bytes / (1024 * 1024),
            budget / (1024 * 1024),
        });
        return error.OutOfMemory;
    }
    ecfg.kv_pool_blocks = if (req_host_blocks > 0) @min(fit_blocks, @max(req_min_blocks, req_host_blocks)) else fit_blocks;
    const br = mistral5_engine.estimateVramBreakdown(&info, ecfg, c.tp_world);
    if (br.total_bytes > budget) {
        try out.print("Error: insufficient VRAM per rank for mistral5 context={d} TP={d} (need {d} MiB, budget {d} MiB); pass --max-seq-len <n> or more GPUs\n", .{
            ecfg.max_seq_len,
            c.tp_world,
            br.total_bytes / (1024 * 1024),
            budget / (1024 * 1024),
        });
        return error.OutOfMemory;
    }
    const eng = try mistral5_engine.Mistral5Engine.initFromPack(
        c.allocator,
        c.io,
        c.device,
        c.topo,
        c.gpu_ids[0..c.tp_world],
        c.hsaco_dir,
        c.mem_kind,
        pfp,
        ecfg,
    );
    defer eng.deinit();
    if (m5_sh_res.path) |sh_path| {
        if (c.spotlight_head_path != null or eng.supportsSpotlight()) {
            try eng.loadSpotlightHead(c.io, sh_path);
            const sh = &eng.spotlight_head.?;
            try out.print(
                "[hix2-serve] mistral5 spotlight head loaded: {s} ({d}x{d}, mlp_hidden={d}, nonunit_temps={})\n",
                .{ sh_path, sh.n_global_layers, sh.n_q_heads, sh.mlp_hidden, sh.has_nonunit_temps },
            );
        }
    }
    if (eng.rn.ranks[0].w.expert_pager) |*ep| {
        if (ep.ssdOffloadActive()) try ep.logP2pDmaDiagnostic(out);
    }

    if (eng.vision != null and c.backend_kind == .kfd_aql and c.topo.num_gpus > 0 and c.topo.gpus[0].drm_render_minor != 0) {
        const gpu0_minor = c.topo.gpus[0].drm_render_minor;
        eng.attachVcn(gpu0_minor) catch |err| {
            out.print("[hix2-serve] Mistral5 VCN unavailable on renderD{d} ({s}); using CPU fallback\n", .{
                gpu0_minor, @errorName(err),
            }) catch {};
        };
    }

    try serveHttpWithModel(
        c,
        eng,
        null,
        eng.modelInfo().image_token_id,
        null,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *mistral5_engine.Mistral5Engine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const mc = eng_ptr.cfg;
                const est = mistral5_engine.estimateVramBreakdown(&eng_ptr.info, mc, cmn.tp_world);
                try w.print("[hix2-serve] arch=mistral5 quant={s} tp={d} model={s} max_seq_len={d} chunk={d} max_seqs={d} kv_cache={s} kv_pool_tokens={d} mtp={}(k={d},{s}) vision={} vcn={} vram_est={d}MiB/rank", .{
                    @tagName(eng_ptr.info.mc.quant_format),
                    cmn.tp_world,
                    cmn.served_model_name,
                    mc.max_seq_len,
                    mc.max_chunk,
                    mc.max_active_seqs,
                    @tagName(mc.kv_mode),
                    @as(u64, eng_ptr.rn.kv_pool_blocks) * @import("../model/mistral5/types.zig").KV_BLOCK_SIZE,
                    eng_ptr.active_mtp,
                    eng_ptr.mtp_max_k,
                    @tagName(eng_ptr.mtp_k_mode),
                    eng_ptr.vision != null,
                    eng_ptr.jpegAvailable(),
                    est.total_bytes / (1024 * 1024),
                });
                if (est.kv_stream_active) {
                    try w.print(" dsa_kvstream=host({d}MiB)+ring({d}tok,{d}MiB)", .{
                        est.kv_host_bytes / (1024 * 1024),
                        @as(u64, est.kv_ring_slots) * @import("../model/mistral5/types.zig").KV_BLOCK_SIZE,
                        est.kv_stream_vram_bytes / (1024 * 1024),
                    });
                }
                if (mc.kv_o1) |ko| {
                    if (ko.mode != .off) {
                        const ko_mode_s: []const u8 = switch (ko.mode) {
                            .off => "off",
                            .shadow_observe => "shadow",
                            .active_fuse => "on",
                        };
                        try w.print(" kv_o1={s} kv_o1_budget={d} kv_o1_state_mib={d}", .{
                            ko_mode_s,
                            ko.tier0_budget_tokens,
                            est.kv_o1_bytes / (1024 * 1024),
                        });
                    }
                }
                if (mc.moe_offload_vram_mb > 0) {
                    try w.print(" moe_offload_vram_mb={d}", .{mc.moe_offload_vram_mb});
                }
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

pub const Inkling2ServeOpts = struct {
    common: CommonServeOpts,
    kv_cache_mode: kv_conv_pager.KvCacheMode,
    moe_prefill_act: continuous_batch.MoePrefillAct = .int8,
    p3_k: prefill.Phase3Kernels,
    bk_s: batched_decode.BatchedDecodeKernels,
    vk_s: ?vision.VisionKernels = null,
    dk_s: ?dspark.DsparkKernels = null,
};

pub const Inkling2PackSizing = struct {
    has_pack: bool = false,
    payload_bytes: u64 = 0,
    vis_bytes: u64 = 0,
    mtp_bytes: u64 = 0,
    embed_bytes: u64 = 0,
    lm_head_bytes: u64 = 0,
    sharded_dense_bytes: u64 = 0,
    replicated_other_bytes: u64 = 0,
    hi2_bytes: u64 = 0,
    dense_i8_bytes: u64 = 0,
    has_dspark: bool = false,
    is_single_copy: bool = false,
};

pub const Inkling2PlacementPlan = struct {
    offload: AutoOffloadPlan,
    sizing: ServingSizingResult,
    host_embed: bool,
    auto_host_embed: bool,
    dspark_max_reqs: usize,
    full_weights_per_rank: u64,
    offloaded_per_rank: u64,
    active_weights_per_rank: u64,
    extra_prefill_scratch_bytes: u64,
};

fn computeInkling2Rank0Weights(
    pack: Inkling2PackSizing,
    tp_world: u32,
    no_vision: bool,
    use_dspark: bool,
    host_embed: bool,
) struct { full: u64, offloaded: u64 } {
    const w64: u64 = @max(@as(u64, 1), tp_world);
    const sharded_bytes = pack.sharded_dense_bytes +| pack.lm_head_bytes;
    const sharded_per_rank = (sharded_bytes + w64 - 1) / w64;
    const emb_bytes: u64 = if (host_embed) 0 else pack.embed_bytes;
    const rank0_extra: u64 = (if (no_vision) @as(u64, 0) else pack.vis_bytes +| (64 * 1024 * 1024)) +
        (if (use_dspark) pack.mtp_bytes +| (if (tp_world > 1) @as(u64, 184 * 1024 * 1024) else @as(u64, 40 * 1024 * 1024)) else @as(u64, 0));
    const dense_est: u64 = if (pack.has_pack and pack.dense_i8_bytes > 0)
        pack.dense_i8_bytes
    else if (pack.has_pack)
        ((2_000 * @as(u64, 1024 * 1024)) / w64 + 200 * @as(u64, 1024 * 1024))
    else
        0;
    const offloaded = sharded_per_rank +| pack.replicated_other_bytes +| emb_bytes +| dense_est +| rank0_extra;
    const eff_hi2: u64 = if (pack.has_pack and !pack.is_single_copy and pack.hi2_bytes > 0)
        (pack.hi2_bytes * 54) / 100
    else
        pack.hi2_bytes;
    const hi2_per_rank = (eff_hi2 + w64 - 1) / w64;
    return .{
        .full = offloaded +| hi2_per_rank,
        .offloaded = offloaded,
    };
}

fn computeInkling2WsPerTok(mc: model_config.ModelConfig, tp_world: u32) u64 {
    const w64: u64 = @max(@as(u64, 1), tp_world);
    const inter_loc: u64 = @max(@as(u64, 1), @as(u64, mc.intermediate_size) / w64);
    return @as(u64, mc.hidden_size) * 144 +
        @as(u64, mc.num_experts_per_tok) * (inter_loc * 4 + @as(u64, mc.hidden_size) * 5 + 12) +
        @as(u64, mc.num_attention_heads) * (@as(u64, mc.head_dim) + 2) * 32 * 4;
}

fn computeInkling2ExtraScratch(mc: model_config.ModelConfig, tp_world: u32, avail_budget: u64, is_offload: bool) u64 {
    const res_slack: u64 = 256 * 1024 * 1024;
    if (!is_offload) return res_slack;
    // Inkling-2 prefill workspace & kernels are validated up to chunk=1024 (prefill_test M_max=1024;
    // chunk=2048 corrupts 16K/64K needle output and drops offload KV below 128K).
    // Reserve the full workspace delta above INKLING2_BASELINE_PREFILL_WS_BYTES (640 MiB inside
    // computeInkling2RuntimeHeadroom) so no unbudgeted token credit is needed at selection time.
    const target_ws = INKLING2_PREFILL_WS_BASE_BYTES + @as(u64, 1024) * computeInkling2WsPerTok(mc, tp_world);
    const extra_req = (target_ws -| INKLING2_BASELINE_PREFILL_WS_BYTES) + res_slack;
    return if (extra_req > 0 and extra_req <= avail_budget / 8) extra_req else res_slack;
}

pub fn rejectUnsupportedDSpineServe(mode: spec.SpeculatorMode, out: anytype) !void {
    if (mode == .dspine or mode == .dspine2) {
        try out.print("Error: --speculator {s} GPU drafter runtime is not yet enabled at serve time (config/loader + HIX2-KIR zero-sync hooks are wired in src/spec/dspine.zig)\n", .{@tagName(mode)});
        return error.UnsupportedSpeculator;
    }
}

pub fn validateInkling2SpeculatorMode(mode: continuous_batch.SpeculatorMode) !void {
    if (mode == .dspine or mode == .dspine2) return error.UnsupportedSpeculator;
}

pub fn resolveInkling2ServeSpeculatorMode(
    requested: continuous_batch.SpeculatorMode,
    enforce_zero_eager_decode: bool,
) continuous_batch.SpeculatorMode {
    if (enforce_zero_eager_decode) return .none;
    return requested;
}

pub fn resolveInkling2PlacementPlan(
    pack: Inkling2PackSizing,
    mc: model_config.ModelConfig,
    tp_world: u32,
    rank0_vram_bytes: u64,
    gpu_mem_util: f64,
    kv_mode: kv_conv_pager.KvCacheMode,
    speculator_mode: continuous_batch.SpeculatorMode,
    max_active_seqs: usize,
    explicit_max_seq_len: ?usize,
    no_vision: bool,
    host_embed_opt: ?bool,
    moe_offload_pct: ?u8,
    per_rank_ram_mb: usize,
) Inkling2PlacementPlan {
    return resolveInkling2PlacementPlanWithBudget(
        pack,
        mc,
        tp_world,
        rank0_vram_bytes,
        gpu_mem_util,
        null,
        kv_mode,
        speculator_mode,
        max_active_seqs,
        explicit_max_seq_len,
        no_vision,
        host_embed_opt,
        moe_offload_pct,
        per_rank_ram_mb,
    );
}

pub fn resolveInkling2PlacementPlanWithBudget(
    pack: Inkling2PackSizing,
    mc: model_config.ModelConfig,
    tp_world: u32,
    rank0_vram_bytes: u64,
    gpu_mem_util: f64,
    avail_budget_override: ?u64,
    kv_mode: kv_conv_pager.KvCacheMode,
    speculator_mode: continuous_batch.SpeculatorMode,
    max_active_seqs: usize,
    explicit_max_seq_len: ?usize,
    no_vision: bool,
    host_embed_opt: ?bool,
    moe_offload_pct: ?u8,
    per_rank_ram_mb: usize,
) Inkling2PlacementPlan {
    const util = std.math.clamp(gpu_mem_util, 0.10, 0.98);
    const vram_eff: u64 = if (rank0_vram_bytes > 0) rank0_vram_bytes else 32 * @as(u64, 1024 * 1024 * 1024);
    const avail_budget: u64 = avail_budget_override orelse @as(u64, @intFromFloat(@as(f64, @floatFromInt(vram_eff)) * util));
    const vis_cells_budget: ?usize = if (no_vision) 0 else null;
    const use_dspark = pack.has_dspark and (speculator_mode != .none);
    const base_headroom = computeInkling2RuntimeHeadroom(mc, kv_mode, tp_world, max_active_seqs, vis_cells_budget);
    const res_scratch = computeInkling2ExtraScratch(mc, tp_world, avail_budget, false);
    const off_scratch = computeInkling2ExtraScratch(mc, tp_world, avail_budget, true);
    const w64: u64 = @max(@as(u64, 1), tp_world);
    const nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.num_key_value_heads) / @as(usize, @intCast(w64)));
    const full_visits: usize = @max(@as(usize, 1), @as(usize, mc.fullAttnVisits()));
    const full_blk_bytes_total: u64 = @intCast(full_visits * kv_conv_pager.bytesPerBlock(kv_mode, nkv_local, mc.head_dim, kv_conv_pager.BLOCK_SIZE));

    const tryHostEmbed = struct {
        fn run(
            p: Inkling2PackSizing,
            mcfg: model_config.ModelConfig,
            tw: u32,
            rv: u64,
            gutil: f64,
            avail_b: u64,
            rt_hr: u64,
            res_scr: u64,
            off_scr: u64,
            full_blk_b: u64,
            kvm: kv_conv_pager.KvCacheMode,
            spm: continuous_batch.SpeculatorMode,
            mas: usize,
            exp_seq: ?usize,
            no_vis: bool,
            use_ds: bool,
            he: bool,
            pct_opt: ?u8,
            ram_mb: usize,
            vis_cells: ?usize,
        ) Inkling2PlacementPlan {
            const w_pair = computeInkling2Rank0Weights(p, tw, no_vis, use_ds, he);
            const mib_u64: u64 = 1024 * 1024;
            const embed_ram_mb: usize = if (he and p.embed_bytes > 0)
                @intCast((std.mem.alignForward(u64, @max(p.embed_bytes, 64), 4096) + mib_u64 - 1) / mib_u64)
            else
                0;
            const eff_ram_mb: usize = if (ram_mb > 0) ram_mb -| embed_ram_mb else 0;
            const ram_allows_embed = (ram_mb == 0) or (embed_ram_mb <= ram_mb);
            const target_seq: usize = exp_seq orelse @min(mcfg.max_position_embeddings, 262_144);
            const target_blks: u64 = @intCast((target_seq + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16);
            const tight_vram = avail_b <= 12 * @as(u64, 1024 * 1024 * 1024);
            const max_ds_req: usize = if (!use_ds) 0 else if (tight_vram) @min(mas, 3) else @min(mas, 8);
            const mtp_nkv: u64 = @max(@as(u64, 1), @as(u64, mcfg.mtp_num_key_value_heads));
            const per_req_ds_blk: u64 = mtp_nkv * 2 * kv_conv_pager.BLOCK_SIZE * @as(u64, mcfg.mtp_head_dim) * @sizeOf(u16);

            const solveOffloadWithRam = struct {
                fn call(
                    pk: Inkling2PackSizing,
                    wp: @TypeOf(w_pair),
                    ab: u64,
                    res_ovh: u64,
                    off_ovh: u64,
                    pct_o: ?u8,
                    total_ram_mb: usize,
                    rem_ram_mb: usize,
                    emb_ok: bool,
                ) AutoOffloadPlan {
                    if (!emb_ok) return .{ .can_fit = false };
                    if (!(pk.has_pack and pk.hi2_bytes > 0)) {
                        return .{ .can_fit = (wp.full +| res_ovh <= ab), .kv_offload_ram_mb = rem_ram_mb };
                    }
                    if (pct_o == null and wp.full +| res_ovh <= ab) {
                        return .{
                            .can_fit = true,
                            .moe_offload_vram_mb = 0,
                            .moe_offload_ram_mb = 0,
                            .kv_offload_ram_mb = rem_ram_mb,
                        };
                    }
                    var plan: AutoOffloadPlan = if (pct_o) |pct| blk_o: {
                        if (pct == 0) break :blk_o resolveExplicitMoeOffload(ab, wp.full, wp.offloaded, res_ovh, rem_ram_mb, 0);
                        const moe_total = wp.full -| wp.offloaded;
                        const res_bytes = (moe_total * (100 - @min(@as(u64, pct), 100))) / 100;
                        const res_mb: usize = @intCast(@max(@as(u64, 512), res_bytes / (1024 * 1024)));
                        const full_scr_plan = resolveExplicitMoeOffload(ab, wp.full, wp.offloaded, off_ovh, rem_ram_mb, res_mb);
                        break :blk_o if (full_scr_plan.can_fit) full_scr_plan else resolveExplicitMoeOffload(ab, wp.full, wp.offloaded, res_ovh, rem_ram_mb, res_mb);
                    } else blk_a: {
                        const full_scr_plan = resolveAutoOffload(ab, wp.full, wp.offloaded, off_ovh, rem_ram_mb);
                        break :blk_a if (full_scr_plan.can_fit) full_scr_plan else resolveAutoOffload(ab, wp.full, wp.offloaded, res_ovh, rem_ram_mb);
                    };
                    if (total_ram_mb > 0 and rem_ram_mb == 0 and plan.moe_offload_vram_mb > 0) {
                        plan.can_fit = false;
                    }
                    return plan;
                }
            }.call;

            var chosen_ds_reqs: usize = max_ds_req;
            var chosen_offload = AutoOffloadPlan{ .can_fit = false };
            const min_kv_floor: u64 = target_blks * full_blk_b;
            const dspark_min_reqs: usize = if (!use_ds) 0 else 1;
            var ds_cand: usize = max_ds_req;
            while (true) {
                const ds_kv_bytes: u64 = @as(u64, ds_cand) * target_blks * per_req_ds_blk;
                const res_ovh = rt_hr +| res_scr +| min_kv_floor +| ds_kv_bytes;
                const off_ovh = rt_hr +| off_scr +| min_kv_floor +| ds_kv_bytes;
                const off_cand = solveOffloadWithRam(p, w_pair, avail_b, res_ovh, off_ovh, pct_opt, ram_mb, eff_ram_mb, ram_allows_embed);

                if (off_cand.can_fit) {
                    if (ds_cand > 1 and off_cand.moe_offload_vram_mb > 0 and chosen_offload.can_fit == false) {
                        // Prefer 100% resident MoE (or maximizing tight-VRAM MoE residency pool) over multiple concurrent DSpark KV slots.
                        const ds1_kv = @as(u64, 1) * target_blks * per_req_ds_blk;
                        if (tight_vram or w_pair.full +| rt_hr +| res_scr +| min_kv_floor +| ds1_kv <= avail_b) {
                            ds_cand -= 1;
                            continue;
                        }
                    }
                    chosen_ds_reqs = ds_cand;
                    chosen_offload = off_cand;
                    break;
                }
                if (ds_cand <= dspark_min_reqs) {
                    chosen_ds_reqs = ds_cand;
                    chosen_offload = off_cand;
                    break;
                }
                ds_cand -= 1;
            }
            if (!chosen_offload.can_fit and p.has_pack and p.hi2_bytes > 0 and exp_seq == null) {
                const min_blks_4k: u64 = (4096 + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16;
                const ds_min_kv: u64 = @as(u64, chosen_ds_reqs) * min_blks_4k * per_req_ds_blk;
                const min_full_kv_4k: u64 = min_blks_4k * full_blk_b;
                const min_res = rt_hr +| res_scr +| ds_min_kv +| min_full_kv_4k;
                const min_off = rt_hr +| off_scr +| ds_min_kv +| min_full_kv_4k;
                chosen_offload = solveOffloadWithRam(p, w_pair, avail_b, min_res, min_off, pct_opt, ram_mb, eff_ram_mb, ram_allows_embed);
            }
            const active_w = if (chosen_offload.moe_offload_vram_mb > 0)
                w_pair.offloaded +| @as(u64, chosen_offload.moe_offload_vram_mb) * 1024 * 1024
            else
                w_pair.full;
            const eff_scratch = if (chosen_offload.moe_offload_vram_mb > 0 and
                active_w +| rt_hr +| off_scr +| min_kv_floor +| (@as(u64, chosen_ds_reqs) * target_blks * per_req_ds_blk) <= avail_b)
                off_scr
            else
                res_scr;
            const sizing = resolveServingSeqAndKvBlocks(.{
                .has_pack = p.has_pack,
                .pack_payload_bytes = p.payload_bytes,
                .pack_hi2_bytes = p.hi2_bytes,
                .pack_dense_i8_bytes = p.dense_i8_bytes,
                .pack_has_dspark = p.has_dspark,
                .pack_is_single_copy = p.is_single_copy,
                .tp_world = tw,
                .rank0_vram_bytes = rv,
                .gpu_mem_utilization = gutil,
                .kv_mode = kvm,
                .speculator_mode = spm,
                .max_active_seqs = mas,
                .vision_max_cells = vis_cells,
                .explicit_max_seq_len = exp_seq,
                .moe_offload_vram_mb = chosen_offload.moe_offload_vram_mb,
                .extra_prefill_scratch_bytes = eff_scratch,
                .model_cfg = mcfg,
                .weights_per_rank_override = if (chosen_offload.moe_offload_vram_mb > 0) w_pair.offloaded else w_pair.full,
                .dspark_max_reqs = chosen_ds_reqs,
                .avail_budget_override = avail_b,
            });
            return .{
                .offload = chosen_offload,
                .sizing = sizing,
                .host_embed = he,
                .auto_host_embed = false,
                .dspark_max_reqs = chosen_ds_reqs,
                .full_weights_per_rank = w_pair.full,
                .offloaded_per_rank = w_pair.offloaded,
                .active_weights_per_rank = active_w,
                .extra_prefill_scratch_bytes = eff_scratch,
            };
        }
    }.run;

    if (host_embed_opt) |exp| {
        return tryHostEmbed(pack, mc, tp_world, rank0_vram_bytes, gpu_mem_util, avail_budget, base_headroom, res_scratch, off_scratch, full_blk_bytes_total, kv_mode, speculator_mode, max_active_seqs, explicit_max_seq_len, no_vision, use_dspark, exp, moe_offload_pct, per_rank_ram_mb, vis_cells_budget);
    }
    const dev_plan = tryHostEmbed(pack, mc, tp_world, rank0_vram_bytes, gpu_mem_util, avail_budget, base_headroom, res_scratch, off_scratch, full_blk_bytes_total, kv_mode, speculator_mode, max_active_seqs, explicit_max_seq_len, no_vision, use_dspark, false, moe_offload_pct, per_rank_ram_mb, vis_cells_budget);
    if (pack.embed_bytes == 0) return dev_plan;

    const host_plan = tryHostEmbed(pack, mc, tp_world, rank0_vram_bytes, gpu_mem_util, avail_budget, base_headroom, res_scratch, off_scratch, full_blk_bytes_total, kv_mode, speculator_mode, max_active_seqs, explicit_max_seq_len, no_vision, use_dspark, true, moe_offload_pct, per_rank_ram_mb, vis_cells_budget);
    const should_auto_host = host_plan.offload.can_fit and (!dev_plan.offload.can_fit or
        (dev_plan.offload.moe_offload_vram_mb > 0 and host_plan.offload.moe_offload_vram_mb == 0) or
        host_plan.sizing.max_seq_len > dev_plan.sizing.max_seq_len or
        (dev_plan.offload.moe_offload_vram_mb > 0 and host_plan.offload.moe_offload_vram_mb > dev_plan.offload.moe_offload_vram_mb));
    if (should_auto_host) {
        var out_plan = host_plan;
        out_plan.auto_host_embed = true;
        return out_plan;
    }
    return dev_plan;
}

fn inkling2PackSizingFromFitq2(sz: inkling2_fitq2_loader.Fitq2PackSizing) Inkling2PackSizing {
    return .{
        .has_pack = sz.has_pack,
        .payload_bytes = sz.payload_bytes,
        .vis_bytes = sz.vis_bytes,
        .mtp_bytes = sz.mtp_bytes,
        .embed_bytes = @max(sz.embed_bytes, sz.embed_f16_bytes),
        .lm_head_bytes = sz.lm_head_bytes,
        .sharded_dense_bytes = sz.sharded_dense_bytes,
        .replicated_other_bytes = sz.replicated_other_bytes,
        .hi2_bytes = sz.hi2_bytes,
        .dense_i8_bytes = sz.dense_i8_bytes,
        .has_dspark = sz.has_dspark,
        .is_single_copy = sz.is_single_copy,
    };
}

fn accountInkling2V7NonMoeEntry(
    pack: *Inkling2PackSizing,
    name: []const u8,
    byte_len: u64,
    dtype: anytype,
    decoded: ?inkling2_hi2_v7_pack.DenseDecodedBytes,
) void {
    const is_embed_blob = std.mem.eql(u8, name, "model.llm.embed.hi2v7blob") or
        std.mem.eql(u8, name, "embed_tokens.hi2v7blob");
    const is_embed_raw = std.mem.eql(u8, name, "model.llm.embed.weight") or
        std.mem.eql(u8, name, "model.language_model.embed_tokens.weight");
    const is_lm_head_v7 = std.mem.eql(u8, name, "model.llm.unembed.weight") or
        std.mem.eql(u8, name, "model.llm.unembed.hi2v7blob") or
        std.mem.eql(u8, name, "lm_head.hi2v7blob");
    if (decoded) |dec| {
        const fp16_b: u64 = @intCast(dec.fp16_bytes);
        const i8_b: u64 = @intCast(dec.i8_bytes);
        if (is_embed_blob) {
            pack.embed_bytes += fp16_b;
        } else if (is_lm_head_v7) {
            pack.lm_head_bytes += fp16_b;
            pack.dense_i8_bytes += i8_b;
        } else {
            pack.replicated_other_bytes += fp16_b;
            pack.dense_i8_bytes += i8_b;
        }
        return;
    }
    if (is_embed_raw) {
        pack.embed_bytes += std.mem.alignForward(u64, byte_len * 2 + 128, 64);
    } else if (is_lm_head_v7) {
        pack.lm_head_bytes += std.mem.alignForward(u64, byte_len * 2 + 128, 64);
    } else if (dtype == .bf16 or dtype == .f16) {
        pack.replicated_other_bytes += std.mem.alignForward(u64, byte_len * 2 + 128, 64);
        if (std.mem.startsWith(u8, name, "model.llm.layers.") or std.mem.startsWith(u8, name, "model.language_model.layers.")) {
            pack.dense_i8_bytes += std.mem.alignForward(u64, byte_len, 64) + 4096;
        }
    } else {
        pack.replicated_other_bytes += std.mem.alignForward(u64, byte_len, 64) + 128;
    }
}

fn maxV7MoeBytesAcrossRanks(by_rank: []const u64) u64 {
    var mx: u64 = 0;
    for (by_rank) |rb| {
        if (rb > mx) mx = rb;
    }
    return mx;
}

pub fn runInkling2ServeOrLoopback(opts: Inkling2ServeOpts, out: anytype) !void {
    if (comptime !build_options.enable_inkling2) {
        return rejectExcludedModel("inkling2", out);
    } else return runInkling2ServeOrLoopbackImpl(opts, out);
}

fn runInkling2ServeOrLoopbackImpl(opts: Inkling2ServeOpts, out: anytype) !void {
    const c = opts.common;
    try rejectMistral5OnlyServeOpts(false, c.mtp_steps_explicit, out);
    try rejectNonQwen4MoeServeOpts(c.moe_topk, c.moe_token_alpha_explicit, out);
    try rejectNonQwen4AdaptiveSkip(c.moe_adaptive_skip, out);
    var pack = Inkling2PackSizing{};
    var is_v7_pack: bool = false;
    const is_fitq2_dir: bool = if (c.pack_file_path) |pfp| inkling2_fitq2_loader.isFitq2Path(c.io, pfp) else false;
    if (is_fitq2_dir) {
        const sz = try inkling2_fitq2_loader.readPackSizing(c.allocator, c.io, c.pack_file_path.?, c.tp_world);
        pack = inkling2PackSizingFromFitq2(sz);
    } else if (c.pack_file_path) |pfp| {
        var stream = try hix2pack.Hix2PackStream.open(c.allocator, pfp, true, false);
        defer stream.deinit();
        is_v7_pack = inkling2_hi2_v7_pack.hasHi2V7Experts(&stream);
        pack.has_pack = true;
        pack.payload_bytes = stream.header.payload_bytes;
        pack.has_dspark = (stream.header.meta.flags & 2) != 0;
        pack.is_single_copy = (stream.header.meta.flags & hix2pack.PACK_FLAG_SINGLE_COPY_MOE) != 0;
        var v7_moe_by_rank: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        const w_v7_u64: u64 = @max(@as(u64, 1), @min(@as(u64, c.tp_world), abi.HIX2_TP_MAX_WORLD));
        for (stream.entries) |ent| {
            if (std.mem.startsWith(u8, ent.name, "vis.")) {
                pack.vis_bytes += ent.byte_len;
            } else if (std.mem.startsWith(u8, ent.name, "mtp.")) {
                pack.mtp_bytes += ent.byte_len;
            } else if (std.mem.eql(u8, ent.name, "embed_tokens.weight")) {
                pack.embed_bytes += ent.byte_len;
            } else if (std.mem.eql(u8, ent.name, "lm_head.weight")) {
                pack.lm_head_bytes += ent.byte_len;
            } else if (std.mem.endsWith(u8, ent.name, ".hi2blob")) {
                pack.hi2_bytes += ent.byte_len;
            } else if (is_v7_pack) {
                if (inkling2_hi2_v7_pack.parseV7MoeExpertIdx(ent.name)) |eid| {
                    // Keep V7 experts out of pack.hi2_bytes so legacy auto MoE offload never
                    // picks a plan rejected by UnsupportedHi2V7Offload; reserve the heaviest
                    // rank's owned bytes directly in replicated_other_bytes (resident-only).
                    v7_moe_by_rank[eid % w_v7_u64] += std.mem.alignForward(u64, ent.byte_len + 1024, 256);
                } else if (std.mem.endsWith(u8, ent.name, ".hi2v7blob")) {
                    const dec_opt = inkling2_hi2_v7_pack.denseHi2V7DecodedBytes(&stream, &ent) catch null;
                    accountInkling2V7NonMoeEntry(&pack, ent.name, ent.byte_len, ent.dtype, dec_opt);
                } else {
                    accountInkling2V7NonMoeEntry(&pack, ent.name, ent.byte_len, ent.dtype, null);
                }
            } else {
                const is_sharded_dense =
                    std.mem.endsWith(u8, ent.name, ".w_q") or
                    std.mem.endsWith(u8, ent.name, ".w_k") or
                    std.mem.endsWith(u8, ent.name, ".w_v") or
                    std.mem.endsWith(u8, ent.name, ".w_gate") or
                    std.mem.endsWith(u8, ent.name, ".w_rel") or
                    std.mem.endsWith(u8, ent.name, ".w_sink") or
                    std.mem.endsWith(u8, ent.name, ".w_o") or
                    std.mem.endsWith(u8, ent.name, ".w_dyn_k") or
                    std.mem.endsWith(u8, ent.name, ".w_dyn_v");
                const is_msg_dense =
                    std.mem.endsWith(u8, ent.name, "_msg_wd") or
                    std.mem.endsWith(u8, ent.name, "_msg_wf") or
                    std.mem.endsWith(u8, ent.name, "_msg_wg");
                if (is_sharded_dense or
                    std.mem.endsWith(u8, ent.name, ".q_scale") or
                    std.mem.endsWith(u8, ent.name, ".rel_scale") or
                    std.mem.endsWith(u8, ent.name, ".k_conv_w") or
                    std.mem.endsWith(u8, ent.name, ".v_conv_w"))
                {
                    pack.sharded_dense_bytes += ent.byte_len;
                } else {
                    pack.replicated_other_bytes += ent.byte_len;
                }
                if (is_sharded_dense or is_msg_dense) {
                    const rows: u64 = if (ent.ndim >= 2)
                        (if (ent.ndim == 3) ent.shape[0] * ent.shape[1] else ent.shape[0])
                    else
                        1;
                    const cols: u64 = if (ent.ndim >= 2) ent.shape[ent.ndim - 1] else 1;
                    const tot_i8 = std.mem.alignForward(u64, rows * cols, 64) + std.mem.alignForward(u64, rows * @sizeOf(f32), 64) + 128;
                    pack.dense_i8_bytes += if (is_sharded_dense) ((tot_i8 + c.tp_world - 1) / c.tp_world + 4096) else tot_i8;
                } else if (std.mem.endsWith(u8, ent.name, ".w_router")) {
                    pack.dense_i8_bytes += std.mem.alignForward(u64, ent.byte_len / 2, 64) + 64;
                }
            }
        }
        if (is_v7_pack) {
            pack.replicated_other_bytes += maxV7MoeBytesAcrossRanks(v7_moe_by_rank[0..@intCast(w_v7_u64)]);
        }
    }
    if (c.no_vision) {
        pack.payload_bytes -|= pack.vis_bytes;
    }
    const vis_cells_budget: ?usize = if (c.no_vision) 0 else null;
    const active_gpus = @min(@as(usize, c.topo.num_gpus), c.topo.gpus.len);
    var min_vram_bytes: u64 = if (active_gpus > 0) c.topo.gpus[0].vram_bytes else 0;
    for (c.topo.gpus[0..active_gpus]) |g| {
        if (g.vram_bytes > 0 and (min_vram_bytes == 0 or g.vram_bytes < min_vram_bytes)) {
            min_vram_bytes = g.vram_bytes;
        }
    }

    const ink_util = std.math.clamp(c.gpu_mem_util, 0.10, 0.98);
    const w64: u64 = @max(@as(u64, 1), c.tp_world);
    const min_runtime_and_kv: u64 = computeInkling2RuntimeHeadroom(c.active_model_cfg, opts.kv_cache_mode, c.tp_world, c.max_active_seqs, vis_cells_budget) + 256 * 1024 * 1024;
    const avail_budget: u64 = if (active_gpus > 0 and min_vram_bytes > 0)
        computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(@min(active_gpus, c.tp_world)), ink_util, min_runtime_and_kv)
    else
        @intFromFloat(@as(f64, @floatFromInt(32 * @as(u64, 1024 * 1024 * 1024))) * ink_util);
    if (c.ram_budget_mb > 0 and c.ram_budget_mb < c.tp_world) {
        try out.print("Error: --ram-budget-mb ({d}) must be >= TP world size ({d})\n", .{ c.ram_budget_mb, c.tp_world });
        return error.InvalidArgs;
    }
    validateInkling2SpeculatorMode(c.speculator_mode) catch {
        try out.print("Error: --speculator {s} is not yet supported on Inkling-2-Mini (use auto, dspark, or none)\n", .{@tagName(c.speculator_mode)});
        return error.UnsupportedSpeculator;
    };
    const effective_spec_mode = resolveInkling2ServeSpeculatorMode(c.speculator_mode, true);
    if (c.speculator_mode == .solospec) {
        const ss_dir = c.solospec_adapter_spec orelse {
            try out.print("Error: --speculator solospec requires --solospec-adapter <dir>\n", .{});
            return error.MissingSoloSpecAdapter;
        };
        const ink_ss = @import("../model/inkling2/solospec.zig");
        const ss_est = try ink_ss.estimateVramBytes(c.allocator, c.io, &c.active_model_cfg, ss_dir, c.tp_world, c.solospec_block);
        if (ss_est.metadata_loaded) {
            try out.print("Error: inkling2 SoloSpec GPU One-Pass kernel dispatch is not yet enabled (adapter validated & sized for MAX_BLOCK={d}, est={d} B)\n", .{ ink_ss.MAX_SOLOSPEC_BLOCK, ss_est.bytes });
        } else {
            try out.print("Error: inkling2 SoloSpec adapter metadata not found in '{s}' (fallback scratch sizing={d} B, MAX_BLOCK={d}; GPU One-Pass dispatch not yet enabled)\n", .{ ss_dir, ss_est.bytes, ink_ss.MAX_SOLOSPEC_BLOCK });
        }
        return error.UnsupportedSpeculator;
    }
    if (pack.has_dspark and c.speculator_mode == .dspark and effective_spec_mode == .none) {
        try out.print("[hix2-serve] DSpark speculative decode is disabled under strict zero-eager serve until verifier graph capture lands; falling back to --speculator none\n", .{});
    }
    const ink_steer_mod = @import("../model/inkling2/steer.zig");
    const ink_steer_vram: usize = if (c.steer_file) |sf|
        try glp_runtime.probeFileDeviceVramBytes(
            c.allocator,
            c.io,
            sf,
            ink_steer_mod.glpHookTable(),
            @import("../model/inkling2/config.zig").Inkling2Config.total_visits,
            c.steer_allow_hook_mismatch,
            c.steer_layers,
        )
    else
        0;
    const eff_avail_budget: u64 = avail_budget -| @as(u64, ink_steer_vram);
    const per_rank_ram_mb = perRankRamBudgetMb(c.ram_budget_mb, c.tp_world);
    const placement = resolveInkling2PlacementPlanWithBudget(
        pack,
        c.active_model_cfg,
        c.tp_world,
        min_vram_bytes,
        ink_util,
        eff_avail_budget,
        opts.kv_cache_mode,
        effective_spec_mode,
        c.max_active_seqs,
        c.max_seq_len_opt,
        c.no_vision,
        c.host_embed_opt,
        c.moe_offload_pct,
        per_rank_ram_mb,
    );
    const offload_plan = placement.offload;
    if (!offload_plan.can_fit) {
        try out.print(
            "Error: insufficient VRAM for Inkling2 (need >= {d} MiB/GPU, budget={d} MiB at util={d:.2}); reduce --max-active-seqs, try --host-embed / --kv-cache int8 / --no-vision, or increase --gpu-memory-utilization\n",
            .{ (placement.offloaded_per_rank +| min_runtime_and_kv +| (512 * 1024 * 1024)) / (1024 * 1024), avail_budget / (1024 * 1024), c.gpu_mem_util },
        );
        return error.OutOfMemory;
    }
    const ink_mc = c.active_model_cfg;
    const ink_ws_per_tok: u64 = computeInkling2WsPerTok(ink_mc, c.tp_world);
    const ink_offload_target_chunk: u32 = if (offload_plan.moe_offload_vram_mb > 0 and placement.extra_prefill_scratch_bytes > 256 * 1024 * 1024) 1024 else 768;
    const ink_extra_scratch: u64 = placement.extra_prefill_scratch_bytes;

    const sizing = if (ink_extra_scratch > 0) resolveServingSeqAndKvBlocks(.{
        .has_pack = pack.has_pack,
        .pack_payload_bytes = pack.payload_bytes,
        .pack_hi2_bytes = pack.hi2_bytes,
        .pack_dense_i8_bytes = pack.dense_i8_bytes,
        .pack_has_dspark = pack.has_dspark,
        .pack_is_single_copy = pack.is_single_copy,
        .tp_world = c.tp_world,
        .rank0_vram_bytes = min_vram_bytes,
        .gpu_mem_utilization = c.gpu_mem_util,
        .kv_mode = opts.kv_cache_mode,
        .speculator_mode = effective_spec_mode,
        .max_active_seqs = c.max_active_seqs,
        .vision_max_cells = vis_cells_budget,
        .explicit_max_seq_len = c.max_seq_len_opt,
        .moe_offload_vram_mb = offload_plan.moe_offload_vram_mb,
        .extra_prefill_scratch_bytes = ink_extra_scratch,
        .model_cfg = c.active_model_cfg,
        .weights_per_rank_override = if (offload_plan.moe_offload_vram_mb > 0) placement.offloaded_per_rank else placement.full_weights_per_rank,
        .dspark_max_reqs = placement.dspark_max_reqs,
        .avail_budget_override = eff_avail_budget,
    }) else placement.sizing;

    if (placement.auto_host_embed) {
        try out.print("[hix2-serve] auto-enabled --host-embed for Inkling2 on tight VRAM ({d} MiB freed/rank, moe_offload_vram_mb={d}, max_seq_len={d})\n", .{
            pack.embed_bytes / (1024 * 1024),
            offload_plan.moe_offload_vram_mb,
            sizing.max_seq_len,
        });
    }
    if (offload_plan.moe_offload_vram_mb > 0 and offload_plan.moe_offload_ram_mb > 0 and c.spill_dir == null and c.moe_ssd_cache == null and c.nvme_offload_dir == null) {
        const offloaded_experts = placement.full_weights_per_rank -| placement.offloaded_per_rank;
        const ink_min_slots = (expert_pager.MoeOffloadConfig{}).min_slots_per_layer;
        const non_inc = util_mod.env.isMoeNonInclusiveEnabled();
        const measured_cold = if (c.pack_file_path) |pfp| blk_ink_m: {
            if (is_fitq2_dir) {
                break :blk_ink_m try inkling2_fitq2_loader.computeColdRamNoSpillBytesFromFitq2(
                    c.allocator,
                    c.io,
                    pfp,
                    &c.active_model_cfg,
                    c.tp_world,
                    offload_plan.moe_offload_vram_mb,
                    ink_min_slots,
                    non_inc,
                );
            }
            var stream = try hix2pack.Hix2PackStream.open(c.allocator, pfp, true, false);
            defer stream.deinit();
            break :blk_ink_m try inkling2_expert_pager.Inkling2ExpertPager.computeColdRamNoSpillBytesFromStream(
                c.allocator,
                &stream,
                null,
                c.active_model_cfg.num_hidden_layers,
                c.active_model_cfg.n_routed_experts,
                c.active_model_cfg.intermediate_size,
                c.tp_world,
                offload_plan.moe_offload_vram_mb,
                ink_min_slots,
                non_inc,
            );
        } else null;
        const needed_ram = measured_cold orelse try requiredMoeOffloadRamBytesPlanned(
            c.allocator,
            offloaded_experts,
            offload_plan.moe_offload_vram_mb,
            null,
            c.active_model_cfg.num_hidden_layers,
            c.active_model_cfg.n_routed_experts,
            ink_min_slots,
            non_inc,
        );
        if (@as(u64, offload_plan.moe_offload_ram_mb) * 1024 * 1024 < needed_ram) {
            try out.print(
                "Error: MoE offload RAM share ({d} MiB/rank) is smaller than cold offloaded experts ({d} MiB/rank) and --spill-dir is unset; increase --ram-budget-mb or pass --spill-dir <dir>\n",
                .{ offload_plan.moe_offload_ram_mb, needed_ram / (1024 * 1024) },
            );
            return error.InvalidArgs;
        }
    }
    var spill = if (c.spill_dir != null and (offload_plan.kv_offload_ram_mb > 0 or offload_plan.moe_offload_vram_mb > 0))
        try resolveSpillPaths(c.allocator, c.io, c.spill_dir)
    else
        SpillPaths{ .allocator = c.allocator };
    defer spill.deinit();

    var opt_tok: ?tokenizer.BpeTokenizer = if (c.tokenizer_path) |tp| try tokenizer.BpeTokenizer.loadFromFile(c.allocator, tp) else null;
    defer if (opt_tok) |*t| t.deinit();
    const tok_ptr: ?*const tokenizer.BpeTokenizer = if (opt_tok) |*t| t else null;
    const resolved_image_tok_id: u32 = (if (tok_ptr) |t| t.image_token_id else null) orelse c.active_model_cfg.image_token_id orelse cfg.image_token_id;

    const ink_cu_count: u32 = if (active_gpus > 0 and c.topo.gpus[0].simd_count > 0)
        @max(@as(u32, 1), c.topo.gpus[0].simd_count / 2)
    else
        72;
    const ink_weights_active = placement.active_weights_per_rank;
    const ink_nkv_loc: u64 = @max(@as(u64, 1), @as(u64, ink_mc.num_key_value_heads) / w64);
    const ink_full_visits: u64 = @max(@as(u64, 1), @as(u64, ink_mc.fullAttnVisits()));
    const ink_kv_bytes: u64 = @as(u64, sizing.blocks_per_visit) * ink_full_visits *
        @as(u64, kv_conv_pager.bytesPerBlock(opts.kv_cache_mode, @intCast(ink_nkv_loc), ink_mc.head_dim, kv_conv_pager.BLOCK_SIZE));
    const ink_base_headroom = computeInkling2RuntimeHeadroom(ink_mc, opts.kv_cache_mode, c.tp_world, c.max_active_seqs, vis_cells_budget);
    const ink_use_offload_chunk = (offload_plan.moe_offload_vram_mb > 0 and ink_extra_scratch > 0);
    const ink_eff_headroom: u64 = if (ink_use_offload_chunk)
        ink_base_headroom -| INKLING2_BASELINE_PREFILL_WS_BYTES
    else
        ink_base_headroom -| (256 * 1024 * 1024);
    const ink_rem_vram: u64 = eff_avail_budget -| (ink_weights_active + ink_kv_bytes + ink_eff_headroom);
    const ink_inter_loc: u64 = @max(@as(u64, 1), @as(u64, ink_mc.intermediate_size) / w64);
    const ink_per_tok_scratch: u64 = @as(u64, ink_mc.hidden_size) * 16 +
        @as(u64, ink_mc.num_experts_per_tok) * (ink_inter_loc * 4 + @as(u64, ink_mc.hidden_size) * 4) +
        @as(u64, ink_mc.num_attention_heads) * @as(u64, ink_mc.head_dim) * 16;
    const ink_prefill_chunk: usize = selectInkling2RuntimePrefillChunk(
        ink_cu_count,
        c.tp_world,
        ink_rem_vram,
        ink_ws_per_tok,
        ink_per_tok_scratch,
        ink_use_offload_chunk,
        ink_offload_target_chunk,
    );

    const eng_cfg = continuous_batch.EngineConfig{
        .kv_mode = opts.kv_cache_mode,
        .dense_mode = .auto,
        .moe_prefill_act = opts.moe_prefill_act,
        .speculator_mode = effective_spec_mode,
        .vcn_mode = .auto,
        .enable_megakernel = (c.steer_file == null and c.topo.backend != .metal and !is_v7_pack),
        .enable_graphs = (c.topo.backend != .metal and !is_v7_pack),
        .enforce_zero_eager_decode = (c.topo.backend != .metal and !is_v7_pack),
        .max_active_seqs = c.max_active_seqs,
        .max_snapshots = if (avail_budget <= 12 * @as(u64, 1024 * 1024 * 1024)) 4 else continuous_batch.DEFAULT_MAX_SNAPSHOTS,
        .prefill_chunk = ink_prefill_chunk,
        .blocks_per_visit = sizing.blocks_per_visit,
        .max_seq_len = sizing.max_seq_len,
        .kv_offload_ram_mb = offload_plan.kv_offload_ram_mb,
        .kv_offload_disk_path = if (offload_plan.kv_offload_ram_mb > 0) spill.kv_path else null,
        .moe_offload_vram_mb = offload_plan.moe_offload_vram_mb,
        .moe_offload_ram_mb = offload_plan.moe_offload_ram_mb,
        .moe_offload_disk_path = if (offload_plan.moe_offload_vram_mb > 0) spill.moe_path else null,
        .moe_ssd_cache_dir = if (offload_plan.moe_offload_vram_mb > 0) try resolveEffectiveNvmeOffloadDir(c.io, c.moe_ssd_cache, c.nvme_offload_dir) else null,
        .moe_ssd_offload = if (c.moe_ssd_cache != null or c.nvme_offload_dir != null) true else null,
        .moe_lookahead = true,
        .host_embed = placement.host_embed,
        .dspark_max_reqs = placement.dspark_max_reqs,
        .no_vision = c.no_vision,
        .image_token_id = resolved_image_tok_id,
        .steer_file = c.steer_file,
        .steer_alpha = c.steer_alpha,
        .steer_layers = c.steer_layers,
        .steer_allow_hook_mismatch = c.steer_allow_hook_mismatch,
        .steer_vram_bytes = ink_steer_vram,
    };
    var eng = if (c.tp_world > 1)
        try continuous_batch.ContinuousBatchEngine.initTpWithConfig(
            c.allocator,
            c.io,
            c.device,
            c.q,
            c.hsaco_dir,
            c.topo,
            c.mem_kind,
            c.pack_file_path,
            null,
            eng_cfg,
            c.gpu_ids,
            opts.p3_k,
            opts.bk_s,
            opts.vk_s,
            opts.dk_s,
        )
    else if (c.pack_file_path) |pfp|
        try continuous_batch.ContinuousBatchEngine.initFromPackWithConfig(
            c.allocator,
            c.io,
            c.device,
            c.q,
            c.mem_kind,
            pfp,
            null,
            eng_cfg,
            opts.p3_k,
            opts.bk_s,
            opts.vk_s,
            opts.dk_s,
        )
    else
        try continuous_batch.ContinuousBatchEngine.initWithConfig(c.allocator, c.device, c.q, c.mem_kind, eng_cfg, opts.p3_k, opts.bk_s, opts.vk_s);
    defer eng.deinit();
    if (c.steer_file) |sf| {
        try eng.attachSteer(c.io, c.hsaco_dir, sf, c.steer_alpha, c.steer_layers, c.steer_allow_hook_mismatch, c.mem_kind);
    }
    attachVcnAuto(&eng, c, "Inkling2", out);

    try serveHttpWithModel(
        c,
        &eng,
        tok_ptr,
        resolved_image_tok_id,
        inkling2_engine_bench.runServerLoopbackSelfTest,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *continuous_batch.ContinuousBatchEngine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const integ = ebpf_monitor.checkHostIntegrity(null, false);
                const vm_t = ebpf_monitor.snapshotTelemetry(cmn.io, cmn.allocator);
                const active_spec: []const u8 = if (eng_ptr.enable_dspark and eng_ptr.dm != null) "dspark" else "none";
                const active_draft_vocab: usize = if (eng_ptr.dm) |*dm| (if (dm.hot_vocab_len > 0) dm.hot_vocab_len else eng_ptr.m.vocab_size) else 0;
                const active_dense: []const u8 = if (eng_ptr.dense_mode == abi.HIX2_DENSE_MODE_FP16) "fp16" else "w8a16";
                const active_moe_act: []const u8 = if (eng_ptr.m.moe_prefill_fp16) "a16" else "a8";
                const vcn_active = if (eng_ptr.vcn_ctx) |vc| vc.hasHardwareJpeg() else false;
                try w.print(
                    "[hix2-serve] model={s} tp={d} max_seq_len={d} kv_blocks={d} kv={s} dense={s} moe_act={s} max_seqs={d} chunk={d} host_embed={} moe_offload_vram_mb={d} megakernel={} mega_ctas={d} speculator={s} draft_vocab={d} vcn={} memlock_unlimited={} compact_unevictable={} evicted_ms={d}",
                    .{
                        cmn.served_model_name,
                        cmn.tp_world,
                        eng_ptr.m.pager.max_seq_len,
                        eng_ptr.m.pager.blocks_per_visit,
                        @tagName(eng_ptr.kv_mode),
                        active_dense,
                        active_moe_act,
                        cmn.max_active_seqs,
                        eng_ptr.prefill_chunk,
                        eng_ptr.m.host_embed,
                        if (eng_ptr.m.expert_pager) |*ep| ep.vram_budget_mb else @as(usize, 0),
                        eng_ptr.enable_megakernel,
                        eng_ptr.m.mega_ctas,
                        active_spec,
                        active_draft_vocab,
                        vcn_active,
                        integ.memlock_unlimited,
                        integ.compact_unevictable_allowed,
                        vm_t.evicted_ms,
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
                if (!integ.memlock_unlimited or integ.compact_unevictable_allowed != 0) {
                    try w.print("[WARN] host KFD memory integrity suboptimal (memlock_unlimited={} compact_unevictable={})\n", .{
                        integ.memlock_unlimited, integ.compact_unevictable_allowed,
                    });
                }
            }
        }.log,
        out,
    );
}

test "resolveServingSeqAndKvBlocks auto-fits model max to VRAM budget" {
    const no_pack = resolveServingSeqAndKvBlocks(.{ .has_pack = false });
    try std.testing.expectEqual(@as(usize, 4096), no_pack.max_seq_len);
    try std.testing.expectEqual(@as(usize, 512), no_pack.blocks_per_visit);

    const tp2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 2,
        .max_active_seqs = 2,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expectEqual(cfg.max_position_embeddings, tp2.max_seq_len);
    try std.testing.expect(tp2.blocks_per_visit >= cfg.max_position_embeddings / kv_conv_pager.BLOCK_SIZE);

    const tp2_b8 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 2,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp2_b8.max_seq_len >= 262_144 and tp2_b8.max_seq_len <= cfg.max_position_embeddings);

    const tp1 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp1.max_seq_len >= 65_536 and tp1.max_seq_len < cfg.max_position_embeddings);

    const tp1_solo = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
        .max_active_seqs = 1,
        .gpu_mem_utilization = 0.95,
    });
    try std.testing.expect(tp1_solo.max_seq_len >= 131_072 and tp1_solo.max_seq_len < cfg.max_position_embeddings);

    const exp = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .explicit_max_seq_len = 65536,
        .explicit_kv_blocks = 8192,
    });
    try std.testing.expectEqual(@as(usize, 65536), exp.max_seq_len);
    try std.testing.expectEqual(@as(usize, 8192), exp.blocks_per_visit);

    // Legacy dual-copy pack (~26 GB) strips duplicate _i8 weights on load (~9.2-9.9 GB reclaimed),
    // unlocking much larger KV capacity than an unstripped 26 GB layout.
    const tp1_legacy_with_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_hi2_bytes = 20_000_000_000,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    const tp1_unstripped_26g = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp1_legacy_with_hi2.blocks_per_visit > tp1_unstripped_26g.blocks_per_visit);
    try std.testing.expect(tp1_legacy_with_hi2.max_seq_len >= tp1_unstripped_26g.max_seq_len);

    // Pre-packed single-copy .hix2pack already stores ~15.5 GB instead of ~26 GB: must not double-subtract.
    const tp1_prepacked_no_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    const tp1_prepacked_with_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_hi2_bytes = 10_000_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expectEqual(tp1_prepacked_no_hi2.blocks_per_visit, tp1_prepacked_with_hi2.blocks_per_visit);

    const tp1_moe_offload = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_hi2_bytes = 10_000_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 16 * @as(u64, 1024 * 1024 * 1024),
        .moe_offload_vram_mb = 2048,
    });
    try std.testing.expect(tp1_moe_offload.max_seq_len >= 16_384);
}

test "parseIpv4Host validates dotted IPv4 addresses" {
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, try parseIpv4Host("0.0.0.0"));
    try std.testing.expectEqual([4]u8{ 127, 0, 0, 1 }, try parseIpv4Host("127.0.0.1"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("localhost"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("127.0.0"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("127.0.0.1.2"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("256.0.0.1"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host(""));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("127..0.1"));
}

test "Qwen4ServeOpts defaults kv_cache_mode to fp16 and resolveAutoOffload adapts to VRAM" {
    const o = Qwen4ServeOpts{
        .common = .{
            .allocator = std.testing.allocator,
            .io = undefined,
            .device = undefined,
            .q = undefined,
            .hsaco_dir = "",
            .topo = undefined,
            .mem_kind = .host_vram_bar,
            .pack_file_path = null,
            .tokenizer_path = null,
            .served_model_name = "qwen4",
            .active_model_cfg = .{},
            .default_eos_id = null,
            .tp_world = 1,
            .gpu_mem_util = 0.9,
            .max_seq_len_opt = null,
            .max_active_seqs = 1,
            .serve_host = "127.0.0.1",
            .serve_port = 0,
            .run_test_server = false,
            .run_serve = false,
        },
        .sig = undefined,
    };
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, o.kv_cache_mode);
    try std.testing.expect(!o.auto_kv_mode);

    // Auto KV selection picks int8_per32 under tight VRAM / streaming / multi-slot pressure,
    // and fp16 when context + requested concurrency + snapshots all fit cleanly.
    const mc_q4 = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .full_attn_layer_mask = 0x88_8888_8888,
        .ple_layer_id = 2,
        .ple_embed_dim = 2048,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .hc_count = 4,
        .hc_lowrank = 256,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .vocab_size = 248320,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 1_048_576,
    };
    const w_q4_base: u64 = 19_488_564_096;
    const giB_q4: u64 = 1024 * 1024 * 1024;
    const avail_q4_24: u64 = @intFromFloat(@as(f64, @floatFromInt(24 * giB_q4)) * 0.90);
    const avail_q4_32: u64 = @intFromFloat(@as(f64, @floatFromInt(32 * giB_q4)) * 0.90);
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_24, 768, 8, null, 0, 1, true, 0, 0, 0));
    // On 32 GiB with user_max_active_seqs=8, the shared KV pool fits fp16 cleanly across all 8 slots.
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_32, 768, 8, null, 0, 1, true, 0, 0, 0));
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_32, 768, 2, 8192, 16384, 1, true, 0, 0, 0));
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_32, 256, 2, 8192, 0, 1, true, 0, 0, 0));

    const giB: u64 = 1024 * 1024 * 1024;
    // Fits resident in VRAM -> moe offload disabled, full ram budget assigned to KV
    const res = resolveAutoOffload(28 * giB, 16 * giB, 4 * giB, 2 * giB, 2048);
    try std.testing.expect(res.can_fit);
    try std.testing.expectEqual(@as(usize, 0), res.moe_offload_vram_mb);
    try std.testing.expectEqual(@as(usize, 2048), res.kv_offload_ram_mb);

    // Exceeds VRAM when resident -> auto-enables MoE offload and splits RAM budget 75/25
    const off = resolveAutoOffload(14 * giB, 18 * giB, 4 * giB, 2 * giB, 4096);
    try std.testing.expect(off.can_fit);
    try std.testing.expect(off.moe_offload_vram_mb >= 512);
    try std.testing.expectEqual(@as(usize, 3072), off.moe_offload_ram_mb);
    try std.testing.expectEqual(@as(usize, 1024), off.kv_offload_ram_mb);

    // Tiny positive RAM budget (1 MiB) must clamp moe_offload_ram_mb >= 1 (never 0 = unlimited)
    const tiny_off = resolveAutoOffload(14 * giB, 18 * giB, 4 * giB, 2 * giB, 1);
    try std.testing.expect(tiny_off.can_fit);
    try std.testing.expectEqual(@as(usize, 1), tiny_off.moe_offload_ram_mb);
    try std.testing.expectEqual(@as(usize, 0), tiny_off.kv_offload_ram_mb);

    // Insufficient even with MoE offloaded -> cannot fit
    const oom = resolveAutoOffload(5 * giB, 18 * giB, 4 * giB, 2 * giB, 0);
    try std.testing.expect(!oom.can_fit);

    // Explicit --moe-offload-pct conversion and headroom sizing
    try std.testing.expectEqual(@as(usize, 0), computeQwen4MoeOffloadBudget(&mc_q4, 18 * giB, 3 * giB, 0, 0));
    const mb20 = computeQwen4MoeOffloadBudget(&mc_q4, 18 * giB, 3 * giB, 20, 0);
    try std.testing.expectEqual(@as(usize, 12288), mb20);
    const mb40 = computeQwen4MoeOffloadBudget(&mc_q4, 18 * giB, 3 * giB, 40, 0);
    try std.testing.expectEqual(@as(usize, 9216), mb40);
    const mb100_measured = computeQwen4MoeOffloadBudget(&mc_q4, 18 * giB, 3 * giB, 100, 900 * 1024 * 1024 + 512);
    try std.testing.expectEqual(@as(usize, 901), mb100_measured);
    const exp20 = resolveExplicitMoeOffload(22 * giB, 18 * giB, 3 * giB, 2 * giB, 4096, mb20);
    try std.testing.expect(exp20.can_fit);
    try std.testing.expectEqual(mb20, exp20.moe_offload_vram_mb);

    // Non-inclusive offload subtracts planned whole-slot VRAM resident MoE capacity
    // from required host RAM without spill (fractional page remainders are excluded).
    const miB: u64 = 1024 * 1024;
    try std.testing.expectEqual(@as(u64, 48 * giB), requiredMoeOffloadRamBytes(48 * giB, 16 * 1024, false));
    try std.testing.expectEqual(@as(u64, 32 * giB), requiredMoeOffloadRamBytes(48 * giB, 16 * 1024, true));
    try std.testing.expectEqual(@as(u64, 0), requiredMoeOffloadRamBytes(12 * giB, 16 * 1024, true));

    // 40 layers * 64 experts = 2560 experts * 20 MiB = 51200 MiB offloaded.
    // A 16390 MiB pool fits 819 whole slots (16380 MiB); the 10 MiB remainder must NOT be subtracted.
    const off_51200m: u64 = 40 * 64 * 20 * miB;
    try std.testing.expectEqual(off_51200m, try requiredMoeOffloadRamBytesPlanned(std.testing.allocator, off_51200m, 16390, null, 40, 64, 1, false));
    try std.testing.expectEqual(@as(u64, (51200 - 16380) * miB), try requiredMoeOffloadRamBytesPlanned(std.testing.allocator, off_51200m, 16390, null, 40, 64, 1, true));
    // Sub-page VRAM pool (< 20 MiB) stores 0 whole slots -> full offloaded weight required in RAM.
    try std.testing.expectEqual(off_51200m, try requiredMoeOffloadRamBytesPlanned(std.testing.allocator, off_51200m, 10, null, 40, 64, 1, true));
    // Full capacity fits -> 0 cold RAM required.
    try std.testing.expectEqual(@as(u64, 0), try requiredMoeOffloadRamBytesPlanned(std.testing.allocator, off_51200m, 60000, null, 40, 64, 1, true));

    // Uneven per-layer page_bytes: mean is 20 MiB (9 slots = 180 MiB -> 460 MiB cold under naive mean),
    // but planStagedLayout trims oversized slots within the 180 MiB budget (170 MiB resident -> 470 MiB cold).
    const uneven_pbs = [_]usize{
        @as(usize, 10 * miB),
        @as(usize, 10 * miB),
        @as(usize, 30 * miB),
        @as(usize, 30 * miB),
    };
    const off_uneven: u64 = 640 * miB;
    try std.testing.expectEqual(off_uneven, try requiredMoeOffloadRamBytesPlanned(std.testing.allocator, off_uneven, 180, &uneven_pbs, 4, 8, 1, false));
    try std.testing.expectEqual(@as(u64, 470 * miB), try requiredMoeOffloadRamBytesPlanned(std.testing.allocator, off_uneven, 180, &uneven_pbs, 4, 8, 1, true));

    // Inkling2 runtime config defaults min_slots_per_layer to MoeOffloadConfig{}.min_slots_per_layer (8);
    // verify the spill guard matches that 8-slot runtime floor rather than 1.
    const ink_min_slots = (expert_pager.MoeOffloadConfig{}).min_slots_per_layer;
    try std.testing.expectEqual(@as(usize, 8), ink_min_slots);
    const ink_pbs = [_]usize{ @as(usize, 2 * miB), @as(usize, 2 * miB) };
    try std.testing.expectEqual(
        @as(u64, 32 * miB),
        try requiredMoeOffloadRamBytesPlanned(std.testing.allocator, 64 * miB, 16, &ink_pbs, 2, 16, ink_min_slots, true),
    );

    // Expanding --moe-topk scales minimum offload pool budget for allocMoeTopk()
    var mc_exp = mc_q4;
    mc_exp.moe_topk_override = 16;
    const mb100_base = computeQwen4MoeOffloadBudget(&mc_q4, 18 * giB, 3 * giB, 100, 0);
    const mb100_exp = computeQwen4MoeOffloadBudget(&mc_exp, 18 * giB, 3 * giB, 100, 0);
    try std.testing.expect(mb100_exp > mb100_base);

    var pinfo = qwen4_runner.weights.PackVramInfo{
        .mc = mc_q4,
        .full_weights_bytes = 18 * giB,
        .offloaded_weights_bytes = 3 * giB,
        .min_moe_pool_bytes = 8 * 100 * 1024 * 1024,
        .min_moe_pool_per_slot_bytes = 100 * 1024 * 1024,
        .has_mtp = false,
    };
    try std.testing.expectEqual(@as(u64, 800 * 1024 * 1024), pinfo.minMoePoolBytes());
    pinfo.mc.moe_topk_override = 16;
    try std.testing.expectEqual(@as(u64, 1600 * 1024 * 1024), pinfo.minMoePoolBytes());
}

test "serve review fixes: perRankRamBudgetMb, runtime headroom SWA scaling, legacy offloaded weight, private spill dir" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(@as(usize, 0), perRankRamBudgetMb(0, 2));
    try std.testing.expectEqual(@as(usize, 4096), perRankRamBudgetMb(4096, 1));
    try std.testing.expectEqual(@as(usize, 2048), perRankRamBudgetMb(4096, 2));
    try std.testing.expectEqual(@as(usize, 1024), perRankRamBudgetMb(4096, 4));

    const hr_8 = computeInkling2RuntimeHeadroom(.{}, .int8_per32, 1, 8, null);
    const hr_64 = computeInkling2RuntimeHeadroom(.{}, .int8_per32, 1, 64, null);
    try std.testing.expect(hr_64 > hr_8);

    // Legacy dual-copy pack offloaded weight must not deduct saved_hi2 twice
    const payload: u64 = 26_000_000_000;
    const hi2_bytes: u64 = 20_000_000_000;
    const offloaded_once = payload -| hi2_bytes; // 6 GB (not ~ -3.2 GB from double deduction)
    try std.testing.expectEqual(@as(u64, 6_000_000_000), offloaded_once);

    const parent_tmp = try util_mod.common.createPrivateTmpDir(allocator, "/tmp/hix2_spill_parent_ut");
    defer {
        if (allocator.allocSentinel(u8, parent_tmp.len, 0)) |dz| {
            @memcpy(dz, parent_tmp);
            util_mod.common.rmdirZ(dz.ptr);
            allocator.free(dz);
        } else |_| {}
        allocator.free(parent_tmp);
    }
    try std.testing.expectError(error.InvalidArgs, resolveSpillPaths(allocator, io, ""));
    var sp = try resolveSpillPaths(allocator, io, parent_tmp);
    try std.testing.expect(sp.instance_dir != null);
    try std.testing.expect(std.mem.endsWith(u8, sp.kv_path.?, "/kv_spill.bin"));
    try std.testing.expect(std.mem.endsWith(u8, sp.moe_path.?, "/moe_spill.bin"));
    sp.deinit();
}

test "resolveQwen4AutoMaxSeq and computeQwen4VramSnapshots fit 24GiB and 32GiB GPUs cleanly" {
    const mc = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .full_attn_layer_mask = 0x88_8888_8888,
        .ple_layer_id = 2,
        .ple_embed_dim = 2048,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .hc_count = 4,
        .hc_lowrank = 256,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .vocab_size = 248320,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 1_048_576,
    };
    const w_base: u64 = 19_488_564_096;
    const giB: u64 = 1024 * 1024 * 1024;

    const avail_24_090: u64 = @intFromFloat(@as(f64, @floatFromInt(24 * giB)) * 0.90);
    const avail_24_095: u64 = @intFromFloat(@as(f64, @floatFromInt(24 * giB)) * 0.95);
    const avail_32_090: u64 = @intFromFloat(@as(f64, @floatFromInt(32 * giB)) * 0.90);

    const seq_24_mtp_090 = resolveQwen4AutoMaxSeq(&mc, w_base, avail_24_090, 768, 8, .int8_per32, 1, true, 0, 0, 0);
    const seq_24_mtp_095 = resolveQwen4AutoMaxSeq(&mc, w_base, avail_24_095, 768, 1, .int8_per32, 1, true, 0, 0, 0);
    const seq_24_none_095 = resolveQwen4AutoMaxSeq(&mc, w_base, avail_24_095, 768, 1, .int8_per32, 1, false, 0, 0, 0);
    try std.testing.expect(seq_24_mtp_090 >= 112 * 1024);
    try std.testing.expect(seq_24_mtp_095 >= 192 * 1024);
    try std.testing.expect(seq_24_none_095 >= 328 * 1024);

    // 32 GiB preserves 128K multi-slot by default on TP=1, or scales > 650K when --max-active-seqs 1
    const seq_32_multi = resolveQwen4AutoMaxSeq(&mc, w_base, avail_32_090, 768, 8, .int8_per32, 1, true, 0, 0, 0);
    const seq_32_single = resolveQwen4AutoMaxSeq(&mc, w_base, avail_32_090, 768, 1, .int8_per32, 1, true, 0, 0, 0);
    try std.testing.expectEqual(@as(u32, 131_072), seq_32_multi);
    try std.testing.expect(seq_32_single >= 650 * 1024);

    // TP=4 Flash-Next (48L, H=2560, h_kv=2, D=256, int8_per32, ~30 GiB avail) auto-selects 262,144 via pooled KV
    const mc_fn = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .hidden_size = 2560,
        .num_hidden_layers = 48,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .full_attn_layer_mask = 0x8888_8888_8888,
        .ple_layer_id = 2,
        .ple_embed_dim = 2560,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 48,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .hc_count = 4,
        .hc_lowrank = 320,
        .n_routed_experts = 512,
        .num_experts_per_tok = 10,
        .intermediate_size = 640,
        .shared_expert_intermediate_size = 640,
        .vocab_size = 248320,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 262_144,
    };
    const w_fn_tp4_rank: u64 = 18_700_000_000;
    const avail_fn_32_092: u64 = @intFromFloat(@as(f64, @floatFromInt(30 * giB)) * 0.98);
    const seq_fn_tp4 = resolveQwen4AutoMaxSeq(&mc_fn, w_fn_tp4_rank, avail_fn_32_092, 2048, 8, .int8_per32, 4, true, 0, 0, 0);
    try std.testing.expectEqual(@as(u32, 262_144), seq_fn_tp4);

    // With QSA RAM offloading (--kv-resident 16384 --kv-host-tokens 1048576), 8 concurrent slots @ 262k fit easily on 32 GiB VRAM.
    const est_fn_262k = try qwen4_runner.weights.estimateServingVramFromConfig(&mc_fn, w_fn_tp4_rank, 262_144, 4096, .int8_per32, 4, true);
    const avail_fn_state_32_090 = avail_32_090 -| (est_fn_262k.weights_bytes +| est_fn_262k.scratch_bytes);
    const slots_fn_stream = computeQwen4MaxSlots(&mc_fn, est_fn_262k.per_slot_bytes, avail_fn_state_32_090, 262_144, .int8_per32, 4, true, 16384, 1_048_576, 8);
    try std.testing.expectEqual(@as(usize, 8), slots_fn_stream);

    // Reserving 1 VRAM prefix snapshot slot keeps vram_snaps >= 1 on 24 GiB tight budgets.
    const est_24_mtp = try qwen4_runner.weights.estimateServingVramFromConfig(&mc, w_base, seq_24_mtp_095, 768, .int8_per32, 1, true);
    const used_24_mtp = est_24_mtp.weights_bytes +| est_24_mtp.per_slot_bytes +| est_24_mtp.scratch_bytes;
    try std.testing.expect(computeQwen4VramSnapshots(avail_24_095, used_24_mtp, est_24_mtp.snapshot_slot_bytes, 16) >= 1);

    const est_24_none = try qwen4_runner.weights.estimateServingVramFromConfig(&mc, w_base, seq_24_none_095, 768, .int8_per32, 1, false);
    const used_24_none = est_24_none.weights_bytes +| est_24_none.per_slot_bytes +| est_24_none.scratch_bytes;
    try std.testing.expect(computeQwen4VramSnapshots(avail_24_095, used_24_none, est_24_none.snapshot_slot_bytes, 16) >= 1);

    // Snapshot count is 0 when tight and scales up to cap with spare VRAM
    try std.testing.expectEqual(@as(usize, 0), computeQwen4VramSnapshots(avail_24_095, avail_24_095 - 1024, 100 * 1024 * 1024, 16));
    try std.testing.expectEqual(@as(usize, 3), computeQwen4VramSnapshots(avail_24_095, avail_24_095 - 350 * 1024 * 1024, 100 * 1024 * 1024, 16));
    try std.testing.expectEqual(@as(usize, 16), computeQwen4VramSnapshots(avail_32_090, avail_32_090 - 4 * giB, 100 * 1024 * 1024, 16));

    // Tight VRAM near gpu_mem_util cap: GLP steer_vram reservation shifts auto-KV and auto-max-seq cleanly
    const glp_vram = glp_runtime.estimateMaxDeviceVramBytes(mc.num_hidden_layers, mc.hidden_size, mc.hc_count);
    const est_fp16_8k = try qwen4_runner.weights.estimateServingVramFromConfig(&mc, w_base, 8192, 256, .fp16, 1, false);
    const tight_fp16_avail = est_fp16_8k.weights_bytes + est_fp16_8k.scratch_bytes + est_fp16_8k.per_slot_bytes * 2 + 128 * 1024 * 1024;
    try std.testing.expectEqual(
        kv_conv_pager.KvCacheMode.fp16,
        resolveQwen4AutoKvMode(&mc, w_base, tight_fp16_avail, 256, 2, 8192, 0, 1, false, 0, 0, 0),
    );
    try std.testing.expectEqual(
        kv_conv_pager.KvCacheMode.int8_per32,
        resolveQwen4AutoKvMode(&mc, w_base, tight_fp16_avail, 256, 2, 8192, 0, 1, false, 0, 0, glp_vram),
    );
    const auto_avail = est_fp16_8k.weights_bytes + est_fp16_8k.scratch_bytes + est_fp16_8k.per_slot_bytes * 4;
    const seq_no_glp = resolveQwen4AutoMaxSeq(&mc, w_base, auto_avail, 256, 2, .int8_per32, 1, false, 0, 0, 0);
    const seq_with_glp = resolveQwen4AutoMaxSeq(&mc, w_base, auto_avail, 256, 2, .int8_per32, 1, false, 0, 0, glp_vram);
    try std.testing.expect(seq_with_glp < seq_no_glp);
}

/// Mirrors `Qwen4Weights.initFromPackShardedEx` precedence for `HIX2_QWEN4_HC_SHARD`.
pub fn parseQwen4HcShardOverride(raw_slice: ?[]const u8) ?bool {
    const s = raw_slice orelse return null;
    return !std.mem.eql(u8, s, "0");
}

fn qwen4HcShardOverride() ?bool {
    const raw = std.c.getenv("HIX2_QWEN4_HC_SHARD") orelse return null;
    return parseQwen4HcShardOverride(std.mem.sliceTo(raw, 0));
}

pub const Qwen4PlacementInput = struct {
    avail_vram: u64,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    embed_bytes: u64,
    hc_shard_savings_bytes: u64,
    fixed_overflow_state: u64,
    min_probe_scratch: u64,
    target_scratch: u64,
    base_scratch: u64,
    per_tok_scratch: u64,
    target_chunk: u32,
    cu_count: u32,
    tp_world: u32,
    host_embed_opt: ?bool = null,
    hc_shard_opt: ?bool = null,
    explicit_moe_mb: ?usize = null,
    allow_offload_host_embed: bool = false,
};

pub const Qwen4PlacementPlan = struct {
    host_embed: bool,
    hc_sharded_opt: ?bool,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    fixed_overhead_bytes: u64,
};

pub fn resolveQwen4PlacementPlan(in: Qwen4PlacementInput) Qwen4PlacementPlan {
    const full_sc = @max(in.min_probe_scratch, in.target_scratch);
    const FitCheck = struct {
        fn check(ctx: Qwen4PlacementInput, w_bytes: u64, full_scratch: u64) struct { fits: bool, fit_chunk: u32, scratch: u64 } {
            if (w_bytes +| ctx.fixed_overflow_state +| full_scratch <= ctx.avail_vram) {
                return .{ .fits = true, .fit_chunk = ctx.target_chunk, .scratch = full_scratch };
            }
            if (ctx.explicit_moe_mb == null or ctx.explicit_moe_mb == @as(?usize, 0)) {
                const rem = ctx.avail_vram -| (w_bytes +| ctx.fixed_overflow_state);
                if (rem > ctx.min_probe_scratch) {
                    const fit_c = selectQwen4PrefillChunk(
                        ctx.cu_count,
                        ctx.tp_world,
                        rem,
                        ctx.base_scratch,
                        ctx.per_tok_scratch,
                    );
                    const min_res_c = @min(fit_c, ctx.target_chunk);
                    const fit_sc = @max(ctx.min_probe_scratch, ctx.base_scratch + @as(u64, min_res_c) * ctx.per_tok_scratch);
                    if (fit_c >= 512 and w_bytes +| ctx.fixed_overflow_state +| fit_sc <= ctx.avail_vram) {
                        return .{ .fits = true, .fit_chunk = min_res_c, .scratch = fit_sc };
                    }
                }
            }
            return .{ .fits = false, .fit_chunk = 0, .scratch = full_scratch };
        }
    };

    const forced_hc_savings: u64 = if (in.hc_shard_opt == @as(?bool, true)) in.hc_shard_savings_bytes else 0;
    const base_full_w = in.full_weights_bytes -| forced_hc_savings;
    const base_off_w = in.offloaded_weights_bytes -| forced_hc_savings;

    const host_embed: bool = if (in.host_embed_opt) |exp|
        exp
    else if (in.embed_bytes == 0)
        false
    else if (base_full_w +| in.fixed_overflow_state +| full_sc <= in.avail_vram)
        false
    else blk: {
        if (in.explicit_moe_mb == null) {
            const base_fit = FitCheck.check(in, base_full_w, full_sc);
            const host_fit = FitCheck.check(in, base_full_w -| in.embed_bytes, full_sc);
            const host_hc_fit = in.hc_shard_opt == null and in.hc_shard_savings_bytes > 0 and
                FitCheck.check(in, (base_full_w -| in.embed_bytes) -| in.hc_shard_savings_bytes, full_sc).fits;
            if (!base_fit.fits and (host_fit.fits or host_hc_fit)) break :blk true;
            if (host_fit.fits and host_fit.fit_chunk > base_fit.fit_chunk) break :blk true;
        }
        const min_ovh = in.fixed_overflow_state +| in.min_probe_scratch;
        if (base_off_w +| min_ovh > in.avail_vram and
            (base_off_w -| in.embed_bytes) +| min_ovh <= in.avail_vram)
        {
            break :blk true;
        }
        if (in.allow_offload_host_embed and
            (in.explicit_moe_mb == null or in.explicit_moe_mb.? > 0) and
            in.offloaded_weights_bytes < in.full_weights_bytes and
            (base_off_w -| in.embed_bytes) +| min_ovh <= in.avail_vram)
        {
            break :blk true;
        }
        break :blk false;
    };

    const full_after_emb = if (host_embed) base_full_w -| in.embed_bytes else base_full_w;
    const off_after_emb = if (host_embed) base_off_w -| in.embed_bytes else base_off_w;
    const hc_sharded_opt: ?bool = if (in.hc_shard_opt) |forced|
        forced
    else if (in.explicit_moe_mb == null and
        in.hc_shard_savings_bytes > 0 and
        !FitCheck.check(in, full_after_emb, full_sc).fits and
        (FitCheck.check(in, full_after_emb -| in.hc_shard_savings_bytes, full_sc).fits or
            (in.tp_world == 2 and in.offloaded_weights_bytes < in.full_weights_bytes)))
        true
    else
        null;

    const auto_hc_savings: u64 = if (in.hc_shard_opt == null and hc_sharded_opt == @as(?bool, true)) in.hc_shard_savings_bytes else 0;
    const final_full_w = full_after_emb -| auto_hc_savings;
    const final_off_w = off_after_emb -| auto_hc_savings;
    const res = FitCheck.check(in, final_full_w, full_sc);
    return .{
        .host_embed = host_embed,
        .hc_sharded_opt = hc_sharded_opt,
        .full_weights_bytes = final_full_w,
        .offloaded_weights_bytes = final_off_w,
        .fixed_overhead_bytes = res.scratch +| in.fixed_overflow_state,
    };
}

pub fn resolveQwen4PlanningChunk(
    target_chunk: u32,
    rdna3_tp1_1536_eligible: bool,
    cu_count: u32,
    tp_world: u32,
    avail_vram: u64,
    is_offload: bool,
) u32 {
    if (!rdna3_tp1_1536_eligible) return target_chunk;
    const min_vram_1536: u64 = 16 * @as(u64, 1024 * 1024 * 1024);
    if (!is_offload and avail_vram >= min_vram_1536) return target_chunk;
    return selectQwen4PrefillChunk(cu_count, tp_world, 0, 0, 0);
}

pub fn resolveQwen4ArchChunkCap(
    has_wmma_i8: bool,
    rdna1_tp2_offload_2k: bool,
    tp_world: u32,
    avail_vram: u64,
    avail_scratch_vram: u64,
    scratch_base_bytes: u64,
    scratch_bytes_per_tok: u64,
    moe_offload_vram_mb: usize,
    chunk_env: u32,
) u32 {
    if (chunk_env > 0) return chunk_env;
    if (rdna1_tp2_offload_2k) return 2048;
    const min_vram_1536: u64 = 16 * @as(u64, 1024 * 1024 * 1024);
    const need_1536: u64 = scratch_base_bytes +| @as(u64, 1536) * scratch_bytes_per_tok;
    if (has_wmma_i8 and tp_world == 1 and moe_offload_vram_mb == 0 and
        avail_vram >= min_vram_1536 and avail_scratch_vram >= need_1536)
    {
        return 1536;
    }
    return 0;
}

pub fn selectQwen4RuntimePrefillChunk(
    cu_count: u32,
    tp_world: u32,
    avail_vram: u64,
    avail_scratch_vram: u64,
    scratch_base_bytes: u64,
    scratch_bytes_per_tok: u64,
    moe_offload_vram_mb: usize,
    chunk_env: u32,
) u32 {
    if (chunk_env > 0) {
        return chunk_policy.selectPrefillChunk(.{
            .cu_count = cu_count,
            .tp_world = tp_world,
            .avail_scratch_vram = avail_scratch_vram,
            .scratch_base_bytes = scratch_base_bytes,
            .scratch_bytes_per_tok = scratch_bytes_per_tok,
            .max_chunk_cap = chunk_env,
            .cu_tok_mult = 128,
        });
    }
    if (moe_offload_vram_mb > 0 and tp_world < 4) {
        const offload_cap: u32 = if (avail_vram >= 14 * @as(u64, 1024 * 1024 * 1024)) 2048 else 1024;
        return chunk_policy.selectOffloadPrefillChunk(.{
            .cu_count = cu_count,
            .tp_world = tp_world,
            .avail_scratch_vram = avail_scratch_vram,
            .scratch_base_bytes = scratch_base_bytes,
            .scratch_bytes_per_tok = scratch_bytes_per_tok,
            .max_chunk_cap = 768,
            .cu_tok_mult = 11,
        }, true, offload_cap, 29);
    }
    return selectQwen4PrefillChunk(
        cu_count,
        tp_world,
        avail_scratch_vram,
        scratch_base_bytes,
        scratch_bytes_per_tok,
    );
}

pub fn selectQwen4PrefillChunk(
    cu_count: u32,
    tp_world: u32,
    avail_scratch_vram: u64,
    scratch_base_bytes: u64,
    scratch_bytes_per_tok: u64,
) u32 {
    const tp = @max(@as(u32, 1), tp_world);
    const cap: u32 = if (tp >= 4) 4096 else @min(@as(u32, 1024), 768 +| (tp - 1) * 128);
    const mult: u32 = if (tp >= 4) 57 else @min(@as(u32, 16), 11 +| (tp - 1) * 2);
    return chunk_policy.selectPrefillChunk(.{
        .cu_count = cu_count,
        .tp_world = tp_world,
        .avail_scratch_vram = avail_scratch_vram,
        .scratch_base_bytes = scratch_base_bytes,
        .scratch_bytes_per_tok = scratch_bytes_per_tok,
        .max_chunk_cap = cap,
        .cu_tok_mult = mult,
    });
}

test "selectQwen4PrefillChunk scales TP=4 cap cleanly while keeping TP=1 at 768" {
    const c_tp1 = selectQwen4PrefillChunk(72, 1, 0, 0, 0);
    const c_tp4 = selectQwen4PrefillChunk(72, 4, 0, 0, 0);
    try std.testing.expectEqual(@as(u32, 768), c_tp1);
    try std.testing.expectEqual(@as(u32, 4096), c_tp4);

    // Bounded scratch VRAM shrinks chunk safely below cap
    const c_tight = selectQwen4PrefillChunk(72, 4, 512 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024);
    try std.testing.expect(c_tight <= 512);

    // Offload-aware runtime prefill chunk scales TP=1/2 across 1024 (tight/8GiB) and 2048 (>=14GiB)
    const giB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(u32, 768), selectQwen4RuntimePrefillChunk(96, 1, 22 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 0, 0));
    try std.testing.expectEqual(@as(u32, 2048), selectQwen4RuntimePrefillChunk(96, 1, 22 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 7749, 0));
    try std.testing.expectEqual(@as(u32, 1024), selectQwen4RuntimePrefillChunk(36, 2, 7 * giB, 1 * giB, 64 * 1024 * 1024, 480 * 1024, 3071, 0));
    try std.testing.expectEqual(@as(u32, 1024), selectQwen4RuntimePrefillChunk(96, 1, 22 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 7749, 1024));

    // RDNA3 (has_wmma_i8) TP=1 resident on >=16 GiB with scratch headroom unlocks chunk=1536.
    try std.testing.expectEqual(@as(u32, 1536), resolveQwen4ArchChunkCap(true, false, 1, 22 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 0, 0));
    try std.testing.expectEqual(@as(u32, 0), resolveQwen4ArchChunkCap(false, false, 1, 22 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 0, 0));
    try std.testing.expectEqual(@as(u32, 0), resolveQwen4ArchChunkCap(true, false, 2, 22 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 0, 0));
    try std.testing.expectEqual(@as(u32, 0), resolveQwen4ArchChunkCap(true, false, 1, 12 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 0, 0));
    try std.testing.expectEqual(@as(u32, 0), resolveQwen4ArchChunkCap(true, false, 1, 22 * giB, 512 * 1024 * 1024, 64 * 1024 * 1024, 480 * 1024, 0, 0));
    try std.testing.expectEqual(@as(u32, 1024), resolveQwen4ArchChunkCap(true, false, 1, 22 * giB, 2 * giB, 64 * 1024 * 1024, 480 * 1024, 0, 1024));
    try std.testing.expectEqual(@as(u32, 2048), resolveQwen4ArchChunkCap(false, true, 2, 12 * giB, 1 * giB, 64 * 1024 * 1024, 480 * 1024, 1024, 0));

    // Planning chunk falls back to 768 when runtime eligibility (<16 GiB or MoE offload) fails.
    try std.testing.expectEqual(@as(u32, 1536), resolveQwen4PlanningChunk(1536, true, 96, 1, 22 * giB, false));
    try std.testing.expectEqual(@as(u32, 768), resolveQwen4PlanningChunk(1536, true, 96, 1, 15 * giB, false));
    try std.testing.expectEqual(@as(u32, 768), resolveQwen4PlanningChunk(1536, true, 96, 1, 22 * giB, true));
    try std.testing.expectEqual(@as(u32, 768), resolveQwen4PlanningChunk(768, false, 96, 1, 22 * giB, false));
}

test "resolveQwen4PlacementPlan auto-enables host_embed and hc_sharded on tight 8GiB TP=4 to unlock 100% MoE residency" {
    const miB: u64 = 1024 * 1024;
    const avail_8g = 7372 * miB;
    const base_sc = 128 * miB;
    const per_tok = 450 * 1024;
    const target_chunk: u32 = 3136;
    const target_sc = base_sc + @as(u64, target_chunk) * per_tok;
    const fixed_state = 610 * miB;

    // 1. 24 GiB GPU: everything fits unsharded with embed in VRAM -> host_embed=false, hc_sharded_opt=null
    const big = resolveQwen4PlacementPlan(.{
        .avail_vram = 22_000 * miB,
        .full_weights_bytes = 6272 * miB,
        .offloaded_weights_bytes = 1972 * miB,
        .embed_bytes = 485 * miB,
        .hc_shard_savings_bytes = 720 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = target_sc,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = target_chunk,
        .cu_count = 54,
        .tp_world = 4,
    });
    try std.testing.expect(!big.host_embed);
    try std.testing.expectEqual(@as(?bool, null), big.hc_sharded_opt);

    // 2. 8 GiB TP=4 --no-vision: auto-enables host_embed=true, keeps hc_sharded_opt=null, fits 100% MoE resident
    const rdna1_novis = resolveQwen4PlacementPlan(.{
        .avail_vram = avail_8g,
        .full_weights_bytes = 6272 * miB,
        .offloaded_weights_bytes = 1972 * miB,
        .embed_bytes = 485 * miB,
        .hc_shard_savings_bytes = 720 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = target_sc,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = target_chunk,
        .cu_count = 54,
        .tp_world = 4,
    });
    try std.testing.expect(rdna1_novis.host_embed);
    try std.testing.expectEqual(@as(?bool, null), rdna1_novis.hc_sharded_opt);
    try std.testing.expectEqual(5787 * miB, rdna1_novis.full_weights_bytes);
    try std.testing.expect(rdna1_novis.full_weights_bytes + rdna1_novis.fixed_overhead_bytes <= avail_8g);

    // 3. 8 GiB TP=4 with vision (+925 MiB rank 0): auto-enables both host_embed=true and hc_sharded_opt=true
    const rdna1_vis = resolveQwen4PlacementPlan(.{
        .avail_vram = avail_8g,
        .full_weights_bytes = (6272 + 925) * miB,
        .offloaded_weights_bytes = (1972 + 925) * miB,
        .embed_bytes = 485 * miB,
        .hc_shard_savings_bytes = 720 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = target_sc,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = target_chunk,
        .cu_count = 54,
        .tp_world = 4,
    });
    try std.testing.expect(rdna1_vis.host_embed);
    try std.testing.expectEqual(@as(?bool, true), rdna1_vis.hc_sharded_opt);
    try std.testing.expect(rdna1_vis.full_weights_bytes + rdna1_vis.fixed_overhead_bytes <= avail_8g);

    // 4. Explicit --no-host-embed is respected
    const forced_no = resolveQwen4PlacementPlan(.{
        .avail_vram = avail_8g,
        .full_weights_bytes = 6272 * miB,
        .offloaded_weights_bytes = 1972 * miB,
        .embed_bytes = 485 * miB,
        .hc_shard_savings_bytes = 720 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = target_sc,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = target_chunk,
        .cu_count = 54,
        .tp_world = 4,
        .host_embed_opt = false,
    });
    try std.testing.expect(!forced_no.host_embed);

    // 5. HIX2_QWEN4_HC_SHARD=0 (hc_shard_opt = false) prevents discounting hc_shard_savings_bytes
    //    so tight vision config reports overflow (triggering MoE offload instead of OOM).
    try std.testing.expectEqual(@as(?bool, null), parseQwen4HcShardOverride(null));
    try std.testing.expectEqual(@as(?bool, false), parseQwen4HcShardOverride("0"));
    try std.testing.expectEqual(@as(?bool, true), parseQwen4HcShardOverride("1"));
    const hc_disabled = resolveQwen4PlacementPlan(.{
        .avail_vram = avail_8g,
        .full_weights_bytes = (6272 + 925) * miB,
        .offloaded_weights_bytes = (1972 + 925) * miB,
        .embed_bytes = 485 * miB,
        .hc_shard_savings_bytes = 720 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = target_sc,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = target_chunk,
        .cu_count = 54,
        .tp_world = 4,
        .hc_shard_opt = false,
    });
    try std.testing.expectEqual(@as(?bool, false), hc_disabled.hc_sharded_opt);
    try std.testing.expect(hc_disabled.full_weights_bytes + hc_disabled.fixed_overhead_bytes > avail_8g);

    // 6. HIX2_QWEN4_HC_SHARD=1 (hc_shard_opt = true) applies savings once and marks sharded
    const hc_forced = resolveQwen4PlacementPlan(.{
        .avail_vram = avail_8g,
        .full_weights_bytes = (6272 + 925) * miB,
        .offloaded_weights_bytes = (1972 + 925) * miB,
        .embed_bytes = 485 * miB,
        .hc_shard_savings_bytes = 720 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = target_sc,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = target_chunk,
        .cu_count = 54,
        .tp_world = 4,
        .hc_shard_opt = true,
    });
    try std.testing.expectEqual(@as(?bool, true), hc_forced.hc_sharded_opt);
    try std.testing.expectEqual(rdna1_vis.full_weights_bytes, hc_forced.full_weights_bytes);
    try std.testing.expectEqual(rdna1_vis.offloaded_weights_bytes, hc_forced.offloaded_weights_bytes);
    try std.testing.expect(hc_forced.full_weights_bytes + hc_forced.fixed_overhead_bytes <= avail_8g);

    // 7. Tight 8 GiB TP=2 with MoE offload: allow_offload_host_embed moves embed_tokens to host
    //    RAM so saved VRAM expands the MoE expert cache pool, while explicit --no-host-embed wins.
    const tp2_off = resolveQwen4PlacementPlan(.{
        .avail_vram = avail_8g,
        .full_weights_bytes = 10_600 * miB,
        .offloaded_weights_bytes = 2520 * miB,
        .embed_bytes = 490 * miB,
        .hc_shard_savings_bytes = 480 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = 600 * miB,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = 512,
        .cu_count = 36,
        .tp_world = 2,
        .allow_offload_host_embed = true,
    });
    try std.testing.expect(tp2_off.host_embed);
    try std.testing.expectEqual(@as(?bool, true), tp2_off.hc_sharded_opt);
    try std.testing.expectEqual(1550 * miB, tp2_off.offloaded_weights_bytes);

    const tp2_forced_no = resolveQwen4PlacementPlan(.{
        .avail_vram = avail_8g,
        .full_weights_bytes = 10_600 * miB,
        .offloaded_weights_bytes = 2520 * miB,
        .embed_bytes = 490 * miB,
        .hc_shard_savings_bytes = 480 * miB,
        .fixed_overflow_state = fixed_state,
        .min_probe_scratch = 240 * miB,
        .target_scratch = 600 * miB,
        .base_scratch = base_sc,
        .per_tok_scratch = per_tok,
        .target_chunk = 512,
        .cu_count = 36,
        .tp_world = 2,
        .host_embed_opt = false,
        .allow_offload_host_embed = true,
    });
    try std.testing.expect(!tp2_forced_no.host_embed);
    try std.testing.expectEqual(@as(?bool, true), tp2_forced_no.hc_sharded_opt);
    try std.testing.expectEqual(2040 * miB, tp2_forced_no.offloaded_weights_bytes);
}

test "computeQwen4MaxSlots returns 1 instead of q4_max_slots_cap when stream vram exceeds avail_state_vram" {
    const mc = model_config.ModelConfig{
        .hidden_size = 2560,
        .num_hidden_layers = 40,
        .num_attention_heads = 24,
        .num_key_value_heads = 4,
        .intermediate_size = 9216,
        .vocab_size = 248320,
        .max_position_embeddings = 262144,
        .head_dim = 256,
        .linear_num_value_heads = 48,
        .linear_num_key_heads = 16,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 4,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .shared_expert_intermediate_size = 512,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 16,
    };
    const per_slot: u64 = 3 * 1024 * 1024 * 1024;
    const tight_slots = computeQwen4MaxSlots(&mc, per_slot, 64 * 1024 * 1024, 262144, .int8_per32, 4, true, 16384, 262144, 8);
    try std.testing.expectEqual(@as(usize, 1), tight_slots);
}

test "parseAutotuneServeArgs parses --autotune and --tune-cache-dir and rejects invalid values" {
    var err_buf: [512]u8 = undefined;
    var ew = std.Io.Writer.fixed(&err_buf);

    const def = try parseAutotuneServeArgs(&.{}, &ew);
    try std.testing.expectEqual(live_autotune.AutotuneMode.off, def.autotune_mode);
    try std.testing.expectEqual(@as(?[]const u8, null), def.tune_cache_dir);

    const cal = try parseAutotuneServeArgs(&.{ "--autotune", "calibrate", "--tune-cache-dir", "/tmp/hix2_tune" }, &ew);
    try std.testing.expectEqual(live_autotune.AutotuneMode.calibrate, cal.autotune_mode);
    try std.testing.expectEqualStrings("/tmp/hix2_tune", cal.tune_cache_dir.?);

    const ban = try parseAutotuneServeArgs(&.{ "--autotune=bandit", "--tune-cache-dir=/var/cache/hix2" }, &ew);
    try std.testing.expectEqual(live_autotune.AutotuneMode.bandit, ban.autotune_mode);
    try std.testing.expectEqualStrings("/var/cache/hix2", ban.tune_cache_dir.?);

    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{ "--autotune", "bogus" }, &ew));
    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{"--autotune"}, &ew));
    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{ "--tune-cache-dir", "" }, &ew));
    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{ "--autotune", "--tune-cache-dir", "/tmp" }, &ew));
}

test "writeAutotuneBannerInfo and resolveServeSkuKey handle off vs active autotune modes" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const cpu_topo: hal.TopologyInfo = .{
        .backend = .cpu,
        .num_gpus = 1,
        .gpus = @splat(.{
            .dev_idx = 0,
            .gpu_id = 0,
            .drm_render_minor = 0,
            .simd_count = 144,
            .gfx_target = hal.CPU_GFX_TARGET,
        }),
    };
    const cpu_sku = resolveServeSkuKey(cpu_topo, true);
    try std.testing.expectEqual(arch_spec.ArchId.gfx1030, cpu_sku.arch_id);
    try std.testing.expectEqual(@as(u32, 72), cpu_sku.cu_count);
    try std.testing.expectEqual(@as(u32, 4096), cpu_sku.l2_kb);
    try std.testing.expectEqual(@as(u32, 131072), cpu_sku.l3_kb);

    // Off mode logs only autotune=off
    var at_off = live_autotune.LiveAutotuner.init(allocator, io, .{
        .mode = .off,
        .sku = cpu_sku,
    });
    defer at_off.deinit();
    var buf_off: [128]u8 = undefined;
    var w_off = std.Io.Writer.fixed(&buf_off);
    try writeAutotuneBannerInfo(&at_off, &w_off);
    try std.testing.expectEqualStrings(" autotune=off", w_off.buffered());

    // Bandit/calibrate logs autotune=<mode> l2_kb=... l3_kb=... power_cap_w=...
    var at_ban = live_autotune.LiveAutotuner.init(allocator, io, .{
        .mode = .bandit,
        .sku = .{ .arch_id = .gfx1100, .cu_count = 70, .l2_kb = 6144, .l3_kb = 98304, .power_cap_w = 180 },
        .cache_dir = "/tmp/hix2_banner_ut_unused",
    });
    defer at_ban.deinit();
    var buf_ban: [160]u8 = undefined;
    var w_ban = std.Io.Writer.fixed(&buf_ban);
    try writeAutotuneBannerInfo(&at_ban, &w_ban);
    try std.testing.expectEqualStrings(" autotune=bandit l2_kb=6144 l3_kb=98304 power_cap_w=180", w_ban.buffered());
}

test "rejectQwen4OnlyServeOpts rejects moe_topk and unsupported-model steer_file" {
    var err_buf: [256]u8 = undefined;
    var ew = std.Io.Writer.fixed(&err_buf);
    try rejectQwen4OnlyServeOpts(null, null, false, &ew);
    try rejectNonQwen4MoeServeOpts(null, false, &ew);
    try std.testing.expectError(error.InvalidArgs, rejectQwen4OnlyServeOpts("/tmp/fake.gguf", null, false, &ew));
    try std.testing.expectError(error.InvalidArgs, rejectNonQwen4MoeServeOpts(8, false, &ew));
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, rejectNonQwen4MoeServeOpts(null, true, &ew));
    try rejectMistral5OnlyServeOpts(false, false, &ew);
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, rejectMistral5OnlyServeOpts(true, false, &ew));
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, rejectMistral5OnlyServeOpts(false, true, &ew));
    try rejectNonQwen4AdaptiveSkip(.off, &ew);
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, rejectNonQwen4AdaptiveSkip(.auto, &ew));
    try std.testing.expectEqual(@as(usize, 2), planMetalDs41SteerMaxSeqs(1000, 500, 200, 4).?);
    try std.testing.expectEqual(@as(usize, 1), planMetalDs41SteerMaxSeqs(1000, 750, 200, 4).?);
    try std.testing.expect(planMetalDs41SteerMaxSeqs(1000, 850, 200, 4) == null);
    try rejectUnsupportedMoeSsdCache(null, "deepseek41", &ew);
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, rejectUnsupportedMoeSsdCache("/tmp/ssd", "deepseek41", &ew));
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "deepseek41") != null);
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(
        error.InvalidArgs,
        runModernBertServe(.{
            .allocator = std.testing.allocator,
            .io = std.testing.io,
            .pack_file_path = null,
            .tokenizer_path = null,
            .served_model_name = "mb",
            .active_model_cfg = model_config.defaultsForArch(.modernbert),
            .default_eos_id = null,
            .moe_adaptive_skip = .auto,
            .serve_host = "127.0.0.1",
            .serve_port = 0,
            .run_test_server = false,
            .run_serve = false,
        }, &ew),
    );
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "--moe-adaptive-skip") != null);
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(
        error.InvalidArgs,
        runModernBertServe(.{
            .allocator = std.testing.allocator,
            .io = std.testing.io,
            .pack_file_path = null,
            .tokenizer_path = null,
            .served_model_name = "mb",
            .active_model_cfg = model_config.defaultsForArch(.modernbert),
            .default_eos_id = null,
            .moe_ssd_cache = "/tmp/ssd",
            .serve_host = "127.0.0.1",
            .serve_port = 0,
            .run_test_server = false,
            .run_serve = false,
        }, &ew),
    );
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "--moe-ssd-cache") != null);
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(
        error.InvalidArgs,
        runModernBertServe(.{
            .allocator = std.testing.allocator,
            .io = std.testing.io,
            .pack_file_path = null,
            .tokenizer_path = null,
            .served_model_name = "mb",
            .active_model_cfg = model_config.defaultsForArch(.modernbert),
            .default_eos_id = null,
            .nvme_offload_dir = "/tmp/nvme",
            .serve_host = "127.0.0.1",
            .serve_port = 0,
            .run_test_server = false,
            .run_serve = false,
        }, &ew),
    );
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "modernbert") != null);
}

test "rejectExcludedModel reports model name and -Donly-models" {
    var err_buf: [256]u8 = undefined;
    var ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.UnsupportedModelArchitecture, rejectExcludedModel("qwen4", &ew));
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "qwen4") != null);
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "-Donly-models") != null);
}

test "Hy41 serve honors full gpu_mem_util range in KV auto-selection and rejects unsupported overrides" {
    if (comptime !build_options.enable_hy41) return error.SkipZigTest;
    const hy_cfg_mod = @import("../model/hy41/config.zig");
    const hy_cfg = hy_cfg_mod.Hy41Config.initDefault();
    const vram_64g: u64 = 64 * 1024 * 1024 * 1024;
    // Below 0.5 must NOT be clamped up to 0.5.
    const usable_20 = computeHy41UsableVram(vram_64g, 0.20);
    const usable_50 = computeHy41UsableVram(vram_64g, 0.50);
    try std.testing.expect(usable_20 < usable_50);
    try std.testing.expectEqual(@as(u64, @intFromFloat(@as(f64, @floatFromInt(vram_64g)) * 0.20)), usable_20);
    try std.testing.expectEqual(@as(u64, @intFromFloat(@as(f64, @floatFromInt(vram_64g)) * 0.10)), computeHy41UsableVram(vram_64g, 0.01));
    try std.testing.expectEqual(@as(u64, @intFromFloat(@as(f64, @floatFromInt(vram_64g)) * 0.98)), computeHy41UsableVram(vram_64g, 0.99));
    try std.testing.expectEqual(@as(u64, 0), computeHy41UsableVram(0, 0.90));
    // With 0.50 utilization of 64 GiB (32 GiB), 262K TP=4 picks FP16; with 0.20 (12.8 GiB), picks INT8.
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, try resolveHy41KvMode(&hy_cfg, 4, usable_50, 262_144, 64, false, null));
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, try resolveHy41KvMode(&hy_cfg, 4, usable_20, 262_144, 64, false, null));

    // Chunk-scaled scratch headroom: at prefill_chunk=4096, budget barely covering weights + FP16 KV + 2 GiB
    // must select int8_per32 rather than fp16; adding the exact scratch + arena slack allows fp16.
    const hy_w = @import("../model/hy41/weights.zig");
    const plan_tp4 = try hy_w.TpEpShardPlan.init(&hy_cfg, 4, 0, 4, 0);
    const fp16_base = hy_w.estimateRankVramBudget(&hy_cfg, &plan_tp4, vram_64g, 262_144, 1, 2, 2, false);
    const bare_2g_vram = fp16_base.total_with_kv_bytes + hy41_runner.Hy41Runtime.BASE_HEADROOM_RESERVE_BYTES;
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, try resolveHy41KvMode(&hy_cfg, 4, bare_2g_vram, 262_144, 64, false, null));
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, try resolveHy41KvMode(&hy_cfg, 4, bare_2g_vram, 262_144, 4096, false, null));
    const chunk_4096_scratch: u64 = @intCast(hy41_runner.Hy41Runtime.estimateScratchBytes(&hy_cfg, 4, 262_144, 4096));
    const fit_4096_vram = fp16_base.total_with_kv_bytes + chunk_4096_scratch + hy41_runner.Hy41Runtime.KV_ARENA_SLACK_BYTES + hy41_runner.Hy41Runtime.WEIGHT_ARENA_SLACK_BYTES;
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, try resolveHy41KvMode(&hy_cfg, 4, fit_4096_vram, 262_144, 4096, false, null));

    // Heterogeneous TP topology: smallest selected GPU drives auto KV mode (unselected GPUs ignored).
    var hetero_topo = std.mem.zeroes(hal.TopologyInfo);
    hetero_topo.num_gpus = 3;
    const vram_32g: u64 = 32 * 1024 * 1024 * 1024;
    const vram_16g: u64 = 16 * 1024 * 1024 * 1024;
    hetero_topo.gpus[0].vram_bytes = vram_64g;
    hetero_topo.gpus[1].vram_bytes = vram_32g;
    hetero_topo.gpus[2].vram_bytes = vram_16g;
    try std.testing.expectEqual(vram_32g, minSelectedGpuVram(hetero_topo, 2));
    try std.testing.expectEqual(vram_16g, minSelectedGpuVram(hetero_topo, 3));
    try std.testing.expectEqual(vram_64g, minSelectedGpuVram(hetero_topo, 1));
    // At 0.50 util of 2-GPU heterogeneous pair (64G+32G), min usable is 16 GiB (INT8), not 32 GiB (FP16).
    const hetero_usable = computeHy41UsableVram(minSelectedGpuVram(hetero_topo, 2), 0.50);
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, try resolveHy41KvMode(&hy_cfg, 4, hetero_usable, 262_144, 64, false, null));
    // All-zero VRAM falls back to 0 (-> conservative INT8).
    const zero_topo = std.mem.zeroes(hal.TopologyInfo);
    try std.testing.expectEqual(@as(u64, 0), minSelectedGpuVram(zero_topo, 4));

    const base_common = CommonServeOpts{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
        .device = undefined,
        .q = undefined,
        .topo = std.mem.zeroes(hal.TopologyInfo),
        .mem_kind = undefined,
        .gpu_ids = &.{},
        .hsaco_dir = "",
        .tp_world = 4,
        .pack_file_path = null,
        .tokenizer_path = null,
        .served_model_name = "hy41",
        .active_model_cfg = model_config.defaultsForArch(.hy41),
        .default_eos_id = null,
        .max_seq_len_opt = null,
        .prefill_chunk_opt = null,
        .max_active_seqs = 1,
        .gpu_mem_util = 0.90,
        .speculator_mode = .auto,
        .backend_kind = .kfd_aql,
        .serve_host = "127.0.0.1",
        .serve_port = 0,
        .run_test_server = false,
        .run_serve = false,
    };
    var err_buf: [256]u8 = undefined;

    var c_steer = base_common;
    c_steer.steer_file = "/tmp/fake.gguf";
    var ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, runHy41Serve(.{ .common = c_steer }, &ew));

    var c_topk = base_common;
    c_topk.moe_topk = 4;
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, runHy41Serve(.{ .common = c_topk }, &ew));

    var c_alpha = base_common;
    c_alpha.moe_token_alpha_explicit = true;
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, runHy41Serve(.{ .common = c_alpha }, &ew));

    var c_skip = base_common;
    c_skip.moe_adaptive_skip = .auto;
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, runHy41Serve(.{ .common = c_skip }, &ew));

    var c_ssd = base_common;
    c_ssd.moe_ssd_cache = "/tmp/ssd";
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, runHy41Serve(.{ .common = c_ssd }, &ew));
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "hy41") != null);

    var c_nvme = base_common;
    c_nvme.nvme_offload_dir = "/tmp/nvme";
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.InvalidArgs, runHy41Serve(.{ .common = c_nvme }, &ew));
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "hy41") != null);

    var c_test_srv = base_common;
    c_test_srv.run_test_server = true;
    c_test_srv.run_serve = false;
    ew = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectError(error.UnsupportedTestMode, runHy41Serve(.{ .common = c_test_srv }, &ew));
    try std.testing.expect(std.mem.indexOf(u8, ew.buffered(), "test server") != null);
}

test "Hy41 serve resolveHy41MaxActiveSeqs lifts cap when runner and VRAM permit and clamps otherwise" {
    const hy_cfg_mod = @import("../model/hy41/config.zig");
    const hy_cfg = hy_cfg_mod.Hy41Config.initDefault();
    const vram_32g: u64 = 32 * 1024 * 1024 * 1024;
    const usable_98 = computeHy41UsableVram(vram_32g, 0.98);

    // When runner supports >= 4 KV slots and VRAM allows, lifts cap to >= 4.
    const d_open = try resolveHy41MaxActiveSeqs(&hy_cfg, 4, usable_98, 262_144, 256, true, true, 4, 4);
    try std.testing.expectEqual(@as(usize, 4), d_open.admitted_slots);
    try std.testing.expect(!d_open.capped_by_runner);
    try std.testing.expect(!d_open.capped_by_vram);

    // Current runner.zig is single-slot (RUNNER_KV_SLOTS = 1): clamps safely without aliasing.
    const d_cur = try resolveHy41MaxActiveSeqs(&hy_cfg, 4, usable_98, 262_144, 256, true, true, 4, hy41_engine.Hy41Engine.RUNNER_KV_SLOTS);
    try std.testing.expectEqual(@as(usize, 1), d_cur.admitted_slots);
    try std.testing.expect(d_cur.capped_by_runner);

    // Tight VRAM clamps safely even when runner supports multi-slot.
    const d_vram = try resolveHy41MaxActiveSeqs(&hy_cfg, 4, computeHy41UsableVram(vram_32g, 0.72), 262_144, 256, true, true, 4, 4);
    try std.testing.expect(d_vram.admitted_slots < 4);
    try std.testing.expect(d_vram.capped_by_vram);
}

test "Qwen4EngineConfig defaults keep legacy qsa_ws retired in serve" {
    const q4_cfg = @import("../model/qwen4/types.zig").Qwen4EngineConfig{};
    try std.testing.expectEqual(@as(u32, 0), q4_cfg.qsa_ws_vram_slots);
    try std.testing.expectEqual(@as(u32, 0), q4_cfg.qsa_ws_indexer_budget_override);
}

test "computeQwen4StreamSizingEx shares MTP stage buffer and shrinks ring when speculator is off" {
    var mc = model_config.defaultsForArch(.qwen4_moe);
    mc.quant_format = .hi2_v5_0;
    mc.hidden_size = 2048;
    mc.vocab_size = 248_320;
    mc.padded_vocab_size = 248_320;
    mc.num_hidden_layers = 40;
    mc.full_attention_interval = 4; // 10 main QSA layers (3, 7, ..., 39)
    mc.full_attn_layer_mask = 0;
    for (0..mc.num_hidden_layers) |l| {
        if (((l + 1) % mc.full_attention_interval) == 0) {
            mc.full_attn_layer_mask |= @as(u64, 1) << @intCast(l);
        }
    }
    mc.num_attention_heads = 16;
    mc.num_key_value_heads = 2; // h_kv_local=1 at TP=2
    mc.head_dim = 256;
    mc.linear_num_key_heads = 16;
    mc.linear_num_value_heads = 32;
    mc.linear_key_head_dim = 128;
    mc.linear_value_head_dim = 128;
    mc.n_routed_experts = 256;
    mc.num_experts_per_tok = 8;
    mc.intermediate_size = 512;
    mc.shared_expert_intermediate_size = 512;
    mc.indexer_budget = 2048;
    mc.indexer_compress_ratio = 4;
    mc.mtp_num_hidden_layers = 1;

    const ss_mtp = computeQwen4StreamSizingEx(&mc, 262_144, .int8_per32, 2, true, true, 16_384, 0, 4).?;
    const mtp_p = ss_mtp.mtp.?;
    const unshared_mtp_stage = qwen4_runner.qsa_kvstream.stageBytesFor(mtp_p.stage_cap_blocks, 9 * 1024);
    try std.testing.expect(mtp_p.vram_pool_bytes < unshared_mtp_stage);
    try std.testing.expect(unshared_mtp_stage - mtp_p.vram_pool_bytes > 110 * 1024 * 1024);

    // Non-spec and non-MTP speculators keep at least the 6-row (3160-slot) safety floor so
    // multi-sequence prefill tails exceeding single-seq stage_cap_blocks cannot overflow the ring.
    const ss_c1 = computeQwen4StreamSizingEx(&mc, 262_144, .int8_per32, 2, false, false, 16_384, 0, 1).?;
    const ss_c3 = computeQwen4StreamSizingEx(&mc, 262_144, .int8_per32, 2, false, false, 16_384, 0, 3).?;
    const ss_c4 = computeQwen4StreamSizingEx(&mc, 262_144, .int8_per32, 2, false, false, 16_384, 0, 4).?;
    const ss_df2 = computeQwen4StreamSizingEx(&mc, 262_144, .int8_per32, 2, false, true, 16_384, 0, 1).?;
    try std.testing.expectEqual(@as(usize, 3160), ss_c1.main.n_ring_slots);
    try std.testing.expectEqual(@as(usize, 3160), ss_c3.main.n_ring_slots);
    try std.testing.expectEqual(@as(usize, 3160), ss_c4.main.n_ring_slots);
    try std.testing.expectEqual(@as(usize, 3160), ss_df2.main.n_ring_slots);
    try std.testing.expectEqual(ss_mtp.main.n_ring_slots, ss_df2.main.n_ring_slots);
    const num_blks: u64 = (262_144 + 15) / 16 + 2;
    const kv_blk = qwen4_runner.weights.computeKvBytesPerBlockTp(&mc, .int8_per32, 2, false);
    const non_kv_per_slot: u64 = 64 * 1024 * 1024;
    const per_slot = num_blks * kv_blk + non_kv_per_slot;
    const avail_tight = ss_df2.vram_bytes + non_kv_per_slot;
    try std.testing.expectEqual(@as(usize, 1), computeQwen4MaxSlotsEx(&mc, per_slot, avail_tight, 262_144, .int8_per32, 2, false, true, 16_384, 0, 4));
}

test "TP=1 24GiB and 32GiB with Vision ON + 262K + qsa_kvstream keep max_active_seqs >= 2 and scale vram_snaps" {
    const mc = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .full_attn_layer_mask = 0x88_8888_8888,
        .ple_layer_id = 2,
        .ple_embed_dim = 2048,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .hc_count = 4,
        .hc_lowrank = 256,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .vocab_size = 248320,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 1_048_576,
    };
    const giB: u64 = 1024 * 1024 * 1024;
    // Representative Qwen4-35B-A3B TP=1 weights WITH vision tower (~20.5 GiB).
    const w_vision_on: u64 = 20_500_000_000;
    const est_262k = try qwen4_runner.weights.estimateServingVramFromConfig(&mc, w_vision_on, 262_144, 1024, .int8_per32, 1, false);
    const kv_blk = qwen4_runner.weights.computeKvBytesPerBlockTp(&mc, .int8_per32, 1, false);
    const full_kv = ((@as(u64, 262_144) + 15) / 16 + 2) * kv_blk;
    const non_kv = est_262k.per_slot_bytes -| full_kv;

    // 1x 32 GiB @ 0.94 util with Vision ON + 262K + qsa_kvstream (16K ring) easily fits >= 2 slots.
    const avail_32: u64 = @intFromFloat(@as(f64, @floatFromInt(32 * giB)) * 0.94);
    const state_32 = avail_32 -| (est_262k.weights_bytes +| est_262k.scratch_bytes);
    const slots_32 = computeQwen4MaxSlotsEx(&mc, est_262k.per_slot_bytes, state_32, 262_144, .int8_per32, 1, false, false, 16_384, 262_144, 8);
    try std.testing.expect(slots_32 >= 2);
    const ss_32 = computeQwen4StreamSizingEx(&mc, 262_144, .int8_per32, 1, false, false, 16_384, 262_144, slots_32).?;
    const used_32 = est_262k.weights_bytes +| est_262k.scratch_bytes +| ss_32.vram_bytes +| (@as(u64, slots_32) * non_kv);
    const snaps_32 = computeQwen4VramSnapshots(avail_32, used_32, est_262k.snapshot_slot_bytes, 16);
    try std.testing.expect(snaps_32 <= 16);

    // 1x 24 GiB @ 0.94 util with Vision ON + 262K + qsa_kvstream (16K ring) scales vram_snaps down while keeping >= 2 slots.
    const avail_24: u64 = @intFromFloat(@as(f64, @floatFromInt(24 * giB)) * 0.94);
    const state_24 = avail_24 -| (est_262k.weights_bytes +| est_262k.scratch_bytes);
    const slots_24 = computeQwen4MaxSlotsEx(&mc, est_262k.per_slot_bytes, state_24, 262_144, .int8_per32, 1, false, false, 16_384, 262_144, 8);
    try std.testing.expect(slots_24 >= 2);
    const ss_24 = computeQwen4StreamSizingEx(&mc, 262_144, .int8_per32, 1, false, false, 16_384, 262_144, slots_24).?;
    const used_24 = est_262k.weights_bytes +| est_262k.scratch_bytes +| ss_24.vram_bytes +| (@as(u64, slots_24) * non_kv);
    try std.testing.expect(used_24 <= avail_24);
    const snaps_24 = computeQwen4VramSnapshots(avail_24, used_24, est_262k.snapshot_slot_bytes, 16);
    try std.testing.expect(snaps_24 <= snaps_32);
}

test "resolveGlimmerBudget keeps omitted context >= 128K or fails preflight" {
    var mc = model_config.defaultsForArch(.muse_glimmer);
    mc.quant_format = .fractional_q4;
    mc.max_position_embeddings = 1_048_576;
    const w_bytes = glimmer_types.estimateWeightsVramBytes(&mc, true);
    const ecfg = glimmer_types.EngineConfig{ .max_seq_len = 262_144, .kv_mode = .int8_per32 };
    const br_262 = glimmer_types.estimateVramBreakdown(&mc, w_bytes, true, 0, ecfg);
    var ecfg_128 = ecfg;
    ecfg_128.max_seq_len = 131_072;
    const br_128 = glimmer_types.estimateVramBreakdown(&mc, w_bytes, true, 0, ecfg_128);

    // When 262K exceeds avail_util but 128K fits within avail_phys, step down to 131072 (never 4K).
    const ok_budget = try resolveGlimmerBudget(&mc, w_bytes, true, 0, ecfg, false, br_128.total_bytes + 64 * 1024 * 1024, br_128.total_bytes + 64 * 1024 * 1024);
    try std.testing.expectEqual(@as(u32, 131_072), ok_budget.max_seq);
    try std.testing.expect(ok_budget.kv_global_blocks >= ok_budget.br.kv_global_blocks);
    try std.testing.expect(ok_budget.max_seq < 262_144 and br_262.total_bytes > br_128.total_bytes);

    // When even 131072 exceeds avail_phys, fail preflight rather than dropping to 4K.
    try std.testing.expectError(error.OutOfMemory, resolveGlimmerBudget(&mc, w_bytes, true, 0, ecfg, false, br_128.total_bytes - 1, br_128.total_bytes - 1));
    // Explicit --max-seq-len exceeding avail_phys also fails preflight.
    try std.testing.expectError(error.OutOfMemory, resolveGlimmerBudget(&mc, w_bytes, true, 0, ecfg, true, br_262.total_bytes - 1, br_262.total_bytes - 1));
}

test "resolveGlimmerPlacement auto-enables host_embed on tight VRAM without overriding explicit flags" {
    var mc = model_config.defaultsForArch(.muse_glimmer);
    mc.quant_format = .fractional_q4;
    mc.max_position_embeddings = 1_048_576;
    const w_dev = glimmer_types.estimateWeightsVramBytes(&mc, false);
    const w_host = glimmer_types.estimateWeightsVramBytes(&mc, true);
    try std.testing.expect(w_host < w_dev);

    const ecfg = glimmer_types.EngineConfig{ .max_seq_len = 262_144, .kv_mode = .int8_per32 };
    const br_dev_262 = glimmer_types.estimateVramBreakdown(&mc, w_dev, false, 0, ecfg);
    const br_host_262 = glimmer_types.estimateVramBreakdown(&mc, w_host, true, 0, ecfg);
    try std.testing.expect(br_host_262.total_bytes < br_dev_262.total_bytes);

    // 1. Ample VRAM: keep embed in VRAM when host_embed_recommended=false.
    const ample = try resolveGlimmerPlacement(&mc, w_dev, w_host, null, false, 0, ecfg, false, br_dev_262.total_bytes + 64 * 1024 * 1024, br_dev_262.total_bytes + 64 * 1024 * 1024);
    try std.testing.expect(!ample.host_embed);
    try std.testing.expect(!ample.auto_host_embed);
    try std.testing.expectEqual(@as(u32, 262_144), ample.budget.max_seq);

    // 2. Tight VRAM where dev_embed cannot fit 262K (shrinks or OOMs) while host_embed fits 262K: auto-enable host_embed.
    const tight_budget = br_host_262.total_bytes + 32 * 1024 * 1024;
    try std.testing.expect(tight_budget < br_dev_262.total_bytes);
    const auto_host = try resolveGlimmerPlacement(&mc, w_dev, w_host, null, false, 0, ecfg, true, tight_budget, tight_budget);
    try std.testing.expect(auto_host.host_embed);
    try std.testing.expect(auto_host.auto_host_embed);
    try std.testing.expectEqual(@as(u32, 262_144), auto_host.budget.max_seq);

    // 3. Explicit --no-host-embed is never overridden.
    try std.testing.expectError(
        error.OutOfMemory,
        resolveGlimmerPlacement(&mc, w_dev, w_host, false, false, 0, ecfg, true, tight_budget, tight_budget),
    );
}

test "resolveQwen4StreamHostFit blocks kvstream OOM on 32GiB PLE hosts and clamps mirror slots" {
    const giB: u64 = 1024 * 1024 * 1024;
    const miB: u64 = 1024 * 1024;
    const headroom = 8 * giB;
    const slot_mirror = 2880 * miB;

    // 32 GiB host (28 GiB MemAvailable) + 20 GiB host PLE: cannot fit 1 mirror slot + 8 GiB headroom -> block auto-enable.
    const tight_host = resolveQwen4StreamHostFit(28 * giB, 20 * giB, 0, 0, 0, slot_mirror, headroom, 4);
    try std.testing.expect(!tight_host.allow);
    try std.testing.expectEqual(@as(usize, 0), tight_host.max_slots);

    // 48 GiB host (44 GiB MemAvailable) + 20 GiB PLE + 2 GiB MoE host: ~14 GiB left for mirrors -> fits 4 slots, not 8.
    const med_host = resolveQwen4StreamHostFit(44 * giB, 20 * giB, 0, 2 * giB, 0, slot_mirror, headroom, 8);
    try std.testing.expect(med_host.allow);
    try std.testing.expectEqual(@as(usize, 4), med_host.max_slots);

    // Explicit --kv-host-tokens bypasses auto-clamp.
    const explicit_host = resolveQwen4StreamHostFit(28 * giB, 20 * giB, 0, 0, 262_144, slot_mirror, headroom, 4);
    try std.testing.expect(explicit_host.allow);
    try std.testing.expectEqual(@as(usize, 4), explicit_host.max_slots);
}

test "resolveAutoOffloadEx adapts Mistral-5-Nano TP=1 2.625 bpw vs TP=4 3.9 bpw" {
    const giB: u64 = 1024 * 1024 * 1024;
    const v620_budget: u64 = 29 * giB;
    // TP=1 2.625 bpw: 30 GiB total (7 GiB non-MoE + 23 GiB experts), ~4 GiB fixed KV/scratch overhead.
    const tp1_2625 = resolveAutoOffloadEx(v620_budget, 30 * giB, 7 * giB, 4 * giB, 65_536, 2 * giB);
    try std.testing.expect(tp1_2625.can_fit);
    try std.testing.expect(tp1_2625.moe_offload_vram_mb >= 2048);
    try std.testing.expect(tp1_2625.moe_offload_ram_mb > 0);
    // TP=4 3.9 bpw: ~15 GiB total per rank -> fits resident without MoE offloading.
    const tp4_39 = resolveAutoOffloadEx(v620_budget, 15 * giB, 4 * giB, 4 * giB, 65_536, 2 * giB);
    try std.testing.expect(tp4_39.can_fit);
    try std.testing.expectEqual(@as(usize, 0), tp4_39.moe_offload_vram_mb);
}

test "mistral5 serve preflight floor accepts TP=4 automatic chunk-size reduction" {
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
    const info = mistral5_weights.PackVramInfo{
        .mc = mc,
        .quant_mode = .mxfp4,
        .n_gdp = 19,
        .n_dsa = 7,
        .has_mtp = true,
        .has_vision = false,
        .weights_bytes_per_rank = 14 * 1024 * 1024 * 1024,
        .vis_weights_bytes = 0,
    };
    const cfg_2048 = mistral5_engine.EngineConfig{ .max_seq_len = 131_072, .max_chunk = 2048, .max_active_seqs = 1, .kv_mode = .int8_per32, .kv_resident_tokens = 65_536 };
    var cfg_512 = cfg_2048;
    cfg_512.max_chunk = 512;
    const br_2048 = mistral5_engine.estimateVramBreakdown(&info, cfg_2048, 4);
    const br_512 = mistral5_engine.estimateVramBreakdown(&info, cfg_512, 4);
    try std.testing.expect(br_512.total_bytes < br_2048.total_bytes);

    // TP=1 and TP=2 also resolve 2048 -> 1024 -> 512 via chunk_policy.resolveChunkWithFallback
    const M5TestCtx = struct {
        info: *const mistral5_weights.PackVramInfo,
        base: mistral5_engine.EngineConfig,
        tp: u32,
        budget: u64,
        fn fits(ctx: @This(), chunk: u32) bool {
            var c_try = ctx.base;
            c_try.max_chunk = chunk;
            return mistral5_engine.estimateVramBreakdown(ctx.info, c_try, ctx.tp).total_bytes <= ctx.budget;
        }
    };
    const br_1024_tp1 = mistral5_engine.estimateVramBreakdown(&info, blk: {
        var c1 = cfg_2048;
        c1.max_chunk = 1024;
        break :blk c1;
    }, 1);
    try std.testing.expectEqual(@as(u32, 1024), chunk_policy.resolveChunkWithFallback(2048, 512, M5TestCtx{
        .info = &info,
        .base = cfg_2048,
        .tp = 1,
        .budget = br_1024_tp1.total_bytes,
    }, M5TestCtx.fits));

    // Malformed HIX2_M5_CHUNK overrides fall back to auto=true instead of pinning 2048 without fallback
    const m5_null = parseMistral5ChunkOverride(null);
    try std.testing.expectEqual(@as(u32, 2048), m5_null.chunk);
    try std.testing.expect(m5_null.is_auto);
    const m5_bad = parseMistral5ChunkOverride("invalid");
    try std.testing.expectEqual(@as(u32, 2048), m5_bad.chunk);
    try std.testing.expect(m5_bad.is_auto);
    const m5_empty = parseMistral5ChunkOverride("");
    try std.testing.expectEqual(@as(u32, 2048), m5_empty.chunk);
    try std.testing.expect(m5_empty.is_auto);
    const m5_valid = parseMistral5ChunkOverride("1024");
    try std.testing.expectEqual(@as(u32, 1024), m5_valid.chunk);
    try std.testing.expect(!m5_valid.is_auto);
    try std.testing.expectEqual(@as(u32, 64), parseMistral5ChunkOverride("16").chunk);
    try std.testing.expectEqual(@as(u32, 4096), parseMistral5ChunkOverride("4096").chunk);
    try std.testing.expectEqual(@as(u32, 8192), parseMistral5ChunkOverride("16384").chunk);

    // Streaming probe must fall back 2048 -> 1024 -> 512 before rejecting streaming on tight budgets
    const min_pool: u32 = 131_072 / 16;
    const tight_stream_budget = br_512.total_bytes + 1024 * 1024;
    var stream_probe_cfg = cfg_2048;
    const M5StreamFit = struct {
        info: *const mistral5_weights.PackVramInfo,
        ecfg: mistral5_engine.EngineConfig,
        tp: u32,
        budget: u64,
        min_pool: u32,
        fn fits(ctx: @This(), chunk: u32) bool {
            var c_try = ctx.ecfg;
            c_try.max_chunk = chunk;
            return mistral5_engine.computePoolBlocksForBudget(ctx.info, c_try, ctx.tp, ctx.budget) >= ctx.min_pool;
        }
    };
    const resolved_stream_chunk = chunk_policy.resolveChunkWithFallback(stream_probe_cfg.max_chunk, 512, M5StreamFit{
        .info = &info,
        .ecfg = stream_probe_cfg,
        .tp = 4,
        .budget = tight_stream_budget,
        .min_pool = min_pool,
    }, M5StreamFit.fits);
    stream_probe_cfg.max_chunk = resolved_stream_chunk;
    try std.testing.expectEqual(@as(u32, 512), resolved_stream_chunk);
    try std.testing.expect(mistral5_engine.computePoolBlocksForBudget(&info, stream_probe_cfg, 4, tight_stream_budget) >= min_pool);
}

test "selectInkling2RuntimePrefillChunk fits 1024 when budgeted and clamps cleanly at 0 remaining" {
    const ws_per_tok: u64 = 860_256;
    const target_ws = INKLING2_PREFILL_WS_BASE_BYTES + 1024 * ws_per_tok;
    try std.testing.expectEqual(@as(usize, 1024), selectInkling2RuntimePrefillChunk(96, 1, target_ws, ws_per_tok, 400_000, true, 1024));
    try std.testing.expectEqual(@as(usize, 64), selectInkling2RuntimePrefillChunk(96, 1, 0, ws_per_tok, 400_000, true, 1024));
    try std.testing.expectEqual(@as(usize, 64), selectInkling2RuntimePrefillChunk(96, 1, 16 * 1024 * 1024, ws_per_tok, 400_000, true, 1024));
}

test "resolveInkling2PlacementPlan fits 8GiB TP=4 resident and TP=2 offload with auto host_embed" {
    const mib: u64 = 1024 * 1024;
    const gib: u64 = 1024 * 1024 * 1024;
    const mc = model_config.defaultsForArch(.inkling2_loop);
    const pack = Inkling2PackSizing{
        .has_pack = true,
        .payload_bytes = 14652 * mib,
        .vis_bytes = 610 * mib,
        .mtp_bytes = 606 * mib,
        .embed_bytes = 883 * mib,
        .lm_head_bytes = 879 * mib,
        .sharded_dense_bytes = 1233 * mib,
        .replicated_other_bytes = 112 * mib,
        .hi2_bytes = 10328 * mib,
        .dense_i8_bytes = 196 * mib,
        .has_dspark = true,
        .is_single_copy = true,
    };

    // 1. Ample 32 GiB GPUs (V620 TP=4): keeps embed in VRAM, 100% resident MoE, 262K+ ctx.
    const big = resolveInkling2PlacementPlan(pack, mc, 4, 32 * gib, 0.90, .int8_per32, .auto, 8, 262_144, false, null, null, 0);
    try std.testing.expect(big.offload.can_fit);
    try std.testing.expect(!big.host_embed);
    try std.testing.expectEqual(@as(usize, 0), big.offload.moe_offload_vram_mb);
    try std.testing.expectEqual(@as(usize, 262_144), big.sizing.max_seq_len);

    // 2. 8 GiB GPUs (gfx1011 V520 TP=4):
    //    2a. --no-vision + DSpark: auto-enables host_embed to fit 100% resident MoE + 262K (max_active_seqs=4),
    //        and cleanly falls back to large-pool MoE offload at max_active_seqs=8.
    const r1_tp4_novis = resolveInkling2PlacementPlan(pack, mc, 4, 8176 * mib, 0.90, .int8_per32, .auto, 4, 262_144, true, null, null, 0);
    try std.testing.expect(r1_tp4_novis.offload.can_fit);
    try std.testing.expect(r1_tp4_novis.host_embed);
    try std.testing.expect(r1_tp4_novis.auto_host_embed);
    try std.testing.expectEqual(@as(usize, 0), r1_tp4_novis.offload.moe_offload_vram_mb);
    try std.testing.expectEqual(@as(usize, 1), r1_tp4_novis.dspark_max_reqs);
    try std.testing.expectEqual(@as(usize, 262_144), r1_tp4_novis.sizing.max_seq_len);
    // Regression guard: resident weights (full_weights_per_rank) must bound max_fit_blks within VRAM budget.
    try std.testing.expect(r1_tp4_novis.sizing.blocks_per_visit >= 16_400);
    try std.testing.expect(r1_tp4_novis.sizing.blocks_per_visit <= 32_800);

    const r1_tp4_novis_b8 = resolveInkling2PlacementPlan(pack, mc, 4, 8176 * mib, 0.90, .int8_per32, .auto, 8, 262_144, true, null, null, 0);
    try std.testing.expect(r1_tp4_novis_b8.offload.can_fit);
    try std.testing.expect(r1_tp4_novis_b8.host_embed);
    try std.testing.expectEqual(@as(usize, 262_144), r1_tp4_novis_b8.sizing.max_seq_len);

    //    2b. vision ON + --speculator none: fits 100% resident MoE + 262K cleanly.
    const r1_tp4_vis_nospec = resolveInkling2PlacementPlan(pack, mc, 4, 8176 * mib, 0.90, .int8_per32, .none, 8, 262_144, false, null, null, 0);
    try std.testing.expect(r1_tp4_vis_nospec.offload.can_fit);
    try std.testing.expectEqual(@as(usize, 0), r1_tp4_vis_nospec.offload.moe_offload_vram_mb);
    try std.testing.expectEqual(@as(usize, 262_144), r1_tp4_vis_nospec.sizing.max_seq_len);
    try std.testing.expect(r1_tp4_vis_nospec.sizing.blocks_per_visit >= 16_400);
    try std.testing.expect(r1_tp4_vis_nospec.sizing.blocks_per_visit <= 32_800);

    //    2c. vision ON + DSpark: auto-enables host_embed and trims DSpark slots to 1 to maximize MoE pool.
    const r1_tp4_vis = resolveInkling2PlacementPlan(pack, mc, 4, 8176 * mib, 0.90, .int8_per32, .auto, 8, 262_144, false, null, null, 0);
    try std.testing.expect(r1_tp4_vis.offload.can_fit);
    try std.testing.expect(r1_tp4_vis.host_embed);
    try std.testing.expect(r1_tp4_vis.auto_host_embed);
    try std.testing.expectEqual(@as(usize, 1), r1_tp4_vis.dspark_max_reqs);
    try std.testing.expect(r1_tp4_vis.offload.moe_offload_vram_mb >= 512);
    try std.testing.expectEqual(@as(usize, 262_144), r1_tp4_vis.sizing.max_seq_len);

    // 3. 8 GiB GPUs (gfx1011 V520 TP=2) --no-vision: auto-enables host_embed for larger MoE VRAM pool + 262K at seqs=4.
    var pack_tp2 = pack;
    pack_tp2.dense_i8_bytes = 385 * mib;
    const r1_tp2 = resolveInkling2PlacementPlan(pack_tp2, mc, 2, 8176 * mib, 0.90, .int8_per32, .auto, 4, 262_144, true, null, null, 0);
    try std.testing.expect(r1_tp2.offload.can_fit);
    try std.testing.expect(r1_tp2.host_embed);
    try std.testing.expectEqual(@as(usize, 1), r1_tp2.dspark_max_reqs);
    try std.testing.expect(r1_tp2.offload.moe_offload_vram_mb >= 512);
    try std.testing.expectEqual(@as(usize, 262_144), r1_tp2.sizing.max_seq_len);

    //    3b. TP=2 at seqs=8 with auto seq_len still fits cleanly via bounded context + MoE offload.
    const r1_tp2_b8 = resolveInkling2PlacementPlan(pack_tp2, mc, 2, 8176 * mib, 0.90, .int8_per32, .auto, 8, null, true, null, null, 0);
    try std.testing.expect(r1_tp2_b8.offload.can_fit);
    try std.testing.expect(r1_tp2_b8.host_embed);
    try std.testing.expect(r1_tp2_b8.sizing.max_seq_len >= 4096);

    // 4. Explicit --no-host-embed is honored.
    const forced_dev = resolveInkling2PlacementPlan(pack, mc, 4, 8176 * mib, 0.90, .int8_per32, .auto, 1, 262_144, true, false, null, 0);
    try std.testing.expect(!forced_dev.host_embed);
    try std.testing.expect(!forced_dev.auto_host_embed);

    // 5. Bounded --ram-budget-mb reserves pinned host embeddings before allocating MoE/KV offload RAM.
    const tp2_bounded_ram = resolveInkling2PlacementPlan(pack_tp2, mc, 2, 8176 * mib, 0.90, .int8_per32, .none, 4, 262_144, true, true, null, 4096);
    try std.testing.expect(tp2_bounded_ram.offload.can_fit);
    try std.testing.expect(tp2_bounded_ram.host_embed);
    try std.testing.expect(883 + tp2_bounded_ram.offload.moe_offload_ram_mb + tp2_bounded_ram.offload.kv_offload_ram_mb <= 4096);

    const tp4_tight_ram_auto = resolveInkling2PlacementPlan(pack, mc, 4, 8176 * mib, 0.90, .int8_per32, .none, 4, 262_144, true, null, null, 512);
    try std.testing.expect(tp4_tight_ram_auto.offload.can_fit);
    try std.testing.expect(!tp4_tight_ram_auto.host_embed);

    const tp4_tight_ram_forced = resolveInkling2PlacementPlan(pack, mc, 4, 8176 * mib, 0.90, .int8_per32, .none, 4, 262_144, true, true, null, 512);
    try std.testing.expect(!tp4_tight_ram_forced.offload.can_fit);

    // 6. Offload pool sizing reserves offload prefill scratch near the VRAM threshold so explicit 262K stays within budget.
    const edge_vram = 6200 * mib;
    const edge_explicit = resolveInkling2PlacementPlan(pack_tp2, mc, 2, edge_vram, 0.90, .int8_per32, .none, 4, 262_144, true, true, null, 0);
    if (edge_explicit.offload.can_fit) {
        const edge_avail: u64 = @intFromFloat(@as(f64, @floatFromInt(edge_vram)) * 0.90);
        try std.testing.expectEqual(@as(usize, 262_144), edge_explicit.sizing.max_seq_len);
        const edge_blks = edge_explicit.sizing.blocks_per_visit * @max(@as(usize, 1), mc.fullAttnVisits());
        const edge_kv = @as(u64, edge_blks) * kv_conv_pager.bytesPerBlock(.int8_per32, mc.num_key_value_heads / 2, mc.head_dim, kv_conv_pager.BLOCK_SIZE);
        const edge_hr = computeInkling2RuntimeHeadroom(mc, .int8_per32, 2, 4, 0) + edge_explicit.extra_prefill_scratch_bytes;
        try std.testing.expect(edge_explicit.active_weights_per_rank + edge_hr + edge_kv <= edge_avail);
    }

    // 7. Occupancy-aware budget override clamps Inkling2 sizing to live-free VRAM (including 0 bytes without 32 GiB fallback).
    const full_32g_094 = resolveInkling2PlacementPlanWithBudget(pack, mc, 4, 32 * gib, 0.94, null, .int8_per32, .none, 8, null, true, null, null, 0);
    const occ_reduced = resolveInkling2PlacementPlanWithBudget(pack, mc, 4, 32 * gib, 0.94, 7200 * mib, .int8_per32, .none, 8, null, true, null, null, 0);
    try std.testing.expect(full_32g_094.offload.can_fit);
    try std.testing.expect(occ_reduced.sizing.blocks_per_visit <= full_32g_094.sizing.blocks_per_visit);
    const occ_zero = resolveInkling2PlacementPlanWithBudget(pack, mc, 4, 32 * gib, 0.94, 0, .int8_per32, .none, 8, null, true, null, null, 0);
    try std.testing.expect(!occ_zero.offload.can_fit);

    try std.testing.expectEqual(continuous_batch.SpeculatorMode.none, resolveInkling2ServeSpeculatorMode(.auto, true));
    try std.testing.expectEqual(continuous_batch.SpeculatorMode.none, resolveInkling2ServeSpeculatorMode(.dspark, true));
    try std.testing.expectEqual(continuous_batch.SpeculatorMode.auto, resolveInkling2ServeSpeculatorMode(.auto, false));
    try validateInkling2SpeculatorMode(.auto);
    try validateInkling2SpeculatorMode(.dspark);
    try validateInkling2SpeculatorMode(.none);
    try std.testing.expectError(error.UnsupportedSpeculator, validateInkling2SpeculatorMode(.dspine));
    try std.testing.expectError(error.UnsupportedSpeculator, validateInkling2SpeculatorMode(.dspine2));
    var disc_buf: [256]u8 = undefined;
    var disc_w = std.Io.Writer.Discarding.init(&disc_buf);
    try rejectUnsupportedDSpineServe(.auto, &disc_w.writer);
    try std.testing.expectError(error.UnsupportedSpeculator, rejectUnsupportedDSpineServe(.dspine, &disc_w.writer));
    try std.testing.expectError(error.UnsupportedSpeculator, rejectUnsupportedDSpineServe(.dspine2, &disc_w.writer));
}

test "deepseek41 host RAM OOM guard blocks unspillable overflow and budgets spill headroom" {
    const giB: u64 = 1024 * 1024 * 1024;
    // 64 GiB MemAvailable -> reserves 20% (12.8 GiB) -> ~51.2 GiB usable.
    // Requiring 12 GiB/rank × 8 ranks = 96 GiB without --spill-dir must fail fast.
    const oom = resolveDs41HostRamCheck(64 * giB, 0, 8, 12 * giB, 0, false);
    try std.testing.expect(!oom.ok);
    try std.testing.expectEqual(@as(u64, 96 * giB), oom.total_cold_bytes);
    try std.testing.expect(oom.per_rank_ram_mb > 0);

    // Same setup WITH --spill-dir passes and sets finite per_rank_ram_mb preserving headroom (not maxInt).
    const spill_ok = resolveDs41HostRamCheck(64 * giB, 0, 8, 12 * giB, 0, true);
    try std.testing.expect(spill_ok.ok);
    try std.testing.expect(spill_ok.per_rank_ram_mb <= (52 * 1024) / 8);

    // 500 GiB MemAvailable cleanly fits 6 GiB/rank × 8 = 48 GiB without spill and caps auto RAM at 400 GiB / 8 = 50 GiB.
    const roomy = resolveDs41HostRamCheck(500 * giB, 0, 8, 6 * giB, 0, false);
    try std.testing.expect(roomy.ok);
    try std.testing.expectEqual(@as(usize, 50 * 1024), roomy.per_rank_ram_mb);

    // Host embeddings subtract from usable RAM before MoE pager budget, even when --spill-dir is provided.
    const embed_oom = resolveDs41HostRamCheck(64 * giB, 10_000, 8, 1 * giB, 12 * giB, true);
    try std.testing.expect(!embed_oom.ok);
    const embed_fit = resolveDs41HostRamCheck(500 * giB, 20_480, 8, 1 * giB, 10_240 * 1024 * 1024, false);
    try std.testing.expect(embed_fit.ok);
    try std.testing.expectEqual(@as(usize, 1280), embed_fit.per_rank_ram_mb);
}

test "collectHalDevIndices maps nonzero physical --gpus selections to logical HAL ranks" {
    var topo = hal.TopologyInfo{
        .backend = .kfd_aql,
        .num_gpus = 2,
        .gpus = undefined,
    };
    topo.gpus[0] = .{ .dev_idx = 0, .gpu_id = 400, .drm_render_minor = 132, .simd_count = 144, .gfx_target = 103000, .location_id = 0, .vram_bytes = 32 * 1024 * 1024 * 1024 };
    topo.gpus[1] = .{ .dev_idx = 1, .gpu_id = 500, .drm_render_minor = 133, .simd_count = 144, .gfx_target = 103000, .location_id = 0, .vram_bytes = 32 * 1024 * 1024 * 1024 };
    var buf: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
    const devs = collectHalDevIndices(topo, 2, &buf);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, devs);
}

test "resolveGlimmerChunkFallback retries 1024 -> 512 -> 256 before shrinking auto context" {
    var mc = model_config.defaultsForArch(.muse_glimmer);
    mc.quant_format = .fractional_q4;
    const base_cfg = glimmer_types.EngineConfig{
        .max_seq_len = 262_144,
        .max_chunk = 1024,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
    };
    const br_256 = glimmer_types.estimateVramBreakdown(&mc, null, false, 0, .{
        .max_seq_len = 262_144,
        .max_chunk = 256,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
    });
    const br_1024 = glimmer_types.estimateVramBreakdown(&mc, null, false, 0, base_cfg);
    const Ctx = struct {
        mc: *const model_config.ModelConfig,
        avail_util: u64,
        avail_phys: u64,
        fn eval(ctx: @This(), cfg_try: glimmer_types.EngineConfig) anyerror!GlimmerPlacement {
            const w = glimmer_types.estimateWeightsVramBytes(ctx.mc, false);
            return resolveGlimmerPlacement(
                ctx.mc,
                w,
                w,
                false,
                false,
                0,
                cfg_try,
                false,
                ctx.avail_util,
                ctx.avail_phys,
            );
        }
    };
    // Headroom that fits full 262K only at chunk=256 (1024 and 512 both shrink auto max_seq).
    const sel_256 = try resolveGlimmerChunkFallback(base_cfg, false, Ctx{
        .mc = &mc,
        .avail_util = br_256.total_bytes,
        .avail_phys = br_1024.total_bytes + 64 * 1024 * 1024,
    }, Ctx.eval);
    try std.testing.expectEqual(@as(u32, 256), sel_256.chunk);
    try std.testing.expectEqual(@as(u32, 262_144), sel_256.placement.budget.max_seq);

    // Generous 22 GiB headroom picks chunk=1024 with full 262K context.
    const sel_1024 = try resolveGlimmerChunkFallback(base_cfg, false, Ctx{
        .mc = &mc,
        .avail_util = 22 * 1024 * 1024 * 1024,
        .avail_phys = 24 * 1024 * 1024 * 1024,
    }, Ctx.eval);
    try std.testing.expectEqual(@as(u32, 1024), sel_1024.chunk);
    try std.testing.expectEqual(@as(u32, 262_144), sel_1024.placement.budget.max_seq);
}

test "mistral5 KirKvO1 requiredMistral5PoolBlocks scales by active slots and shrinks concurrency" {
    var mc = model_config.defaultsForArch(.mistral5);
    mc.quant_format = .hi2_v6_1;
    const info = mistral5_weights.PackVramInfo{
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
    var m5_cfg = mistral5_engine.EngineConfig{
        .max_seq_len = 262_144,
        .max_chunk = 512,
        .max_active_seqs = 4,
        .kv_mode = .fp16,
        .kv_o1 = ko_on,
        .use_mtp = false,
    };
    const per_seq = ko_on.perSeqTier0Blocks(512);
    try std.testing.expectEqual(per_seq * 4, requiredMistral5PoolBlocks(m5_cfg, m5_cfg.max_seq_len));

    // Give enough VRAM for max_active_seqs=2 but NOT max_active_seqs=4.
    var cfg_2 = m5_cfg;
    cfg_2.max_active_seqs = 2;
    const br_2 = mistral5_engine.estimateVramBreakdown(&info, cfg_2, 4);
    const budget_fits_2 = br_2.total_bytes + 16 * 1024 * 1024;
    const br_4 = mistral5_engine.estimateVramBreakdown(&info, m5_cfg, 4);
    try std.testing.expect(budget_fits_2 < br_4.total_bytes);

    shrinkMistral5ForBudget(&info, &m5_cfg, 4, budget_fits_2, false);
    try std.testing.expectEqual(@as(usize, 2), m5_cfg.max_active_seqs);
    const fit_blks = mistral5_engine.computePoolBlocksForBudget(&info, m5_cfg, 4, budget_fits_2);
    try std.testing.expect(fit_blks >= requiredMistral5PoolBlocks(m5_cfg, m5_cfg.max_seq_len));
}

test "mistral5CanOffloadMoe enables hi2_v6 and fitq2 only when MoE shards are offloadable" {
    var mc = model_config.defaultsForArch(.mistral5);
    mc.quant_format = .fitq;
    const base = mistral5_weights.PackVramInfo{
        .mc = mc,
        .quant_mode = .fitq2,
        .weights_bytes_per_rank = 16 * 1024 * 1024 * 1024,
        .non_moe_weights_bytes_per_rank = 4 * 1024 * 1024 * 1024,
        .max_moe_page_bytes = 8 * 1024 * 1024,
        .n_gdp = 27,
        .n_dsa = 9,
        .n_moe = 36,
        .has_mtp = false,
        .has_vision = false,
        .vis_weights_bytes = 0,
    };
    try std.testing.expect(mistral5CanOffloadMoe(&base, base.weights_bytes_per_rank));

    var v6 = base;
    v6.quant_mode = .hi2_v6;
    try std.testing.expect(mistral5CanOffloadMoe(&v6, v6.weights_bytes_per_rank));

    var mxfp = base;
    mxfp.quant_mode = .mxfp4;
    try std.testing.expect(!mistral5CanOffloadMoe(&mxfp, mxfp.weights_bytes_per_rank));

    var no_moe = base;
    no_moe.n_moe = 0;
    try std.testing.expect(!mistral5CanOffloadMoe(&no_moe, no_moe.weights_bytes_per_rank));

    var zero_non_moe = base;
    zero_non_moe.non_moe_weights_bytes_per_rank = 0;
    try std.testing.expect(!mistral5CanOffloadMoe(&zero_non_moe, zero_non_moe.weights_bytes_per_rank));

    try std.testing.expect(!mistral5CanOffloadMoe(&base, base.non_moe_weights_bytes_per_rank));
}

test "inkling2PackSizingFromFitq2 preserves vision, DSpark MTP, and MoE sizing" {
    const fsz = inkling2_fitq2_loader.Fitq2PackSizing{
        .has_pack = true,
        .payload_bytes = 10_000,
        .vis_bytes = 610,
        .mtp_bytes = 606,
        .embed_bytes = 1000,
        .lm_head_bytes = 1000,
        .sharded_dense_bytes = 2000,
        .replicated_other_bytes = 500,
        .hi2_bytes = 4284,
        .dense_i8_bytes = 256,
        .has_dspark = true,
        .has_vision = true,
        .is_single_copy = true,
    };
    const ps = inkling2PackSizingFromFitq2(fsz);
    try std.testing.expect(ps.has_pack);
    try std.testing.expect(ps.has_dspark);
    try std.testing.expect(ps.is_single_copy);
    try std.testing.expectEqual(@as(u64, 610), ps.vis_bytes);
    try std.testing.expectEqual(@as(u64, 606), ps.mtp_bytes);
    try std.testing.expectEqual(@as(u64, 4284), ps.hi2_bytes);
    try std.testing.expectEqual(@as(u64, 1000), ps.embed_bytes);
    try std.testing.expectEqual(@as(u64, 1000), ps.lm_head_bytes);
}

test "accountInkling2V7NonMoeEntry and maxV7MoeBytesAcrossRanks match resident V7 budgeting" {
    var ps = Inkling2PackSizing{ .has_pack = true, .is_single_copy = true };
    const FakeDt = enum { bf16, f16, f32, u8 };
    // Dense plain8 blob: full decoded FP16 -> replicated_other_bytes (no raw subtraction), i8 -> dense_i8_bytes.
    accountInkling2V7NonMoeEntry(&ps, "model.llm.layers.0.attn.wq_du.hi2v7blob", 1024, FakeDt.u8, .{ .rows = 16, .cols = 128, .fp16_bytes = 4224, .i8_bytes = 2240 });
    // Embed plain8 blob: decoded FP16 -> embed_bytes, zero i8 shadow.
    accountInkling2V7NonMoeEntry(&ps, "model.llm.embed.hi2v7blob", 2048, FakeDt.u8, .{ .rows = 32, .cols = 128, .fp16_bytes = 8320, .i8_bytes = 4352 });
    // Unembed plain8 blob: decoded FP16 -> lm_head_bytes, i8 -> dense_i8_bytes.
    accountInkling2V7NonMoeEntry(&ps, "model.llm.unembed.hi2v7blob", 2048, FakeDt.u8, .{ .rows = 32, .cols = 128, .fp16_bytes = 8320, .i8_bytes = 4352 });
    // Native BF16 layer weight (wk_dv.weight): reserves 2x+128 promotion + I8 shadow in dense_i8_bytes.
    accountInkling2V7NonMoeEntry(&ps, "model.llm.layers.0.attn.wk_dv.weight", 4096, FakeDt.bf16, null);

    try std.testing.expectEqual(@as(u64, 0), ps.hi2_bytes);
    try std.testing.expectEqual(@as(u64, 8320), ps.embed_bytes);
    try std.testing.expectEqual(@as(u64, 8320), ps.lm_head_bytes);
    try std.testing.expectEqual(@as(u64, 4224 + 4096 * 2 + 128), ps.replicated_other_bytes);
    try std.testing.expectEqual(@as(u64, 2240 + 4352 + 4096 + 4096), ps.dense_i8_bytes);

    // Heterogeneous TP=2 ownership: rank 1 holds larger expert bytes than rank 0.
    const by_rank = [_]u64{ 192 * 1024, 512 * 1024 };
    try std.testing.expectEqual(@as(u64, 512 * 1024), maxV7MoeBytesAcrossRanks(&by_rank));
}

test "requiresTokenizerForServe rejects missing tokenizer for real weights and .fitq files" {
    try std.testing.expect(requiresTokenizerForServe(true, "/models/Qwen4-35B-A3B-FITQ2-3.75bpw"));
    try std.testing.expect(requiresTokenizerForServe(true, "/models/model.hix2pack"));
    try std.testing.expect(requiresTokenizerForServe(true, "/models/model.gguf"));
    try std.testing.expect(requiresTokenizerForServe(true, "/models/hf-safetensors-dir"));
    try std.testing.expect(requiresTokenizerForServe(true, null));
    try std.testing.expect(requiresTokenizerForServe(false, "/models/model.fitq"));
    try std.testing.expect(!requiresTokenizerForServe(false, null));
    try std.testing.expect(!requiresTokenizerForServe(false, "/tmp/synthetic.hix2pack"));
}

/// Computes the extra head-stage snapshot pools needed beyond the 5 rollback banks
/// already budgeted by `computeMtpVramExtra`, matching `MtpRankRuntime.init`'s formula.
pub fn computeQwen4PpHeadExtraSnapPools(max_active_seqs: usize) u64 {
    const max_slots: u64 = @max(@as(u64, 1), @as(u64, max_active_seqs));
    const min_pools: u64 = @max(@as(u64, 7), max_slots);
    const max_batch: u64 = @as(u64, @import("../model/qwen4/forward.zig").MAX_BANKED_VERIFY_BATCH);
    const capped: u64 = @min(max_slots, max_batch);
    const batched_pools: u64 = capped * 4;
    const total_pools: u64 = @max(min_pools, batched_pools);
    return total_pools -| 5;
}

/// Estimates `n_banks` `PpVerifyBankPool` arena bytes for a PP stage, including
/// `qsa_idx_k_ring` snapshots for all full-attention layers owned by that stage.
pub fn computeQwen4PpVerifyPoolBytes(
    mc: *const model_config.ModelConfig,
    st_non_kv_per_slot: u64,
    st_qsa: usize,
    n_banks: u64,
) u64 {
    if (n_banks == 0) return 0;
    const i_comp: u64 = @max(@as(u64, 1), @as(u64, mc.indexer_compress_ratio));
    const i_d: u64 = @as(u64, mc.indexer_head_dim);
    const qsa_ring_per_layer: u64 = std.mem.alignForward(u64, i_comp *| i_d *| 2, 256) +| 256;
    const per_pool: u64 = std.mem.alignForward(
        u64,
        @max(st_non_kv_per_slot +| (@as(u64, st_qsa) *| qsa_ring_per_layer), 64),
        256,
    ) +| 256;
    return (n_banks *| per_pool) +| 4096;
}

pub fn computeQwen4PpStageKvBlocks(
    stage_avail_vram: u64,
    stage_weights_bytes: u64,
    stage_scratch_bytes: u64,
    stage_non_kv_per_slot: u64,
    stage_kv_blk_bytes: u64,
    max_active_seqs: usize,
    num_blocks_per_seq: usize,
) error{OutOfMemory}!usize {
    const fixed = stage_weights_bytes +| stage_scratch_bytes +| (@as(u64, max_active_seqs) *| stage_non_kv_per_slot);
    if (fixed >= stage_avail_vram) return error.OutOfMemory;
    if (stage_kv_blk_bytes == 0 or num_blocks_per_seq == 0) return 0;
    const fit_blocks: usize = @intCast((stage_avail_vram - fixed) / stage_kv_blk_bytes);
    const desired = max_active_seqs * num_blocks_per_seq;
    // Fail closed rather than admitting more concurrent slots than the stage's KV pool can hold.
    if (fit_blocks < desired) return error.OutOfMemory;
    return desired;
}

test "computeQwen4PpStageKvBlocks fails closed when stage VRAM cannot hold full active slots" {
    const t = std.testing;
    // Stage without QSA layers returns 0 when fixed costs fit, and OOM when they exceed VRAM.
    try t.expectEqual(@as(usize, 0), try computeQwen4PpStageKvBlocks(1000, 100, 100, 10, 0, 4, 16));
    try t.expectError(error.OutOfMemory, computeQwen4PpStageKvBlocks(100, 80, 50, 10, 0, 1, 16));
    // Plenty of VRAM keeps full desired pool (4 * 16 = 64 blocks).
    try t.expectEqual(@as(usize, 64), try computeQwen4PpStageKvBlocks(2000, 100, 100, 50, 10, 4, 16));
    // Partial pool (30 blocks < 4 * 16 = 64 needed) fails closed to avoid mid-run OOM.
    try t.expectError(error.OutOfMemory, computeQwen4PpStageKvBlocks(500, 100, 50, 12, 10, 4, 16));
    // Cannot fit 1 sequence at max_seq_len -> OutOfMemory.
    try t.expectError(error.OutOfMemory, computeQwen4PpStageKvBlocks(350, 100, 50, 12, 10, 4, 16));
    // Fixed overhead exceeds VRAM -> OutOfMemory.
    try t.expectError(error.OutOfMemory, computeQwen4PpStageKvBlocks(100, 80, 50, 10, 10, 1, 16));
}

test "computeQwen4PpVerifyPoolBytes includes qsa_idx_k_ring snapshots" {
    const t = std.testing;
    var mc = model_config.ModelConfig{};
    mc.indexer_compress_ratio = 4;
    mc.indexer_head_dim = 128;
    const no_qsa = computeQwen4PpVerifyPoolBytes(&mc, 4096, 0, 7);
    const with_qsa = computeQwen4PpVerifyPoolBytes(&mc, 4096, 3, 7);
    const head_delta = computeQwen4PpVerifyPoolBytes(&mc, 4096, 3, 2);
    const ring_per_layer = std.mem.alignForward(u64, 4 * 128 * 2, 256) + 256;
    try t.expect(with_qsa > no_qsa);
    try t.expect(with_qsa >= no_qsa + 7 * 3 * ring_per_layer);
    try t.expect(head_delta < with_qsa);
    try t.expectEqual(@as(u64, 0), computeQwen4PpVerifyPoolBytes(&mc, 4096, 3, 0));
    try t.expectEqual(@as(u64, 2), computeQwen4PpHeadExtraSnapPools(1));
    try t.expectEqual(@as(u64, 3), computeQwen4PpHeadExtraSnapPools(2));
    try t.expectEqual(@as(u64, 11), computeQwen4PpHeadExtraSnapPools(4));
    try t.expectEqual(@as(u64, 27), computeQwen4PpHeadExtraSnapPools(8));
    try t.expectEqual(@as(u64, 27), computeQwen4PpHeadExtraSnapPools(16));
}

test "resolveEffectiveNvmeOffloadDir reconciles --nvme-offload and --moe-ssd-cache" {
    const t = std.testing;
    const io = t.io;
    try t.expect((try resolveEffectiveNvmeOffloadDir(io, null, null)) == null);
    try t.expectError(error.ConflictingNvmeOffloadDirs, resolveEffectiveNvmeOffloadDir(io, "/tmp/a", "/tmp/b"));
    const tmp = try util_mod.common.createPrivateTmpDir(t.allocator, "hix2_nvme_cli");
    defer {
        if (t.allocator.dupeSentinel(u8, tmp, 0)) |z| {
            defer t.allocator.free(z);
            util_mod.common.rmdirZ(z.ptr);
        } else |_| {}
        t.allocator.free(tmp);
    }
    const got = (try resolveEffectiveNvmeOffloadDir(io, null, tmp)).?;
    try t.expectEqualStrings(tmp, got);
    const same = (try resolveEffectiveNvmeOffloadDir(io, tmp, tmp)).?;
    try t.expectEqualStrings(tmp, same);
}

test "resolveSpotlightHeadPath handles explicit forwarding, auto-detection, and PP/mode rejection" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);
    const pack_path = try std.fmt.allocPrint(a, "{s}/model.hix2pack", .{dir_path});
    defer a.free(pack_path);
    const sibling_sh = try std.fmt.allocPrint(a, "{s}/spotlight_head.safetensors", .{dir_path});
    defer a.free(sibling_sh);

    // No sibling file and no explicit path -> null.
    var none_res = try resolveSpotlightHeadPath(a, io, null, pack_path, true);
    defer none_res.deinit(a);
    try t.expect(none_res.path == null);
    try t.expect(none_res.owned_auto == null);

    // Create sibling spotlight_head.safetensors and verify auto-detection + disabled gating.
    try tmp.dir.writeFile(io, .{ .sub_path = "spotlight_head.safetensors", .data = "stub" });
    var auto_res = try resolveSpotlightHeadPath(a, io, null, pack_path, true);
    defer auto_res.deinit(a);
    try t.expect(auto_res.path != null);
    try t.expect(auto_res.owned_auto != null);
    try t.expectEqualStrings(sibling_sh, auto_res.path.?);

    var disabled_res = try resolveSpotlightHeadPath(a, io, null, pack_path, false);
    defer disabled_res.deinit(a);
    try t.expect(disabled_res.path == null);
    try t.expect(disabled_res.owned_auto == null);

    // Explicit path forwards verbatim without allocating an auto-detected copy.
    const explicit = "/custom/path/spotlight_head.safetensors";
    var exp_res = try resolveSpotlightHeadPath(a, io, explicit, pack_path, true);
    defer exp_res.deinit(a);
    try t.expectEqualStrings(explicit, exp_res.path.?);
    try t.expect(exp_res.owned_auto == null);

    // PP != 1 and unsupported mode rejection fail closed for both --spotlight and --spotlight-head.
    var buf: [512]u8 = undefined;
    var bw = std.Io.Writer.fixed(&buf);
    try rejectSpotlightForPp(false, null, "mistral5", 2, &bw);
    try rejectSpotlightForPp(false, null, "muse_glimmer", 2, &bw);
    try t.expectError(error.InvalidArgs, rejectSpotlightForPp(true, null, "mistral5", 2, &bw));
    try t.expect(std.mem.indexOf(u8, bw.buffered(), "mistral5 PP=2") != null);
    bw = std.Io.Writer.fixed(&buf);
    try t.expectError(error.InvalidArgs, rejectSpotlightForPp(false, explicit, "muse_glimmer", 2, &bw));
    try t.expect(std.mem.indexOf(u8, bw.buffered(), "muse_glimmer PP=2") != null);
    bw = std.Io.Writer.fixed(&buf);
    try t.expectError(error.InvalidArgs, rejectSpotlightForUnsupportedMode(false, explicit, "mistral5 TP>1; use TP=1", &bw));
    try t.expect(std.mem.indexOf(u8, bw.buffered(), "mistral5 TP>1") != null);
    bw = std.Io.Writer.fixed(&buf);
    try t.expectError(error.InvalidArgs, rejectSpotlightForUnsupportedMode(true, null, "muse_glimmer --kv-o1 on", &bw));
    try t.expect(std.mem.indexOf(u8, bw.buffered(), "muse_glimmer --kv-o1 on") != null);
}

test {
    std.testing.refAllDecls(chunk_policy);
    std.testing.refAllDecls(continuous_batch);
    std.testing.refAllDecls(lfm3_engine);
    std.testing.refAllDecls(mistral5_engine);
    std.testing.refAllDecls(qwen4_runner.Qwen4Engine);
    std.testing.refAllDecls(@import("../model/qwen4/mtp.zig"));
    std.testing.refAllDecls(live_autotune);
    _ = runModernBertServe;
    _ = runAceMusicServe;
    std.testing.refAllDecls(modernbert_engine);
}

const AceMusicStubEngine = struct {
    fn enqueue(_: *anyopaque, _: []const u32, _: []@import("../server/multimodal_decode.zig").DecodedImage, _: @import("../server/openai_anthropic.zig").SamplingParams, _: ?u32) anyerror!u64 {
        return error.UnsupportedModelArchitecture;
    }
    fn cancelRequest(_: *anyopaque, _: u64) bool {
        return false;
    }
    fn step(_: *anyopaque) anyerror!bool {
        return false;
    }
    fn takeDeltas(_: *anyopaque, _: std.mem.Allocator) anyerror![]backend_mod.TokenDelta {
        return &.{};
    }
    fn hasActiveWork(_: *const anyopaque) bool {
        return false;
    }
    fn snapshotMetrics(_: *const anyopaque) @import("../server/openai_anthropic.zig").EngineMetricsSnapshot {
        return .{};
    }
    fn modelInfo(_: *const anyopaque) backend_mod.ModelInfo {
        return .{ .max_seq_len = 0, .is_audio_gen = true };
    }
    fn clearRadixCache(_: *anyopaque) void {}

    const vtable = backend_mod.EngineBackend.VTable{
        .enqueue = enqueue,
        .cancelRequest = cancelRequest,
        .step = step,
        .takeDeltas = takeDeltas,
        .hasActiveWork = hasActiveWork,
        .snapshotMetrics = snapshotMetrics,
        .modelInfo = modelInfo,
        .clearRadixCache = clearRadixCache,
    };

    fn backend(self: *AceMusicStubEngine) backend_mod.EngineBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }
};

/// Returns true when `model_dir/config.json` exists and declares an `ACE-Music` `model_type`.
pub fn isAceMusicModelDir(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, model_dir, "/");
    if (trimmed.len == 0) return false;
    const cfg_path = std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed}) catch return false;
    defer allocator.free(cfg_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024)) catch return false;
    defer allocator.free(bytes);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const mt = parsed.value.object.get("model_type") orelse return false;
    if (mt != .string) return false;
    return std.mem.eql(u8, mt.string, "ace_music_v1_flash") or
        std.mem.eql(u8, mt.string, "ace_music") or
        std.mem.eql(u8, mt.string, "ace_step");
}

pub fn buildAceMusicServerConfig(
    served_model_name: []const u8,
    ace_pipe: *const ace_music.pipeline.AceMusicPipeline,
) io_uring_http.ServerConfig {
    return .{
        .max_conns = io_uring_http.MAX_CONNS,
        .max_header_bytes = io_uring_http.MAX_HEADER_BYTES,
        .max_body_bytes = io_uring_http.MAX_BODY_BYTES,
        .served_model_name = served_model_name,
        .ace_music_pipe = ace_pipe,
    };
}

/// CPU-only `hix2 serve` path for `ACE-Music-V1-Flash` model directories; populates
/// `ServerConfig.ace_music_pipe` so `POST /v1/audio/generations` executes end-to-end.
pub fn runAceMusicServe(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    serve_host: []const u8,
    serve_port: u16,
    served_model_name_opt: ?[]const u8,
    out: anytype,
) !void {
    var bundle = try ace_music.loader.loadConfigAndWeights(allocator, io, model_dir);
    defer bundle.deinit();
    const pipe = try bundle.pipelineView();
    const model_name = served_model_name_opt orelse "ace-music-v1-flash";
    const srv_cfg = buildAceMusicServerConfig(model_name, &pipe);
    var stub = AceMusicStubEngine{};
    try out.print(
        "[hix2-serve] ACE-Music loaded ({d} Hz, {d} ch, {d} layers) serving /v1/audio/generations as '{s}'\n",
        .{ bundle.cfg.sample_rate, bundle.cfg.audio_channels, bundle.cfg.num_hidden_layers, model_name },
    );
    try out.flush();
    try serveHttpLoop(allocator, serve_host, serve_port, stub.backend(), null, srv_cfg, out);
}

test "isAceMusicModelDir and buildAceMusicServerConfig wire ServerConfig.ace_music_pipe" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const ace_cfg_json =
        \\{"model_type":"ace_music_v1_flash","sample_rate":8000,"audio_channels":2,"latent_dim":4,"latent_downsample_factor":400,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"head_dim":4,"intermediate_size":8,"patch_size":2,"text_embed_dim":4,"max_duration_sec":2.0,"num_inference_steps":2}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = ace_cfg_json });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    try std.testing.expect(isAceMusicModelDir(allocator, io, dir_path));
    try std.testing.expect(!isAceMusicModelDir(allocator, io, "/nonexistent/hix2/ace"));

    // Build a real pipeline view and confirm buildAceMusicServerConfig populates ace_music_pipe.
    const cfg_parsed = try ace_music.config.AceMusicConfig.parseFromJson(allocator, ace_cfg_json);
    const st_bytes = try ace_music.loader.buildSyntheticSafetensorsAlloc(allocator, &cfg_parsed, "", .f16, true, 5);
    defer allocator.free(st_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st_bytes });

    var bundle = try ace_music.loader.loadConfigAndWeights(allocator, io, dir_path);
    defer bundle.deinit();
    const pipe = try bundle.pipelineView();
    const sc = buildAceMusicServerConfig("ace-test", &pipe);
    try std.testing.expect(sc.ace_music_pipe != null);
    try std.testing.expectEqualStrings("ace-test", sc.served_model_name);
    var stub = AceMusicStubEngine{};
    const mi = stub.backend().modelInfo();
    try std.testing.expect(mi.is_audio_gen);
    try std.testing.expectEqual(@as(usize, 0), mi.max_seq_len);

    // Non-ACE config.json returns false.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\"}" });
    try std.testing.expect(!isAceMusicModelDir(allocator, io, dir_path));
}

test "resolveHostVisionPlacement prefers VRAM when resident and RAM when offloaded" {
    try std.testing.expect(!resolveHostVisionPlacement(null, false, true));
    try std.testing.expect(!resolveHostVisionPlacement(null, false, false));
    try std.testing.expect(resolveHostVisionPlacement(null, true, true));
    try std.testing.expect(!resolveHostVisionPlacement(null, true, false));
    // Explicit flags always win
    try std.testing.expect(resolveHostVisionPlacement(true, false, false));
    try std.testing.expect(!resolveHostVisionPlacement(false, true, true));
}
