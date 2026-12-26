//! DeepSeek-V4.1-Flash continuous-batching `EngineBackend` for Metal / ROCm.
//!
//! Uses resident per-layer `VramArena` weights (`DeepSeek41Weights`), a shared
//! scratch `Runner`, and per-slot `KvState` (SWA-128 window + compressed
//! `main_kv`/`index_k` cache). Supports greedy on-GPU argmax and host
//! temperature/top-k/top-p sampling, plus exact continuation prefix reuse.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const spec = @import("../../spec/spec.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const engram_mod = @import("engram.zig");
const ds41_cfg = @import("config.zig");
const mla_kvstream = @import("mla_kvstream.zig");
const mtp_mod = @import("mtp.zig");
const ds41_weights = @import("weights.zig");
const ds41_runner = @import("runner.zig");

pub const max_batch_slots: usize = 64;

pub fn maxBatchSlotsFor(
    target_spec: arch_spec.ArchSpec,
    mc: *const model_config.ModelConfig,
    active_elem_bytes: ?u32,
    vram_ring_budget_bytes: u64,
) usize {
    return @min(max_batch_slots, mla_kvstream.deriveMaxBatchSlots(target_spec, mc, active_elem_bytes, vram_ring_budget_bytes));
}

pub const EngineConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    max_active_seqs: usize = 4,
    prefill_nax_min_m: u32 = 16,
    nax_row_chunk: u32 = 5120,
    allow_no_engram: bool = false,
    moe_offload_pct: ?u8 = null,
    tokenizer_path: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
    mtp_steps: spec.MtpStepsMode = .auto,
    served_model_name: []const u8 = "deepseek41",
    host_embed: bool = false,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    kv_resident_tokens: u32 = 0,
    kv_i8: bool = false,
    enforce_zero_eager_decode: bool = false,
};

const WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    slot_idx: usize,
    kv: ds41_runner.KvState,
    ngram: engram_mod.NgramHashState = undefined,
    mtp_kv: ?mtp_mod.MtpKvState = null,
    mtp_kv_peers: [abi.HIX2_TP_MAX_WORLD]?mtp_mod.MtpKvState = @splat(null),
    spec_sched: spec.AdaptiveSpecSchedule = .{},
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    orig_prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
    cached_prompt_tokens: usize = 0,
    pending_first_tok: ?u32 = null,
    prng_state: u64 = 0x517cc1b727220a95,
    draft_prng_state: u64 = 0x9e3779b97f4a7c15,
    last_used: u64 = 0,
};

pub const DeepSeek41Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    w_ranks: []ds41_weights.DeepSeek41Weights,
    w: *ds41_weights.DeepSeek41Weights,
    rn: ds41_runner.Runner,
    mtp_rt: ?mtp_mod.MtpRuntime = null,
    prompt_tail: ?ds41_cfg.PromptTailPlan = null,
    logits_host: []f32,
    draft_logits_host: []f32 = &.{},
    verify_logits_host: []f32 = &.{},
    verify_scratch: spec.VerifyScratch = .{},
    spec_prior: spec.SpecPriorTracker = .{},
    disk_paths: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null),

    slots: []Slot,
    waiting: std.ArrayList(WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    tick: u64 = 1,
    pf_cursor: usize = 0,
    rr_cursor: usize = 0,
    last_step_was_prefill: bool = false,
    mtp_prof: bool = false,
    eos: backend_mod.EosSet = .{},

    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_mtp_drafted: u64 = 0,
    total_mtp_accepted: u64 = 0,
    total_mtp_verify_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        model_dir: []const u8,
        mc_in: model_config.ModelConfig,
        cfg: EngineConfig,
        out_log: anytype,
    ) !*DeepSeek41Engine {
        return initEx(allocator, io, device, null, &.{0}, q, sig, hsaco_dir, mem_kind, model_dir, mc_in, cfg, out_log);
    }

    pub fn initEx(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        topo_opt: ?hal.TopologyInfo,
        dev_indices: []const u32,
        q0_opt: ?hal.QueueHandle,
        sig0_opt: ?*hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        model_path: []const u8,
        mc_in: model_config.ModelConfig,
        cfg: EngineConfig,
        out_log: anytype,
    ) !*DeepSeek41Engine {
        if (dev_indices.len == 0 or dev_indices.len > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;
        const eng = try allocator.create(DeepSeek41Engine);
        errdefer allocator.destroy(eng);

        var mc = mc_in;
        if (mc.arch != .deepseek41) return error.UnsupportedModelArchitecture;
        const backend_kind: hal.BackendKind = if (topo_opt) |tp| tp.backend else if (device.gfxTarget(dev_indices[0]) == hal.METAL_GFX_TARGET) .metal else .kfd_aql;
        ds41_runner.validateRunnerConfigEx(&mc, cfg.allow_no_engram, backend_kind) catch |err| {
            if (err == error.UnsupportedEngramLayers) {
                try out_log.print("Error: deepseek41 checkpoint sets engram_layer_mask=0x{x} (Engram layers unsupported yet); pass --allow-no-engram to run body-only\n", .{mc.engram_layer_mask});
            } else if (err == error.UnsupportedQuantMethod) {
                try out_log.print("Error: deepseek41 quant={s} unsupported on {s} backend\n", .{ @tagName(mc.quant_format), @tagName(backend_kind) });
            } else {
                try out_log.print("Error: deepseek41 checkpoint geometry unsupported ({s})\n", .{@errorName(err)});
            }
            return err;
        };

        const tp_world: u32 = @intCast(dev_indices.len);
        const w_ranks = try allocator.alloc(ds41_weights.DeepSeek41Weights, tp_world);
        errdefer allocator.free(w_ranks);
        var loaded_ranks: usize = 0;
        var disk_paths: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null);
        errdefer {
            for (w_ranks[0..loaded_ranks]) |*wr| wr.deinit();
            for (disk_paths) |dp| if (dp) |p| allocator.free(p);
        }

        const want_offload = (cfg.moe_offload_vram_mb > 0);
        const load_opts = ds41_weights.LoadOptions{
            .allow_no_engram = cfg.allow_no_engram,
            .tokenizer_path = cfg.tokenizer_path,
            .speculator_mode = cfg.speculator_mode,
            .moe_offload_pct = cfg.moe_offload_pct,
            .host_embed = cfg.host_embed,
        };
        var rank_ocfgs: [abi.HIX2_TP_MAX_WORLD]?expert_pager.MoeOffloadConfig = @splat(null);
        for (dev_indices, 0..) |dev_i, ri| {
            if (want_offload) {
                if (cfg.moe_offload_disk_path) |dp| {
                    disk_paths[ri] = try std.fmt.allocPrint(allocator, "{s}.ds41.r{d}.swap", .{ dp, ri });
                }
                rank_ocfgs[ri] = .{
                    .dev_idx = dev_i,
                    .vram_kind = mem_kind,
                    .vram_budget_mb = cfg.moe_offload_vram_mb,
                    .ram_budget_mb = cfg.moe_offload_ram_mb,
                    .disk_path = disk_paths[ri],
                };
            }
        }

        // TP>1 on GPU backends: load every rank concurrently. Each rank touches only its own
        // device (per-device staging/SDMA), shared transfer queues are created up front, and the
        // per-rank safetensors reads overlap, so wall-clock load drops from sum(ranks) to
        // max(rank). Per-rank load logs go straight to stderr (std.debug.print locks).
        // HIX2_DS41_SERIAL_LOAD=1 restores the sequential loop.
        const parallel_load = tp_world > 1 and backend_kind != .metal and backend_kind != .cpu and
            !(if (util.env.getSlice("HIX2_DS41_SERIAL_LOAD")) |v| std.mem.eql(u8, v, "1") else false);
        if (parallel_load) {
            // Create every device's transfer queues/modules before the rank threads start. KfdAql
            // appends blit queues and modules to shared lists under its mutex, but dispatch reads
            // those lists without it, so creation must not overlap another rank's uploads.
            // The warm-up buffer is plain device VRAM (`.device_cached`, never CPU-mapped, unlike
            // `.host_vram_bar`), so neither copy can bypass the transfer engines: the H2D warms the
            // H2D path (SDMA or blit) and the small D2H always takes the blit path, so the blit
            // queue exists even when H2D uses SDMA or a later allocation falls back to unmapped VRAM.
            {
                var warm_bytes: [4096]u8 = @splat(0);
                for (dev_indices) |dev_i| {
                    const wb = try device.allocMem(dev_i, warm_bytes.len, .device_cached);
                    defer device.freeMem(wb);
                    try device.copyH2D(wb, 0, &warm_bytes);
                    try device.copyD2H(&warm_bytes, wb, 0);
                }
            }
            const RankLoad = struct {
                allocator: std.mem.Allocator,
                io: std.Io,
                device: hal.DeviceHAL,
                dev_i: u32,
                mem_kind: hal.MemKind,
                model_path: []const u8,
                mc: model_config.ModelConfig,
                tp_world: u32,
                rank: u32,
                ocfg: ?expert_pager.MoeOffloadConfig,
                opts: ds41_weights.LoadOptions,
                log: LockedStderrLog = .{},
                result: ?ds41_weights.DeepSeek41Weights = null,
                err: ?anyerror = null,

                fn run(self: *@This()) void {
                    self.result = ds41_weights.loadFromPathEx(
                        self.allocator,
                        self.io,
                        self.device,
                        self.dev_i,
                        self.mem_kind,
                        self.model_path,
                        self.mc,
                        self.tp_world,
                        self.rank,
                        self.ocfg,
                        self.opts,
                        self.log,
                    ) catch |e| blk: {
                        self.err = e;
                        break :blk null;
                    };
                }
            };
            var jobs: [abi.HIX2_TP_MAX_WORLD]RankLoad = undefined;
            var threads: [abi.HIX2_TP_MAX_WORLD]?std.Thread = @splat(null);
            for (dev_indices, 0..) |dev_i, ri| {
                jobs[ri] = .{
                    .allocator = allocator,
                    .io = io,
                    .device = device,
                    .dev_i = dev_i,
                    .mem_kind = mem_kind,
                    .model_path = model_path,
                    .mc = mc,
                    .tp_world = tp_world,
                    .rank = @intCast(ri),
                    .ocfg = rank_ocfgs[ri],
                    .opts = load_opts,
                };
            }
            for (0..tp_world) |ri| {
                threads[ri] = std.Thread.spawn(.{ .stack_size = 64 * 1024 * 1024 }, RankLoad.run, .{&jobs[ri]}) catch blk: {
                    jobs[ri].run();
                    break :blk null;
                };
            }
            for (0..tp_world) |ri| if (threads[ri]) |t| t.join();
            var first_err: ?anyerror = null;
            for (0..tp_world) |ri| {
                if (jobs[ri].err) |e| {
                    if (first_err == null) first_err = e;
                }
            }
            if (first_err) |e| {
                for (0..tp_world) |ri| if (jobs[ri].result) |*wr| wr.deinit();
                return e;
            }
            for (0..tp_world) |ri| {
                w_ranks[ri] = jobs[ri].result.?;
                loaded_ranks += 1;
            }
        } else for (dev_indices, 0..) |dev_i, ri| {
            const rank_ocfg = rank_ocfgs[ri];
            w_ranks[ri] = try ds41_weights.loadFromPathEx(
                allocator,
                io,
                device,
                dev_i,
                mem_kind,
                model_path,
                mc,
                tp_world,
                @intCast(ri),
                rank_ocfg,
                load_opts,
                out_log,
            );
            loaded_ranks += 1;
        }

        var w_ptrs: [abi.HIX2_TP_MAX_WORLD]*ds41_weights.DeepSeek41Weights = undefined;
        for (0..tp_world) |ri| w_ptrs[ri] = &w_ranks[ri];

        const eff_kv_ring: u32 = if (backend_kind != .metal and backend_kind != .cpu) cfg.kv_resident_tokens else 0;
        const eff_kv_i8: bool = (eff_kv_ring == 0) and (backend_kind != .metal and backend_kind != .cpu) and switch (util.env.getDsv41KvI8Mode()) {
            .on => true,
            .off => false,
            .auto => cfg.kv_i8,
        };
        const rcfg = ds41_runner.RunnerConfig{
            .max_seq_len = cfg.max_seq_len,
            .max_chunk = cfg.max_chunk,
            .prefill_nax_min_m = cfg.prefill_nax_min_m,
            .nax_row_chunk = cfg.nax_row_chunk,
            .allow_no_engram = cfg.allow_no_engram,
            .kv_resident_tokens = eff_kv_ring,
            .kv_i8 = eff_kv_i8,
            .enforce_zero_eager_decode = cfg.enforce_zero_eager_decode and (backend_kind != .metal and backend_kind != .cpu),
        };
        var rn = try ds41_runner.Runner.initEx(
            allocator,
            io,
            device,
            topo_opt,
            dev_indices,
            q0_opt,
            sig0_opt,
            hsaco_dir,
            mem_kind,
            w_ptrs[0..tp_world],
            rcfg,
        );
        errdefer rn.deinit();

        var mtp_rt_opt: ?mtp_mod.MtpRuntime = null;
        errdefer if (mtp_rt_opt) |*mr| mr.deinit();
        if (w_ranks[0].mtp) |*mw| {
            var peer_inits: [abi.HIX2_TP_MAX_WORLD]mtp_mod.MtpPeerInit = undefined;
            var n_peers: usize = 0;
            if (mw.ep_world > 1) {
                for (1..tp_world) |ri| {
                    const p_mw = if (w_ranks[ri].mtp) |*pm| pm else return error.MissingMtpWeights;
                    const p_rk = &rn.ranks[ri];
                    peer_inits[n_peers] = .{
                        .dev_idx = dev_indices[ri],
                        .q = p_rk.q,
                        .sig = p_rk.sig_ptr,
                        .mw = p_mw,
                        .bk = .{
                            .embed_gather = p_rk.k.embed_gather,
                            .rmsnorm = p_rk.k.rmsnorm,
                            .mhc_gates_p1 = p_rk.k.mhc_gates_p1,
                            .mhc_gates_p2 = p_rk.k.mhc_gates_p2,
                            .mhc_pre_mix = p_rk.k.mhc_pre_mix,
                            .mhc_combine = p_rk.k.mhc_combine,
                            .mhc_collapse = p_rk.k.mhc_collapse,
                            .rope_partial = p_rk.k.rope_partial,
                            .strided_copy_2d = p_rk.k.strided_copy_2d,
                            .copy_rows = p_rk.k.copy_rows,
                            .router_p1 = p_rk.k.router_p1,
                            .router_p2 = p_rk.k.router_p2,
                            .clamped_swiglu = p_rk.k.clamped_swiglu,
                            .moe_accum = p_rk.k.moe_accum,
                            .dense_bf16_gemv = p_rk.k.dense_bf16_gemv,
                            .argmax_f32 = p_rk.k.argmax_f32,
                            .argmax_pair_f32 = p_rk.k.argmax_pair_f32,
                            .ep_filter_routes = p_rk.k.ds41_ep_filter_routes,
                        },
                    };
                    n_peers += 1;
                }
            }
            mtp_rt_opt = try mtp_mod.MtpRuntime.initEx(
                allocator,
                io,
                device,
                dev_indices[0],
                rn.ranks[0].q,
                rn.ranks[0].sig_ptr,
                hsaco_dir,
                mem_kind,
                w_ranks[0].mc,
                mw,
                rn.baseKernels(),
                cfg.max_chunk,
                peer_inits[0..n_peers],
                if (mw.ep_world > 1) (if (rn.tp_group) |*tp| tp else null) else null,
                w_ranks[0].tp_plan.head_sharded,
                w_ranks[0].tp_plan.head_vocab_local,
            );
            mtp_rt_opt.?.setRdnaMode(backend_kind != .metal and backend_kind != .cpu);
            mtp_rt_opt.?.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode and (backend_kind != .metal and backend_kind != .cpu);
        }

        const logits_host = try allocator.alloc(f32, w_ranks[0].mc.vocab_size);
        errdefer allocator.free(logits_host);
        var draft_logits_host: []f32 = &.{};
        errdefer if (draft_logits_host.len > 0) allocator.free(draft_logits_host);
        var verify_logits_host: []f32 = &.{};
        errdefer if (verify_logits_host.len > 0) allocator.free(verify_logits_host);
        if (w_ranks[0].mtp) |*mw| {
            draft_logits_host = try allocator.alloc(f32, @as(usize, mw.block_size) * w_ranks[0].mc.vocab_size);
            verify_logits_host = try allocator.alloc(f32, (@as(usize, mw.block_size) + 1) * w_ranks[0].mc.vocab_size);
        }

        const n_slots = @max(@as(usize, 1), @min(cfg.max_active_seqs, max_batch_slots));
        const slots = try allocator.alloc(Slot, n_slots);
        errdefer allocator.free(slots);
        var slots_inited: usize = 0;
        errdefer {
            for (slots[0..slots_inited]) |*sl| {
                for (&sl.mtp_kv_peers) |*pk| {
                    if (pk.*) |*mk| mk.deinit(device);
                }
                if (sl.mtp_kv) |*mk| mk.deinit(device);
                sl.ngram.deinit();
                sl.history.deinit(allocator);
                sl.kv.deinit(device);
            }
        }
        for (slots, 0..) |*sl, i| {
            var mtp_kv_opt: ?mtp_mod.MtpKvState = if (w_ranks[0].mtp) |*mw|
                try mtp_mod.MtpKvState.init(device, dev_indices[0], mem_kind, &w_ranks[0].mc, mw.stages.len, mw.n_taps)
            else
                null;
            errdefer if (mtp_kv_opt) |*mk| mk.deinit(device);
            var mtp_kv_peers: [abi.HIX2_TP_MAX_WORLD]?mtp_mod.MtpKvState = @splat(null);
            errdefer for (&mtp_kv_peers) |*pk| {
                if (pk.*) |*mk| mk.deinit(device);
            };
            if (w_ranks[0].mtp) |*mw| {
                if (mw.ep_world > 1) {
                    for (1..tp_world) |ri| {
                        mtp_kv_peers[ri - 1] = try mtp_mod.MtpKvState.init(device, dev_indices[ri], mem_kind, &w_ranks[ri].mc, mw.stages.len, mw.n_taps);
                    }
                }
            }
            sl.* = .{
                .slot_idx = i,
                .kv = try ds41_runner.KvState.initEx(device, dev_indices, mem_kind, &w_ranks[0].mc, rcfg),
                .ngram = engram_mod.NgramHashState.init(allocator),
                .mtp_kv = mtp_kv_opt,
                .mtp_kv_peers = mtp_kv_peers,
            };
            slots_inited += 1;
        }

        const mtp_prof = if (std.c.getenv(util.env.Names.mtp_prof)) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else
            false;
        var prompt_tail: ?ds41_cfg.PromptTailPlan = null;
        if (util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_prompt_tail) orelse "0")) {
            if (backend_kind == .kfd_aql and w_ranks[0].quant_mode == .hi2_v6) {
                const draft_block = if (mtp_rt_opt) |mr| mr.mw.block_size else 0;
                prompt_tail = ds41_cfg.PromptTailPlan.forModel(&w_ranks[0].mc, draft_block);
            }
            if (prompt_tail) |plan| {
                try out_log.print("[dsv41-prefill] prompt-tail enabled: prefix layers={d}, full tail >= {d} tokens\n", .{ plan.prefix_layers, plan.full_tail_rows });
            } else {
                try out_log.print("[dsv41-prefill] prompt-tail unavailable for this model or backend\n", .{});
            }
        }
        eng.* = .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .w_ranks = w_ranks,
            .w = &w_ranks[0],
            .rn = rn,
            .mtp_rt = mtp_rt_opt,
            .prompt_tail = prompt_tail,
            .logits_host = logits_host,
            .draft_logits_host = draft_logits_host,
            .verify_logits_host = verify_logits_host,
            .mtp_prof = mtp_prof,
            .verify_scratch = .{},
            .spec_prior = .{},
            .disk_paths = disk_paths,
            .slots = slots,
        };
        for (0..tp_world) |ri| {
            eng.rn.ranks[ri].w = &eng.w_ranks[ri];
        }
        rebindMtpTpGroup(&eng.mtp_rt, &eng.rn);
        if (mc.eosTokenSlice().len > 0) eng.eos.set(mc.eosTokenSlice());
        return eng;
    }

    fn rebindMtpTpGroup(mtp_rt_opt: *?mtp_mod.MtpRuntime, rn: *ds41_runner.Runner) void {
        if (mtp_rt_opt.*) |*mr| {
            if (mr.mw.ep_world > 1) {
                mr.tp_group = if (rn.tp_group) |*tp| tp else null;
            }
        }
    }

    pub fn deinit(self: *DeepSeek41Engine) void {
        for (self.waiting.items) |wr| self.allocator.free(wr.prompt_tokens);
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| {
            for (&sl.mtp_kv_peers) |*pk| {
                if (pk.*) |*mk| mk.deinit(self.device);
            }
            if (sl.mtp_kv) |*mk| mk.deinit(self.device);
            sl.ngram.deinit();
            sl.history.deinit(self.allocator);
            sl.kv.deinit(self.device);
        }
        self.allocator.free(self.slots);
        self.verify_scratch.deinit(self.allocator);
        if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
        if (self.verify_logits_host.len > 0) self.allocator.free(self.verify_logits_host);
        self.allocator.free(self.logits_host);
        if (self.mtp_rt) |*mr| mr.deinit();
        self.rn.deinit();
        for (self.w_ranks) |*wr| wr.deinit();
        self.allocator.free(self.w_ranks);
        for (self.disk_paths) |dp| if (dp) |p| self.allocator.free(p);
        self.allocator.destroy(self);
    }

    pub fn setEosTokens(self: *DeepSeek41Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn backend(self: *DeepSeek41Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(DeepSeek41Engine, self);
    }

    pub fn enqueue(
        self: *DeepSeek41Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (images.len > 0) return error.UnsupportedMultimodal;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.PromptTooLong;
        const rid = self.next_req_id;
        self.next_req_id += 1;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        try self.waiting.append(self.allocator, .{
            .req_id = rid,
            .prompt_tokens = copy,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return rid;
    }

    pub fn cancelRequest(self: *DeepSeek41Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, i| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                sl.in_use = false;
                sl.pending_first_tok = null;
                sl.processed_pos = 0; // Invalidate prefix cache when cancelled mid-flight
                sl.ngram.reset();
                if (sl.mtp_kv) |*mk| mk.reset();
                for (&sl.mtp_kv_peers) |*pk| {
                    if (pk.*) |*mk| mk.reset();
                }
                sl.history.clearRetainingCapacity();
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn commonPrefix(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) i += 1;
        return i;
    }

    fn admitWaiting(self: *DeepSeek41Engine) !void {
        while (self.waiting.items.len > 0) {
            const wr0 = self.waiting.items[0];
            // Exact-continuation prefix hit: an idle slot whose `processed_pos` tokens
            // match `wr0.prompt_tokens[0..processed_pos]` exactly (leaving at least 1
            // uncached prompt token so forwardStep computes the next logits).
            var hit_slot: ?*Slot = null;
            var hit_len: usize = 0;
            for (self.slots) |*sl| {
                if (sl.in_use or sl.processed_pos == 0) continue;
                if (sl.processed_pos < wr0.prompt_tokens.len and sl.processed_pos <= sl.history.items.len) {
                    const cp = commonPrefix(sl.history.items[0..sl.processed_pos], wr0.prompt_tokens);
                    if (cp == sl.processed_pos and cp > hit_len) {
                        hit_slot = sl;
                        hit_len = cp;
                    }
                }
            }

            var tgt: ?*Slot = hit_slot;
            if (tgt == null) {
                var best_lru: u64 = std.math.maxInt(u64);
                for (self.slots) |*sl| {
                    if (sl.in_use) continue;
                    const key: u64 = if (sl.processed_pos == 0) 0 else sl.last_used;
                    if (key < best_lru) {
                        best_lru = key;
                        tgt = sl;
                    }
                }
            }
            const sl = tgt orelse break;
            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);

            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.orig_prompt_len = wr.prompt_tokens.len;
            sl.generated_count = 0;
            sl.pending_first_tok = null;
            sl.prng_state = if (wr.sampling.seed != 0) blk: {
                const mixed = util.common.splitmix64Mix(wr.sampling.seed);
                break :blk if (mixed == wr.sampling.seed) (mixed ^ 0x9E3779B97F4A7C15) else mixed;
            } else (0x517cc1b727220a95 ^ wr.req_id);
            sl.draft_prng_state = sl.prng_state ^ 0x9E3779B97F4A7C15;
            const max_draft: u32 = if (self.mtp_rt) |*mr| mr.mw.block_size else 1;
            sl.spec_sched = if (self.rn.is_metal and self.w.quant_mode == .trellismx and max_draft >= 4) .{
                .max_draft = max_draft,
                // Metal TrellisMX m=6 verify/m=1 ratio is ~2.7x; bypass below break-even acceptance (~0.56) so low-alpha long prompts stay at m=1 speed.
                .min_ema = 0.56,
                .k4_ema = 0.56,
                .k2_ema = 0.56,
                .cooldown_interval = 32,
                .probe_backoff_max = 2,
            } else .{
                .max_draft = max_draft,
            };
            sl.spec_sched.seedFromPrior(&self.spec_prior);
            self.tick += 1;
            sl.last_used = self.tick;

            if (hit_slot == sl and hit_len > 0) {
                sl.cached_prompt_tokens = hit_len;
                sl.ngram.truncate(hit_len);
                self.total_radix_hits += 1;
                self.total_prefill_tokens_saved += hit_len;
            } else {
                sl.processed_pos = 0;
                sl.cached_prompt_tokens = 0;
                sl.ngram.reset();
                if (sl.mtp_kv) |*mk| mk.reset();
                for (&sl.mtp_kv_peers) |*pk| {
                    if (pk.*) |*mk| mk.reset();
                }
            }
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
        }
    }

    fn pickNextTokenAtRow(self: *DeepSeek41Engine, sl: *Slot, greedy_tok: u32, row_idx: usize) !u32 {
        if (util.sampling.isGreedy(sl.sampling)) return greedy_tok;
        try self.rn.readLogitRow(row_idx, self.logits_host);
        const u: f32 = @floatCast(util.sampling.nextPrngU01(&sl.prng_state, sl.sampling.seed));
        return util.sampling.sampleFromLogits(self.logits_host, sl.sampling, 0.0, u);
    }

    fn pickNextToken(self: *DeepSeek41Engine, sl: *Slot, greedy_tok: u32) !u32 {
        return self.pickNextTokenAtRow(sl, greedy_tok, 0);
    }

    fn willStopAtEmit(self: *const DeepSeek41Engine, sl: *const Slot, tok: u32, next_generated: usize, pos_after: usize) bool {
        if (self.eos.contains(sl.eos_token_id, tok)) return true;
        return (sl.sampling.max_tokens > 0 and next_generated >= sl.sampling.max_tokens) or
            (pos_after + 1 >= self.cfg.max_seq_len);
    }

    /// Returns the number of accepted draft tokens that remain pre-stop (`0..n_acc`),
    /// along with whether an accepted draft itself triggered stop before `tail_tok`.
    fn stopTrimAcceptedCount(
        self: *const DeepSeek41Engine,
        sl: *const Slot,
        p_pos: usize,
        accepted_drafts: []const u32,
    ) struct { keep_acc: usize, stopped_in_drafts: bool } {
        for (accepted_drafts, 0..) |dtok, ai| {
            if (self.willStopAtEmit(sl, dtok, sl.generated_count + ai + 1, p_pos + ai + 1)) {
                return .{ .keep_acc = ai, .stopped_in_drafts = true };
            }
        }
        return .{ .keep_acc = accepted_drafts.len, .stopped_in_drafts = false };
    }

    fn finishSlot(self: *DeepSeek41Engine, sl: *Slot, tok: ?u32, reason: []const u8) !void {
        sl.in_use = false;
        self.tick += 1;
        sl.last_used = self.tick;
        sl.spec_sched.observeRetire(&self.spec_prior);
        self.total_requests_completed += 1;
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok orelse 0,
            .emit_text = (tok != null),
            .finished = true,
            .finish_reason = reason,
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
    }

    fn emitSlotToken(self: *DeepSeek41Engine, sl: *Slot, tok: u32, pos_after: usize) !bool {
        sl.generated_count += 1;
        const is_eos = self.eos.contains(sl.eos_token_id, tok);
        const max_hit = (sl.sampling.max_tokens > 0 and sl.generated_count >= sl.sampling.max_tokens) or
            (pos_after + 1 >= self.cfg.max_seq_len);
        if (is_eos or max_hit) {
            sl.processed_pos = pos_after;
            sl.ngram.truncate(pos_after);
            try self.finishSlot(sl, tok, if (is_eos) "stop" else "length");
            return true;
        }
        try sl.history.append(self.allocator, tok);
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .emit_text = true,
            .finished = false,
            .finish_reason = "",
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        return false;
    }

    pub fn effectiveVerifyTopP(top_p: f32) f64 {
        return if (top_p <= 0.0 or top_p >= 1.0) 1.0 else @floatCast(top_p);
    }

    fn activeDecodeCount(self: *const DeepSeek41Engine) u32 {
        var c: u32 = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.processed_pos >= sl.orig_prompt_len) c += 1;
        }
        return @max(c, 1);
    }

    fn slotReadyToDecode(sl: *const Slot) bool {
        return sl.in_use and sl.processed_pos >= sl.orig_prompt_len and sl.processed_pos < sl.history.items.len;
    }

    fn slotWillMtpVerify(self: *const DeepSeek41Engine, sl: *const Slot, active_dec: u32) bool {
        const mr = if (self.mtp_rt) |*m| m else return false;
        const mk = if (sl.mtp_kv) |*m| m else return false;
        if (!mk.has_seeded) return false;
        const p_pos = sl.processed_pos;
        const rem_gen: usize = if (sl.sampling.max_tokens > 0)
            (sl.sampling.max_tokens -| sl.generated_count)
        else
            std.math.maxInt(usize);
        const rem_ctx: usize = self.cfg.max_seq_len -| (p_pos + 1);
        const max_k_avail: usize = @min(rem_gen -| 1, rem_ctx -| 1);
        if (max_k_avail == 0) return false;
        if (self.cfg.mtp_steps != .auto) {
            return @min(mr.mw.block_size, @as(u32, @backingInt(self.cfg.mtp_steps))) >= 1;
        }
        if (sl.spec_sched.selectK(active_dec) > 0) return true;
        if (active_dec <= 2 and sl.spec_sched.max_draft > 0) {
            const interval = sl.spec_sched.effectiveProbeInterval();
            if (interval > 0 and (sl.spec_sched.cooldown_steps +% 1) >= interval) return true;
        }
        return false;
    }

    fn stepDecodeTurn(self: *DeepSeek41Engine) !bool {
        const n = self.slots.len;
        const active_dec = self.activeDecodeCount();
        for (0..n) |off| {
            const idx = (self.rr_cursor + off) % n;
            const sl = &self.slots[idx];
            if (!slotReadyToDecode(sl)) continue;

            const p_pos = sl.processed_pos;
            const anchor_tok = sl.history.items[p_pos];

            if (self.mtp_rt) |*mr| {
                if (sl.mtp_kv) |*mk| {
                    if (mk.has_seeded) {
                        const rem_gen: usize = if (sl.sampling.max_tokens > 0)
                            (sl.sampling.max_tokens -| sl.generated_count)
                        else
                            std.math.maxInt(usize);
                        const rem_ctx: usize = self.cfg.max_seq_len -| (p_pos + 1);
                        const max_k_avail: usize = @min(rem_gen -| 1, rem_ctx -| 1);
                        const want_k: u32 = if (self.cfg.mtp_steps != .auto)
                            @min(mr.mw.block_size, @as(u32, @backingInt(self.cfg.mtp_steps)))
                        else
                            @min(mr.mw.block_size, sl.spec_sched.stepSelectK(active_dec));
                        const cap_k: usize = @min(max_k_avail, want_k);

                        if (cap_k >= 1) {
                            const greedy_req = util.sampling.isGreedy(sl.sampling);
                            const t_mtp0 = std.Io.Timestamp.now(self.rn.io, .awake);
                            var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                            var peer_emb_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                            var peer_head_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                            const n_ep_peers = mr.peers.len;
                            for (0..n_ep_peers) |pi| {
                                peer_kv_ptrs[pi] = if (sl.mtp_kv_peers[pi]) |*pk| pk else null;
                                peer_emb_vas[pi] = self.w_ranks[pi + 1].embed_va;
                                peer_head_vas[pi] = self.w_ranks[pi + 1].head_va;
                            }
                            const draft_out = try mr.draftBlockEx(
                                mk,
                                peer_kv_ptrs[0..n_ep_peers],
                                anchor_tok,
                                self.w.embed_va,
                                peer_emb_vas[0..n_ep_peers],
                                self.w.embed_is_bf16,
                                self.w.head_va,
                                peer_head_vas[0..n_ep_peers],
                                self.w.head_is_bf16,
                                sl.sampling,
                                &sl.draft_prng_state,
                                if (greedy_req) null else self.draft_logits_host,
                            );
                            const t_mtp1 = std.Io.Timestamp.now(self.rn.io, .awake);
                            var eff_k: usize = cap_k;
                            // Confidence-gated cutoff (keep >= 1 token so the speculative step always advances).
                            for (1..cap_k) |di| {
                                if (draft_out.confidences[di] < -1.5) {
                                    eff_k = di;
                                    break;
                                }
                            }

                            var verify_toks: [mtp_mod.MAX_DRAFT_BLOCK + 1]u32 = undefined;
                            var verify_argmax: [mtp_mod.MAX_DRAFT_BLOCK + 1]u32 = undefined;
                            verify_toks[0] = anchor_tok;
                            @memcpy(verify_toks[1 .. 1 + eff_k], draft_out.tokens[0..eff_k]);

                            const vocab_sz = self.w.mc.vocab_size;
                            const m_ver = eff_k + 1;
                            try self.rn.forwardVerifyStep(
                                &sl.kv,
                                verify_toks[0..m_ver],
                                @intCast(p_pos),
                                &sl.ngram,
                                if (greedy_req) null else self.verify_logits_host[0 .. m_ver * vocab_sz],
                                verify_argmax[0..m_ver],
                            );
                            const t_mtp2 = std.Io.Timestamp.now(self.rn.io, .awake);

                            var n_acc: usize = 0;
                            var tail_tok: u32 = verify_argmax[0];
                            if (greedy_req) {
                                while (n_acc < eff_k and verify_argmax[n_acc] == draft_out.tokens[n_acc]) : (n_acc += 1) {}
                                tail_tok = verify_argmax[n_acc];
                            } else {
                                const top_k_u32: u32 = if (sl.sampling.top_k <= 0) 0 else @intCast(sl.sampling.top_k);
                                const vr = try spec.verifyStochasticF32WithScratch(
                                    self.allocator,
                                    &self.verify_scratch,
                                    draft_out.tokens[0..eff_k],
                                    self.draft_logits_host[0 .. eff_k * vocab_sz],
                                    self.verify_logits_host[0 .. m_ver * vocab_sz],
                                    vocab_sz,
                                    0.0,
                                    sl.sampling.temperature,
                                    top_k_u32,
                                    effectiveVerifyTopP(sl.sampling.top_p),
                                    &sl.prng_state,
                                );
                                n_acc = vr.n_accepted;
                                tail_tok = vr.bonus_or_fix_tok;
                            }
                            const trim = self.stopTrimAcceptedCount(sl, p_pos, draft_out.tokens[0..n_acc]);
                            const keep_acc = trim.keep_acc;
                            sl.spec_sched.observe(@intCast(n_acc), @intCast(eff_k));
                            self.total_mtp_drafted += eff_k;
                            self.total_mtp_accepted += n_acc;
                            self.total_mtp_verify_steps += 1;
                            self.total_decode_steps += keep_acc + 1;

                            const t_mtp2b = std.Io.Timestamp.now(self.rn.io, .awake);
                            if (keep_acc < eff_k) {
                                try self.rn.restoreVerifyBackup(&sl.kv, @intCast(p_pos), @intCast(keep_acc), @intCast(eff_k));
                                sl.ngram.truncate(p_pos + keep_acc + 1);
                            }
                            const t_mtp3 = std.Io.Timestamp.now(self.rn.io, .awake);
                            try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], self.rn.rank_dspark_taps_va[0 .. n_ep_peers + 1], @intCast(keep_acc + 1), @intCast(p_pos));
                            const t_mtp4 = std.Io.Timestamp.now(self.rn.io, .awake);
                            if (self.rn.prof_phases or self.mtp_prof) {
                                const d_ms = @as(f64, @floatFromInt(t_mtp0.durationTo(t_mtp1).nanoseconds)) / 1.0e6;
                                const v_ms = @as(f64, @floatFromInt(t_mtp1.durationTo(t_mtp2).nanoseconds)) / 1.0e6;
                                const sv_ms = @as(f64, @floatFromInt(t_mtp2.durationTo(t_mtp2b).nanoseconds)) / 1.0e6;
                                const r_ms = @as(f64, @floatFromInt(t_mtp2b.durationTo(t_mtp3).nanoseconds)) / 1.0e6;
                                const s_ms = @as(f64, @floatFromInt(t_mtp3.durationTo(t_mtp4).nanoseconds)) / 1.0e6;
                                std.debug.print("[MTP-PROF step] draft={d:.2}ms verify={d:.2}ms ver_samp={d:.2}ms restore={d:.2}ms seed={d:.2}ms sum={d:.2}ms acc={d}/{d}\n", .{ d_ms, v_ms, sv_ms, r_ms, s_ms, d_ms + v_ms + sv_ms + r_ms + s_ms, keep_acc, eff_k });
                            }

                            sl.processed_pos = p_pos + keep_acc + 1;
                            self.rr_cursor = (idx + 1) % n;
                            for (0..n_acc) |ai| {
                                if (try self.emitSlotToken(sl, draft_out.tokens[ai], p_pos + ai + 1)) return true;
                            }
                            if (!trim.stopped_in_drafts) {
                                _ = try self.emitSlotToken(sl, tail_tok, p_pos + n_acc + 1);
                            }
                            return true;
                        }
                    }
                }
            }

            // Continuous batching for non-speculative decode turns: step all ready
            // non-speculative slots together in one weight sweep (up to verify_logits_cap).
            // Non-Metal strict zero-eager-decode mode stays single-slot on graph-backed forwardStep.
            const max_batch = if (self.rn.rcfg.enforce_zero_eager_decode and !self.rn.is_metal)
                1
            else
                @min(max_batch_slots, @min(self.rn.verify_logits_cap, self.cfg.max_chunk));
            var batch_idxs: [max_batch_slots]usize = undefined;
            var batch_refs: [max_batch_slots]ds41_runner.BatchSlotRef = undefined;
            var batch_toks: [max_batch_slots]u32 = undefined;
            var batch_greedy: [max_batch_slots]u32 = undefined;
            batch_idxs[0] = idx;
            batch_refs[0] = .{ .kv = &sl.kv, .start_pos = @intCast(p_pos), .ngram = &sl.ngram };
            batch_toks[0] = anchor_tok;
            var batch_len: usize = 1;
            var first_skipped_ready: ?usize = null;

            if (max_batch > 1) {
                for (off + 1..n) |off2| {
                    if (batch_len >= max_batch) break;
                    const idx2 = (self.rr_cursor + off2) % n;
                    const sl2 = &self.slots[idx2];
                    if (!slotReadyToDecode(sl2)) continue;
                    if (self.slotWillMtpVerify(sl2, active_dec)) {
                        if (first_skipped_ready == null) first_skipped_ready = idx2;
                        continue;
                    }
                    if (self.mtp_rt != null and self.cfg.mtp_steps == .auto) {
                        if (sl2.mtp_kv) |mk2| {
                            if (mk2.has_seeded) _ = sl2.spec_sched.stepSelectK(active_dec);
                        }
                    }
                    batch_idxs[batch_len] = idx2;
                    batch_refs[batch_len] = .{
                        .kv = &sl2.kv,
                        .start_pos = @intCast(sl2.processed_pos),
                        .ngram = &sl2.ngram,
                    };
                    batch_toks[batch_len] = sl2.history.items[sl2.processed_pos];
                    batch_len += 1;
                }
            }

            if (batch_len == 1) {
                const greedy = try self.rn.forwardStep(&sl.kv, &.{anchor_tok}, @intCast(p_pos), &sl.ngram, self.mtp_rt != null);
                sl.processed_pos = p_pos + 1;
                self.total_decode_steps += 1;
                if (self.mtp_rt) |*mr| {
                    if (sl.mtp_kv) |*mk| {
                        var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                        const n_ep_peers = mr.peers.len;
                        for (0..n_ep_peers) |pi| {
                            peer_kv_ptrs[pi] = if (sl.mtp_kv_peers[pi]) |*pk| pk else null;
                        }
                        try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], self.rn.rank_dspark_taps_va[0 .. n_ep_peers + 1], 1, @intCast(p_pos));
                    }
                }

                const tok = try self.pickNextToken(sl, greedy);
                self.rr_cursor = (idx + 1) % n;
                _ = try self.emitSlotToken(sl, tok, p_pos + 1);
                return true;
            }

            try self.rn.forwardBatchStep(
                batch_refs[0..batch_len],
                batch_toks[0..batch_len],
                batch_greedy[0..batch_len],
                self.mtp_rt != null,
            );
            for (0..batch_len) |bi| {
                const sl_b = &self.slots[batch_idxs[bi]];
                const pos_b = batch_refs[bi].start_pos;
                sl_b.processed_pos = pos_b + 1;
                self.total_decode_steps += 1;
                if (self.mtp_rt) |*mr| {
                    if (sl_b.mtp_kv) |*mk| {
                        var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                        var taps_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                        const n_ep_peers = mr.peers.len;
                        const tap_row_bytes: u64 = @as(u64, mk.taps_elems) * 4;
                        taps_vas[0] = self.rn.rank_dspark_taps_va[0] + @as(u64, bi) * tap_row_bytes;
                        for (0..n_ep_peers) |pi| {
                            peer_kv_ptrs[pi] = if (sl_b.mtp_kv_peers[pi]) |*pk| pk else null;
                            taps_vas[pi + 1] = self.rn.rank_dspark_taps_va[pi + 1] + @as(u64, bi) * tap_row_bytes;
                        }
                        try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], taps_vas[0 .. n_ep_peers + 1], 1, pos_b);
                    }
                }
                const tok_b = try self.pickNextTokenAtRow(sl_b, batch_greedy[bi], bi);
                _ = try self.emitSlotToken(sl_b, tok_b, pos_b + 1);
            }
            self.rr_cursor = nextBatchCursor(n, first_skipped_ready, batch_idxs[batch_len - 1]);
            return true;
        }
        return false;
    }

    fn nextBatchCursor(n: usize, first_skipped_ready: ?usize, last_batched_idx: usize) usize {
        return first_skipped_ready orelse ((last_batched_idx + 1) % n);
    }

    fn stepPrefillTurn(self: *DeepSeek41Engine) !bool {
        const n = self.slots.len;
        for (0..n) |off| {
            const idx = (self.pf_cursor + off) % n;
            const sl = &self.slots[idx];
            if (!sl.in_use or sl.processed_pos >= sl.orig_prompt_len) continue;
            const rem = sl.orig_prompt_len - sl.processed_pos;
            const chunk = @min(rem, self.cfg.max_chunk);
            const toks = sl.history.items[sl.processed_pos .. sl.processed_pos + chunk];
            const start_pos = sl.processed_pos;
            const next_pos = sl.processed_pos + chunk;
            const next_hint: ?ds41_runner.EngramPrefetchHint = if (rem > chunk) blk_nh: {
                const next_chunk = @min(rem - chunk, self.cfg.max_chunk);
                break :blk_nh .{
                    .tokens = sl.history.items[next_pos .. next_pos + next_chunk],
                    .start_pos = @intCast(next_pos),
                    .ngram_opt = &sl.ngram,
                };
            } else null;
            const prefix_layers = if (self.prompt_tail) |plan|
                if (plan.canShorten(rem - chunk, sl.cached_prompt_tokens)) plan.prefix_layers else null
            else
                null;
            const greedy: ?u32 = if (prefix_layers) |layers| blk: {
                try self.rn.forwardPromptPrefix(&sl.kv, toks, @intCast(start_pos), &sl.ngram, next_hint, layers);
                break :blk null;
            } else try self.rn.forwardStepWithPrefetch(&sl.kv, toks, @intCast(start_pos), &sl.ngram, self.mtp_rt != null, next_hint);
            if (greedy != null) if (self.mtp_rt) |*mr| {
                if (sl.mtp_kv) |*mk| {
                    var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                    const n_ep_peers = mr.peers.len;
                    for (0..n_ep_peers) |pi| {
                        peer_kv_ptrs[pi] = if (sl.mtp_kv_peers[pi]) |*pk| pk else null;
                    }
                    try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], self.rn.rank_dspark_taps_va[0 .. n_ep_peers + 1], @intCast(chunk), @intCast(start_pos));
                }
            };
            sl.processed_pos = next_pos;
            self.total_prefill_tokens_computed += chunk;
            self.pf_cursor = (idx + 1) % n;

            if (sl.processed_pos == sl.orig_prompt_len) {
                if (sl.sampling.max_tokens == 0) {
                    sl.generated_count = 0;
                    try self.finishSlot(sl, null, "length");
                } else {
                    const tok = try self.pickNextToken(sl, greedy.?);
                    sl.generated_count = 0;
                    _ = try self.emitSlotToken(sl, tok, sl.processed_pos);
                }
            }
            return true;
        }
        return false;
    }

    pub fn step(self: *DeepSeek41Engine) !bool {
        try self.admitWaiting();

        // Alternate prefill and decode turns when both exist so queued short requests
        // cannot starve active decode slots or other prefill slots.
        if (self.last_step_was_prefill) {
            if (try self.stepDecodeTurn()) {
                self.last_step_was_prefill = false;
                return true;
            }
            if (try self.stepPrefillTurn()) {
                self.last_step_was_prefill = true;
                return true;
            }
        } else {
            if (try self.stepPrefillTurn()) {
                self.last_step_was_prefill = true;
                return true;
            }
            if (try self.stepDecodeTurn()) {
                self.last_step_was_prefill = false;
                return true;
            }
        }

        return false;
    }

    pub fn takeDeltas(self: *DeepSeek41Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const out = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return out;
    }

    pub fn hasActiveWork(self: *const DeepSeek41Engine) bool {
        if (self.waiting.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn snapshotMetrics(self: *const DeepSeek41Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = @intCast(self.w_ranks.len),
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_megakernel_steps = self.rn.total_megakernel_steps,
            .total_spec_steps = self.total_mtp_verify_steps,
            .total_spec_proposed = self.total_mtp_drafted,
            .total_spec_accepted = self.total_mtp_accepted,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    pub fn modelInfo(self: *const DeepSeek41Engine) backend_mod.ModelInfo {
        return .{
            .arch = .deepseek41,
            .quant_format = self.w.mc.quant_format,
            .chat_template = .deepseek41,
            .vocab_size = self.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .moe_topk_active = self.w.mc.num_experts_per_tok,
            .moe_topk_trained = self.w.mc.num_experts_per_tok,
        };
    }

    pub fn clearRadixCache(self: *DeepSeek41Engine) void {
        for (self.slots) |*sl| {
            if (!sl.in_use) {
                sl.processed_pos = 0;
                sl.ngram.reset();
                if (sl.mtp_kv) |*mk| mk.reset();
                for (&sl.mtp_kv_peers) |*pk| {
                    if (pk.*) |*mk| mk.reset();
                }
                sl.history.clearRetainingCapacity();
            }
        }
    }
};

test "deepseek41 finishSlot emits zero-token completion when tok is null" {
    const allocator = std.testing.allocator;
    var eng: DeepSeek41Engine = undefined;
    eng.allocator = allocator;
    eng.tick = 1;
    eng.spec_prior = .{};
    eng.total_requests_completed = 0;
    eng.deltas = .empty;
    defer eng.deltas.deinit(allocator);

    var sl = Slot{
        .slot_idx = 0,
        .kv = undefined,
        .in_use = true,
        .req_id = 7,
        .orig_prompt_len = 5,
        .generated_count = 0,
        .cached_prompt_tokens = 2,
    };
    try eng.finishSlot(&sl, null, "length");
    try std.testing.expect(!sl.in_use);
    try std.testing.expectEqual(@as(usize, 1), eng.deltas.items.len);
    try std.testing.expect(!eng.deltas.items[0].emit_text);
    try std.testing.expect(eng.deltas.items[0].finished);
    try std.testing.expectEqual(@as(u32, 0), eng.deltas.items[0].token_id);
    try std.testing.expectEqual(@as(usize, 0), eng.deltas.items[0].completion_tokens);
    try std.testing.expectEqualStrings("length", eng.deltas.items[0].finish_reason);
}

test "deepseek41 zero-temperature requests with top_p/top_k select greedy verification path" {
    try std.testing.expect(util.sampling.isGreedy(.{ .temperature = 0.0, .top_p = 0.9, .top_k = 40 }));
    try std.testing.expect(util.sampling.isGreedy(.{ .temperature = -0.1, .top_p = 0.5, .top_k = 0 }));
    try std.testing.expect(util.sampling.isGreedy(.{ .temperature = 0.7, .top_p = 0.9, .top_k = 1 }));
    try std.testing.expect(!util.sampling.isGreedy(.{ .temperature = 0.7, .top_p = 0.9, .top_k = 40 }));
}

test "deepseek41 stopTrimAcceptedCount trims post-EOS verified drafts to emitted prefix" {
    var eng: DeepSeek41Engine = undefined;
    eng.cfg = .{ .max_seq_len = 128 };
    eng.eos = .{};
    eng.eos.set(&.{1});
    const sl = Slot{
        .slot_idx = 0,
        .kv = undefined,
        .eos_token_id = 1,
        .sampling = .{ .max_tokens = 32 },
        .generated_count = 3,
    };
    const r0 = eng.stopTrimAcceptedCount(&sl, 10, &.{ 1, 42, 99 });
    try std.testing.expectEqual(@as(usize, 0), r0.keep_acc);
    try std.testing.expect(r0.stopped_in_drafts);

    const r1 = eng.stopTrimAcceptedCount(&sl, 10, &.{ 77, 1, 99 });
    try std.testing.expectEqual(@as(usize, 1), r1.keep_acc);
    try std.testing.expect(r1.stopped_in_drafts);

    const r_none = eng.stopTrimAcceptedCount(&sl, 10, &.{ 77, 88, 99 });
    try std.testing.expectEqual(@as(usize, 3), r_none.keep_acc);
    try std.testing.expect(!r_none.stopped_in_drafts);
}

test "deepseek41 effectiveVerifyTopP aligns non-positive top_p with sampler" {
    try std.testing.expectEqual(@as(f64, 1.0), DeepSeek41Engine.effectiveVerifyTopP(0.0));
    try std.testing.expectEqual(@as(f64, 1.0), DeepSeek41Engine.effectiveVerifyTopP(-0.25));
    try std.testing.expectEqual(@as(f64, 1.0), DeepSeek41Engine.effectiveVerifyTopP(1.5));
    try std.testing.expectApproxEqAbs(@as(f64, 0.85), DeepSeek41Engine.effectiveVerifyTopP(0.85), 1e-6);
}

test "deepseek41 rebindMtpTpGroup points EP MTP runtime at stored runner tp_group" {
    var rn_src: ds41_runner.Runner = undefined;
    rn_src.tp_group = @as(@typeInfo(@TypeOf(rn_src.tp_group)).optional.child, undefined);
    var rn_dst: ds41_runner.Runner = undefined;
    rn_dst.tp_group = @as(@typeInfo(@TypeOf(rn_dst.tp_group)).optional.child, undefined);

    var mw_ep: mtp_mod.MtpWeights = undefined;
    mw_ep.ep_world = 8;
    var mr_ep: mtp_mod.MtpRuntime = undefined;
    mr_ep.mw = &mw_ep;
    mr_ep.tp_group = &rn_src.tp_group.?;
    var mtp_opt: ?mtp_mod.MtpRuntime = mr_ep;
    DeepSeek41Engine.rebindMtpTpGroup(&mtp_opt, &rn_dst);
    try std.testing.expectEqual(&rn_dst.tp_group.?, mtp_opt.?.tp_group.?);

    var mw_single: mtp_mod.MtpWeights = undefined;
    mw_single.ep_world = 1;
    var mr_single: mtp_mod.MtpRuntime = undefined;
    mr_single.mw = &mw_single;
    mr_single.tp_group = null;
    var mtp_single_opt: ?mtp_mod.MtpRuntime = mr_single;
    DeepSeek41Engine.rebindMtpTpGroup(&mtp_single_opt, &rn_dst);
    try std.testing.expect(mtp_single_opt.?.tp_group == null);
}

test "deepseek41 slotWillMtpVerify enables continuous batching when active_dec >= 4" {
    var eng: DeepSeek41Engine = undefined;
    var mr_dummy: mtp_mod.MtpRuntime = undefined;
    var mw_dummy: mtp_mod.MtpWeights = undefined;
    mw_dummy.block_size = 5;
    mr_dummy.mw = &mw_dummy;
    eng.mtp_rt = mr_dummy;
    eng.cfg = .{ .max_seq_len = 256, .mtp_steps = .auto };

    var mk_dummy: mtp_mod.MtpKvState = undefined;
    mk_dummy.has_seeded = true;
    var sl = Slot{
        .slot_idx = 0,
        .kv = undefined,
        .mtp_kv = mk_dummy,
        .in_use = true,
        .orig_prompt_len = 4,
        .processed_pos = 10,
        .generated_count = 6,
        .sampling = .{ .max_tokens = 32 },
    };
    try std.testing.expect(eng.slotWillMtpVerify(&sl, 1));
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 4));
    sl.spec_sched.ema_accept = 0.2;
    sl.spec_sched.cooldown_steps = 0;
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 1));
    sl.spec_sched.ema_accept = 0.72;
    eng.mtp_rt = null;
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 1));
}

test "deepseek41 nextBatchCursor preserves skipped ready MTP slot before wrapping" {
    // Slots 0 and 2 batched while ready slot 1 (MTP verify) was skipped: next turn visits slot 1.
    try std.testing.expectEqual(@as(usize, 1), DeepSeek41Engine.nextBatchCursor(3, 1, 2));
    // No skipped ready slots: advance past the last batched slot.
    try std.testing.expectEqual(@as(usize, 0), DeepSeek41Engine.nextBatchCursor(3, null, 2));
}

/// Thread-safe progress log for the parallel TP rank loader: forwards to locked stderr.
const LockedStderrLog = struct {
    pub fn print(_: LockedStderrLog, comptime fmt: []const u8, args: anytype) !void {
        std.debug.print(fmt, args);
    }
    pub fn flush(_: LockedStderrLog) !void {}
};
