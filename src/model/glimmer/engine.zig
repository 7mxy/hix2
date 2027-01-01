//! Continuous-batching `EngineBackend` for Muse-Glimmer-1.5 (`30B`):
//! - Native `fractional_q4` (WMMA ON/OFF), `HI2BLOB7`, `FITQ 1.0`/`2.0`, and `GGUF`/`GGML` unified runner
//! - Hybrid 39x SWA-2048 + 13x Global NoPE paged KV cache
//! - Block-granular Radix prefix caching across the 13 global layers with `SteerCacheSalt`
//! - AQL-graph batched decode (`c=1..8`) with strict zero-eager enforcement
//! - Optional native `DFlash-2` (`block_size=16`, `max_draft=15`) speculative decoding
//! - Mandatory GLP v1-v5 steering runtime compatibility

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const p2p_pp = @import("../../hal/p2p_pp.zig");
const pp_coord = @import("../../sched/pp_coord.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const kv_o1_mod = @import("../../mem/kv_o1.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const prof_mod = @import("../../sched/prof.zig");
const TwoPassPlanner = @import("../../sched/two_pass_planner.zig");
const spotlight_head_mod = @import("../spotlight_head.zig");
const types = @import("types.zig");
const runner_mod = @import("runner.zig");
const dflash2_mod = @import("dflash2.zig");
const solospec_mod = @import("solospec.zig");
const spec = @import("../../spec/spec.zig");

const GlimmerStepPlanner = TwoPassPlanner.Planner(types.max_batch_slots, types.KV_BLOCK_SIZE);

pub const SpotlightGqaKernels = struct {
    lse_f16: hal.KernelDesc,
    accum_f16: hal.KernelDesc,
};

pub const SpotlightGqaLayerParams = struct {
    q_va: u64,
    kv_pool_va: u64,
    block_table_va: u64,
    lse_l2_va: u64,
    head_weights_va: u64 = 0,
    head_inv_temps_va: u64 = 0,
    out_scores_va: u64,
    num_q_heads: u32,
    num_kv_heads: u32,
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
    if (!std.math.isFinite(p.inv_q_total) or p.inv_q_total <= 0.0) {
        return error.InvalidSpotlightRequest;
    }
    return .{
        .q_va = p.q_va,
        .q_scale_va = 0,
        .kv_pool_va = p.kv_pool_va,
        .kv_host_pool_va = 0,
        .kv_res_va = 0,
        .block_table_va = p.block_table_va,
        .lse_l2_va = p.lse_l2_va,
        .head_weights_va = p.head_weights_va,
        .head_inv_temps_va = p.head_inv_temps_va,
        .sinks_va = 0,
        .out_scores_va = p.out_scores_va,
        .topk_ids_va = 0,
        .num_q_heads = p.num_q_heads,
        .num_kv_heads = p.num_kv_heads,
        .head_dim = p.head_dim,
        .block_size = types.KV_BLOCK_SIZE,
        .kv_mode = switch (p.kv_mode) {
            .fp16 => abi.HIX2_SPOTLIGHT_GQA_KV_MODE_FP16,
            .int8_per32 => abi.HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PER32,
            else => return error.UnsupportedSpotlightKvMode,
        },
        .kv_layout = abi.HIX2_SPOTLIGHT_GQA_KV_BLOCK_HEAD_MAJOR,
        .window = 0,
        .q_m = p.q_m,
        .q_pos_start = p.q_pos_start,
        .ctx_start = p.ctx_start,
        .ctx_len = p.ctx_len,
        .kv_res_count = 0,
        .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(p.head_dim))),
        .qk_clip = 0.0,
        .q_log_alpha = 0.0,
        .q_log_n_floor = 0.0,
        .inv_q_total = p.inv_q_total,
        .topk = 0,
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

const WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    orig_prompt_len: usize,
    prior_generated: usize = 0,
    prng_state: ?u64 = null,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    slot_idx: usize,
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    orig_prompt_len: usize = 0,
    prefill_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
    cached_prompt_tokens: usize = 0,
    kvo1_restored_pos: usize = 0,
    pending_first_tok: ?u32 = null,
    steer_cache_salt: u128 = 0,
    prng_state: u64 = 0x517cc1b727220a95,
};

pub const GlimmerEngine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: types.EngineConfig,
    rn: runner_mod.Runner,
    df2: ?dflash2_mod.GlimmerDFlash2Runtime = null,
    solospec: ?solospec_mod.GlimmerSoloSpecRuntime = null,
    radix: ?RadixMod.RadixTree = null,
    kv_o1_snapshots: ?kv_o1_mod.KvO1SnapshotStore = null,
    has_swa: bool = false,
    spotlight_k: ?SpotlightGqaKernels = null,
    spotlight_head: ?spotlight_head_mod.SpotlightHead = null,

    slots: []Slot,
    waiting: std.ArrayList(WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},
    prefer_prefill: bool = true,

    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_radix_hits: u64 = 0,
    total_radix_evictions: u64 = 0,
    prof: ?*prof_mod.ProfSession = null,

    pub fn normalizeConfigForKvO1(cfg_in: types.EngineConfig) types.EngineConfig {
        var cfg = cfg_in;
        if (types.isKvO1Tier0Active(cfg.kv_o1)) {
            cfg.dflash2_model_spec = null;
            cfg.dflash2_vram_bytes = 0;
            cfg.solospec_adapter_spec = null;
        }
        return cfg;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        spec_path: []const u8,
        cfg_in: types.EngineConfig,
        kv_global_blocks: u32,
    ) !*GlimmerEngine {
        const cfg = normalizeConfigForKvO1(cfg_in);
        const is_metal = (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET);
        const eng = try allocator.create(GlimmerEngine);
        errdefer allocator.destroy(eng);

        var rn = try runner_mod.Runner.init(
            allocator,
            io,
            device,
            dev_idx,
            q,
            sig,
            hsaco_dir,
            mem_kind,
            spec_path,
            cfg,
            kv_global_blocks,
        );
        errdefer rn.deinit();

        var df2: ?dflash2_mod.GlimmerDFlash2Runtime = if (cfg.dflash2_model_spec) |df_spec|
            try dflash2_mod.GlimmerDFlash2Runtime.init(
                allocator,
                io,
                &rn,
                df_spec,
                cfg.max_active_seqs,
                cfg.max_seq_len,
                mem_kind,
            )
        else
            null;
        errdefer if (df2) |*d| d.deinit();

        var solospec_rt: ?solospec_mod.GlimmerSoloSpecRuntime = if (cfg.solospec_adapter_spec) |ss_dir|
            try solospec_mod.GlimmerSoloSpecRuntime.init(
                allocator,
                io,
                &rn,
                ss_dir,
                cfg.solospec_mask_token_id,
                cfg.solospec_block_mode,
                cfg.max_active_seqs,
                mem_kind,
            )
        else
            null;
        errdefer if (solospec_rt) |*ss| ss.deinit(device);

        // Track only the global full-attention layers in RadixTree (SWA-2048 layers recompute cleanly on tail).
        const is_pp_partial = (cfg.stage != null and cfg.stage.?.pp_world > 1);
        const is_tp = (cfg.tp_world > 1);
        var global_buf: [RadixMod.MAX_TRACKED_LAYERS]usize = undefined;
        var n_global: usize = 0;
        for (rn.w.layers, 0..) |lw, li| {
            if (!lw.is_sliding and n_global < global_buf.len) {
                global_buf[n_global] = li;
                n_global += 1;
            }
        }
        const has_swa = n_global < rn.w.layers.len;
        var radix: ?RadixMod.RadixTree = if (!is_pp_partial and !is_tp and n_global > 0 and !has_swa)
            RadixMod.RadixTree.initWithLayers(allocator, global_buf[0..n_global])
        else
            null;
        errdefer if (radix) |*r| r.deinit();

        const slots = try allocator.alloc(Slot, cfg.max_active_seqs);
        errdefer allocator.free(slots);
        for (slots, 0..) |*sl, idx| {
            sl.* = .{ .slot_idx = idx };
        }

        const kv_o1_snapshots: ?kv_o1_mod.KvO1SnapshotStore = if (rn.kv_o1) |*ko|
            kv_o1_mod.KvO1SnapshotStore.init(allocator, ko.opts.max_snapshot_entries)
        else
            null;

        eng.* = .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .rn = rn,
            .df2 = df2,
            .solospec = solospec_rt,
            .radix = radix,
            .kv_o1_snapshots = kv_o1_snapshots,
            .has_swa = has_swa,
            .slots = slots,
        };
        if (eng.rn.w.mc.eos_token_id) |eid| eng.eos.set(&.{eid});
        for (eng.rn.w.mc.eos_token_ids[0..eng.rn.w.mc.eos_token_count]) |eid| {
            var tmp: [8]u32 = undefined;
            const cur = eng.eos.count;
            @memcpy(tmp[0..cur], eng.eos.ids[0..cur]);
            tmp[cur] = eid;
            eng.eos.set(tmp[0 .. cur + 1]);
        }
        const kvo1_active = if (eng.rn.kv_o1) |*ko| ko.opts.mode == .active_fuse else false;
        if (!is_metal and !kvo1_active and !is_pp_partial) {
            eng.loadSpotlightKernels(io, hsaco_dir) catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        }

        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, eng.rn.q, prof_mode)) |p| {
                eng.prof = p;
            } else |_| {}
        }
        return eng;
    }

    pub fn deinit(self: *GlimmerEngine) void {
        if (self.prof) |p| p.deinit(true);
        for (self.waiting.items) |wr| self.allocator.free(wr.prompt_tokens);
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| sl.history.deinit(self.allocator);
        self.allocator.free(self.slots);
        if (self.kv_o1_snapshots) |*st| st.deinit();
        if (self.radix) |*rt| rt.deinit();
        if (self.spotlight_head) |*sh| sh.deinit();
        if (self.solospec) |*ss| ss.deinit(self.device);
        if (self.df2) |*d| d.deinit();
        self.rn.deinit();
        self.allocator.destroy(self);
    }

    pub fn backend(self: *GlimmerEngine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(GlimmerEngine, self);
    }

    pub fn attachTpPeers(
        self: *GlimmerEngine,
        io: std.Io,
        topo: hal.TopologyInfo,
        dev_indices: []const u32,
        spec_path: []const u8,
        kv_global_blocks: u32,
    ) !void {
        if (dev_indices.len <= 1) return;
        try self.rn.initTpPeers(io, topo, dev_indices, spec_path, self.cfg, kv_global_blocks);
    }

    pub fn setPpChannels(
        self: *GlimmerEngine,
        pp_in: ?*p2p_pp.StageChannel,
        pp_out: ?*p2p_pp.StageChannel,
    ) void {
        self.rn.pp_in = pp_in;
        self.rn.pp_out = pp_out;
    }

    pub fn setPpChannelsTp(
        self: *GlimmerEngine,
        pp_ins: []const ?*p2p_pp.StageChannel,
        pp_outs: []const ?*p2p_pp.StageChannel,
    ) void {
        self.rn.setPpChannelsAll(pp_ins, pp_outs);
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
        const self: *GlimmerEngine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot_idx];
        if (pos_start == 0) {
            self.rn.freeSequenceAll(slot_idx);
            self.rn.resetRkvSideSlotAll(slot_idx) catch {};
            sl.in_use = true;
            sl.processed_pos = 0;
            sl.generated_count = 0;
            sl.sampling = sampling;
            sl.prng_state = 0x517cc1b727220a95 ^ (@as(u64, slot_idx) +% 1) *% 0x9e3779b97f4a7c15;
        }
        sl.in_use = true;
        sl.sampling = sampling;
        self.rn.setPpSeqAll(if (pp_seq == 0) 1 else pp_seq);
        const is_decode = (pos_start > 0 and tokens.len == 1 and sl.processed_pos >= pos_start);
        try self.rn.forwardSingleSeqEx(
            slot_idx,
            tokens,
            pos_start,
            do_sample,
            false,
            is_decode,
            null,
            null,
            &.{},
            null,
            false,
        );
        sl.processed_pos = pos_start + tokens.len;
        if (is_decode) {
            self.total_decode_steps += 1;
        } else {
            self.total_prefill_tokens_computed += tokens.len;
        }
        if (do_sample) {
            const temp: f32 = if (sampling.temperature > 0.0) @floatCast(sampling.temperature) else 0.0;
            const top_p: f32 = if (sampling.top_p > 0.0) @floatCast(sampling.top_p) else 1.0;
            const top_k: u32 = if (sampling.top_k > 0) @intCast(sampling.top_k) else 0;
            sl.prng_state = sl.prng_state *% 6364136223846793005 +% 1442695040888963407;
            const rand_u01: f32 = @as(f32, @floatFromInt((sl.prng_state >> 40) & 0xFFFFFF)) / @as(f32, 16777216.0);
            const tok = try self.rn.sampleRow(0, temp, top_p, top_k, rand_u01);
            sl.generated_count += 1;
            sl.pending_first_tok = tok;
            return tok;
        }
        return null;
    }

    fn ppStageResetSlot(ptr: *anyopaque, slot_idx: usize) void {
        const self: *GlimmerEngine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return;
        const sl = &self.slots[slot_idx];
        self.rn.freeSequenceAll(slot_idx);
        self.rn.resetRkvSideSlotAll(slot_idx) catch {};
        sl.in_use = false;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        sl.pending_first_tok = null;
    }

    fn ppStageSnapshotMetrics(ptr: *anyopaque) api.EngineMetricsSnapshot {
        const self: *GlimmerEngine = @ptrCast(@alignCast(ptr));
        return self.snapshotMetrics();
    }

    fn ppStageModelInfo(ptr: *anyopaque) backend_mod.ModelInfo {
        const self: *GlimmerEngine = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn ppStageDeinit(ptr: *anyopaque) void {
        const self: *GlimmerEngine = @ptrCast(@alignCast(ptr));
        self.deinit();
    }

    const pp_stage_vtable = pp_coord.StageHandle.VTable{
        .runStep = ppStageRunStep,
        .resetSlot = ppStageResetSlot,
        .snapshotMetrics = ppStageSnapshotMetrics,
        .modelInfo = ppStageModelInfo,
        .deinit = ppStageDeinit,
    };

    pub fn asPpStage(self: *GlimmerEngine) pp_coord.StageHandle {
        return .{ .ptr = self, .vtable = &pp_stage_vtable };
    }

    pub fn effectiveKvO1CacheSalt(
        base_salt: u128,
        cfg_opt: ?kv_o1_mod.KvO1Config,
        mode: kv_o1_mod.KvO1Mode,
    ) u128 {
        const cfg = cfg_opt orelse return base_salt;
        return kv_o1_mod.mixCacheSalt(base_salt, cfg, mode);
    }

    pub fn canSpeculateWithKvO1(kvo1_slot_active: bool) bool {
        return !kvo1_slot_active;
    }

    pub fn shouldRunSoloSpecForSlot(allow_solospec: bool, kvo1_slot_active: bool) bool {
        return allow_solospec and canSpeculateWithKvO1(kvo1_slot_active);
    }

    pub fn shouldBlockSpeculationForKvO1(kvo1_slot_active: bool, kvo1_tier0_mode: bool) bool {
        return kvo1_slot_active or kvo1_tier0_mode;
    }

    pub const KvO1AdmissionPlan = struct {
        kept_prefix: usize,
        kvo1_restored_pos: usize,
        escalate: bool,
    };

    /// Plans `KirKvO1` admission cleanly for both full-global (`has_swa == false`, Radix-backed)
    /// and default hybrid Glimmer (`has_swa == true`, SWA-2048 recomputed without double-counting Tier 1).
    pub fn planKvO1Admission(
        has_swa: bool,
        radix_kept_prefix: usize,
        snapshot_prefix_len: ?usize,
        restore_ok: bool,
    ) KvO1AdmissionPlan {
        if (has_swa) {
            if (restore_ok) {
                return .{
                    .kept_prefix = 0,
                    .kvo1_restored_pos = snapshot_prefix_len orelse 0,
                    .escalate = false,
                };
            }
            return .{ .kept_prefix = 0, .kvo1_restored_pos = 0, .escalate = false };
        }
        if (radix_kept_prefix == 0) {
            return .{ .kept_prefix = 0, .kvo1_restored_pos = 0, .escalate = false };
        }
        if (restore_ok) {
            return .{ .kept_prefix = radix_kept_prefix, .kvo1_restored_pos = radix_kept_prefix, .escalate = false };
        }
        return .{ .kept_prefix = radix_kept_prefix, .kvo1_restored_pos = 0, .escalate = true };
    }

    pub fn shouldSkipKvO1DuringPrefill(start: usize, kvo1_restored_pos: usize) bool {
        return start < kvo1_restored_pos;
    }

    pub fn partitionDecodeSlots(
        comptime SlotPtr: type,
        slots_in: []const SlotPtr,
        active_flags: []const bool,
        o1_out: []SlotPtr,
        batch_out: []SlotPtr,
    ) struct { o1_len: usize, batch_len: usize } {
        std.debug.assert(slots_in.len == active_flags.len);
        var o1_len: usize = 0;
        var batch_len: usize = 0;
        for (slots_in, active_flags) |sl, is_o1| {
            if (is_o1) {
                o1_out[o1_len] = sl;
                o1_len += 1;
            } else {
                batch_out[batch_len] = sl;
                batch_len += 1;
            }
        }
        return .{ .o1_len = o1_len, .batch_len = batch_len };
    }

    fn isKvO1ActiveForSlot(self: *const GlimmerEngine, slot_idx: usize) bool {
        const ko = if (self.rn.kv_o1) |*r| r else return false;
        return ko.isSlotActive(slot_idx);
    }

    fn effectiveSteerCacheSalt(self: *const GlimmerEngine, req_alpha: ?f32) u128 {
        const base_salt: u128 = if (self.rn.steer) |*sr| sr.cacheSalt(req_alpha, null) else 0;
        if (self.rn.kv_o1) |*ko| {
            return effectiveKvO1CacheSalt(base_salt, ko.cfg, ko.opts.mode);
        }
        return base_salt;
    }

    fn firstGlobalLayer(self: *const GlimmerEngine) ?usize {
        for (self.rn.w.layers, 0..) |lw, li| {
            if (!lw.is_sliding) return li;
        }
        return null;
    }

    fn freeGlobalBlocksCount(self: *const GlimmerEngine) usize {
        if (self.firstGlobalLayer()) |gl| {
            return self.rn.kv_pager.freeBlocksRemaining(gl);
        }
        return self.rn.kv_pager.freeBlocksRemaining(0);
    }

    fn evictRadixLru(self: *GlimmerEngine, target_blocks: usize) usize {
        if (target_blocks == 0) return 0;
        const rt = if (self.radix) |*r| r else return 0;
        const freed = rt.evictLru(&self.rn.kv_pager, target_blocks);
        self.total_radix_evictions += freed;
        return freed;
    }

    fn commitPrefixAndReleaseSlot(self: *GlimmerEngine, sl: *Slot) void {
        const cached_len = @min(sl.processed_pos, sl.history.items.len);
        if (!self.has_swa) {
            if (self.radix) |*rt| {
                if (cached_len >= RadixMod.BLOCK_SIZE) {
                    _ = rt.insertFromSeqSalted(&self.rn.kv_pager, sl.slot_idx, sl.history.items[0..cached_len], null, sl.steer_cache_salt) catch {};
                }
            }
        }
        if (cached_len >= RadixMod.BLOCK_SIZE and (cached_len % RadixMod.BLOCK_SIZE) == 0) {
            if (self.rn.kv_o1) |*ko| {
                if (ko.opts.mode == .shadow_observe or !self.has_swa) {
                    if (self.kv_o1_snapshots) |*store| {
                        if (ko.isSlotActive(sl.slot_idx) and ko.slots[sl.slot_idx].tokens_seen == cached_len) {
                            const ph = kv_o1_mod.computePrefixHash(sl.history.items[0..cached_len], sl.steer_cache_salt);
                            if (ko.saveSlotSnapshot(self.allocator, sl.slot_idx, ph, cached_len)) |snap| {
                                defer self.allocator.free(snap);
                                store.put(ph, sl.steer_cache_salt, snap) catch {};
                            } else |_| {}
                        }
                    }
                }
            }
        }
        if (self.rn.kv_o1) |*ko| ko.resetSlot(sl.slot_idx) catch {};
        self.rn.freeSequenceAll(sl.slot_idx);
        self.rn.resetRkvSideSlotAll(sl.slot_idx) catch {};
        if (self.df2) |*d| d.kv_p.freeSequence(sl.slot_idx);
        if (self.solospec) |*ss| ss.resetSlot(sl.slot_idx);
        sl.in_use = false;
        sl.kvo1_restored_pos = 0;
        sl.pending_first_tok = null;
    }

    fn emitToken(self: *GlimmerEngine, sl: *Slot, tok: u32) !void {
        try sl.history.append(self.allocator, tok);
        sl.generated_count += 1;
        const stop_eos = self.eos.contains(sl.eos_token_id, tok);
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
            self.commitPrefixAndReleaseSlot(sl);
            self.total_requests_completed += 1;
        }
    }

    pub fn enqueue(
        self: *GlimmerEngine,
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
            .orig_prompt_len = prompt_tokens.len,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return rid;
    }

    pub fn cancelRequest(self: *GlimmerEngine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, idx| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(idx);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                if (self.rn.kv_o1) |*ko| ko.resetSlot(sl.slot_idx) catch {};
                self.rn.freeSequenceAll(sl.slot_idx);
                self.rn.resetRkvSideSlotAll(sl.slot_idx) catch {};
                if (self.df2) |*d| d.kv_p.freeSequence(sl.slot_idx);
                if (self.solospec) |*ss| ss.resetSlot(sl.slot_idx);
                sl.in_use = false;
                sl.kvo1_restored_pos = 0;
                sl.pending_first_tok = null;
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn admitWaiting(self: *GlimmerEngine) !void {
        while (self.waiting.items.len > 0) {
            var free_slot: ?*Slot = null;
            for (self.slots) |*sl| {
                if (!sl.in_use) {
                    free_slot = sl;
                    break;
                }
            }
            const sl = free_slot orelse break;
            const wr = &self.waiting.items[0];
            const salt = self.effectiveSteerCacheSalt(wr.sampling.steer_alpha);

            const prefill_target: usize = if (wr.prior_generated > 0) wr.prompt_tokens.len - 1 else wr.prompt_tokens.len;
            const match_len: usize = if (wr.prior_generated > 0) prefill_target else prefill_target -| 1;

            const is_kvo1_tier0: bool = (self.rn.kv_o1 != null and self.rn.kv_o1.?.opts.mode == .active_fuse);
            var kept_prefix: usize = 0;
            if (!self.has_swa and !is_kvo1_tier0) {
                if (self.radix) |*rt| {
                    const mr = rt.matchPrefixSalted(wr.prompt_tokens[0..match_len], salt);
                    kept_prefix = (mr.matched_tokens / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
                    kept_prefix = @min(kept_prefix, prefill_target);
                    if (kept_prefix > 0) {
                        const bound = try rt.bindPrefixToSeqSalted(&self.rn.kv_pager, sl.slot_idx, wr.prompt_tokens[0..kept_prefix], salt);
                        kept_prefix = @min(bound.matched_tokens, prefill_target);
                        if (kept_prefix > 0) self.total_radix_hits += 1;
                    }
                }
            }

            const uncached_toks = wr.prompt_tokens.len - kept_prefix;
            const remaining_ctx = self.cfg.max_seq_len -| wr.prompt_tokens.len;
            const rem_max_toks = wr.sampling.max_tokens -| wr.prior_generated;
            const gen_headroom: usize = @min(remaining_ctx, @min(rem_max_toks, 64) + 16);
            const need_blks = if (is_kvo1_tier0)
                self.rn.kv_o1.?.opts.perSeqTier0Blocks(self.cfg.max_chunk)
            else
                std.math.divCeil(usize, uncached_toks + gen_headroom, types.KV_BLOCK_SIZE) catch 1;
            var reserved_blks: usize = 0;
            for (self.slots) |*act| {
                if (!act.in_use) continue;
                if (is_kvo1_tier0) {
                    const per_seq = self.rn.kv_o1.?.opts.perSeqTier0Blocks(self.cfg.max_chunk);
                    const s_have = self.slotOwnedBlocks(self.firstGlobalLayer(), act);
                    reserved_blks += (per_seq -| s_have);
                } else {
                    const s_rem = @min(act.sampling.max_tokens -| act.generated_count, 64) + 16;
                    const s_target = @min(self.cfg.max_seq_len, @max(act.history.items.len, act.orig_prompt_len) + s_rem);
                    const s_need = std.math.divCeil(usize, s_target, types.KV_BLOCK_SIZE) catch 1;
                    const s_have = std.math.divCeil(usize, act.processed_pos, types.KV_BLOCK_SIZE) catch 0;
                    reserved_blks += (s_need -| s_have);
                }
            }
            const total_need = need_blks + reserved_blks;
            const free_blks = self.freeGlobalBlocksCount();
            if (free_blks < total_need) {
                const freed = self.evictRadixLru(total_need - free_blks);
                if (free_blks + freed < total_need) {
                    if (kept_prefix > 0) {
                        self.rn.freeSequenceAll(sl.slot_idx);
                        self.rn.resetRkvSideSlotAll(sl.slot_idx) catch {};
                    }
                    break;
                }
            }

            const taken = self.waiting.orderedRemove(0);
            defer self.allocator.free(taken.prompt_tokens);

            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, taken.prompt_tokens);
            sl.in_use = true;
            sl.req_id = taken.req_id;
            sl.sampling = taken.sampling;
            sl.eos_token_id = taken.eos_token_id;
            sl.orig_prompt_len = taken.orig_prompt_len;
            sl.prefill_len = prefill_target;
            sl.processed_pos = kept_prefix;
            sl.generated_count = taken.prior_generated;
            sl.cached_prompt_tokens = @min(kept_prefix, taken.orig_prompt_len);
            sl.kvo1_restored_pos = 0;
            sl.pending_first_tok = null;
            sl.steer_cache_salt = salt;
            sl.prng_state = taken.prng_state orelse if (taken.sampling.seed != 0)
                taken.sampling.seed
            else
                @as(u64, taken.req_id) *% 0x9e3779b97f4a7c15;
            if (self.df2) |*d| d.slots[sl.slot_idx] = .{ .synced_pos = 0, .last_req_id = taken.req_id };
            if (self.solospec) |*ss| {
                ss.resetSlot(sl.slot_idx);
                ss.slots[sl.slot_idx].last_req_id = taken.req_id;
            }
            if (self.rn.kv_o1) |*ko| {
                try ko.resetSlot(sl.slot_idx);
                if (ko.opts.mode == .active_fuse) {
                    // Pure O(1) Tier-0 mode starts cleanly without restoring unbacked Tier-1 snapshots
                    // (prevents double-counting recomputed prefix tokens into Tier 1).
                    sl.kvo1_restored_pos = 0;
                } else if (!self.has_swa) {
                    const restored_ok = if (kept_prefix > 0) blk_rs: {
                        const ph = kv_o1_mod.computePrefixHash(taken.prompt_tokens[0..kept_prefix], salt);
                        const store = if (self.kv_o1_snapshots) |*s| s else break :blk_rs false;
                        const snap = store.get(ph, salt) orelse break :blk_rs false;
                        _ = ko.restoreSlotSnapshot(self.allocator, sl.slot_idx, snap, ph, kept_prefix) catch break :blk_rs false;
                        break :blk_rs true;
                    } else false;
                    const plan = planKvO1Admission(false, kept_prefix, if (kept_prefix > 0) kept_prefix else null, restored_ok);
                    sl.kvo1_restored_pos = plan.kvo1_restored_pos;
                    if (plan.escalate) ko.escalateSlot(sl.slot_idx, kept_prefix);
                } else {
                    var matched_len: ?usize = null;
                    var restored_ok = false;
                    if (self.kv_o1_snapshots) |*store| {
                        if (store.findLongestAligned(taken.prompt_tokens, match_len, salt)) |hit| {
                            if (ko.restoreSlotSnapshot(self.allocator, sl.slot_idx, hit.bytes, hit.prefix_hash, hit.prefix_len)) |_| {
                                matched_len = hit.prefix_len;
                                restored_ok = true;
                            } else |_| {}
                        }
                    }
                    const plan = planKvO1Admission(true, 0, matched_len, restored_ok);
                    sl.kvo1_restored_pos = plan.kvo1_restored_pos;
                    if (plan.escalate) ko.escalateSlot(sl.slot_idx, 0);
                }
            }
        }
    }

    fn isKvO1Tier0Mode(self: *const GlimmerEngine) bool {
        const ko = if (self.rn.kv_o1) |*k| k else return false;
        return ko.opts.mode == .active_fuse;
    }

    fn runPrefillChunk(self: *GlimmerEngine, sl: *Slot, chunk_cap: u32) !void {
        const start = sl.processed_pos;
        const rem = sl.prefill_len - start;
        const skip_kvo1 = shouldSkipKvO1DuringPrefill(start, sl.kvo1_restored_pos);
        const span_cap: usize = if (skip_kvo1) @min(rem, sl.kvo1_restored_pos - start) else rem;
        const chunk: usize = @min(span_cap, chunk_cap);
        if (chunk == 0) return;

        const is_last = (start + chunk == sl.prefill_len);
        const emit_first_tok = is_last and (sl.generated_count == 0);
        const kvo1_active = self.isKvO1ActiveForSlot(sl.slot_idx);
        const need_df_aux: bool = if (canSpeculateWithKvO1(kvo1_active or self.isKvO1Tier0Mode())) (if (self.df2) |*d|
            (start + chunk > sl.prefill_len -| d.cfg.sliding_window)
        else
            false) else false;

        var pred_buf: [1]u32 = .{0};
        try self.rn.forwardSingleSeqEx(
            sl.slot_idx,
            sl.history.items[start .. start + chunk],
            @intCast(start),
            emit_first_tok,
            false,
            false,
            sl.sampling.steer_alpha,
            if (need_df_aux) self.df2.?.auxStageVas() else null,
            if (need_df_aux) self.df2.?.cfg.target_layer_ids[0..self.df2.?.cfg.num_target_layers] else &.{},
            if (emit_first_tok) &pred_buf else null,
            !need_df_aux and !skip_kvo1,
        );
        if (need_df_aux) {
            try self.df2.?.precomputeContextKv(&self.rn, sl.slot_idx, @intCast(start), chunk);
        }

        sl.processed_pos = start + chunk;
        self.total_prefill_tokens_computed += chunk;

        if (emit_first_tok) {
            const first_tok: u32 = if (sl.sampling.temperature <= 0.0)
                pred_buf[0]
            else blk_s: {
                const u = util.sampling.nextPrngU01(&sl.prng_state, @intCast(sl.generated_count));
                break :blk_s try self.rn.sampleRow(0, sl.sampling.temperature, sl.sampling.top_p, sl.sampling.top_k, @floatCast(u));
            };
            try self.emitToken(sl, first_tok);
        }
    }

    fn slotOwnedBlocks(self: *const GlimmerEngine, gl_opt: ?usize, sl: *const Slot) usize {
        if (!sl.in_use) return 0;
        if (gl_opt) |gl| return self.rn.kv_pager.high_water[gl][sl.slot_idx];
        return std.math.divCeil(usize, sl.processed_pos, types.KV_BLOCK_SIZE) catch 0;
    }

    fn dflashBlockLookahead(self: *const GlimmerEngine, sl: *const Slot) ?u32 {
        if (!canSpeculateWithKvO1(self.isKvO1ActiveForSlot(sl.slot_idx) or self.isKvO1Tier0Mode())) return null;
        const df = &(self.df2 orelse return null);
        const rem_ctx = self.cfg.max_seq_len -| sl.history.items.len;
        const df_synced_ok = sl.history.items.len <= df.slots[sl.slot_idx].synced_pos + 1;
        if (df_synced_ok and rem_ctx >= df.cfg.block_size) return df.cfg.block_size;
        return null;
    }

    fn solospecBlockLookahead(self: *const GlimmerEngine, sl: *const Slot) ?u32 {
        if (!canSpeculateWithKvO1(shouldBlockSpeculationForKvO1(self.isKvO1ActiveForSlot(sl.slot_idx), self.isKvO1Tier0Mode()))) return null;
        const ss = &(self.solospec orelse return null);
        const rem_ctx = self.cfg.max_seq_len -| sl.history.items.len;
        const max_span: usize = ss.verify_width + ss.draft_len;
        if (rem_ctx >= 2) return @intCast(@min(max_span, rem_ctx));
        return null;
    }

    pub fn selectDecodeLookahead(
        dflash_lookahead: ?u32,
        solospec_lookahead: ?u32,
        ready_dec_count: usize,
        active_slot_count: usize,
        waiting_len: usize,
    ) u32 {
        if (ready_dec_count != 1) return 1;
        if (dflash_lookahead) |dl| return dl;
        if (spec.solospec_core.shouldRunSoloSpecStep(ready_dec_count, ready_dec_count, 0, active_slot_count, waiting_len)) {
            if (solospec_lookahead) |sl| return sl;
        }
        return 1;
    }

    pub fn ensureDFlashBlocks(
        owned_blocks: usize,
        max_seq_len: u32,
        seq_pos: u32,
        block_size: u32,
        kv_pool: anytype,
    ) bool {
        const need_b = GlimmerStepPlanner.extraBlocksForLen(owned_blocks, max_seq_len, seq_pos + block_size);
        var free_b = kv_pool.freeBlocksCount();
        if (need_b > free_b) {
            _ = kv_pool.evictRadixLru(need_b - free_b);
            free_b = kv_pool.freeBlocksCount();
        }
        return need_b <= free_b;
    }

    fn runDecodeBatch(self: *GlimmerEngine, dec_slots: []*Slot, allow_dflash: bool, allow_solospec: bool) !void {
        const n = dec_slots.len;
        if (n == 0) return;

        // One-Pass SoloSpec runs strictly when c=1 with zero concurrent/waiting work
        // and KirKvO1 is inactive/escalated (so Tier 1 state never goes stale across accepted tokens).
        if (n == 1 and shouldRunSoloSpecForSlot(allow_solospec, shouldBlockSpeculationForKvO1(self.isKvO1ActiveForSlot(dec_slots[0].slot_idx), self.isKvO1Tier0Mode()))) {
            if (self.solospec) |*ss| {
                const sl = dec_slots[0];
                const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
                const rem_seq: usize = self.cfg.max_seq_len -| sl.history.items.len;
                const max_room: usize = @min(rem_toks, rem_seq);
                if (max_room >= 1 and sl.processed_pos + 2 < self.cfg.max_seq_len) {
                    const anchor_tok = sl.history.items[sl.history.items.len - 1];
                    const pos_start: u32 = @intCast(sl.history.items.len - 1);
                    var emitted: [spec.solospec_core.MAX_ONEPASS_BATCH]u32 = undefined;
                    const count = try ss.runOnePassStep(
                        &self.rn,
                        sl.slot_idx,
                        sl.req_id,
                        anchor_tok,
                        pos_start,
                        sl.sampling,
                        &sl.prng_state,
                        sl.sampling.steer_alpha,
                        max_room,
                        &emitted,
                    );
                    sl.processed_pos += count;
                    self.total_decode_steps += 1;
                    self.total_spec_steps += 1;
                    for (emitted[0..count]) |tok| {
                        try self.emitToken(sl, tok);
                        if (!sl.in_use) break;
                    }
                    return;
                }
            }
        }

        // When DFlash-2 is attached, c=1 decode is running, and enough KV blocks are available,
        // execute speculative block verification.
        if (n == 1 and allow_dflash and canSpeculateWithKvO1(shouldBlockSpeculationForKvO1(self.isKvO1ActiveForSlot(dec_slots[0].slot_idx), self.isKvO1Tier0Mode()))) {
            if (self.df2) |*df| {
                const sl = dec_slots[0];
                if (self.dflashBlockLookahead(sl) != null) {
                    const anchor_tok = sl.history.items[sl.history.items.len - 1];
                    const pos_start: u32 = @intCast(sl.history.items.len - 1);
                    var emitted: [dflash2_mod.MAX_GLIMMER_DFLASH2_VERIFY]u32 = undefined;
                    const count = try df.verifyAndCommit(
                        &self.rn,
                        sl.slot_idx,
                        anchor_tok,
                        pos_start,
                        sl.sampling,
                        &sl.prng_state,
                        sl.sampling.steer_alpha,
                        &emitted,
                    );
                    sl.processed_pos += count;
                    self.total_decode_steps += 1;
                    self.total_spec_steps += 1;
                    for (emitted[0..count]) |tok| {
                        try self.emitToken(sl, tok);
                        if (!sl.in_use) break;
                    }
                    return;
                }
            }
        }

        // Route active KirKvO1 slots (and ALL slots when `.active_fuse` Tier-0 compaction is enabled,
        // including escalated slots spilling into reserve) through single-seq AQL graphs so compacted
        // block tables are never passed to batched linear-pos decode.
        if (self.rn.kv_o1) |*ko| {
            var active_flags: [types.max_batch_slots]bool = @splat(false);
            var o1_slots: [types.max_batch_slots]*Slot = undefined;
            var batch_slots: [types.max_batch_slots]*Slot = undefined;
            const force_tier0_single = (ko.opts.mode == .active_fuse);
            for (dec_slots, 0..) |sl, i| {
                active_flags[i] = force_tier0_single or self.isKvO1ActiveForSlot(sl.slot_idx);
            }
            const part = partitionDecodeSlots(*Slot, dec_slots, active_flags[0..n], &o1_slots, &batch_slots);
            if (part.o1_len > 0) {
                for (o1_slots[0..part.o1_len]) |sl| {
                    const tok_arr = [_]u32{sl.history.items[sl.history.items.len - 1]};
                    const pos: u32 = @intCast(sl.history.items.len - 1);
                    var out_one: [1]u32 = .{0};
                    try self.rn.forwardSingleSeqEx(
                        sl.slot_idx,
                        &tok_arr,
                        pos,
                        true,
                        true,
                        true,
                        sl.sampling.steer_alpha,
                        null,
                        &.{},
                        &out_one,
                        true,
                    );
                    self.total_decode_steps += 1;
                    const next_tok: u32 = if (sl.sampling.temperature <= 0.0)
                        out_one[0]
                    else blk_s: {
                        const u = util.sampling.nextPrngU01(&sl.prng_state, @intCast(sl.generated_count));
                        break :blk_s try self.rn.sampleRow(0, sl.sampling.temperature, sl.sampling.top_p, sl.sampling.top_k, @floatCast(u));
                    };
                    sl.processed_pos += 1;
                    try self.emitToken(sl, next_tok);
                }
                if (part.batch_len > 0) {
                    try self.runDecodeBatch(batch_slots[0..part.batch_len], false, false);
                }
                return;
            }
        }

        var seq_idx_buf: [types.max_batch_slots]usize = undefined;
        var tok_buf: [types.max_batch_slots]u32 = undefined;
        var pos_buf: [types.max_batch_slots]u32 = undefined;
        var alpha_buf: [types.max_batch_slots]f32 = undefined;
        var out_buf: [types.max_batch_slots]u32 = undefined;
        const def_alpha: f32 = if (self.rn.steer) |*sr| sr.default_alpha else 0.0;

        for (dec_slots, 0..) |sl, i| {
            seq_idx_buf[i] = sl.slot_idx;
            tok_buf[i] = sl.history.items[sl.history.items.len - 1];
            pos_buf[i] = @intCast(sl.history.items.len - 1);
            alpha_buf[i] = sl.sampling.steer_alpha orelse def_alpha;
        }

        if (n == 1) {
            try self.rn.forwardSingleSeq(
                seq_idx_buf[0],
                tok_buf[0..1],
                pos_buf[0],
                true,
                true,
                true,
                dec_slots[0].sampling.steer_alpha,
                null,
                &.{},
                out_buf[0..1],
            );
        } else {
            try self.rn.forwardBatchedDecode(
                seq_idx_buf[0..n],
                tok_buf[0..n],
                pos_buf[0..n],
                alpha_buf[0..n],
                out_buf[0..n],
            );
        }
        self.total_decode_steps += n;

        for (dec_slots, 0..) |sl, i| {
            const next_tok: u32 = if (sl.sampling.temperature <= 0.0)
                out_buf[i]
            else blk_s: {
                const u = util.sampling.nextPrngU01(&sl.prng_state, @intCast(sl.generated_count));
                break :blk_s try self.rn.sampleRow(i, sl.sampling.temperature, sl.sampling.top_p, sl.sampling.top_k, @floatCast(u));
            };
            sl.processed_pos += 1;
            try self.emitToken(sl, next_tok);
        }
    }

    pub fn canRequeueVictim(
        history_len: usize,
        max_seq_len: u32,
        generated_count: usize,
        max_tokens: usize,
        pool_blocks: usize,
    ) bool {
        if (generated_count >= max_tokens or history_len >= max_seq_len) return false;
        const re_need_len: usize = @min(@as(usize, max_seq_len), history_len + 1);
        const re_need_blks = std.math.divCeil(usize, re_need_len, types.KV_BLOCK_SIZE) catch return false;
        return re_need_blks <= pool_blocks;
    }

    pub fn step(self: *GlimmerEngine) !bool {
        try self.admitWaiting();

        const n_slots = @min(self.slots.len, types.max_batch_slots);
        var ready_dec_count: usize = 0;
        var active_slot_count: usize = 0;
        for (self.slots[0..n_slots]) |*sl| {
            if (!sl.in_use) continue;
            active_slot_count += 1;
            if (sl.processed_pos >= sl.prefill_len) ready_dec_count += 1;
        }

        const gl_opt = self.firstGlobalLayer();
        const is_kvo1_tier0: bool = (self.rn.kv_o1 != null and self.rn.kv_o1.?.opts.mode == .active_fuse);
        var slot_views: [types.max_batch_slots]TwoPassPlanner.StepSlotView = undefined;
        for (self.slots[0..n_slots], 0..) |*sl, idx| {
            const is_pf = sl.in_use and (sl.processed_pos < sl.prefill_len);
            const dec_lookahead: u32 = if (sl.in_use and !is_pf)
                selectDecodeLookahead(
                    self.dflashBlockLookahead(sl),
                    self.solospecBlockLookahead(sl),
                    ready_dec_count,
                    active_slot_count,
                    self.waiting.items.len,
                )
            else
                1;
            const owned_blocks = self.slotOwnedBlocks(gl_opt, sl);
            const seq_pos: u32 = if (sl.in_use)
                (if (is_kvo1_tier0)
                    self.rn.kv_o1.?.activeLogicalTokens(sl.slot_idx)
                else
                    @intCast(if (!is_pf) (sl.history.items.len -| 1) else sl.processed_pos))
            else
                0;
            slot_views[idx] = .{
                .in_use = sl.in_use,
                .req_id = sl.req_id,
                .is_prefill = is_pf,
                .prompt_len = sl.prefill_len,
                .processed_pos = sl.processed_pos,
                .seq_pos = seq_pos,
                .owned_blocks = owned_blocks,
                .dec_lookahead = dec_lookahead,
            };
        }

        const EngineKvPool = struct {
            eng: *GlimmerEngine,
            pub fn freeBlocksCount(p: @This()) u32 {
                return @intCast(p.eng.freeGlobalBlocksCount());
            }
            pub fn evictRadixLru(p: @This(), target_blocks: usize) usize {
                return p.eng.evictRadixLru(target_blocks);
            }
        };
        const plan = GlimmerStepPlanner.planTwoPassStep(
            slot_views[0..n_slots],
            self.cfg.max_seq_len,
            self.cfg.max_chunk,
            self.prefer_prefill,
            EngineKvPool{ .eng = self },
        );

        var dec_buf: [types.max_batch_slots]*Slot = undefined;
        const n_dec = plan.n_dec;
        for (plan.dec_indices[0..n_dec], 0..) |idx, i| {
            dec_buf[i] = &self.slots[idx];
        }
        const pf_slot: ?*Slot = if (plan.pf_index) |pi| &self.slots[pi] else null;

        if (n_dec == 0 and pf_slot == null) {
            if (!plan.any_in_use) return false;
            if (plan.newest_active_index) |ni| {
                const victim = &self.slots[ni];
                if (canRequeueVictim(
                    victim.history.items.len,
                    self.cfg.max_seq_len,
                    victim.generated_count,
                    victim.sampling.max_tokens,
                    self.rn.kv_pager.blocks_per_layer,
                )) {
                    const copy = try self.allocator.dupe(u32, victim.history.items);
                    errdefer self.allocator.free(copy);
                    try self.waiting.insert(self.allocator, 0, .{
                        .req_id = victim.req_id,
                        .prompt_tokens = copy,
                        .orig_prompt_len = victim.orig_prompt_len,
                        .prior_generated = victim.generated_count,
                        .prng_state = victim.prng_state,
                        .sampling = victim.sampling,
                        .eos_token_id = victim.eos_token_id,
                    });
                    if (self.rn.kv_o1) |*ko| ko.resetSlot(victim.slot_idx) catch {};
                    self.rn.freeSequenceAll(victim.slot_idx);
                    self.rn.resetRkvSideSlotAll(victim.slot_idx) catch {};
                    if (self.df2) |*d| d.kv_p.freeSequence(victim.slot_idx);
                    if (self.solospec) |*ss| ss.resetSlot(victim.slot_idx);
                    victim.in_use = false;
                    victim.kvo1_restored_pos = 0;
                    victim.pending_first_tok = null;
                } else {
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
                    self.commitPrefixAndReleaseSlot(victim);
                    self.total_requests_completed += 1;
                }
            }
            return self.hasActiveWork();
        }

        if (n_dec > 0 and (!self.prefer_prefill or pf_slot == null)) {
            const allow_solospec = spec.solospec_core.shouldRunSoloSpecStep(
                n_dec,
                ready_dec_count,
                0,
                active_slot_count,
                self.waiting.items.len,
            );
            const allow_dflash = if (n_dec == 1 and ready_dec_count > 1) blk_df: {
                const sl = dec_buf[0];
                const bs = self.dflashBlockLookahead(sl) orelse break :blk_df false;
                const owned = self.slotOwnedBlocks(gl_opt, sl);
                const seq_pos: u32 = @intCast(sl.history.items.len -| 1);
                break :blk_df ensureDFlashBlocks(owned, self.cfg.max_seq_len, seq_pos, bs, EngineKvPool{ .eng = self });
            } else true;
            try self.runDecodeBatch(dec_buf[0..n_dec], allow_dflash, allow_solospec);
            self.prefer_prefill = (pf_slot != null);
        } else if (pf_slot) |pf| {
            const pf_rem: u32 = @intCast(pf.prefill_len -| pf.processed_pos);
            const pf_owned = self.slotOwnedBlocks(gl_opt, pf);
            const pf_seq_pos: u32 = if (is_kvo1_tier0)
                self.rn.kv_o1.?.activeLogicalTokens(pf.slot_idx)
            else
                @intCast(pf.processed_pos);
            const avail_cap = GlimmerStepPlanner.prefillAvailChunkCapWithContext(
                pf_rem,
                self.cfg.max_chunk,
                n_dec,
                @intCast(self.freeGlobalBlocksCount()),
                plan.reserved_dec_blocks,
                pf_owned,
                pf_seq_pos,
                plan.max_dec_kv_len,
                .{},
            );
            try self.runPrefillChunk(pf, @max(@as(u32, 1), avail_cap));
            self.prefer_prefill = false;
        }
        return self.hasActiveWork();
    }

    pub fn takeDeltas(self: *GlimmerEngine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const out = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return out;
    }

    pub fn hasActiveWork(self: *const GlimmerEngine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| if (sl.in_use) return true;
        return false;
    }

    pub fn snapshotMetrics(self: *const GlimmerEngine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| active += @intFromBool(sl.in_use);
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = 1,
            .kv_blocks_total = self.rn.kv_pager.blocks_per_layer,
            .kv_blocks_free = self.freeGlobalBlocksCount(),
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_spec_steps = self.total_spec_steps,
            .total_spec_proposed = if (self.solospec) |*ss| ss.stats.proposed else if (self.df2) |*d| d.total_drafts_proposed else 0,
            .total_spec_accepted = if (self.solospec) |*ss| ss.stats.accepted else if (self.df2) |*d| d.total_drafts_accepted else 0,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
            .total_radix_hits = self.total_radix_hits,
            .total_radix_evictions = self.total_radix_evictions,
        };
    }

    pub fn modelInfo(self: *const GlimmerEngine) backend_mod.ModelInfo {
        return .{
            .arch = .muse_glimmer,
            .quant_format = self.rn.w.mc.quant_format,
            .chat_template = .muse_glimmer,
            .vocab_size = self.rn.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .supports_vision = false,
        };
    }

    pub fn setEosTokens(self: *GlimmerEngine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn clearRadixCache(self: *GlimmerEngine) void {
        if (self.kv_o1_snapshots) |*st| st.clear();
        if (self.radix) |*rt| {
            const freed = rt.clearAll(&self.rn.kv_pager);
            self.total_radix_evictions += freed;
        }
    }

    pub fn kvO1Stats(self: *const GlimmerEngine) ?kv_o1_mod.KvO1RuntimeStats {
        const ko = if (self.rn.kv_o1) |*r| r else return null;
        return ko.stats();
    }

    pub fn formatProfileJson(self: *const GlimmerEngine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn profSessionOpaque(self: *const GlimmerEngine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }

    pub fn numGlobalLayers(self: *const GlimmerEngine) usize {
        var count: usize = 0;
        for (self.rn.w.layers) |lw| {
            if (!lw.is_sliding) count += 1;
        }
        return count;
    }

    fn globalLayerSubIdx(self: *const GlimmerEngine, layer_idx: usize) ?usize {
        if (layer_idx >= self.rn.w.layers.len or self.rn.w.layers[layer_idx].is_sliding) return null;
        var sub_i: usize = 0;
        for (self.rn.w.layers[0..layer_idx]) |lw| {
            if (!lw.is_sliding) sub_i += 1;
        }
        return sub_i;
    }

    pub fn loadSpotlightKernels(self: *GlimmerEngine, io: std.Io, hsaco_dir: []const u8) !void {
        try validateSpotlightKvMode(self.rn.kv_mode);
        self.spotlight_k = try loadSpotlightGqaKernelsForDev(self.allocator, io, self.device, hsaco_dir, self.rn.dev_idx);
    }

    pub fn setSpotlightHead(self: *GlimmerEngine, sh: spotlight_head_mod.SpotlightHead) !void {
        try validateSpotlightHeadShape(&sh, self.numGlobalLayers(), self.rn.w.mc.num_attention_heads);
        if (self.spotlight_head) |*old| old.deinit();
        self.spotlight_head = sh;
    }

    pub fn loadSpotlightHead(self: *GlimmerEngine, io: std.Io, path: []const u8) !void {
        const sh = try spotlight_head_mod.SpotlightHead.loadFromFileForShape(
            self.allocator,
            io,
            path,
            self.numGlobalLayers(),
            self.rn.w.mc.num_attention_heads,
        );
        errdefer {
            var tmp = sh;
            tmp.deinit();
        }
        try self.setSpotlightHead(sh);
    }

    pub fn loadSpotlightHeadFromSlice(self: *GlimmerEngine, data: []const u8) !void {
        const sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(
            self.allocator,
            data,
            self.numGlobalLayers(),
            self.rn.w.mc.num_attention_heads,
        );
        errdefer {
            var tmp = sh;
            tmp.deinit();
        }
        try self.setSpotlightHead(sh);
    }

    pub fn supportsSpotlight(self: *const GlimmerEngine) bool {
        if (self.spotlight_k == null) return false;
        if (self.rn.kv_o1) |*ko| {
            if (ko.opts.mode == .active_fuse) return false;
        }
        const mc = &self.rn.w.mc;
        if (self.numGlobalLayers() == 0) return false;
        if (mc.head_dim != 64 and mc.head_dim != 128 and mc.head_dim != 256) return false;
        return mc.num_attention_heads != 0 and
            mc.num_key_value_heads != 0 and
            (mc.num_attention_heads % mc.num_key_value_heads) == 0;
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

    pub fn validateSpotlightRequest(self: *const GlimmerEngine, req: backend_mod.SpotlightRequest) !void {
        try validateSpotlightKvMode(self.rn.kv_mode);
        const n_glob = self.numGlobalLayers();
        const n_q = self.rn.w.mc.num_attention_heads;
        if (self.spotlight_head) |*sh| {
            try validateSpotlightHeadShape(sh, n_glob, n_q);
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

    pub fn scoreQueryLayerQ(
        self: *GlimmerEngine,
        q_handle: hal.QueueHandle,
        layer_idx: usize,
        seq_idx: usize,
        q_prep_va: u64,
        q_m: u32,
        q_pos_start: u32,
        ctx_start: u32,
        ctx_len: u32,
        lse_l2_va: u64,
        head_weights_va: u64,
        head_inv_temps_va: u64,
        out_scores_va: u64,
        inv_q_total: f32,
        opts: hal.DispatchOpts,
    ) !void {
        const sk = self.spotlight_k orelse return error.SpotlightNotSupported;
        if (layer_idx >= self.rn.w.layers.len or self.rn.w.layers[layer_idx].is_sliding) {
            return error.InvalidSpotlightRequest;
        }
        const mc = &self.rn.w.mc;
        const args = try buildSpotlightGqaArgs(.{
            .q_va = q_prep_va,
            .kv_pool_va = self.rn.kv_pager.kv_pool_slices[layer_idx].va,
            .block_table_va = self.rn.kv_pager.blockTableVaForSeq(layer_idx, seq_idx),
            .lse_l2_va = lse_l2_va,
            .head_weights_va = head_weights_va,
            .head_inv_temps_va = head_inv_temps_va,
            .out_scores_va = out_scores_va,
            .num_q_heads = mc.num_attention_heads,
            .num_kv_heads = mc.num_key_value_heads,
            .head_dim = mc.head_dim,
            .kv_mode = self.rn.kv_mode,
            .q_m = q_m,
            .q_pos_start = q_pos_start,
            .ctx_start = ctx_start,
            .ctx_len = ctx_len,
            .inv_q_total = inv_q_total,
        });
        try submitSpotlightGqaLayer(self.device, q_handle, sk, &args, opts);
    }

    pub const SpotlightCaptureCtx = struct {
        eng: *GlimmerEngine,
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

        pub fn onLayer(ctx_ptr: *anyopaque, q_handle: hal.QueueHandle, args: runner_mod.SpotlightLayerArgs) anyerror!void {
            const self: *SpotlightCaptureCtx = @ptrCast(@alignCast(ctx_ptr));
            const sub_i = self.eng.globalLayerSubIdx(args.layer_idx) orelse return;
            if (!self.layer_active[sub_i]) return;
            const sl = computeSpotlightProbeSlice(args.q_pos_start, args.q_m, self.query_start, self.query_end) orelse return;
            const mc = &self.eng.rn.w.mc;
            const nh: u64 = mc.num_attention_heads;
            const hd: u64 = mc.head_dim;
            const q_va = args.q_prep_va + @as(u64, sl.q_off) * nh * hd * @sizeOf(u16);
            const out_va = if (self.per_head)
                self.out_scores_va + @as(u64, sub_i) * nh * self.ctx_len * @sizeOf(f32)
            else
                self.out_scores_va;
            try self.eng.scoreQueryLayerQ(
                q_handle,
                args.layer_idx,
                args.seq_idx,
                q_va,
                sl.q_m,
                sl.q_pos_start,
                self.ctx_start,
                self.ctx_len,
                self.lse_va,
                if (self.per_head) 0 else self.layer_head_w_va[sub_i],
                self.layer_head_inv_temp_va[sub_i],
                out_va,
                self.inv_q_total,
                .{ .barrier = true, .flush_doorbell = false },
            );
        }
    };

    pub fn spotlightScore(
        self: *GlimmerEngine,
        allocator: std.mem.Allocator,
        req: backend_mod.SpotlightRequest,
    ) anyerror!backend_mod.SpotlightResult {
        if (self.hasActiveWork()) return error.EngineBusy;
        if (!self.supportsSpotlight()) return error.SpotlightNotSupported;
        try self.validateSpotlightRequest(req);

        const mc = &self.rn.w.mc;
        const n_glob = self.numGlobalLayers();
        const n_q: usize = mc.num_attention_heads;
        const n_total_heads = n_glob * n_q;
        const prefix_len = req.prefix_tokens.len;
        const ctx_start: u32 = @intCast(req.ctx_tok_start);
        const ctx_len: u32 = @intCast(req.ctx_tok_end - req.ctx_tok_start);
        const use_sidecar = (self.spotlight_head != null and req.heads.len == 0);
        const sidecar_mlp = if (use_sidecar)
            spotlightSidecarNeedsPerHead(true, self.spotlight_head.?.mlp_hidden, req.num_lines, ctx_len, self.cfg.max_seq_len)
        else
            false;
        const capture_per_head = req.per_head or sidecar_mlp;

        const layer_active = try allocator.alloc(bool, n_glob);
        defer allocator.free(layer_active);
        @memset(layer_active, false);

        const layer_head_w_va = try allocator.alloc(u64, n_glob);
        defer allocator.free(layer_head_w_va);
        @memset(layer_head_w_va, 0);

        const layer_head_inv_temp_va = try allocator.alloc(u64, n_glob);
        defer allocator.free(layer_head_inv_temp_va);
        @memset(layer_head_inv_temp_va, 0);

        const flat_weights = try allocator.alloc(f32, n_total_heads);
        defer allocator.free(flat_weights);
        @memset(flat_weights, 0.0);

        if (req.heads.len > 0) {
            const sub_by_layer = try allocator.alloc(?usize, self.rn.w.layers.len);
            defer allocator.free(sub_by_layer);
            for (0..self.rn.w.layers.len) |li| sub_by_layer[li] = self.globalLayerSubIdx(li);
            try backend_mod.normalizeSpotlightHeadWeights(
                allocator,
                req.heads,
                sub_by_layer,
                n_glob,
                n_q,
                flat_weights,
            );
            for (0..n_glob) |gi| {
                const src = flat_weights[gi * n_q ..][0..n_q];
                var active = capture_per_head;
                for (src) |w| {
                    if (w != 0.0) active = true;
                }
                layer_active[gi] = active;
            }
        } else if (use_sidecar) {
            const sh = self.spotlight_head.?;
            @memcpy(flat_weights, sh.head_weights[0..n_total_heads]);
            @memset(layer_active, true);
        } else {
            const first_gi: usize = switch (req.thinking) {
                .low => n_glob - @max(@as(usize, 1), n_glob / 3),
                .med => n_glob / 2,
                .high, .max => 0,
            };
            const active_layers = n_glob - first_gi;
            const uniform_w: f32 = 1.0 / @as(f32, @floatFromInt(active_layers * n_q));
            for (first_gi..n_glob) |gi| {
                @memset(flat_weights[gi * n_q ..][0..n_q], uniform_w);
                layer_active[gi] = true;
            }
            if (capture_per_head) @memset(layer_active, true);
        }

        var gpu_idle = true;
        const lse_bytes = std.math.mul(usize, @as(usize, self.rn.max_chunk) * n_q, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
        const lse_buf = try self.device.allocMem(self.rn.dev_idx, lse_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(lse_buf);

        const out_elems = if (capture_per_head)
            std.math.mul(usize, n_total_heads, ctx_len) catch return error.InvalidSpotlightRequest
        else
            ctx_len;
        const out_bytes = std.math.mul(usize, out_elems, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
        const out_buf = try self.device.allocMem(self.rn.dev_idx, out_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(out_buf);
        const out_host_bytes = out_buf.host_ptr orelse return error.OutOfMemory;

        var hw_buf_opt: ?hal.GpuBuf = null;
        defer if (gpu_idle) {
            if (hw_buf_opt) |hb| self.device.freeMem(hb);
        };
        if (!capture_per_head) {
            const hw_bytes = n_total_heads * @sizeOf(f32);
            const hw_buf = try self.device.allocMem(self.rn.dev_idx, hw_bytes, .host_pinned);
            hw_buf_opt = hw_buf;
            const hw_ptr = hw_buf.host_ptr orelse return error.OutOfMemory;
            const hw_f32: [*]f32 = @ptrCast(@alignCast(hw_ptr));
            @memcpy(hw_f32[0..n_total_heads], flat_weights);
            for (0..n_glob) |gi| {
                layer_head_w_va[gi] = hw_buf.va + gi * n_q * @sizeOf(f32);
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
                const it_buf = try self.device.allocMem(self.rn.dev_idx, it_bytes, .host_pinned);
                inv_t_buf_opt = it_buf;
                const it_ptr = it_buf.host_ptr orelse return error.OutOfMemory;
                const it_f32: [*]f32 = @ptrCast(@alignCast(it_ptr));
                @memcpy(it_f32[0..n_total_heads], sh.head_inv_temps[0..n_total_heads]);
                for (0..n_glob) |gi| {
                    layer_head_inv_temp_va[gi] = it_buf.va + gi * n_q * @sizeOf(f32);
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

        self.rn.spotlight = null;
        defer self.rn.spotlight = null;
        defer if (gpu_idle) {
            self.rn.freeSequenceAll(0);
            self.rn.resetRkvSideSlotAll(0) catch {};
        };
        errdefer {
            if (self.device.submitBarrier(self.rn.q, &.{}, self.rn.sig)) |_| {
                self.device.waitSignal(self.rn.q, self.rn.sig, 60_000_000_000) catch {
                    gpu_idle = false;
                };
            } else |_| {
                gpu_idle = false;
            }
        }

        // Evict idle cached radix blocks if needed so sequence 0 has room for prefix + query.
        var max_q_len: usize = 0;
        for (req.queries) |qr| max_q_len = @max(max_q_len, qr.tokens.len);
        const total_blks_needed = std.math.divCeil(usize, prefix_len + max_q_len + 2, types.KV_BLOCK_SIZE) catch return error.InvalidSpotlightRequest;
        const free_now = self.freeGlobalBlocksCount();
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

        for (req.queries, 0..) |q_item, qi| {
            self.rn.spotlight = null;
            self.rn.freeSequenceAll(0);
            self.rn.resetRkvSideSlotAll(0) catch {};
            var ppos: usize = 0;
            while (ppos < prefix_len) {
                const chunk = @min(self.rn.max_chunk, prefix_len - ppos);
                try self.rn.forwardSingleSeq(
                    0,
                    req.prefix_tokens[ppos .. ppos + chunk],
                    @intCast(ppos),
                    false,
                    false,
                    false,
                    null,
                    null,
                    &.{},
                    null,
                );
                ppos += chunk;
                self.total_prefill_tokens_computed += chunk;
            }

            @memset(out_host_bytes[0..out_bytes], 0);
            const q_end = q_item.resolvedEnd();
            cap.query_start = @intCast(prefix_len + q_item.probe_start);
            cap.query_end = @intCast(prefix_len + q_end);
            cap.inv_q_total = 1.0 / @as(f32, @floatFromInt(q_end - q_item.probe_start));
            self.rn.spotlight = .{ .ctx = &cap, .onLayer = SpotlightCaptureCtx.onLayer };

            var q_off: usize = 0;
            while (q_off < q_item.tokens.len) {
                const chunk = @min(self.rn.max_chunk, q_item.tokens.len - q_off);
                try self.rn.forwardSingleSeq(
                    0,
                    q_item.tokens[q_off .. q_off + chunk],
                    @intCast(prefix_len + q_off),
                    false,
                    false,
                    false,
                    null,
                    null,
                    &.{},
                    null,
                );
                q_off += chunk;
                self.total_prefill_tokens_computed += chunk;
            }
            self.rn.spotlight = null;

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
                for (self.rn.w.layers, 0..) |lw, li| {
                    if (lw.is_sliding) continue;
                    const gi = self.globalLayerSubIdx(li).?;
                    for (0..n_q) |h| {
                        const src_off = (gi * n_q + h) * ctx_len;
                        const h_buf = try allocator.alloc(f32, ctx_len);
                        @memcpy(h_buf, out_f32[src_off .. src_off + ctx_len]);
                        const w = flat_weights[gi * n_q + h];
                        if (w != 0.0) {
                            for (0..ctx_len) |ti| token_scores[ti] += h_buf[ti] * w;
                        }
                        head_scores[h_done] = .{
                            .layer = @intCast(li),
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
};

test "glimmer two-pass planner reserves DFlash-2 decode blocks before prefill" {
    const MockPool = struct {
        free_blocks: u32,
        evictable_blocks: u32,

        pub fn freeBlocksCount(self: *const @This()) u32 {
            return self.free_blocks;
        }

        pub fn evictRadixLru(self: *@This(), target_blocks: usize) usize {
            const take: u32 = @intCast(@min(target_blocks, @as(usize, self.evictable_blocks)));
            self.evictable_blocks -= take;
            self.free_blocks += take;
            return take;
        }
    };
    const bs = types.KV_BLOCK_SIZE;
    var pool = MockPool{ .free_blocks = 1, .evictable_blocks = 0 };
    const slots = [_]TwoPassPlanner.StepSlotView{
        .{ .in_use = true, .req_id = 1, .is_prefill = true, .prompt_len = bs * 4, .processed_pos = bs, .seq_pos = bs, .owned_blocks = 1, .dec_lookahead = 1 },
        .{ .in_use = true, .req_id = 2, .is_prefill = false, .prompt_len = 16, .processed_pos = 16, .seq_pos = bs - 2, .owned_blocks = 1, .dec_lookahead = 16 },
    };
    const plan = GlimmerStepPlanner.planTwoPassStep(&slots, 131_072, 512, true, &pool);
    try std.testing.expectEqual(@as(usize, 1), plan.n_dec);
    try std.testing.expectEqual(@as(u32, 1), plan.reserved_dec_blocks);
    try std.testing.expectEqual(@as(?usize, null), plan.pf_index);

    // Multi-ready pressure that leaves n_dec=1 with 1-token reservation must deny DFlash
    // when extra block_size KV blocks cannot be evicted, or allow it once Radix eviction succeeds.
    var tight_pool = MockPool{ .free_blocks = 0, .evictable_blocks = 0 };
    try std.testing.expect(!GlimmerEngine.ensureDFlashBlocks(1, 131_072, bs - 1, 16, &tight_pool));
    var evict_pool = MockPool{ .free_blocks = 0, .evictable_blocks = 1 };
    try std.testing.expect(GlimmerEngine.ensureDFlashBlocks(1, 131_072, bs - 1, 16, &evict_pool));

    // Unfinished decode victims remain requeueable when KV pool can hold them and limits aren't hit.
    try std.testing.expect(GlimmerEngine.canRequeueVictim(120, 131_072, 20, 512, 16));
    try std.testing.expect(!GlimmerEngine.canRequeueVictim(120, 131_072, 512, 512, 16));
    try std.testing.expect(!GlimmerEngine.canRequeueVictim(120, 131_072, 20, 512, 3));

    // SoloSpec lookahead is reserved ONLY when SoloSpec is eligible to run (single active slot, no waiters).
    try std.testing.expectEqual(@as(u32, 8), GlimmerEngine.selectDecodeLookahead(null, 8, 1, 1, 0));
    try std.testing.expectEqual(@as(u32, 1), GlimmerEngine.selectDecodeLookahead(null, 8, 1, 1, 1));
    try std.testing.expectEqual(@as(u32, 1), GlimmerEngine.selectDecodeLookahead(null, 8, 1, 2, 0));
    try std.testing.expectEqual(@as(u32, 1), GlimmerEngine.selectDecodeLookahead(null, 8, 2, 2, 0));
    try std.testing.expectEqual(@as(u32, 16), GlimmerEngine.selectDecodeLookahead(16, 8, 1, 2, 1));
}

test "glimmer KirKvO1 cache salt isolation, spec gating, and decode slot partitioning" {
    const cfg_a = kv_o1_mod.KvO1Config{
        .num_layers = 13,
        .num_kv_heads = 2,
        .head_dim_k = 128,
        .head_dim_v = 128,
    };
    var cfg_b = cfg_a;
    cfg_b.eta = 0.25;

    try std.testing.expectEqual(@as(u128, 0x1234), GlimmerEngine.effectiveKvO1CacheSalt(0x1234, null, .off));
    try std.testing.expectEqual(@as(u128, 0x1234), GlimmerEngine.effectiveKvO1CacheSalt(0x1234, cfg_a, .off));
    try std.testing.expect(GlimmerEngine.effectiveKvO1CacheSalt(0x1234, cfg_a, .shadow_observe) != 0x1234);
    try std.testing.expect(GlimmerEngine.effectiveKvO1CacheSalt(0x1234, cfg_a, .active_fuse) != GlimmerEngine.effectiveKvO1CacheSalt(0x1234, cfg_a, .shadow_observe));
    try std.testing.expect(GlimmerEngine.effectiveKvO1CacheSalt(0x1234, cfg_a, .active_fuse) != GlimmerEngine.effectiveKvO1CacheSalt(0x1234, cfg_b, .active_fuse));

    try std.testing.expect(!GlimmerEngine.canSpeculateWithKvO1(true));
    try std.testing.expect(GlimmerEngine.canSpeculateWithKvO1(false));
    try std.testing.expect(!GlimmerEngine.shouldRunSoloSpecForSlot(true, true));
    try std.testing.expect(!GlimmerEngine.shouldRunSoloSpecForSlot(false, true));
    try std.testing.expect(!GlimmerEngine.shouldRunSoloSpecForSlot(false, false));
    try std.testing.expect(GlimmerEngine.shouldRunSoloSpecForSlot(true, false));
    // Escalated .active_fuse Tier-0 slots still run on compact block tables, so both SoloSpec and DFlash2 stay blocked.
    try std.testing.expect(GlimmerEngine.shouldBlockSpeculationForKvO1(true, false));
    try std.testing.expect(GlimmerEngine.shouldBlockSpeculationForKvO1(false, true));
    try std.testing.expect(GlimmerEngine.shouldBlockSpeculationForKvO1(true, true));
    try std.testing.expect(!GlimmerEngine.shouldBlockSpeculationForKvO1(false, false));
    try std.testing.expect(!GlimmerEngine.shouldRunSoloSpecForSlot(true, GlimmerEngine.shouldBlockSpeculationForKvO1(false, true)));

    // Regression for PRRT_kwDOWFp85c7JJddg: .active_fuse clears both speculator configs
    // before preflight/engine initialization so drafters are never priced or allocated.
    const base_spec_cfg = types.EngineConfig{
        .dflash2_model_spec = "/tmp/dflash2",
        .solospec_adapter_spec = "/tmp/solospec",
    };
    const off_norm = GlimmerEngine.normalizeConfigForKvO1(base_spec_cfg);
    try std.testing.expect(off_norm.dflash2_model_spec != null);
    try std.testing.expect(off_norm.solospec_adapter_spec != null);

    var sh_cfg = base_spec_cfg;
    sh_cfg.kv_o1 = kv_o1_mod.KvO1EngineOptions.fromBudget(.shadow_observe, 4096);
    const sh_norm = GlimmerEngine.normalizeConfigForKvO1(sh_cfg);
    try std.testing.expect(sh_norm.dflash2_model_spec != null);
    try std.testing.expect(sh_norm.solospec_adapter_spec != null);

    var on_cfg = base_spec_cfg;
    on_cfg.kv_o1 = kv_o1_mod.KvO1EngineOptions.fromBudget(.active_fuse, 4096);
    const on_norm = GlimmerEngine.normalizeConfigForKvO1(on_cfg);
    try std.testing.expectEqual(@as(?[]const u8, null), on_norm.dflash2_model_spec);
    try std.testing.expectEqual(@as(?[]const u8, null), on_norm.solospec_adapter_spec);

    var s0: usize = 0;
    var s1: usize = 1;
    var s2: usize = 2;
    var s3: usize = 3;
    const all_slots = [_]*usize{ &s0, &s1, &s2, &s3 };
    const flags = [_]bool{ true, false, true, false };
    var o1_out: [4]*usize = undefined;
    var batch_out: [4]*usize = undefined;
    const part = GlimmerEngine.partitionDecodeSlots(*usize, &all_slots, &flags, &o1_out, &batch_out);
    try std.testing.expectEqual(@as(usize, 2), part.o1_len);
    try std.testing.expectEqual(@as(usize, 2), part.batch_len);
    try std.testing.expectEqual(@as(usize, 0), o1_out[0].*);
    try std.testing.expectEqual(@as(usize, 2), o1_out[1].*);
    try std.testing.expectEqual(@as(usize, 1), batch_out[0].*);
    try std.testing.expectEqual(@as(usize, 3), batch_out[1].*);

    // Hybrid Glimmer (has_swa == true) keeps kept_prefix=0 so SWA KV recomputes cleanly,
    // while resuming KirKvO1 Tier 1 at kvo1_restored_pos without double-counting prefix tokens.
    const hyb_hit = GlimmerEngine.planKvO1Admission(true, 0, 32, true);
    try std.testing.expectEqual(@as(usize, 0), hyb_hit.kept_prefix);
    try std.testing.expectEqual(@as(usize, 32), hyb_hit.kvo1_restored_pos);
    try std.testing.expect(!hyb_hit.escalate);
    try std.testing.expect(GlimmerEngine.shouldSkipKvO1DuringPrefill(0, hyb_hit.kvo1_restored_pos));
    try std.testing.expect(GlimmerEngine.shouldSkipKvO1DuringPrefill(31, hyb_hit.kvo1_restored_pos));
    try std.testing.expect(!GlimmerEngine.shouldSkipKvO1DuringPrefill(32, hyb_hit.kvo1_restored_pos));

    const hyb_miss = GlimmerEngine.planKvO1Admission(true, 0, null, false);
    try std.testing.expectEqual(@as(usize, 0), hyb_miss.kept_prefix);
    try std.testing.expectEqual(@as(usize, 0), hyb_miss.kvo1_restored_pos);
    try std.testing.expect(!hyb_miss.escalate);

    // Non-hybrid (Radix-backed) restores on hit and fails closed on miss.
    const rad_hit = GlimmerEngine.planKvO1Admission(false, 32, 32, true);
    try std.testing.expectEqual(@as(usize, 32), rad_hit.kept_prefix);
    try std.testing.expect(!rad_hit.escalate);
    const rad_miss = GlimmerEngine.planKvO1Admission(false, 32, 32, false);
    try std.testing.expectEqual(@as(usize, 32), rad_miss.kept_prefix);
    try std.testing.expect(rad_miss.escalate);
    const rad_fresh = GlimmerEngine.planKvO1Admission(false, 0, null, false);
    try std.testing.expect(!rad_fresh.escalate);
}

test "glimmer Spotlight GQA ABI builder, probe slicing, and shape validation" {
    const a_f16 = try buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .num_q_heads = 32,
        .num_kv_heads = 2,
        .head_dim = 128,
        .kv_mode = .fp16,
        .q_m = 4,
        .q_pos_start = 100,
        .ctx_start = 0,
        .ctx_len = 100,
        .inv_q_total = 0.25,
    });
    try std.testing.expectEqual(@as(u32, abi.HIX2_SPOTLIGHT_GQA_KV_BLOCK_HEAD_MAJOR), a_f16.kv_layout);
    try std.testing.expectEqual(@as(u32, abi.HIX2_SPOTLIGHT_GQA_KV_MODE_FP16), a_f16.kv_mode);
    try std.testing.expectEqual(@as(u32, types.KV_BLOCK_SIZE), a_f16.block_size);
    try std.testing.expectEqual(@as(u32, 0), a_f16.window);
    try std.testing.expectEqual(@as(u64, 0), a_f16.sinks_va);
    try std.testing.expectEqual(@as(u64, 0), a_f16.q_scale_va);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / @sqrt(128.0)), a_f16.attn_scale, 1.0e-6);

    const a_i8 = try buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .num_q_heads = 32,
        .num_kv_heads = 2,
        .head_dim = 128,
        .kv_mode = .int8_per32,
        .q_m = 4,
        .q_pos_start = 100,
        .ctx_start = 0,
        .ctx_len = 100,
        .inv_q_total = 0.25,
    });
    try std.testing.expectEqual(@as(u32, abi.HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PER32), a_i8.kv_mode);

    try std.testing.expectError(error.InvalidSpotlightRequest, buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .num_q_heads = 32,
        .num_kv_heads = 3,
        .head_dim = 128,
        .kv_mode = .fp16,
        .q_m = 4,
        .q_pos_start = 100,
        .ctx_start = 0,
        .ctx_len = 100,
        .inv_q_total = 0.25,
    }));

    try std.testing.expect(computeSpotlightProbeSlice(10, 8, 20, 24) == null);
    const sl = computeSpotlightProbeSlice(10, 8, 12, 24).?;
    try std.testing.expectEqual(@as(u32, 2), sl.q_off);
    try std.testing.expectEqual(@as(u32, 6), sl.q_m);
    try std.testing.expectEqual(@as(u32, 12), sl.q_pos_start);
}
