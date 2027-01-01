const std = @import("std");
const abi = @import("abi");
const util = @import("util").common;
const sampling_util = @import("util").sampling;
const hal = @import("../../hal/hal.zig");
const cpu_isa = @import("../../cpu/isa.zig");
const cpu_pool = @import("../../cpu/pool.zig");
const cpu_moe = @import("../../cpu/moe_expert.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const backend_mod = @import("../backend.zig");
const spotlight_head_mod = @import("../spotlight_head.zig");
const mm = @import("../../server/multimodal_decode.zig");
const api = @import("../../server/openai_anthropic.zig");
const vcn = @import("../../hal/vcn.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const qwen4_cfg = @import("config.zig");
const ngram = @import("ngram.zig");
const megakernel = @import("megakernel.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const pp_coord = @import("../../sched/pp_coord.zig");
const p2p_pp = @import("../../hal/p2p_pp.zig");
const chunk_policy = @import("../../sched/chunk_policy.zig");
const prof_mod = @import("../../sched/prof.zig");
const step_pipeline_mod = @import("../../sched/step_pipeline.zig");
const wait_queue = @import("../../sched/wait_queue.zig");
const types = @import("types.zig");
const glp_runtime = @import("../glp_runtime.zig");
const hi2_v6_twopass = @import("../hi2_v6_twopass.zig");
const weights = @import("weights.zig");
const fitq2_loader = @import("fitq2_loader.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");

fn isFitqAnyPath(pack_path: []const u8) bool {
    if (std.mem.endsWith(u8, pack_path, ".fitq")) return true;
    var threaded = std.Io.Threaded.init_single_threaded;
    return fitq2_loader.isFitq2Path(threaded.io(), pack_path);
}
const qsa_ws = @import("qsa_ws.zig");
const qsa_kvstream_mod = @import("qsa_kvstream.zig");
const forward = @import("forward.zig");
const spec = @import("../../spec/spec.zig");
const spec_common = @import("spec_common.zig");
const mtp_mod = @import("mtp.zig");
const dflash2_mod = @import("dflash2.zig");
const solospec_mod = @import("solospec.zig");
const vision_mod = @import("vision.zig");
const cpu_tail = @import("../../cpu/cpu_tail.zig");

/// Runtime state for concurrent host CPU cold-expert MoE tail execution across TP ranks.
pub const Qwen4CpuTailRuntime = struct {
    allocator: std.mem.Allocator,
    config: cpu_tail.Hix2CpuTailConfig,
    watchdog: cpu_tail.Hix2CpuTailWatchdog,
    pool: *cpu_tail.Hix2CpuTailPool,
    tp_world: usize,
    max_pairs: usize,
    mailbox_mem: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined,
    gpu_rids_mem: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined,
    mailboxes: [abi.HIX2_TP_MAX_WORLD]cpu_tail.Hix2CpuTailMailbox = undefined,
    gpu_rids_host: [abi.HIX2_TP_MAX_WORLD][]u32 = undefined,
    ring_sigs: [abi.HIX2_TP_MAX_WORLD][cpu_tail.RING_SLOTS]hal.Signal = undefined,
    ring_armed: [abi.HIX2_TP_MAX_WORLD][cpu_tail.RING_SLOTS]bool = @splat(@splat(false)),
    host_cold_items: []cpu_tail.PartitionItem,
    v5_jobs_scratch: []cpu_moe.Hi2V5KFirstExpertJob,
    v6_jobs_scratch: []cpu_moe.Hi2V6ExpertJob,
    logged_watchdog_trip: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        tp_world: usize,
        raw_cfg: cpu_tail.Hix2CpuTailConfig,
        hidden: u32,
        inter_local: u32,
        top_k: u32,
    ) !Qwen4CpuTailRuntime {
        var cfg = raw_cfg;
        const cap_m = @max(@as(u32, 1), 255 / @max(@as(u32, 1), top_k));
        if (cfg.max_m > cap_m) cfg.max_m = cap_m;
        const max_pairs: usize = @as(usize, cfg.max_m) * @as(usize, @max(@as(u32, 1), top_k));

        const pool = try cpu_tail.Hix2CpuTailPool.init(allocator, cfg, max_pairs, hidden, inter_local);
        errdefer pool.deinit();

        const host_cold_items = try allocator.alloc(cpu_tail.PartitionItem, max_pairs);
        errdefer allocator.free(host_cold_items);
        const v5_jobs_scratch = try allocator.alloc(cpu_moe.Hi2V5KFirstExpertJob, max_pairs);
        errdefer allocator.free(v5_jobs_scratch);
        const v6_jobs_scratch = try allocator.alloc(cpu_moe.Hi2V6ExpertJob, max_pairs);
        errdefer allocator.free(v6_jobs_scratch);

        var rt = Qwen4CpuTailRuntime{
            .allocator = allocator,
            .config = cfg,
            .watchdog = cpu_tail.Hix2CpuTailWatchdog.init(cfg.max_timeouts),
            .pool = pool,
            .tp_world = tp_world,
            .max_pairs = max_pairs,
            .host_cold_items = host_cold_items,
            .v5_jobs_scratch = v5_jobs_scratch,
            .v6_jobs_scratch = v6_jobs_scratch,
        };

        const mbox_bytes = cpu_tail.Hix2CpuTailMailbox.requiredBytes(cfg.max_m, max_pairs, hidden);
        const rids_bytes = cpu_tail.RING_SLOTS * max_pairs * @sizeOf(u32);
        var inited_ranks: usize = 0;
        errdefer for (0..inited_ranks) |ri| {
            for (0..cpu_tail.RING_SLOTS) |si| device.freeSignal(@intCast(ri), rt.ring_sigs[ri][si]);
            device.freeMem(rt.gpu_rids_mem[ri]);
            device.freeMem(rt.mailbox_mem[ri]);
        };

        for (0..tp_world) |r| {
            const dev_idx: u32 = @intCast(r);
            const mb_buf = try device.allocMem(dev_idx, mbox_bytes, .host_pinned);
            errdefer device.freeMem(mb_buf);
            const mb_hp = mb_buf.host_ptr orelse return error.Unsupported;

            const rid_buf = try device.allocMem(dev_idx, rids_bytes, .host_pinned);
            errdefer device.freeMem(rid_buf);
            const rid_hp = rid_buf.host_ptr orelse return error.Unsupported;

            rt.mailbox_mem[r] = mb_buf;
            rt.gpu_rids_mem[r] = rid_buf;
            rt.mailboxes[r] = try cpu_tail.Hix2CpuTailMailbox.initFromBuffer(mb_hp[0..mbox_bytes], mb_buf.va, cfg.max_m, max_pairs, hidden);
            rt.gpu_rids_host[r] = @as([*]u32, @ptrCast(@alignCast(rid_hp)))[0 .. cpu_tail.RING_SLOTS * max_pairs];

            var sigs_inited: usize = 0;
            errdefer for (0..sigs_inited) |si| device.freeSignal(dev_idx, rt.ring_sigs[r][si]);
            for (0..cpu_tail.RING_SLOTS) |s| {
                rt.ring_sigs[r][s] = try device.allocSignal(dev_idx);
                sigs_inited = s + 1;
            }
            inited_ranks = r + 1;
        }

        std.log.info(
            "[hix2-cpu-tail] enabled isa={s} workers={d} max_m={d} watchdog_ms={d} max_timeouts={d}",
            .{ @tagName(pool.active_isa), pool.core_plan.worker_count, cfg.max_m, cfg.watchdog_ms, cfg.max_timeouts },
        );
        return rt;
    }

    pub fn deinit(self: *Qwen4CpuTailRuntime, device: hal.DeviceHAL) void {
        self.pool.deinit();
        for (0..self.tp_world) |r| {
            const dev_idx: u32 = @intCast(r);
            for (0..cpu_tail.RING_SLOTS) |s| {
                device.freeSignal(dev_idx, self.ring_sigs[r][s]);
            }
            device.freeMem(self.gpu_rids_mem[r]);
            device.freeMem(self.mailbox_mem[r]);
        }
        self.allocator.free(self.host_cold_items);
        self.allocator.free(self.v5_jobs_scratch);
        self.allocator.free(self.v6_jobs_scratch);
        self.* = undefined;
    }
};

/// Lightweight banked state snapshot pool for non-head PP stages during speculative verify.
/// Mirrors `MtpRankRuntime`'s `fixed_groups` layout without allocating MTP weights or logits.
const PpVerifyBankPool = struct {
    const NUM_POOLS: usize = 7;
    const CHUNK_BYTES: usize = 128 * 1024;
    arena: arena_mod.VramArena,
    pools: [NUM_POOLS]arena_mod.VramSlice,
    descs_buf: hal.GpuBuf,
    descs_host: []abi.Hix2BatchCopyDesc,

    fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        ref_slot: *const types.Qwen4SeqSlot,
    ) !PpVerifyBankPool {
        var stride: usize = 0;
        var max_descs: usize = 0;
        const groups = [_][]const arena_mod.VramSlice{
            ref_slot.ple_conv_state,
            ref_slot.gdn_conv_state,
            ref_slot.gdn_rec_state,
            ref_slot.qsa_idx_k_ring,
        };
        for (groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) max_descs += (s.size + CHUNK_BYTES - 1) / CHUNK_BYTES;
                stride += std.mem.alignForward(usize, s.size, 256);
            }
        }
        const aligned_stride = std.mem.alignForward(usize, @max(stride, 64), 256);
        var arena = try arena_mod.VramArena.init(device, dev_idx, NUM_POOLS * (aligned_stride + 256) + 4096, mem_kind);
        errdefer arena.deinit(device);
        var pools: [NUM_POOLS]arena_mod.VramSlice = undefined;
        for (0..NUM_POOLS) |pi| pools[pi] = try arena.alloc(aligned_stride, 256);
        const cap_descs = @max(max_descs, 1);
        const descs_buf = try device.allocMem(dev_idx, cap_descs * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        errdefer device.freeMem(descs_buf);
        const descs_host = try allocator.alloc(abi.Hix2BatchCopyDesc, cap_descs);
        return .{
            .arena = arena,
            .pools = pools,
            .descs_buf = descs_buf,
            .descs_host = descs_host,
        };
    }

    fn deinit(self: *PpVerifyBankPool, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        allocator.free(self.descs_host);
        device.freeMem(self.descs_buf);
        self.arena.deinit(device);
        self.* = undefined;
    }

    fn submitBankToLive(
        self: *PpVerifyBankPool,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        bank: u8,
        opts: hal.DispatchOpts,
    ) !void {
        std.debug.assert(bank >= 1 and bank <= NUM_POOLS);
        const pool_va = self.pools[bank - 1].va;
        var off: usize = 0;
        var n_descs: usize = 0;
        const groups = [_][]const arena_mod.VramSlice{
            sl.ple_conv_state,
            sl.gdn_conv_state,
            sl.gdn_rec_state,
            sl.qsa_idx_k_ring,
        };
        for (groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    const snap_va = pool_va + off;
                    var chunk_off: usize = 0;
                    while (chunk_off < s.size) {
                        const cb = @min(CHUNK_BYTES, s.size - chunk_off);
                        self.descs_host[n_descs] = .{
                            .src_va = snap_va + chunk_off,
                            .dst_va = s.va + chunk_off,
                            .count_u32 = @intCast(cb / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                        chunk_off += cb;
                    }
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
        if (n_descs == 0) return;
        const bytes = n_descs * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.descs_buf.host_ptr) |hp| {
            @memcpy(hp[0..bytes], std.mem.sliceAsBytes(self.descs_host[0..n_descs]));
            spec.driver.releaseHostFence();
        } else {
            try device.copyH2D(self.descs_buf, 0, std.mem.sliceAsBytes(self.descs_host[0..n_descs]));
        }
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.descs_buf.va,
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }
};

pub const Qwen4Engine = struct {
    allocator: std.mem.Allocator,
    locked_alloc: util.LockedAllocator,
    mapped_pack: ?[]align(4096) const u8 = null,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    drain_sig: hal.Signal,
    cfg: types.Qwen4EngineConfig,
    k: types.Qwen4Kernels,
    w: weights.Qwen4Weights,
    tp_world: u32 = 1,
    tp_group: ?p2p_tp.TpGroup = null,
    owns_tp_group: bool = false,
    pp_stage: ?pp_plan.StageSlice = null,
    pp_in: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel = @splat(null),
    pp_out: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel = @splat(null),
    pp_seq: u32 = 1,
    pp_last_max_draft: u32 = 5,
    pp_prof_steps: u64 = 0,
    pp_prof_pf_hits: u64 = 0,
    pp_prof_k_sum: u64 = 0,
    pp_prof_acc_sum: u64 = 0,
    pp_prof_draft_ns: u64 = 0,
    pp_prof_verify_ns: u64 = 0,
    pp_prof_copy_ns: u64 = 0,
    pp_prof_mtp_ns: u64 = 0,
    pp_prof_last_ns: i128 = 0,
    peer_ranks: []weights.Qwen4PeerRank = &.{},
    tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    host_tp_logits: []f32 = &.{},
    /// Lazily allocated scratch buffer for TP=1 logprobs/prompt_logprobs extraction (zero overhead when unused).
    host_logprobs_logits: []f32 = &.{},

    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager = null,
    qsa_kvstream: ?qsa_kvstream_mod.QsaKvStream = null,
    qsa_ws: ?qsa_ws.QsaWsRuntime = null,
    spotlight: ?*const types.Qwen4SpotlightCapture = null,
    spotlight_head: ?spotlight_head_mod.SpotlightHead = null,
    pending_spotlights: std.ArrayList(*PendingSpotlightJob) = .empty,
    active_spotlights: std.ArrayList(*ActiveSpotlightJob) = .empty,
    spotlight_results: std.ArrayList(backend_mod.SpotlightCompletion) = .empty,
    next_spotlight_job_id: u64 = 1,
    prefer_spotlight_admit: bool = false,
    radix: ?RadixMod.RadixTree = null,
    kv_q_copy: ?hal.QueueHandle = null,
    owns_kv_q_copy: bool = false,
    kv_offload: ?KvOffloadMod.KvOffloadStore = null,
    snaps: []weights.Qwen4SnapSlot,
    vram_snap: ?weights.VramQwen4PrefixSnapshot = null,
    pp_verify_pools: [abi.HIX2_TP_MAX_WORLD]?PpVerifyBankPool = @splat(null),
    tp_logits_stage: ?hal.GpuBuf = null,
    snap_lru_clock: u64 = 0,
    scratch: types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,

    waiting: std.ArrayList(weights.Qwen4WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},

    zero_descs_buf: hal.GpuBuf,
    zero_descs_per_slot: usize,
    host_ngram_rids: []u64,
    host_ngram_f16: []u16,
    host_rids: []u32,
    host_wave_rids: []u32,
    host_pred_rids: []u32,
    host_uniq_eids: []u32,
    host_batch_toks: []u32,
    host_batch_out_toks: []u32,
    batch_tok_offs: []u32,
    batch_sample_idx: []u32,
    batch_ple_slices: []types.PleSeqSlice,
    batch_items: []types.BatchSeqItem,
    batch_cands: []types.StepCandidate,
    ple_worker: *weights.PleWorker,
    ple_buf_idx: u8 = 0,
    max_split_toks: u32 = 4,
    disk_ple_jobs: []ngram.DiskPleReader.GatherJob,
    disk_ple_reader: ?ngram.DiskPleReader = null,
    mega_worker: ?megakernel.Qwen4MegaWorker = null,
    verify_mega_worker: ?megakernel.Qwen4VerifyMegaWorker = null,
    peer_mega_workers: [abi.HIX2_TP_MAX_WORLD - 1]?megakernel.Qwen4MegaWorker = @splat(null),
    peer_verify_mega_workers: [abi.HIX2_TP_MAX_WORLD - 1]?megakernel.Qwen4VerifyMegaWorker = @splat(null),
    hi2v7_mega_desc_arenas: [abi.HIX2_TP_MAX_WORLD]?arena_mod.VramArena = @splat(null),
    vision: ?vision_mod.Qwen4Vision = null,
    vcn_ctx: ?vcn.VcnContext = null,
    vcn_pool: ?vcn_pool_mod.VcnVisionPool = null,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_megakernel_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_ragged_steps: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_kv_offload_demotions: u64 = 0,
    total_kv_offload_promotions: u64 = 0,
    total_seq_swaps_out: u64 = 0,
    total_seq_swaps_in: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_vcn_decodes: u64 = 0,
    graph_cache: types.Qwen4GraphCache = .{},
    split_graph_cache: types.Qwen4SplitGraphCache = .{},
    graph_hits: u64 = 0,
    graph_captures: u64 = 0,
    mixed_policy: chunk_policy.MixedBatchPolicy,
    mixed_prefill_override: u32 = 0,
    step_io_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
    step_io_tok_stride: usize = 0,
    step_io_out_stride: usize = 0,
    step_io_out_off: usize = 0,
    step_io_slot: u8 = 0,
    step_pipeline: step_pipeline_mod.StepPipelineState = .{},
    next_arrival_seq: u64 = 1,
    chunk_sigs: [abi.HIX2_TP_MAX_WORLD][2]hal.Signal = undefined,
    chunk_sigs_inited: bool = false,
    chunk_inflight: [2]bool = .{ false, false },
    ple_job_pending: bool = false,
    mtp: ?mtp_mod.MtpRuntime = null,
    mtp_capture_sync: bool = false,
    prefill_mtp_handoff: bool = false,
    dflash2: ?dflash2_mod.DFlash2Runtime = null,
    dflash2_capture_active: bool = false,
    solospec: ?solospec_mod.SoloSpecRuntime = null,
    solospec_draft_active: bool = false,
    cpu_tail: ?Qwen4CpuTailRuntime = null,
    dflash2_num_aux: u32 = 0,
    dflash2_target_layers: [16]u32 = @splat(0),
    dflash2_aux_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    steer: ?types.Qwen4SteerRuntime = null,
    prof: ?*prof_mod.ProfSession = null,
    moe_cpu_pool: ?*cpu_pool.ThreadPool = null,
    moe_cpu_vt: ?*const cpu_isa.KernelVTable = null,
    moe_cold_ws: ?cpu_moe.ColdKFirstWorkspace = null,
    moe_hybrid_host_buf: ?hal.GpuBuf = null,
    prof_mem_sync_countdown: u32 = 0,
    hc_hybrid_enabled: bool = true,
    hc_up_shard_enabled: bool = false,
    strict_prefer_prefill_next: bool = false,
    strict_decode_cursor: usize = 0,
    twopass_pf_enabled: bool = false,
    twopass_pf_min_m: u32 = hi2_v6_twopass.DEFAULT_MIN_M,

    pub const MEGA_SUPPORTS_TP: bool =
        @hasDecl(megakernel, "SUPPORTS_TP") or
        @hasField(megakernel.BuildConfig, "tp_world");
    pub const MEGA_SUPPORTS_HI2_V6: bool =
        @hasDecl(megakernel, "SUPPORTS_HI2_V6") or
        @hasField(megakernel.BuildConfig, "quant_format") or
        @hasField(megakernel.BuildConfig, "is_v6") or
        @hasField(megakernel.LayerBuildInput, "is_v6");
    pub const MEGA_SUPPORTS_FITQ2: bool = @hasDecl(megakernel, "SUPPORTS_FITQ2");
    pub const MEGA_SUPPORTS_HI2_V7: bool = @hasDecl(megakernel, "SUPPORTS_HI2_V7");

    const FITQ2_MEGA_V4_MASK: u32 =
        (((@as(u32, 1) << 7) - 1) << abi.HIX2_FITQ_CODE_FQ1P75) |
        (((@as(u32, 1) << 3) - 1) << abi.HIX2_FITQ_CODE_FQ5) |
        (@as(u32, 1) << abi.HIX2_FITQ_CODE_V2_PLAIN8);

    pub fn supportsQuantForMegakernel(mc: *const model_config.ModelConfig) bool {
        if (mc.quant_format == .hi2_v5_0) return true;
        if (MEGA_SUPPORTS_HI2_V6 and mc.quant_format.isHi2V6()) return true;
        if (MEGA_SUPPORTS_FITQ2 and mc.quant_format == .fitq) return true;
        if (MEGA_SUPPORTS_HI2_V7 and mc.quant_format == .hi2_v7_0) return true;
        return false;
    }

    fn hi2v7CidMegaEligible(cid: u8) bool {
        return switch (cid) {
            5, 6, 9, 10, 17, 18, 38,
            abi.HIX2_HI2V7_CID_PLAIN8,
            abi.HIX2_HI2V7_CID_W4NL_PERM,
            abi.HIX2_HI2V7_CID_MXFP_E2M1_K2,
            abi.HIX2_HI2V7_CID_MXFP_E2M1_K3,
            abi.HIX2_HI2V7_CID_DRAFT_U2,
            => true,
            else => false,
        };
    }

    fn hi2v7MatMegaEligible(m: hi2_v7_loader.Hi2V7Mat, is_expert: bool, allow_outlier: bool, label: []const u8) bool {
        if (!hi2v7CidMegaEligible(m.uniform_cid)) {
            std.log.warn("hi2v7 verify_mega skip {s}: unsupported cid={d}", .{ label, m.uniform_cid });
            return false;
        }
        if ((m.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: HAS_CB3", .{label});
            return false;
        }
        if (is_expert and (m.flags & abi.HIX2_HI2V7_FLAG_HAS_W4NL_LUT) != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: expert HAS_W4NL_LUT", .{label});
            return false;
        }
        if (!allow_outlier and m.k_out != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: k_out={d}", .{ label, m.k_out });
            return false;
        }
        if (m.blk_k != 0 and m.exp_u4_va != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: blk_k={d} exp_u4!=0", .{ label, m.blk_k });
            return false;
        }
        if (m.rot_in > 128 or (m.rot_out != 1 and m.rot_out != 128)) {
            std.log.warn("hi2v7 verify_mega skip {s}: rot_in={d} rot_out={d}", .{ label, m.rot_in, m.rot_out });
            return false;
        }
        if (m.cols == 0 or m.rows == 0) return false;
        if ((m.cols & 127) != 0 or (m.rows & 15) != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: unaligned {d}x{d}", .{ label, m.rows, m.cols });
            return false;
        }
        if (m.rot_out == 128 and (m.rows & 127) != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: rot_out=128 rows={d}", .{ label, m.rows });
            return false;
        }
        if (m.col_off != 0 or m.row_off != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: col_off={d} row_off={d}", .{ label, m.col_off, m.row_off });
            return false;
        }
        if (m.rot_out == 128 and (m.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0 and m.post_unrot_scale_va == 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: missing post_unrot_scale_va", .{label});
            return false;
        }
        if (m.inv_col_scale_va != 0) {
            std.log.warn("hi2v7 verify_mega skip {s}: inv_col_scale_va!=0", .{label});
            return false;
        }
        return true;
    }

    fn hi2v7HandleMegaEligible(vh: *const types.V5WeightHandle, label: []const u8) bool {
        if (!vh.isV7()) return false;
        const m7 = vh.v7_mat0 orelse return false;
        return hi2v7MatMegaEligible(m7, false, false, label);
    }

    fn hi2v7RankMegaEligible(rw: *const weights.Qwen4Weights) bool {
        if (!hi2v7HandleMegaEligible(&rw.lm_head, "lm_head")) return false;
        for (rw.layers) |*lw| {
            switch (lw.attn) {
                .gdn => |*gw| {
                    if (!hi2v7HandleMegaEligible(&gw.qkv, "gdn.qkv")) return false;
                    if (!hi2v7HandleMegaEligible(&gw.z, "gdn.z")) return false;
                    if (!hi2v7HandleMegaEligible(&gw.out, "gdn.out")) return false;
                },
                .qsa => |*qw| {
                    if (!hi2v7HandleMegaEligible(&qw.q, "qsa.q")) return false;
                    if (!hi2v7HandleMegaEligible(&qw.k, "qsa.k")) return false;
                    if (!hi2v7HandleMegaEligible(&qw.v, "qsa.v")) return false;
                    if (!hi2v7HandleMegaEligible(&qw.o, "qsa.o")) return false;
                },
            }
            const e13 = lw.moe.v7_w13 orelse return false;
            const e2 = lw.moe.v7_w2 orelse return false;
            if (e13.len == 0 or e13.len != e2.len) return false;
            for (e13) |m13| {
                if (m13.desc_va == 0) continue;
                if (!hi2v7MatMegaEligible(m13, true, true, "moe.w13")) return false;
            }
            for (e2) |m2| {
                if (m2.desc_va == 0) continue;
                if (!hi2v7MatMegaEligible(m2, true, false, "moe.w2")) return false;
            }
            if (!hi2v7HandleMegaEligible(&lw.moe.sh_gate, "moe.sh_gate")) return false;
            if (!hi2v7HandleMegaEligible(&lw.moe.sh_up, "moe.sh_up")) return false;
            if (!hi2v7HandleMegaEligible(&lw.moe.sh_down, "moe.sh_down")) return false;
        }
        return true;
    }

    fn supportsHi2V7Megakernel(self: *const Qwen4Engine) bool {
        if (!MEGA_SUPPORTS_HI2_V7 or !self.w.has_hi2v7) return true;
        const world: usize = @as(usize, @intCast(@max(@as(u32, 1), self.tp_world)));
        for (0..world) |r| {
            const rw = if (r == 0) &self.w else blk_pr: {
                if (r - 1 >= self.peer_ranks.len) return false;
                break :blk_pr &self.peer_ranks[r - 1].w;
            };
            if (!hi2v7RankMegaEligible(rw)) return false;
        }
        return true;
    }

    fn makeHi2V7MegaDesc(m: hi2_v7_loader.Hi2V7Mat, lut_words: [4]u32) abi.Hix2Hi2V7Desc {
        const outer_svh_post = (m.rot_out == 128 and (m.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0);
        return .{
            .codes_va = m.codes_va,
            .row_scale_va = if (outer_svh_post) m.post_unrot_scale_va else m.row_scale_va,
            .qad_scale_mult_va = if (outer_svh_post) 0 else m.qad_scale_mult_va,
            .exp_u4_va = m.exp_u4_va,
            .out_idx_va = m.out_idx_va,
            .out_w_va = m.out_w_va,
            .out_scale_va = m.out_scale_va,
            .draft_scale_va = m.draft_scale_va,
            .draft_zp_va = m.draft_zp_va,
            .w4nl_lut_words = lut_words,
            .r_total = m.rows,
            .k_cols = m.cols,
            .n_words = m.n_words,
            .flags = m.flags,
            .blk_k = m.blk_k,
            .rot_in = m.rot_in,
            .rot_out = m.rot_out,
            .k_out = m.k_out,
            .uniform_cid = m.uniform_cid,
            .tile_order = abi.HIX2_HI2V7_TILE_ORDER_INPUT_MAJOR,
            .col_seed = m.col_seed,
            .row_seed = m.row_seed,
            ._pad0 = 0,
        };
    }

    fn uploadHi2V7MegaDescSlice(
        device: hal.DeviceHAL,
        arena: *arena_mod.VramArena,
        vh: *const types.V5WeightHandle,
    ) !u64 {
        const m = vh.v7_mat0.?;
        const d = makeHi2V7MegaDesc(m, m.w4nl_lut_words);
        return (try arena.allocUpload(device, std.mem.asBytes(&d), 256)).va;
    }

    fn uploadHi2V7MegaExpertArray(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *arena_mod.VramArena,
        mats: []const hi2_v7_loader.Hi2V7Mat,
        ep_world: u32,
    ) !u64 {
        const eff_ep: usize = if (ep_world > 1) @intCast(ep_world) else 1;
        if (mats.len == 0 or mats.len % eff_ep != 0) return error.InvalidMoeEpExpertCount;
        const n_local = mats.len / eff_ep;
        const descs = try allocator.alloc(abi.Hix2Hi2V7Desc, n_local);
        defer allocator.free(descs);
        @memset(descs, std.mem.zeroes(abi.Hix2Hi2V7Desc));
        for (mats, 0..) |m, e| {
            if (m.desc_va == 0) continue;
            descs[e / eff_ep] = makeHi2V7MegaDesc(m, m.w4nl_lut_words);
        }
        return (try arena.allocUpload(device, std.mem.sliceAsBytes(descs), 256)).va;
    }

    fn fitq2HandleMegaEligible(vh: *const types.V5WeightHandle) bool {
        if (!vh.isFitq2()) return false;
        const d = vh.fitq_desc0;
        const max_rot_in = @max(d.rot_in, vh.fitq_max_rot_in);
        if (max_rot_in > 128 or d.rot_out > 128) return false;
        if (!vh.fitq_uniform_rot_out) return false;
        if ((d.k_cols & 127) != 0 or (d.r_total & 15) != 0) return false;
        if (d.k_cols == 0 or d.r_total == 0) return false;
        if ((d.rot_out > 1 or vh.fitq_has_out_rot) and (d.r_total & 127) != 0) return false;
        const mask: u32 = if (vh.fitq_code_mask != 0) vh.fitq_code_mask else (@as(u32, 1) << @intCast(d.code));
        if ((mask & ~FITQ2_MEGA_V4_MASK) != 0) return false;
        return true;
    }

    fn fitq2RankMegaEligible(self: *const Qwen4Engine, rw: *const weights.Qwen4Weights, rs: *const types.Qwen4Scratch, max_k_blk: u64, h_blk: u64, top_k: u64) bool {
        _ = self;
        if (!fitq2HandleMegaEligible(&rw.lm_head)) return false;
        if (rs.x_sc.size < top_k * 2 * max_k_blk * 4) return false;
        if (rs.aux_x_sc_0.size < 2 * h_blk * 4) return false;
        if (rs.aux_x_sc_1.size < 2 * h_blk * 4) return false;
        if (rs.sh_x_sc.size < 2 * max_k_blk * 4) return false;
        for (rw.layers) |*lw| {
            switch (lw.attn) {
                .gdn => |*gw| {
                    if (!fitq2HandleMegaEligible(&gw.qkv)) return false;
                    if (!fitq2HandleMegaEligible(&gw.z)) return false;
                    if (!fitq2HandleMegaEligible(&gw.out)) return false;
                },
                .qsa => |*qw| {
                    if (!fitq2HandleMegaEligible(&qw.q)) return false;
                    if (!fitq2HandleMegaEligible(&qw.k)) return false;
                    if (!fitq2HandleMegaEligible(&qw.v)) return false;
                    if (!fitq2HandleMegaEligible(&qw.o)) return false;
                },
            }
            if (!fitq2HandleMegaEligible(&lw.moe.w13)) return false;
            if (!fitq2HandleMegaEligible(&lw.moe.w2)) return false;
            if (!fitq2HandleMegaEligible(&lw.moe.sh_gate)) return false;
            if (!fitq2HandleMegaEligible(&lw.moe.sh_up)) return false;
            if (!fitq2HandleMegaEligible(&lw.moe.sh_down)) return false;
        }
        return true;
    }

    fn supportsFitq2Megakernel(self: *const Qwen4Engine) bool {
        if (!MEGA_SUPPORTS_FITQ2 or self.w.mc.quant_format != .fitq) return true;
        const max_k_blk: u64 = (@as(u64, @max(self.w.mc.hidden_size, @max(self.w.mc.intermediate_size, self.w.mc.shared_expert_intermediate_size))) + 127) / 128;
        const h_blk: u64 = (@as(u64, self.w.mc.hidden_size) + 127) / 128;
        const top_k: u64 = @max(@as(u64, 1), @as(u64, self.w.mc.activeMoeTopk()));
        const world: usize = @as(usize, @intCast(@max(@as(u32, 1), self.tp_world)));
        for (0..world) |r| {
            if (r == 0) {
                if (!self.fitq2RankMegaEligible(&self.w, &self.scratch, max_k_blk, h_blk, top_k)) return false;
            } else {
                if (r - 1 >= self.peer_ranks.len) return false;
                const pr = &self.peer_ranks[r - 1];
                if (!self.fitq2RankMegaEligible(&pr.w, &pr.scratch, max_k_blk, h_blk, top_k)) return false;
            }
        }
        return true;
    }

    pub fn megaWorkerAt(self: *Qwen4Engine, r: usize) *megakernel.Qwen4MegaWorker {
        return if (r == 0) &(self.mega_worker.?) else &(self.peer_mega_workers[r - 1].?);
    }

    pub fn verifyMegaWorkerAt(self: *Qwen4Engine, r: usize) *megakernel.Qwen4VerifyMegaWorker {
        return if (r == 0) &(self.verify_mega_worker.?) else &(self.peer_verify_mega_workers[r - 1].?);
    }

    pub fn shouldLoadVisionForStage(no_vision: bool, has_vision: bool, stage_opt: ?pp_plan.StageSlice) bool {
        if (no_vision or !has_vision) return false;
        if (stage_opt) |st| return st.has_embed;
        return true;
    }

    pub fn advancePpSeq(self: *Qwen4Engine) u32 {
        const cur = if (self.pp_seq == 0) 1 else self.pp_seq;
        var next = cur +% 1;
        if (next == 0) next = 1;
        self.pp_seq = next;
        return cur;
    }

    pub fn supportsMegakernelModel(self: *const Qwen4Engine) bool {
        const is_full_pp_stage = if (self.pp_stage) |st| st.isFullModel(@intCast(self.w.layers.len)) else true;
        if (!is_full_pp_stage) return false;
        const top_k_cap: u32 = if (MEGA_SUPPORTS_HI2_V6) 16 else 8;
        const lm_head_mega_ok = !self.w.useVocabHead(&self.k) and
            (self.w.vocab_lm_head == null or self.w.vocab_lm_head.?.has_dense_fallback);
        return self.cfg.enable_megakernel and
            (!self.w.has_hi2v7 or (MEGA_SUPPORTS_HI2_V7 and self.supportsHi2V7Megakernel())) and
            lm_head_mega_ok and
            (self.tp_world == 1 or (MEGA_SUPPORTS_TP and self.tp_group != null)) and
            supportsQuantForMegakernel(&self.w.mc) and
            self.supportsFitq2Megakernel() and
            self.w.mc.activeMoeTopk() <= top_k_cap and
            self.w.expert_pager == null and
            self.qsa_ws == null and
            self.steer == null and
            self.cfg.moe_adaptive_skip == .off and
            self.cfg.qsa_ws_indexer_budget_override == 0;
    }

    pub fn supportsDecodeMegakernel(self: *const Qwen4Engine) bool {
        return self.mega_worker != null and self.supportsMegakernelModel();
    }

    pub fn resolveMixedPrefillBudget(
        enforce_zero_eager_decode: bool,
        mixed_prefill_override: u32,
        policy: *const chunk_policy.MixedBatchPolicy,
        n_decode: usize,
        max_chunk: u32,
        cur_budget: usize,
    ) usize {
        return resolveMixedPrefillBudgetEx(
            enforce_zero_eager_decode,
            mixed_prefill_override,
            policy,
            n_decode,
            max_chunk,
            cur_budget,
            false,
        );
    }

    pub fn resolveMixedPrefillBudgetEx(
        enforce_zero_eager_decode: bool,
        mixed_prefill_override: u32,
        policy: *const chunk_policy.MixedBatchPolicy,
        n_decode: usize,
        max_chunk: u32,
        cur_budget: usize,
        offload_short_burst: bool,
    ) usize {
        if (mixed_prefill_override > 0) {
            const ovr = @as(usize, mixed_prefill_override);
            return if (enforce_zero_eager_decode) @min(ovr, @as(usize, max_chunk)) else @min(cur_budget, ovr);
        }
        if (enforce_zero_eager_decode) {
            // Under enforce_zero_eager_decode, decode and prefill run in alternating isolated
            // steps; chunks > 16 push combined decode+prefill cycle latency past 100ms and
            // cause ITL stalls, so clamp alternating prefill budget to <= 16 unless overridden.
            return @min(@min(cur_budget, policy.prefillBudget(n_decode)), @as(usize, 16));
        }
        const base = policy.prefillBudget(n_decode);
        if (offload_short_burst) {
            // Avoid chopping short concurrent bursts (<=512 tok/prompt) into 64-tok offload
            // slices that multiply cold-expert PCIe sweeps during c=4 decode startup.
            return @min(cur_budget, @max(base, @as(usize, 512)));
        }
        return @min(cur_budget, base);
    }

    pub fn sortStepCandsBySlot(cands: []types.StepCandidate) void {
        if (cands.len <= 1) return;
        std.mem.sortUnstable(types.StepCandidate, cands, {}, struct {
            fn lessThan(_: void, a: types.StepCandidate, b: types.StepCandidate) bool {
                return a.slot_idx < b.slot_idx;
            }
        }.lessThan);
    }

    pub fn slotVerifyMegaEligible(sl: *const types.Qwen4SeqSlot, compress_ratio: u32) bool {
        return sl.processed_pos >= forward.mropeTableEndPos(sl.mrope_pos.len, compress_ratio) and
            sl.processed_pos >= sl.prompt_len and
            sl.rope_delta == 0;
    }

    pub fn supportsVerifyMegakernelForSlot(self: *const Qwen4Engine, sl: *const types.Qwen4SeqSlot, m_tokens: usize) bool {
        const is_v6_v7_or_fitq2 = self.w.mc.quant_format.isHi2V6() or self.w.has_hi2v7 or (self.w.mc.quant_format == .fitq and self.w.mc.quant_version == 2);
        const max_m: usize = if (self.dflash2 != null or (self.mtp != null and is_v6_v7_or_fitq2)) abi.HIX2_QWEN4_VERIFY_MAX_M else 6;
        const uniq_aux_layers = blk_df: {
            if (self.dflash2 == null) break :blk_df true;
            const n_aux: usize = self.dflash2_num_aux;
            for (0..n_aux) |i| {
                for (i + 1..n_aux) |j| {
                    if (self.dflash2_target_layers[i] == self.dflash2_target_layers[j]) break :blk_df false;
                }
            }
            break :blk_df true;
        };
        const verify_m8_ok: bool = if (m_tokens <= 6) true else blk_m8: {
            const w0 = &(self.verify_mega_worker orelse break :blk_m8 false);
            if (!w0.supportsVerifyM8()) break :blk_m8 false;
            const n_peers: usize = @as(usize, @intCast(@max(@as(u32, 1), self.tp_world))) - 1;
            for (0..n_peers) |pi| {
                const wp = &(self.peer_verify_mega_workers[pi] orelse break :blk_m8 false);
                if (!wp.supportsVerifyM8()) break :blk_m8 false;
            }
            break :blk_m8 true;
        };
        return self.verify_mega_worker != null and
            self.supportsMegakernelModel() and
            self.cfg.max_chunk >= m_tokens and
            m_tokens <= max_m and
            verify_m8_ok and
            uniq_aux_layers and
            (@as(usize, self.w.mc.activeMoeTopk()) * m_tokens <= abi.HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS) and
            slotVerifyMegaEligible(sl, self.w.mc.indexer_compress_ratio);
    }

    pub fn stepTokIdsVa(self: *const Qwen4Engine, r: usize, io_slot: u8, rk: weights.Qwen4RankView) u64 {
        if (self.step_io_bufs[r]) |b| {
            if (b.host_ptr != null) return b.va + @as(u64, io_slot) * self.step_io_tok_stride;
        }
        return rk.scratch.tok_ids.va;
    }

    pub fn stepOutTokVaForSlot(self: *const Qwen4Engine, r: usize, io_slot: u8, rk: weights.Qwen4RankView) u64 {
        if (self.step_io_bufs[r]) |b| {
            if (b.host_ptr != null) return b.va + self.step_io_out_off + @as(u64, io_slot) * self.step_io_out_stride;
        }
        return rk.scratch.out_tok.va;
    }

    pub fn stepOutTokVa(self: *const Qwen4Engine, r: usize, rk: weights.Qwen4RankView) u64 {
        return self.stepOutTokVaForSlot(r, 0, rk);
    }

    pub fn drainChunkSlot(self: *Qwen4Engine, io_slot: u8) !void {
        if (!self.chunk_inflight[io_slot]) return;
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, &self.chunk_sigs[r][io_slot], 10_000_000_000);
        }
        self.chunk_inflight[io_slot] = false;
    }

    pub fn drainInflightPrefill(self: *Qwen4Engine) !void {
        if (self.mtp) |*mt| try mt.drainAsyncPrefill(self);
        if (self.dflash2) |*df| try df.drainAsyncCtxKv(self);
        if (self.chunk_inflight[0]) try self.drainChunkSlot(0);
        if (self.chunk_inflight[1]) try self.drainChunkSlot(1);
        if (self.ple_job_pending) {
            self.ple_job_pending = false;
            try self.ple_worker.waitDone();
        }
    }

    pub fn rankGraphCache(self: *Qwen4Engine, r: usize) *types.Qwen4GraphCache {
        return if (r == 0) &self.graph_cache else &self.peer_ranks[r - 1].graph_cache;
    }

    pub fn rankSplitGraphCache(self: *Qwen4Engine, r: usize) *types.Qwen4SplitGraphCache {
        return if (r == 0) &self.split_graph_cache else &self.peer_ranks[r - 1].split_graph_cache;
    }

    pub fn rankAt(self: *Qwen4Engine, r: usize) weights.Qwen4RankView {
        if (r == 0) {
            return .{
                .rank = 0,
                .dev_idx = 0,
                .q = self.q,
                .sig = self.sig,
                .drain_sig = &self.drain_sig,
                .k = &self.k,
                .w = &self.w,
                .state_arena = &self.state_arena,
                .scratch_arena = &self.scratch_arena,
                .kv_pager = &self.kv_pager,
                .qsa_kvstream = &self.qsa_kvstream,
                .radix = &self.radix,
                .kv_offload = &self.kv_offload,
                .vram_snap = &self.vram_snap,
                .tp_logits_stage = self.tp_logits_stage,
                .scratch = &self.scratch,
                .slots = self.slots,
                .zero_descs_buf = self.zero_descs_buf,
            };
        }
        const pr = &self.peer_ranks[r - 1];
        return .{
            .rank = r,
            .dev_idx = pr.dev_idx,
            .q = pr.q,
            .sig = &pr.sig,
            .drain_sig = &pr.drain_sig,
            .k = &pr.k,
            .w = &pr.w,
            .state_arena = &pr.state_arena,
            .scratch_arena = &pr.scratch_arena,
            .kv_pager = &pr.kv_pager,
            .qsa_kvstream = &pr.qsa_kvstream,
            .radix = &pr.radix,
            .kv_offload = &pr.kv_offload,
            .vram_snap = &pr.vram_snap,
            .tp_logits_stage = pr.tp_logits_stage,
            .scratch = &pr.scratch,
            .slots = pr.slots,
            .zero_descs_buf = pr.zero_descs_buf,
        };
    }

    pub fn ensureRingCleanBeforeMegakernel(self: *Qwen4Engine) !void {
        var need_reset = false;
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                if (qs.ring_dirty) {
                    need_reset = true;
                    break;
                }
            }
        }
        if (!need_reset) return;
        try self.drainInflightPrefill();
        var rank_needs_wait: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                if (qs.ring_dirty) {
                    if (rk.kv_pager.*) |*kp| {
                        if (try qs.seedRingMapsFromInRingPrefill(self.device, kp)) continue;
                    }
                    try qs.submitResetRingAllLayers(self.device, rk.q, rk.k.qsa_kv_reset_ring, types.q_pipe);
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                    rank_needs_wait[r] = true;
                }
            }
        }
        for (0..self.tp_world) |r| {
            if (rank_needs_wait[r]) {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 5_000_000_000);
            }
        }
    }

    pub fn syncQsaStreamStatsAndCheckOverflow(self: *Qwen4Engine) void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                const ov = qs.checkOverflowAndSyncStats(self.device) catch false;
                if (ov) {
                    std.debug.print("[WARN][qsa_kvstream] ring overflow on rank={d}, marking ring_dirty for reset\n", .{r});
                    qs.ring_dirty = true;
                }
            }
        }
        if (self.mtp) |*mt| {
            for (mt.ranks, 0..) |*rr, r| {
                if (rr.qsa_kvstream) |*mqs| {
                    const ov = mqs.checkOverflowAndSyncStats(self.device) catch false;
                    if (ov) {
                        std.debug.print("[WARN][qsa_kvstream] mtp ring overflow on rank={d}, marking ring_dirty for reset\n", .{r});
                        mqs.ring_dirty = true;
                    }
                }
            }
        }
    }

    pub fn syncCpuTailWatchdog(self: *Qwen4Engine) void {
        if (self.cpu_tail) |*ct| {
            for (0..self.tp_world) |r| {
                _ = ct.watchdog.observeRankMailbox(r, &ct.mailboxes[r]);
            }
            if (ct.watchdog.isDisabled() and !ct.logged_watchdog_trip) {
                ct.logged_watchdog_trip = true;
                std.log.warn(
                    "[hix2-cpu-tail] auto-disabled for remainder of run after {d} GPU watchdog timeouts",
                    .{ct.watchdog.seen_timeout_events},
                );
            }
        }
    }

    pub fn copyOutFullLogits(self: *const Qwen4Engine, dst_full: []f32, sample_row: usize) !void {
        const vocab_size: usize = @intCast(self.w.mc.vocab_size);
        if (dst_full.len < vocab_size) return error.LengthMismatch;
        if (self.tp_world == 1) {
            const v_loc = self.w.sh.vocab_local;
            const src_slice = arena_mod.VramSlice{
                .va = self.scratch.logits.va + sample_row * v_loc * 4,
                .offset = self.scratch.logits.offset + sample_row * v_loc * 4,
                .size = v_loc * 4,
            };
            try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(dst_full[0..v_loc]), src_slice);
            return;
        }
        for (0..self.tp_world) |r| {
            const sc: *const types.Qwen4Scratch = if (r == 0) &self.scratch else &self.peer_ranks[r - 1].scratch;
            const sa: *const arena_mod.VramArena = if (r == 0) &self.scratch_arena else &self.peer_ranks[r - 1].scratch_arena;
            const w_r: *const weights.Qwen4Weights = if (r == 0) &self.w else &self.peer_ranks[r - 1].w;
            const v_start: usize = w_r.sh.vocab_start;
            const v_loc: usize = w_r.sh.vocab_local;
            const src_slice = arena_mod.VramSlice{
                .va = sc.logits.va + sample_row * v_loc * 4,
                .offset = sc.logits.offset + sample_row * v_loc * 4,
                .size = v_loc * 4,
            };
            try sa.copyOut(self.device, std.mem.sliceAsBytes(dst_full[v_start .. v_start + v_loc]), src_slice);
        }
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
    ) !*Qwen4Engine {
        return initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, cfg, 1, null, &.{0}, null);
    }

    pub fn initFromPackTp(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
        tp_world: u32,
        topo_opt: ?hal.TopologyInfo,
        gpu_ids: []const u32,
        ext_tp_group: ?p2p_tp.TpGroup,
    ) !*Qwen4Engine {
        if (tp_world == 0 or tp_world > abi.HIX2_TP_MAX_WORLD) return error.InvalidTpWorld;
        if (tp_world > 1 and gpu_ids.len < tp_world) return error.InvalidGpu;

        var eff_cfg = cfg;
        if (std.c.getenv("HIX2_QWEN4_NO_MEGA")) |raw| {
            if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")) {
                eff_cfg.enable_megakernel = false;
            }
        }
        if (std.c.getenv("HIX2_QWEN4_NO_GRAPHS")) |raw| {
            if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")) {
                if (eff_cfg.enforce_zero_eager_decode) return error.EagerDecodeForbidden;
                eff_cfg.enable_graphs = false;
            }
        }
        if (eff_cfg.enforce_zero_eager_decode and !eff_cfg.enable_graphs) {
            return error.EagerDecodeForbidden;
        }
        if (eff_cfg.steer_file != null and eff_cfg.enable_megakernel) {
            eff_cfg.enable_megakernel = false;
            std.debug.print("[hix2-steer] GLP steering enabled; auto-disabling decode/verify megakernels to use per-layer AQL graph/forward steering\n", .{});
        }
        if (KvPagerMod.isHi2Kv(eff_cfg.kv_mode)) {
            if (tp_world == 1 and eff_cfg.qsa_ws_vram_slots > 0) {
                return error.UnsupportedHi2KvWorkingSet;
            }
            if (eff_cfg.enable_megakernel) {
                eff_cfg.enable_megakernel = false;
                std.debug.print("[hix2-rkv] HI2-KV ({s}) enabled; routing QSA decode/verify/prefill through qwen4_rkv_qsa kernels\n", .{@tagName(eff_cfg.kv_mode)});
            }
        }
        const simd_cnt = device.simdCount(0);
        const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
        const fast_path_max_m: u32 = if (tp_world >= 4) 256 else if (tp_world >= 2) 192 else 128;
        const target_mixed_itl_ms: f64 = if (tp_world >= 2) 55.0 else 78.0;
        const mixed_policy = chunk_policy.MixedBatchPolicy.init(.{
            .cu_count = cu_count,
            .tp_world = tp_world,
            .tile_bm = 32,
            .min_fast_m = 64,
            .init_fast_m = @min(fast_path_max_m, 128),
            .fast_path_max_m = fast_path_max_m,
            .max_chunk = eff_cfg.max_chunk,
            .target_mixed_itl_ms = target_mixed_itl_ms,
        });
        var mixed_override: u32 = if (eff_cfg.mixed_prefill_chunk > 0)
            @min(@max(eff_cfg.mixed_prefill_chunk, 1), eff_cfg.max_chunk)
        else
            0;
        if (std.c.getenv("HIX2_QWEN4_MIXED_PREFILL_CHUNK")) |raw| {
            if (std.fmt.parseInt(u32, std.mem.sliceTo(raw, 0), 10)) |v| {
                if (v > 0) mixed_override = @min(v, eff_cfg.max_chunk);
            } else |_| {}
        }

        const t_tp_load0 = util.nowNs();
        const eng = try allocator.create(Qwen4Engine);
        errdefer allocator.destroy(eng);
        eng.locked_alloc = .{ .child = allocator };
        const ts_alloc = eng.locked_alloc.allocator();

        var shared_mmap: ?[]align(4096) const u8 = null;
        if (tp_world > 1 and !isFitqAnyPath(pack_path)) {
            var probe = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer probe.deinit();
            if (weights.shouldUsePackMmap(&probe)) {
                shared_mmap = probe.mmapReadOnly() catch null;
            }
        }
        errdefer if (shared_mmap) |mp| hix2pack.Hix2PackStream.munmapReadOnly(mp);

        const load_steer = (eff_cfg.steer_file != null);
        const load_solospec = (eff_cfg.speculator_mode == .solospec) or (eff_cfg.speculator_mode == .auto and eff_cfg.solospec_adapter_path != null);
        const kernels = try types.loadQwen4KernelsForDevEx(allocator, io, device, hsaco_dir, 0, load_steer, load_solospec);
        const drain_sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, drain_sig);

        const PeerDevInit = struct {
            q: hal.QueueHandle = undefined,
            sig: hal.Signal = undefined,
            drain_sig: hal.Signal = undefined,
            k: types.Qwen4Kernels = undefined,
            inited: bool = false,
            transferred: bool = false,
        };
        var peer_dev_init: [abi.HIX2_TP_MAX_WORLD]PeerDevInit = @splat(.{});
        errdefer for (1..tp_world) |r| {
            const pd = &peer_dev_init[r];
            if (pd.inited and !pd.transferred) {
                device.freeSignal(@intCast(r), pd.drain_sig);
                device.freeSignal(@intCast(r), pd.sig);
                device.destroyQueue(pd.q);
                pd.inited = false;
            }
        };
        if (tp_world > 1) {
            for (1..tp_world) |r| {
                const dev_idx: u32 = @intCast(r);
                const rq = try device.createQueue(dev_idx, .normal);
                errdefer device.destroyQueue(rq);
                const rsig = try device.allocSignal(dev_idx);
                errdefer device.freeSignal(dev_idx, rsig);
                const rdrain = try device.allocSignal(dev_idx);
                errdefer device.freeSignal(dev_idx, rdrain);
                const rk = try types.loadQwen4KernelsForDevEx(allocator, io, device, hsaco_dir, dev_idx, load_steer, load_solospec);
                peer_dev_init[r] = .{ .q = rq, .sig = rsig, .drain_sig = rdrain, .k = rk, .inited = true };
            }
        }

        var moe_dp_bufs: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null);
        defer for (moe_dp_bufs) |buf_opt| if (buf_opt) |b| allocator.free(b);
        var kv_dp_bufs: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null);
        defer for (kv_dp_bufs) |buf_opt| if (buf_opt) |b| allocator.free(b);
        var rank_cfgs: [abi.HIX2_TP_MAX_WORLD]types.Qwen4EngineConfig = @splat(eff_cfg);
        for (0..tp_world) |r| {
            if (tp_world > 1) {
                if (cfg.moe_offload_disk_path) |dp| {
                    const p = try std.fmt.allocPrint(allocator, "{s}.r{d}", .{ dp, r });
                    moe_dp_bufs[r] = p;
                    rank_cfgs[r].moe_offload_disk_path = p;
                }
                if (cfg.kv_offload_disk_path) |dp| {
                    const p = try std.fmt.allocPrint(allocator, "{s}.r{d}", .{ dp, r });
                    kv_dp_bufs[r] = p;
                    rank_cfgs[r].kv_offload_disk_path = p;
                }
            }
        }

        const RankLoadOut = struct {
            w: ?weights.Qwen4Weights = null,
            rr: ?weights.RankResources = null,
            err: ?anyerror = null,
        };
        const RankLoadCtx = struct {
            ts_alloc: std.mem.Allocator,
            device: hal.DeviceHAL,
            dev_idx: u32,
            mem_kind: hal.MemKind,
            pack_path: []const u8,
            cfg: types.Qwen4EngineConfig,
            tp_world: u32,
            tp_rank: u32,
            shared_mmap: ?[]const u8,
            shared_embed: ?weights.SharedEmbedView = null,
            out: *RankLoadOut,

            fn run(ctx: *@This()) void {
                var lw = weights.Qwen4Weights.initFromPackShardedEx(
                    ctx.ts_alloc,
                    ctx.device,
                    ctx.dev_idx,
                    ctx.mem_kind,
                    ctx.pack_path,
                    ctx.cfg,
                    ctx.tp_world,
                    ctx.tp_rank,
                    .{
                        .shared_mmap = ctx.shared_mmap,
                        .shared_embed = ctx.shared_embed,
                        .shared_ple = if (ctx.tp_rank == 0) ctx.cfg.shared_ple else null,
                    },
                ) catch |e| {
                    ctx.out.err = e;
                    return;
                };
                const lrr = weights.initRankResources(
                    ctx.ts_alloc,
                    ctx.device,
                    ctx.dev_idx,
                    ctx.mem_kind,
                    &lw,
                    ctx.cfg,
                    ctx.tp_world,
                    false,
                ) catch |e| {
                    lw.deinit();
                    ctx.out.err = e;
                    return;
                };
                ctx.out.w = lw;
                ctx.out.rr = lrr;
            }
        };

        var rank_outs: [abi.HIX2_TP_MAX_WORLD]RankLoadOut = @splat(.{});
        errdefer for (&rank_outs) |*ro| {
            if (ro.rr) |*rr_unmoved| rr_unmoved.deinitAll(ts_alloc, device);
            if (ro.w) |*w_unmoved| w_unmoved.deinit();
        };

        const shared_mmap_slice: ?[]const u8 = if (shared_mmap) |mp| mp else null;
        var w_r0: weights.Qwen4Weights = undefined;
        var r0: weights.RankResources = undefined;

        if (tp_world > 1) {
            var rank_ctxs: [abi.HIX2_TP_MAX_WORLD]RankLoadCtx = undefined;
            for (0..tp_world) |r| {
                rank_ctxs[r] = .{
                    .ts_alloc = ts_alloc,
                    .device = device,
                    .dev_idx = @intCast(r),
                    .mem_kind = mem_kind,
                    .pack_path = pack_path,
                    .cfg = rank_cfgs[r],
                    .tp_world = tp_world,
                    .tp_rank = @intCast(r),
                    .shared_mmap = shared_mmap_slice,
                    .out = &rank_outs[r],
                };
            }
            const try_share_host_embed = eff_cfg.host_embed and
                device.vtable.grantHostBufferAccess != null and
                device.gfxTarget(0) != hal.METAL_GFX_TARGET;
            var rank0_done = false;
            if (try_share_host_embed) {
                RankLoadCtx.run(&rank_ctxs[0]);
                rank0_done = true;
                if (rank_outs[0].err) |e| return e;
                if (rank_outs[0].w) |*w0| {
                    if (w0.host_embed_buf) |hb| {
                        var dev_indices: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                        for (0..tp_world) |ri| dev_indices[ri] = @intCast(ri);
                        if (device.grantHostBufferAccess(hb, dev_indices[0..tp_world])) {
                            const se = weights.SharedEmbedView{
                                .i8_sl = w0.embed_row_i8,
                                .sc_sl = w0.embed_row_scale,
                            };
                            for (1..tp_world) |r| rank_ctxs[r].shared_embed = se;
                            const emb_mib = @as(f64, @floatFromInt(hb.size)) / (1024.0 * 1024.0);
                            const saved_mib = emb_mib * @as(f64, @floatFromInt(tp_world - 1));
                            std.debug.print(
                                "[qwen4-weights] shared host_embed=true across {d} ranks ({d:.2} MiB total, saved {d:.2} MiB)\n",
                                .{ tp_world, emb_mib, saved_mib },
                            );
                        }
                    }
                }
            }
            var rank_thrs: [abi.HIX2_TP_MAX_WORLD - 1]?std.Thread = @splat(null);
            for (1..tp_world) |r| {
                rank_thrs[r - 1] = std.Thread.spawn(.{}, RankLoadCtx.run, .{&rank_ctxs[r]}) catch blk_inline: {
                    RankLoadCtx.run(&rank_ctxs[r]);
                    break :blk_inline null;
                };
            }
            if (!rank0_done) RankLoadCtx.run(&rank_ctxs[0]);
            for (rank_thrs) |t_opt| {
                if (t_opt) |t| t.join();
            }
            for (0..tp_world) |r| {
                if (rank_outs[r].err) |e| return e;
            }
            if (rank_outs[0].w.?.mc.quant_format.isGgml()) {
                if (!kernels.ggml.loaded) return error.MissingKernelModule;
                for (1..tp_world) |r| {
                    if (!peer_dev_init[r].k.ggml.loaded) return error.MissingKernelModule;
                }
            }
            if (rank_outs[0].w.?.mc.quant_format.isFitq()) {
                if (rank_outs[0].w.?.mc.quant_version == 2) {
                    if (!kernels.fitq2.loaded) return error.MissingKernelModule;
                    for (1..tp_world) |r| {
                        if (!peer_dev_init[r].k.fitq2.loaded) return error.MissingKernelModule;
                    }
                } else {
                    if (!kernels.fitq.loaded) return error.MissingKernelModule;
                    for (1..tp_world) |r| {
                        if (!peer_dev_init[r].k.fitq.loaded) return error.MissingKernelModule;
                    }
                }
            }
            w_r0 = rank_outs[0].w.?;
            r0 = rank_outs[0].rr.?;
            rank_outs[0].w = null;
            rank_outs[0].rr = null;
        } else {
            w_r0 = try weights.Qwen4Weights.initFromPackShardedEx(
                allocator,
                device,
                0,
                mem_kind,
                pack_path,
                rank_cfgs[0],
                1,
                0,
                .{ .shared_ple = rank_cfgs[0].shared_ple },
            );
            if (w_r0.mc.quant_format.isGgml() and !kernels.ggml.loaded) {
                w_r0.deinit();
                return error.MissingKernelModule;
            }
            if (w_r0.mc.quant_format.isFitq()) {
                const req_loaded = if (w_r0.mc.quant_version == 2) kernels.fitq2.loaded else kernels.fitq.loaded;
                if (!req_loaded) {
                    w_r0.deinit();
                    return error.MissingKernelModule;
                }
            }
        }
        errdefer w_r0.deinit();
        const cfg_r0 = rank_cfgs[0];

        var disk_ple_reader: ?ngram.DiskPleReader = null;
        if (w_r0.ple_storage == .disk and w_r0.num_ple_layers > 0) {
            var max_hd: usize = 128;
            for (w_r0.layers) |*lw| {
                if (lw.ple) |*p| {
                    max_hd = @max(max_hd, @as(usize, @intCast(p.ngram_spec.head_dim)));
                }
            }
            const default_fd: util.Fd = if (w_r0.stream) |s| s.fd else blk_fd: {
                if (w_r0.ple_fds.len == 0) return error.InvalidArgs;
                break :blk_fd w_r0.ple_fds[0];
            };
            disk_ple_reader = try ngram.DiskPleReader.init(allocator, default_fd, max_hd);
        }
        errdefer if (disk_ple_reader) |*dr| dr.deinit();

        const mc = &w_r0.mc;
        const max_m: usize = @intCast(cfg.max_chunk);
        const H: usize = @intCast(mc.hidden_size);
        const top_k: usize = @intCast(mc.allocMoeTopk());
        const max_pairs: usize = max_m * top_k;
        const max_ngram_heads: usize = @as(usize, @intCast(mc.ngram_size)) * @as(usize, @intCast(mc.heads_per_ngram));
        const num_ple_slices: usize = @max(@as(usize, 1), w_r0.num_ple_layers);
        const ple_stage_bytes: usize = num_ple_slices * types.pleEStrideBytes(max_m, @max(H, @as(usize, @intCast(mc.ple_embed_dim))));
        const host_ngram_rids = try allocator.alloc(u64, num_ple_slices * max_m * @max(@as(usize, 1), max_ngram_heads));
        errdefer allocator.free(host_ngram_rids);
        const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
        const host_rids = try allocator.alloc(u32, @max(max_pairs, 1));
        errdefer allocator.free(host_rids);
        const host_wave_rids = try allocator.alloc(u32, @max(max_pairs, 1));
        errdefer allocator.free(host_wave_rids);
        const host_pred_rids = try allocator.alloc(u32, @max(top_k, 1));
        errdefer allocator.free(host_pred_rids);
        const host_uniq_eids = try allocator.alloc(u32, @max(max_pairs, 1));
        errdefer allocator.free(host_uniq_eids);
        const max_s: usize = @max(cfg.max_active_seqs, 1);
        const host_batch_toks = try allocator.alloc(u32, @max(max_m, 1));
        errdefer allocator.free(host_batch_toks);
        const host_batch_out_toks = try allocator.alloc(u32, max_s);
        errdefer allocator.free(host_batch_out_toks);
        const batch_tok_offs = try allocator.alloc(u32, max_s);
        errdefer allocator.free(batch_tok_offs);
        const batch_sample_idx = try allocator.alloc(u32, max_s);
        errdefer allocator.free(batch_sample_idx);
        const batch_ple_slices = try allocator.alloc(types.PleSeqSlice, max_s);
        errdefer allocator.free(batch_ple_slices);
        const batch_items = try allocator.alloc(types.BatchSeqItem, max_s);
        errdefer allocator.free(batch_items);
        const batch_cands = try allocator.alloc(types.StepCandidate, max_s);
        errdefer allocator.free(batch_cands);
        const disk_ple_jobs = try allocator.alloc(ngram.DiskPleReader.GatherJob, num_ple_slices);
        errdefer allocator.free(disk_ple_jobs);
        const host_tp_logits: []f32 = if (tp_world > 1) try allocator.alloc(f32, mc.vocab_size) else &.{};
        errdefer if (host_tp_logits.len > 0) allocator.free(host_tp_logits);

        const ple_worker = try weights.PleWorker.init(
            allocator,
            io,
            device,
            &w_r0,
            null,
            host_ngram_rids,
            cfg.max_active_seqs,
            ple_stage_bytes,
            tp_world,
            true,
        );
        errdefer ple_worker.freeGpuAndDestroy(device, true);
        const host_ngram_f16: []u16 = if (!ple_worker.use_async)
            try allocator.alloc(u16, num_ple_slices * types.pleEStrideBytes(max_m, ple_emb_dim) / 2)
        else
            &.{};
        errdefer if (host_ngram_f16.len > 0) allocator.free(host_ngram_f16);

        const use_qsa_ws = (tp_world == 1 and w_r0.num_qsa_layers > 0 and cfg.qsa_ws_vram_slots > 0);
        if (KvPagerMod.isHi2Kv(cfg.kv_mode) and w_r0.num_qsa_layers > 0) {
            const h_q_loc = w_r0.sh.h_q_local;
            const h_kv_loc = w_r0.sh.h_kv_local;
            if (w_r0.mc.head_dim != 256 or h_kv_loc == 0 or (h_q_loc % h_kv_loc) != 0 or
                (h_q_loc / h_kv_loc) == 0 or (h_q_loc / h_kv_loc) > 8)
            {
                return error.UnsupportedHi2KvGeometry;
            }
        }
        const snap_n = @max(@as(usize, 1), cfg.max_snapshots);
        const snaps = try allocator.alloc(weights.Qwen4SnapSlot, snap_n);
        errdefer allocator.free(snaps);
        @memset(snaps, weights.Qwen4SnapSlot{});

        if (tp_world == 1) {
            r0 = try weights.initRankResources(allocator, device, 0, mem_kind, &w_r0, cfg_r0, tp_world, use_qsa_ws);
        }
        errdefer r0.deinitAll(allocator, device);

        var qsa_ws_opt: ?qsa_ws.QsaWsRuntime = if (use_qsa_ws) blk: {
            const max_seq: usize = @intCast(cfg.max_seq_len);
            const blk_sz: usize = 16;
            const num_blocks: usize = (max_seq + blk_sz - 1) / blk_sz;
            const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
            const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
            const h_kv: usize = @intCast(w_r0.sh.h_kv_local);
            const D: usize = @intCast(mc.head_dim);
            break :blk try qsa_ws.QsaWsRuntime.init(
                allocator,
                device,
                mem_kind,
                w_r0.num_qsa_layers,
                cfg,
                num_blocks,
                max_m,
                max_sel,
                KvPagerMod.bytesPerBlock(cfg.kv_mode, h_kv, D, blk_sz),
            );
        } else null;
        errdefer if (qsa_ws_opt) |*ws| ws.deinit(allocator, device);

        var tp_group_opt: ?p2p_tp.TpGroup = ext_tp_group;
        var owns_tp_group = false;
        if (tp_world > 1 and tp_group_opt == null) {
            const topo = topo_opt orelse return error.InvalidGpu;
            const ar_max_bytes = @max(@as(usize, 4096), max_m * H * 2);
            tp_group_opt = try p2p_tp.TpGroup.init(
                allocator,
                io,
                device,
                hsaco_dir,
                topo,
                mem_kind,
                gpu_ids[0..tp_world],
                ar_max_bytes,
            );
            owns_tp_group = true;
        }
        errdefer if (owns_tp_group) {
            if (tp_group_opt) |*tg| tg.deinit();
        };

        var peer_ranks: []weights.Qwen4PeerRank = &.{};
        var peers_inited: usize = 0;
        errdefer {
            for (peer_ranks[0..peers_inited]) |*pr| {
                for (pr.snaps) |*ps| ps.deinit(allocator);
                allocator.free(pr.snaps);
                if (pr.tp_logits_stage) |b| device.freeMem(b);
                if (pr.vram_snap) |*vs| vs.deinit(device);
                if (pr.radix) |*rt| rt.deinit();
                for (pr.slots) |*sl| {
                    allocator.free(sl.ple_conv_state);
                    allocator.free(sl.gdn_conv_state);
                    allocator.free(sl.gdn_rec_state);
                    allocator.free(sl.qsa_idx_k_ring);
                    allocator.free(sl.qsa_idx_k_comp);
                    if (sl.qsa_rkv_side_slot.len > 0) allocator.free(sl.qsa_rkv_side_slot);
                }
                allocator.free(pr.slots);
                if (pr.kv_offload) |*kvo| kvo.deinit();
                if (pr.qsa_kvstream) |*qs| qs.deinit();
                if (pr.owns_kv_q_copy) {
                    if (pr.kv_q_copy) |kc| device.destroyQueue(kc);
                }
                if (pr.kv_pager) |*kp| kp.deinit();
                device.freeMem(pr.zero_descs_buf);
                pr.scratch_arena.deinit(device);
                pr.state_arena.deinit(device);
                pr.w.deinit();
                device.freeSignal(pr.dev_idx, pr.drain_sig);
                device.freeSignal(pr.dev_idx, pr.sig);
                device.destroyQueue(pr.q);
            }
            if (peer_ranks.len > 0) allocator.free(peer_ranks);
        }

        var tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        tp_queues[0] = q;

        if (tp_world > 1) {
            peer_ranks = try allocator.alloc(weights.Qwen4PeerRank, tp_world - 1);
            for (1..tp_world) |r| {
                const dev_idx: u32 = @intCast(r);
                const pd = &peer_dev_init[r];
                const rw = rank_outs[r].w.?;
                const rr = rank_outs[r].rr.?;
                rank_outs[r].w = null;
                rank_outs[r].rr = null;
                pd.transferred = true;
                const rsnaps = try allocator.alloc(weights.Qwen4PrefixSnapshot, snap_n);
                @memset(rsnaps, weights.Qwen4PrefixSnapshot{});

                peer_ranks[r - 1] = .{
                    .dev_idx = dev_idx,
                    .q = pd.q,
                    .sig = pd.sig,
                    .drain_sig = pd.drain_sig,
                    .k = pd.k,
                    .w = rw,
                    .state_arena = rr.state_arena,
                    .scratch_arena = rr.scratch_arena,
                    .kv_pager = rr.kv_pager,
                    .qsa_kvstream = rr.qsa_kvstream,
                    .radix = rr.radix,
                    .kv_q_copy = rr.kv_q_copy,
                    .owns_kv_q_copy = rr.owns_kv_q_copy,
                    .kv_offload = rr.kv_offload,
                    .snaps = rsnaps,
                    .vram_snap = rr.vram_snap,
                    .tp_logits_stage = rr.tp_logits_stage,
                    .scratch = rr.scratch,
                    .slots = rr.slots,
                    .zero_descs_buf = rr.zero_descs_buf,
                };
                tp_queues[r] = pd.q;
                peers_inited = r;
            }
        }

        const step_io_tok_stride = std.mem.alignForward(usize, @max(max_m, 1) * 4, 256);
        const step_io_out_stride = std.mem.alignForward(usize, @max(max_s * 4, 64), 256);
        const step_io_out_off = 2 * step_io_tok_stride;
        const step_io_total = step_io_out_off + 2 * step_io_out_stride;
        var step_io_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        errdefer for (&step_io_bufs) |*ob| {
            if (ob.*) |b| device.freeMem(b);
        };
        for (0..tp_world) |r| {
            step_io_bufs[r] = device.allocMem(@intCast(r), step_io_total, .host_pinned) catch null;
        }
        var chunk_sigs: [abi.HIX2_TP_MAX_WORLD][2]hal.Signal = undefined;
        var chunk_sigs_inited = true;
        var sigs_alloced: usize = 0;
        errdefer if (sigs_alloced > 0) {
            for (0..sigs_alloced) |si| {
                device.freeSignal(@intCast(si / 2), chunk_sigs[si / 2][si % 2]);
            }
        };
        for (0..tp_world) |r| {
            for (0..2) |bi| {
                chunk_sigs[r][bi] = device.allocSignal(@intCast(r)) catch {
                    chunk_sigs_inited = false;
                    break;
                };
                sigs_alloced += 1;
            }
            if (!chunk_sigs_inited) break;
        }
        if (!chunk_sigs_inited) {
            for (0..sigs_alloced) |si| {
                device.freeSignal(@intCast(si / 2), chunk_sigs[si / 2][si % 2]);
            }
            sigs_alloced = 0;
        }

        var moe_cpu_pool: ?*cpu_pool.ThreadPool = null;
        var moe_cpu_vt: ?*const cpu_isa.KernelVTable = null;
        var moe_cold_ws: ?cpu_moe.ColdKFirstWorkspace = null;
        var moe_hybrid_host_buf: ?hal.GpuBuf = null;
        errdefer {
            if (moe_hybrid_host_buf) |hb| device.freeMem(hb);
            if (moe_cold_ws) |*ws| ws.deinit();
            if (moe_cpu_pool) |cp| cp.deinit();
        }
        const ct_cfg = cpu_tail.Hix2CpuTailConfig.fromEnv(w_r0.sh.moe_ep_world);
        const env_cpu_cold = if (std.c.getenv("HIX2_MOE_CPU_COLD")) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else
            true;
        if (w_r0.expert_pager != null and !ct_cfg.enabled and tp_world == 1 and eff_cfg.moe_cpu_cold and env_cpu_cold and
            mc.n_routed_experts > 0 and !mc.quant_format.isHi2V6() and !mc.quant_format.isGgml() and !mc.quant_format.isFitq())
        {
            const resolved_isa = cpu_isa.resolveIsa(null) catch .scalar;
            const n_cpu = std.Thread.getCpuCount() catch 1;
            const n_thr = @max(@as(usize, 1), @min(n_cpu, 16));
            moe_cpu_pool = try cpu_pool.ThreadPool.init(allocator, n_thr);
            moe_cpu_vt = cpu_isa.vtableFor(resolved_isa);
            const top_k_sz: usize = @intCast(mc.allocMoeTopk());
            const h_sz: usize = @intCast(H);
            const inter_sz: usize = @intCast(w_r0.layers[0].moe.inter_local);
            moe_cold_ws = try cpu_moe.ColdKFirstWorkspace.init(allocator, top_k_sz, h_sz, inter_sz);
            const hyb_bytes = std.mem.alignForward(usize, (1 + top_k_sz) * h_sz * 2 + 256, 4096);
            moe_hybrid_host_buf = try device.allocMem(0, hyb_bytes, .host_pinned);
        }

        eng.* = .{
            .allocator = allocator,
            .locked_alloc = .{ .child = allocator },
            .mapped_pack = shared_mmap,
            .device = device,
            .q = q,
            .sig = sig,
            .drain_sig = drain_sig,
            .cfg = eff_cfg,
            .mixed_policy = mixed_policy,
            .mixed_prefill_override = mixed_override,
            .moe_cpu_pool = moe_cpu_pool,
            .moe_cpu_vt = moe_cpu_vt,
            .moe_cold_ws = moe_cold_ws,
            .moe_hybrid_host_buf = moe_hybrid_host_buf,
            .step_io_bufs = step_io_bufs,
            .step_io_tok_stride = step_io_tok_stride,
            .step_io_out_stride = step_io_out_stride,
            .step_io_out_off = step_io_out_off,
            .step_pipeline = step_pipeline_mod.StepPipelineState.init(@import("util").env.isStepPipelineEnabled()),
            .chunk_sigs = chunk_sigs,
            .chunk_sigs_inited = chunk_sigs_inited,
            .k = kernels,
            .w = w_r0,
            .tp_world = tp_world,
            .tp_group = tp_group_opt,
            .owns_tp_group = owns_tp_group,
            .pp_stage = eff_cfg.stage,
            .peer_ranks = peer_ranks,
            .tp_queues = tp_queues,
            .host_tp_logits = host_tp_logits,
            .state_arena = r0.state_arena,
            .scratch_arena = r0.scratch_arena,
            .kv_pager = r0.kv_pager,
            .qsa_kvstream = r0.qsa_kvstream,
            .qsa_ws = qsa_ws_opt,
            .radix = r0.radix,
            .kv_q_copy = r0.kv_q_copy,
            .owns_kv_q_copy = r0.owns_kv_q_copy,
            .kv_offload = r0.kv_offload,
            .snaps = snaps,
            .vram_snap = r0.vram_snap,
            .tp_logits_stage = r0.tp_logits_stage,
            .scratch = r0.scratch,
            .slots = r0.slots,
            .zero_descs_buf = r0.zero_descs_buf,
            .zero_descs_per_slot = r0.zero_descs_per_slot,
            .host_ngram_rids = host_ngram_rids,
            .host_ngram_f16 = host_ngram_f16,
            .host_rids = host_rids,
            .host_wave_rids = host_wave_rids,
            .host_pred_rids = host_pred_rids,
            .host_uniq_eids = host_uniq_eids,
            .host_batch_toks = host_batch_toks,
            .host_batch_out_toks = host_batch_out_toks,
            .batch_tok_offs = batch_tok_offs,
            .batch_sample_idx = batch_sample_idx,
            .batch_ple_slices = batch_ple_slices,
            .batch_items = batch_items,
            .batch_cands = batch_cands,
            .ple_worker = ple_worker,
            .max_split_toks = r0.max_split_toks,
            .disk_ple_jobs = disk_ple_jobs,
            .disk_ple_reader = disk_ple_reader,
        };
        eng.ple_worker.w = &eng.w;
        eng.ple_worker.disk_reader = if (eng.disk_ple_reader) |*dr| dr else null;
        if (shouldLoadVisionForStage(eff_cfg.no_vision, eng.w.has_vision, eff_cfg.stage) and !isFitqAnyPath(pack_path)) {
            var vis_stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer vis_stream.deinit();
            eng.vision = try vision_mod.Qwen4Vision.initFromPack(
                allocator,
                io,
                device,
                0,
                mem_kind,
                q,
                sig,
                hsaco_dir,
                &vis_stream,
                vision_mod.Qwen4VisionConfig.fromModelConfig(mc.*),
                4096,
            );
        }
        errdefer if (eng.vision) |*v| v.deinit();
        if (eff_cfg.spotlight_head_path) |sh_path| {
            if (eng.w.num_qsa_layers == 0 or eng.w.mc.num_attention_heads == 0) {
                return error.SpotlightNotSupported;
            }
            eng.spotlight_head = try spotlight_head_mod.SpotlightHead.loadFromFileForShape(
                allocator,
                io,
                sh_path,
                eng.w.num_qsa_layers,
                eng.w.mc.num_attention_heads,
            );
            std.log.info(
                "qwen4 spotlight head loaded: {s} ({d}x{d}, mlp_hidden={d}, nonunit_temps={})",
                .{
                    sh_path,
                    eng.w.num_qsa_layers,
                    eng.w.mc.num_attention_heads,
                    eng.spotlight_head.?.mlp_hidden,
                    eng.spotlight_head.?.has_nonunit_temps,
                },
            );
        }
        errdefer if (eng.spotlight_head) |*sh| sh.deinit();
        eng.setEosTokens(mc.eosTokenSlice());
        if (load_solospec) {
            const ss_path = eff_cfg.solospec_adapter_path orelse return error.MissingSoloSpecAdapter;
            eng.solospec = try solospec_mod.SoloSpecRuntime.init(allocator, io, eng, ss_path, eff_cfg.solospec_mask_token_id, eff_cfg.solospec_litetree, eff_cfg.solospec_block_mode);
        } else if (eff_cfg.speculator_mode == .dflash2) {
            const df_path = eff_cfg.dflash2_model_path orelse eff_cfg.mtp_model_path orelse return error.MissingDFlash2Weights;
            eng.dflash2 = try dflash2_mod.DFlash2Runtime.init(allocator, eng, df_path);
        } else if (eng.w.mtp != null) {
            eng.mtp = try mtp_mod.MtpRuntime.init(allocator, eng);
        }
        errdefer if (eng.solospec) |*ss| ss.deinit(eng.device);
        errdefer if (eng.dflash2) |*df| df.deinit(eng.device);
        errdefer if (eng.mtp) |*mt| mt.deinit(eng.device);
        errdefer for (&eng.pp_verify_pools) |*opt| {
            if (opt.*) |*vp| {
                vp.deinit(eng.allocator, eng.device);
                opt.* = null;
            }
        };
        if (eff_cfg.pp_alloc_verify_banks and eng.mtp == null) {
            for (0..tp_world) |ri| {
                const rk = eng.rankAt(ri);
                eng.pp_verify_pools[ri] = try PpVerifyBankPool.init(
                    allocator,
                    eng.device,
                    rk.dev_idx,
                    eng.weightsMemKind(),
                    &rk.slots[0],
                );
            }
        }
        if (eff_cfg.steer_file != null) {
            var rank_glp_k: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpKernels = undefined;
            for (0..tp_world) |ri| {
                rank_glp_k[ri] = eng.rankAt(ri).k.glp;
            }
            eng.steer = try types.Qwen4SteerRuntime.init(allocator, io, device, &eng.w.mc, eff_cfg, rank_glp_k[0..tp_world], eng.weightsMemKind());
            const st = &(eng.steer.?);
            var active_layers: usize = 0;
            for (st.plan.layer_active) |act| {
                if (act) active_layers += 1;
            }
            for (st.plan.warnings) |warn| {
                std.debug.print("[hix2-steer] warning: {s}\n", .{warn});
            }
            std.debug.print(
                "[hix2-steer] loaded GLP v{d} mode={s} hook={s} rank={d} orthonormal={} active_layers={d}/{d} default_alpha={d:.4} (weightle.ss by @msuiche)\n",
                .{
                    st.plan.spec_version,
                    @tagName(st.plan.mode),
                    st.plan.hook_point.asStr(),
                    st.plan.rank,
                    st.plan.orthonormal,
                    active_layers,
                    st.plan.num_layers,
                    st.default_alpha,
                },
            );
        }
        errdefer if (eng.steer) |*st| {
            st.deinit(eng.device, true);
            eng.steer = null;
        };
        if (eng.w.expert_pager != null and !mc.quant_format.isGgml() and !mc.quant_format.isFitq() and eng.w.layers.len > 0) {
            if (ct_cfg.enabled) {
                eng.cpu_tail = try Qwen4CpuTailRuntime.init(
                    allocator,
                    device,
                    tp_world,
                    ct_cfg,
                    mc.hidden_size,
                    eng.w.layers[0].moe.inter_local,
                    mc.activeMoeTopk(),
                );
            }
        }
        errdefer if (eng.cpu_tail) |*ct| {
            ct.deinit(eng.device);
            eng.cpu_tail = null;
        };
        if (eng.supportsMegakernelModel()) {
            errdefer eng.deinitMegaWorkers(true);
            try eng.initMegaWorker();
        }
        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, q, prof_mode)) |p| {
                eng.prof = p;
                eng.syncProfMem();
            } else |_| {}
        }
        const tgt0 = eng.device.gfxTarget(@intCast(eng.rankAt(0).dev_idx));
        const is_rdna1 = (tgt0 >= 100100 and tgt0 < 100300);
        eng.hc_hybrid_enabled = if (std.c.getenv("HIX2_QWEN4_HC_HYBRID")) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else
            (!is_rdna1 or eng.tp_world <= 2);
        eng.hc_up_shard_enabled = if (std.c.getenv("HIX2_QWEN4_HC_UP_SHARD")) |raw|
            std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")
        else
            false;
        const env = @import("util").env;
        eng.twopass_pf_enabled = env.isTwoPassPfEnabled();
        eng.twopass_pf_min_m = env.getTwoPassPfMinM(hi2_v6_twopass.DEFAULT_MIN_M);
        if (eng.w.is_real_weights or std.c.getenv("HIX2_LOAD_PROF") != null) {
            const wall_dt = util.nowNs() - t_tp_load0;
            const wall_ms = @as(f64, @floatFromInt(if (wall_dt > 0) wall_dt else 0)) / 1_000_000.0;
            std.log.info(
                "qwen4 load complete: tp_world={d} shared_mmap={} wall={d:.1}ms",
                .{ tp_world, shared_mmap != null, wall_ms },
            );
        }
        return eng;
    }

    fn initMegaWorker(self: *Qwen4Engine) !void {
        const mc = &self.w.mc;
        const w: usize = @intCast(self.tp_world);
        const num_layers = self.w.layers.len;
        const max_s = self.slots.len;

        const layers_in = try self.allocator.alloc(megakernel.LayerBuildInput, num_layers);
        defer self.allocator.free(layers_in);
        const sls_in = try self.allocator.alloc(megakernel.SlotLayerStateInput, max_s * num_layers);
        defer self.allocator.free(sls_in);
        const ple_sig_vas = try self.allocator.alloc(u64, self.w.num_ple_layers);
        defer self.allocator.free(ple_sig_vas);

        const ple_e_stride: u64 = @intCast(types.pleEStrideBytes(1, mc.ple_embed_dim));
        const mega_prof = if (std.c.getenv("HIX2_QWEN4_MEGA_PROFILE")) |raw|
            std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")
        else
            false;
        const is_fitq2 = self.w.lm_head.isFitq2();
        const is_hi2v7 = (!is_fitq2) and self.w.has_hi2v7;
        const is_v6 = (!is_fitq2) and (!is_hi2v7) and mc.quant_format.isHi2V6();
        const is_tp = (self.tp_world > 1);
        errdefer self.deinitMegaWorkers(true);

        for (0..w) |r| {
            const rk = self.rankAt(r);
            const sh = rk.w.sh;
            var v7_lm_desc_va: u64 = rk.w.lm_head.descs.va;
            if (is_hi2v7) {
                var n_descs: usize = 1; // lm_head
                for (rk.w.layers) |*lw| {
                    n_descs += switch (lw.attn) {
                        .gdn => 3,
                        .qsa => 4,
                    };
                    n_descs += 3; // sh_gate, sh_up, sh_down
                    n_descs += (lw.moe.v7_w13.?.len + lw.moe.v7_w2.?.len);
                }
                const desc_align: usize = 256;
                const arena_bytes: usize = n_descs * std.mem.alignForward(usize, @sizeOf(abi.Hix2Hi2V7Desc), desc_align) + 4096;
                self.hi2v7_mega_desc_arenas[r] = try arena_mod.VramArena.init(self.device, rk.dev_idx, arena_bytes, self.weightsMemKind());
                v7_lm_desc_va = try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &rk.w.lm_head);
            }
            for (rk.w.layers, 0..) |*lw, l| {
                const ple_in: ?megakernel.PleLayerInput = if (lw.ple) |*pw| .{
                    .ple_idx = @intCast(lw.ple_idx),
                    .key_proj_va = pw.key_proj.va,
                    .value_proj_va = pw.value_proj.va,
                    .norm_key_va = pw.norm_key.va,
                    .norm_query_va = pw.norm_query.va,
                    .norm_conv_va = pw.norm_conv.va,
                    .conv1d_va = pw.conv1d.va,
                } else null;
                const attn_in: megakernel.AttnInput = switch (lw.attn) {
                    .gdn => |*gw| .{ .gdn = .{
                        .qkv_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &gw.qkv) else gw.qkv.descs.va,
                        .z_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &gw.z) else gw.z.descs.va,
                        .out_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &gw.out) else gw.out.descs.va,
                        .in_proj_a_va = gw.in_proj_a.va,
                        .in_proj_b_va = gw.in_proj_b.va,
                        .conv1d_va = gw.conv1d.va,
                        .a_log_va = gw.a_log.va,
                        .dt_bias_va = gw.dt_bias.va,
                        .norm_va = gw.norm.va,
                    } },
                    .qsa => |*qw| blk_qsa: {
                        const kv_pool_va = if (rk.qsa_kvstream.*) |*qs|
                            qs.ringLayerVa(lw.sub_idx)
                        else if (rk.kv_pager.*) |*kp|
                            kp.kv_pool_slices[lw.sub_idx].va
                        else
                            0;
                        break :blk_qsa .{ .qsa = .{
                            .q_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &qw.q) else qw.q.descs.va,
                            .k_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &qw.k) else qw.k.descs.va,
                            .v_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &qw.v) else qw.v.descs.va,
                            .o_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &qw.o) else qw.o.descs.va,
                            .q_norm_va = qw.q_norm.va,
                            .k_norm_va = qw.k_norm.va,
                            .idx_qk_va = qw.idx_qk.va,
                            .idx_q_ln_va = qw.idx_q_ln.va,
                            .idx_k_ln_va = qw.idx_k_ln.va,
                            .kv_pool_va = kv_pool_va,
                            .kv_host_pool_va = if (rk.qsa_kvstream.*) |*qs| qs.hostLayerVa(lw.sub_idx) else 0,
                            .kv_res_va = if (rk.qsa_kvstream.*) |*qs| qs.resVa(lw.sub_idx) else 0,
                            .kv_slot_block_va = if (rk.qsa_kvstream.*) |*qs| qs.slotBlockVa(lw.sub_idx) else 0,
                            .kv_slot_state_va = if (rk.qsa_kvstream.*) |*qs| qs.slotStateVa(lw.sub_idx) else 0,
                            .kv_ctl_va = if (rk.qsa_kvstream.*) |*qs| qs.ctlVa(lw.sub_idx) else 0,
                            .kv_miss_block_va = if (rk.qsa_kvstream.*) |*qs| qs.missBlockVa(lw.sub_idx) else 0,
                            .kv_miss_slot_va = if (rk.qsa_kvstream.*) |*qs| qs.missSlotVa(lw.sub_idx) else 0,
                            .kv_n_blocks = if (rk.qsa_kvstream.*) |*qs| @intCast(qs.cfg.n_host_blocks) else 0,
                            .kv_n_slots = if (rk.qsa_kvstream.*) |*qs| @intCast(qs.cfg.n_ring_slots) else 0,
                        } };
                    },
                };
                var df2_slot: u8 = 0xFF;
                if (self.dflash2 != null) {
                    for (0..self.dflash2_num_aux) |ai| {
                        if (self.dflash2_target_layers[ai] == l) {
                            df2_slot = @intCast(ai);
                            break;
                        }
                    }
                }
                layers_in[l] = .{
                    .ple = ple_in,
                    .sub_idx = @intCast(lw.sub_idx),
                    .dflash2_aux_slot = df2_slot,
                    .attn_hc = .{
                        .norm_va = lw.attn_hc.norm.va,
                        .down_va = lw.attn_hc.down.va,
                        .up_va = lw.attn_hc.up.va,
                        .inj_va = lw.attn_hc.inj.va,
                        .down_i8_va = lw.attn_hc.down_i8.va,
                        .down_sc_va = lw.attn_hc.down_sc.va,
                        .up_i8_va = lw.attn_hc.up_i8.va,
                        .up_sc_va = lw.attn_hc.up_sc.va,
                    },
                    .mlp_hc = .{
                        .norm_va = lw.mlp_hc.norm.va,
                        .down_va = lw.mlp_hc.down.va,
                        .up_va = lw.mlp_hc.up.va,
                        .inj_va = lw.mlp_hc.inj.va,
                        .down_i8_va = lw.mlp_hc.down_i8.va,
                        .down_sc_va = lw.mlp_hc.down_sc.va,
                        .up_i8_va = lw.mlp_hc.up_i8.va,
                        .up_sc_va = lw.mlp_hc.up_sc.va,
                    },
                    .attn = attn_in,
                    .moe = .{
                        .gate_va = lw.moe.gate.va,
                        .w13_descs_va = if (is_hi2v7) try uploadHi2V7MegaExpertArray(self.allocator, self.device, &self.hi2v7_mega_desc_arenas[r].?, lw.moe.v7_w13.?, if (rk.w.sh.moe_ep) rk.w.sh.moe_ep_world else 1) else lw.moe.w13.descs.va,
                        .w2_descs_va = if (is_hi2v7) try uploadHi2V7MegaExpertArray(self.allocator, self.device, &self.hi2v7_mega_desc_arenas[r].?, lw.moe.v7_w2.?, if (rk.w.sh.moe_ep) rk.w.sh.moe_ep_world else 1) else lw.moe.w2.descs.va,
                        .w13_needs_pair_quant = lw.moe.w13.needs_pair_quant,
                        .w13_part_off = lw.moe.w13_part_off,
                        .sh_gate_w_va = lw.moe.sh_gate_w.va,
                        .sh_gate_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &lw.moe.sh_gate) else lw.moe.sh_gate.descs.va,
                        .sh_up_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &lw.moe.sh_up) else lw.moe.sh_up.descs.va,
                        .sh_down_descs_va = if (is_hi2v7) try uploadHi2V7MegaDescSlice(self.device, &self.hi2v7_mega_desc_arenas[r].?, &lw.moe.sh_down) else lw.moe.sh_down.descs.va,
                    },
                };
            }

            for (rk.slots, 0..) |*sl, si| {
                for (rk.w.layers, 0..) |*lw, l| {
                    const is_qsa = (lw.attn == .qsa);
                    const bt_va: u64 = if (is_qsa) blk: {
                        if (rk.kv_pager.*) |*kp| {
                            const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                            break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                        }
                        break :blk 0;
                    } else 0;
                    sls_in[si * num_layers + l] = .{
                        .ple_conv_state_va = if (lw.ple != null) sl.ple_conv_state[lw.ple_idx].va else 0,
                        .gdn_conv_state_va = if (!is_qsa) sl.gdn_conv_state[lw.sub_idx].va else 0,
                        .gdn_rec_state_va = if (!is_qsa) sl.gdn_rec_state[lw.sub_idx].va else 0,
                        .qsa_block_table_va = bt_va,
                        .qsa_idx_k_ring_va = if (is_qsa) sl.qsa_idx_k_ring[lw.sub_idx].va else 0,
                        .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                    };
                }
            }

            for (0..self.w.num_ple_layers) |ple_i| {
                ple_sig_vas[ple_i] = if (self.ple_worker.use_async)
                    self.ple_worker.pleSig(r, ple_i).valueVa()
                else
                    0;
            }
            const ple_stage_vas_r: [2]u64 = if (self.ple_worker.use_async)
                self.ple_worker.ple_stage_vas[r]
            else
                .{ 0, 0 };
            const p2p_va: u64 = if (self.tp_group) |*tg| tg.state_vas[r] else 0;

            const tgt0 = self.device.gfxTarget(@intCast(rk.dev_idx));
            const is_rdna1_fitq2_tp = is_fitq2 and is_tp and (tgt0 >= 100100 and tgt0 < 100200);
            const skip_decode_mega = is_hi2v7 or is_rdna1_fitq2_tp;
            const mega_k = if (skip_decode_mega)
                std.mem.zeroes(hal.KernelDesc)
            else if (is_fitq2) blk_f2: {
                const k = if (is_tp) rk.k.decode_megakernel_fitq2_tp else rk.k.decode_megakernel_fitq2;
                if (k.symbol_ptr == 0) {
                    std.log.warn("qwen4 fitq2 megakernel symbol missing from hsaco bundle; falling back to unfused decode", .{});
                    self.deinitMegaWorkers(true);
                    return;
                }
                break :blk_f2 k;
            } else if (is_tp)
                (if (is_v6)
                    (if (mega_prof) rk.k.decode_megakernel_v6_tp_prof else rk.k.decode_megakernel_v6_tp)
                else
                    rk.k.decode_megakernel_tp)
            else if (is_v6)
                rk.k.decode_megakernel_v6
            else if (mega_prof)
                rk.k.decode_megakernel_prof
            else
                rk.k.decode_megakernel;

            const scratch_in = megakernel.ScratchBuildInput{
                .x_va = rk.scratch.x.va,
                .s_va = rk.scratch.s.va,
                .s_hat_va = rk.scratch.s_hat.va,
                .hc_u_va = rk.scratch.hc_u.va,
                .hc_u_shard_va = rk.scratch.hc_u_shard.va,
                .hc_out_shard_va = rk.scratch.hc_out_shard.va,
                .hc_inj_va = rk.scratch.hc_inj.va,
                .blk_in_va = rk.scratch.blk_in.va,
                .sub_out_va = rk.scratch.sub_out.va,
                .ple_e_va = rk.scratch.ple_e.va,
                .ple_key_va = rk.scratch.ple_key.va,
                .ple_val_va = rk.scratch.ple_val.va,
                .ple_gated_va = rk.scratch.ple_gated.va,
                .ple_conv_in_va = rk.scratch.ple_conv_in.va,
                .gdn_qkv_va = rk.scratch.gdn_qkv.va,
                .gdn_z_va = rk.scratch.gdn_z.va,
                .gdn_a_va = rk.scratch.gdn_a.va,
                .gdn_b_va = rk.scratch.gdn_b.va,
                .gdn_y_raw_va = rk.scratch.gdn_y_raw.va,
                .gdn_out_va = rk.scratch.gdn_out.va,
                .qsa_q_gate_va = rk.scratch.qsa_q_gate.va,
                .qsa_k_va = rk.scratch.qsa_k.va,
                .qsa_v_va = rk.scratch.qsa_v.va,
                .qsa_q_va = rk.scratch.qsa_q.va,
                .qsa_gate_va = rk.scratch.qsa_gate.va,
                .qsa_idx_qk_va = rk.scratch.qsa_idx_qk.va,
                .qsa_idx_q_va = rk.scratch.qsa_idx_q.va,
                .qsa_scores_va = rk.scratch.qsa_scores.va,
                .qsa_sel_blocks_va = rk.scratch.qsa_sel_blocks.va,
                .qsa_sel_counts_va = rk.scratch.qsa_sel_counts.va,
                .qsa_split_ml_va = rk.scratch.qsa_split_ml.va,
                .qsa_split_acc_va = rk.scratch.qsa_split_acc.va,
                .qsa_attn_out_va = rk.scratch.qsa_attn_out.va,
                .router_ids_va = rk.scratch.rids.va,
                .router_wts_va = rk.scratch.rwts.va,
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .aux_x_i8_0_va = rk.scratch.aux_x_i8_0.va,
                .aux_x_i8_1_va = rk.scratch.aux_x_i8_1.va,
                .aux_x_sc_0_va = rk.scratch.aux_x_sc_0.va,
                .aux_x_sc_1_va = rk.scratch.aux_x_sc_1.va,
                .sh_x_i8_va = rk.scratch.sh_x_i8.va,
                .sh_x_sc_va = rk.scratch.sh_x_sc.va,
                .gu_va = rk.scratch.gu.va,
                .r_out_va = rk.scratch.r_out.va,
                .sh_gu_va = rk.scratch.sh_gu.va,
                .sh_out_va = rk.scratch.sh_out.va,
                .final_h_va = rk.scratch.final_h.va,
                .logits_va = rk.scratch.logits.va,
            };

            if (!skip_decode_mega) {
                const mw = try megakernel.Qwen4MegaWorker.init(
                self.allocator,
                self.device,
                rk.q,
                self.weightsMemKind(),
                mega_k,
                .{
                    .mc = mc,
                    .max_seq_len = self.cfg.max_seq_len,
                    .max_active_seqs = @intCast(max_s),
                    .num_ple_layers = @intCast(self.w.num_ple_layers),
                    .ple_e_stride_bytes = ple_e_stride,
                    .use_async_ple = self.ple_worker.use_async,
                    .ple_stage_buf_vas = ple_stage_vas_r,
                    .ple_ready_sig_vas = ple_sig_vas,
                    .embed_row_i8_va = rk.w.embed_row_i8.va,
                    .embed_row_scale_va = rk.w.embed_row_scale.va,
                    .final_hc_norm_va = rk.w.final_hc_norm.va,
                    .final_hc_down_va = rk.w.final_hc_down.va,
                    .final_hc_up_va = rk.w.final_hc_up.va,
                    .lm_head_descs_va = rk.w.lm_head.descs.va,
                    .layers = layers_in,
                    .slot_layer_states = sls_in,
                    .scratch = scratch_in,
                    .is_v6 = is_v6,
                    .is_fitq2 = is_fitq2,
                    .moe_ep = sh.moe_ep,
                    .tp_world = self.tp_world,
                    .tp_rank = @intCast(r),
                    .dev_idx = rk.dev_idx,
                    .p2p_state_va = p2p_va,
                    .vocab_start = sh.vocab_start,
                    .local_vocab_size = sh.vocab_local,
                    .global_vocab_size = mc.vocab_size,
                    .local_intermediate_size = sh.inter_local,
                    .global_intermediate_size = mc.intermediate_size,
                    .local_shared_intermediate_size = sh.sh_inter_local,
                    .local_linear_num_key_heads = sh.h_k_local,
                    .local_linear_num_value_heads = sh.h_v_local,
                    .local_num_attention_heads = sh.h_q_local,
                    .local_num_key_value_heads = sh.h_kv_local,
                    .gdn_q_row_off = sh.gdn_q_row_off,
                    .gdn_k_row_off = sh.gdn_k_row_off,
                    .gdn_v_row_off = sh.gdn_v_row_off,
                    .gdn_z_row_off = sh.gdn_z_row_off,
                    .qsa_q_row_off = sh.qsa_q_row_off,
                    .qsa_kv_row_off = sh.qsa_kv_row_off,
                    .moe_sh_row_off = sh.moe_sh_off,
                    .hc_r_local = sh.hc_r_local,
                    .hc_h_local = sh.hc_h_local,
                    .hc_h_off = sh.hc_h_off,
                },
            );
            if (r == 0) self.mega_worker = mw else self.peer_mega_workers[r - 1] = mw;
            }

            const primary_m8 = (self.dflash2 != null);
            const dual_m8 = (!primary_m8) and (is_v6 or is_fitq2 or is_hi2v7) and !is_rdna1_fitq2_tp and (self.cfg.max_chunk >= abi.HIX2_QWEN4_VERIFY_MAX_M) and
                if (self.mtp) |*mt| (mt.max_draft_cap > 5) else false;
            if (is_rdna1_fitq2_tp and !primary_m8) {
                if (self.mtp) |*mt| {
                    if (mt.max_draft_cap > 5) mt.max_draft_cap = 5;
                }
            }
            const req_verify_m: usize = if (primary_m8) abi.HIX2_QWEN4_VERIFY_MAX_M else 6;
            const has_verify_spec = (self.mtp != null) or (self.dflash2 != null);
            const split_env_disabled = (std.c.getenv("HIX2_QWEN4_VERIFY_NO_SPLIT_MOE") != null) or
                (std.c.getenv("HIX2_QWEN4_NO_GRAPHS") != null);
            const fitq2_gdn_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_gdn_slice_fitq2_tp_m8 else rk.k.verify_gdn_slice_fitq2_m8)
            else if (self.tp_world > 1)
                rk.k.verify_gdn_slice_fitq2_tp
            else
                rk.k.verify_gdn_slice_fitq2;
            const fitq2_qsa_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_qsa_slice_fitq2_tp_m8 else rk.k.verify_qsa_slice_fitq2_m8)
            else if (self.tp_world > 1)
                rk.k.verify_qsa_slice_fitq2_tp
            else
                rk.k.verify_qsa_slice_fitq2;
            const fitq2_lm_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_lm_slice_fitq2_tp_m8 else rk.k.verify_lm_slice_fitq2_m8)
            else if (self.tp_world > 1)
                rk.k.verify_lm_slice_fitq2_tp
            else
                rk.k.verify_lm_slice_fitq2;
            const fitq2_moe_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_moe_layer_fitq2_tp_m8 else rk.k.verify_moe_layer_fitq2_m8)
            else if (self.tp_world > 1)
                rk.k.verify_moe_layer_fitq2_tp
            else
                rk.k.verify_moe_layer_fitq2;
            const hi2v7_gdn_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_gdn_slice_hi2v7_tp_m8 else rk.k.verify_gdn_slice_hi2v7_m8)
            else if (self.tp_world > 1)
                rk.k.verify_gdn_slice_hi2v7_tp
            else
                rk.k.verify_gdn_slice_hi2v7;
            const hi2v7_qsa_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_qsa_slice_hi2v7_tp_m8 else rk.k.verify_qsa_slice_hi2v7_m8)
            else if (self.tp_world > 1)
                rk.k.verify_qsa_slice_hi2v7_tp
            else
                rk.k.verify_qsa_slice_hi2v7;
            const hi2v7_lm_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_lm_slice_hi2v7_tp_m8 else rk.k.verify_lm_slice_hi2v7_m8)
            else if (self.tp_world > 1)
                rk.k.verify_lm_slice_hi2v7_tp
            else
                rk.k.verify_lm_slice_hi2v7;
            const hi2v7_moe_k = if (primary_m8)
                (if (self.tp_world > 1) rk.k.verify_moe_layer_hi2v7_tp_m8 else rk.k.verify_moe_layer_hi2v7_m8)
            else if (self.tp_world > 1)
                rk.k.verify_moe_layer_hi2v7_tp
            else
                rk.k.verify_moe_layer_hi2v7;
            const specialized_layout_ok = rk.w.layers.len > 0 and rk.w.layers[0].attn == .gdn and blk_slo: {
                for (rk.w.layers) |*lw| {
                    if (lw.attn == .qsa and lw.ple != null) break :blk_slo false;
                }
                break :blk_slo true;
            };
            const fitq2_slices_ok = is_fitq2 and !split_env_disabled and specialized_layout_ok and
                fitq2_gdn_k.symbol_ptr != 0 and
                fitq2_qsa_k.symbol_ptr != 0 and
                fitq2_lm_k.symbol_ptr != 0 and
                fitq2_moe_k.symbol_ptr != 0;
            const hi2v7_slices_ok = is_hi2v7 and !split_env_disabled and specialized_layout_ok and
                hi2v7_gdn_k.symbol_ptr != 0 and
                hi2v7_qsa_k.symbol_ptr != 0 and
                hi2v7_lm_k.symbol_ptr != 0 and
                hi2v7_moe_k.symbol_ptr != 0;
            if ((has_verify_spec or fitq2_slices_ok) and self.cfg.max_chunk >= req_verify_m and (!primary_m8 or is_v6 or is_fitq2 or is_hi2v7) and (!is_fitq2 or fitq2_slices_ok) and (!is_hi2v7 or hi2v7_slices_ok)) {
                var bank_sls: [abi.HIX2_QWEN4_VERIFY_BANKS][]megakernel.SlotLayerStateInput = undefined;
                bank_sls[0] = sls_in;
                var bank_alloced: usize = 1;
                defer for (1..bank_alloced) |bi| self.allocator.free(bank_sls[bi]);
                for (1..abi.HIX2_QWEN4_VERIFY_BANKS) |bi| {
                    if (has_verify_spec) {
                        bank_sls[bi] = try self.allocator.alloc(megakernel.SlotLayerStateInput, max_s * num_layers);
                        bank_alloced += 1;
                        if (self.mtp) |*mt| {
                            mt.ranks[r].populateVerifyBankLayerStates(rk.slots, rk.w.layers, @intCast(bi), rk.kv_pager, bank_sls[bi]);
                        } else if (self.dflash2) |*df| {
                            df.ranks[r].populateVerifyBankLayerStates(rk.slots, rk.w.layers, @intCast(bi), rk.kv_pager, bank_sls[bi]);
                        }
                    } else {
                        bank_sls[bi] = sls_in;
                    }
                }
                const verify_final_h_va: u64 = if (self.mtp) |*mt|
                    mt.ranks[r].verify_final_h.va
                else if (self.dflash2) |*df|
                    df.ranks[r].verify_final_h.va
                else
                    rk.scratch.final_h.va;
                const verify_logits_va: u64 = if (self.mtp) |*mt|
                    mt.ranks[r].verify_logits.va
                else if (self.dflash2) |*df|
                    df.ranks[r].verify_logits.va
                else
                    rk.scratch.logits.va;
                const verify_prof = (std.c.getenv("HIX2_MTP_PROF") != null);
                const split_moe_eligible = blk_sme: {
                    if (is_fitq2) break :blk_sme fitq2_slices_ok;
                    if (is_hi2v7) break :blk_sme hi2v7_slices_ok;
                    if (!is_v6) break :blk_sme false;
                    for (rk.w.layers) |*lw| {
                        const w13 = lw.moe.w13;
                        const w2 = lw.moe.w2;
                        if (!w13.isV6() or !w2.isV6()) break :blk_sme false;
                        if ((w13.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0) break :blk_sme false;
                        if ((w2.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0) break :blk_sme false;
                        inline for (.{ lw.moe.sh_gate, lw.moe.sh_up, lw.moe.sh_down }) |shw| {
                            if (!shw.isV6()) break :blk_sme false;
                            const is_soa = (shw.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                            if (is_soa and shw.v6_desc0.uniform_cid != 23) break :blk_sme false;
                        }
                    }
                    break :blk_sme true;
                };
                const zero_k = std.mem.zeroes(hal.KernelDesc);
                const verify_m8_k = if (is_fitq2 or is_hi2v7)
                    zero_k
                else if (is_tp)
                    (if (verify_prof and (!split_moe_eligible or split_env_disabled)) rk.k.verify_megakernel_v6_tp_prof_m8 else rk.k.verify_megakernel_v6_tp_m8)
                else
                    rk.k.verify_megakernel_v6_m8;
                const attn_slice_m8_k = if (is_fitq2 or is_hi2v7) zero_k else if (self.tp_world > 1) rk.k.verify_attn_slice_v6_tp_m8 else rk.k.verify_attn_slice_v6_m8;
                const gdn_slice_m8_k = if (is_hi2v7)
                    (if (self.tp_world > 1) rk.k.verify_gdn_slice_hi2v7_tp_m8 else rk.k.verify_gdn_slice_hi2v7_m8)
                else if (is_fitq2)
                    (if (self.tp_world > 1) rk.k.verify_gdn_slice_fitq2_tp_m8 else rk.k.verify_gdn_slice_fitq2_m8)
                else if (self.tp_world > 1) rk.k.verify_gdn_slice_v6_tp_m8 else rk.k.verify_gdn_slice_v6_m8;
                const gdn_slice_prof_m8_k = if (is_fitq2 or is_hi2v7) zero_k else if (self.tp_world > 1) rk.k.verify_gdn_slice_v6_tp_prof_m8 else rk.k.verify_gdn_slice_v6_prof_m8;
                const qsa_slice_m8_k = if (is_hi2v7)
                    (if (self.tp_world > 1) rk.k.verify_qsa_slice_hi2v7_tp_m8 else rk.k.verify_qsa_slice_hi2v7_m8)
                else if (is_fitq2)
                    (if (self.tp_world > 1) rk.k.verify_qsa_slice_fitq2_tp_m8 else rk.k.verify_qsa_slice_fitq2_m8)
                else if (self.tp_world > 1) rk.k.verify_qsa_slice_v6_tp_m8 else rk.k.verify_qsa_slice_v6_m8;
                const qsa_slice_prof_m8_k = if (is_fitq2 or is_hi2v7) zero_k else if (self.tp_world > 1) rk.k.verify_qsa_slice_v6_tp_prof_m8 else rk.k.verify_qsa_slice_v6_prof_m8;
                const lm_slice_m8_k = if (is_hi2v7)
                    (if (self.tp_world > 1) rk.k.verify_lm_slice_hi2v7_tp_m8 else rk.k.verify_lm_slice_hi2v7_m8)
                else if (is_fitq2)
                    (if (self.tp_world > 1) rk.k.verify_lm_slice_fitq2_tp_m8 else rk.k.verify_lm_slice_fitq2_m8)
                else if (self.tp_world > 1) rk.k.verify_lm_slice_v6_tp_m8 else rk.k.verify_lm_slice_v6_m8;
                const lm_slice_prof_m8_k = if (is_fitq2 or is_hi2v7) zero_k else if (self.tp_world > 1) rk.k.verify_lm_slice_v6_tp_prof_m8 else rk.k.verify_lm_slice_v6_prof_m8;
                const moe_layer_m8_k = if (is_hi2v7)
                    (if (self.tp_world > 1) rk.k.verify_moe_layer_hi2v7_tp_m8 else rk.k.verify_moe_layer_hi2v7_m8)
                else if (is_fitq2)
                    (if (self.tp_world > 1) rk.k.verify_moe_layer_fitq2_tp_m8 else rk.k.verify_moe_layer_fitq2_m8)
                else if (self.tp_world > 1) rk.k.verify_moe_layer_v6_tp_m8 else rk.k.verify_moe_layer_v6_m8;
                const moe_layer_prof_m8_k = if (is_fitq2 or is_hi2v7) zero_k else if (self.tp_world > 1) rk.k.verify_moe_layer_v6_tp_prof_m8 else rk.k.verify_moe_layer_v6_prof_m8;

                const verify_k = if (is_fitq2 or is_hi2v7)
                    zero_k
                else if (primary_m8)
                    verify_m8_k
                else if (is_tp)
                    (if (is_v6)
                        (if (verify_prof and (!split_moe_eligible or split_env_disabled)) rk.k.verify_megakernel_v6_tp_prof else rk.k.verify_megakernel_v6_tp)
                    else
                        rk.k.verify_megakernel_tp)
                else if (is_v6)
                    rk.k.verify_megakernel_v6
                else
                    rk.k.verify_megakernel;
                const attn_slice_k = if (is_fitq2 or is_hi2v7)
                    zero_k
                else if (primary_m8)
                    attn_slice_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_attn_slice_v6_tp else rk.k.verify_attn_slice_v6)
                else
                    zero_k;
                const gdn_slice_k = if (is_hi2v7)
                    hi2v7_gdn_k
                else if (is_fitq2)
                    fitq2_gdn_k
                else if (primary_m8)
                    gdn_slice_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_gdn_slice_v6_tp else rk.k.verify_gdn_slice_v6)
                else
                    zero_k;
                const gdn_slice_prof_k = if (is_fitq2 or is_hi2v7)
                    zero_k
                else if (primary_m8)
                    gdn_slice_prof_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_gdn_slice_v6_tp_prof else rk.k.verify_gdn_slice_v6_prof)
                else
                    zero_k;
                const qsa_slice_k = if (is_hi2v7)
                    hi2v7_qsa_k
                else if (is_fitq2)
                    fitq2_qsa_k
                else if (primary_m8)
                    qsa_slice_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_qsa_slice_v6_tp else rk.k.verify_qsa_slice_v6)
                else
                    zero_k;
                const qsa_slice_prof_k = if (is_fitq2 or is_hi2v7)
                    zero_k
                else if (primary_m8)
                    qsa_slice_prof_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_qsa_slice_v6_tp_prof else rk.k.verify_qsa_slice_v6_prof)
                else
                    zero_k;
                const lm_slice_k = if (is_hi2v7)
                    hi2v7_lm_k
                else if (is_fitq2)
                    fitq2_lm_k
                else if (primary_m8)
                    lm_slice_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_lm_slice_v6_tp else rk.k.verify_lm_slice_v6)
                else
                    zero_k;
                const lm_slice_prof_k = if (is_fitq2 or is_hi2v7)
                    zero_k
                else if (primary_m8)
                    lm_slice_prof_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_lm_slice_v6_tp_prof else rk.k.verify_lm_slice_v6_prof)
                else
                    zero_k;
                const moe_layer_k = if (is_hi2v7)
                    hi2v7_moe_k
                else if (is_fitq2)
                    fitq2_moe_k
                else if (primary_m8)
                    moe_layer_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_moe_layer_v6_tp else rk.k.verify_moe_layer_v6)
                else
                    zero_k;
                const moe_layer_prof_k = if (is_fitq2 or is_hi2v7)
                    zero_k
                else if (primary_m8)
                    moe_layer_prof_m8_k
                else if (is_v6)
                    (if (self.tp_world > 1) rk.k.verify_moe_layer_v6_tp_prof else rk.k.verify_moe_layer_v6_prof)
                else
                    zero_k;
                const vmw = try megakernel.Qwen4VerifyMegaWorker.init(
                    self.allocator,
                    self.device,
                    rk.q,
                    self.weightsMemKind(),
                    verify_k,
                    .{
                        .mc = mc,
                        .max_seq_len = self.cfg.max_seq_len,
                        .max_active_seqs = @intCast(max_s),
                        .num_ple_layers = @intCast(self.w.num_ple_layers),
                        .ple_e_stride_bytes = ple_e_stride,
                        .use_async_ple = self.ple_worker.use_async,
                        .ple_stage_buf_vas = ple_stage_vas_r,
                        .ple_ready_sig_vas = ple_sig_vas,
                        .embed_row_i8_va = rk.w.embed_row_i8.va,
                        .embed_row_scale_va = rk.w.embed_row_scale.va,
                        .final_hc_norm_va = rk.w.final_hc_norm.va,
                        .final_hc_down_va = rk.w.final_hc_down.va,
                        .final_hc_up_va = rk.w.final_hc_up.va,
                        .lm_head_descs_va = if (is_hi2v7) v7_lm_desc_va else rk.w.lm_head.descs.va,
                        .layers = layers_in,
                        .bank_slot_layer_states = bank_sls,
                        .scratch = scratch_in,
                        .verify_final_h_va = verify_final_h_va,
                        .verify_logits_va = verify_logits_va,
                        .is_v6 = is_v6,
                        .is_fitq2 = is_fitq2,
                        .is_hi2v7 = is_hi2v7,
                        .moe_ep = sh.moe_ep,
                        .tp_world = self.tp_world,
                        .tp_rank = @intCast(r),
                        .dev_idx = rk.dev_idx,
                        .p2p_state_va = p2p_va,
                        .vocab_start = sh.vocab_start,
                        .local_vocab_size = sh.vocab_local,
                        .global_vocab_size = mc.vocab_size,
                        .local_intermediate_size = sh.inter_local,
                        .global_intermediate_size = mc.intermediate_size,
                        .local_shared_intermediate_size = sh.sh_inter_local,
                        .local_linear_num_key_heads = sh.h_k_local,
                        .local_linear_num_value_heads = sh.h_v_local,
                        .local_num_attention_heads = sh.h_q_local,
                        .local_num_key_value_heads = sh.h_kv_local,
                        .gdn_q_row_off = sh.gdn_q_row_off,
                        .gdn_k_row_off = sh.gdn_k_row_off,
                        .gdn_v_row_off = sh.gdn_v_row_off,
                        .gdn_z_row_off = sh.gdn_z_row_off,
                        .qsa_q_row_off = sh.qsa_q_row_off,
                        .qsa_kv_row_off = sh.qsa_kv_row_off,
                        .moe_sh_row_off = sh.moe_sh_off,
                        .hc_r_local = sh.hc_r_local,
                        .hc_h_local = sh.hc_h_local,
                        .hc_h_off = sh.hc_h_off,
                        .dflash2_aux_va = if (r == 0 and self.dflash2 != null) self.dflash2_aux_vas[0] else 0,
                        .dflash2_num_aux = if (self.dflash2 != null) self.dflash2_num_aux else 0,
                        .attn_slice_k = attn_slice_k,
                        .gdn_slice_k = gdn_slice_k,
                        .gdn_slice_prof_k = gdn_slice_prof_k,
                        .qsa_slice_k = qsa_slice_k,
                        .qsa_slice_prof_k = qsa_slice_prof_k,
                        .lm_slice_k = lm_slice_k,
                        .lm_slice_prof_k = lm_slice_prof_k,
                        .moe_layer_k = moe_layer_k,
                        .moe_layer_prof_k = moe_layer_prof_k,
                        .verify_m8_k = if (dual_m8) verify_m8_k else zero_k,
                        .attn_slice_m8_k = if (dual_m8) attn_slice_m8_k else zero_k,
                        .gdn_slice_m8_k = if (dual_m8) gdn_slice_m8_k else zero_k,
                        .gdn_slice_prof_m8_k = if (dual_m8) gdn_slice_prof_m8_k else zero_k,
                        .qsa_slice_m8_k = if (dual_m8) qsa_slice_m8_k else zero_k,
                        .qsa_slice_prof_m8_k = if (dual_m8) qsa_slice_prof_m8_k else zero_k,
                        .lm_slice_m8_k = if (dual_m8) lm_slice_m8_k else zero_k,
                        .lm_slice_prof_m8_k = if (dual_m8) lm_slice_prof_m8_k else zero_k,
                        .moe_layer_m8_k = if (dual_m8) moe_layer_m8_k else zero_k,
                        .moe_layer_prof_m8_k = if (dual_m8) moe_layer_prof_m8_k else zero_k,
                        .split_moe_eligible = split_moe_eligible,
                        .primary_m8 = primary_m8,
                    },
                );
                if (r == 0) self.verify_mega_worker = vmw else self.peer_verify_mega_workers[r - 1] = vmw;
                if (r == 0) {
                    std.log.info("qwen4 verify_mega: m8={} dual_m8={} split_verify={} specialized={} eligible={} layers={d} gdn_ctas={d} qsa_ctas={d} lm_ctas={d} moe_ctas={d} m8_qsa_ctas={d}", .{
                        primary_m8,
                        dual_m8,
                        vmw.split_graph != null,
                        vmw.specialized,
                        split_moe_eligible,
                        rk.w.layers.len,
                        if (vmw.specialized) vmw.gdn_ctas else vmw.mega_ctas,
                        if (vmw.specialized) vmw.qsa_ctas else vmw.mega_ctas,
                        if (vmw.specialized) vmw.lm_ctas else vmw.mega_ctas,
                        vmw.moe_ctas,
                        if (dual_m8) (if (vmw.specialized) vmw.qsa_ctas_m8 else vmw.mega_ctas_m8) else 0,
                    });
                }
            }
        }
    }

    pub fn deinitMegaWorkers(self: *Qwen4Engine, gpu_idle: bool) void {
        if (self.mega_worker) |*mw| {
            mw.deinit(gpu_idle);
            self.mega_worker = null;
        }
        for (&self.peer_mega_workers) |*pmw| {
            if (pmw.*) |*mw| {
                mw.deinit(gpu_idle);
                pmw.* = null;
            }
        }
        if (self.verify_mega_worker) |*vmw| {
            vmw.deinit(gpu_idle);
            self.verify_mega_worker = null;
        }
        for (&self.peer_verify_mega_workers) |*pvmw| {
            if (pvmw.*) |*vmw| {
                vmw.deinit(gpu_idle);
                pvmw.* = null;
            }
        }
        if (gpu_idle) {
            for (&self.hi2v7_mega_desc_arenas) |*ao| {
                if (ao.*) |*a| {
                    a.deinit(self.device);
                    ao.* = null;
                }
            }
        }
    }

    pub fn weightsMemKind(self: *const Qwen4Engine) hal.MemKind {
        return if (self.state_arena.buf.kind == .host_vram_bar) .host_vram_bar else .device_cached;
    }

    pub fn stopMegaWorker(self: *Qwen4Engine) void {
        if (self.mega_worker) |*mw| {
            mw.stopWorker();
        }
        for (&self.peer_mega_workers) |*pmw| {
            if (pmw.*) |*mw| mw.stopWorker();
        }
    }

    pub fn stopVerifyMegaWorker(self: *Qwen4Engine) void {
        if (self.verify_mega_worker) |*vmw| {
            vmw.stopWorker();
        }
        for (&self.peer_verify_mega_workers) |*pvmw| {
            if (pvmw.*) |*vmw| vmw.stopWorker();
        }
    }

    fn freeSwappedState(self: *Qwen4Engine, sw: *weights.Qwen4SwappedState) void {
        if (self.kv_offload) |*kvo| {
            kvo.freeSwappedSeq(self.allocator, &sw.swapped_kv);
        }
        sw.snap.deinit(self.allocator);
        for (self.peer_ranks, 0..) |*pr, pi| {
            if (pi < sw.peer_swapped_kv.len) {
                if (pr.kv_offload) |*kvo| {
                    kvo.freeSwappedSeq(self.allocator, &sw.peer_swapped_kv[pi]);
                }
            }
            if (pi < sw.peer_snaps.len) {
                sw.peer_snaps[pi].deinit(self.allocator);
            }
        }
        if (sw.peer_swapped_kv.len > 0) self.allocator.free(sw.peer_swapped_kv);
        if (sw.peer_snaps.len > 0) self.allocator.free(sw.peer_snaps);
        if (sw.mrope_pos.len > 0) self.allocator.free(sw.mrope_pos);
        if (sw.vis_emb.len > 0) self.allocator.free(sw.vis_emb);
        if (sw.vis_dst_pos.len > 0) self.allocator.free(sw.vis_dst_pos);
        sw.history.deinit(self.allocator);
        sw.* = .{};
    }

    pub fn jpegAvailable(self: *const Qwen4Engine) bool {
        return if (self.vcn_ctx) |*vc| vc.probe.hasHardwareJpeg() else false;
    }

    pub fn attachVcn(self: *Qwen4Engine, drm_render_minor: u32) !void {
        if (self.vcn_ctx != null) return;
        self.vcn_ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
        self.vcn_pool = try vcn_pool_mod.VcnVisionPool.init(self.device, 0);
    }

    pub fn attachSyntheticVision(
        self: *Qwen4Engine,
        io: std.Io,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        cfg: vision_mod.Qwen4VisionConfig,
        max_patches: u32,
    ) !void {
        if (self.vision) |*v| v.deinit();
        self.vision = try vision_mod.Qwen4Vision.initSynthetic(
            self.allocator,
            io,
            self.device,
            0,
            mem_kind,
            self.q,
            self.sig,
            hsaco_dir,
            cfg,
            max_patches,
        );
    }

    pub fn clearRadixCache(self: *Qwen4Engine) void {
        if (!self.drainStepPipeline()) return;
        self.drainInflightPrefill() catch return;
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_offload.*) |*kvo| kvo.drainAll() catch {};
            if (rk.radix.*) |*rt| {
                if (rk.kv_pager.*) |*kp| {
                    const st: ?*KvOffloadMod.KvOffloadStore = if (rk.kv_offload.*) |*kvo| kvo else null;
                    _ = rt.clearAllWithOffload(kp, st);
                }
            }
        }
        for (self.snaps, 0..) |*ss, si| {
            if (ss.used) {
                ss.snap.deinit(self.allocator);
                for (self.peer_ranks) |*pr| {
                    pr.snaps[si].deinit(self.allocator);
                }
                ss.used = false;
                ss.in_vram = false;
                ss.last_used_seq = 0;
                ss.comp_bytes = 0;
            }
        }
    }

    pub fn deinit(self: *Qwen4Engine) void {
        var gpu_idle = self.drainStepPipeline();
        self.stopMegaWorker();
        self.stopVerifyMegaWorker();
        self.drainInflightPrefill() catch {
            gpu_idle = false;
        };
        self.ple_worker.stopAndJoin();
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            self.device.submitBarrier(rk.q, &.{}, rk.drain_sig) catch {
                gpu_idle = false;
            };
        }
        self.deinitMegaWorkers(gpu_idle);
        if (gpu_idle) {
            for (0..self.tp_world) |r| {
                const rk = self.rankAt(r);
                self.device.waitSignal(rk.q, rk.drain_sig, 5_000_000_000) catch {
                    gpu_idle = false;
                };
            }
        }
        if (self.cpu_tail) |*ct| {
            ct.deinit(self.device);
            self.cpu_tail = null;
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_offload.*) |*kvo| kvo.drainAll() catch {};
        }

        self.clearRadixCache();
        for (self.snaps) |*ss| {
            if (ss.used) {
                ss.snap.deinit(self.allocator);
                ss.used = false;
            }
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.radix.*) |*rt| rt.deinit();
        }
        self.allocator.free(self.snaps);
        for (self.peer_ranks) |*pr| {
            for (pr.snaps) |*ps| ps.deinit(self.allocator);
            self.allocator.free(pr.snaps);
        }

        for (self.waiting.items) |*wr| {
            if (wr.swapped) |*sw| self.freeSwappedState(sw);
            wr.freeVisionHostState(self.allocator);
            self.allocator.free(wr.prompt_tokens);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            for (rk.slots) |*sl| {
                sl.freeVisionHostState(self.allocator);
                sl.history.deinit(self.allocator);
                self.allocator.free(sl.ple_conv_state);
                self.allocator.free(sl.gdn_conv_state);
                self.allocator.free(sl.gdn_rec_state);
                self.allocator.free(sl.qsa_idx_k_ring);
                self.allocator.free(sl.qsa_idx_k_comp);
                if (sl.qsa_rkv_side_slot.len > 0) self.allocator.free(sl.qsa_rkv_side_slot);
            }
            self.allocator.free(rk.slots);
        }
        self.ple_worker.freeGpuAndDestroy(self.device, gpu_idle);
        self.allocator.free(self.host_ngram_rids);
        if (self.host_ngram_f16.len > 0) self.allocator.free(self.host_ngram_f16);
        self.allocator.free(self.host_rids);
        self.allocator.free(self.host_wave_rids);
        self.allocator.free(self.host_pred_rids);
        self.allocator.free(self.host_uniq_eids);
        self.allocator.free(self.host_batch_toks);
        self.allocator.free(self.host_batch_out_toks);
        self.allocator.free(self.batch_tok_offs);
        self.allocator.free(self.batch_sample_idx);
        self.allocator.free(self.batch_ple_slices);
        self.allocator.free(self.batch_items);
        self.allocator.free(self.batch_cands);
        self.allocator.free(self.disk_ple_jobs);
        if (self.host_tp_logits.len > 0) self.allocator.free(self.host_tp_logits);
        if (self.host_logprobs_logits.len > 0) self.allocator.free(self.host_logprobs_logits);
        if (self.disk_ple_reader) |*dr| dr.deinit();
        if (self.owns_tp_group) {
            if (self.tp_group) |*tg| tg.deinit();
            self.tp_group = null;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*kvo| {
                kvo.deinit();
                pr.kv_offload = null;
            }
            if (pr.qsa_kvstream) |*qs| {
                qs.deinit();
                pr.qsa_kvstream = null;
            }
            if (pr.owns_kv_q_copy) {
                if (pr.kv_q_copy) |kc| self.device.destroyQueue(kc);
            }
            if (pr.kv_pager) |*kp| kp.deinit();
            if (gpu_idle) {
                pr.graph_cache.deinit();
                pr.split_graph_cache.deinit(self.allocator);
                if (pr.tp_logits_stage) |b| self.device.freeMem(b);
                if (pr.vram_snap) |*vs| vs.deinit(self.device);
                self.device.freeMem(pr.zero_descs_buf);
                pr.scratch_arena.deinit(self.device);
                pr.state_arena.deinit(self.device);
                pr.w.deinit();
                self.device.freeSignal(pr.dev_idx, pr.drain_sig);
                self.device.freeSignal(pr.dev_idx, pr.sig);
                self.device.destroyQueue(pr.q);
            }
        }
        if (self.peer_ranks.len > 0) self.allocator.free(self.peer_ranks);

        if (self.kv_offload) |*kvo| {
            kvo.deinit();
            self.kv_offload = null;
        }
        if (self.qsa_kvstream) |*qs| {
            qs.deinit();
            self.qsa_kvstream = null;
        }
        if (self.owns_kv_q_copy) {
            if (self.kv_q_copy) |kc| self.device.destroyQueue(kc);
        }
        if (self.kv_pager) |*kp| kp.deinit();
        if (self.qsa_ws) |*ws| {
            ws.deinit(self.allocator, self.device);
            self.qsa_ws = null;
        }
        if (self.spotlight_head) |*sh| {
            sh.deinit();
            self.spotlight_head = null;
        }
        for (self.pending_spotlights.items) |pj| self.freePendingSpotlightJob(pj);
        self.pending_spotlights.deinit(self.allocator);
        for (self.active_spotlights.items) |aj| self.freeActiveSpotlightJob(aj, gpu_idle);
        self.active_spotlights.deinit(self.allocator);
        for (self.spotlight_results.items) |*sr| {
            if (sr.result) |*res| res.deinit(self.allocator);
        }
        self.spotlight_results.deinit(self.allocator);
        if (gpu_idle) {
            if (self.solospec) |*ss| {
                ss.deinit(self.device);
                self.solospec = null;
            }
            if (self.dflash2) |*df| {
                df.deinit(self.device);
                self.dflash2 = null;
            }
            if (self.mtp) |*mt| {
                mt.deinit(self.device);
                self.mtp = null;
            }
            for (&self.pp_verify_pools) |*opt| {
                if (opt.*) |*vp| {
                    vp.deinit(self.allocator, self.device);
                    opt.* = null;
                }
            }
            if (self.vcn_pool) |*vp| vp.deinit(if (self.vcn_ctx) |*vc| vc else null, null);
            if (self.vcn_ctx) |*vc| vc.deinit();
            if (self.vision) |*v| v.deinit();
            self.graph_cache.deinit();
            self.split_graph_cache.deinit(self.allocator);
            if (self.tp_logits_stage) |b| self.device.freeMem(b);
            if (self.moe_hybrid_host_buf) |hb| {
                self.device.freeMem(hb);
                self.moe_hybrid_host_buf = null;
            }
            if (self.vram_snap) |*vs| vs.deinit(self.device);
            for (&self.step_io_bufs) |*ob| {
                if (ob.*) |b| {
                    self.device.freeMem(b);
                    ob.* = null;
                }
            }
            if (self.chunk_sigs_inited) {
                for (0..self.tp_world) |r| {
                    self.device.freeSignal(@intCast(r), self.chunk_sigs[r][0]);
                    self.device.freeSignal(@intCast(r), self.chunk_sigs[r][1]);
                }
                self.chunk_sigs_inited = false;
            }
            self.device.freeMem(self.zero_descs_buf);
            self.scratch_arena.deinit(self.device);
            self.state_arena.deinit(self.device);
            self.w.deinit();
            if (self.mapped_pack) |mp| {
                hix2pack.Hix2PackStream.munmapReadOnly(mp);
                self.mapped_pack = null;
            }
            self.device.freeSignal(0, self.drain_sig);
        } else {
            std.debug.print("[ERROR] Qwen4Engine.deinit: GPU queue failed to drain; retaining VRAM arenas to avoid UAF\n", .{});
        }
        if (self.moe_cold_ws) |*ws| {
            ws.deinit();
            self.moe_cold_ws = null;
        }
        if (self.moe_cpu_pool) |cp| {
            cp.deinit();
            self.moe_cpu_pool = null;
        }
        if (self.steer) |*st| {
            st.deinit(self.device, gpu_idle);
            self.steer = null;
        }
        if (self.prof) |p| {
            if (self.kv_offload) |*kvo| p.mem.disk_spill_bytes = kvo.stats.bytes_disk_write;
            p.printSummaryDebug();
            p.deinit(gpu_idle);
            self.prof = null;
        }
        self.allocator.destroy(self);
    }

    pub fn setEosTokens(self: *Qwen4Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn zeroSlotState(self: *Qwen4Engine, sl: *const types.Qwen4SeqSlot) !void {
        self.stopMegaWorker();
        self.stopVerifyMegaWorker();
        self.freeSequenceAllRanks(sl.slot_idx);
        for (0..self.tp_world) |r| {
            try self.zeroRankSlotState(self.rankAt(r), sl.slot_idx);
        }
    }

    fn zeroRankSlotState(self: *Qwen4Engine, rk: weights.Qwen4RankView, slot_idx: usize) !void {
        const r_sl = &rk.slots[slot_idx];
        const base_idx = r_sl.slot_idx * self.zero_descs_per_slot;
        const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(rk.zero_descs_buf.host_ptr.?));
        var n_descs: usize = 0;
        const groups = [_][]const arena_mod.VramSlice{
            r_sl.ple_conv_state,
            r_sl.gdn_conv_state,
            r_sl.gdn_rec_state,
            r_sl.qsa_idx_k_ring,
            r_sl.qsa_rkv_side_slot,
        };
        for (groups) |arr| {
            for (arr) |s| {
                descs[base_idx + n_descs] = .{
                    .src_va = 0,
                    .dst_va = s.va,
                    .count_u32 = @intCast(s.size / 4),
                    .pad = 0,
                };
                n_descs += 1;
            }
        }
        if (n_descs == 0) return;
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = rk.zero_descs_buf.va + base_idx * @sizeOf(abi.Hix2BatchCopyDesc),
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, types.q_sys);
    }

    pub fn effectiveIndexerBudget(self: *const Qwen4Engine) u32 {
        if (self.cfg.qsa_ws_indexer_budget_override > 0) {
            return @min(self.cfg.qsa_ws_indexer_budget_override, self.w.mc.indexer_budget);
        }
        return self.w.mc.indexer_budget;
    }

    pub fn syncComputeQueue(self: *Qwen4Engine) anyerror!void {
        if (self.step_pipeline.hasInflight()) {
            _ = try self.retireInflightStep();
        }
        try self.drainInflightPrefill();
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
    }

    pub fn forwardBatch(
        self: *Qwen4Engine,
        items: []const types.BatchSeqItem,
        out_tokens: []u32,
    ) !void {
        return forward.forwardBatch(self, items, out_tokens);
    }

    pub fn forwardChunk(
        self: *Qwen4Engine,
        sl: *const types.Qwen4SeqSlot,
        tokens: []const u32,
        pos_start: u32,
        do_sample: bool,
        sampling: api.SamplingParams,
    ) !u32 {
        var out_tok: [1]u32 = .{0};
        const item = [_]types.BatchSeqItem{.{
            .sl = sl,
            .tokens = tokens,
            .pos_start = pos_start,
            .do_sample = do_sample,
            .sampling = sampling,
        }};
        try forward.forwardBatch(self, &item, &out_tok);
        return out_tok[0];
    }

    pub fn enqueue(
        self: *Qwen4Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;

        var vis_emb: []u16 = &.{};
        var vis_dst_pos: []u32 = &.{};
        var mrope_pos: []u32 = &.{};
        var rope_delta: i32 = 0;
        errdefer {
            if (vis_emb.len > 0) self.allocator.free(vis_emb);
            if (vis_dst_pos.len > 0) self.allocator.free(vis_dst_pos);
            if (mrope_pos.len > 0) self.allocator.free(mrope_pos);
        }

        var prompt_copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(prompt_copy);

        if (images.len > 0) {
            const vis = if (self.vision) |*v| v else return error.VisionNotSupportedYet;
            const img_tok_id: u32 = self.w.mc.image_token_id orelse 248_056;
            const H_out: usize = vis.cfg.out_hidden_size;
            if (H_out != self.w.mc.hidden_size) return error.ShapeMismatch;

            const Run = struct { start: usize, len: usize };
            var runs = std.ArrayList(Run).empty;
            defer runs.deinit(self.allocator);
            var ti: usize = 0;
            while (ti < prompt_copy.len) {
                if (prompt_copy[ti] != img_tok_id) {
                    ti += 1;
                    continue;
                }
                var tj = ti;
                while (tj < prompt_copy.len and prompt_copy[tj] == img_tok_id) tj += 1;
                try runs.append(self.allocator, .{ .start = ti, .len = tj - ti });
                ti = tj;
            }

            const ImgMeta = struct {
                grid: @import("../lfm3/image_prep.zig").Size,
                n_tok: usize,
                grid_h_merged: u32,
                grid_w_merged: u32,
            };
            const metas = try self.allocator.alloc(ImgMeta, images.len);
            defer self.allocator.free(metas);
            const grids = try self.allocator.alloc(vision_mod.ImageGrid, images.len);
            defer self.allocator.free(grids);

            var total_vis_tok: usize = 0;
            for (images, 0..) |im, k| {
                const g = try vis.cfg.smartResize(im.width, im.height);
                const gp_h = g.h / vis.cfg.patch_size;
                const gp_w = g.w / vis.cfg.patch_size;
                const gm_h = gp_h / vis.cfg.spatial_merge_size;
                const gm_w = gp_w / vis.cfg.spatial_merge_size;
                const n_tok: usize = @as(usize, gm_h) * gm_w;
                if (n_tok == 0) return error.ImageTokenCountMismatch;
                metas[k] = .{ .grid = g, .n_tok = n_tok, .grid_h_merged = gm_h, .grid_w_merged = gm_w };
                grids[k] = .{ .grid_h_merged = gm_h, .grid_w_merged = gm_w };
                total_vis_tok += n_tok;
            }

            // Synthetic test servers without a tokenizer emit raw prompt bytes without <|content_image|> expansion.
            if (!self.w.is_real_weights and runs.items.len == 0) {
                const expanded = try self.allocator.alloc(u32, total_vis_tok + prompt_copy.len);
                var off: usize = 0;
                for (metas) |mt| {
                    try runs.append(self.allocator, .{ .start = off, .len = mt.n_tok });
                    @memset(expanded[off .. off + mt.n_tok], img_tok_id);
                    off += mt.n_tok;
                }
                @memcpy(expanded[off..], prompt_copy);
                self.allocator.free(prompt_copy);
                prompt_copy = expanded;
            }

            if (runs.items.len != images.len) return error.ImageCountMismatch;
            for (metas, 0..) |mt, k| {
                if (mt.n_tok != runs.items[k].len) return error.ImageTokenCountMismatch;
            }
            if (prompt_copy.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;

            vis_emb = try self.allocator.alloc(u16, total_vis_tok * H_out);
            vis_dst_pos = try self.allocator.alloc(u32, total_vis_tok);

            var mplan = try vision_mod.buildMropePositions(self.allocator, prompt_copy, img_tok_id, grids);
            errdefer mplan.deinit();

            var out_off: usize = 0;
            for (images, 0..) |im, k| {
                const mt = metas[k];
                const slot_id: usize = k & 1;
                if (im.rgb.len > 0) {
                    _ = try vis.encodeImage(.{ .rgb_u8 = im.rgb }, im.width, im.height, mt.grid);
                } else if (im.hw_surface != null) {
                    const rgb_tmp = try im.materializeRgbAlloc(self.allocator);
                    defer self.allocator.free(rgb_tmp);
                    _ = try vis.encodeImage(.{ .rgb_u8 = rgb_tmp }, im.width, im.height, mt.grid);
                } else if (im.jpeg_bytes) |jb| {
                    const pool_opt: ?*vcn_pool_mod.VcnVisionPool = if (self.vcn_pool != null) &(self.vcn_pool.?) else null;
                    const vctx_opt: ?*vcn.VcnContext = if (self.vcn_ctx != null) &(self.vcn_ctx.?) else null;
                    var dec = try vcn_pool_mod.decodeJpegWithCpuFallback(self.allocator, pool_opt, vctx_opt, self.q, slot_id, jb);
                    defer dec.deinit();
                    switch (dec) {
                        .nv12 => |frame| {
                            _ = try vis.encodeImage(.{ .nv12_va = .{
                                .y = frame.y_va,
                                .uv = frame.uv_va,
                                .y_pitch = frame.y_pitch,
                                .uv_pitch = frame.uv_pitch,
                                .is_gray = frame.is_gray,
                            } }, frame.width, frame.height, mt.grid);
                            try pool_opt.?.markSlotGpuBusy(self.q, slot_id);
                            self.total_vcn_decodes += 1;
                        },
                        .rgb => |rgb_img| {
                            _ = try vis.encodeImage(.{ .rgb_u8 = rgb_img.rgb }, rgb_img.width, rgb_img.height, mt.grid);
                        },
                    }
                } else {
                    return error.UnsupportedImageFormat;
                }
                const dst_slice = vis_emb[out_off * H_out ..][0 .. mt.n_tok * H_out];
                try self.device.copyD2H(std.mem.sliceAsBytes(dst_slice), vis.arena.buf, vis.out_slice.offset);
                for (0..mt.n_tok) |vi| {
                    vis_dst_pos[out_off + vi] = @intCast(runs.items[k].start + vi);
                }
                out_off += mt.n_tok;
            }
            mrope_pos = mplan.pos_triples;
            rope_delta = mplan.rope_delta;
            mplan.pos_triples = &.{};
        }

        const req_id = self.next_req_id;
        self.next_req_id += 1;
        const arr_seq = self.next_arrival_seq;
        self.next_arrival_seq += 1;
        try self.waiting.append(self.allocator, .{
            .req_id = req_id,
            .prompt_tokens = prompt_copy,
            .vis_emb = vis_emb,
            .vis_dst_pos = vis_dst_pos,
            .mrope_pos = mrope_pos,
            .rope_delta = rope_delta,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
            .arrival_seq = arr_seq,
            .enqueued_ns = @intCast(@max(@as(i128, 0), util.nowNs())),
        });
        for (images) |*im| im.deinit();
        prof_mod.usdtProbe2("hix2", "req_enqueue", req_id, prompt_copy.len);
        if (self.prof) |p| p.onEnqueue(req_id, prompt_copy.len);
        return req_id;
    }

    fn activeSlotCount(self: *const Qwen4Engine) usize {
        var n: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) n += 1;
        }
        return n;
    }

    pub fn freeSequenceAllRanks(self: *Qwen4Engine, slot_idx: usize) void {
        self.freeSequenceAllRanksEx(slot_idx, false);
    }

    fn retireSequenceAllRanks(self: *Qwen4Engine, slot_idx: usize) void {
        self.freeSequenceAllRanksEx(slot_idx, true);
    }

    fn freeSequenceAllRanksEx(self: *Qwen4Engine, slot_idx: usize, record_prior: bool) void {
        self.slots[slot_idx].freeVisionHostState(self.allocator);
        if (self.solospec) |*ss| ss.resetSlot(slot_idx);
        if (self.dflash2) |*df| {
            if (record_prior) df.retireSlot(slot_idx) else df.resetSlot(slot_idx);
        }
        if (self.mtp) |*mt| {
            if (record_prior) mt.retireSlot(slot_idx) else mt.resetSlot(slot_idx);
        }
        if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(slot_idx));
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| kp.freeSequence(slot_idx);
            if (rk.qsa_kvstream.*) |*qs| qs.onFreeSlot(slot_idx);
        }
    }

    pub fn truncateSequenceAllRanks(self: *Qwen4Engine, slot_idx: usize, pos: usize) void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| kp.truncateSequence(slot_idx, pos);
            if (rk.qsa_kvstream.*) |*qs| {
                if (qs.in_ring_prefill_slot) |s| {
                    if (s == slot_idx and pos < qs.in_ring_prefill_end_pos) {
                        qs.clearInRingPrefill();
                    }
                }
            }
        }
    }

    pub fn ensureRangeAllRanks(self: *Qwen4Engine, slot_idx: usize, pos: usize, len: usize) !void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| try kp.ensureRangeAllLayers(slot_idx, pos, len);
        }
    }

    fn effectiveSnapCap(self: *const Qwen4Engine) usize {
        var cap = self.snaps.len;
        if (self.vram_snap) |*vs| cap = @min(cap, vs.num_slots);
        for (self.peer_ranks) |*pr| {
            if (pr.vram_snap) |*pvs| cap = @min(cap, pvs.num_slots);
        }
        return cap;
    }

    fn effectiveMaxCompBytes(self: *const Qwen4Engine) usize {
        var cap: usize = std.math.maxInt(usize);
        if (self.vram_snap) |*vs| cap = @min(cap, vs.max_comp_bytes);
        for (self.peer_ranks) |*pr| {
            if (pr.vram_snap) |*pvs| cap = @min(cap, pvs.max_comp_bytes);
        }
        return cap;
    }

    fn allRanksHaveVramSnap(self: *const Qwen4Engine) bool {
        if (self.vram_snap == null) return false;
        for (self.peer_ranks) |*pr| {
            if (pr.vram_snap == null) return false;
        }
        return true;
    }

    fn freeSnapSlot(self: *Qwen4Engine, ss_idx: u32) void {
        const idx: usize = @intCast(ss_idx);
        if (idx >= self.snaps.len) return;
        if (self.snaps[idx].used) {
            self.snaps[idx].snap.deinit(self.allocator);
            for (self.peer_ranks) |*pr| {
                pr.snaps[idx].deinit(self.allocator);
            }
            self.snaps[idx].used = false;
            self.snaps[idx].in_vram = false;
            self.snaps[idx].last_used_seq = 0;
            self.snaps[idx].comp_bytes = 0;
        }
    }

    fn allocOrRecycleSnapSlot(self: *Qwen4Engine) ?u32 {
        const cap = self.effectiveSnapCap();
        for (self.snaps[0..cap], 0..) |*ss, i| {
            if (!ss.used) return @intCast(i);
        }
        var lru_idx: usize = 0;
        var min_seq: u64 = std.math.maxInt(u64);
        for (self.snaps[0..cap], 0..) |*ss, i| {
            if (ss.used and ss.last_used_seq < min_seq) {
                min_seq = ss.last_used_seq;
                lru_idx = i;
            }
        }
        if (min_seq == std.math.maxInt(u64)) return null;
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.radix.*) |*rt| rt.detachSnapshotSlot(@intCast(lru_idx));
        }
        self.freeSnapSlot(@intCast(lru_idx));
        return @intCast(lru_idx);
    }

    pub fn evictRadixLru(self: *Qwen4Engine, min_blocks_needed: usize) usize {
        if (min_blocks_needed == 0) return 0;
        const rt0 = if (self.radix) |*r| r else return 0;
        const kp0 = if (self.kv_pager) |*k| k else return 0;
        var demoted: usize = 0;
        if (self.kv_offload) |*kvo| {
            demoted = rt0.demoteLruToOffload(kp0, kvo, min_blocks_needed) catch 0;
            if (demoted > 0) self.total_kv_offload_demotions += demoted;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*kvo_r| {
                if (pr.radix) |*rt_r| {
                    if (pr.kv_pager) |*kp_r| {
                        _ = rt_r.demoteLruToOffload(kp_r, kvo_r, min_blocks_needed) catch 0;
                    }
                }
            }
        }
        const rem_needed = min_blocks_needed -| demoted;
        if (rem_needed == 0) return demoted;

        var rel_snaps = std.ArrayList(u32).empty;
        defer rel_snaps.deinit(self.allocator);
        const st_opt0: ?*KvOffloadMod.KvOffloadStore = if (self.kv_offload) |*kvo| kvo else null;
        const target_free = kp0.freeBlocksRemaining(0) + rem_needed;
        var freed_blocks = rt0.evictLruWithSnapsEx(kp0, st_opt0, rem_needed, &rel_snaps, self.allocator, false);
        while (kp0.freeBlocksRemaining(0) < target_free) {
            const extra = rt0.evictLruWithSnapsEx(kp0, st_opt0, 1, &rel_snaps, self.allocator, true);
            if (extra == 0) break;
            freed_blocks += extra;
        }
        if (freed_blocks > 0) {
            for (self.peer_ranks) |*pr| {
                if (pr.radix) |*rt_r| {
                    if (pr.kv_pager) |*kp_r| {
                        const st_r: ?*KvOffloadMod.KvOffloadStore = if (pr.kv_offload) |*kvo_r| kvo_r else null;
                        var peer_snaps = std.ArrayList(u32).empty;
                        defer peer_snaps.deinit(self.allocator);
                        const t_free_r = kp_r.freeBlocksRemaining(0) + rem_needed;
                        _ = rt_r.evictLruWithSnapsEx(kp_r, st_r, rem_needed, &peer_snaps, self.allocator, false);
                        while (kp_r.freeBlocksRemaining(0) < t_free_r) {
                            const ex_r = rt_r.evictLruWithSnapsEx(kp_r, st_r, 1, &peer_snaps, self.allocator, true);
                            if (ex_r == 0) break;
                        }
                    }
                }
            }
            for (rel_snaps.items) |ss_idx| self.freeSnapSlot(ss_idx);
            self.total_radix_evictions += freed_blocks;
        }
        return demoted + freed_blocks;
    }

    fn preemptSlot(self: *Qwen4Engine, slot_idx: usize) !void {
        var sl = &self.slots[slot_idx];
        if (!sl.in_use) return;

        const num_blocks: usize = if (sl.processed_pos > 0)
            (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE
        else
            0;

        var can_live_swap = (self.kv_offload != null and self.kv_pager != null and self.radix != null and sl.processed_pos > 0 and num_blocks > 0);
        if (can_live_swap) {
            for (0..self.tp_world) |r| {
                const rk = self.rankAt(r);
                if (rk.kv_offload.* == null or rk.kv_pager.* == null or rk.radix.* == null) {
                    can_live_swap = false;
                    break;
                }
                const kvo = &(rk.kv_offload.*.?);
                kvo.pollCompletions();
                if (kvo.freeRamSlots() + kvo.freeDiskSlots() < num_blocks) {
                    can_live_swap = false;
                    break;
                }
            }
        }

        if (can_live_swap) {
            try self.syncComputeQueue();
            const kp = &(self.kv_pager.?);
            const rt = &(self.radix.?);
            const kvo = &(self.kv_offload.?);

            var snap = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                self.allocator,
                self.device,
                &self.w.mc,
                &self.state_arena,
                sl,
                sl.processed_pos,
            );
            errdefer snap.deinit(self.allocator);

            var swapped_kv = try kvo.offloadSeqToRam(self.allocator, kp, rt.trackedLayers(), sl.slot_idx, num_blocks);
            errdefer kvo.freeSwappedSeq(self.allocator, &swapped_kv);

            var peer_swapped: []KvOffloadMod.SwappedSeq = &.{};
            var peer_snaps: []weights.Qwen4PrefixSnapshot = &.{};
            var peer_snaps_n: usize = 0;
            var peer_kv_n: usize = 0;
            if (self.peer_ranks.len > 0) {
                peer_snaps = try self.allocator.alloc(weights.Qwen4PrefixSnapshot, self.peer_ranks.len);
                errdefer {
                    for (peer_snaps[0..peer_snaps_n]) |*ps| ps.deinit(self.allocator);
                    self.allocator.free(peer_snaps);
                }
                peer_swapped = try self.allocator.alloc(KvOffloadMod.SwappedSeq, self.peer_ranks.len);
                errdefer {
                    for (peer_swapped[0..peer_kv_n], 0..) |*psk, pi| {
                        self.peer_ranks[pi].kv_offload.?.freeSwappedSeq(self.allocator, psk);
                    }
                    self.allocator.free(peer_swapped);
                }
                for (self.peer_ranks, 0..) |*pr, pi| {
                    peer_snaps[pi] = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                        self.allocator,
                        self.device,
                        &pr.w.mc,
                        &pr.state_arena,
                        &pr.slots[sl.slot_idx],
                        sl.processed_pos,
                    );
                    peer_snaps_n = pi + 1;
                    peer_swapped[pi] = try pr.kv_offload.?.offloadSeqToRam(
                        self.allocator,
                        &(pr.kv_pager.?),
                        pr.radix.?.trackedLayers(),
                        sl.slot_idx,
                        num_blocks,
                    );
                    peer_kv_n = pi + 1;
                }
            }

            const empty_prompt = try self.allocator.alloc(u32, 0);
            errdefer self.allocator.free(empty_prompt);

            var sw = weights.Qwen4SwappedState{
                .num_blocks = num_blocks,
                .prompt_len = sl.prompt_len,
                .processed_pos = sl.processed_pos,
                .generated_count = sl.generated_count,
                .cached_prefix_len = sl.cached_prefix_len,
                .cached_prompt_tokens = sl.cached_prompt_tokens,
                .rope_delta = sl.rope_delta,
                .mrope_pos = sl.mrope_pos,
                .vis_emb = sl.vis_emb,
                .vis_dst_pos = sl.vis_dst_pos,
                .history = sl.history,
                .swapped_kv = swapped_kv,
                .snap = snap,
                .peer_swapped_kv = peer_swapped,
                .peer_snaps = peer_snaps,
            };
            sl.history = .empty;
            sl.mrope_pos = &.{};
            sl.vis_emb = &.{};
            sl.vis_dst_pos = &.{};
            sl.rope_delta = 0;
            errdefer {
                sl.history = sw.history;
                sl.mrope_pos = sw.mrope_pos;
                sl.vis_emb = sw.vis_emb;
                sl.vis_dst_pos = sw.vis_dst_pos;
                sl.rope_delta = sw.rope_delta;
                sw.history = .empty;
                sw.mrope_pos = &.{};
                sw.vis_emb = &.{};
                sw.vis_dst_pos = &.{};
                sw.rope_delta = 0;
            }

            try self.waiting.insert(self.allocator, 0, .{
                .req_id = sl.req_id,
                .prompt_tokens = empty_prompt,
                .sampling = sl.sampling,
                .eos_token_id = sl.eos_token_id,
                .arrival_seq = sl.arrival_seq,
                .enqueued_ns = sl.enqueued_ns,
                .swapped = sw,
            });
            if (self.prof) |p| p.onPreempt(sl.req_id);
            sl.in_use = false;
            sl.req_id = 0;
            sl.prompt_len = 0;
            sl.processed_pos = 0;
            sl.generated_count = 0;
            sl.cached_prefix_len = 0;
            self.total_preemptions += 1;
            self.total_seq_swaps_out += 1;
            return;
        }

        const combined = try self.allocator.dupe(u32, sl.history.items);
        errdefer self.allocator.free(combined);

        var next_samp = sl.sampling;
        if (sl.generated_count < next_samp.max_tokens) {
            next_samp.max_tokens -= sl.generated_count;
        } else {
            next_samp.max_tokens = 1;
        }

        try self.waiting.insert(self.allocator, 0, .{
            .req_id = sl.req_id,
            .prompt_tokens = combined,
            .vis_emb = sl.vis_emb,
            .vis_dst_pos = sl.vis_dst_pos,
            .mrope_pos = sl.mrope_pos,
            .rope_delta = sl.rope_delta,
            .sampling = next_samp,
            .eos_token_id = sl.eos_token_id,
            .preserved_cached_prompt_tokens = sl.cached_prompt_tokens,
            .arrival_seq = sl.arrival_seq,
            .enqueued_ns = sl.enqueued_ns,
        });
        sl.vis_emb = &.{};
        sl.vis_dst_pos = &.{};
        sl.mrope_pos = &.{};
        sl.rope_delta = 0;
        self.freeSequenceAllRanks(sl.slot_idx);
        sl.history.clearRetainingCapacity();
        if (self.prof) |p| p.onPreempt(sl.req_id);
        sl.in_use = false;
        sl.req_id = 0;
        sl.prompt_len = 0;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        sl.cached_prefix_len = 0;
        sl.cached_prompt_tokens = 0;
        self.total_preemptions += 1;
    }

    pub fn ensureKvBudgetForSlot(self: *Qwen4Engine, min_free_blocks: usize, exclude_slot: ?usize) !bool {
        return self.ensureKvBudgetExcludingPrefix(min_free_blocks, exclude_slot, &.{});
    }

    pub fn ensureKvBudgetExcludingPrefix(
        self: *Qwen4Engine,
        min_free_blocks: usize,
        exclude_slot: ?usize,
        protected_cands: []const types.StepCandidate,
    ) !bool {
        const kp = if (self.kv_pager) |*k| k else return true;
        if (min_free_blocks == 0) return true;
        var free_now = kp.freeBlocksRemaining(0);
        if (free_now >= min_free_blocks) return true;

        _ = self.evictRadixLru(min_free_blocks - free_now);
        free_now = kp.freeBlocksRemaining(0);
        if (free_now >= min_free_blocks) return true;

        while (free_now < min_free_blocks) {
            var victim: ?usize = null;
            var i: usize = self.slots.len;
            while (i > 0) {
                i -= 1;
                if (exclude_slot != null and exclude_slot.? == i) continue;
                var is_protected = false;
                for (protected_cands) |pc| {
                    if (pc.slot_idx == i) {
                        is_protected = true;
                        break;
                    }
                }
                if (is_protected) continue;
                if (self.step_pipeline.isSlotPinned(i)) continue;
                const sl = &self.slots[i];
                if (!sl.in_use) continue;
                if (sl.processed_pos >= sl.prompt_len) {
                    victim = i;
                    break;
                }
                if (victim == null) victim = i;
            }
            const v_idx = victim orelse return false;
            try self.drainInflightPrefill();
            try self.preemptSlot(v_idx);
            _ = self.evictRadixLru(min_free_blocks -| kp.freeBlocksRemaining(0));
            free_now = kp.freeBlocksRemaining(0);
        }
        return true;
    }

    fn nextPrefillCheckpoint(self: *const Qwen4Engine, sl: *const types.Qwen4SeqSlot, is_mixed: bool) ?usize {
        if (sl.vis_emb.len > 0 or sl.mrope_pos.len > 0 or sl.rope_delta != 0) return null;
        if (sl.prompt_len <= RadixMod.BLOCK_SIZE) return null;
        const end_boundary = ((sl.prompt_len - 1) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
        if (sl.processed_pos >= end_boundary) return null;

        const t256: usize = if (sl.prompt_len > 256) ((sl.prompt_len - 256) / 256) * 256 else 0;
        const stride: usize = @max(@as(usize, 2048), 4 * @as(usize, self.cfg.max_chunk));
        var best: usize = end_boundary;
        const next_stride = ((sl.processed_pos / stride) + 1) * stride;
        if (next_stride > sl.processed_pos and next_stride < best and (t256 == 0 or next_stride < t256)) {
            if (!is_mixed or (next_stride - sl.processed_pos) > 32) {
                best = next_stride;
            }
        }
        if (t256 > sl.processed_pos and t256 < best) best = t256;
        return best;
    }

    fn shouldCapturePrefillCheckpoint(self: *const Qwen4Engine, sl: *const types.Qwen4SeqSlot, is_last: bool) bool {
        if (!self.allRanksHaveVramSnap()) return false;
        if (sl.vis_emb.len > 0 or sl.mrope_pos.len > 0 or sl.rope_delta != 0) return false;
        if (sl.processed_pos <= sl.cached_prefix_len) return false;
        if (sl.processed_pos % RadixMod.BLOCK_SIZE != 0) return false;
        if (weights.Qwen4PrefixSnapshot.compBytesForPrefix(&self.w.mc, sl.processed_pos) > self.effectiveMaxCompBytes()) return false;
        if (is_last) return true;
        if (sl.prompt_len > RadixMod.BLOCK_SIZE) {
            const end_boundary = ((sl.prompt_len - 1) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
            if (sl.processed_pos == end_boundary) return true;
        }
        const stride: usize = @max(@as(usize, 2048), 4 * @as(usize, self.cfg.max_chunk));
        if (sl.processed_pos % stride == 0) return true;
        if (sl.prompt_len > 256 and sl.processed_pos == ((sl.prompt_len - 256) / 256) * 256) return true;
        return false;
    }

    pub fn effectiveSteerCacheSalt(self: *const Qwen4Engine, req_alpha: ?f32) u128 {
        const st = if (self.steer) |*s| s else return 0;
        return st.cacheSalt(req_alpha, null);
    }

    fn steerSaltMatchesSnap(self: *const Qwen4Engine, snap_slot_opt: ?u32, salt: u128) bool {
        const ss = snap_slot_opt orelse return false;
        if (ss >= self.snaps.len or !self.snaps[ss].used) return false;
        if (self.steer == null) return true;
        return self.snaps[ss].steer_cache_salt == salt;
    }

    pub fn captureRadixPrefix(self: *Qwen4Engine, sl: *types.Qwen4SeqSlot) anyerror!void {
        if (sl.vis_emb.len > 0 or sl.mrope_pos.len > 0 or sl.rope_delta != 0) return;
        const steer_salt = self.effectiveSteerCacheSalt(sl.sampling.steer_alpha);
        if (sl.processed_pos <= sl.cached_prefix_len) return;
        if (sl.processed_pos % RadixMod.BLOCK_SIZE != 0) return;
        if (sl.history.items.len < sl.processed_pos) return;
        const rt = if (self.radix) |*r| r else return;
        const kp = if (self.kv_pager) |*k| k else return;
        if (self.solospec) |*ss| try ss.syncSlotBankToLive(self, sl.slot_idx);
        if (self.dflash2) |*df| try df.syncSlotBankToLive(self, sl.slot_idx);

        const prefix_toks = sl.history.items[0..sl.processed_pos];
        const existing = rt.matchPrefixSalted(prefix_toks, steer_salt);
        if (existing.matched_tokens == sl.processed_pos and existing.snapshot_tokens == sl.processed_pos) {
            if (existing.snapshot_slot) |old_ss| {
                self.snap_lru_clock += 1;
                if (old_ss < self.snaps.len and self.snaps[old_ss].used) {
                    self.snaps[old_ss].last_used_seq = self.snap_lru_clock;
                }
                sl.cached_prefix_len = sl.processed_pos;
                return;
            }
        }

        const ss = self.allocOrRecycleSnapSlot() orelse return;
        self.stopMegaWorker();
        self.stopVerifyMegaWorker();
        if (self.mtp) |*mt| try mt.syncSlotBankToLive(self, sl.slot_idx);
        const comp_bytes = weights.Qwen4PrefixSnapshot.compBytesForPrefix(&self.w.mc, sl.processed_pos);
        const use_vram = self.allRanksHaveVramSnap() and comp_bytes <= self.effectiveMaxCompBytes();
        if (!use_vram) {
            try self.syncComputeQueue();
        }
        if (use_vram) {
            try self.vram_snap.?.submitSlotCopyAsync(self.device, self.q, self.k.batch_copy_u32, ss, sl, comp_bytes, true);
        } else {
            self.snaps[ss].snap = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                self.allocator,
                self.device,
                &self.w.mc,
                &self.state_arena,
                sl,
                sl.processed_pos,
            );
        }
        self.snaps[ss].used = true;
        self.snaps[ss].in_vram = use_vram;
        self.snaps[ss].comp_bytes = comp_bytes;
        self.snaps[ss].steer_cache_salt = steer_salt;
        self.snap_lru_clock += 1;
        self.snaps[ss].last_used_seq = self.snap_lru_clock;
        errdefer self.freeSnapSlot(ss);

        for (self.peer_ranks) |*pr| {
            if (use_vram) {
                try pr.vram_snap.?.submitSlotCopyAsync(self.device, pr.q, pr.k.batch_copy_u32, ss, &pr.slots[sl.slot_idx], comp_bytes, true);
            } else {
                pr.snaps[ss] = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                    self.allocator,
                    self.device,
                    &pr.w.mc,
                    &pr.state_arena,
                    &pr.slots[sl.slot_idx],
                    sl.processed_pos,
                );
            }
            _ = try pr.radix.?.insertFromSeqSalted(&(pr.kv_pager.?), sl.slot_idx, prefix_toks, ss, steer_salt);
        }

        _ = try rt.insertFromSeqSalted(kp, sl.slot_idx, prefix_toks, ss, steer_salt);
        sl.cached_prefix_len = sl.processed_pos;
    }

    fn finalizeCancelledSlot(self: *Qwen4Engine, sl: *types.Qwen4SeqSlot) void {
        const req_id = sl.req_id;
        self.deltas.append(self.allocator, .{
            .req_id = req_id,
            .token_id = 0,
            .finished = true,
            .finish_reason = "cancelled",
            .prompt_tokens = sl.prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        }) catch {};
        self.retireSequenceAllRanks(sl.slot_idx);
        sl.in_use = false;
        sl.pending_cancel = false;
        sl.prompt_len = 0;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        sl.cached_prefix_len = 0;
        sl.cached_prompt_tokens = 0;
        self.total_requests_cancelled += 1;
        prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
        if (self.prof) |p| p.onCancel(req_id);
    }

    pub fn cancelRequest(self: *Qwen4Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |*wr, i| {
            if (wr.req_id == req_id) {
                if (wr.swapped) |*sw| self.freeSwappedState(sw);
                wr.freeVisionHostState(self.allocator);
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and !sl.is_spotlight and sl.req_id == req_id) {
                if (self.step_pipeline.requestDeferredCancel(sl.slot_idx, req_id)) {
                    sl.pending_cancel = true;
                    return true;
                }
                self.drainInflightPrefill() catch {};
                self.finalizeCancelledSlot(sl);
                return true;
            }
        }
        return false;
    }

    const WaitingPick = struct {
        index: usize,
        need_blocks: usize,
    };

    fn selectWaitingCandidate(self: *Qwen4Engine, free_budget: ?usize) ?WaitingPick {
        if (self.waiting.items.len == 0) return null;
        const now_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs()));
        var best: ?wait_queue.WaitCandidate = null;
        for (self.waiting.items, 0..) |*wr, i| {
            var hit_toks: usize = 0;
            var restore_toks: usize = 0;
            var prompt_len: usize = wr.prompt_tokens.len;
            var need_blks: usize = 0;
            if (wr.swapped) |*sw| {
                prompt_len = sw.prompt_len;
                hit_toks = sw.processed_pos;
                restore_toks = sw.num_blocks * RadixMod.BLOCK_SIZE;
                need_blks = sw.num_blocks + 1;
            } else {
                var reusable_blks: usize = 0;
                if (wr.vis_emb.len == 0 and wr.mrope_pos.len == 0 and wr.prompt_tokens.len > 1) {
                    if (self.radix) |*rt| {
                        const wr_salt = self.effectiveSteerCacheSalt(wr.sampling.steer_alpha);
                        const probe = rt.matchPrefixSalted(wr.prompt_tokens[0 .. wr.prompt_tokens.len - 1], wr_salt);
                        if (self.steerSaltMatchesSnap(probe.snapshot_slot, wr_salt)) {
                            hit_toks = probe.snapshot_tokens;
                            reusable_blks = probe.vram_snapshot_blocks;
                            const total_blks = probe.snapshot_tokens / RadixMod.BLOCK_SIZE;
                            const promo_blks = total_blks -| probe.vram_snapshot_blocks;
                            restore_toks = promo_blks * RadixMod.BLOCK_SIZE;
                        }
                    }
                }
                const full_blks = (wr.prompt_tokens.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                need_blks = @max(@as(usize, 1), full_blks -| reusable_blks);
            }
            if (free_budget) |fb| {
                if (need_blks > fb) continue;
            }
            const cand = wait_queue.WaitCandidate{
                .index = i,
                .arrival_seq = wr.arrival_seq,
                .enqueued_ns = wr.enqueued_ns,
                .is_preempted = (wr.swapped != null or wr.preserved_cached_prompt_tokens != null),
                .prompt_len = prompt_len,
                .prefix_hit_tokens = hit_toks,
                .restore_tokens = restore_toks,
                .need_blocks = need_blks,
            };
            if (best == null or wait_queue.isAhead(cand, best.?, now_ns, wait_queue.DEFAULT_MAX_WAIT_NS)) {
                best = cand;
            }
        }
        const chosen = best orelse return null;
        return .{ .index = chosen.index, .need_blocks = chosen.need_blocks };
    }

    pub const MAX_AGGREGATE_SPOTLIGHT_PINNED_BYTES: usize = 512 * 1024 * 1024;

    pub fn canAdmitSpotlightPinnedBytes(
        active_count: usize,
        active_bytes: usize,
        req_bytes: usize,
        budget_bytes: usize,
    ) bool {
        return active_count == 0 or (active_bytes +| req_bytes <= budget_bytes);
    }

    pub const AdmissionPick = enum { chat, spotlight };

    pub fn pickNextAdmission(
        waiting_len: usize,
        pending_spotlight_len: usize,
        prefer_spotlight_admit: bool,
    ) ?AdmissionPick {
        if (waiting_len == 0 and pending_spotlight_len == 0) return null;
        if (waiting_len == 0) return .spotlight;
        if (pending_spotlight_len == 0) return .chat;
        return if (prefer_spotlight_admit) .spotlight else .chat;
    }

    fn hasFreeUnpinnedSlot(self: *const Qwen4Engine) bool {
        for (self.slots) |*sl| {
            if (!sl.in_use and !self.step_pipeline.isSlotPinned(sl.slot_idx)) return true;
        }
        return false;
    }

    fn admitQueuedFairly(self: *Qwen4Engine) !void {
        if (self.step_pipeline.inflight) |inf| {
            if (inf.mode == .megakernel) return;
        }
        while (self.hasFreeUnpinnedSlot()) {
            const pick = pickNextAdmission(
                self.waiting.items.len,
                self.pending_spotlights.items.len,
                self.prefer_spotlight_admit,
            ) orelse break;
            switch (pick) {
                .spotlight => {
                    const had_waiting = self.waiting.items.len > 0;
                    const admitted = try self.admitOneSpotlight();
                    if (!admitted) {
                        if (had_waiting and try self.admitOneWaiting()) continue;
                        break;
                    }
                    if (had_waiting) self.prefer_spotlight_admit = false;
                },
                .chat => {
                    const had_sp = self.pending_spotlights.items.len > 0;
                    const admitted = try self.admitOneWaiting();
                    if (had_sp) self.prefer_spotlight_admit = true;
                    if (!admitted) {
                        if (had_sp and try self.admitOneSpotlight()) {
                            self.prefer_spotlight_admit = false;
                            continue;
                        }
                        break;
                    }
                },
            }
        }
    }

    fn admitOneWaiting(self: *Qwen4Engine) !bool {
        if (self.step_pipeline.inflight) |inf| {
            if (inf.mode == .megakernel) return false;
        }
        if (self.waiting.items.len == 0) return false;
        {
            var free_slot: ?*types.Qwen4SeqSlot = null;
            for (self.slots) |*sl| {
                if (!sl.in_use and !self.step_pipeline.isSlotPinned(sl.slot_idx)) {
                    free_slot = sl;
                    break;
                }
            }
            const sl = free_slot orelse return false;

            var pick = self.selectWaitingCandidate(null) orelse return false;
            if (self.kv_pager) |*kp| {
                var free_now = kp.freeBlocksRemaining(0);
                if (free_now < pick.need_blocks) {
                    _ = self.evictRadixLru(pick.need_blocks - free_now);
                    free_now = kp.freeBlocksRemaining(0);
                }
                if (free_now < pick.need_blocks and self.activeSlotCount() > 0) {
                    pick = self.selectWaitingCandidate(free_now) orelse return false;
                }
            }
            const pick_idx = pick.index;

            var wr = self.waiting.orderedRemove(pick_idx);
            defer self.allocator.free(wr.prompt_tokens);
            errdefer wr.freeVisionHostState(self.allocator);
            self.stopMegaWorker();

            if (wr.swapped) |*sw| {
                errdefer self.freeSwappedState(sw);
                if (self.kv_offload != null and self.kv_pager != null and self.radix != null) {
                    const kvo = &(self.kv_offload.?);
                    const kp = &(self.kv_pager.?);
                    const rt = &(self.radix.?);
                    try kvo.restoreSeqFromRam(self.allocator, kp, rt.trackedLayers(), self.q, sl.slot_idx, &sw.swapped_kv);
                    for (self.peer_ranks, 0..) |*pr, pi| {
                        try pr.kv_offload.?.restoreSeqFromRam(
                            self.allocator,
                            &(pr.kv_pager.?),
                            pr.radix.?.trackedLayers(),
                            pr.q,
                            sl.slot_idx,
                            &sw.peer_swapped_kv[pi],
                        );
                    }
                }
                try sw.snap.restoreToArenaSlot(self.device, &self.state_arena, sl);
                sw.snap.deinit(self.allocator);
                for (self.peer_ranks, 0..) |*pr, pi| {
                    if (pi < sw.peer_snaps.len) {
                        try sw.peer_snaps[pi].restoreToArenaSlot(self.device, &pr.state_arena, &pr.slots[sl.slot_idx]);
                        sw.peer_snaps[pi].deinit(self.allocator);
                    }
                }
                if (sw.peer_swapped_kv.len > 0) {
                    self.allocator.free(sw.peer_swapped_kv);
                    sw.peer_swapped_kv = &.{};
                }
                if (sw.peer_snaps.len > 0) {
                    self.allocator.free(sw.peer_snaps);
                    sw.peer_snaps = &.{};
                }

                sl.history.deinit(self.allocator);
                sl.history = sw.history;
                sw.history = .empty;
                sl.mrope_pos = sw.mrope_pos;
                sl.vis_emb = sw.vis_emb;
                sl.vis_dst_pos = sw.vis_dst_pos;
                sl.rope_delta = sw.rope_delta;
                sw.mrope_pos = &.{};
                sw.vis_emb = &.{};
                sw.vis_dst_pos = &.{};
                sw.rope_delta = 0;
                sl.in_use = true;
                sl.pending_cancel = false;
                sl.req_id = wr.req_id;
                sl.arrival_seq = wr.arrival_seq;
                sl.enqueued_ns = wr.enqueued_ns;
                sl.sampling = wr.sampling;
                sl.eos_token_id = wr.eos_token_id;
                sl.prompt_len = sw.prompt_len;
                sl.processed_pos = sw.processed_pos;
                sl.generated_count = sw.generated_count;
                sl.cached_prefix_len = sw.cached_prefix_len;
                sl.cached_prompt_tokens = sw.cached_prompt_tokens;
                self.total_seq_swaps_in += 1;
                return true;
            }

            var start_pos: usize = 0;
            if (wr.vis_emb.len == 0 and wr.mrope_pos.len == 0) {
                if (self.radix) |*rt| {
                    if (self.kv_pager) |*kp| {
                        if (wr.prompt_tokens.len > 1) {
                            const probe_len = wr.prompt_tokens.len - 1;
                            const wr_salt = self.effectiveSteerCacheSalt(wr.sampling.steer_alpha);
                            const probe = rt.matchPrefixSalted(wr.prompt_tokens[0..probe_len], wr_salt);
                            if (self.steerSaltMatchesSnap(probe.snapshot_slot, wr_salt) and probe.snapshot_tokens > 0 and probe.snapshot_tokens <= probe_len) {
                                const max_blks = probe.snapshot_tokens / RadixMod.BLOCK_SIZE;
                                const promo_blks = max_blks -| probe.vram_snapshot_blocks;
                                const m_res = if (self.kv_offload) |*kvo| blk: {
                                    if (promo_blks > kp.freeBlocksRemaining(0)) {
                                        _ = try self.ensureKvBudgetForSlot(promo_blks, sl.slot_idx);
                                    }
                                    const prom_before = kvo.stats.promotions_h2d;
                                    const res = try rt.bindPrefixWithOffloadSalted(kp, kvo, self.q, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], max_blks, wr_salt);
                                    self.total_kv_offload_promotions += kvo.stats.promotions_h2d - prom_before;
                                    break :blk res;
                                } else try rt.bindPrefixToSeqSalted(kp, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], wr_salt);

                                for (self.peer_ranks) |*pr| {
                                    const m_r = if (pr.kv_offload) |*kvo_r|
                                        try pr.radix.?.bindPrefixWithOffloadSalted(&(pr.kv_pager.?), kvo_r, pr.q, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], max_blks, wr_salt)
                                    else
                                        try pr.radix.?.bindPrefixToSeqSalted(&(pr.kv_pager.?), sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], wr_salt);
                                    std.debug.assert(m_r.matched_tokens == m_res.matched_tokens and m_r.snapshot_slot == m_res.snapshot_slot);
                                }

                                if (m_res.snapshot_slot) |ss| {
                                    if (m_res.snapshot_tokens > 0 and m_res.snapshot_tokens <= probe_len and ss < self.snaps.len and self.snaps[ss].used) {
                                        if (self.snaps[ss].in_vram and self.allRanksHaveVramSnap()) {
                                            try self.vram_snap.?.submitSlotCopyAsync(self.device, self.q, self.k.batch_copy_u32, ss, sl, self.snaps[ss].comp_bytes, false);
                                        } else {
                                            try self.syncComputeQueue();
                                            try self.snaps[ss].snap.restoreToArenaSlot(self.device, &self.state_arena, sl);
                                        }
                                        for (self.peer_ranks) |*pr| {
                                            if (self.snaps[ss].in_vram and self.allRanksHaveVramSnap()) {
                                                try pr.vram_snap.?.submitSlotCopyAsync(self.device, pr.q, pr.k.batch_copy_u32, ss, &pr.slots[sl.slot_idx], self.snaps[ss].comp_bytes, false);
                                            } else {
                                                try pr.snaps[ss].restoreToArenaSlot(self.device, &pr.state_arena, &pr.slots[sl.slot_idx]);
                                            }
                                        }
                                        self.snap_lru_clock += 1;
                                        self.snaps[ss].last_used_seq = self.snap_lru_clock;
                                        if (m_res.matched_tokens > m_res.snapshot_tokens) {
                                            self.truncateSequenceAllRanks(sl.slot_idx, m_res.snapshot_tokens);
                                        }
                                        start_pos = m_res.snapshot_tokens;
                                        self.total_radix_hits += 1;
                                        self.total_prefill_tokens_saved += start_pos;
                                    } else if (m_res.matched_tokens > 0) {
                                        self.freeSequenceAllRanks(sl.slot_idx);
                                    }
                                } else if (m_res.matched_tokens > 0) {
                                    self.freeSequenceAllRanks(sl.slot_idx);
                                }
                            }
                        }
                    }
                }
            }
            if (start_pos == 0) try self.zeroSlotState(sl);

            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.in_use = true;
            sl.pending_cancel = false;
            sl.req_id = wr.req_id;
            sl.arrival_seq = wr.arrival_seq;
            sl.enqueued_ns = wr.enqueued_ns;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = start_pos;
            sl.generated_count = 0;
            sl.cached_prefix_len = start_pos;
            sl.cached_prompt_tokens = wr.preserved_cached_prompt_tokens orelse start_pos;
            sl.vis_emb = wr.vis_emb;
            sl.vis_dst_pos = wr.vis_dst_pos;
            sl.mrope_pos = wr.mrope_pos;
            sl.rope_delta = wr.rope_delta;
            wr.vis_emb = &.{};
            wr.vis_dst_pos = &.{};
            wr.mrope_pos = &.{};
            wr.rope_delta = 0;
            prof_mod.usdtProbe2("hix2", "req_admit", sl.req_id, sl.cached_prompt_tokens);
            if (self.prof) |p| p.onAdmit(sl.req_id, sl.cached_prompt_tokens);
            return true;
        }
    }

    fn monotonicNsNow() i128 {
        return @intCast(util.nowNs());
    }

    fn buildInflightStepMeta(
        self: *const Qwen4Engine,
        cands: []const types.StepCandidate,
        n_decode: usize,
        strict_bg_dec: usize,
        pf_toks_this_step: usize,
        had_inflight_prefill: bool,
        need_mtp_sync: bool,
        need_df2_prefill_sync: bool,
        ts_submit_ns: i128,
        sub: forward.BatchSubmitOut,
    ) step_pipeline_mod.InflightStep {
        std.debug.assert(cands.len <= step_pipeline_mod.MAX_PIPELINE_CANDS);
        var inf = step_pipeline_mod.InflightStep{
            .mode = sub.mode,
            .io_slot = sub.io_slot,
            .ple_async_active = sub.ple_async_active,
            .n_cands = cands.len,
            .n_sample = 0,
            .any_stochastic = sub.any_stochastic,
            .all_logits_staged = sub.all_logits_staged,
            .n_decode = n_decode,
            .strict_bg_dec = strict_bg_dec,
            .pf_toks_this_step = pf_toks_this_step,
            .had_inflight_prefill = had_inflight_prefill,
            .need_mtp_sync = need_mtp_sync,
            .need_df2_prefill_sync = need_df2_prefill_sync,
            .graph_replayed = sub.graph_replayed,
            .m_tot = sub.m_tot,
            .t0_ns = sub.t0_ns,
            .ts_submit_ns = ts_submit_ns,
            .sliced_m1 = sub.sliced_m1,
        };
        const w_copy = @min(inf.mega_seqs.len, sub.mega_seqs.len);
        @memcpy(inf.mega_seqs[0..w_copy], sub.mega_seqs[0..w_copy]);
        var n_sample: u32 = 0;
        for (cands, 0..) |c, bi| {
            const sl = &self.slots[c.slot_idx];
            inf.cands[bi] = .{
                .slot_idx = c.slot_idx,
                .req_id = c.req_id,
                .pos_start = c.pos_start,
                .len = c.len,
                .is_decode = c.is_decode,
                .is_last = c.is_last,
                .do_sample = c.do_sample,
                .tok_off = self.batch_tok_offs[bi],
                .sampling = .{
                    .max_tokens = c.sampling.max_tokens,
                    .temperature = c.sampling.temperature,
                    .top_p = c.sampling.top_p,
                    .top_k = c.sampling.top_k,
                    .seed = c.sampling.seed,
                    .generated_count = sl.generated_count,
                },
            };
            if (c.do_sample) {
                inf.sample_idx[n_sample] = @intCast(bi);
                n_sample += 1;
            }
        }
        inf.n_sample = n_sample;
        return inf;
    }

    fn commitRetiredBatch(
        self: *Qwen4Engine,
        inf: *const step_pipeline_mod.InflightStep,
        out_tokens: []const u32,
        step_ns: i128,
    ) !void {
        if (inf.n_decode > 0 and inf.pf_toks_this_step > 0) {
            self.total_ragged_steps += 1;
        }
        if (step_ns > 0 and !(inf.n_decode > 0 and inf.had_inflight_prefill)) {
            self.mixed_policy.observeStep(inf.strict_bg_dec, inf.pf_toks_this_step, @as(f64, @floatFromInt(step_ns)) / 1.0e6);
        }

        var ar_decode_emitted: usize = 0;
        for (inf.candsSlice(), 0..) |c, bi| {
            const sl = &self.slots[c.slot_idx];
            if (self.step_pipeline.takePendingCancel(c.slot_idx, c.req_id) or (sl.pending_cancel and sl.req_id == c.req_id)) {
                if (sl.in_use and sl.req_id == c.req_id) {
                    self.finalizeCancelledSlot(sl);
                }
                continue;
            }
            if (!sl.in_use or sl.req_id != c.req_id) continue;
            if (sl.is_spotlight) {
                if (!c.is_decode) {
                    sl.processed_pos += c.len;
                    self.total_prefill_tokens_computed += c.len;
                }
                continue;
            }
            sl.processed_pos += c.len;
            if (!c.is_decode) {
                self.total_prefill_tokens_computed += c.len;
                if (self.shouldCapturePrefillCheckpoint(sl, c.is_last)) {
                    try self.captureRadixPrefix(sl);
                }
                if (c.is_last) {
                    if (sl.sampling.max_tokens == 0) {
                        self.drainInflightPrefill() catch {};
                        try self.deltas.append(self.allocator, .{
                            .req_id = sl.req_id,
                            .token_id = 0,
                            .finished = true,
                            .finish_reason = "length",
                            .prompt_tokens = sl.prompt_len,
                            .completion_tokens = 0,
                            .cached_prompt_tokens = sl.cached_prompt_tokens,
                        });
                        self.retireSequenceAllRanks(sl.slot_idx);
                        sl.in_use = false;
                        sl.pending_cancel = false;
                        sl.cached_prefix_len = 0;
                        sl.cached_prompt_tokens = 0;
                        self.total_requests_completed += 1;
                        self.syncQsaStreamStatsAndCheckOverflow();
                        self.syncCpuTailWatchdog();
                    } else {
                        try self.recordGeneratedToken(sl, out_tokens[bi]);
                    }
                }
            } else {
                self.total_decode_steps += 1;
                ar_decode_emitted += 1;
                if (self.cfg.decode_snapshot_interval > 0 and sl.processed_pos % self.cfg.decode_snapshot_interval == 0) {
                    try self.captureRadixPrefix(sl);
                }
                try self.recordGeneratedToken(sl, out_tokens[bi]);
            }
        }
        if (inf.pf_toks_this_step > 0) {
            if (self.dflash2) |*df| {
                for (inf.candsSlice()) |c| {
                    if (c.is_decode) continue;
                    const sl = &self.slots[c.slot_idx];
                    if (sl.in_use and sl.req_id == c.req_id) {
                        try df.syncPrefillChunk(self, sl, c.tok_off, c.pos_start, c.len);
                    }
                }
            }
        }
        if (inf.need_mtp_sync) {
            if (self.mtp) |*mt| {
                var mtp_cands: [step_pipeline_mod.MAX_PIPELINE_CANDS]types.StepCandidate = undefined;
                for (inf.candsSlice(), 0..) |c, bi| {
                    const sl = &self.slots[c.slot_idx];
                    mtp_cands[bi] = .{
                        .slot_idx = c.slot_idx,
                        .req_id = c.req_id,
                        .pos_start = c.pos_start,
                        .len = c.len,
                        .is_decode = c.is_decode,
                        .is_last = c.is_last,
                        .do_sample = c.do_sample,
                        .sampling = sl.sampling,
                    };
                }
                const sync_t0 = monotonicNsNow();
                try mt.syncBatchStep(self, mtp_cands[0..inf.n_cands]);
                if (inf.pf_toks_this_step == 0 and ar_decode_emitted >= 2 and step_ns > 0) {
                    const ar_total_ns = step_ns + @max(@as(i128, 0), monotonicNsNow() - sync_t0);
                    mt.batch_cost_guard.observeArAndLog(ar_decode_emitted, ar_total_ns, ar_decode_emitted);
                }
            }
        } else if (inf.pf_toks_this_step == 0 and inf.n_decode >= 2) {
            if (self.mtp) |*mt| {
                if (mt.batch_cost_guard.isBypassed(inf.n_decode)) {
                    if (ar_decode_emitted >= 2 and step_ns > 0) {
                        mt.batch_cost_guard.observeArAndLog(inf.n_decode, step_ns, ar_decode_emitted);
                    }
                    for (inf.candsSlice()) |c| {
                        const ms = &mt.slots[c.slot_idx];
                        ms.next_draft_valid = false;
                        ms.cooldown_pending = 0;
                    }
                }
            }
        }
        self.finishStepTelemetry();
    }

    fn cancelInflightSlotsOnError(self: *Qwen4Engine, inf: *const step_pipeline_mod.InflightStep) void {
        for (inf.candsSlice()) |c| {
            _ = self.step_pipeline.takePendingCancel(c.slot_idx, c.req_id);
            const sl = &self.slots[c.slot_idx];
            if (sl.in_use and sl.req_id == c.req_id) {
                self.finalizeCancelledSlot(sl);
            }
        }
    }

    pub fn retireInflightStep(self: *Qwen4Engine) anyerror!bool {
        const inf = self.step_pipeline.inflight orelse return false;
        // Keep `step_pipeline.inflight` and slot pins intact until the GPU wait
        // completes so `drainStepPipeline()` can still issue a fallback wait on error.
        try forward.waitAndRetireBatchAsync(self, &inf, self.host_batch_out_toks[0..inf.n_cands]);
        _ = self.step_pipeline.finishInflight();
        errdefer {
            if (inf.mode != .megakernel) self.chunk_inflight[inf.io_slot] = false;
            self.cancelInflightSlotsOnError(&inf);
            self.step_pipeline.clearOnError();
        }
        const step_ns = monotonicNsNow() - inf.ts_submit_ns;
        try self.commitRetiredBatch(&inf, self.host_batch_out_toks[0..inf.n_cands], step_ns);
        return true;
    }

    pub fn drainStepPipeline(self: *Qwen4Engine) bool {
        if (!self.step_pipeline.hasInflight()) return true;
        if (self.retireInflightStep()) |_| {
            return true;
        } else |_| {
            const w: usize = @intCast(self.tp_world);
            if (self.step_pipeline.inflight) |inf| {
                var wait_ok = true;
                if (inf.mode == .megakernel) {
                    if (inf.sliced_m1) {
                        for (0..w) |r| {
                            _ = self.verifyMegaWorkerAt(r).finishRunOnceStep(inf.mega_seqs[r]) catch {
                                wait_ok = false;
                            };
                        }
                    } else {
                        for (0..w) |r| {
                            _ = self.megaWorkerAt(r).waitStep(inf.mega_seqs[r]) catch {
                                wait_ok = false;
                            };
                        }
                    }
                } else {
                    var gpu_ok = true;
                    for (0..w) |r| {
                        const rk = self.rankAt(r);
                        self.device.waitSignal(rk.q, &self.chunk_sigs[r][inf.io_slot], 5_000_000_000) catch {
                            gpu_ok = false;
                            wait_ok = false;
                        };
                    }
                    if (gpu_ok) self.chunk_inflight[inf.io_slot] = false;
                }
                if (inf.ple_async_active) {
                    var ple_ok = true;
                    self.ple_worker.waitDone() catch {
                        ple_ok = false;
                        wait_ok = false;
                    };
                    if (ple_ok) self.ple_job_pending = false;
                }
                if (!wait_ok) return false;

                // GPU/PLE fallback waits confirmed completion: retry retirement so host
                // token/position state stays synchronized, or cancel affected slots on error.
                if (self.retireInflightStep()) |_| {
                    return true;
                } else |_| {
                    self.cancelInflightSlotsOnError(&inf);
                    self.step_pipeline.clearOnError();
                    return true;
                }
            }
            // `waitAndRetireBatchAsync` succeeded and `commitRetiredBatch` errdefer already
            // cancelled partial slots and cleared `step_pipeline`.
            return true;
        }
    }

    pub fn step(self: *Qwen4Engine) !bool {
        var retired_any = false;
        if (self.step_pipeline.hasInflight()) {
            const inf = self.step_pipeline.inflight.?;
            if (inf.mode != .megakernel and (self.waiting.items.len > 0 or self.pending_spotlights.items.len > 0)) {
                try self.admitQueuedFairly();
            }
            if (inf.mode == .megakernel or
                inf.n_decode > 0 or
                self.tp_world > 1 or
                inf.need_mtp_sync or
                inf.need_df2_prefill_sync or
                inf.any_stochastic or
                self.mtp != null or
                self.dflash2 != null or
                self.solospec != null)
            {
                retired_any = try self.retireInflightStep();
            }
        }

        try self.admitQueuedFairly();
        try self.advanceReadySpotlightPhases();

        var budget: usize = @intCast(self.cfg.max_chunk);
        var n_cand: usize = 0;

        const n_slots = self.slots.len;
        const start_cursor = if (self.cfg.enforce_zero_eager_decode and n_slots > 0)
            self.strict_decode_cursor % n_slots
        else
            0;
        var last_dec_slot: usize = 0;
        for (0..n_slots) |off| {
            const scan_idx = if (n_slots > 0) (start_cursor + off) % n_slots else 0;
            const sl = &self.slots[scan_idx];
            if (!sl.in_use or sl.is_spotlight or sl.pending_cancel or self.step_pipeline.isSlotPinned(sl.slot_idx) or sl.processed_pos < sl.prompt_len) continue;
            if (self.cfg.enforce_zero_eager_decode and n_cand >= types.GRAPH_MAX_BATCH) break;
            if (budget < 1) break;
            self.batch_cands[n_cand] = .{
                .slot_idx = sl.slot_idx,
                .req_id = sl.req_id,
                .pos_start = @intCast(sl.processed_pos),
                .len = 1,
                .is_decode = true,
                .is_last = false,
                .do_sample = true,
                .sampling = sl.sampling,
            };
            last_dec_slot = scan_idx;
            n_cand += 1;
            budget -= 1;
        }
        var n_decode = n_cand;
        if (n_decode > 0) {
            var has_short_pf = false;
            var has_long_pf = false;
            if (self.w.expert_pager != null) {
                for (self.slots) |*sl| {
                    if (!sl.in_use or sl.is_spotlight or sl.pending_cancel or self.step_pipeline.isSlotPinned(sl.slot_idx) or sl.processed_pos >= sl.prompt_len) continue;
                    if (sl.prompt_len <= 512) has_short_pf = true else has_long_pf = true;
                }
            }
            budget = resolveMixedPrefillBudgetEx(
                self.cfg.enforce_zero_eager_decode,
                self.mixed_prefill_override,
                &self.mixed_policy,
                n_decode,
                self.cfg.max_chunk,
                budget,
                has_short_pf and !has_long_pf,
            );
        }

        var has_mm_prefill = false;
        var pf_toks_this_step: usize = 0;
        var pf_blks_est: usize = 0;
        const stream_stage_cap: usize = if (self.qsa_kvstream) |*qs| qs.cfg.stage_cap_blocks else std.math.maxInt(usize);
        for (self.slots) |*sl| {
            if (!sl.in_use or sl.is_spotlight or sl.pending_cancel or self.step_pipeline.isSlotPinned(sl.slot_idx) or sl.processed_pos >= sl.prompt_len) continue;
            if (sl.mrope_pos.len > 0 and has_mm_prefill) continue;
            if (budget == 0) break;
            if (sl.mrope_pos.len > 0) has_mm_prefill = true;
            var target_end: usize = sl.prompt_len;
            if (self.radix != null and self.allRanksHaveVramSnap()) {
                if (self.nextPrefillCheckpoint(sl, n_decode > 0)) |cp| {
                    const cp_in_vram = weights.Qwen4PrefixSnapshot.compBytesForPrefix(&self.w.mc, cp) <= self.effectiveMaxCompBytes();
                    if (cp_in_vram and cp > sl.processed_pos and cp < target_end) {
                        target_end = cp;
                    }
                }
            }
            const rem = target_end - sl.processed_pos;
            const chunk_len = @min(budget, rem);
            const cand_blks = (sl.processed_pos + chunk_len + 15) / 16;
            if (pf_toks_this_step > 0 and pf_blks_est + cand_blks > stream_stage_cap) break;
            pf_blks_est += cand_blks;
            const is_last = (sl.processed_pos + chunk_len == sl.prompt_len);
            const want_tok = is_last and sl.sampling.max_tokens > 0;
            self.batch_cands[n_cand] = .{
                .slot_idx = sl.slot_idx,
                .req_id = sl.req_id,
                .pos_start = @intCast(sl.processed_pos),
                .len = @intCast(chunk_len),
                .is_decode = false,
                .is_last = is_last,
                .do_sample = want_tok,
                .sampling = sl.sampling,
            };
            n_cand += 1;
            budget -= chunk_len;
            pf_toks_this_step += chunk_len;
        }

        // Schedule at most one continuous-batching Spotlight chunk sharing the mixed prefill budget.
        var scheduled_sp_job: ?*ActiveSpotlightJob = null;
        var scheduled_sp_scoring = false;
        if (budget > 0 and self.active_spotlights.items.len > 0) {
            var chosen_sp: ?*ActiveSpotlightJob = null;
            for (self.active_spotlights.items) |aj| {
                const sl = &self.slots[aj.slot_idx];
                if (!sl.in_use or sl.pending_cancel or self.step_pipeline.isSlotPinned(aj.slot_idx)) continue;
                if (aj.phase == .score_queries) {
                    chosen_sp = aj;
                    break;
                }
            }
            if (chosen_sp == null) {
                for (self.active_spotlights.items) |aj| {
                    const sl = &self.slots[aj.slot_idx];
                    if (!sl.in_use or sl.pending_cancel or self.step_pipeline.isSlotPinned(aj.slot_idx)) continue;
                    if (aj.phase == .prefill_prefix and sl.processed_pos < aj.prefix_tokens.len) {
                        chosen_sp = aj;
                        break;
                    }
                }
            }
            if (chosen_sp) |aj| {
                const sl = &self.slots[aj.slot_idx];
                if (aj.phase == .score_queries) {
                    const q_item = aj.queries[aj.query_idx];
                    const pos_now = aj.prefix_tokens.len + aj.query_pos;
                    const rem_q = q_item.tokens.len - aj.query_pos;
                    const chunk_len = @min(budget, rem_q);
                    const cand_blks = (pos_now + chunk_len + 15) / 16;
                    if (chunk_len > 0 and (pf_toks_this_step == 0 or pf_blks_est + cand_blks <= stream_stage_cap)) {
                        self.batch_cands[n_cand] = .{
                            .slot_idx = aj.slot_idx,
                            .req_id = aj.req_id,
                            .pos_start = @intCast(pos_now),
                            .len = @intCast(chunk_len),
                            .is_decode = false,
                            .is_last = false,
                            .do_sample = false,
                            .sampling = .{},
                        };
                        n_cand += 1;
                        budget -= chunk_len;
                        pf_toks_this_step += chunk_len;
                        pf_blks_est += cand_blks;
                        scheduled_sp_job = aj;
                        scheduled_sp_scoring = true;
                    }
                } else {
                    const rem_p = aj.prefix_tokens.len - sl.processed_pos;
                    const chunk_len = @min(budget, rem_p);
                    const cand_blks = (sl.processed_pos + chunk_len + 15) / 16;
                    if (chunk_len > 0 and (pf_toks_this_step == 0 or pf_blks_est + cand_blks <= stream_stage_cap)) {
                        self.batch_cands[n_cand] = .{
                            .slot_idx = aj.slot_idx,
                            .req_id = aj.req_id,
                            .pos_start = @intCast(sl.processed_pos),
                            .len = @intCast(chunk_len),
                            .is_decode = false,
                            .is_last = false,
                            .do_sample = false,
                            .sampling = .{},
                        };
                        n_cand += 1;
                        budget -= chunk_len;
                        pf_toks_this_step += chunk_len;
                        pf_blks_est += cand_blks;
                        scheduled_sp_job = aj;
                    }
                }
            }
        }

        if (n_cand == 0) {
            if (self.step_pipeline.hasInflight()) {
                return try self.retireInflightStep();
            }
            return retired_any;
        }

        const strict_bg_dec: usize = n_decode;
        if (self.cfg.enforce_zero_eager_decode and n_decode > 0 and pf_toks_this_step > 0) {
            if (!self.strict_prefer_prefill_next) {
                n_cand = n_decode;
                pf_toks_this_step = 0;
                self.strict_prefer_prefill_next = true;
            } else {
                const pf_cands = n_cand - n_decode;
                std.mem.copyForwards(types.StepCandidate, self.batch_cands[0..pf_cands], self.batch_cands[n_decode..n_cand]);
                n_cand = pf_cands;
                n_decode = 0;
                self.strict_prefer_prefill_next = false;
            }
        } else {
            self.strict_prefer_prefill_next = false;
        }
        if (self.cfg.enforce_zero_eager_decode and n_decode > 0 and n_slots > 0) {
            self.strict_decode_cursor = (last_dec_slot + 1) % n_slots;
        }
        if (n_decode > 1) {
            sortStepCandsBySlot(self.batch_cands[0..n_decode]);
        }

        var any_logprobs = false;
        for (self.batch_cands[0..n_cand]) |c| {
            if (c.do_sample and c.sampling.logprobs) {
                any_logprobs = true;
                break;
            }
        }

        const allow_solospec_step = !any_logprobs and (self.solospec != null) and solospec_mod.shouldRunSoloSpecStep(
            n_decode,
            strict_bg_dec,
            pf_toks_this_step,
            self.activeSlotCount(),
            self.waiting.items.len,
        );
        const will_run_sync_spec = !any_logprobs and (allow_solospec_step or
            ((pf_toks_this_step == 0) and
                ((self.dflash2 != null and n_decode == 1) or
                    (self.mtp != null and n_decode >= 1))));
        if (retired_any and self.deltas.items.len > 0 and will_run_sync_spec) {
            return true;
        }

        if (!any_logprobs) {
            if (self.solospec) |*ss| {
                if (allow_solospec_step) {
                    if (self.step_pipeline.hasInflight()) {
                        _ = try self.retireInflightStep();
                    }
                    const dec_sl = &self.slots[self.batch_cands[0].slot_idx];
                    if (try ss.runDecodeSpecStep(self, dec_sl)) {
                        self.finishStepTelemetry();
                        return true;
                    }
                }
            } else if (self.dflash2) |*df| {
                if (n_decode == 1 and pf_toks_this_step == 0) {
                    if (self.step_pipeline.hasInflight()) {
                        _ = try self.retireInflightStep();
                    }
                    const dec_sl = &self.slots[self.batch_cands[0].slot_idx];
                    if (try df.runDecodeSpecStep(self, dec_sl)) {
                        self.finishStepTelemetry();
                        return true;
                    }
                }
            } else if (self.mtp) |*mt| {
                if (pf_toks_this_step == 0) {
                    if (self.step_pipeline.hasInflight()) {
                        _ = try self.retireInflightStep();
                    }
                    const spec_ok = if (n_decode == 1)
                        try mt.runDecodeSpecStep(self, &self.slots[self.batch_cands[0].slot_idx])
                    else if (n_decode >= 2)
                        try mt.runBatchDecodeSpecStep(self, self.batch_cands[0..n_decode])
                    else
                        false;
                    if (spec_ok) {
                        self.finishStepTelemetry();
                        return true;
                    }
                }
            }
        }

        var active_sp_scoring_job: ?*ActiveSpotlightJob = null;
        var active_sp_scoring_chunk: usize = 0;
        var kv_ok_count: usize = 0;
        var dec_reserved_count: usize = 0;
        for (self.batch_cands[0..n_cand]) |c| {
            const sl = &self.slots[c.slot_idx];
            if (!sl.in_use or sl.pending_cancel or sl.req_id != c.req_id) continue;
            if (scheduled_sp_scoring) {
                if (scheduled_sp_job) |aj| {
                    if (c.slot_idx == aj.slot_idx and c.req_id == aj.req_id) {
                        if (self.step_pipeline.hasInflight()) {
                            _ = try self.retireInflightStep();
                        }
                        self.prepareActiveSpotlightQueryChunk(aj) catch |err| {
                            self.completeActiveSpotlightWithError(aj, err);
                            continue;
                        };
                        active_sp_scoring_job = aj;
                        active_sp_scoring_chunk = c.len;
                    }
                }
            }
            if (self.kv_pager) |_| {
                const cur_blks = (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (sl.processed_pos + c.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = if (c.is_decode)
                        try self.ensureKvBudgetForSlot(need, sl.slot_idx)
                    else
                        try self.ensureKvBudgetExcludingPrefix(need, sl.slot_idx, self.batch_cands[0..dec_reserved_count]);
                    if (!ok) {
                        if (active_sp_scoring_job) |aj| {
                            if (c.slot_idx == aj.slot_idx and c.req_id == aj.req_id) {
                                active_sp_scoring_job = null;
                                active_sp_scoring_chunk = 0;
                            }
                        }
                        continue;
                    }
                    if (!sl.in_use or sl.pending_cancel or sl.req_id != c.req_id) continue;
                    try self.ensureRangeAllRanks(sl.slot_idx, sl.processed_pos, c.len);
                }
            }
            self.batch_cands[kv_ok_count] = c;
            kv_ok_count += 1;
            if (c.is_decode) dec_reserved_count += 1;
        }

        var n_batch: usize = 0;
        for (self.batch_cands[0..kv_ok_count]) |c| {
            const sl = &self.slots[c.slot_idx];
            if (!sl.in_use or sl.pending_cancel or sl.req_id != c.req_id) continue;
            const toks = if (c.is_decode)
                sl.history.items[sl.history.items.len - 1 .. sl.history.items.len]
            else
                sl.history.items[sl.processed_pos .. sl.processed_pos + c.len];
            self.batch_items[n_batch] = .{
                .sl = sl,
                .tokens = toks,
                .pos_start = c.pos_start,
                .do_sample = c.do_sample,
                .is_decode = c.is_decode,
                .sampling = c.sampling,
            };
            self.batch_cands[n_batch] = c;
            n_batch += 1;
        }
        if (n_batch == 0) {
            if (self.step_pipeline.hasInflight()) {
                return try self.retireInflightStep();
            }
            self.stopMegaWorker();
            return retired_any;
        }

        const mtp_batch_bypassed = if (self.mtp) |*mt| blk: {
            if (pf_toks_this_step != 0 or n_decode < 2) break :blk false;
            if (mt.batch_cost_guard.isBypassed(n_decode)) break :blk true;
            // Once a bypassed batch skipped syncBatchStep, those slots' `synced_pos`
            // lags `processed_pos` (they cannot resume MTP without a fresh prefill).
            // Never burn a wasted syncBatchStep on an all-unsynced batch if the EMA oscillates.
            var all_unsynced = true;
            for (self.batch_cands[0..n_batch]) |c| {
                if (!c.is_decode) continue;
                const ms = &mt.slots[c.slot_idx];
                if (!(ms.cooldown_pending == 0 and !ms.next_draft_valid and ms.synced_pos < c.pos_start)) {
                    all_unsynced = false;
                    break;
                }
            }
            break :blk all_unsynced;
        } else false;
        const need_mtp_sync = if (self.mtp) |*mt| (!mt.force_k0_verify or pf_toks_this_step > 0) and !mtp_batch_bypassed else false;
        const need_df2_prefill_sync = if (self.dflash2) |*df| blk: {
            if (pf_toks_this_step == 0) break :blk false;
            for (self.batch_cands[0..n_batch]) |c| {
                if (!c.is_decode and df.prefillNeedsCapture(&self.slots[c.slot_idx], c.pos_start, c.len)) {
                    break :blk true;
                }
            }
            break :blk false;
        } else false;
        const pure_prefill_mid = (strict_bg_dec == 0 and pf_toks_this_step > 0 and need_mtp_sync and self.dflash2 == null and blk: {
            for (self.batch_cands[0..n_batch]) |c| {
                if (c.is_last or c.do_sample) break :blk false;
            }
            break :blk true;
        });

        // Disjoint pure-prefill batches on TP=1 can enqueue into the alternate double-buffered
        // I/O slot before waiting for the prior in-flight prefill step.
        if (self.step_pipeline.hasInflight()) {
            var cand_metas: [step_pipeline_mod.MAX_PIPELINE_CANDS]step_pipeline_mod.StepCandidateMeta = undefined;
            for (self.batch_cands[0..n_batch], 0..) |c, bi| {
                cand_metas[bi] = .{
                    .slot_idx = c.slot_idx,
                    .req_id = c.req_id,
                    .pos_start = c.pos_start,
                    .len = c.len,
                    .is_decode = c.is_decode,
                    .is_last = c.is_last,
                    .do_sample = c.do_sample,
                };
            }
            const next_needs_scratch = need_df2_prefill_sync or (need_mtp_sync and !pure_prefill_mid);
            if (!self.step_pipeline.canOverlapDisjointBatch(cand_metas[0..n_batch], self.tp_world, next_needs_scratch)) {
                _ = try self.retireInflightStep();
            }
        }

        const had_inflight_prefill = self.chunk_inflight[0] or self.chunk_inflight[1];
        const ts0_ns = monotonicNsNow();
        self.mtp_capture_sync = need_mtp_sync;
        self.prefill_mtp_handoff = pure_prefill_mid;
        self.dflash2_capture_active = need_df2_prefill_sync;
        defer self.mtp_capture_sync = false;
        defer self.prefill_mtp_handoff = false;
        defer self.dflash2_capture_active = false;

        if (!any_logprobs and active_sp_scoring_job == null and self.step_pipeline.shouldPipelineBatch(n_decode, pf_toks_this_step)) {
            const sub = try forward.forwardBatchSubmitAsync(self, self.batch_items[0..n_batch], self.host_batch_out_toks[0..n_batch]);
            self.mtp_capture_sync = false;
            self.prefill_mtp_handoff = false;
            self.dflash2_capture_active = false;

            const inf_meta = self.buildInflightStepMeta(
                self.batch_cands[0..n_batch],
                n_decode,
                strict_bg_dec,
                pf_toks_this_step,
                had_inflight_prefill,
                need_mtp_sync,
                need_df2_prefill_sync,
                ts0_ns,
                sub,
            );
            if (sub.mode != .none) {
                if (self.step_pipeline.hasInflight()) {
                    self.step_pipeline.total_overlapped_launches += 1;
                    _ = try self.retireInflightStep();
                }
                self.step_pipeline.beginInflight(inf_meta);
                return true;
            }
            const step_ns = monotonicNsNow() - ts0_ns;
            try self.commitRetiredBatch(&inf_meta, self.host_batch_out_toks[0..n_batch], step_ns);
            return true;
        }

        if (active_sp_scoring_job) |aj| {
            self.spotlight = &(aj.capture.?);
        }
        defer self.spotlight = null;
        try self.forwardBatch(self.batch_items[0..n_batch], self.host_batch_out_toks[0..n_batch]);
        if (any_logprobs) {
            // Capture per-token logprobs from scratch.logits before committing deltas.
            // Track exactly which batch candidates were consumed so unsampled prefill chunks
            // (sampling.logprobs=true, do_sample=false) and skipped slots stay for commitRetiredBatch.
            const logits_buf = try self.ensureLogprobsScratch();
            const handled = try self.allocator.alloc(bool, n_batch);
            defer self.allocator.free(handled);
            @memset(handled, false);
            const v_sz: usize = @intCast(self.w.mc.vocab_size);
            const softcap = self.w.mc.final_logit_softcapping;
            var s_idx: usize = 0;
            for (self.batch_cands[0..n_batch], 0..) |c, bi| {
                if (!c.do_sample) continue;
                defer s_idx += 1;
                if (!c.sampling.logprobs) continue;
                const sl = &self.slots[c.slot_idx];
                if (!sl.in_use or sl.req_id != c.req_id or sl.pending_cancel) continue;
                if (!c.is_decode and c.is_last and sl.sampling.max_tokens == 0) continue;
                try self.copyOutFullLogits(logits_buf[0..v_sz], s_idx);
                const tok = self.host_batch_out_toks[bi];
                const lp_res = try sampling_util.computeLogprobAndTopK(self.allocator, logits_buf[0..v_sz], tok, c.sampling.top_logprobs, softcap);
                errdefer {
                    if (lp_res.top.len > 0) self.allocator.free(lp_res.top);
                }
                sl.processed_pos += c.len;
                if (!c.is_decode) {
                    self.total_prefill_tokens_computed += c.len;
                    if (self.shouldCapturePrefillCheckpoint(sl, c.is_last)) {
                        try self.captureRadixPrefix(sl);
                    }
                } else {
                    self.total_decode_steps += 1;
                    if (self.cfg.decode_snapshot_interval > 0 and sl.processed_pos % self.cfg.decode_snapshot_interval == 0) {
                        try self.captureRadixPrefix(sl);
                    }
                }
                try self.recordGeneratedTokenWithLogprobs(sl, tok, lp_res.logprob, if (c.sampling.top_logprobs > 0) lp_res.top else null);
                if (c.sampling.top_logprobs == 0 and lp_res.top.len > 0) self.allocator.free(lp_res.top);
                handled[bi] = true;
            }
            // Drop only candidates actually committed above so commitRetiredBatch processes the rest.
            var rem_n: usize = 0;
            for (self.batch_cands[0..n_batch], 0..) |c, bi| {
                if (handled[bi]) continue;
                self.batch_cands[rem_n] = c;
                self.host_batch_out_toks[rem_n] = self.host_batch_out_toks[bi];
                rem_n += 1;
            }
            n_batch = rem_n;
        }
        if (active_sp_scoring_job != null) {
            try self.drainInflightPrefill();
            self.spotlight = null;
        }
        self.mtp_capture_sync = false;
        self.prefill_mtp_handoff = false;
        self.dflash2_capture_active = false;
        const step_ns = monotonicNsNow() - ts0_ns;
        if (n_batch > 0) {
            const sync_meta = self.buildInflightStepMeta(
                self.batch_cands[0..n_batch],
                n_decode,
                strict_bg_dec,
                pf_toks_this_step,
                had_inflight_prefill,
                need_mtp_sync,
                need_df2_prefill_sync,
                ts0_ns,
                .{},
            );
            try self.commitRetiredBatch(&sync_meta, self.host_batch_out_toks[0..n_batch], step_ns);
        }
        if (active_sp_scoring_job) |aj| {
            self.finishActiveSpotlightQueryChunk(aj, active_sp_scoring_chunk);
        }
        return true;
    }

    fn maybeSyncProfMem(self: *Qwen4Engine, any_active: bool) void {
        if (self.prof == null) return;
        if (!any_active or self.prof_mem_sync_countdown == 0) {
            self.syncProfMem();
            self.prof_mem_sync_countdown = 31;
        } else {
            self.prof_mem_sync_countdown -= 1;
        }
    }

    fn finishStepTelemetry(self: *Qwen4Engine) void {
        var any_active = self.waiting.items.len > 0;
        for (self.slots) |sl| {
            if (sl.in_use) {
                any_active = true;
                if (self.prof) |p| {
                    const r_blks = if (sl.cached_prefix_len > 0) (sl.cached_prefix_len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE else 0;
                    p.onReqContext(sl.req_id, sl.prompt_len + sl.generated_count, r_blks);
                }
            }
        }
        self.maybeSyncProfMem(any_active);
        if (!any_active) {
            self.stopMegaWorker();
            self.stopVerifyMegaWorker();
        }
    }

    pub fn syncProfMem(self: *Qwen4Engine) void {
        const p = self.prof orelse return;
        var m = prof_mod.SubsystemMem{
            .vram_weights_bytes = self.w.weights_arena.offset,
            .vram_state_bytes = self.state_arena.offset,
            .vram_scratch_bytes = self.scratch_arena.offset,
            .vram_aql_graph_bytes = self.graph_cache.totalVramBytes() + self.split_graph_cache.totalVramBytes(),
        };
        for (self.peer_ranks) |*pr| {
            m.vram_weights_bytes += pr.w.weights_arena.offset;
            m.vram_state_bytes += pr.state_arena.offset;
            m.vram_scratch_bytes += pr.scratch_arena.offset;
            m.vram_aql_graph_bytes += pr.graph_cache.totalVramBytes() + pr.split_graph_cache.totalVramBytes();
        }
        var active_blks: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.processed_pos > 0) {
                active_blks += (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            }
        }
        if (self.kv_pager) |*kp| {
            var kv_b: u64 = 0;
            for (kp.kv_pool_slices) |s| kv_b += s.size;
            for (self.peer_ranks) |*pr| {
                if (pr.kv_pager) |*pkp| {
                    for (pkp.kv_pool_slices) |s| kv_b += s.size;
                }
            }
            m.vram_kv_bytes = kv_b;
            const tot_b = @max(@as(usize, 1), kp.blocks_per_layer);
            const free_b = @min(kp.freeBlocksRemaining(0), tot_b);
            const used_b = tot_b -| free_b;
            const act_b = @min(active_blks, used_b);
            const radix_b = used_b -| act_b;
            m.vram_kv_free_bytes = (kv_b * free_b) / tot_b;
            m.vram_kv_active_bytes = (kv_b * act_b) / tot_b;
            m.vram_kv_radix_bytes = (kv_b * radix_b) / tot_b;
        }
        if (self.qsa_ws) |*ws| {
            if (ws.pool.vram_buf) |vb| m.vram_qsa_ws_bytes = vb.size;
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                m.vram_qsa_stream_bytes += qs.vramTotalBytes();
                m.ram_qsa_mirror_bytes += qs.hostMirrorBytes();
            }
        }
        if (self.w.expert_pager) |*ep| {
            if (ep.core.shared_vram_buf) |sb| m.vram_moe_offload_bytes += sb.size;
            for (ep.core.layers) |lp| {
                if (lp.pool.vram_buf) |vb| m.vram_moe_offload_bytes += vb.size;
                if (lp.pool.ram_buf) |rb| m.ram_moe_offload_bytes += rb.size;
            }
        }
        if (self.ple_worker.use_async) {
            m.gtt_ple_stage_bytes = self.ple_worker.ple_stage_bufs[0].size + self.ple_worker.ple_stage_bufs[1].size;
        }
        for (self.step_io_bufs) |ob| {
            if (ob) |b| m.gtt_step_io_bytes += b.size;
        }
        if (self.kv_offload) |*kvo| {
            if (kvo.ram_buf) |rb| m.gtt_kv_offload_bytes += rb.size;
            m.disk_spill_bytes += kvo.stats.bytes_disk_write;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*pkvo| {
                if (pkvo.ram_buf) |rb| m.gtt_kv_offload_bytes += rb.size;
                m.disk_spill_bytes += pkvo.stats.bytes_disk_write;
            }
        }
        if (self.w.ple_storage == .ram) {
            m.ram_ple_bytes = self.w.ple_total_bytes;
        }
        for (self.snaps) |sn| {
            if (sn.used and !sn.in_vram) {
                inline for (.{ sn.snap.ple_states, sn.snap.gdn_cstates, sn.snap.gdn_rstates, sn.snap.qsa_rings, sn.snap.qsa_comps }) |arr| {
                    for (arr) |buf| m.ram_radix_snap_bytes += buf.len;
                }
            }
        }
        if (self.solospec) |*ss| {
            for (ss.ranks) |*rr| {
                m.vram_state_bytes += rr.arena.offset;
            }
        } else if (self.dflash2) |*df| {
            m.vram_weights_bytes += df.weights.arena.offset;
            for (df.ranks) |*rr| {
                m.vram_state_bytes += rr.arena.offset;
            }
        } else if (self.mtp) |*mt| {
            for (mt.ranks) |*rr| {
                m.vram_state_bytes += rr.arena.offset;
                m.vram_aql_graph_bytes += rr.graph_cache.totalVramBytes();
                if (rr.qsa_kvstream) |*mqs| {
                    m.vram_qsa_stream_bytes += mqs.vramTotalBytes();
                    m.ram_qsa_mirror_bytes += mqs.hostMirrorBytes();
                }
            }
        }
        p.updateMem(m);
    }

    pub fn formatProfileJson(self: *const Qwen4Engine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn profSessionOpaque(self: *const Qwen4Engine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }

    pub fn recordGeneratedToken(self: *Qwen4Engine, sl: *types.Qwen4SeqSlot, tok: u32) !void {
        return self.recordGeneratedTokenWithLogprobs(sl, tok, null, null);
    }

    pub fn recordGeneratedTokenWithLogprobs(
        self: *Qwen4Engine,
        sl: *types.Qwen4SeqSlot,
        tok: u32,
        logprob: ?f32,
        top_logprobs: ?[]backend_mod.TopLogprob,
    ) !void {
        sl.generated_count += 1;
        const hit_eos = self.eos.contains(sl.eos_token_id, tok);
        const hit_len = sl.generated_count >= sl.sampling.max_tokens or (sl.history.items.len + 1) >= self.cfg.max_seq_len;
        const finished = hit_eos or hit_len;
        const reason: []const u8 = if (hit_eos) "stop" else if (hit_len) "length" else "";

        if (!finished) {
            try sl.history.append(self.allocator, tok);
        }
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = finished,
            .finish_reason = reason,
            .prompt_tokens = sl.prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
            .logprob = logprob,
            .top_logprobs = top_logprobs,
        });
        prof_mod.usdtProbe2("hix2", "req_token", sl.req_id, tok);
        if (self.prof) |p| p.onToken(sl.req_id, tok, finished);
        if (finished) {
            if (self.allRanksHaveVramSnap() and sl.processed_pos % RadixMod.BLOCK_SIZE == 0 and sl.processed_pos > sl.cached_prefix_len) {
                self.captureRadixPrefix(sl) catch {};
            }
            self.retireSequenceAllRanks(sl.slot_idx);
            sl.in_use = false;
            sl.cached_prefix_len = 0;
            sl.cached_prompt_tokens = 0;
            self.total_requests_completed += 1;
            self.syncQsaStreamStatsAndCheckOverflow();
            self.syncCpuTailWatchdog();
        }
    }

    pub fn takeDeltas(self: *Qwen4Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.alloc(backend_mod.TokenDelta, self.deltas.items.len);
        @memcpy(slice, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Qwen4Engine) bool {
        if (self.step_pipeline.hasInflight()) return true;
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        if (self.pending_spotlights.items.len > 0 or self.active_spotlights.items.len > 0 or self.spotlight_results.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn snapshotMetrics(self: *const Qwen4Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        var moe_hits: u64 = 0;
        var moe_demand_misses: u64 = 0;
        var moe_misses: u64 = 0;
        var moe_la_pref: u64 = 0;
        var moe_la_hits: u64 = 0;
        var moe_cpu_cold: u64 = 0;
        var moe_rebal: u64 = 0;
        for (0..self.tp_world) |r| {
            const w_ptr = if (r == 0) &self.w else &self.peer_ranks[r - 1].w;
            if (w_ptr.expert_pager) |*ep| {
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
            .tp_world = self.tp_world,
            .kv_blocks_free = if (self.kv_pager) |*kp| kp.freeBlocksRemaining(0) else if (self.qsa_ws) |*ws| ws.pool.freeSlotCount() else 0,
            .kv_blocks_total = if (self.kv_pager) |*kp| kp.blocks_per_layer else if (self.qsa_ws) |*ws| ws.pool.cfg.num_vram_slots else 0,
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_megakernel_steps = self.total_megakernel_steps,
            .total_spec_steps = self.total_spec_steps,
            .total_spec_proposed = self.total_spec_proposed,
            .total_spec_accepted = self.total_spec_accepted,
            .total_preemptions = self.total_preemptions,
            .total_radix_evictions = self.total_radix_evictions,
            .total_ragged_steps = self.total_ragged_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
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

    pub fn modelInfo(self: *const Qwen4Engine) backend_mod.ModelInfo {
        return .{
            .arch = .qwen4_moe,
            .quant_format = self.w.mc.quant_format,
            .chat_template = .qwen4,
            .vocab_size = self.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = self.w.is_real_weights,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .image_token_id = self.w.mc.image_token_id orelse 248_056,
            .supports_vision = (self.vision != null),
            .vision_max_cells = if (self.vision) |*v| v.max_patches else 0,
            .vision_max_images = if (self.vision != null) 16 else 0,
            .has_vcn = (self.vision != null and self.jpegAvailable()),
            .image_token_count = if (self.vision != null) vision_mod.imageTokenCountStatic else null,
            .vision_start_id = self.w.mc.vision_start_token_id orelse 248_053,
            .vision_end_id = self.w.mc.vision_end_token_id orelse 248_054,
            .moe_topk_active = self.w.mc.activeMoeTopk(),
            .moe_topk_trained = self.w.mc.num_experts_per_tok,
            .moe_token_alpha_active = self.w.mc.isMoeTokenAlphaActive(),
        };
    }

    pub fn backend(self: *Qwen4Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(@This(), self);
    }

    pub fn shouldSyncPpMtp(has_mtp: bool, sampling: api.SamplingParams) bool {
        return has_mtp and @import("util").sampling.isGreedy(sampling);
    }

    pub fn shouldRestorePpMtpDraftState(ver_n: u32) bool {
        return ver_n > 2;
    }

    pub const PpPrefetchAction = enum { exact_or_prefix_hit, invalidate_and_single, invalidate_and_draft, miss };

    pub fn classifyPpMtpPrefetch(
        prefetched_count: u32,
        prefetched_pos: usize,
        prefetched_req_id: u64,
        pos_before: usize,
        req_id: u64,
        k_draft: usize,
    ) PpPrefetchAction {
        if (prefetched_count == 0) return .miss;
        if (prefetched_pos == pos_before and prefetched_req_id == req_id and k_draft > 1 and k_draft <= prefetched_count) {
            return .exact_or_prefix_hit;
        }
        if (k_draft <= 1) return .invalidate_and_single;
        return .invalidate_and_draft;
    }

    pub fn setPpChannels(
        self: *Qwen4Engine,
        pp_in: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel,
        pp_out: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel,
    ) void {
        self.pp_in = pp_in;
        self.pp_out = pp_out;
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
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot_idx];
        if (pos_start == 0) {
            try self.zeroSlotState(sl);
            sl.generated_count = 0;
            sl.history.clearRetainingCapacity();
        }
        if (self.w.num_ple_layers > 0 or shouldSyncPpMtp(self.mtp != null, sampling)) {
            if (sl.history.items.len > pos_start) {
                sl.history.items.len = pos_start;
            }
            try sl.history.appendSlice(self.allocator, tokens);
        }
        sl.in_use = true;
        sl.processed_pos = pos_start;
        sl.sampling = sampling;
        self.pp_seq = if (pp_seq == 0) 1 else pp_seq;
        if (self.kv_pager != null) {
            try self.ensureRangeAllRanks(slot_idx, pos_start, tokens.len);
        }
        var out_tok: [1]u32 = .{0};
        const sync_mtp: bool = shouldSyncPpMtp(self.mtp != null, sampling);
        if (sync_mtp) {
            const mt = &(self.mtp.?);
            const ms = &mt.slots[slot_idx];
            if (pos_start > 0 and ms.last_req_id == sl.req_id and ms.cooldown_pending > 0 and ms.synced_pos + ms.cooldown_pending == pos_start) {
                _ = try mt.flushSlotCooldown(self, sl);
            }
            if (pos_start > 0 and ms.last_req_id == sl.req_id and ms.synced_pos + 1 == pos_start) {
                const w: usize = @intCast(self.tp_world);
                const HCH: usize = @as(usize, self.w.mc.hc_count) * @as(usize, self.w.mc.hidden_size);
                var prev_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..w) |r| {
                    prev_vas[r] = mt.ranks[r].last_s_mtp.va + @as(u64, slot_idx) * @as(u64, HCH) * 2;
                }
                try mt.syncPrefillChunkWithVas(self, sl, prev_vas, 0, pos_start - 1, tokens[0..1], false);
            }
        }
        const item = [_]types.BatchSeqItem{.{
            .sl = sl,
            .tokens = tokens,
            .pos_start = pos_start,
            .do_sample = do_sample,
            .sampling = sampling,
        }};
        try forward.forwardBatch(self, &item, &out_tok);
        sl.processed_pos = pos_start + tokens.len;
        if (sync_mtp) {
            const mt = &(self.mtp.?);
            const w: usize = @intCast(self.tp_world);
            const HCH: usize = @as(usize, self.w.mc.hc_count) * @as(usize, self.w.mc.hidden_size);
            if (tokens.len > 1) {
                try mt.syncPrefillChunk(self, sl, 0, pos_start, tokens[1..], false);
            }
            if (do_sample) {
                try mt.syncPrefillChunk(self, sl, tokens.len - 1, pos_start + @as(u32, @intCast(tokens.len - 1)), &out_tok, true);
            } else {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const rr = &mt.ranks[r];
                    try rr.submitD2DCopy(
                        self.device,
                        rk.q,
                        rk.k.batch_copy_u32,
                        2,
                        rk.scratch.s.va + (tokens.len - 1) * HCH * 2,
                        rr.last_s_mtp.va + @as(u64, slot_idx) * @as(u64, HCH) * 2,
                        HCH * 2,
                        types.q_pipe,
                    );
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
            }
        }
        if (do_sample) {
            sl.generated_count += 1;
            return out_tok[0];
        }
        return null;
    }

    fn ppStageRunBatchStep(
        ptr: *anyopaque,
        items: []const pp_coord.BatchDecodeItem,
        pp_seq: u32,
        out_tokens: []u32,
    ) anyerror!void {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        if (items.len == 0 or items.len > pp_coord.MAX_COORD_SEQS) return error.InvalidBatchSize;
        const do_sample = (out_tokens.len == items.len);
        var tok_bufs: [pp_coord.MAX_COORD_SEQS][1]u32 = undefined;
        var batch_items: [pp_coord.MAX_COORD_SEQS]types.BatchSeqItem = undefined;
        var dummy_out: [pp_coord.MAX_COORD_SEQS]u32 = @splat(0);
        for (items, 0..) |it, bi| {
            if (it.slot_idx >= self.slots.len) return error.InvalidSlot;
            const sl = &self.slots[it.slot_idx];
            tok_bufs[bi] = .{it.token};
            if (self.w.num_ple_layers > 0 or (do_sample and shouldSyncPpMtp(self.mtp != null, it.sampling))) {
                if (sl.history.items.len > it.pos_start) {
                    sl.history.items.len = it.pos_start;
                }
                try sl.history.appendSlice(self.allocator, &tok_bufs[bi]);
            }
            sl.in_use = true;
            sl.processed_pos = it.pos_start;
            sl.sampling = it.sampling;
            if (self.kv_pager != null) {
                try self.ensureRangeAllRanks(it.slot_idx, it.pos_start, 1);
            }
            if (self.mtp) |*mt| {
                const ms = &mt.slots[it.slot_idx];
                if (ms.prefetched_draft_count > 0) {
                    try mt.invalidatePrefetchedDraft(self, it.slot_idx);
                }
                ms.next_draft_valid = false;
            }
            batch_items[bi] = .{
                .sl = sl,
                .tokens = &tok_bufs[bi],
                .pos_start = it.pos_start,
                .do_sample = do_sample,
                .is_decode = true,
                .sampling = it.sampling,
            };
        }
        self.pp_seq = if (pp_seq == 0) 1 else pp_seq;
        const out_slice: []u32 = if (do_sample) out_tokens[0..items.len] else dummy_out[0..items.len];
        try forward.forwardBatch(self, batch_items[0..items.len], out_slice);
        if (do_sample and self.mtp != null) {
            const mt = &(self.mtp.?);
            var sync_cands: [pp_coord.MAX_COORD_SEQS]types.StepCandidate = undefined;
            var n_sync: usize = 0;
            for (items, 0..) |it, bi| {
                if (!shouldSyncPpMtp(true, it.sampling)) continue;
                const sl = &self.slots[it.slot_idx];
                try sl.history.append(self.allocator, out_slice[bi]);
                self.batch_tok_offs[n_sync] = @intCast(bi);
                sync_cands[n_sync] = .{
                    .slot_idx = it.slot_idx,
                    .req_id = sl.req_id,
                    .pos_start = it.pos_start,
                    .len = 1,
                    .is_decode = true,
                    .is_last = false,
                    .do_sample = true,
                    .sampling = it.sampling,
                };
                n_sync += 1;
            }
            if (n_sync > 0) {
                try mt.syncBatchStep(self, sync_cands[0..n_sync]);
            }
        }
        for (items) |it| {
            const sl = &self.slots[it.slot_idx];
            sl.processed_pos = it.pos_start + 1;
            if (do_sample) sl.generated_count += 1;
        }
    }

    fn ppStageResetSlot(ptr: *anyopaque, slot_idx: usize) void {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return;
        const sl = &self.slots[slot_idx];
        sl.in_use = false;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        if (self.mtp) |*mt| mt.resetSlot(slot_idx);
    }

    fn ppStageDraftTokens(
        ptr: *anyopaque,
        slot_idx: usize,
        seed_tok: u32,
        pos_before: u32,
        max_draft: u32,
        out_drafts: []u32,
    ) anyerror!u32 {
        _ = seed_tok;
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        const mt = &(self.mtp orelse return 0);
        if (slot_idx >= self.slots.len or max_draft == 0 or out_drafts.len == 0) return 0;
        const sl = &self.slots[slot_idx];
        const ms = &mt.slots[slot_idx];
        if (ms.last_req_id == sl.req_id and ms.cooldown_pending > 0 and ms.synced_pos + ms.cooldown_pending == pos_before) {
            _ = try mt.flushSlotCooldown(self, sl);
        }
        if (ms.last_req_id != sl.req_id or !ms.next_draft_valid or ms.synced_pos != pos_before) return 0;
        const prof_pp = (std.c.getenv("HIX2_MTP_PROF") != null);
        const t0 = if (prof_pp) util.nowNs() else 0;
        if (max_draft > self.pp_last_max_draft) self.pp_last_max_draft = max_draft;
        const cap: u32 = @min(max_draft, @min(mt.max_draft_cap, @as(u32, @intCast(out_drafts.len))));
        const k_draft: usize = @intCast(ms.selectAdaptiveK(1, cap, true, cap + 1));
        if (k_draft == 0) return 0;
        out_drafts[0] = ms.first_draft_tok;
        const pf_action = classifyPpMtpPrefetch(
            ms.prefetched_draft_count,
            ms.prefetched_draft_pos,
            ms.prefetched_draft_req_id,
            pos_before,
            sl.req_id,
            k_draft,
        );
        if (pf_action == .exact_or_prefix_hit) {
            @memcpy(out_drafts[0..k_draft], ms.prefetched_draft_toks[0..k_draft]);
            ms.prefetched_draft_count = 0;
            ms.prefetched_draft_pos = 0;
            ms.prefetched_draft_req_id = 0;
            ms.prefetched_draft_toks = @splat(0);
            if (prof_pp) {
                self.pp_prof_pf_hits += 1;
                self.pp_prof_draft_ns += @intCast(@max(@as(i128, 0), util.nowNs() - t0));
            }
            return @intCast(k_draft);
        }
        if (pf_action == .invalidate_and_single or pf_action == .invalidate_and_draft) {
            try mt.invalidatePrefetchedDraft(self, slot_idx);
        }
        if (k_draft > 1) {
            const w: usize = @intCast(self.tp_world);
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const rr = &mt.ranks[r];
                const rsz = rr.idx_k_ring[slot_idx].size;
                if (rsz > 0) {
                    try rr.submitD2DCopy(
                        self.device,
                        rk.q,
                        rk.k.batch_copy_u32,
                        3,
                        rr.idx_k_ring[slot_idx].va,
                        rr.idx_ring_save[slot_idx].va,
                        rsz,
                        types.q_pipe,
                    );
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                if (mt.ranks[r].idx_k_ring[slot_idx].size > 0) {
                    try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
            }
            const local_pos_before: u32 = @intCast(@as(usize, pos_before) -| ms.pos_offset);
            var prep_dummy: [mtp_mod.MAX_MTP_DRAFT]u32 = @splat(0);
            const kv_prep_item = [_]mtp_mod.MtpBatchItem{.{
                .sl_idx = slot_idx,
                .tokens = prep_dummy[0 .. k_draft - 1],
                .pos_start = local_pos_before,
                .do_sample = false,
                .sampling = sl.sampling,
            }};
            try mt.prepareDraftKvRange(self, &kv_prep_item);
            try mt.mtpDraftChainGreedy(
                self,
                slot_idx,
                out_drafts[0],
                local_pos_before,
                k_draft - 1,
                out_drafts[1..k_draft],
            );
        }
        if (prof_pp) {
            self.pp_prof_draft_ns += @intCast(@max(@as(i128, 0), util.nowNs() - t0));
        }
        return @intCast(k_draft);
    }

    fn ppStageVerifyStep(
        ptr: *anyopaque,
        slot_idx: usize,
        tokens: []const u32,
        pos_start: u32,
        base_bank: u8,
        pp_seq: u32,
        out_preds: []u32,
    ) anyerror!void {
        _ = base_bank;
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot_idx];
        const w: usize = @intCast(self.tp_world);
        if (self.w.num_ple_layers > 0 or self.mtp != null) {
            if (sl.history.items.len > pos_start) sl.history.items.len = pos_start;
            try sl.history.appendSlice(self.allocator, tokens);
        }
        sl.in_use = true;
        sl.processed_pos = pos_start;
        self.pp_seq = if (pp_seq == 0) 1 else pp_seq;
        if (self.kv_pager != null) {
            try self.ensureRangeAllRanks(slot_idx, pos_start, tokens.len);
        }
        var snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0));
        if (self.mtp) |*mt| {
            for (0..w) |r| {
                for (0..@min(@as(usize, 7), mt.ranks[r].snap_pools.len)) |pi| {
                    snap_pool_vas[r][pi] = mt.ranks[r].snap_pools[pi].va;
                }
            }
        } else {
            for (0..w) |r| {
                const vp = &(self.pp_verify_pools[r] orelse return error.SpecVerifyNotSupported);
                for (0..PpVerifyBankPool.NUM_POOLS) |pi| {
                    snap_pool_vas[r][pi] = vp.pools[pi].va;
                }
            }
        }
        const item = [_]types.BatchSeqItem{.{
            .sl = sl,
            .tokens = tokens,
            .pos_start = pos_start,
            .do_sample = false,
            .sampling = sl.sampling,
        }};
        if (self.mtp) |*mt| {
            const prof_pp = (std.c.getenv("HIX2_MTP_PROF") != null);
            const tv0 = if (prof_pp) util.nowNs() else 0;
            const vio = spec_common.fillVerifyIoVas(mt.ranks, w, true);
            try forward.forwardBatchVerify(self, &item, .{
                .need_full_logits = false,
                .preds_vas = vio.preds_vas,
                .final_h_vas = vio.final_h_vas,
                .logits_vas = vio.logits_vas,
                .argmax_part_val_vas = vio.argmax_part_val_vas,
                .argmax_part_idx_vas = vio.argmax_part_idx_vas,
                .tp_val_vas = vio.tp_val_vas,
                .tp_idx_vas = vio.tp_idx_vas,
                .base_bank = 0,
                .num_banks = 8,
                .snap_pool_vas = snap_pool_vas,
            });
            try spec.driver.readVerifyPreds(self.device, &mt.ranks[0], out_preds[0..tokens.len]);
            if (prof_pp) {
                self.pp_prof_verify_ns += @intCast(@max(@as(i128, 0), util.nowNs() - tv0));
            }
        } else {
            const zero_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            try forward.forwardBatchVerify(self, &item, .{
                .need_full_logits = false,
                .preds_vas = zero_vas,
                .final_h_vas = zero_vas,
                .logits_vas = zero_vas,
                .argmax_part_val_vas = zero_vas,
                .argmax_part_idx_vas = zero_vas,
                .tp_val_vas = zero_vas,
                .tp_idx_vas = zero_vas,
                .base_bank = 0,
                .num_banks = 8,
                .snap_pool_vas = snap_pool_vas,
            });
        }
    }

    fn ppStageCommitVerify(
        ptr: *anyopaque,
        slot_idx: usize,
        pos_before: u32,
        n_accepted: u32,
        ver_n: u32,
        base_bank: u8,
        bonus_tok: u32,
        tokens: []const u32,
    ) anyerror!void {
        _ = base_bank;
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot_idx];
        const w: usize = @intCast(self.tp_world);
        const commit_n: u32 = n_accepted + 1;
        const prof_pp = (self.mtp != null) and (std.c.getenv("HIX2_MTP_PROF") != null);
        const tc0 = if (prof_pp) util.nowNs() else 0;
        const restore_ring: bool = (self.mtp != null) and shouldRestorePpMtpDraftState(ver_n);
        if (n_accepted > 0 or restore_ring) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                var submitted_any = false;
                if (n_accepted > 0) {
                    if (self.mtp) |*mt| {
                        try mt.ranks[r].submitBankStateCopy(self.device, rk.q, rk.k.batch_copy_u32, &rk.slots[slot_idx], @intCast(n_accepted), false, types.q_pipe);
                    } else {
                        const vp = &(self.pp_verify_pools[r] orelse return error.SpecVerifyNotSupported);
                        try vp.submitBankToLive(self.device, rk.q, rk.k.batch_copy_u32, &rk.slots[slot_idx], @intCast(n_accepted), types.q_pipe);
                    }
                    submitted_any = true;
                }
                if (restore_ring) {
                    const rr = &self.mtp.?.ranks[r];
                    const rsz = rr.idx_k_ring[slot_idx].size;
                    if (rsz > 0) {
                        try rr.submitD2DCopy(
                            self.device,
                            rk.q,
                            rk.k.batch_copy_u32,
                            4,
                            rr.idx_ring_save[slot_idx].va,
                            rr.idx_k_ring[slot_idx].va,
                            rsz,
                            types.q_pipe,
                        );
                        submitted_any = true;
                    }
                }
                if (submitted_any) {
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const has_ring = restore_ring and self.mtp.?.ranks[r].idx_k_ring[slot_idx].size > 0;
                if (n_accepted > 0 or has_ring) {
                    try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
            }
        }
        sl.processed_pos = pos_before + commit_n;
        sl.generated_count += commit_n;
        if (sl.history.items.len > pos_before + commit_n) {
            sl.history.items.len = pos_before + commit_n;
        }
        if (commit_n < ver_n) {
            self.truncateSequenceAllRanks(slot_idx, pos_before + commit_n);
        }
        if (self.mtp) |*mt| {
            const tm0 = if (prof_pp) util.nowNs() else 0;
            if (prof_pp) {
                self.pp_prof_copy_ns += @intCast(@max(@as(i128, 0), tm0 - tc0));
            }
            const ms = &mt.slots[slot_idx];
            const local_pos: u32 = @intCast(@as(usize, pos_before) -| ms.pos_offset);
            if (restore_ring) {
                for (mt.ranks) |*rr| rr.kv_pager.truncateSequence(slot_idx, local_pos);
            }
            var next_toks: [mtp_mod.MAX_VERIFY_ROWS]u32 = @splat(0);
            if (n_accepted > 0) {
                @memcpy(next_toks[0..n_accepted], tokens[1 .. 1 + n_accepted]);
            }
            next_toks[n_accepted] = bonus_tok;
            if (ver_n > 1) {
                ms.observeTokenAlpha(n_accepted, ver_n - 1);
            }
            const target_s_vas = try mt.stageTargetSFromScratch(self, 0, commit_n);
            const pp_cap: u32 = @min(self.pp_last_max_draft, @min(mt.max_draft_cap, @as(u32, mtp_mod.MAX_MTP_DRAFT)));
            const next_rem_toks: usize = if (sl.sampling.max_tokens > 0)
                @as(usize, sl.sampling.max_tokens) -| sl.generated_count
            else
                std.math.maxInt(usize);
            const next_rem_seq: usize = self.cfg.max_seq_len -| (sl.processed_pos + 1);
            const next_max_room: usize = @min(next_rem_toks, next_rem_seq);
            const next_k: usize = if (next_max_room <= 1 or sl.processed_pos + (@as(usize, pp_cap) + 1) + 2 >= self.cfg.max_seq_len)
                0
            else
                @intCast(ms.peekAdaptiveK(1, pp_cap, true, next_max_room));

            var next_d0: u32 = 0;
            var advanced_mega = false;
            var fused_draft_toks: [mtp_mod.MAX_MTP_DRAFT]u32 = @splat(0);
            var fused_k: usize = 0;
            if (next_k > 1 and self.cfg.enable_graphs and mt.ranks[0].qsa_kvstream == null) {
                if (try mt.mtpAdvanceAndDraftMega(
                    self,
                    slot_idx,
                    next_toks[0..commit_n],
                    target_s_vas[0..w],
                    local_pos,
                    next_k,
                    &fused_draft_toks,
                )) {
                    advanced_mega = true;
                    next_d0 = fused_draft_toks[0];
                    fused_k = next_k;
                }
            }
            if (!advanced_mega) {
                advanced_mega = try mt.mtpAdvanceTokensMega(
                    self,
                    slot_idx,
                    next_toks[0..commit_n],
                    target_s_vas[0..w],
                    local_pos,
                    &next_d0,
                );
            }
            if (!advanced_mega) {
                next_d0 = try mt.mtpForwardTokensEx(
                    self,
                    slot_idx,
                    next_toks[0..commit_n],
                    target_s_vas[0..w],
                    local_pos,
                    true,
                    false,
                    sl.sampling,
                    null,
                    false,
                );
            }
            ms.synced_pos = pos_before + commit_n;
            ms.first_draft_tok = next_d0;
            ms.next_draft_valid = true;
            if (fused_k > 1) {
                ms.prefetched_draft_count = @intCast(fused_k);
                ms.prefetched_draft_pos = pos_before + commit_n;
                ms.prefetched_draft_req_id = sl.req_id;
                @memcpy(ms.prefetched_draft_toks[0..fused_k], fused_draft_toks[0..fused_k]);
            } else {
                ms.prefetched_draft_count = 0;
                ms.prefetched_draft_pos = 0;
                ms.prefetched_draft_req_id = 0;
                ms.prefetched_draft_toks = @splat(0);
            }
            if (prof_pp) {
                const tm1 = util.nowNs();
                self.pp_prof_mtp_ns += @intCast(@max(@as(i128, 0), tm1 - tm0));
                self.pp_prof_steps += 1;
                self.pp_prof_k_sum += if (ver_n > 1) ver_n - 1 else 0;
                self.pp_prof_acc_sum += n_accepted;
                if (self.pp_prof_steps % 32 == 0) {
                    const inv_n = 1.0 / 32.0 / 1e6;
                    const wall_ms: f64 = if (self.pp_prof_last_ns != 0) @as(f64, @floatFromInt(tm1 - self.pp_prof_last_ns)) / 32.0 / 1e6 else 0.0;
                    std.log.info(
                        "pp_mtp_prof pos={d} steps={d} mega={} fused_k={d} verify={d:.2}ms copy={d:.2}ms mtp={d:.2}ms draft={d:.2}ms wall={d:.2}ms pf_hit={d}/32 k_avg={d:.2} acc_avg={d:.2}",
                        .{
                            pos_before,
                            self.pp_prof_steps,
                            advanced_mega,
                            fused_k,
                            @as(f64, @floatFromInt(self.pp_prof_verify_ns)) * inv_n,
                            @as(f64, @floatFromInt(self.pp_prof_copy_ns)) * inv_n,
                            @as(f64, @floatFromInt(self.pp_prof_mtp_ns)) * inv_n,
                            @as(f64, @floatFromInt(self.pp_prof_draft_ns)) * inv_n,
                            wall_ms,
                            self.pp_prof_pf_hits,
                            @as(f64, @floatFromInt(self.pp_prof_k_sum)) / 32.0,
                            @as(f64, @floatFromInt(self.pp_prof_acc_sum)) / 32.0,
                        },
                    );
                    self.pp_prof_verify_ns = 0;
                    self.pp_prof_copy_ns = 0;
                    self.pp_prof_mtp_ns = 0;
                    self.pp_prof_draft_ns = 0;
                    self.pp_prof_pf_hits = 0;
                    self.pp_prof_k_sum = 0;
                    self.pp_prof_acc_sum = 0;
                    self.pp_prof_last_ns = tm1;
                }
            }
        }
    }

    fn ppStageSnapshotMetrics(ptr: *anyopaque) api.EngineMetricsSnapshot {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.snapshotMetrics();
    }

    fn ppStageModelInfo(ptr: *anyopaque) backend_mod.ModelInfo {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn ppStageDeinit(ptr: *anyopaque) void {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        self.deinit();
    }

    const pp_stage_vtable = pp_coord.StageHandle.VTable{
        .runStep = ppStageRunStep,
        .runBatchStep = ppStageRunBatchStep,
        .resetSlot = ppStageResetSlot,
        .snapshotMetrics = ppStageSnapshotMetrics,
        .modelInfo = ppStageModelInfo,
        .deinit = ppStageDeinit,
        .draftSpecTokens = ppStageDraftTokens,
        .runVerifyStep = ppStageVerifyStep,
        .commitVerifyState = ppStageCommitVerify,
    };

    pub fn asPpStage(self: *Qwen4Engine) pp_coord.StageHandle {
        return .{ .ptr = self, .vtable = &pp_stage_vtable };
    }

    pub fn supportsSpotlight(self: *const Qwen4Engine) bool {
        if (self.k.qsa_spotlight_lse == null or self.k.qsa_spotlight_accum == null) return false;
        if (self.w.sh.h_q_local == 0) return false;
        for (self.w.layers) |lw| {
            if (lw.attn == .qsa) return true;
        }
        return false;
    }

    const OwnedSpotlightQuery = struct {
        tokens: []u32,
        probe_start: usize,
        probe_end: usize,

        fn resolvedEnd(self: @This()) usize {
            return if (self.probe_end == 0) self.tokens.len else self.probe_end;
        }
    };

    const PendingSpotlightJob = struct {
        job_id: u64,
        prefix_tokens: []u32,
        ctx_tok_start: usize,
        ctx_tok_end: usize,
        queries: []OwnedSpotlightQuery,
        heads: []backend_mod.SpotlightHeadWeight,
        thinking: backend_mod.SpotlightThinking,
        per_head: bool,
        num_lines: usize,
        line_entries: []backend_mod.SpotlightTokenLineEntry,
        line_weights: []backend_mod.SpotlightTokenLineWeight,
    };

    const ActiveSpotlightJob = struct {
        job_id: u64,
        slot_idx: usize,
        req_id: u64,
        phase: enum { prefill_prefix, score_queries } = .prefill_prefix,
        prefix_tokens: []u32,
        ctx_tok_start: usize,
        ctx_tok_end: usize,
        queries: []OwnedSpotlightQuery,
        heads: []backend_mod.SpotlightHeadWeight,
        thinking: backend_mod.SpotlightThinking,
        per_head: bool,
        use_sidecar: bool = false,
        capture_per_head: bool = false,
        num_lines: usize,
        line_entries: []backend_mod.SpotlightTokenLineEntry,
        line_weights: []backend_mod.SpotlightTokenLineWeight,
        query_idx: usize = 0,
        query_pos: usize = 0,
        snaps_saved: bool = false,
        num_qsa: usize = 0,
        h_q_global: usize = 0,
        h_q_local: usize = 0,
        qsa_layer_indices: []u32 = &.{},
        head_wts: []f32 = &.{},
        sub_active: []bool = &.{},
        head_w_vas: []u64 = &.{},
        head_inv_temp_vas: []u64 = &.{},
        rank_lse_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
        rank_out_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
        rank_hw_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
        rank_it_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
        rank_snaps: [abi.HIX2_TP_MAX_WORLD]?weights.Qwen4PrefixSnapshot = @splat(null),
        per_head_gathered: []f32 = &.{},
        out_bytes_rank: usize = 0,
        est_pinned_bytes: usize = 0,
        q_scores: []backend_mod.SpotlightQueryScores = &.{},
        q_done: usize = 0,
        capture: ?types.Qwen4SpotlightCapture = null,
    };

    fn freePendingSpotlightJob(self: *Qwen4Engine, pj: *PendingSpotlightJob) void {
        self.allocator.free(pj.prefix_tokens);
        for (pj.queries) |q| self.allocator.free(q.tokens);
        self.allocator.free(pj.queries);
        if (pj.heads.len > 0) self.allocator.free(pj.heads);
        if (pj.line_entries.len > 0) self.allocator.free(pj.line_entries);
        if (pj.line_weights.len > 0) self.allocator.free(pj.line_weights);
        self.allocator.destroy(pj);
    }

    fn freeActiveSpotlightJob(self: *Qwen4Engine, aj: *ActiveSpotlightJob, gpu_idle: bool) void {
        const w: usize = @intCast(self.tp_world);
        if (gpu_idle) {
            for (0..w) |r| {
                if (aj.rank_lse_bufs[r]) |b| self.device.freeMem(b);
                if (aj.rank_out_bufs[r]) |b| self.device.freeMem(b);
                if (aj.rank_hw_bufs[r]) |b| self.device.freeMem(b);
                if (aj.rank_it_bufs[r]) |b| self.device.freeMem(b);
            }
        }
        for (0..w) |r| {
            if (aj.rank_snaps[r]) |*sn| sn.deinit(self.allocator);
        }
        if (aj.per_head_gathered.len > 0) self.allocator.free(aj.per_head_gathered);
        if (aj.qsa_layer_indices.len > 0) self.allocator.free(aj.qsa_layer_indices);
        if (aj.head_wts.len > 0) self.allocator.free(aj.head_wts);
        if (aj.sub_active.len > 0) self.allocator.free(aj.sub_active);
        if (aj.head_w_vas.len > 0) self.allocator.free(aj.head_w_vas);
        if (aj.head_inv_temp_vas.len > 0) self.allocator.free(aj.head_inv_temp_vas);
        if (aj.q_scores.len > 0) {
            for (aj.q_scores[0..aj.q_done]) |qs| {
                self.allocator.free(qs.token_scores);
                if (qs.line_scores.len > 0) self.allocator.free(qs.line_scores);
                for (qs.head_scores) |hs| self.allocator.free(hs.token_scores);
                if (qs.head_scores.len > 0) self.allocator.free(qs.head_scores);
            }
            self.allocator.free(aj.q_scores);
        }
        self.allocator.free(aj.prefix_tokens);
        for (aj.queries) |q| self.allocator.free(q.tokens);
        self.allocator.free(aj.queries);
        if (aj.heads.len > 0) self.allocator.free(aj.heads);
        if (aj.line_entries.len > 0) self.allocator.free(aj.line_entries);
        if (aj.line_weights.len > 0) self.allocator.free(aj.line_weights);
        self.allocator.destroy(aj);
    }

    fn validateSpotlightRequest(self: *const Qwen4Engine, req: backend_mod.SpotlightRequest) !void {
        if (self.k.qsa_spotlight_lse == null or self.k.qsa_spotlight_accum == null) {
            return error.SpotlightNotSupported;
        }
        const prefix_len = req.prefix_tokens.len;
        if (prefix_len == 0 or req.queries.len == 0 or req.ctx_tok_end <= req.ctx_tok_start or
            req.ctx_tok_end > prefix_len or req.heads.len > backend_mod.MAX_SPOTLIGHT_HEADS)
        {
            return error.InvalidSpotlightRequest;
        }
        for (req.queries) |q| {
            const q_end = q.resolvedEnd();
            if (q.tokens.len == 0 or q.probe_start >= q_end or q_end > q.tokens.len or prefix_len + q.tokens.len > self.cfg.max_seq_len) {
                return error.InvalidSpotlightRequest;
            }
        }
        const ctx_len = req.ctx_tok_end - req.ctx_tok_start;
        if (self.spotlight_head != null and req.heads.len == 0) {
            try self.spotlight_head.?.validateContextLimitForMaxSeq(ctx_len, req.num_lines, self.cfg.max_seq_len);
        }
        if (req.per_head and (ctx_len > backend_mod.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS or req.queries.len > 1)) {
            return error.InvalidSpotlightRequest;
        }
    }

    fn checkedSpotlightOutBytes(num_qsa: usize, h_q_local: usize, ctx_len: usize, capture_per_head: bool) !usize {
        const elems = if (capture_per_head) blk: {
            const lh = std.math.mul(usize, num_qsa, h_q_local) catch return error.InvalidSpotlightRequest;
            break :blk std.math.mul(usize, lh, ctx_len) catch return error.InvalidSpotlightRequest;
        } else ctx_len;
        return std.math.mul(usize, elems, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
    }

    pub fn enqueueSpotlight(self: *Qwen4Engine, req: backend_mod.SpotlightRequest) anyerror!u64 {
        try self.validateSpotlightRequest(req);
        if (self.w.sh.h_q_local == 0) return error.SpotlightNotSupported;

        const prefix_copy = try self.allocator.dupe(u32, req.prefix_tokens);
        errdefer self.allocator.free(prefix_copy);

        const queries_copy = try self.allocator.alloc(OwnedSpotlightQuery, req.queries.len);
        var q_copied: usize = 0;
        errdefer {
            for (queries_copy[0..q_copied]) |q| self.allocator.free(q.tokens);
            self.allocator.free(queries_copy);
        }
        for (req.queries, 0..) |q, i| {
            queries_copy[i] = .{
                .tokens = try self.allocator.dupe(u32, q.tokens),
                .probe_start = q.probe_start,
                .probe_end = q.probe_end,
            };
            q_copied += 1;
        }

        const heads_copy: []backend_mod.SpotlightHeadWeight = if (req.heads.len > 0) try self.allocator.dupe(backend_mod.SpotlightHeadWeight, req.heads) else &.{};
        errdefer if (heads_copy.len > 0) self.allocator.free(heads_copy);
        const le_copy: []backend_mod.SpotlightTokenLineEntry = if (req.line_entries.len > 0) try self.allocator.dupe(backend_mod.SpotlightTokenLineEntry, req.line_entries) else &.{};
        errdefer if (le_copy.len > 0) self.allocator.free(le_copy);
        const lw_copy: []backend_mod.SpotlightTokenLineWeight = if (req.line_weights.len > 0) try self.allocator.dupe(backend_mod.SpotlightTokenLineWeight, req.line_weights) else &.{};
        errdefer if (lw_copy.len > 0) self.allocator.free(lw_copy);

        const pj = try self.allocator.create(PendingSpotlightJob);
        errdefer self.allocator.destroy(pj);
        const job_id = self.next_spotlight_job_id;
        self.next_spotlight_job_id +%= 1;
        if (self.next_spotlight_job_id == 0) self.next_spotlight_job_id = 1;
        pj.* = .{
            .job_id = job_id,
            .prefix_tokens = prefix_copy,
            .ctx_tok_start = req.ctx_tok_start,
            .ctx_tok_end = req.ctx_tok_end,
            .queries = queries_copy,
            .heads = heads_copy,
            .thinking = req.thinking,
            .per_head = req.per_head,
            .num_lines = req.num_lines,
            .line_entries = le_copy,
            .line_weights = lw_copy,
        };
        try self.pending_spotlights.append(self.allocator, pj);
        return job_id;
    }

    pub fn cancelSpotlight(self: *Qwen4Engine, job_id: u64) bool {
        for (self.pending_spotlights.items, 0..) |pj, i| {
            if (pj.job_id == job_id) {
                self.freePendingSpotlightJob(pj);
                _ = self.pending_spotlights.orderedRemove(i);
                return true;
            }
        }
        for (self.active_spotlights.items, 0..) |aj, i| {
            if (aj.job_id == job_id) {
                var gpu_idle = true;
                if (self.step_pipeline.isSlotPinned(aj.slot_idx)) {
                    _ = self.retireInflightStep() catch {
                        gpu_idle = false;
                    };
                }
                self.drainInflightPrefill() catch {
                    gpu_idle = false;
                };
                if (gpu_idle) {
                    self.freeSequenceAllRanks(aj.slot_idx);
                }
                const sl = &self.slots[aj.slot_idx];
                sl.in_use = false;
                sl.is_spotlight = false;
                sl.pending_cancel = false;
                sl.prompt_len = 0;
                sl.processed_pos = 0;
                sl.generated_count = 0;
                self.freeActiveSpotlightJob(aj, gpu_idle);
                _ = self.active_spotlights.orderedRemove(i);
                return true;
            }
        }
        for (self.spotlight_results.items, 0..) |*sr, i| {
            if (sr.job_id == job_id) {
                if (sr.result) |*res| res.deinit(self.allocator);
                _ = self.spotlight_results.orderedRemove(i);
                return true;
            }
        }
        return false;
    }

    pub fn takeSpotlightResults(self: *Qwen4Engine, allocator: std.mem.Allocator) anyerror![]backend_mod.SpotlightCompletion {
        const out = try allocator.alloc(backend_mod.SpotlightCompletion, self.spotlight_results.items.len);
        @memcpy(out, self.spotlight_results.items);
        self.spotlight_results.clearRetainingCapacity();
        return out;
    }

    fn countQsaLayers(self: *const Qwen4Engine) usize {
        var max_sub: usize = 0;
        var any = false;
        for (self.w.layers) |lw| {
            if (lw.attn == .qsa) {
                any = true;
                if (lw.sub_idx + 1 > max_sub) max_sub = lw.sub_idx + 1;
            }
        }
        return if (any) max_sub else 0;
    }

    fn estimateSpotlightPinnedBytes(
        self: *const Qwen4Engine,
        ctx_len: usize,
        capture_per_head: bool,
    ) usize {
        const w: usize = @intCast(self.tp_world);
        const out_bytes_rank = checkedSpotlightOutBytes(
            self.countQsaLayers(),
            self.w.sh.h_q_local,
            ctx_len,
            capture_per_head,
        ) catch return std.math.maxInt(usize);
        return std.math.mul(usize, out_bytes_rank, w) catch std.math.maxInt(usize);
    }

    fn activeSpotlightPinnedBytes(self: *const Qwen4Engine) usize {
        var total: usize = 0;
        for (self.active_spotlights.items) |aj| {
            total +|= aj.est_pinned_bytes;
        }
        return total;
    }

    fn admitOneSpotlight(self: *Qwen4Engine) !bool {
        if (self.step_pipeline.inflight) |inf| {
            if (inf.mode == .megakernel) return false;
        }
        if (self.pending_spotlights.items.len == 0) return false;
        {
            var free_slot: ?*types.Qwen4SeqSlot = null;
            for (self.slots) |*sl| {
                if (!sl.in_use and !self.step_pipeline.isSlotPinned(sl.slot_idx)) {
                    free_slot = sl;
                    break;
                }
            }
            const sl = free_slot orelse return false;
            const head_pj = self.pending_spotlights.items[0];
            const use_sidecar = (self.spotlight_head != null and head_pj.heads.len == 0);
            const sidecar_needs_per_head = (use_sidecar and self.spotlight_head.?.mlp_hidden > 0 and head_pj.num_lines > 0);
            const capture_per_head = head_pj.per_head or sidecar_needs_per_head;
            const ctx_len = head_pj.ctx_tok_end -| head_pj.ctx_tok_start;
            const est_pinned_bytes = self.estimateSpotlightPinnedBytes(ctx_len, capture_per_head);
            if (!canAdmitSpotlightPinnedBytes(
                self.active_spotlights.items.len,
                self.activeSpotlightPinnedBytes(),
                est_pinned_bytes,
                MAX_AGGREGATE_SPOTLIGHT_PINNED_BYTES,
            )) {
                return false;
            }
            const pj = self.pending_spotlights.orderedRemove(0);
            const aj = self.allocator.create(ActiveSpotlightJob) catch |err| {
                self.spotlight_results.append(self.allocator, .{ .job_id = pj.job_id, .err = err }) catch {};
                self.freePendingSpotlightJob(pj);
                return true;
            };
            const req_id = self.next_req_id;
            self.next_req_id +%= 1;
            if (self.next_req_id == 0) self.next_req_id = 1;
            aj.* = .{
                .job_id = pj.job_id,
                .slot_idx = sl.slot_idx,
                .req_id = req_id,
                .phase = .prefill_prefix,
                .prefix_tokens = pj.prefix_tokens,
                .ctx_tok_start = pj.ctx_tok_start,
                .ctx_tok_end = pj.ctx_tok_end,
                .queries = pj.queries,
                .heads = pj.heads,
                .thinking = pj.thinking,
                .per_head = pj.per_head,
                .use_sidecar = use_sidecar,
                .capture_per_head = capture_per_head,
                .num_lines = pj.num_lines,
                .line_entries = pj.line_entries,
                .line_weights = pj.line_weights,
                .est_pinned_bytes = est_pinned_bytes,
            };
            self.allocator.destroy(pj);

            self.zeroSlotState(sl) catch |err| {
                self.spotlight_results.append(self.allocator, .{ .job_id = aj.job_id, .err = err }) catch {};
                self.freeActiveSpotlightJob(aj, true);
                return true;
            };
            sl.history.clearRetainingCapacity();
            sl.history.appendSlice(self.allocator, aj.prefix_tokens) catch |err| {
                self.freeSequenceAllRanks(sl.slot_idx);
                self.spotlight_results.append(self.allocator, .{ .job_id = aj.job_id, .err = err }) catch {};
                self.freeActiveSpotlightJob(aj, true);
                return true;
            };
            sl.mrope_pos = &.{};
            sl.vis_emb = &.{};
            sl.vis_dst_pos = &.{};
            sl.rope_delta = 0;
            sl.in_use = true;
            sl.is_spotlight = true;
            sl.pending_cancel = false;
            sl.req_id = req_id;
            sl.sampling = .{};
            sl.prompt_len = aj.prefix_tokens.len;
            sl.processed_pos = 0;
            sl.generated_count = 0;
            self.active_spotlights.append(self.allocator, aj) catch |err| {
                self.freeSequenceAllRanks(sl.slot_idx);
                sl.in_use = false;
                sl.is_spotlight = false;
                self.spotlight_results.append(self.allocator, .{ .job_id = aj.job_id, .err = err }) catch {};
                self.freeActiveSpotlightJob(aj, true);
                return true;
            };
            return true;
        }
    }

    fn initActiveSpotlightScoringState(self: *Qwen4Engine, aj: *ActiveSpotlightJob) !void {
        if (aj.capture != null) return;
        const w: usize = @intCast(self.tp_world);
        const h_q_global: usize = self.w.mc.num_attention_heads;
        const h_q_local: usize = self.w.sh.h_q_local;
        if (h_q_local == 0) return error.SpotlightNotSupported;

        var qsa_layer_indices = std.ArrayList(u32).empty;
        errdefer qsa_layer_indices.deinit(self.allocator);
        for (self.w.layers, 0..) |lw, li| {
            if (lw.attn == .qsa) {
                if (lw.sub_idx >= qsa_layer_indices.items.len) {
                    try qsa_layer_indices.resize(self.allocator, lw.sub_idx + 1);
                }
                qsa_layer_indices.items[lw.sub_idx] = @intCast(li);
            }
        }
        const num_qsa: usize = qsa_layer_indices.items.len;
        if (num_qsa == 0) return error.SpotlightNotSupported;

        const head_wts = try self.allocator.alloc(f32, num_qsa * h_q_global);
        errdefer self.allocator.free(head_wts);
        @memset(head_wts, 0.0);

        if (aj.heads.len > 0) {
            const sub_by_layer = try self.allocator.alloc(?usize, self.w.layers.len);
            defer self.allocator.free(sub_by_layer);
            @memset(sub_by_layer, null);
            for (self.w.layers, 0..) |lw, li| {
                if (lw.attn == .qsa) sub_by_layer[li] = lw.sub_idx;
            }
            try backend_mod.normalizeSpotlightHeadWeights(self.allocator, aj.heads, sub_by_layer, num_qsa, h_q_global, head_wts);
        } else if (aj.use_sidecar) {
            const sh = &self.spotlight_head.?;
            const n_copy = @min(sh.head_weights.len, head_wts.len);
            @memcpy(head_wts[0..n_copy], sh.head_weights[0..n_copy]);
        } else {
            const first_si: usize = switch (aj.thinking) {
                .low => num_qsa - @max(@as(usize, 1), num_qsa / 3),
                .med => num_qsa / 2,
                .high, .max => 0,
            };
            const active_layers = num_qsa - first_si;
            const uniform_w: f32 = 1.0 / @as(f32, @floatFromInt(active_layers * h_q_global));
            @memset(head_wts[first_si * h_q_global ..], uniform_w);
        }

        const sub_active = try self.allocator.alloc(bool, w * num_qsa);
        errdefer self.allocator.free(sub_active);
        @memset(sub_active, false);

        const head_w_vas = try self.allocator.alloc(u64, w * num_qsa);
        errdefer self.allocator.free(head_w_vas);
        @memset(head_w_vas, 0);

        const head_inv_temp_vas = try self.allocator.alloc(u64, w * num_qsa);
        errdefer self.allocator.free(head_inv_temp_vas);
        @memset(head_inv_temp_vas, 0);

        const ctx_len = aj.ctx_tok_end - aj.ctx_tok_start;
        const lse_bytes = @as(usize, self.cfg.max_chunk) * h_q_local * @sizeOf(f32);
        const out_bytes_rank = try checkedSpotlightOutBytes(num_qsa, h_q_local, ctx_len, aj.capture_per_head);
        const hw_bytes_rank = num_qsa * h_q_local * @sizeOf(f32);

        var rank_lse_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var rank_out_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var rank_hw_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var rank_it_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        errdefer {
            for (0..w) |r| {
                if (rank_lse_bufs[r]) |b| self.device.freeMem(b);
                if (rank_out_bufs[r]) |b| self.device.freeMem(b);
                if (rank_hw_bufs[r]) |b| self.device.freeMem(b);
                if (rank_it_bufs[r]) |b| self.device.freeMem(b);
            }
        }

        var cap = types.Qwen4SpotlightCapture{
            .ctx_start = @intCast(aj.ctx_tok_start),
            .ctx_len = @intCast(ctx_len),
            .query_start = 0,
            .query_end = 0,
            .inv_q_total = 1.0,
            .per_head = aj.capture_per_head,
            .head_w_vas = head_w_vas,
            .head_inv_temp_vas = head_inv_temp_vas,
            .sub_active = sub_active,
            .num_qsa_layers = num_qsa,
            .target_slot_idx = aj.slot_idx,
        };

        for (0..w) |r| {
            const rk = self.rankAt(r);
            const lb = try self.device.allocMem(rk.dev_idx, lse_bytes, .host_pinned);
            rank_lse_bufs[r] = lb;
            cap.rank_lse_va[r] = lb.va;

            const ob = try self.device.allocMem(rk.dev_idx, out_bytes_rank, .host_pinned);
            rank_out_bufs[r] = ob;
            cap.rank_out_va[r] = ob.va;

            const head_base = r * h_q_local;
            if (!aj.capture_per_head) {
                const hb = try self.device.allocMem(rk.dev_idx, hw_bytes_rank, .host_pinned);
                rank_hw_bufs[r] = hb;
                const hb_ptr = hb.host_ptr orelse return error.OutOfMemory;
                const hb_f32: [*]f32 = @ptrCast(@alignCast(hb_ptr));
                for (0..num_qsa) |si| {
                    var active = false;
                    const dst_off = si * h_q_local;
                    for (0..h_q_local) |lh| {
                        const val = if (head_base + lh < h_q_global) head_wts[si * h_q_global + head_base + lh] else 0.0;
                        hb_f32[dst_off + lh] = val;
                        if (val != 0.0) active = true;
                    }
                    sub_active[r * num_qsa + si] = active;
                    head_w_vas[r * num_qsa + si] = hb.va + dst_off * @sizeOf(f32);
                }
            } else {
                for (0..num_qsa) |si| sub_active[r * num_qsa + si] = true;
            }
            if (aj.use_sidecar and self.spotlight_head.?.has_nonunit_temps) {
                const sh = &self.spotlight_head.?;
                const ib = try self.device.allocMem(rk.dev_idx, hw_bytes_rank, .host_pinned);
                rank_it_bufs[r] = ib;
                const ib_ptr = ib.host_ptr orelse return error.OutOfMemory;
                const ib_f32: [*]f32 = @ptrCast(@alignCast(ib_ptr));
                for (0..num_qsa) |si| {
                    const dst_off = si * h_q_local;
                    const src_it = sh.layerInvTemps(si);
                    for (0..h_q_local) |lh| {
                        ib_f32[dst_off + lh] = if (head_base + lh < src_it.len) src_it[head_base + lh] else 1.0;
                    }
                    head_inv_temp_vas[r * num_qsa + si] = ib.va + dst_off * @sizeOf(f32);
                }
            }
        }

        const q_scores = try self.allocator.alloc(backend_mod.SpotlightQueryScores, aj.queries.len);
        errdefer self.allocator.free(q_scores);

        var per_head_gathered: []f32 = &.{};
        errdefer if (per_head_gathered.len > 0) self.allocator.free(per_head_gathered);
        if (aj.capture_per_head and aj.use_sidecar and aj.num_lines > 0 and (w > 1 or h_q_local != h_q_global)) {
            const lh = std.math.mul(usize, num_qsa, h_q_global) catch return error.InvalidSpotlightRequest;
            const elems = std.math.mul(usize, lh, ctx_len) catch return error.InvalidSpotlightRequest;
            per_head_gathered = try self.allocator.alloc(f32, elems);
        }

        aj.num_qsa = num_qsa;
        aj.h_q_global = h_q_global;
        aj.h_q_local = h_q_local;
        aj.qsa_layer_indices = try qsa_layer_indices.toOwnedSlice(self.allocator);
        aj.head_wts = head_wts;
        aj.sub_active = sub_active;
        aj.head_w_vas = head_w_vas;
        aj.head_inv_temp_vas = head_inv_temp_vas;
        aj.rank_lse_bufs = rank_lse_bufs;
        aj.rank_out_bufs = rank_out_bufs;
        aj.rank_hw_bufs = rank_hw_bufs;
        aj.rank_it_bufs = rank_it_bufs;
        aj.per_head_gathered = per_head_gathered;
        aj.out_bytes_rank = out_bytes_rank;
        aj.est_pinned_bytes = std.math.mul(usize, out_bytes_rank, w) catch std.math.maxInt(usize);
        aj.q_scores = q_scores;
        aj.capture = cap;
    }

    fn advanceReadySpotlightPhases(self: *Qwen4Engine) !void {
        var any_scoring = false;
        for (self.active_spotlights.items) |aj| {
            if (aj.phase == .score_queries) {
                any_scoring = true;
                break;
            }
        }
        if (any_scoring) return;
        var i: usize = 0;
        while (i < self.active_spotlights.items.len) {
            const aj = self.active_spotlights.items[i];
            const sl = &self.slots[aj.slot_idx];
            if (aj.phase == .prefill_prefix and sl.processed_pos >= aj.prefix_tokens.len and !self.step_pipeline.isSlotPinned(aj.slot_idx)) {
                self.initActiveSpotlightScoringState(aj) catch |err| {
                    self.completeActiveSpotlightWithError(aj, err);
                    continue;
                };
                aj.phase = .score_queries;
                break;
            }
            i += 1;
        }
    }

    fn prepareActiveSpotlightQueryChunk(self: *Qwen4Engine, aj: *ActiveSpotlightJob) !void {
        const w: usize = @intCast(self.tp_world);
        const sl = &self.slots[aj.slot_idx];
        const prefix_len = aj.prefix_tokens.len;
        if (aj.query_idx == 0 and aj.query_pos == 0 and aj.queries.len > 1 and !aj.snaps_saved) {
            try self.drainInflightPrefill();
            for (0..w) |r| {
                const rk = self.rankAt(r);
                aj.rank_snaps[r] = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                    self.allocator,
                    self.device,
                    &self.w.mc,
                    rk.state_arena,
                    &rk.slots[sl.slot_idx],
                    prefix_len,
                );
            }
            aj.snaps_saved = true;
        }
        if (aj.query_pos == 0) {
            if (aj.query_idx > 0) {
                try self.drainInflightPrefill();
                self.truncateSequenceAllRanks(sl.slot_idx, prefix_len);
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try aj.rank_snaps[r].?.restoreToArenaSlot(self.device, rk.state_arena, &rk.slots[sl.slot_idx]);
                }
                sl.processed_pos = prefix_len;
            }
            const q_item = aj.queries[aj.query_idx];
            sl.history.items.len = prefix_len;
            try sl.history.appendSlice(self.allocator, q_item.tokens);
            sl.prompt_len = prefix_len + q_item.tokens.len;
            for (0..w) |r| {
                const ob_ptr = aj.rank_out_bufs[r].?.host_ptr orelse return error.OutOfMemory;
                @memset(ob_ptr[0..aj.out_bytes_rank], 0);
            }
            const q_end = q_item.resolvedEnd();
            aj.capture.?.query_start = @intCast(prefix_len + q_item.probe_start);
            aj.capture.?.query_end = @intCast(prefix_len + q_end);
            aj.capture.?.inv_q_total = 1.0 / @as(f32, @floatFromInt(q_end - q_item.probe_start));
            aj.capture.?.target_slot_idx = aj.slot_idx;
        }
    }

    fn completeActiveSpotlightWithError(self: *Qwen4Engine, aj: *ActiveSpotlightJob, err: anyerror) void {
        self.spotlight_results.append(self.allocator, .{ .job_id = aj.job_id, .err = err }) catch {};
        self.freeSequenceAllRanks(aj.slot_idx);
        const sl = &self.slots[aj.slot_idx];
        sl.in_use = false;
        sl.is_spotlight = false;
        sl.pending_cancel = false;
        sl.prompt_len = 0;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        for (self.active_spotlights.items, 0..) |cur, i| {
            if (cur == aj) {
                _ = self.active_spotlights.orderedRemove(i);
                break;
            }
        }
        self.freeActiveSpotlightJob(aj, true);
    }

    fn finishActiveSpotlightQueryChunk(self: *Qwen4Engine, aj: *ActiveSpotlightJob, chunk_len: usize) void {
        aj.query_pos += chunk_len;
        const q_item = aj.queries[aj.query_idx];
        if (aj.query_pos < q_item.tokens.len) return;

        const w: usize = @intCast(self.tp_world);
        const ctx_len = aj.ctx_tok_end - aj.ctx_tok_start;
        const qs = self.scoreSpotlightQueryBuffers(
            self.allocator,
            aj.use_sidecar,
            aj.capture_per_head,
            aj.per_head,
            aj.num_qsa,
            aj.h_q_global,
            aj.h_q_local,
            w,
            ctx_len,
            aj.num_lines,
            aj.line_entries,
            aj.line_weights,
            aj.qsa_layer_indices,
            aj.head_wts,
            &aj.rank_out_bufs,
            aj.per_head_gathered,
        ) catch |err| {
            self.completeActiveSpotlightWithError(aj, err);
            return;
        };
        aj.q_scores[aj.query_idx] = qs;
        aj.q_done += 1;
        aj.query_idx += 1;
        aj.query_pos = 0;

        if (aj.query_idx >= aj.queries.len) {
            const owned_scores = aj.q_scores;
            aj.q_scores = &.{};
            aj.q_done = 0;
            self.spotlight_results.append(self.allocator, .{
                .job_id = aj.job_id,
                .result = .{ .query_scores = owned_scores },
            }) catch {
                var tmp = backend_mod.SpotlightResult{ .query_scores = owned_scores };
                tmp.deinit(self.allocator);
            };
            self.freeSequenceAllRanks(aj.slot_idx);
            const sl = &self.slots[aj.slot_idx];
            sl.in_use = false;
            sl.is_spotlight = false;
            sl.pending_cancel = false;
            sl.prompt_len = 0;
            sl.processed_pos = 0;
            sl.generated_count = 0;
            for (self.active_spotlights.items, 0..) |cur, i| {
                if (cur == aj) {
                    _ = self.active_spotlights.orderedRemove(i);
                    break;
                }
            }
            self.freeActiveSpotlightJob(aj, true);
        }
    }

    fn scoreSpotlightQueryBuffers(
        self: *const Qwen4Engine,
        allocator: std.mem.Allocator,
        use_sidecar: bool,
        capture_per_head: bool,
        req_per_head: bool,
        num_qsa: usize,
        h_q_global: usize,
        h_q_local: usize,
        w: usize,
        ctx_len: usize,
        num_lines: usize,
        line_entries: []const backend_mod.SpotlightTokenLineEntry,
        line_weights: []const backend_mod.SpotlightTokenLineWeight,
        qsa_layer_indices: []const u32,
        head_wts: []const f32,
        rank_out_bufs: *const [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf,
        per_head_gathered: []f32,
    ) !backend_mod.SpotlightQueryScores {
        if (capture_per_head and !req_per_head and use_sidecar) {
            const sh = &self.spotlight_head.?;
            const gathered: []const f32 = if (per_head_gathered.len > 0) blk: {
                @memset(per_head_gathered, 0.0);
                for (0..num_qsa) |si| {
                    for (0..w) |r| {
                        const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[r].?.host_ptr.?));
                        const head_base = r * h_q_local;
                        const n_copy_h = if (head_base < h_q_global) @min(h_q_local, h_q_global - head_base) else 0;
                        if (n_copy_h > 0) {
                            const src_off = si * h_q_local * ctx_len;
                            const dst_off = (si * h_q_global + head_base) * ctx_len;
                            @memcpy(per_head_gathered[dst_off .. dst_off + n_copy_h * ctx_len], ob_f32[src_off .. src_off + n_copy_h * ctx_len]);
                        }
                    }
                }
                break :blk per_head_gathered;
            } else blk: {
                const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[0].?.host_ptr.?));
                break :blk ob_f32[0 .. num_qsa * h_q_global * ctx_len];
            };
            const scored = try sh.scoreTokensAndLines(allocator, gathered, ctx_len, num_lines, line_entries, line_weights);
            return .{ .token_scores = scored.token_scores, .line_scores = scored.line_scores };
        }
        if (req_per_head) {
            const token_scores = try allocator.alloc(f32, ctx_len);
            errdefer allocator.free(token_scores);
            @memset(token_scores, 0.0);
            const n_emit = num_qsa * @min(w * h_q_local, h_q_global);
            const head_scores = try allocator.alloc(backend_mod.SpotlightHeadScores, n_emit);
            var h_done: usize = 0;
            errdefer {
                for (head_scores[0..h_done]) |hs| allocator.free(hs.token_scores);
                allocator.free(head_scores);
            }
            for (0..num_qsa) |si| {
                const layer_idx = qsa_layer_indices[si];
                for (0..w) |r| {
                    const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[r].?.host_ptr.?));
                    const head_base = r * h_q_local;
                    for (0..h_q_local) |lh| {
                        const global_h = head_base + lh;
                        if (global_h >= h_q_global) continue;
                        const src_off = (si * h_q_local + lh) * ctx_len;
                        const h_buf = try allocator.alloc(f32, ctx_len);
                        @memcpy(h_buf, ob_f32[src_off .. src_off + ctx_len]);
                        if (per_head_gathered.len > 0) {
                            const dst_off = (si * h_q_global + global_h) * ctx_len;
                            @memcpy(per_head_gathered[dst_off .. dst_off + ctx_len], h_buf);
                        }
                        const wt = head_wts[si * h_q_global + global_h];
                        if (wt != 0.0) {
                            for (0..ctx_len) |ti| {
                                token_scores[ti] += h_buf[ti] * wt;
                            }
                        }
                        head_scores[h_done] = .{
                            .layer = layer_idx,
                            .head = @intCast(global_h),
                            .token_scores = h_buf,
                        };
                        h_done += 1;
                    }
                }
            }
            var line_scores: []f32 = &.{};
            if (use_sidecar and num_lines > 0) {
                const sh = &self.spotlight_head.?;
                if (sh.mlp_hidden > 0) {
                    const gathered: []const f32 = if (per_head_gathered.len > 0)
                        per_head_gathered
                    else blk: {
                        const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[0].?.host_ptr.?));
                        break :blk ob_f32[0 .. num_qsa * h_q_global * ctx_len];
                    };
                    const scored = try sh.scoreTokensAndLines(allocator, gathered, ctx_len, num_lines, line_entries, line_weights);
                    allocator.free(scored.token_scores);
                    line_scores = scored.line_scores;
                } else {
                    line_scores = try sh.calibrateWeightedLines(allocator, token_scores, num_lines, line_entries, line_weights);
                }
            }
            return .{ .token_scores = token_scores, .line_scores = line_scores, .head_scores = head_scores[0..h_done] };
        }
        const token_scores = try allocator.alloc(f32, ctx_len);
        errdefer allocator.free(token_scores);
        @memset(token_scores, 0.0);
        for (0..w) |r| {
            const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[r].?.host_ptr.?));
            for (0..ctx_len) |ti| {
                token_scores[ti] += ob_f32[ti];
            }
        }
        var line_scores: []f32 = &.{};
        if (use_sidecar and num_lines > 0) {
            const sh = &self.spotlight_head.?;
            line_scores = try sh.calibrateWeightedLines(allocator, token_scores, num_lines, line_entries, line_weights);
        }
        return .{ .token_scores = token_scores, .line_scores = line_scores };
    }

    pub fn spotlightScore(
        self: *Qwen4Engine,
        allocator: std.mem.Allocator,
        req: backend_mod.SpotlightRequest,
    ) anyerror!backend_mod.SpotlightResult {
        if (self.hasActiveWork()) return error.EngineBusy;
        try self.validateSpotlightRequest(req);
        const prefix_len = req.prefix_tokens.len;

        const w: usize = @intCast(self.tp_world);
        const h_q_global: usize = self.w.mc.num_attention_heads;
        const h_q_local: usize = self.w.sh.h_q_local;
        if (h_q_local == 0) return error.SpotlightNotSupported;

        // Collect QSA sub-layer -> full-layer index mapping.
        var qsa_layer_indices = std.ArrayList(u32).empty;
        defer qsa_layer_indices.deinit(allocator);
        for (self.w.layers, 0..) |lw, li| {
            if (lw.attn == .qsa) {
                if (lw.sub_idx >= qsa_layer_indices.items.len) {
                    try qsa_layer_indices.resize(allocator, lw.sub_idx + 1);
                }
                qsa_layer_indices.items[lw.sub_idx] = @intCast(li);
            }
        }
        const num_qsa: usize = qsa_layer_indices.items.len;
        if (num_qsa == 0) return error.SpotlightNotSupported;

        const use_sidecar = (self.spotlight_head != null and req.heads.len == 0);
        const ctx_len = req.ctx_tok_end - req.ctx_tok_start;
        const sidecar_needs_per_head = (use_sidecar and
            self.spotlight_head.?.mlp_hidden > 0 and
            req.num_lines > 0);
        const capture_per_head = req.per_head or sidecar_needs_per_head;

        const head_wts = try allocator.alloc(f32, num_qsa * h_q_global);
        defer allocator.free(head_wts);
        @memset(head_wts, 0.0);

        if (req.heads.len > 0) {
            const sub_by_layer = try allocator.alloc(?usize, self.w.layers.len);
            defer allocator.free(sub_by_layer);
            @memset(sub_by_layer, null);
            for (self.w.layers, 0..) |lw, li| {
                if (lw.attn == .qsa) sub_by_layer[li] = lw.sub_idx;
            }
            try backend_mod.normalizeSpotlightHeadWeights(allocator, req.heads, sub_by_layer, num_qsa, h_q_global, head_wts);
        } else if (use_sidecar) {
            const sh = &self.spotlight_head.?;
            const n_copy = @min(sh.head_weights.len, head_wts.len);
            @memcpy(head_wts[0..n_copy], sh.head_weights[0..n_copy]);
        } else {
            const first_si: usize = switch (req.thinking) {
                .low => num_qsa - @max(@as(usize, 1), num_qsa / 3),
                .med => num_qsa / 2,
                .high, .max => 0,
            };
            const active_layers = num_qsa - first_si;
            const uniform_w: f32 = 1.0 / @as(f32, @floatFromInt(active_layers * h_q_global));
            @memset(head_wts[first_si * h_q_global ..], uniform_w);
        }

        const sub_active = try allocator.alloc(bool, w * num_qsa);
        defer allocator.free(sub_active);
        @memset(sub_active, false);

        const head_w_vas = try allocator.alloc(u64, w * num_qsa);
        defer allocator.free(head_w_vas);
        @memset(head_w_vas, 0);

        const head_inv_temp_vas = try allocator.alloc(u64, w * num_qsa);
        defer allocator.free(head_inv_temp_vas);
        @memset(head_inv_temp_vas, 0);

        var capture = types.Qwen4SpotlightCapture{
            .ctx_start = @intCast(req.ctx_tok_start),
            .ctx_len = @intCast(ctx_len),
            .query_start = 0,
            .query_end = 0,
            .inv_q_total = 1.0,
            .per_head = capture_per_head,
            .head_w_vas = head_w_vas,
            .head_inv_temp_vas = head_inv_temp_vas,
            .sub_active = sub_active,
            .num_qsa_layers = num_qsa,
        };

        const lse_bytes = @as(usize, self.cfg.max_chunk) * h_q_local * @sizeOf(f32);
        const out_bytes_rank = try checkedSpotlightOutBytes(num_qsa, h_q_local, ctx_len, capture_per_head);
        const hw_bytes_rank = num_qsa * h_q_local * @sizeOf(f32);

        var gpu_drained = true;
        var rank_lse_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var rank_out_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var rank_hw_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var rank_it_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        defer if (gpu_drained) {
            for (0..w) |r| {
                if (rank_lse_bufs[r]) |b| self.device.freeMem(b);
                if (rank_out_bufs[r]) |b| self.device.freeMem(b);
                if (rank_hw_bufs[r]) |b| self.device.freeMem(b);
                if (rank_it_bufs[r]) |b| self.device.freeMem(b);
            }
        };

        for (0..w) |r| {
            const rk = self.rankAt(r);
            const lb = try self.device.allocMem(rk.dev_idx, lse_bytes, .host_pinned);
            rank_lse_bufs[r] = lb;
            capture.rank_lse_va[r] = lb.va;

            const ob = try self.device.allocMem(rk.dev_idx, out_bytes_rank, .host_pinned);
            rank_out_bufs[r] = ob;
            capture.rank_out_va[r] = ob.va;

            const head_base = r * h_q_local;
            if (!capture_per_head) {
                const hb = try self.device.allocMem(rk.dev_idx, hw_bytes_rank, .host_pinned);
                rank_hw_bufs[r] = hb;
                const hb_ptr = hb.host_ptr orelse return error.OutOfMemory;
                const hb_f32: [*]f32 = @ptrCast(@alignCast(hb_ptr));
                for (0..num_qsa) |si| {
                    var active = false;
                    const dst_off = si * h_q_local;
                    for (0..h_q_local) |lh| {
                        const val = if (head_base + lh < h_q_global) head_wts[si * h_q_global + head_base + lh] else 0.0;
                        hb_f32[dst_off + lh] = val;
                        if (val != 0.0) active = true;
                    }
                    sub_active[r * num_qsa + si] = active;
                    head_w_vas[r * num_qsa + si] = hb.va + dst_off * @sizeOf(f32);
                }
            } else {
                for (0..num_qsa) |si| {
                    sub_active[r * num_qsa + si] = true;
                }
            }
            if (use_sidecar and self.spotlight_head.?.has_nonunit_temps) {
                const sh = &self.spotlight_head.?;
                const ib = try self.device.allocMem(rk.dev_idx, hw_bytes_rank, .host_pinned);
                rank_it_bufs[r] = ib;
                const ib_ptr = ib.host_ptr orelse return error.OutOfMemory;
                const ib_f32: [*]f32 = @ptrCast(@alignCast(ib_ptr));
                for (0..num_qsa) |si| {
                    const dst_off = si * h_q_local;
                    const src_it = sh.layerInvTemps(si);
                    for (0..h_q_local) |lh| {
                        ib_f32[dst_off + lh] = if (head_base + lh < src_it.len) src_it[head_base + lh] else 1.0;
                    }
                    head_inv_temp_vas[r * num_qsa + si] = ib.va + dst_off * @sizeOf(f32);
                }
            }
        }

        // Acquire an idle slot and zero all recurrent/KV state cleanly.
        var free_slot: ?*types.Qwen4SeqSlot = null;
        for (self.slots) |*sl| {
            if (!sl.in_use and !self.step_pipeline.isSlotPinned(sl.slot_idx)) {
                free_slot = sl;
                break;
            }
        }
        const sl = free_slot orelse return error.EngineBusy;
        capture.target_slot_idx = sl.slot_idx;
        try self.drainInflightPrefill();
        try self.zeroSlotState(sl);
        defer if (gpu_drained) self.freeSequenceAllRanks(sl.slot_idx);

        sl.history.clearRetainingCapacity();
        try sl.history.appendSlice(self.allocator, req.prefix_tokens);
        sl.mrope_pos = &.{};
        sl.vis_emb = &.{};
        sl.vis_dst_pos = &.{};
        sl.rope_delta = 0;
        sl.in_use = true;
        defer if (gpu_drained) {
            sl.in_use = false;
        };
        sl.prompt_len = prefix_len;
        sl.processed_pos = 0;
        sl.generated_count = 0;

        self.spotlight = null;
        defer self.spotlight = null;
        errdefer {
            self.drainInflightPrefill() catch {
                gpu_drained = false;
            };
        }

        var dummy_out = [_]u32{0};
        // Phase 1: Prefill shared prefix tokens ONCE for all questions.
        while (sl.processed_pos < prefix_len) {
            const chunk = @min(@as(usize, self.cfg.max_chunk), prefix_len - sl.processed_pos);
            if (self.kv_pager) |_| {
                const cur_blks = (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (sl.processed_pos + chunk + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try self.ensureKvBudgetExcludingPrefix(need, sl.slot_idx, &.{});
                    if (!ok) return error.OutOfMemory;
                }
            }
            const item = types.BatchSeqItem{
                .sl = sl,
                .tokens = req.prefix_tokens[sl.processed_pos .. sl.processed_pos + chunk],
                .pos_start = @intCast(sl.processed_pos),
                .do_sample = false,
                .is_decode = false,
                .sampling = .{},
            };
            try self.forwardBatch(&.{item}, &dummy_out);
            sl.processed_pos += chunk;
            self.total_prefill_tokens_computed += chunk;
        }
        try self.drainInflightPrefill();

        var rank_snaps: [abi.HIX2_TP_MAX_WORLD]?weights.Qwen4PrefixSnapshot = @splat(null);
        defer {
            for (0..w) |r| {
                if (rank_snaps[r]) |*sn| sn.deinit(allocator);
            }
        }
        if (req.queries.len > 1) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                rank_snaps[r] = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                    allocator,
                    self.device,
                    &self.w.mc,
                    rk.state_arena,
                    &rk.slots[sl.slot_idx],
                    prefix_len,
                );
            }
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

        var per_head_gathered: []f32 = &.{};
        defer if (per_head_gathered.len > 0) allocator.free(per_head_gathered);
        if (capture_per_head and use_sidecar and req.num_lines > 0 and (w > 1 or h_q_local != h_q_global)) {
            per_head_gathered = try allocator.alloc(f32, num_qsa * h_q_global * ctx_len);
        }

        // Phase 2: Evaluate each question against the shared prefix KV state (0 decode tokens).
        self.spotlight = &capture;
        for (req.queries, 0..) |q_item, qi| {
            if (qi > 0) {
                self.truncateSequenceAllRanks(sl.slot_idx, prefix_len);
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try rank_snaps[r].?.restoreToArenaSlot(self.device, rk.state_arena, &rk.slots[sl.slot_idx]);
                }
                sl.processed_pos = prefix_len;
            }
            sl.history.items.len = prefix_len;
            try sl.history.appendSlice(self.allocator, q_item.tokens);
            sl.prompt_len = prefix_len + q_item.tokens.len;

            for (0..w) |r| {
                const ob_ptr = rank_out_bufs[r].?.host_ptr orelse return error.OutOfMemory;
                @memset(ob_ptr[0..out_bytes_rank], 0);
            }

            const q_end = q_item.resolvedEnd();
            capture.query_start = @intCast(prefix_len + q_item.probe_start);
            capture.query_end = @intCast(prefix_len + q_end);
            capture.inv_q_total = 1.0 / @as(f32, @floatFromInt(q_end - q_item.probe_start));

            var q_off: usize = 0;
            while (q_off < q_item.tokens.len) {
                const chunk = @min(@as(usize, self.cfg.max_chunk), q_item.tokens.len - q_off);
                if (self.kv_pager) |_| {
                    const cur_blks = (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                    const end_blks = (sl.processed_pos + chunk + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                    const need = end_blks -| cur_blks;
                    if (need > 0) {
                        const ok = try self.ensureKvBudgetExcludingPrefix(need, sl.slot_idx, &.{});
                        if (!ok) return error.OutOfMemory;
                    }
                }
                const item = types.BatchSeqItem{
                    .sl = sl,
                    .tokens = q_item.tokens[q_off .. q_off + chunk],
                    .pos_start = @intCast(prefix_len + q_off),
                    .do_sample = false,
                    .is_decode = false,
                    .sampling = .{},
                };
                try self.forwardBatch(&.{item}, &dummy_out);
                q_off += chunk;
                sl.processed_pos += chunk;
                self.total_prefill_tokens_computed += chunk;
            }
            try self.drainInflightPrefill();

            if (capture_per_head and !req.per_head and use_sidecar) {
                const sh = &self.spotlight_head.?;
                const gathered: []const f32 = if (per_head_gathered.len > 0) blk: {
                    @memset(per_head_gathered, 0.0);
                    for (0..num_qsa) |si| {
                        for (0..w) |r| {
                            const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[r].?.host_ptr.?));
                            const head_base = r * h_q_local;
                            const n_copy_h = if (head_base < h_q_global) @min(h_q_local, h_q_global - head_base) else 0;
                            if (n_copy_h > 0) {
                                const src_off = si * h_q_local * ctx_len;
                                const dst_off = (si * h_q_global + head_base) * ctx_len;
                                @memcpy(per_head_gathered[dst_off .. dst_off + n_copy_h * ctx_len], ob_f32[src_off .. src_off + n_copy_h * ctx_len]);
                            }
                        }
                    }
                    break :blk per_head_gathered;
                } else blk: {
                    const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[0].?.host_ptr.?));
                    break :blk ob_f32[0 .. num_qsa * h_q_global * ctx_len];
                };
                const scored = try sh.scoreTokensAndLines(
                    allocator,
                    gathered,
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
                const n_emit = num_qsa * @min(w * h_q_local, h_q_global);
                const head_scores = try allocator.alloc(backend_mod.SpotlightHeadScores, n_emit);
                var h_done: usize = 0;
                errdefer {
                    for (head_scores[0..h_done]) |hs| allocator.free(hs.token_scores);
                    allocator.free(head_scores);
                }
                for (0..num_qsa) |si| {
                    const layer_idx = qsa_layer_indices.items[si];
                    for (0..w) |r| {
                        const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[r].?.host_ptr.?));
                        const head_base = r * h_q_local;
                        for (0..h_q_local) |lh| {
                            const global_h = head_base + lh;
                            if (global_h >= h_q_global) continue;
                            const src_off = (si * h_q_local + lh) * ctx_len;
                            const h_buf = try allocator.alloc(f32, ctx_len);
                            @memcpy(h_buf, ob_f32[src_off .. src_off + ctx_len]);
                            if (per_head_gathered.len > 0) {
                                const dst_off = (si * h_q_global + global_h) * ctx_len;
                                @memcpy(per_head_gathered[dst_off .. dst_off + ctx_len], h_buf);
                            }
                            const wt = head_wts[si * h_q_global + global_h];
                            if (wt != 0.0) {
                                for (0..ctx_len) |ti| {
                                    token_scores[ti] += h_buf[ti] * wt;
                                }
                            }
                            head_scores[h_done] = .{
                                .layer = layer_idx,
                                .head = @intCast(global_h),
                                .token_scores = h_buf,
                            };
                            h_done += 1;
                        }
                    }
                }
                var line_scores: []f32 = &.{};
                if (use_sidecar and req.num_lines > 0) {
                    const sh = &self.spotlight_head.?;
                    if (sh.mlp_hidden > 0) {
                        const gathered: []const f32 = if (per_head_gathered.len > 0)
                            per_head_gathered
                        else blk: {
                            const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[0].?.host_ptr.?));
                            break :blk ob_f32[0 .. num_qsa * h_q_global * ctx_len];
                        };
                        const scored = try sh.scoreTokensAndLines(
                            allocator,
                            gathered,
                            ctx_len,
                            req.num_lines,
                            req.line_entries,
                            req.line_weights,
                        );
                        allocator.free(scored.token_scores);
                        line_scores = scored.line_scores;
                    } else {
                        line_scores = try sh.calibrateWeightedLines(
                            allocator,
                            token_scores,
                            req.num_lines,
                            req.line_entries,
                            req.line_weights,
                        );
                    }
                }
                q_scores[qi] = .{ .token_scores = token_scores, .line_scores = line_scores, .head_scores = head_scores[0..h_done] };
            } else {
                const token_scores = try allocator.alloc(f32, ctx_len);
                errdefer allocator.free(token_scores);
                @memset(token_scores, 0.0);
                for (0..w) |r| {
                    const ob_f32: [*]const f32 = @ptrCast(@alignCast(rank_out_bufs[r].?.host_ptr.?));
                    for (0..ctx_len) |ti| {
                        token_scores[ti] += ob_f32[ti];
                    }
                }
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

    fn ensureLogprobsScratch(self: *Qwen4Engine) ![]f32 {
        const vocab_size: usize = @intCast(self.w.mc.vocab_size);
        if (self.tp_world > 1 and self.host_tp_logits.len >= vocab_size) {
            return self.host_tp_logits[0..vocab_size];
        }
        if (self.host_logprobs_logits.len < vocab_size) {
            const buf = try self.allocator.alloc(f32, vocab_size);
            if (self.host_logprobs_logits.len > 0) self.allocator.free(self.host_logprobs_logits);
            self.host_logprobs_logits = buf;
        }
        return self.host_logprobs_logits[0..vocab_size];
    }

    /// Evaluates exact teacher-forced prompt logprobs (and optional generated completion tokens)
    /// over `prompt_tokens` using an isolated idle KV slot so active decode slots and radix cache
    /// are never modified. Works uniformly for HI2 v7 and FITQ 2.0 on TP=1 and TP>1.
    pub fn evalPromptLogprobs(
        self: *Qwen4Engine,
        allocator: std.mem.Allocator,
        prompt_tokens: []const u32,
        top_k: u32,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) anyerror!backend_mod.PromptLogprobsResult {
        if (self.hasActiveWork()) return error.EngineBusy;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;

        const w: usize = @intCast(self.tp_world);
        const vocab_size: usize = @intCast(self.w.mc.vocab_size);
        const softcap: f32 = self.w.mc.final_logit_softcapping;
        const max_s: usize = @max(@as(usize, 1), @as(usize, self.cfg.max_active_seqs));
        const chunk_cap: usize = @max(@as(usize, 1), @as(usize, self.cfg.max_chunk));

        var free_slot: ?*types.Qwen4SeqSlot = null;
        for (self.slots) |*sl| {
            if (!sl.in_use and !self.step_pipeline.isSlotPinned(sl.slot_idx)) {
                free_slot = sl;
                break;
            }
        }
        const sl = free_slot orelse return error.EngineBusy;
        try self.drainInflightPrefill();
        try self.zeroSlotState(sl);
        sl.history.clearRetainingCapacity();
        try sl.history.appendSlice(self.allocator, prompt_tokens);
        sl.mrope_pos = &.{};
        sl.vis_emb = &.{};
        sl.vis_dst_pos = &.{};
        sl.rope_delta = 0;
        sl.in_use = true;
        sl.prompt_len = prompt_tokens.len;
        sl.processed_pos = 0;
        defer {
            self.syncComputeQueue() catch {};
            self.freeSequenceAllRanks(sl.slot_idx);
            sl.in_use = false;
            sl.cached_prefix_len = 0;
            sl.cached_prompt_tokens = 0;
        }

        const logits_buf = try self.ensureLogprobsScratch();
        const positions = try allocator.alloc(?backend_mod.PromptLogprobPos, prompt_tokens.len);
        @memset(positions, null);
        errdefer {
            for (positions) |po| {
                if (po) |p| if (p.top.len > 0) allocator.free(p.top);
            }
            allocator.free(positions);
        }

        var comp_toks = std.ArrayList(u32).empty;
        errdefer comp_toks.deinit(allocator);
        var comp_lps = std.ArrayList(?backend_mod.PromptLogprobPos).empty;
        errdefer {
            for (comp_lps.items) |po| {
                if (po) |p| if (p.top.len > 0) allocator.free(p.top);
            }
            comp_lps.deinit(allocator);
        }
        var finish_reason: []const u8 = if (sampling.max_tokens == 0) "length" else "stop";

        var pos: usize = 0;
        while (pos < prompt_tokens.len) {
            const chunk_len = @min(chunk_cap, prompt_tokens.len - pos);
            if (self.kv_pager) |_| {
                const cur_blks = (pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (pos + chunk_len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try self.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok) return error.EngineBusy;
                    try self.ensureRangeAllRanks(sl.slot_idx, pos, chunk_len);
                }
            }

            var dummy_out: [1]u32 = .{0};
            const item = [_]types.BatchSeqItem{.{
                .sl = sl,
                .tokens = prompt_tokens[pos .. pos + chunk_len],
                .pos_start = @intCast(pos),
                .do_sample = false,
                .is_decode = false,
                .sampling = .{},
            }};
            try forward.forwardBatch(self, &item, &dummy_out);
            try self.syncComputeQueue();
            sl.processed_pos = pos + chunk_len;

            var sub_off: usize = 0;
            while (sub_off < chunk_len) {
                const abs_start = pos + sub_off;
                // Skip the final prompt token if no completion token is requested.
                const need_last = (sampling.max_tokens > 0);
                if (!need_last and abs_start + 1 >= prompt_tokens.len) break;
                const rem_in_chunk = chunk_len - sub_off;
                const sub_n = @min(max_s, rem_in_chunk);
                try forward.submitRangeLmHead(self, @intCast(sub_off), @intCast(sub_n), w);
                for (0..sub_n) |s_idx| {
                    const abs_pos = abs_start + s_idx;
                    if (abs_pos + 1 < prompt_tokens.len) {
                        try self.copyOutFullLogits(logits_buf[0..vocab_size], s_idx);
                        const target_tok = prompt_tokens[abs_pos + 1];
                        positions[abs_pos + 1] = try sampling_util.computeLogprobAndTopK(
                            allocator,
                            logits_buf[0..vocab_size],
                            target_tok,
                            top_k,
                            softcap,
                        );
                    } else if (abs_pos == prompt_tokens.len - 1 and sampling.max_tokens > 0) {
                        try self.copyOutFullLogits(logits_buf[0..vocab_size], s_idx);
                        const rand_u: f64 = sampling_util.randU01FromSeed(sampling.seed, 0);
                        const next_tok = sampling_util.sampleFromLogits(logits_buf[0..vocab_size], sampling, softcap, rand_u);
                        try comp_toks.append(allocator, next_tok);
                        if (sampling.logprobs) {
                            const clp = try sampling_util.computeLogprobAndTopK(
                                allocator,
                                logits_buf[0..vocab_size],
                                next_tok,
                                sampling.top_logprobs,
                                softcap,
                            );
                            try comp_lps.append(allocator, clp);
                        }
                        if (self.eos.contains(eos_token_id, next_tok)) {
                            finish_reason = "stop";
                        } else if (comp_toks.items.len >= sampling.max_tokens or prompt_tokens.len + comp_toks.items.len >= self.cfg.max_seq_len) {
                            finish_reason = "length";
                        }
                    }
                }
                sub_off += sub_n;
            }
            pos += chunk_len;
        }

        // Optional autoregressive continuation when max_tokens > 1.
        while (comp_toks.items.len > 0 and comp_toks.items.len < sampling.max_tokens) {
            const last_tok = comp_toks.items[comp_toks.items.len - 1];
            if (self.eos.contains(eos_token_id, last_tok)) {
                finish_reason = "stop";
                break;
            }
            const cur_pos = prompt_tokens.len + comp_toks.items.len - 1;
            if (cur_pos + 1 >= self.cfg.max_seq_len) {
                finish_reason = "length";
                break;
            }
            if (self.kv_pager) |_| {
                const cur_blks = (cur_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (cur_pos + 1 + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try self.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok) return error.EngineBusy;
                    try self.ensureRangeAllRanks(sl.slot_idx, cur_pos, 1);
                }
            }
            const tok_in = [_]u32{last_tok};
            var tok_out: [1]u32 = .{0};
            const item = [_]types.BatchSeqItem{.{
                .sl = sl,
                .tokens = &tok_in,
                .pos_start = @intCast(cur_pos),
                .do_sample = true,
                .is_decode = true,
                .sampling = .{
                    .max_tokens = sampling.max_tokens,
                    .temperature = sampling.temperature,
                    .top_p = sampling.top_p,
                    .top_k = sampling.top_k,
                    .seed = sampling.seed,
                    .logprobs = true, // skip megakernel so scratch.logits holds row 0
                },
            }};
            try forward.forwardBatch(self, &item, &tok_out);
            try self.syncComputeQueue();
            sl.processed_pos = cur_pos + 1;
            try self.copyOutFullLogits(logits_buf[0..vocab_size], 0);
            const rand_u: f64 = sampling_util.randU01FromSeed(sampling.seed, comp_toks.items.len);
            const next_tok = sampling_util.sampleFromLogits(logits_buf[0..vocab_size], sampling, softcap, rand_u);
            try comp_toks.append(allocator, next_tok);
            try sl.history.append(self.allocator, next_tok);
            if (sampling.logprobs) {
                const clp = try sampling_util.computeLogprobAndTopK(
                    allocator,
                    logits_buf[0..vocab_size],
                    next_tok,
                    sampling.top_logprobs,
                    softcap,
                );
                try comp_lps.append(allocator, clp);
            }
            if (self.eos.contains(eos_token_id, next_tok)) {
                finish_reason = "stop";
                break;
            }
            if (comp_toks.items.len >= sampling.max_tokens) {
                finish_reason = "length";
                break;
            }
        }

        return .{
            .positions = positions,
            .completion_tokens = try comp_toks.toOwnedSlice(allocator),
            .completion_logprobs = try comp_lps.toOwnedSlice(allocator),
            .finish_reason = finish_reason,
        };
    }
};

test "Qwen4Engine.nextPrefillCheckpoint preserves t256/end_boundary and avoids mixed tiny stride splits" {
    var eng: Qwen4Engine = undefined;
    eng.cfg = .{ .max_chunk = 576 };

    var sl: types.Qwen4SeqSlot = .{
        .slot_idx = 0,
        .in_use = true,
        .prompt_len = 3998,
        .processed_pos = 0,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    // stride = max(2048, 4 * 576) = 2304
    try std.testing.expectEqual(@as(?usize, 2304), eng.nextPrefillCheckpoint(&sl, false));

    // When mixed and stride is <= 32 tokens away, skip stride split and advance to t256 (3584)
    sl.processed_pos = 2270;
    try std.testing.expectEqual(@as(?usize, 2304), eng.nextPrefillCheckpoint(&sl, true));
    sl.processed_pos = 2272;
    try std.testing.expectEqual(@as(?usize, 3584), eng.nextPrefillCheckpoint(&sl, true));

    // t256 is preserved (critical for multi-turn agentic radix hits) and end_boundary=3984
    sl.processed_pos = 2304;
    try std.testing.expectEqual(@as(?usize, 3584), eng.nextPrefillCheckpoint(&sl, false));
    sl.processed_pos = 3584;
    try std.testing.expectEqual(@as(?usize, 3984), eng.nextPrefillCheckpoint(&sl, false));
    sl.processed_pos = 3984;
    try std.testing.expectEqual(@as(?usize, null), eng.nextPrefillCheckpoint(&sl, false));
}

test "Qwen4Engine.shouldCapturePrefillCheckpoint skips synchronous host D2H snaps when vram_snap is unavailable" {
    var eng: Qwen4Engine = undefined;
    eng.cfg = .{ .max_chunk = 1088 };
    eng.vram_snap = null;
    eng.peer_ranks = &.{};
    eng.w = undefined;
    eng.w.mc = .{};

    var sl: types.Qwen4SeqSlot = .{
        .slot_idx = 0,
        .in_use = true,
        .prompt_len = 26,
        .processed_pos = 16,
        .cached_prefix_len = 0,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    try std.testing.expect(!eng.shouldCapturePrefillCheckpoint(&sl, false));
    try std.testing.expect(!eng.shouldCapturePrefillCheckpoint(&sl, true));
    sl.prompt_len = 32;
    sl.processed_pos = 32;
    try std.testing.expect(!eng.shouldCapturePrefillCheckpoint(&sl, true));
    eng.vram_snap = .{
        .pool_buf = undefined,
        .descs_buf = undefined,
        .slot_stride = 0,
        .descs_per_slot = 0,
        .num_slots = 4,
        .max_comp_bytes = weights.Qwen4PrefixSnapshot.compBytesForPrefix(&eng.w.mc, sl.processed_pos),
        .ring_cap = 0,
    };
    try std.testing.expect(eng.shouldCapturePrefillCheckpoint(&sl, true));
    if (eng.vram_snap.?.max_comp_bytes > 0) {
        eng.vram_snap.?.max_comp_bytes -= 1;
        try std.testing.expect(!eng.shouldCapturePrefillCheckpoint(&sl, true));
    }
}

test "Qwen4Engine capability gates respect comptime TP and HI2 v6 ABI flags" {
    var mc_v5: model_config.ModelConfig = .{};
    mc_v5.quant_format = .hi2_v5_0;
    mc_v5.num_experts_per_tok = 8;

    var mc_v6: model_config.ModelConfig = .{};
    mc_v6.quant_format = .hi2_v6_1;
    mc_v6.num_experts_per_tok = 8;

    try std.testing.expect(Qwen4Engine.supportsQuantForMegakernel(&mc_v5));
    try std.testing.expectEqual(Qwen4Engine.MEGA_SUPPORTS_HI2_V6, Qwen4Engine.supportsQuantForMegakernel(&mc_v6));

    // Verify-megakernel unique-expert guard checks activeMoeTopk() * m_tokens <= 96
    var eng: Qwen4Engine = undefined;
    eng.cfg = .{ .enable_megakernel = true, .max_chunk = 256, .qsa_ws_indexer_budget_override = 0 };
    eng.tp_world = 1;
    eng.tp_group = null;
    eng.pp_stage = null;
    eng.w = undefined;
    eng.w.mc = mc_v6;
    eng.w.mc.moe_topk_override = 16;
    eng.w.vocab_lm_head = null;
    eng.w.expert_pager = null;
    eng.qsa_ws = null;
    eng.steer = null;
    eng.dflash2 = null;
    eng.mtp = null;
    eng.verify_mega_worker = @import("megakernel.zig").Qwen4VerifyMegaWorker{
        .allocator = std.testing.allocator,
        .device = undefined,
        .q = undefined,
        .worker_sig = undefined,
        .verify_k = std.mem.zeroes(@import("../../hal/hal.zig").KernelDesc),
        .mega_ctas = 1,
        .pkt_buf = undefined,
        .mega_arena = undefined,
        .barrier_ctr_slice = undefined,
        .barrier_gen_slice = undefined,
        .state_slice = undefined,
    };
    const sl_ok: types.Qwen4SeqSlot = .{
        .slot_idx = 0,
        .in_use = true,
        .prompt_len = 1,
        .processed_pos = 1,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    try std.testing.expect(eng.supportsMegakernelModel());
    try std.testing.expect(eng.supportsVerifyMegakernelForSlot(&sl_ok, 6)); // 16 * 6 == 96 <= 96
    try std.testing.expect(!eng.supportsVerifyMegakernelForSlot(&sl_ok, 7)); // 16 * 7 == 112 > 96
}

test "Qwen4Engine.slotVerifyMegaEligible gates multimodal mRoPE table and rope_delta" {
    var mrope_tbl: [12]u32 = @splat(0); // 4 tokens
    var sl = types.Qwen4SeqSlot{
        .prompt_len = 4,
        .processed_pos = 4,
        .rope_delta = 0,
        .mrope_pos = &mrope_tbl,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    try std.testing.expect(Qwen4Engine.slotVerifyMegaEligible(&sl, 4));

    sl.rope_delta = 1;
    try std.testing.expect(!Qwen4Engine.slotVerifyMegaEligible(&sl, 4));

    sl.rope_delta = 0;
    sl.processed_pos = 3;
    try std.testing.expect(!Qwen4Engine.slotVerifyMegaEligible(&sl, 4));

    var mrope_unaligned: [15]u32 = @splat(0); // 5 tokens -> aligned block end = 8
    sl.mrope_pos = &mrope_unaligned;
    sl.processed_pos = 7;
    try std.testing.expect(!Qwen4Engine.slotVerifyMegaEligible(&sl, 4));
    sl.processed_pos = 8;
    try std.testing.expect(Qwen4Engine.slotVerifyMegaEligible(&sl, 4));
}

test "mixed prefill budget clamps strict alternating prefill <=16 while keeping override and eager paths larger" {
    var policy = chunk_policy.MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 4,
        .tile_bm = 32,
        .min_fast_m = 64,
        .init_fast_m = 128,
        .fast_path_max_m = 256,
        .max_chunk = 512,
        .target_mixed_itl_ms = 55.0,
    });

    // Under enforce_zero_eager_decode=true with no explicit override, alternating prefill
    // steps clamp to <= 16 tokens to avoid >100ms ITL stalls during mixed prefill/decode.
    const cap_c4 = Qwen4Engine.resolveMixedPrefillBudget(true, 0, &policy, 4, 512, 508);
    try std.testing.expectEqual(@as(usize, 16), cap_c4);

    // Explicit override (HIX2_QWEN4_MIXED_PREFILL_CHUNK / --mixed-prefill-chunk) bypasses <=16 clamp.
    const cap_ovr = Qwen4Engine.resolveMixedPrefillBudget(true, 64, &policy, 4, 512, 508);
    try std.testing.expectEqual(@as(usize, 64), cap_ovr);

    // Eager mixed mode uses policy.prefillBudget(n_decode) without the <=16 alternating clamp.
    const cap_eager = Qwen4Engine.resolveMixedPrefillBudget(false, 0, &policy, 4, 512, 508);
    try std.testing.expectEqual(policy.prefillBudget(4), cap_eager);
    try std.testing.expect(cap_eager + 4 == policy.mixedTotalCap(4));

    const cap_burst = Qwen4Engine.resolveMixedPrefillBudgetEx(false, 0, &policy, 1, 1024, 1023, true);
    try std.testing.expectEqual(@as(usize, 512), cap_burst);
    const cap_burst_strict = Qwen4Engine.resolveMixedPrefillBudgetEx(true, 0, &policy, 1, 1024, 1023, true);
    try std.testing.expectEqual(@as(usize, 16), cap_burst_strict);

    // Strict serve config check: pure decode steps still require zero-eager.
    const strict_cfg = types.Qwen4EngineConfig{ .enable_graphs = true, .enforce_zero_eager_decode = true };
    try std.testing.expect(strict_cfg.enforce_zero_eager_decode);
    try std.testing.expect(strict_cfg.enable_graphs);

    // Slot sorting keeps decode batch ordering invariant across cursor rotations.
    var cands = [_]types.StepCandidate{
        .{ .slot_idx = 3, .req_id = 30, .pos_start = 10, .len = 1, .is_decode = true, .is_last = false, .do_sample = true, .sampling = .{} },
        .{ .slot_idx = 0, .req_id = 10, .pos_start = 20, .len = 1, .is_decode = true, .is_last = false, .do_sample = true, .sampling = .{} },
        .{ .slot_idx = 2, .req_id = 20, .pos_start = 30, .len = 1, .is_decode = true, .is_last = false, .do_sample = true, .sampling = .{} },
    };
    Qwen4Engine.sortStepCandsBySlot(&cands);
    try std.testing.expectEqual(@as(usize, 0), cands[0].slot_idx);
    try std.testing.expectEqual(@as(usize, 2), cands[1].slot_idx);
    try std.testing.expectEqual(@as(usize, 3), cands[2].slot_idx);
}

test "Qwen4Engine spotlightScore vtable symbol compiles" {
    _ = &Qwen4Engine.spotlightScore;
    _ = &Qwen4Engine.enqueueSpotlight;
    _ = &Qwen4Engine.cancelSpotlight;
    _ = &Qwen4Engine.takeSpotlightResults;
    _ = &Qwen4Engine.backend;
}

test "Qwen4Engine truncateSequenceAllRanks and cancelSpotlight clean up qsa_kvstream and slots" {
    const a = std.testing.allocator;
    const kv_stream_mod = @import("qsa_kvstream.zig");
    var eng: Qwen4Engine = undefined;
    eng.allocator = a;
    eng.tp_world = 1;
    eng.peer_ranks = &.{};
    eng.pending_spotlights = .empty;
    eng.active_spotlights = .empty;
    eng.spotlight_results = .empty;
    eng.next_spotlight_job_id = 1;
    eng.step_pipeline = .{};
    eng.solospec = null;
    eng.dflash2 = null;
    eng.mtp = null;
    eng.chunk_inflight = .{ false, false };
    eng.ple_job_pending = false;
    eng.qsa_ws = null;

    var sl = types.Qwen4SeqSlot{
        .slot_idx = 0,
        .in_use = true,
        .is_spotlight = true,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    defer sl.history.deinit(a);
    var slots_arr = [_]types.Qwen4SeqSlot{sl};
    eng.slots = &slots_arr;

    var kp = try KvPagerMod.KvPager.init(a, null, null, .int8_per32, &.{.{}}, 1, 16, 256, 2, 256);
    defer kp.deinit();
    try kp.ensureRangeAllLayers(0, 0, 64);
    try std.testing.expectEqual(@as(usize, 12), kp.freeBlocksRemaining(0));
    eng.kv_pager = kp;

    var qs = try kv_stream_mod.QsaKvStream.init(a, null, null, .{
        .num_qsa_layers = 1,
        .n_host_blocks = 16,
        .n_ring_slots = 8,
        .stage_cap_blocks = 8,
        .block_bytes = 288 * 2 * 2 * 16,
        .max_items = 4,
    });
    defer qs.deinit();
    qs.in_ring_prefill_slot = 0;
    qs.in_ring_prefill_end_pos = 64;
    eng.qsa_kvstream = qs;

    // Truncating below in_ring_prefill_end_pos must clear stale in-ring metadata.
    eng.truncateSequenceAllRanks(0, 32);
    try std.testing.expect(eng.qsa_kvstream.?.in_ring_prefill_slot == null);
    try std.testing.expectEqual(@as(u32, 0), eng.qsa_kvstream.?.in_ring_prefill_end_pos);
    try std.testing.expectEqual(@as(usize, 14), eng.kv_pager.?.freeBlocksRemaining(0));

    // Pending spotlight cancel releases all owned host buffers.
    const pj = try a.create(Qwen4Engine.PendingSpotlightJob);
    const qs_arr = try a.alloc(Qwen4Engine.OwnedSpotlightQuery, 1);
    qs_arr[0] = .{ .tokens = try a.dupe(u32, &.{ 1, 2 }), .probe_start = 0, .probe_end = 2 };
    pj.* = .{
        .job_id = 10,
        .prefix_tokens = try a.dupe(u32, &.{ 10, 20, 30 }),
        .ctx_tok_start = 0,
        .ctx_tok_end = 3,
        .queries = qs_arr,
        .heads = &.{},
        .thinking = .high,
        .per_head = false,
        .num_lines = 0,
        .line_entries = &.{},
        .line_weights = &.{},
    };
    try eng.pending_spotlights.append(a, pj);
    try std.testing.expect(eng.cancelSpotlight(10));
    try std.testing.expectEqual(@as(usize, 0), eng.pending_spotlights.items.len);

    // Active spotlight cancel frees KV blocks, clears qsa_kvstream slot state, and releases slot.
    eng.qsa_kvstream.?.in_ring_prefill_slot = 0;
    eng.qsa_kvstream.?.in_ring_prefill_end_pos = 32;
    const aj = try a.create(Qwen4Engine.ActiveSpotlightJob);
    const aq_arr = try a.alloc(Qwen4Engine.OwnedSpotlightQuery, 1);
    aq_arr[0] = .{ .tokens = try a.dupe(u32, &.{ 3, 4 }), .probe_start = 0, .probe_end = 2 };
    aj.* = .{
        .job_id = 11,
        .slot_idx = 0,
        .req_id = 99,
        .prefix_tokens = try a.dupe(u32, &.{ 5, 6 }),
        .ctx_tok_start = 0,
        .ctx_tok_end = 2,
        .queries = aq_arr,
        .heads = &.{},
        .thinking = .high,
        .per_head = false,
        .num_lines = 0,
        .line_entries = &.{},
        .line_weights = &.{},
    };
    try eng.active_spotlights.append(a, aj);
    try std.testing.expect(eng.cancelSpotlight(11));
    try std.testing.expect(!eng.slots[0].in_use);
    try std.testing.expect(!eng.slots[0].is_spotlight);
    try std.testing.expect(eng.qsa_kvstream.?.in_ring_prefill_slot == null);
    try std.testing.expectEqual(@as(usize, 16), eng.kv_pager.?.freeBlocksRemaining(0));
    eng.pending_spotlights.deinit(a);
    eng.active_spotlights.deinit(a);
    eng.spotlight_results.deinit(a);
}

test "Qwen4Engine pickNextAdmission prevents starvation under sustained chat or spotlight backlog" {
    try std.testing.expectEqual(@as(?Qwen4Engine.AdmissionPick, null), Qwen4Engine.pickNextAdmission(0, 0, false));
    try std.testing.expectEqual(@as(?Qwen4Engine.AdmissionPick, null), Qwen4Engine.pickNextAdmission(0, 0, true));
    try std.testing.expectEqual(@as(?Qwen4Engine.AdmissionPick, .chat), Qwen4Engine.pickNextAdmission(4, 0, true));
    try std.testing.expectEqual(@as(?Qwen4Engine.AdmissionPick, .spotlight), Qwen4Engine.pickNextAdmission(0, 3, false));

    // Sustained chat backlog cannot starve a pending Spotlight job.
    var prefer_sp = false;
    var waiting_chats: usize = 10;
    var pending_sp: usize = 1;
    const p1 = Qwen4Engine.pickNextAdmission(waiting_chats, pending_sp, prefer_sp).?;
    try std.testing.expectEqual(Qwen4Engine.AdmissionPick.chat, p1);
    waiting_chats -= 1;
    prefer_sp = true;
    const p2 = Qwen4Engine.pickNextAdmission(waiting_chats, pending_sp, prefer_sp).?;
    try std.testing.expectEqual(Qwen4Engine.AdmissionPick.spotlight, p2);
    pending_sp -= 1;
    try std.testing.expectEqual(@as(usize, 0), pending_sp);

    // Sustained Spotlight backlog cannot starve a waiting chat request.
    prefer_sp = true;
    waiting_chats = 1;
    pending_sp = 10;
    const p3 = Qwen4Engine.pickNextAdmission(waiting_chats, pending_sp, prefer_sp).?;
    try std.testing.expectEqual(Qwen4Engine.AdmissionPick.spotlight, p3);
    pending_sp -= 1;
    prefer_sp = false;
    const p4 = Qwen4Engine.pickNextAdmission(waiting_chats, pending_sp, prefer_sp).?;
    try std.testing.expectEqual(Qwen4Engine.AdmissionPick.chat, p4);
    waiting_chats -= 1;
    try std.testing.expectEqual(@as(usize, 0), waiting_chats);
}

test "Qwen4Engine bounds aggregate spotlight pinned bytes while permitting solo long-context jobs" {
    const budget = Qwen4Engine.MAX_AGGREGATE_SPOTLIGHT_PINNED_BYTES;
    try std.testing.expectEqual(@as(usize, 512 * 1024 * 1024), budget);

    const bytes_262k: usize = 10 * 16 * 262_144 * @sizeOf(f32); // 160 MiB
    const bytes_1m: usize = 10 * 16 * 1_048_576 * @sizeOf(f32); // 640 MiB

    // Up to 3 concurrent 262K MLP captures fit inside 512 MiB (480 MiB <= 512 MiB); 4th defers.
    try std.testing.expect(Qwen4Engine.canAdmitSpotlightPinnedBytes(0, 0, bytes_262k, budget));
    try std.testing.expect(Qwen4Engine.canAdmitSpotlightPinnedBytes(1, bytes_262k, bytes_262k, budget));
    try std.testing.expect(Qwen4Engine.canAdmitSpotlightPinnedBytes(2, 2 * bytes_262k, bytes_262k, budget));
    try std.testing.expect(!Qwen4Engine.canAdmitSpotlightPinnedBytes(3, 3 * bytes_262k, bytes_262k, budget));

    // A single 1M-token MLP capture (640 MiB) runs solo, while a 2nd concurrent one defers.
    try std.testing.expect(Qwen4Engine.canAdmitSpotlightPinnedBytes(0, 0, bytes_1m, budget));
    try std.testing.expect(!Qwen4Engine.canAdmitSpotlightPinnedBytes(1, bytes_1m, bytes_1m, budget));
    try std.testing.expect(!Qwen4Engine.canAdmitSpotlightPinnedBytes(1, bytes_1m, bytes_262k, budget));
    try std.testing.expect(!Qwen4Engine.canAdmitSpotlightPinnedBytes(1, bytes_262k, std.math.maxInt(usize), budget));
}

test "Qwen4Engine PP doorbell sequence starts at 1 and skips 0 on wrap" {
    var eng: Qwen4Engine = undefined;
    eng.pp_seq = 1;
    try std.testing.expectEqual(@as(u32, 1), eng.advancePpSeq());
    try std.testing.expectEqual(@as(u32, 2), eng.advancePpSeq());
    try std.testing.expectEqual(@as(u32, 3), eng.pp_seq);
    eng.pp_seq = std.math.maxInt(u32);
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), eng.advancePpSeq());
    try std.testing.expectEqual(@as(u32, 1), eng.pp_seq);
    eng.pp_seq = 0;
    try std.testing.expectEqual(@as(u32, 1), eng.advancePpSeq());
    try std.testing.expectEqual(@as(u32, 2), eng.pp_seq);
}

test "Qwen4Engine disables full-model megakernel for partial PP stages" {
    var dummy_layers: [40]types.LayerWeights = undefined;
    var eng: Qwen4Engine = undefined;
    eng.cfg = .{ .enable_megakernel = true };
    eng.w.layers = &dummy_layers;
    eng.w.has_hi2v7 = false;
    eng.w.vocab_lm_head = null;
    eng.w.expert_pager = null;
    eng.w.mc = qwen4_cfg.defaultModelConfig();
    eng.w.mc.quant_format = .hi2_v5_0;
    eng.tp_world = 1;
    eng.tp_group = null;
    eng.qsa_ws = null;
    eng.steer = null;
    eng.k.vocab_head.loaded = false;
    eng.pp_stage = pp_plan.StageSlice.fullModel(40);
    try std.testing.expect(eng.supportsMegakernelModel());

    const plan = try pp_plan.planStages(40, 1, 3, 3, .{}, null);
    for (plan.slice()) |st| {
        eng.pp_stage = st;
        try std.testing.expect(!eng.supportsMegakernelModel());
    }
}

test "Qwen4Engine skips vision loading on non-embedding PP stages" {
    try std.testing.expect(Qwen4Engine.shouldLoadVisionForStage(false, true, null));
    try std.testing.expect(!Qwen4Engine.shouldLoadVisionForStage(true, true, null));
    try std.testing.expect(!Qwen4Engine.shouldLoadVisionForStage(false, false, null));

    const plan = try pp_plan.planStages(40, 1, 3, 3, .{}, null);
    try std.testing.expect(Qwen4Engine.shouldLoadVisionForStage(false, true, plan.stages[0]));
    try std.testing.expect(!Qwen4Engine.shouldLoadVisionForStage(false, true, plan.stages[1]));
    try std.testing.expect(!Qwen4Engine.shouldLoadVisionForStage(false, true, plan.stages[2]));
}

test "Qwen4Engine skips PP MTP maintenance for stochastic requests" {
    try std.testing.expect(Qwen4Engine.shouldSyncPpMtp(true, .{ .temperature = 0.0 }));
    try std.testing.expect(Qwen4Engine.shouldSyncPpMtp(true, .{ .temperature = 0.7, .top_k = 1 }));
    try std.testing.expect(!Qwen4Engine.shouldSyncPpMtp(true, .{ .temperature = 0.7 }));
    try std.testing.expect(!Qwen4Engine.shouldSyncPpMtp(false, .{ .temperature = 0.0 }));
    try std.testing.expect(!Qwen4Engine.shouldRestorePpMtpDraftState(1));
    try std.testing.expect(!Qwen4Engine.shouldRestorePpMtpDraftState(2));
    try std.testing.expect(Qwen4Engine.shouldRestorePpMtpDraftState(3));
    try std.testing.expect(Qwen4Engine.shouldRestorePpMtpDraftState(6));
}

test "classifyPpMtpPrefetch handles exact hit, prefix hit, shrink-to-1, and mismatch" {
    try std.testing.expectEqual(Qwen4Engine.PpPrefetchAction.miss, Qwen4Engine.classifyPpMtpPrefetch(0, 10, 1, 10, 1, 4));
    try std.testing.expectEqual(Qwen4Engine.PpPrefetchAction.exact_or_prefix_hit, Qwen4Engine.classifyPpMtpPrefetch(4, 10, 1, 10, 1, 4));
    try std.testing.expectEqual(Qwen4Engine.PpPrefetchAction.exact_or_prefix_hit, Qwen4Engine.classifyPpMtpPrefetch(4, 10, 1, 10, 1, 2));
    try std.testing.expectEqual(Qwen4Engine.PpPrefetchAction.invalidate_and_single, Qwen4Engine.classifyPpMtpPrefetch(4, 10, 1, 10, 1, 1));
    try std.testing.expectEqual(Qwen4Engine.PpPrefetchAction.invalidate_and_draft, Qwen4Engine.classifyPpMtpPrefetch(3, 10, 1, 10, 1, 4));
    try std.testing.expectEqual(Qwen4Engine.PpPrefetchAction.invalidate_and_draft, Qwen4Engine.classifyPpMtpPrefetch(4, 9, 1, 10, 1, 4));
    try std.testing.expectEqual(Qwen4Engine.PpPrefetchAction.invalidate_and_draft, Qwen4Engine.classifyPpMtpPrefetch(4, 10, 2, 10, 1, 4));
}
