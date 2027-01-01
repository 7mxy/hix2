const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const vcn = @import("../../hal/vcn.zig");
const cfg = @import("config.zig").Inkling2Config;
const decode = @import("decode.zig");
const prefill = @import("prefill.zig");
const batched_decode = @import("batched_decode.zig");
const dspark = @import("dspark.zig");
const spec = @import("../../spec/spec.zig");
const vision = @import("vision.zig");
const mm = @import("../../server/multimodal_decode.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const api = @import("../../server/openai_anthropic.zig");
const backend_mod = @import("../backend.zig");
const spotlight_head_mod = @import("../spotlight_head.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const fitq2_loader = @import("fitq2_loader.zig");
const hi2_v7_pack = @import("hi2_v7_pack.zig");
const PagerMod = @import("kv_conv_pager.zig");
const ArenaMod = @import("../../mem/arena.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const inkling2_expert_pager = @import("expert_pager.zig");
const HazardsMod = @import("../../mem/hazards.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const chunk_policy = @import("../../sched/chunk_policy.zig");
const prof_mod = @import("../../sched/prof.zig");
const steer_mod = @import("steer.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");

pub const DEFAULT_MAX_ACTIVE_SEQS: usize = 8;
pub const MAX_ACTIVE_SEQS: usize = DEFAULT_MAX_ACTIVE_SEQS;
pub const MAX_ACTIVE_SEQS_LIMIT: usize = 64;
pub const DEFAULT_MAX_SNAPSHOTS: usize = 16;
pub const MAX_SNAPSHOTS_LIMIT: usize = 128;
pub const MAX_SEQ_LEN_LIMIT: usize = 1_048_576;
pub const TokenDelta = backend_mod.TokenDelta;
pub const VIS_OUT_SLOTS: usize = 4;

pub const SPOTLIGHT_NUM_FULL_VISITS: usize = PagerMod.FULL_VISIT_INDICES.len;
pub const SPOTLIGHT_NUM_Q_HEADS: usize = cfg.num_attention_heads;

comptime {
    if (@sizeOf(abi.Hix2SpotlightGqaArgs) != 168) {
        @compileError("Hix2SpotlightGqaArgs size mismatch with abi/common/hix2_spotlight_gqa_abi.h");
    }
}

pub const SpotlightGqaKernels = struct {
    lse_f16: hal.KernelDesc,
    accum_f16: hal.KernelDesc,
};

pub const SpotlightGqaLayerParams = struct {
    visit_idx: usize,
    q_va: u64,
    q_scale_va: u64 = 0,
    kv_pool_va: u64,
    kv_host_pool_va: u64 = 0,
    kv_res_va: u64 = 0,
    kv_res_count: u32 = 0,
    block_table_va: u64,
    lse_l2_va: u64,
    head_weights_va: u64 = 0,
    head_inv_temps_va: u64 = 0,
    sinks_va: u64 = 0,
    out_scores_va: u64,
    num_q_heads: u32,
    num_kv_heads: u32,
    kv_mode: PagerMod.KvCacheMode,
    q_m: u32,
    q_pos_start: u32,
    ctx_start: u32,
    ctx_len: u32,
    inv_q_total: f32,
};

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

pub fn validateSpotlightHeadShape(sh: *const spotlight_head_mod.SpotlightHead) !void {
    if (sh.n_global_layers != SPOTLIGHT_NUM_FULL_VISITS or sh.n_q_heads != SPOTLIGHT_NUM_Q_HEADS) {
        return error.InvalidSpotlightHeadShape;
    }
}

pub fn validateSpotlightKvMode(kv_mode: PagerMod.KvCacheMode) !void {
    switch (kv_mode) {
        .fp16, .int8_per32 => {},
        else => return error.UnsupportedSpotlightKvMode,
    }
}

pub fn fullVisitSubIdx(visit_idx: usize) ?usize {
    for (PagerMod.FULL_VISIT_INDICES, 0..) |fv, sub_i| {
        if (fv == visit_idx) return sub_i;
    }
    return null;
}

pub fn buildSpotlightGqaArgs(p: SpotlightGqaLayerParams) !abi.Hix2SpotlightGqaArgs {
    if (fullVisitSubIdx(p.visit_idx) == null) return error.InvalidSpotlightRequest;
    try validateSpotlightKvMode(p.kv_mode);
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
        .q_scale_va = p.q_scale_va,
        .kv_pool_va = p.kv_pool_va,
        .kv_host_pool_va = p.kv_host_pool_va,
        .kv_res_va = p.kv_res_va,
        .block_table_va = p.block_table_va,
        .lse_l2_va = p.lse_l2_va,
        .head_weights_va = p.head_weights_va,
        .head_inv_temps_va = p.head_inv_temps_va,
        .sinks_va = p.sinks_va,
        .out_scores_va = p.out_scores_va,
        .topk_ids_va = 0,
        .num_q_heads = p.num_q_heads,
        .num_kv_heads = p.num_kv_heads,
        .head_dim = cfg.head_dim,
        .block_size = PagerMod.BLOCK_SIZE,
        .kv_mode = switch (p.kv_mode) {
            .fp16 => abi.HIX2_SPOTLIGHT_GQA_KV_MODE_FP16,
            .int8_per32 => abi.HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PER32,
            else => return error.UnsupportedSpotlightKvMode,
        },
        .kv_layout = abi.HIX2_SPOTLIGHT_GQA_KV_TOKEN_MAJOR,
        .window = 0,
        .q_m = p.q_m,
        .q_pos_start = p.q_pos_start,
        .ctx_start = p.ctx_start,
        .ctx_len = p.ctx_len,
        .kv_res_count = p.kv_res_count,
        .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))),
        .qk_clip = cfg.qk_l2_clip_threshold,
        .q_log_alpha = cfg.log_scaling_alpha,
        .q_log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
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

pub const DenseMode = enum {
    auto,
    fp16,
    w8a16,
};

pub const MoePrefillAct = enum {
    int8,
    fp16,
};

pub const VcnMode = enum {
    auto,
    off,
};

pub const SpeculatorMode = spec.SpeculatorMode;

pub const EngineConfig = struct {
    kv_mode: PagerMod.KvCacheMode = .int8_per32,
    dense_mode: DenseMode = .auto,
    moe_prefill_act: MoePrefillAct = .int8,
    speculator_mode: SpeculatorMode = .auto,
    spec_k_r: u32 = 3,
    solospec_adapter_path: ?[]const u8 = null,
    solospec_block_mode: spec.SoloSpecBlockMode = .auto,
    vcn_mode: VcnMode = .auto,
    enable_megakernel: bool = true,
    enable_graphs: bool = true,
    enforce_zero_eager_decode: bool = false,
    max_active_seqs: usize = DEFAULT_MAX_ACTIVE_SEQS,
    max_snapshots: usize = DEFAULT_MAX_SNAPSHOTS,
    prefill_chunk: usize = 256,
    vision_max_cells: ?usize = null,
    vision_max_images: ?usize = null,
    blocks_per_visit: usize = 512,
    max_seq_len: usize = 4096,
    kv_offload_ram_mb: usize = 0,
    kv_offload_disk_path: ?[]const u8 = null,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    moe_ssd_cache_dir: ?[]const u8 = null,
    moe_ssd_offload: ?bool = null,
    moe_lookahead: bool = true,
    host_embed: bool = false,
    dspark_max_reqs: ?usize = null,
    no_vision: bool = false,
    image_token_id: u32 = cfg.image_token_id,
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    steer_vram_bytes: usize = 0,
};

pub fn resolveDenseMode(mode: DenseMode, is_real_weights: bool) u32 {
    return switch (mode) {
        .auto => if (is_real_weights) abi.HIX2_DENSE_MODE_FP16 else abi.HIX2_DENSE_MODE_W8A16,
        .fp16 => abi.HIX2_DENSE_MODE_FP16,
        .w8a16 => abi.HIX2_DENSE_MODE_W8A16,
    };
}

pub fn validateEngineConfig(c: EngineConfig) !EngineConfig {
    if (c.max_active_seqs == 0 or c.max_active_seqs > MAX_ACTIVE_SEQS_LIMIT) return error.InvalidArgs;
    if (c.max_snapshots > MAX_SNAPSHOTS_LIMIT) return error.InvalidArgs;
    if (c.prefill_chunk < 32 or c.prefill_chunk > 2048) return error.InvalidArgs;
    if (c.spec_k_r == 0 or c.spec_k_r > 7) return error.InvalidArgs;
    if (c.max_seq_len < 128 or c.max_seq_len > MAX_SEQ_LEN_LIMIT) return error.InvalidArgs;
    if (c.blocks_per_visit < 16) return error.InvalidArgs;
    if (c.enforce_zero_eager_decode and !c.enable_graphs) return error.EagerDecodeForbidden;
    if (c.speculator_mode == .dspine or c.speculator_mode == .dspine2) return error.UnsupportedSpeculator;
    if (c.vision_max_cells) |vc| {
        if (vc < 16 or vc > 16384) return error.InvalidArgs;
    }
    if (c.vision_max_images) |vi| {
        if (vi == 0 or vi > 256) return error.InvalidArgs;
    }
    var out = c;
    if (out.moe_offload_vram_mb > 0) {
        out.enable_megakernel = false;
    }
    if (out.steer_file != null) {
        out.enable_megakernel = false;
    }
    if (PagerMod.isHi2Kv(out.kv_mode)) {
        out.enable_megakernel = false;
        if (cfg.head_dim != 128 or cfg.d_rel != 16 or (cfg.num_attention_heads % cfg.num_key_value_heads) != 0 or (cfg.num_attention_heads / cfg.num_key_value_heads) != 3) {
            return error.UnsupportedHi2KvGeometry;
        }
    }
    return out;
}

fn makeMoeOffloadConfig(
    ec: EngineConfig,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    disk_override: ?[]const u8,
) ?inkling2_expert_pager.Inkling2OffloadConfig {
    if (ec.moe_offload_vram_mb == 0) return null;
    return .{
        .dev_idx = dev_idx,
        .vram_kind = mem_kind,
        .vram_budget_mb = ec.moe_offload_vram_mb,
        .ram_budget_mb = ec.moe_offload_ram_mb,
        .disk_path = disk_override orelse ec.moe_offload_disk_path,
        .ssd_cache_dir = ec.moe_ssd_cache_dir,
        .ssd_offload = ec.moe_ssd_offload,
    };
}

pub const KvOffloadRuntime = struct {
    device: hal.DeviceHAL,
    q_copy: hal.QueueHandle,
    store: KvOffloadMod.KvOffloadStore,

    pub fn initForModel(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kv_pager: *const PagerMod.KvPager,
        ram_mb: usize,
        disk_path: ?[]const u8,
    ) !?KvOffloadRuntime {
        if (ram_mb == 0) return null;
        const n_layers = PagerMod.FULL_VISIT_INDICES.len;
        const slot_bytes = std.mem.alignForward(usize, n_layers * kv_pager.block_bytes, 4096);
        const raw_slots = (ram_mb * 1024 * 1024) / slot_bytes;
        const num_ram_slots = @max(@as(usize, 4), raw_slots);
        const q_copy = try device.createQueue(dev_idx, .normal);
        errdefer device.destroyQueue(q_copy);
        var store = try KvOffloadMod.KvOffloadStore.init(allocator, device, q_copy, .{
            .dev_idx = dev_idx,
            .block_bytes = kv_pager.block_bytes,
            .num_tracked_layers = n_layers,
            .num_ram_slots = num_ram_slots,
            .disk_path = disk_path,
        });
        errdefer store.deinit();
        return .{ .device = device, .q_copy = q_copy, .store = store };
    }

    pub fn deinit(self: *KvOffloadRuntime) void {
        self.store.deinit();
        self.device.destroyQueue(self.q_copy);
    }
};

pub const TpRuntime = struct {
    world: u32,
    group: p2p_tp.TpGroup,
    models: [abi.HIX2_TP_MAX_WORLD]decode.MegaModel = undefined,
    workspaces: [abi.HIX2_TP_MAX_WORLD]prefill.PrefillWorkspace = undefined,
    b_workspaces: [abi.HIX2_TP_MAX_WORLD]batched_decode.BatchedDecodeWorkspace = undefined,
    queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined,
    b_kernels: [abi.HIX2_TP_MAX_WORLD]batched_decode.BatchedDecodeKernels = undefined,
    radices: [abi.HIX2_TP_MAX_WORLD]RadixMod.RadixTree = undefined,
    kv_offloads: [abi.HIX2_TP_MAX_WORLD]?KvOffloadRuntime = @splat(null),
};

pub const ActiveRequest = struct {
    in_use: bool = false,
    req_id: u64 = 0,
    phase: enum { needs_prefill, decoding } = .needs_prefill,
    prompt_tokens: []u32 = &.{},
    orig_prompt_tokens: usize = 0,
    prior_generated: usize = 0,
    prefix_snap_target: usize = 0,
    next_snap_checkpoint: usize = 0,
    snap_step: usize = 0,
    prefill_cursor: usize = 0,
    seq_pos: u32 = 0,
    last_tok: u32 = 0,
    max_new_tokens: u32 = 32,
    generated: std.ArrayList(u32) = std.ArrayList(u32).empty,
    sampling: api.SamplingParams = .{},
    shared_prefix_len: usize = 0,
    cached_prompt_tokens: usize = 0,
    eos_token_id: ?u32 = null,
    finished_reason: []const u8 = "length",
    has_vision: bool = false,
    vis_pool_slot: ?usize = null,
    vis_cursor: u32 = 0,
    vis_total: u32 = 0,
    steer_cache_salt: u128 = 0,
    last_taps_bf16: []u16 = &.{},

    pub fn displayPromptTokens(self: *const ActiveRequest) usize {
        return if (self.orig_prompt_tokens > 0) self.orig_prompt_tokens else self.prompt_tokens.len;
    }
};

pub const CompletedOutput = struct {
    req_id: u64,
    tokens: []u32,
    prompt_tokens: usize,
    shared_prefix_matched: usize,
    finish_reason: []const u8,
};

const SnapSlot = struct {
    used: bool = false,
    world: u32 = 1,
    last_used_seq: u64 = 0,
    steer_cache_salt: u128 = 0,
    snaps: [abi.HIX2_TP_MAX_WORLD]prefill.SeqPrefixSnapshot = undefined,
};

const VramSnapSlot = struct {
    used: bool = false,
    world: u32 = 1,
    last_used_seq: u64 = 0,
    snaps: [abi.HIX2_TP_MAX_WORLD]prefill.VramSeqSnapshot = undefined,
};

pub const SwappedSeqState = struct {
    world: u32 = 1,
    num_full_blocks: usize = 0,
    swa_blocks: usize = 0,
    seq_pos: u32 = 0,
    last_tok: u32 = 0,
    prefill_cursor: usize = 0,
    max_new_tokens: u32 = 0,
    shared_prefix_len: usize = 0,
    cached_prompt_tokens: usize = 0,
    prefix_snap_target: usize = 0,
    next_snap_checkpoint: usize = 0,
    snap_step: usize = 0,
    generated: std.ArrayList(u32) = .empty,
    last_taps_bf16: []u16 = &.{},
    swapped_kv: [abi.HIX2_TP_MAX_WORLD]KvOffloadMod.SwappedSeq = undefined,
    snaps: [abi.HIX2_TP_MAX_WORLD]prefill.SeqPrefixSnapshot = undefined,
};

pub const PendingQueueItem = struct {
    req_id: u64,
    prompt_tokens: []u32,
    images: []mm.DecodedImage,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    prior_generated: usize = 0,
    orig_prompt_tokens: usize = 0,
    preserved_cached_prompt_tokens: ?usize = null,
    swapped: ?SwappedSeqState = null,
};

fn attachHi2V7Runtime(m: *decode.MegaModel, p3_k: prefill.Phase3Kernels, zero_k: ?hal.KernelDesc) !void {
    if (m.expert_format == .hi2blob7_v7) {
        const v7k = p3_k.hi2_v7 orelse return error.MissingHi2V7Kernels;
        m.attachHi2V7Kernels(v7k);
        if (zero_k) |zk| m.attachHi2V7ZeroKernel(zk);
    }
}

fn canUseSoloMegakernel(
    steer_active: bool,
    n_dec: usize,
    enable_megakernel: bool,
    has_mega_kernel: bool,
    source_format: fitq2_loader.Inkling2SourceFormat,
    expert_format: hi2_v7_pack.Inkling2ExpertFormat,
    logits_ok: bool,
) bool {
    return !steer_active and n_dec == 1 and enable_megakernel and has_mega_kernel and
        source_format != .fitq2_dir and expert_format != .hi2blob7_v7 and logits_ok;
}

pub const ContinuousBatchEngine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: hal.Signal,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    prefill_chunk: usize,

    m: decode.MegaModel,
    p_ws: prefill.PrefillWorkspace,
    b_ws: batched_decode.BatchedDecodeWorkspace,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,

    vit_k: ?vision.VisionKernels = null,
    vm: ?vision.VisionModel = null,
    q1: ?hal.QueueHandle = null,
    q1_sig: ?hal.Signal = null,
    q1_vis_pending: bool = false,
    vcn_ctx: ?vcn.VcnContext = null,
    image_token_id: u32 = cfg.image_token_id,
    vcn_pool: ?vision.VcnVisionPool = null,
    dk: ?dspark.DsparkKernels = null,
    dm: ?dspark.DsparkModel = null,

    radix: RadixMod.RadixTree,
    kv_offload: ?KvOffloadRuntime = null,
    hazards: HazardsMod.HazardTracker,
    snaps: []SnapSlot,
    vram_snaps: []VramSnapSlot,
    snap_lru_clock: u64 = 0,
    spec_snaps: [abi.HIX2_TP_MAX_WORLD]?prefill.VramSeqSnapshot = @splat(null),
    conv_zero_descs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
    spec_draft_logits_f16: []u16 = &.{},
    spec_ver_logits_f32: []f32 = &.{},
    dec_host_logits_f32: []f32 = &.{},
    vis_pool_arena: ?ArenaMod.VramArena = null,
    vis_out_slots: [VIS_OUT_SLOTS]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
    vis_out_used: [VIS_OUT_SLOTS]bool = @splat(false),
    slots: []ActiveRequest,
    waiting: std.ArrayList(PendingQueueItem),
    deltas: std.ArrayList(TokenDelta),

    next_req_id: u64 = 1,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_megakernel_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_vision_calls: u64 = 0,
    total_vcn_decodes: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_kv_offload_demotions: u64 = 0,
    total_kv_offload_promotions: u64 = 0,
    total_seq_swaps_out: u64 = 0,
    total_seq_swaps_in: u64 = 0,
    total_ragged_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    spec_k_r: u32 = 3,
    spec_ema: f32 = 0.6,
    dspark_sched: spec.AdaptiveSpecSchedule = .{ .max_draft = 6, .ema_accept = 0.72, .initial_ema = 0.72 },
    dspark_last_req_id: u64 = 0,
    enable_dspark: bool = true,
    enable_megakernel: bool = true,
    prng_state: u64 = 0x9E37_79B9_7F4A_7C15,
    eos: backend_mod.EosSet = .{},
    tp: ?*TpRuntime = null,
    mixed_policy: chunk_policy.MixedBatchPolicy,
    prof: ?*prof_mod.ProfSession = null,
    // Host-only optional Spotlight sidecar head (~80 KB, 0 VRAM during chat).
    spotlight_head: ?spotlight_head_mod.SpotlightHead = null,
    // Lazily loaded shared Wave32 GQA Spotlight kernels (`spotlight_gqa_kir.hsaco`).
    spotlight_k: [abi.HIX2_TP_MAX_WORLD]?SpotlightGqaKernels = @splat(null),
    // Optional weightle.ss GLP v1-v5 & ASP steering runtime (null = zero overhead).
    steer: ?steer_mod.Inkling2SteerRuntime = null,
    steer_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{}),
    steer_ap_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{}),

    fn allocEngineSlices(allocator: std.mem.Allocator, max_active_seqs: usize, max_snapshots: usize) !struct {
        slots: []ActiveRequest,
        snaps: []SnapSlot,
        vram_snaps: []VramSnapSlot,
    } {
        const slots = try allocator.alloc(ActiveRequest, max_active_seqs);
        errdefer allocator.free(slots);
        @memset(slots, ActiveRequest{});

        const snaps = try allocator.alloc(SnapSlot, max_snapshots);
        errdefer allocator.free(snaps);
        @memset(snaps, SnapSlot{});

        const vram_snaps = try allocator.alloc(VramSnapSlot, max_snapshots);
        @memset(vram_snaps, VramSnapSlot{});
        return .{ .slots = slots, .snaps = snaps, .vram_snaps = vram_snaps };
    }

    fn initVisOutPool(
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        vm_opt: ?vision.VisionModel,
    ) !struct {
        arena: ?ArenaMod.VramArena,
        slices: [VIS_OUT_SLOTS]ArenaMod.VramSlice,
    } {
        var slices: [VIS_OUT_SLOTS]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 });
        const vm = vm_opt orelse return .{ .arena = null, .slices = slices };
        const cell_dim: usize = @max(@as(usize, vm.cfg.out_dim), cfg.hidden_size);
        const slot_bytes = @as(usize, vm.max_cells) * cell_dim * @sizeOf(u16);
        var arena = try ArenaMod.VramArena.init(device, 0, VIS_OUT_SLOTS * slot_bytes + VIS_OUT_SLOTS * 256, kind);
        errdefer arena.deinit(device);
        for (0..VIS_OUT_SLOTS) |i| {
            slices[i] = try arena.alloc(slot_bytes, 64);
        }
        return .{ .arena = arena, .slices = slices };
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        kv_mode: PagerMod.KvCacheMode,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
    ) !ContinuousBatchEngine {
        return initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = kv_mode,
            .prefill_chunk = 512,
            .blocks_per_visit = 256,
            .max_seq_len = 2048,
        }, p3_k, bk, vk_opt);
    }

    pub fn initWithConfig(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        eng_cfg_in: EngineConfig,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
    ) !ContinuousBatchEngine {
        const ec = try validateEngineConfig(eng_cfg_in);
        const sl = try allocEngineSlices(allocator, ec.max_active_seqs, ec.max_snapshots);
        errdefer {
            allocator.free(sl.vram_snaps);
            allocator.free(sl.snaps);
            allocator.free(sl.slots);
        }

        const sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, sig);

        var m = try decode.MegaModel.initMultiSeqWithOffload(
            allocator,
            device,
            mem_kind,
            ec.kv_mode,
            ec.max_active_seqs,
            ec.blocks_per_visit,
            ec.max_seq_len,
            ec.moe_prefill_act == .fp16,
            makeMoeOffloadConfig(ec, 0, mem_kind, null),
            ec.moe_lookahead,
        );
        errdefer m.deinit();

        try attachHi2V7Runtime(&m, p3_k, null);
        if (PagerMod.isHi2Kv(ec.kv_mode)) {
            if (p3_k.rkv_prefill_kv_prep == null or bk.rkv_batched_kv_prep == null or
                p3_k.rkv_prefill_attn[prefill.rkvModeIdx(ec.kv_mode)] == null or
                bk.rkv_batched_attn[prefill.rkvModeIdx(ec.kv_mode)] == null)
            {
                return error.MissingHi2KvKernels;
            }
        }

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m);
        errdefer p_ws.deinit(device);

        var b_ws = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &m, ec.max_active_seqs);
        b_ws.enable_graphs = ec.enable_graphs;
        b_ws.enforce_zero_eager_decode = ec.enforce_zero_eager_decode;
        errdefer b_ws.deinit(device);

        return initRuntimeTail(
            allocator,
            undefined,
            device,
            q,
            sig,
            mem_kind,
            ec,
            sl,
            m,
            p_ws,
            b_ws,
            p3_k,
            bk,
            vk_opt,
            null,
            null,
            null,
            null,
        );
    }

    fn resolveDraftVocabIdsFromFitq2Path(
        allocator: std.mem.Allocator,
        io: std.Io,
        src: *const fitq2_loader.Fitq2Source,
        draft_vocab_path: ?[]const u8,
        vocab_size: u32,
    ) !?[]u32 {
        if (draft_vocab_path) |dvp| {
            if (std.mem.eql(u8, dvp, "full") or std.mem.eql(u8, dvp, "none")) return null;
            return try dspark.loadNpyInt32File(allocator, io, dvp);
        }
        return try fitq2_loader.resolveDraftVocabIdsFromFitq2(allocator, src, vocab_size);
    }

    fn initDsparkFromFitq2(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        src: *const fitq2_loader.Fitq2Source,
        m_cfg: dspark.DsparkModelConfig,
        target_embed_va: u64,
        target_embed_norm_va: u64,
        target_lm_head_va: u64,
        draft_vocab_ids: ?[]const u32,
    ) !dspark.DsparkModel {
        const H: usize = m_cfg.hidden_size;
        const inter: usize = m_cfg.intermediate_size;
        const nh: usize = m_cfg.num_heads;
        const nkv: usize = m_cfg.num_kv_heads;
        const D: usize = m_cfg.head_dim;
        const R: usize = m_cfg.markov_rank;
        const q_ch: usize = nh * D;
        const kv_ch: usize = nkv * D;
        const vocab_rows: usize = m_cfg.vocab_rows;
        const active_vocab: usize = if (draft_vocab_ids) |ids| ids.len else vocab_rows;
        const max_rows: usize = m_cfg.max_reqs * dspark.BLOCK;
        const max_ctx_chunk: usize = 64;
        const max_splits: usize = 128;

        var w_bytes: usize = 256 * 1024 + active_vocab * (R * 2 + 4 + 4) + D * @sizeOf(f64);
        if (target_lm_head_va == 0) {
            w_bytes += active_vocab * H * @sizeOf(u16) + 4096;
        }
        for (src.head.records) |*rec| {
            if (fitq2_loader.classifyRecord(rec.name, rec.role) == .mtp) {
                w_bytes += std.mem.alignForward(usize, @intCast(fitq2_loader.estimateRecordVramBytes(rec)), 64) + 128;
            }
        }
        var kv_bytes: usize = 0;
        for (0..dspark.LAYERS) |li| {
            const win: u32 = if (li < 2) m_cfg.sliding_window else 0;
            const max_span: usize = if (win > 0) (win + dspark.BLOCK + 32) else (m_cfg.max_seq_len + dspark.BLOCK + 32);
            const max_l_blks: usize = (max_span + dspark.KV_BLOCK_SIZE - 1) / dspark.KV_BLOCK_SIZE;
            const n_phys = m_cfg.max_reqs * max_l_blks;
            kv_bytes += n_phys * nkv * 2 * dspark.KV_BLOCK_SIZE * D * 2 + m_cfg.max_reqs * max_l_blks * 4 + 4096;
        }
        const scratch_bytes: usize =
            max_ctx_chunk * dspark.NUM_TAPS * H * 2 +
            dspark.LAYERS * max_ctx_chunk * H * 2 +
            max_ctx_chunk * (2 * kv_ch) * 2 +
            max_rows * (q_ch + 2 * kv_ch + 2 * inter) * 2 +
            max_rows * nh * max_splits * D * 4 +
            m_cfg.max_reqs * (dspark.BLOCK - 1) * active_vocab * 4 +
            8 * 1024 * 1024;

        var arena = try ArenaMod.VramArena.init(device, 0, w_bytes + kv_bytes + scratch_bytes, mem_kind);
        errdefer arena.deinit(device);

        const upF16 = struct {
            fn go(al: std.mem.Allocator, dev: hal.DeviceHAL, ar: *ArenaMod.VramArena, s: *const fitq2_loader.Fitq2Source, name: []const u8) !u64 {
                const rec = try s.head.index().lookup(name, null);
                var n: usize = 1;
                for (rec.shapeSlice()) |dim| n *= dim;
                return (try fitq2_loader.uploadFitq2F16Tensor(al, dev, ar, s, name, n)).va;
            }
        }.go;
        const upF32 = struct {
            fn go(al: std.mem.Allocator, dev: hal.DeviceHAL, ar: *ArenaMod.VramArena, s: *const fitq2_loader.Fitq2Source, name: []const u8) !u64 {
                const rec = try s.head.index().lookup(name, null);
                var n: usize = 1;
                for (rec.shapeSlice()) |dim| n *= dim;
                return (try fitq2_loader.uploadFitq2F32Tensor(al, dev, ar, s, name, n)).va;
            }
        }.go;

        const inv_freq = try allocator.alloc(f64, D / 2);
        errdefer allocator.free(inv_freq);
        for (0..(D / 2)) |i| {
            const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(D));
            inv_freq[i] = 1.0 / std.math.pow(f64, m_cfg.rope_theta, exp_val);
        }

        const lm_name = try fitq_loader_common.findFirstRecordName(src.head.index(), &.{
            "lm_head.weight",
            "model.llm.unembed.weight",
        });
        const folded = try fitq2_loader.foldLmHeadIntoDspark(allocator, src, lm_name, "mtp.hidden_out_w", "mtp.hidden_out_b", draft_vocab_ids, H, R);
        defer {
            allocator.free(folded.fold_w);
            allocator.free(folded.fold_b);
        }
        const fw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(folded.fold_w), 64);
        const fb_s = try arena.allocUpload(device, std.mem.sliceAsBytes(folded.fold_b), 64);

        var resolved_lm_head_va = target_lm_head_va;
        var lm_head_compacted = false;
        if (target_lm_head_va == 0) {
            const lm_f32 = try src.decodeToF32Alloc(allocator, lm_name);
            defer allocator.free(lm_f32);
            const lm_compact = try allocator.alloc(u16, active_vocab * H);
            defer allocator.free(lm_compact);
            for (0..active_vocab) |ri| {
                const v_row: usize = if (draft_vocab_ids) |ids| ids[ri] else ri;
                if (v_row >= vocab_rows) return error.InvalidTokenId;
                const src_row = lm_f32[v_row * H ..][0..H];
                for (src_row, 0..) |fv, ci| lm_compact[ri * H + ci] = @bitCast(@as(f16, @floatCast(fv)));
            }
            const lm_s = try arena.allocUpload(device, std.mem.sliceAsBytes(lm_compact), 64);
            resolved_lm_head_va = lm_s.va;
            lm_head_compacted = true;
        }

        var hot_ids_s: ?ArenaMod.VramSlice = null;
        var hot_ids_va: u64 = 0;
        var hot_vocab_len: u32 = 0;
        var hot_ids_host: ?[]u32 = null;
        errdefer if (hot_ids_host) |hih| allocator.free(hih);
        if (draft_vocab_ids) |ids| {
            hot_ids_s = try arena.allocUpload(device, std.mem.sliceAsBytes(ids), 64);
            hot_ids_va = hot_ids_s.?.va;
            hot_vocab_len = @intCast(ids.len);
            hot_ids_host = try allocator.dupe(u32, ids);
        }

        var self: dspark.DsparkModel = .{
            .allocator = allocator,
            .device = device,
            .cfg_m = m_cfg,
            .arena = arena,
            .fuse_weight = &.{},
            .dflare_backbone_w = &.{},
            .dflare_markov_w = &.{},
            .mask_embed = &.{},
            .norm_w = &.{},
            .inv_freq = inv_freq,
            .w1 = &.{},
            .rnn_wt = &.{},
            .rnn_wh = &.{},
            .rnn_wf = &.{},
            .rnn_bias = &.{},
            .fold_w = &.{},
            .fold_b = &.{},
            .embed_table_host = &.{},
            .embed_norm_w_host = &.{},
            .lm_head_w_host = &.{},
            .owns_shared_target = false,
            .has_host_weights = false,
            .layers = undefined,
            .block_tables = undefined,
            .fuse_weight_va = try upF32(allocator, device, &arena, src, "mtp.fuse_weight"),
            .dflare_backbone_w_va = try upF16(allocator, device, &arena, src, "mtp.dflare_backbone_w"),
            .dflare_markov_w_va = try upF16(allocator, device, &arena, src, "mtp.dflare_markov_w"),
            .mask_embed_va = try upF16(allocator, device, &arena, src, "mtp.mask_embed"),
            .norm_w_va = try upF16(allocator, device, &arena, src, "mtp.norm_w"),
            .inv_freq_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(inv_freq), 64)).va,
            .w1_va = try upF16(allocator, device, &arena, src, "mtp.w1"),
            .rnn_wt_va = try upF16(allocator, device, &arena, src, "mtp.rnn_wt"),
            .rnn_wh_va = try upF16(allocator, device, &arena, src, "mtp.rnn_wh"),
            .rnn_wf_va = try upF16(allocator, device, &arena, src, "mtp.rnn_wf"),
            .rnn_bias_va = try upF32(allocator, device, &arena, src, "mtp.rnn_bias"),
            .fold_w_va = fw_s.va,
            .fold_b_va = fb_s.va,
            .embed_table_va = target_embed_va,
            .embed_norm_w_va = target_embed_norm_va,
            .lm_head_w_va = resolved_lm_head_va,
            .lm_head_compacted = lm_head_compacted,
            .layer_vas = undefined,
            .hot_vocab_len = hot_vocab_len,
            .hot_ids_va = hot_ids_va,
            .hot_fold_w_va = if (hot_vocab_len > 0) fw_s.va else 0,
            .hot_fold_b_va = if (hot_vocab_len > 0) fb_s.va else 0,
            .hot_ids_host = hot_ids_host,
            .hot_ids_s = hot_ids_s,
            .hot_fold_w_s = if (hot_vocab_len > 0) fw_s else null,
            .hot_fold_b_s = if (hot_vocab_len > 0) fb_s else null,
            .layer_slices = undefined,
            .ctx_taps_s = undefined,
            .ctx_mix_s = undefined,
            .ctx_kv_s = undefined,
            .ctx_pos_s = undefined,
            .ctx_slot_s = undefined,
            .block_ids_s = undefined,
            .block_pos_s = undefined,
            .block_slots_s = undefined,
            .seq_lens_s = undefined,
            .resid_s = undefined,
            .xn_s = undefined,
            .qkv_s = undefined,
            .q_s = undefined,
            .attn_out_s = undefined,
            .delta_s = undefined,
            .gu_s = undefined,
            .act_s = undefined,
            .backbone_out_s = undefined,
            .part_m_s = undefined,
            .part_l_s = undefined,
            .part_o_s = undefined,
            .f_rnn_s = undefined,
            .ctx_h_s = undefined,
            .ctx_f_s = undefined,
            .markov_state_s = undefined,
            .latent_s = undefined,
            .base_logits_s = undefined,
            .step_logits_s = undefined,
            .prev_tok_s = undefined,
            .out_tok_s = undefined,
        };
        self.arena = arena;

        var kbuf: [96]u8 = undefined;
        var inited_bt: usize = 0;
        errdefer for (0..inited_bt) |i| allocator.free(self.block_tables[i]);
        for (0..dspark.LAYERS) |li| {
            const win: u32 = if (li < 2) m_cfg.sliding_window else 0;
            const max_span: usize = if (win > 0) (win + dspark.BLOCK + 32) else (m_cfg.max_seq_len + dspark.BLOCK + 32);
            const max_l_blks: usize = (max_span + dspark.KV_BLOCK_SIZE - 1) / dspark.KV_BLOCK_SIZE;
            const n_phys: usize = m_cfg.max_reqs * max_l_blks;
            const blk_bytes: usize = nkv * 2 * dspark.KV_BLOCK_SIZE * D * @sizeOf(u16);

            self.block_tables[li] = try allocator.alloc(u32, m_cfg.max_reqs * max_l_blks);
            inited_bt = li + 1;
            for (0..m_cfg.max_reqs) |r| {
                for (0..max_l_blks) |lb| self.block_tables[li][r * max_l_blks + lb] = @intCast(r * max_l_blks + lb);
            }
            const kv_s = try self.arena.alloc(n_phys * blk_bytes, 128);
            const bt_s = try self.arena.alloc(m_cfg.max_reqs * max_l_blks * @sizeOf(u32), 64);
            try self.arena.copyIn(device, bt_s, std.mem.sliceAsBytes(self.block_tables[li]));
            self.layer_slices[li] = .{ .kv = kv_s, .bt = bt_s };

            self.layer_vas[li] = .{
                .input_ln_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.input_ln_w", .{li})),
                .post_ln_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.post_ln_w", .{li})),
                .qkv_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.qkv_w", .{li})),
                .kvctx_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.kvctx_w", .{li})),
                .o_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.o_w", .{li})),
                .q_norm_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.q_norm_w", .{li})),
                .k_norm_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.k_norm_w", .{li})),
                .kctx_norm_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.kctx_norm_w", .{li})),
                .gate_up_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.gate_up_w", .{li})),
                .down_w_va = try upF16(allocator, device, &self.arena, src, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.down_w", .{li})),
                .kv_cache_va = kv_s.va,
                .block_table_va = bt_s.va,
                .max_l_blocks = @intCast(max_l_blks),
                .window = win,
            };
        }

        self.ctx_taps_s = try self.arena.alloc(max_ctx_chunk * dspark.NUM_TAPS * H * @sizeOf(u16), 64);
        self.ctx_mix_s = try self.arena.alloc(dspark.LAYERS * max_ctx_chunk * H * @sizeOf(u16), 64);
        self.ctx_kv_s = try self.arena.alloc(max_ctx_chunk * (2 * kv_ch) * @sizeOf(u16), 64);
        self.ctx_pos_s = try self.arena.alloc(max_ctx_chunk * @sizeOf(u32), 64);
        self.ctx_slot_s = try self.arena.alloc(max_ctx_chunk * @sizeOf(i32), 64);
        self.block_ids_s = try self.arena.alloc(max_rows * @sizeOf(u32), 64);
        self.block_pos_s = try self.arena.alloc(max_rows * @sizeOf(u32), 64);
        self.block_slots_s = try self.arena.alloc(max_rows * @sizeOf(i32), 64);
        self.seq_lens_s = try self.arena.alloc(m_cfg.max_reqs * @sizeOf(u32), 64);
        self.resid_s = try self.arena.alloc(max_rows * H * @sizeOf(f32), 64);
        self.xn_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.qkv_s = try self.arena.alloc(max_rows * (q_ch + 2 * kv_ch) * @sizeOf(u16), 64);
        self.q_s = try self.arena.alloc(max_rows * q_ch * @sizeOf(u16), 64);
        self.attn_out_s = try self.arena.alloc(max_rows * q_ch * @sizeOf(u16), 64);
        self.delta_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.gu_s = try self.arena.alloc(max_rows * 2 * inter * @sizeOf(u16), 64);
        self.act_s = try self.arena.alloc(max_rows * inter * @sizeOf(u16), 64);
        self.backbone_out_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.part_m_s = try self.arena.alloc(max_rows * nh * max_splits * @sizeOf(f32), 64);
        self.part_l_s = try self.arena.alloc(max_rows * nh * max_splits * @sizeOf(f32), 64);
        self.part_o_s = try self.arena.alloc(max_rows * nh * max_splits * D * @sizeOf(f32), 64);
        self.f_rnn_s = try self.arena.alloc(m_cfg.max_reqs * H * @sizeOf(u16), 64);
        self.ctx_h_s = try self.arena.alloc(m_cfg.max_reqs * (dspark.BLOCK - 1) * (3 * R) * @sizeOf(f32), 64);
        self.ctx_f_s = try self.arena.alloc(m_cfg.max_reqs * (3 * R) * @sizeOf(f32), 64);
        self.markov_state_s = try self.arena.alloc(m_cfg.max_reqs * R * @sizeOf(f32), 64);
        self.latent_s = try self.arena.alloc(m_cfg.max_reqs * R * @sizeOf(u16), 64);
        self.base_logits_s = try self.arena.alloc(m_cfg.max_reqs * (dspark.BLOCK - 1) * active_vocab * @sizeOf(u16), 64);
        self.step_logits_s = try self.arena.alloc(m_cfg.max_reqs * (dspark.BLOCK - 1) * active_vocab * @sizeOf(u16), 64);
        self.prev_tok_s = try self.arena.alloc(m_cfg.max_reqs * dspark.BLOCK * @sizeOf(u32), 64);
        self.out_tok_s = try self.arena.alloc(m_cfg.max_reqs * dspark.BLOCK * @sizeOf(u32), 64);
        return self;
    }

    fn initRuntimeTail(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: hal.Signal,
        mem_kind: hal.MemKind,
        ec: EngineConfig,
        sl: anytype,
        m0_in: decode.MegaModel,
        p_ws_in: prefill.PrefillWorkspace,
        b_ws_in: batched_decode.BatchedDecodeWorkspace,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
        pack_path: ?[]const u8,
        draft_vocab_path: ?[]const u8,
        tp_opt: ?*TpRuntime,
    ) !ContinuousBatchEngine {
        var m0 = m0_in;
        const p_ws = p_ws_in;
        const b_ws = b_ws_in;
        const tp = tp_opt;

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        var vcn_pool_opt: ?vision.VcnVisionPool = null;
        var dm_opt: ?dspark.DsparkModel = null;
        var vis_pool = try initVisOutPool(device, mem_kind, null);
        errdefer {
            if (vis_pool.arena) |*va| va.deinit(device);
            if (dm_opt) |*dv| dv.deinit();
            if (vcn_pool_opt) |*vp| vp.deinit(null, q1_opt);
            if (vm_opt) |*vv| vv.deinit();
            if (q1_sig_opt) |qs| device.freeSignal(0, qs);
            if (q1_opt) |qh| device.destroyQueue(qh);
        }

        if (vk_opt != null or (dk_opt != null and ec.speculator_mode != .none)) {
            if (pack_path) |pfp| {
                if (fitq2_loader.isFitq2Path(io, pfp)) {
                    const sz = try fitq2_loader.readPackSizing(allocator, io, pfp, if (tp) |t| t.world else 1);
                    const want_vis = !ec.no_vision and vk_opt != null and sz.has_vision;
                    const want_dspark = dk_opt != null and ec.speculator_mode != .none and sz.has_dspark;
                    if (want_vis or want_dspark) {
                        var opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, pfp, .inkling2_loop, false);
                        defer opened.c.close();
                        const src = fitq2_loader.Fitq2Source{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
                        if (want_vis) {
                            q1_opt = try device.createQueue(0, .normal);
                            q1_sig_opt = try device.allocSignal(0);
                            vm_opt = try fitq2_loader.loadVisionFromFitq2(allocator, device, mem_kind, &src, @intCast(ec.vision_max_cells orelse 2048), @intCast(ec.vision_max_images orelse 32));
                            vcn_pool_opt = try vision.VcnVisionPool.init(device, 0);
                            vis_pool = try initVisOutPool(device, mem_kind, vm_opt);
                        }
                        if (want_dspark) {
                            const vocab_sz: u32 = if (opened.mc.vocab_size > 0) opened.mc.vocab_size else m0.vocab_size;
                            const hot_ids = try resolveDraftVocabIdsFromFitq2Path(allocator, io, &src, draft_vocab_path, vocab_sz);
                            defer if (hot_ids) |hi| allocator.free(hi);
                            const dspark_reqs: usize = ec.dspark_max_reqs orelse @min(ec.max_active_seqs, 8);
                            const lm_head_f16_va: u64 = if (tp == null)
                                (if (m0.fitq2_globals) |gl| gl.lm_head.f16_va else m0.lm_head_w_va)
                            else
                                0;
                            dm_opt = try initDsparkFromFitq2(
                                allocator,
                                device,
                                mem_kind,
                                &src,
                                .{
                                    .vocab_rows = vocab_sz,
                                    .max_seq_len = ec.max_seq_len,
                                    .max_reqs = dspark_reqs,
                                },
                                m0.embed_table_va,
                                m0.embed_norm_w_va,
                                lm_head_f16_va,
                                hot_ids,
                            );
                        }
                    }
                } else {
                    var stream = try hix2pack.Hix2PackStream.open(allocator, pfp, true, false);
                    defer stream.deinit();
                    const flags = stream.header.meta.flags;
                    if (!ec.no_vision and vk_opt != null and (flags & 1) != 0) {
                        q1_opt = try device.createQueue(0, .normal);
                        q1_sig_opt = try device.allocSignal(0);
                        vm_opt = try vision.VisionModel.initFromPack(allocator, device, mem_kind, &stream, @intCast(ec.vision_max_cells orelse 2048), @intCast(ec.vision_max_images orelse 32));
                        vcn_pool_opt = try vision.VcnVisionPool.init(device, 0);
                        vis_pool = try initVisOutPool(device, mem_kind, vm_opt);
                    }
                    if (dk_opt != null and ec.speculator_mode != .none and (flags & 2) != 0) {
                        const hot_res = try dspark.resolveDraftVocabIds(allocator, io, &stream, draft_vocab_path, @intCast(stream.header.meta.vocab_size));
                        const hot_ids: ?[]u32 = hot_res.ids;
                        defer if (hot_ids) |hi| allocator.free(hi);
                        const dspark_reqs: usize = ec.dspark_max_reqs orelse @min(ec.max_active_seqs, 8);
                        dm_opt = try dspark.DsparkModel.initFromPack(
                            allocator,
                            device,
                            mem_kind,
                            &stream,
                            m0.embed_table_va,
                            m0.embed_norm_w_va,
                            if (tp == null) m0.lm_head_w_va else 0,
                            hot_ids,
                            dspark_reqs,
                            ec.max_seq_len,
                        );
                    }
                }
            } else if (!ec.no_vision and vk_opt != null) {
                q1_opt = try device.createQueue(0, .normal);
                q1_sig_opt = try device.allocSignal(0);
                vm_opt = try vision.VisionModel.initSynthetic(allocator, device, mem_kind, .{
                    .dim = 128,
                    .mlp_dim = 256,
                    .proj_dim = 256,
                    .out_dim = 256,
                    .num_layers = 2,
                }, @intCast(ec.vision_max_cells orelse 128), @intCast(ec.vision_max_images orelse 16));
                vcn_pool_opt = try vision.VcnVisionPool.init(device, 0);
                vis_pool = try initVisOutPool(device, mem_kind, vm_opt);
            }
        }

        var kv_offload_opt = try KvOffloadRuntime.initForModel(allocator, device, 0, m0.pager.kvPagerConst(), ec.kv_offload_ram_mb, ec.kv_offload_disk_path);
        errdefer if (kv_offload_opt) |*kvo| kvo.deinit();

        const is_real = (pack_path != null);
        const simd_cnt = device.simdCount(0);
        const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
        const tp_w: u32 = if (tp) |t| t.world else 1;
        var out = ContinuousBatchEngine{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .kv_mode = ec.kv_mode,
            .dense_mode = resolveDenseMode(ec.dense_mode, is_real),
            .prefill_chunk = ec.prefill_chunk,
            .mixed_policy = chunk_policy.MixedBatchPolicy.init(.{
                .cu_count = cu_count,
                .tp_world = tp_w,
                .tile_bm = 32,
                .min_fast_m = 64,
                .init_fast_m = 96,
                .fast_path_max_m = @intCast(ec.prefill_chunk),
                .max_chunk = @intCast(ec.prefill_chunk),
                .target_mixed_itl_ms = 100.0,
            }),
            .m = m0,
            .p_ws = p_ws,
            .b_ws = b_ws,
            .p3_k = p3_k,
            .bk = bk,
            .vit_k = vk_opt,
            .vm = vm_opt,
            .q1 = q1_opt,
            .q1_sig = q1_sig_opt,
            .vcn_pool = vcn_pool_opt,
            .image_token_id = ec.image_token_id,
            .vis_pool_arena = vis_pool.arena,
            .vis_out_slots = vis_pool.slices,
            .dk = dk_opt,
            .dm = dm_opt,
            .radix = RadixMod.RadixTree.initWithLayers(allocator, &PagerMod.FULL_VISIT_INDICES),
            .kv_offload = kv_offload_opt,
            .hazards = HazardsMod.HazardTracker.init(),
            .snaps = sl.snaps,
            .vram_snaps = sl.vram_snaps,
            .slots = sl.slots,
            .waiting = std.ArrayList(PendingQueueItem).empty,
            .deltas = std.ArrayList(TokenDelta).empty,
            .spec_k_r = ec.spec_k_r,
            .enable_dspark = if (is_real)
                (dm_opt != null and (ec.speculator_mode == .auto or ec.speculator_mode == .dspark))
            else
                (ec.speculator_mode == .auto or ec.speculator_mode == .dspark),
            .enable_megakernel = ec.enable_megakernel,
            .tp = tp,
        };
        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, q, prof_mode)) |p| {
                out.prof = p;
                out.p_ws.prof = p;
                if (out.tp) |tp_rt| {
                    for (0..tp_rt.world) |r| tp_rt.workspaces[r].prof = p;
                }
                out.syncProfMem();
            } else |_| {}
        }
        return out;
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        draft_vocab_path: ?[]const u8,
        kv_mode: PagerMod.KvCacheMode,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
        blocks_per_visit: usize,
        max_seq_len: usize,
    ) !ContinuousBatchEngine {
        return initFromPackWithConfig(allocator, io, device, q, mem_kind, pack_path, draft_vocab_path, .{
            .kv_mode = kv_mode,
            .blocks_per_visit = blocks_per_visit,
            .max_seq_len = max_seq_len,
        }, p3_k, bk, vk_opt, dk_opt);
    }

    pub fn initFromPackWithConfig(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        draft_vocab_path: ?[]const u8,
        eng_cfg_in: EngineConfig,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
    ) !ContinuousBatchEngine {
        const ec = try validateEngineConfig(eng_cfg_in);
        const sl = try allocEngineSlices(allocator, ec.max_active_seqs, ec.max_snapshots);
        errdefer {
            allocator.free(sl.vram_snaps);
            allocator.free(sl.snaps);
            allocator.free(sl.slots);
        }

        const sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, sig);

        var m = try decode.MegaModel.initFromPackWithOffloadEx(
            allocator,
            device,
            mem_kind,
            pack_path,
            ec.kv_mode,
            ec.max_active_seqs,
            ec.blocks_per_visit,
            ec.max_seq_len,
            false,
            ec.moe_prefill_act == .fp16,
            makeMoeOffloadConfig(ec, 0, mem_kind, null),
            ec.moe_lookahead,
            ec.host_embed,
        );
        errdefer m.deinit();

        try attachHi2V7Runtime(&m, p3_k, null);
        if (PagerMod.isHi2Kv(ec.kv_mode)) {
            if (p3_k.rkv_prefill_kv_prep == null or bk.rkv_batched_kv_prep == null or
                p3_k.rkv_prefill_attn[prefill.rkvModeIdx(ec.kv_mode)] == null or
                bk.rkv_batched_attn[prefill.rkvModeIdx(ec.kv_mode)] == null)
            {
                return error.MissingHi2KvKernels;
            }
        }

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m);
        errdefer p_ws.deinit(device);

        var b_ws = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &m, ec.max_active_seqs);
        b_ws.enable_graphs = ec.enable_graphs;
        b_ws.enforce_zero_eager_decode = ec.enforce_zero_eager_decode;
        errdefer b_ws.deinit(device);

        return initRuntimeTail(
            allocator,
            io,
            device,
            q,
            sig,
            mem_kind,
            ec,
            sl,
            m,
            p_ws,
            b_ws,
            p3_k,
            bk,
            vk_opt,
            dk_opt,
            pack_path,
            draft_vocab_path,
            null,
        );
    }

    pub fn initTpWithConfig(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        pack_path: ?[]const u8,
        draft_vocab_path: ?[]const u8,
        eng_cfg_in: EngineConfig,
        gpu_list: []const u32,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
    ) !ContinuousBatchEngine {
        const w = gpu_list.len;
        if (w < 2 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidArgs;
        const ec = try validateEngineConfig(eng_cfg_in);
        const sl = try allocEngineSlices(allocator, ec.max_active_seqs, ec.max_snapshots);
        errdefer {
            allocator.free(sl.vram_snaps);
            allocator.free(sl.snaps);
            allocator.free(sl.slots);
        }

        var tp_grp = try p2p_tp.TpGroup.initWithOpts(
            allocator,
            io,
            device,
            hsaco_dir,
            topo,
            mem_kind,
            gpu_list,
            8 * 1024 * 1024,
            .{
                .coded_mode = if (util.env.getP2pCodedMode() == .u4) .u4 else .off,
            },
        );
        errdefer tp_grp.deinit();

        const sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, sig);

        const prefill_fp16 = (ec.moe_prefill_act == .fp16);
        const moe_dp0: ?[]u8 = if (w > 1 and ec.moe_offload_disk_path != null)
            try std.fmt.allocPrint(allocator, "{s}.moe.r0", .{ec.moe_offload_disk_path.?})
        else
            null;
        defer if (moe_dp0) |p| allocator.free(p);
        const moe_cfg0 = makeMoeOffloadConfig(ec, 0, mem_kind, moe_dp0);
        var m0 = if (pack_path) |pfp|
            try decode.MegaModel.initFromPackShardedWithOffloadEx(allocator, device, 0, mem_kind, pfp, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false, @intCast(w), 0, tp_grp.state_vas[0], prefill_fp16, moe_cfg0, ec.moe_lookahead, ec.host_embed)
        else
            try decode.MegaModel.initShardedWithOffload(allocator, device, 0, mem_kind, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, @intCast(w), 0, tp_grp.state_vas[0], prefill_fp16, moe_cfg0, ec.moe_lookahead);
        errdefer m0.deinit();
        try m0.resetAllSeqsForKvMode(ec.kv_mode);
        try attachHi2V7Runtime(&m0, p3_k, tp_grp.zero_u32[0]);

        var shared_embed_va: u64 = 0;
        if (ec.host_embed and device.gfxTarget(0) != hal.METAL_GFX_TARGET) {
            if (m0.host_embed_buf) |hb| {
                var dev_indices: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                for (0..w) |ri| dev_indices[ri] = @intCast(ri);
                if (device.grantHostBufferAccess(hb, dev_indices[0..w])) {
                    shared_embed_va = hb.va;
                    const emb_mib = @as(f64, @floatFromInt(hb.size)) / (1024.0 * 1024.0);
                    const saved_mib = emb_mib * @as(f64, @floatFromInt(w - 1));
                    std.debug.print(
                        "[inkling2-weights] shared host_embed=true across {d} ranks ({d:.2} MiB total, saved {d:.2} MiB)\n",
                        .{ w, emb_mib, saved_mib },
                    );
                }
            }
        }

        var p_ws0 = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m0);
        errdefer p_ws0.deinit(device);

        var b_ws0 = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &m0, ec.max_active_seqs);
        b_ws0.enable_graphs = ec.enable_graphs;
        b_ws0.enforce_zero_eager_decode = ec.enforce_zero_eager_decode;
        errdefer b_ws0.deinit(device);

        const tp = try allocator.create(TpRuntime);
        errdefer allocator.destroy(tp);
        tp.* = .{
            .world = @intCast(w),
            .group = tp_grp,
        };
        var q_init: usize = 1;
        var s_init: usize = 1;
        var m_init: usize = 1;
        var ws_init: usize = 1;
        var bws_init: usize = 1;
        var rad_init: usize = 1;
        errdefer {
            for (1..w) |r| {
                if (tp.kv_offloads[r]) |*kvo_r| kvo_r.deinit();
            }
            for (1..rad_init) |r| tp.radices[r].deinit();
            for (1..bws_init) |r| tp.b_workspaces[r].deinit(device);
            for (1..ws_init) |r| tp.workspaces[r].deinit(device);
            for (1..m_init) |r| tp.models[r].deinit();
            for (1..s_init) |r| device.freeSignal(@intCast(r), tp.sigs[r]);
            for (1..q_init) |r| device.destroyQueue(tp.queues[r]);
        }

        for (1..w) |r| {
            tp.kernels[r] = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), vk_opt != null);
            tp.b_kernels[r] = try batched_decode.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), tp.kernels[r]);
            if (PagerMod.isHi2Kv(ec.kv_mode)) {
                if (tp.kernels[r].rkv_prefill_kv_prep == null or tp.b_kernels[r].rkv_batched_kv_prep == null or
                    tp.kernels[r].rkv_prefill_attn[prefill.rkvModeIdx(ec.kv_mode)] == null or
                    tp.b_kernels[r].rkv_batched_attn[prefill.rkvModeIdx(ec.kv_mode)] == null)
                {
                    return error.MissingHi2KvKernels;
                }
            }
            tp.queues[r] = try device.createQueue(@intCast(r), .high);
            q_init = r + 1;
            tp.sigs[r] = try device.allocSignal(@intCast(r));
            s_init = r + 1;
            try device.submitBarrier(tp.queues[r], &.{}, &tp.sigs[r]);
            try device.waitSignal(tp.queues[r], &tp.sigs[r], 5_000_000_000);

            const moe_dp_r: ?[]u8 = if (ec.moe_offload_disk_path) |dp|
                try std.fmt.allocPrint(allocator, "{s}.moe.r{d}", .{ dp, r })
            else
                null;
            defer if (moe_dp_r) |p| allocator.free(p);
            const moe_cfg_r = makeMoeOffloadConfig(ec, @intCast(r), mem_kind, moe_dp_r);
            tp.models[r] = if (pack_path) |pfp|
                try decode.MegaModel.initFromPackShardedWithOffloadAndSharedEmbed(allocator, device, @intCast(r), mem_kind, pfp, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false, @intCast(w), @intCast(r), tp_grp.state_vas[r], prefill_fp16, moe_cfg_r, ec.moe_lookahead, ec.host_embed, shared_embed_va)
            else
                try decode.MegaModel.initShardedWithOffload(allocator, device, @intCast(r), mem_kind, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, @intCast(w), @intCast(r), tp_grp.state_vas[r], prefill_fp16, moe_cfg_r, ec.moe_lookahead);
            m_init = r + 1;
            try tp.models[r].resetAllSeqsForKvMode(ec.kv_mode);
            try attachHi2V7Runtime(&tp.models[r], tp.kernels[r], tp.group.zero_u32[r]);

            tp.workspaces[r] = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &tp.models[r]);
            ws_init = r + 1;

            tp.b_workspaces[r] = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &tp.models[r], ec.max_active_seqs);
            tp.b_workspaces[r].enable_graphs = ec.enable_graphs;
            tp.b_workspaces[r].enforce_zero_eager_decode = ec.enforce_zero_eager_decode;
            bws_init = r + 1;

            tp.radices[r] = RadixMod.RadixTree.initWithLayers(allocator, &PagerMod.FULL_VISIT_INDICES);
            rad_init = r + 1;
            const dp_r = if (ec.kv_offload_disk_path) |dp|
                try std.fmt.allocPrint(allocator, "{s}.r{d}", .{ dp, r })
            else
                null;
            defer if (dp_r) |p| allocator.free(p);
            tp.kv_offloads[r] = try KvOffloadRuntime.initForModel(allocator, device, @intCast(r), tp.models[r].pager.kvPagerConst(), ec.kv_offload_ram_mb, dp_r);
        }

        return initRuntimeTail(
            allocator,
            io,
            device,
            q,
            sig,
            mem_kind,
            ec,
            sl,
            m0,
            p_ws0,
            b_ws0,
            p3_k,
            bk,
            vk_opt,
            dk_opt,
            pack_path,
            draft_vocab_path,
            tp,
        );
    }

    fn stopAllPersistentWorkers(self: *ContinuousBatchEngine) void {
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                tp.models[r].stopPersistentWorker();
            }
        }
        self.m.stopPersistentWorker();
    }

    pub fn deinit(self: *ContinuousBatchEngine) void {
        self.stopAllPersistentWorkers();
        if (self.prof) |p| {
            self.syncProfMem();
            p.printSummaryDebug();
            p.deinit(true);
            self.prof = null;
        }
        self.clearRadixCache();
        if (self.spotlight_head) |*sh| {
            sh.deinit();
            self.spotlight_head = null;
        }
        for (&self.conv_zero_descs) |*cz_opt| {
            if (cz_opt.*) |buf| {
                self.device.freeMem(buf);
                cz_opt.* = null;
            }
        }
        for (&self.spec_snaps) |*sp_opt| {
            if (sp_opt.*) |*sp| {
                sp.deinit(self.device);
                sp_opt.* = null;
            }
        }
        if (self.spec_draft_logits_f16.len > 0) self.allocator.free(self.spec_draft_logits_f16);
        if (self.spec_ver_logits_f32.len > 0) self.allocator.free(self.spec_ver_logits_f32);
        if (self.dec_host_logits_f32.len > 0) self.allocator.free(self.dec_host_logits_f32);
        for (self.slots) |*sl| {
            if (sl.in_use) {
                self.allocator.free(sl.prompt_tokens);
                if (sl.last_taps_bf16.len > 0) self.allocator.free(sl.last_taps_bf16);
                sl.generated.deinit(self.allocator);
                sl.in_use = false;
            }
        }
        for (self.waiting.items) |*wi| {
            if (wi.swapped) |*sw| self.freeSwappedSeqState(sw);
            self.allocator.free(wi.prompt_tokens);
            for (wi.images) |*im| im.deinit();
            self.allocator.free(wi.images);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        self.clearAllSteerBindings();
        if (self.steer) |*st| {
            st.deinit();
            self.steer = null;
        }
        self.radix.deinit();
        if (self.kv_offload) |*kvo| {
            kvo.deinit();
            self.kv_offload = null;
        }
        var vis_drained = if (self.waitPendingVision()) |_| true else |_| false;
        if (self.dm) |*d| d.deinit();
        if (self.vcn_pool) |*vp| {
            if (self.q1) |q1| {
                if (vp.waitPending(q1)) |_| {} else |_| vis_drained = false;
            }
            vp.deinit(if (self.vcn_ctx) |*vc| vc else null, self.q1);
            self.vcn_pool = null;
        }
        if (self.vis_pool_arena) |*va| {
            if (vis_drained) va.deinit(self.device);
            self.vis_pool_arena = null;
        }
        if (self.vm) |*v| v.deinitEx(vis_drained);
        if (self.vcn_ctx) |*vc| vc.deinit();
        if (self.q1_sig) |qs| self.device.freeSignal(0, qs);
        if (self.q1) |qh| self.device.destroyQueue(qh);
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                tp.radices[r].deinit();
                if (tp.kv_offloads[r]) |*kvo_r| {
                    kvo_r.deinit();
                    tp.kv_offloads[r] = null;
                }
                tp.b_workspaces[r].deinit(self.device);
                tp.workspaces[r].deinit(self.device);
                tp.models[r].deinit();
                self.device.freeSignal(@intCast(r), tp.sigs[r]);
                self.device.destroyQueue(tp.queues[r]);
            }
            tp.group.deinit();
            self.allocator.destroy(tp);
            self.tp = null;
        }
        self.allocator.free(self.vram_snaps);
        self.allocator.free(self.snaps);
        self.allocator.free(self.slots);
        self.b_ws.deinit(self.device);
        self.p_ws.deinit(self.device);
        self.m.deinit();
        self.device.freeSignal(0, self.sig);
    }

    pub fn clearRadixCache(self: *ContinuousBatchEngine) void {
        self.stopAllPersistentWorkers();
        const st0: ?*KvOffloadMod.KvOffloadStore = if (self.kv_offload) |*kvo| &kvo.store else null;
        _ = self.radix.clearAllWithOffload(self.m.pager.kvPager(), st0);
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                const st_r: ?*KvOffloadMod.KvOffloadStore = if (tp.kv_offloads[r]) |*kr| &kr.store else null;
                _ = tp.radices[r].clearAllWithOffload(tp.models[r].pager.kvPager(), st_r);
            }
        }
        for (self.snaps) |*ss| {
            if (ss.used) {
                for (0..ss.world) |r| {
                    ss.snaps[r].deinit(self.allocator);
                }
                ss.used = false;
            }
            ss.last_used_seq = 0;
        }
        for (self.vram_snaps) |*vs| {
            if (vs.used) {
                for (0..vs.world) |r| {
                    vs.snaps[r].deinit(self.device);
                }
                vs.used = false;
            }
            vs.last_used_seq = 0;
        }
        self.snap_lru_clock = 0;
    }

    pub fn setEosTokens(self: *ContinuousBatchEngine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn modelInfo(self: *const ContinuousBatchEngine) backend_mod.ModelInfo {
        return .{
            .arch = .inkling2_loop,
            .quant_format = .hi2_v4_1,
            .chat_template = .inkling2,
            .vocab_size = self.m.vocab_size,
            .max_seq_len = self.m.pager.max_seq_len,
            .is_real_weights = self.m.is_real_weights,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .image_token_id = self.image_token_id,
            .supports_vision = (self.vm != null),
            .vision_max_cells = if (self.vm) |*vm| vm.max_cells else 0,
            .vision_max_images = if (self.vm) |*vm| vm.max_images else 0,
            .has_vcn = if (self.vcn_ctx) |*vc| vc.hasHardwareJpeg() else false,
        };
    }

    pub fn backend(self: *ContinuousBatchEngine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(@This(), self);
    }

    pub fn setSpotlightHead(self: *ContinuousBatchEngine, sh: spotlight_head_mod.SpotlightHead) !void {
        try validateSpotlightHeadShape(&sh);
        if (self.spotlight_head) |*old| old.deinit();
        self.spotlight_head = sh;
    }

    pub fn loadSpotlightHead(self: *ContinuousBatchEngine, io: std.Io, path: []const u8) !void {
        var sh = try spotlight_head_mod.SpotlightHead.loadFromFileForShape(
            self.allocator,
            io,
            path,
            SPOTLIGHT_NUM_FULL_VISITS,
            SPOTLIGHT_NUM_Q_HEADS,
        );
        errdefer sh.deinit();
        try self.setSpotlightHead(sh);
    }

    pub fn loadSpotlightHeadFromSlice(self: *ContinuousBatchEngine, data: []const u8) !void {
        var sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(
            self.allocator,
            data,
            SPOTLIGHT_NUM_FULL_VISITS,
            SPOTLIGHT_NUM_Q_HEADS,
        );
        errdefer sh.deinit();
        try self.setSpotlightHead(sh);
    }

    pub fn loadSpotlightKernels(self: *ContinuousBatchEngine, io: std.Io, hsaco_dir: []const u8) !void {
        try validateSpotlightKvMode(self.kv_mode);
        const k0 = try loadSpotlightGqaKernelsForDev(self.allocator, io, self.device, hsaco_dir, self.q.dev_idx);
        var loaded: [abi.HIX2_TP_MAX_WORLD]?SpotlightGqaKernels = @splat(null);
        loaded[0] = k0;
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                loaded[r] = try loadSpotlightGqaKernelsForDev(self.allocator, io, self.device, hsaco_dir, @intCast(r));
            }
        }
        self.spotlight_k = loaded;
    }

    pub fn supportsSpotlight(self: *const ContinuousBatchEngine) bool {
        if (self.tp != null or self.spotlight_k[0] == null) return false;
        return self.m.num_heads == SPOTLIGHT_NUM_Q_HEADS and
            self.m.num_kv_heads != 0 and
            (self.m.num_heads % self.m.num_kv_heads) == 0;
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

    pub const SpotlightCaptureCtx = struct {
        eng: *ContinuousBatchEngine,
        ctx_start: u32,
        ctx_len: u32,
        query_start: u32,
        query_end: u32,
        inv_q_total: f32,
        per_head: bool,
        lse_va: u64,
        out_scores_va: u64,
        layer_active: [SPOTLIGHT_NUM_FULL_VISITS]bool = @splat(false),
        layer_head_w_va: [SPOTLIGHT_NUM_FULL_VISITS]u64 = @splat(0),
        layer_head_inv_temp_va: [SPOTLIGHT_NUM_FULL_VISITS]u64 = @splat(0),

        pub fn onVisit(ctx_ptr: *anyopaque, q_handle: hal.QueueHandle, args: prefill.SpotlightVisitArgs) anyerror!void {
            const self: *SpotlightCaptureCtx = @ptrCast(@alignCast(ctx_ptr));
            const sub_i = fullVisitSubIdx(args.visit_idx) orelse return;
            if (!self.layer_active[sub_i]) return;
            const sl = computeSpotlightProbeSlice(args.q_pos_start, args.q_m, self.query_start, self.query_end) orelse return;
            const nh: u64 = self.eng.m.num_heads;
            const q_va = args.q_raw_va + @as(u64, sl.q_off) * nh * cfg.head_dim * @sizeOf(u16);
            const sinks_va = args.sinks_va + @as(u64, sl.q_off) * nh * @sizeOf(f32);
            const out_va = if (self.per_head)
                self.out_scores_va + @as(u64, sub_i) * nh * self.ctx_len * @sizeOf(f32)
            else
                self.out_scores_va;
            try self.eng.scoreQueryVisitQ(
                args.rank,
                q_handle,
                args.visit_idx,
                args.seq_idx,
                q_va,
                sl.q_m,
                sl.q_pos_start,
                self.ctx_start,
                self.ctx_len,
                self.lse_va,
                if (self.per_head) 0 else self.layer_head_w_va[sub_i],
                self.layer_head_inv_temp_va[sub_i],
                sinks_va,
                out_va,
                self.inv_q_total,
                .{ .barrier = true, .flush_doorbell = false },
            );
        }
    };

    pub fn validateSpotlightRequest(self: *const ContinuousBatchEngine, req: backend_mod.SpotlightRequest) !void {
        try validateSpotlightKvMode(self.kv_mode);
        if (self.spotlight_head) |*sh| {
            try validateSpotlightHeadShape(sh);
        }
        const prefix_len = req.prefix_tokens.len;
        if (prefix_len == 0 or req.queries.len == 0 or
            req.ctx_tok_end <= req.ctx_tok_start or
            req.ctx_tok_end > prefix_len or
            req.heads.len > backend_mod.MAX_SPOTLIGHT_HEADS)
        {
            return error.InvalidSpotlightRequest;
        }
        const max_seq = self.m.pager.max_seq_len;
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

    /// Launches shared `hix2-kir` GQA Spotlight LSE + accum kernels for one Inkling-2
    /// full-attention visit (`v in PagerMod.FULL_VISIT_INDICES`). Requires caller to
    /// supply the visit's `q_raw_va` (e.g. from the forthcoming `prefill.zig` visit hook).
    pub fn scoreQueryVisitQ(
        self: *ContinuousBatchEngine,
        rank: usize,
        q_handle: hal.QueueHandle,
        visit_idx: usize,
        seq_idx: usize,
        q_raw_va: u64,
        q_m: u32,
        q_pos_start: u32,
        ctx_start: u32,
        ctx_len: u32,
        lse_l2_va: u64,
        head_weights_va: u64,
        head_inv_temps_va: u64,
        sinks_va: u64,
        out_scores_va: u64,
        inv_q_total: f32,
        opts: hal.DispatchOpts,
    ) !void {
        const sk = self.spotlight_k[rank] orelse return error.SpotlightNotSupported;
        const m_ptr: *const decode.MegaModel = if (rank == 0) &self.m else blk: {
            const tp = self.tp orelse return error.InvalidArgs;
            if (rank >= @as(usize, @intCast(tp.world))) return error.InvalidArgs;
            break :blk &tp.models[rank];
        };
        const ve = PagerMod.VISIT_TABLE[visit_idx];
        const lay = &m_ptr.layer_descs[ve.layer_idx];
        const args = try buildSpotlightGqaArgs(.{
            .visit_idx = visit_idx,
            .q_va = q_raw_va,
            .q_scale_va = lay.q_scale_va,
            .kv_pool_va = m_ptr.visit_descs[visit_idx].kv_pool_va,
            .block_table_va = m_ptr.pager.blockTableVaForSeq(visit_idx, seq_idx),
            .lse_l2_va = lse_l2_va,
            .head_weights_va = head_weights_va,
            .head_inv_temps_va = head_inv_temps_va,
            .sinks_va = sinks_va,
            .out_scores_va = out_scores_va,
            .num_q_heads = m_ptr.num_heads,
            .num_kv_heads = m_ptr.num_kv_heads,
            .kv_mode = self.kv_mode,
            .q_m = q_m,
            .q_pos_start = q_pos_start,
            .ctx_start = ctx_start,
            .ctx_len = ctx_len,
            .inv_q_total = inv_q_total,
        });
        try submitSpotlightGqaLayer(self.device, q_handle, sk, &args, opts);
    }

    pub fn spotlightScore(
        self: *ContinuousBatchEngine,
        allocator: std.mem.Allocator,
        req: backend_mod.SpotlightRequest,
    ) anyerror!backend_mod.SpotlightResult {
        if (self.hasActiveWork()) return error.EngineBusy;
        if (self.tp != null or self.spotlight_k[0] == null) return error.SpotlightNotSupported;
        if (self.m.num_heads != SPOTLIGHT_NUM_Q_HEADS or self.m.num_kv_heads == 0) {
            return error.SpotlightNotSupported;
        }
        try self.validateSpotlightRequest(req);

        const prefix_len = req.prefix_tokens.len;
        const ctx_len = req.ctx_tok_end - req.ctx_tok_start;
        const max_seq = self.m.pager.max_seq_len;
        const use_sidecar = (self.spotlight_head != null and req.heads.len == 0);
        const sidecar_needs_per_head = spotlightSidecarNeedsPerHead(
            use_sidecar,
            if (self.spotlight_head) |sh| sh.mlp_hidden else 0,
            req.num_lines,
            ctx_len,
            max_seq,
        );
        const capture_per_head = req.per_head or sidecar_needs_per_head;

        var cap = SpotlightCaptureCtx{
            .eng = self,
            .ctx_start = @intCast(req.ctx_tok_start),
            .ctx_len = @intCast(ctx_len),
            .query_start = 0,
            .query_end = 0,
            .inv_q_total = 1.0,
            .per_head = capture_per_head,
            .lse_va = 0,
            .out_scores_va = 0,
        };

        var layer_weights: [SPOTLIGHT_NUM_FULL_VISITS][SPOTLIGHT_NUM_Q_HEADS]f32 = @splat(@splat(0.0));
        if (req.heads.len > 0) {
            var sub_by_layer: [PagerMod.NUM_VISITS]?usize = @splat(null);
            for (PagerMod.FULL_VISIT_INDICES, 0..) |fv, fi| sub_by_layer[fv] = fi;
            const flat_weights = try allocator.alloc(f32, SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS);
            defer allocator.free(flat_weights);
            @memset(flat_weights, 0.0);
            try backend_mod.normalizeSpotlightHeadWeights(
                allocator,
                req.heads,
                &sub_by_layer,
                SPOTLIGHT_NUM_FULL_VISITS,
                SPOTLIGHT_NUM_Q_HEADS,
                flat_weights,
            );
            for (0..SPOTLIGHT_NUM_FULL_VISITS) |fi| {
                const src = flat_weights[fi * SPOTLIGHT_NUM_Q_HEADS ..][0..SPOTLIGHT_NUM_Q_HEADS];
                @memcpy(&layer_weights[fi], src);
                var active = capture_per_head;
                for (src) |w| {
                    if (w != 0.0) active = true;
                }
                cap.layer_active[fi] = active;
            }
        } else if (use_sidecar) {
            const sh = self.spotlight_head.?;
            for (0..SPOTLIGHT_NUM_FULL_VISITS) |fi| {
                const off = fi * SPOTLIGHT_NUM_Q_HEADS;
                @memcpy(&layer_weights[fi], sh.head_weights[off .. off + SPOTLIGHT_NUM_Q_HEADS]);
                cap.layer_active[fi] = true;
            }
        } else {
            const first_fi: usize = switch (req.thinking) {
                .low => SPOTLIGHT_NUM_FULL_VISITS - @max(@as(usize, 1), SPOTLIGHT_NUM_FULL_VISITS / 3),
                .med => SPOTLIGHT_NUM_FULL_VISITS / 2,
                .high, .max => 0,
            };
            const active_layers = SPOTLIGHT_NUM_FULL_VISITS - first_fi;
            const uniform_w: f32 = 1.0 / @as(f32, @floatFromInt(active_layers * SPOTLIGHT_NUM_Q_HEADS));
            for (first_fi..SPOTLIGHT_NUM_FULL_VISITS) |fi| {
                @memset(&layer_weights[fi], uniform_w);
                cap.layer_active[fi] = true;
            }
            if (capture_per_head) {
                @memset(&cap.layer_active, true);
            }
        }

        var gpu_idle = true;
        const lse_bytes = @as(usize, self.prefill_chunk) * SPOTLIGHT_NUM_Q_HEADS * @sizeOf(f32);
        const lse_buf = try self.device.allocMem(self.q.dev_idx, lse_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(lse_buf);
        cap.lse_va = lse_buf.va;

        const out_elems = if (capture_per_head)
            std.math.mul(usize, SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS, ctx_len) catch return error.InvalidSpotlightRequest
        else
            ctx_len;
        const out_bytes = std.math.mul(usize, out_elems, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
        const out_buf = try self.device.allocMem(self.q.dev_idx, out_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(out_buf);
        const out_host_bytes = out_buf.host_ptr orelse return error.OutOfMemory;
        cap.out_scores_va = out_buf.va;

        var hw_buf_opt: ?hal.GpuBuf = null;
        defer if (gpu_idle) {
            if (hw_buf_opt) |hb| self.device.freeMem(hb);
        };
        if (!capture_per_head) {
            const hw_bytes = SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS * @sizeOf(f32);
            const hw_buf = try self.device.allocMem(self.q.dev_idx, hw_bytes, .host_pinned);
            hw_buf_opt = hw_buf;
            const hw_ptr = hw_buf.host_ptr orelse return error.OutOfMemory;
            const hw_f32: [*]f32 = @ptrCast(@alignCast(hw_ptr));
            for (0..SPOTLIGHT_NUM_FULL_VISITS) |fi| {
                const off = fi * SPOTLIGHT_NUM_Q_HEADS;
                @memcpy(hw_f32[off .. off + SPOTLIGHT_NUM_Q_HEADS], &layer_weights[fi]);
                cap.layer_head_w_va[fi] = hw_buf.va + off * @sizeOf(f32);
            }
        }

        var inv_t_buf_opt: ?hal.GpuBuf = null;
        defer if (gpu_idle) {
            if (inv_t_buf_opt) |ib| self.device.freeMem(ib);
        };
        if (use_sidecar) {
            const sh = self.spotlight_head.?;
            if (sh.has_nonunit_temps) {
                const it_bytes = SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS * @sizeOf(f32);
                const it_buf = try self.device.allocMem(self.q.dev_idx, it_bytes, .host_pinned);
                inv_t_buf_opt = it_buf;
                const it_ptr = it_buf.host_ptr orelse return error.OutOfMemory;
                const it_f32: [*]f32 = @ptrCast(@alignCast(it_ptr));
                for (0..SPOTLIGHT_NUM_FULL_VISITS) |fi| {
                    const off = fi * SPOTLIGHT_NUM_Q_HEADS;
                    @memcpy(it_f32[off .. off + SPOTLIGHT_NUM_Q_HEADS], sh.layerInvTemps(fi));
                    cap.layer_head_inv_temp_va[fi] = it_buf.va + off * @sizeOf(f32);
                }
            }
        }

        self.p_ws.spotlight = null;
        defer self.p_ws.spotlight = null;

        var snap_opt: ?prefill.VramSeqSnapshot = null;
        defer if (gpu_idle) {
            if (snap_opt) |*sn| sn.deinit(self.device);
        };
        defer if (gpu_idle) {
            self.m.pager.freeSequence(0);
        };
        errdefer {
            if (self.device.submitBarrier(self.q, &.{}, &self.sig)) |_| {
                self.device.waitSignal(self.q, &self.sig, 60_000_000_000) catch {
                    gpu_idle = false;
                };
            } else |_| {
                gpu_idle = false;
            }
        }

        // Evict idle cached radix blocks if needed so sequence 0 has room for prefix + query.
        var max_q_len: usize = 0;
        for (req.queries) |qr| max_q_len = @max(max_q_len, qr.tokens.len);
        const total_blks_needed = std.math.divCeil(usize, prefix_len + max_q_len + 2, PagerMod.BLOCK_SIZE) catch return error.InvalidSpotlightRequest;
        var free_now = self.m.pager.freeBlocksRemaining(PagerMod.FULL_VISIT_INDICES[0]);
        for (PagerMod.FULL_VISIT_INDICES[1..]) |fv| {
            free_now = @min(free_now, self.m.pager.freeBlocksRemaining(fv));
        }
        while (free_now < total_blks_needed) {
            const evicted = self.evictRadixLruAllRanks(total_blks_needed - free_now);
            if (evicted == 0) break;
            free_now = self.m.pager.freeBlocksRemaining(PagerMod.FULL_VISIT_INDICES[0]);
            for (PagerMod.FULL_VISIT_INDICES[1..]) |fv| {
                free_now = @min(free_now, self.m.pager.freeBlocksRemaining(fv));
            }
        }

        // Phase 1: Prefill the shared context prefix once (hook disabled).
        try self.zeroSeqConvStates(0);
        var ppos: usize = 0;
        while (ppos < prefix_len) {
            const chunk = @min(self.prefill_chunk, prefix_len - ppos);
            try prefill.runPrefillSeqRange48VisitEx(
                &self.m,
                &self.p_ws,
                self.q,
                &self.sig,
                self.p3_k,
                self.kv_mode,
                0,
                ppos,
                req.prefix_tokens[ppos .. ppos + chunk],
                false,
                null,
                null,
                .{},
                null,
                null,
                null,
            );
            ppos += chunk;
            self.total_prefill_tokens_computed += chunk;
        }
        if (req.queries.len > 1) {
            if (self.p3_k.batch_copy_u32) |copy_k| {
                var sn = try prefill.VramSeqSnapshot.init(self.device, &self.m, prefix_len);
                errdefer sn.deinit(self.device);
                try sn.saveFromSeq(&self.m, self.q, &self.sig, copy_k, 0);
                snap_opt = sn;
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

        const out_f32: [*]const f32 = @ptrCast(@alignCast(out_host_bytes));

        // Phase 2: Evaluate each query suffix against the shared prefix KV cache with hook armed.
        for (req.queries, 0..) |q_item, qi| {
            if (qi > 0) {
                self.p_ws.spotlight = null;
                if (snap_opt) |*sn| {
                    try sn.restoreToSeq(&self.m, self.q, &self.sig, self.p3_k.batch_copy_u32.?, 0);
                } else {
                    try self.zeroSeqConvStates(0);
                    var rpos: usize = 0;
                    while (rpos < prefix_len) {
                        const ch = @min(self.prefill_chunk, prefix_len - rpos);
                        try prefill.runPrefillSeqRange48VisitEx(
                            &self.m,
                            &self.p_ws,
                            self.q,
                            &self.sig,
                            self.p3_k,
                            self.kv_mode,
                            0,
                            rpos,
                            req.prefix_tokens[rpos .. rpos + ch],
                            false,
                            null,
                            null,
                            .{},
                            null,
                            null,
                            null,
                        );
                        rpos += ch;
                        self.total_prefill_tokens_computed += ch;
                    }
                }
            }

            @memset(out_host_bytes[0..out_bytes], 0);
            const q_end = q_item.resolvedEnd();
            cap.query_start = @intCast(prefix_len + q_item.probe_start);
            cap.query_end = @intCast(prefix_len + q_end);
            cap.inv_q_total = 1.0 / @as(f32, @floatFromInt(q_end - q_item.probe_start));
            self.p_ws.spotlight = .{ .ctx = &cap, .onVisit = SpotlightCaptureCtx.onVisit };

            var q_off: usize = 0;
            while (q_off < q_item.tokens.len) {
                const chunk = @min(self.prefill_chunk, q_item.tokens.len - q_off);
                try prefill.runPrefillSeqRange48VisitEx(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    0,
                    prefix_len + q_off,
                    q_item.tokens[q_off .. q_off + chunk],
                    false,
                    null,
                    null,
                    .{},
                    null,
                    null,
                    null,
                );
                q_off += chunk;
                self.total_prefill_tokens_computed += chunk;
            }
            self.p_ws.spotlight = null;

            if (capture_per_head and !req.per_head and use_sidecar) {
                const sh = &self.spotlight_head.?;
                const scored = try sh.scoreTokensAndLines(
                    allocator,
                    out_f32[0 .. SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS * ctx_len],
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
                const head_scores = try allocator.alloc(backend_mod.SpotlightHeadScores, SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS);
                var h_done: usize = 0;
                errdefer {
                    for (head_scores[0..h_done]) |hs| allocator.free(hs.token_scores);
                    allocator.free(head_scores);
                }
                for (PagerMod.FULL_VISIT_INDICES, 0..) |fv, fi| {
                    for (0..SPOTLIGHT_NUM_Q_HEADS) |h| {
                        const src_off = (fi * SPOTLIGHT_NUM_Q_HEADS + h) * ctx_len;
                        const h_buf = try allocator.alloc(f32, ctx_len);
                        @memcpy(h_buf, out_f32[src_off .. src_off + ctx_len]);
                        const w = layer_weights[fi][h];
                        if (w != 0.0) {
                            for (0..ctx_len) |ti| token_scores[ti] += h_buf[ti] * w;
                        }
                        head_scores[h_done] = .{
                            .layer = @intCast(fv),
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
                        out_f32[0 .. SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS * ctx_len],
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

    pub fn hasActiveWork(self: *const ContinuousBatchEngine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn enqueue(
        self: *ContinuousBatchEngine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (prompt_tokens.len == 0) return error.InvalidPrompt;
        if (images.len > 0) {
            const vm = &(self.vm orelse return error.VisionNotSupportedYet);
            if (images.len > vm.max_images) return error.VisionBudgetExceeded;
            var req_cells: usize = 0;
            for (images) |im| req_cells += im.cellCount();
            if (req_cells > vm.max_cells) return error.VisionBudgetExceeded;
        }
        const id = self.next_req_id;
        self.next_req_id += 1;
        const owned = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(owned);
        try self.waiting.append(self.allocator, .{
            .req_id = id,
            .prompt_tokens = owned,
            .images = images,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        prof_mod.usdtProbe2("hix2", "req_enqueue", id, owned.len);
        if (self.prof) |p| p.onEnqueue(id, owned.len);
        return id;
    }

    pub fn takeDeltas(self: *ContinuousBatchEngine, allocator: std.mem.Allocator) ![]TokenDelta {
        const res = try allocator.dupe(TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return res;
    }

    fn purgeDeltasForReq(self: *ContinuousBatchEngine, req_id: u64) void {
        var di: usize = self.deltas.items.len;
        while (di > 0) {
            di -= 1;
            if (self.deltas.items[di].req_id == req_id) {
                _ = self.deltas.orderedRemove(di);
            }
        }
    }

    fn releaseSlotVisPool(self: *ContinuousBatchEngine, sl: *ActiveRequest) void {
        if (sl.vis_pool_slot) |vp| {
            if (vp < VIS_OUT_SLOTS) self.vis_out_used[vp] = false;
            sl.vis_pool_slot = null;
        }
    }

    fn rankOffloadStore(self: *ContinuousBatchEngine, rank: usize) ?*KvOffloadMod.KvOffloadStore {
        if (rank == 0) {
            return if (self.kv_offload) |*kvo| &kvo.store else null;
        }
        if (self.tp) |tp| {
            return if (tp.kv_offloads[rank]) |*kr| &kr.store else null;
        }
        return null;
    }

    fn freeSwappedSeqState(self: *ContinuousBatchEngine, sw: *SwappedSeqState) void {
        const w: usize = @intCast(sw.world);
        for (0..w) |r| {
            if (self.rankOffloadStore(r)) |st_r| {
                st_r.freeSwappedSeq(self.allocator, &sw.swapped_kv[r]);
            }
            sw.snaps[r].deinit(self.allocator);
        }
        sw.generated.deinit(self.allocator);
        if (sw.last_taps_bf16.len > 0) {
            self.allocator.free(sw.last_taps_bf16);
            sw.last_taps_bf16 = &.{};
        }
    }

    pub fn cancelRequest(self: *ContinuousBatchEngine, req_id: u64) bool {
        if (req_id == 0) return false;
        for (self.waiting.items, 0..) |wi, idx| {
            if (wi.req_id == req_id) {
                var removed = self.waiting.orderedRemove(idx);
                if (removed.swapped) |*sw| self.freeSwappedSeqState(sw);
                self.allocator.free(removed.prompt_tokens);
                for (removed.images) |*im| im.deinit();
                self.allocator.free(removed.images);
                self.purgeDeltasForReq(req_id);
                self.total_requests_cancelled += 1;
                prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
                if (self.prof) |p| p.onCancel(req_id);
                return true;
            }
        }
        for (self.slots, 0..) |*sl, si| {
            if (sl.in_use and sl.req_id == req_id) {
                self.stopAllPersistentWorkers();
                self.m.pager.freeSequence(si);
                if (PagerMod.isHi2Kv(self.kv_mode)) self.m.resetRkvSideSlot(si) catch {};
                if (self.tp) |tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| {
                        tp.models[r].pager.freeSequence(si);
                        if (PagerMod.isHi2Kv(self.kv_mode)) tp.models[r].resetRkvSideSlot(si) catch {};
                    }
                }
                self.allocator.free(sl.prompt_tokens);
                if (sl.last_taps_bf16.len > 0) self.allocator.free(sl.last_taps_bf16);
                sl.generated.deinit(self.allocator);
                self.releaseSlotVisPool(sl);
                sl.* = .{};
                self.purgeDeltasForReq(req_id);
                self.total_requests_cancelled += 1;
                prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
                if (self.prof) |p| p.onCancel(req_id);
                return true;
            }
        }
        return false;
    }

    pub fn attachVcn(self: *ContinuousBatchEngine, drm_render_minor: u32) !void {
        if (drm_render_minor == 0) return;
        if (self.vcn_ctx) |*vc| vc.deinit();
        self.vcn_ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
    }

    pub fn snapshotMetrics(self: *const ContinuousBatchEngine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = if (self.tp) |tp| tp.world else 1,
            .kv_blocks_free = self.m.pager.freeBlocksRemaining(5),
            .kv_blocks_total = self.m.pager.blocks_per_visit,
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_megakernel_steps = self.total_megakernel_steps,
            .total_spec_steps = self.total_spec_steps,
            .total_spec_proposed = self.total_spec_proposed,
            .total_spec_accepted = self.total_spec_accepted,
            .total_vision_calls = self.total_vision_calls,
            .total_vcn_decodes = self.total_vcn_decodes,
            .total_preemptions = self.total_preemptions,
            .total_radix_evictions = self.total_radix_evictions,
            .total_ragged_steps = self.total_ragged_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    fn touchSnapSlot(self: *ContinuousBatchEngine, ss_idx: u32) void {
        self.snap_lru_clock += 1;
        if (self.useVramSnaps()) {
            if (ss_idx < self.vram_snaps.len and self.vram_snaps[ss_idx].used) {
                self.vram_snaps[ss_idx].last_used_seq = self.snap_lru_clock;
            }
        } else {
            if (ss_idx < self.snaps.len and self.snaps[ss_idx].used) {
                self.snaps[ss_idx].last_used_seq = self.snap_lru_clock;
            }
        }
    }

    fn freeSnapSlotAllRanks(self: *ContinuousBatchEngine, ss_idx: u32) void {
        self.radix.detachSnapshotSlot(ss_idx);
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| tp.radices[r].detachSnapshotSlot(ss_idx);
        }
        if (self.useVramSnaps()) {
            if (ss_idx < self.vram_snaps.len and self.vram_snaps[ss_idx].used) {
                const vs = &self.vram_snaps[ss_idx];
                for (0..vs.world) |r| vs.snaps[r].deinit(self.device);
                vs.used = false;
                vs.last_used_seq = 0;
            }
        } else {
            if (ss_idx < self.snaps.len and self.snaps[ss_idx].used) {
                const ss = &self.snaps[ss_idx];
                for (0..ss.world) |r| ss.snaps[r].deinit(self.allocator);
                ss.used = false;
                ss.last_used_seq = 0;
            }
        }
    }

    fn allocOrRecycleSnapSlot(self: *ContinuousBatchEngine) ?u32 {
        if (self.useVramSnaps()) {
            if (self.vram_snaps.len == 0) return null;
            var lru_idx: usize = 0;
            var min_clk: u64 = std.math.maxInt(u64);
            for (self.vram_snaps, 0..) |*vs, idx| {
                if (!vs.used) return @intCast(idx);
                if (vs.last_used_seq < min_clk) {
                    min_clk = vs.last_used_seq;
                    lru_idx = idx;
                }
            }
            self.freeSnapSlotAllRanks(@intCast(lru_idx));
            return @intCast(lru_idx);
        } else {
            if (self.snaps.len == 0) return null;
            var lru_idx: usize = 0;
            var min_clk: u64 = std.math.maxInt(u64);
            for (self.snaps, 0..) |*ss, idx| {
                if (!ss.used) return @intCast(idx);
                if (ss.last_used_seq < min_clk) {
                    min_clk = ss.last_used_seq;
                    lru_idx = idx;
                }
            }
            self.freeSnapSlotAllRanks(@intCast(lru_idx));
            return @intCast(lru_idx);
        }
    }

    fn evictRadixLruAllRanks(self: *ContinuousBatchEngine, min_blocks_needed: usize) usize {
        if (min_blocks_needed == 0) return 0;
        var demoted: usize = 0;
        if (self.kv_offload) |*kvo| {
            demoted = self.radix.demoteLruToOffload(self.m.pager.kvPager(), &kvo.store, min_blocks_needed) catch 0;
            if (demoted > 0) {
                self.total_kv_offload_demotions += demoted;
                if (self.tp) |tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| {
                        if (tp.kv_offloads[r]) |*kr| {
                            _ = tp.radices[r].demoteLruToOffload(tp.models[r].pager.kvPager(), &kr.store, demoted) catch 0;
                        }
                    }
                }
            }
        }
        const rem_needed = min_blocks_needed -| demoted;
        if (rem_needed == 0) return demoted;

        var rel_snaps = std.ArrayList(u32).empty;
        defer rel_snaps.deinit(self.allocator);
        const st0: ?*KvOffloadMod.KvOffloadStore = if (self.kv_offload) |*kvo| &kvo.store else null;
        const freed_blocks = self.radix.evictLruWithSnapsEx(self.m.pager.kvPager(), st0, rem_needed, &rel_snaps, self.allocator, false);
        if (freed_blocks > 0) {
            if (self.tp) |tp| {
                const w: usize = @intCast(tp.world);
                for (1..w) |r| {
                    const st_r: ?*KvOffloadMod.KvOffloadStore = if (tp.kv_offloads[r]) |*kr| &kr.store else null;
                    _ = tp.radices[r].evictLruWithSnapsEx(tp.models[r].pager.kvPager(), st_r, freed_blocks, null, null, false);
                }
            }
            for (rel_snaps.items) |ss_idx| {
                self.freeSnapSlotAllRanks(ss_idx);
            }
            self.total_radix_evictions += freed_blocks;
        }
        return demoted + freed_blocks;
    }

    fn preemptSlot(self: *ContinuousBatchEngine, slot_idx: usize) !void {
        var sl = &self.slots[slot_idx];
        if (!sl.in_use) return;
        self.stopAllPersistentWorkers();

        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        const num_full_blocks: usize = if (sl.seq_pos > 0)
            (@as(usize, sl.seq_pos) + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE
        else
            0;

        var can_live_swap = (self.kv_offload != null and sl.phase == .decoding and num_full_blocks > 0 and !sl.has_vision and self.dm == null);
        if (can_live_swap) {
            for (0..w) |r| {
                const st_r = self.rankOffloadStore(r) orelse {
                    can_live_swap = false;
                    break;
                };
                if (st_r.freeRamSlots() + st_r.freeDiskSlots() < num_full_blocks) {
                    can_live_swap = false;
                    break;
                }
            }
        }

        if (can_live_swap) {
            var sw = SwappedSeqState{
                .world = @intCast(w),
                .num_full_blocks = num_full_blocks,
                .seq_pos = sl.seq_pos,
                .last_tok = sl.last_tok,
                .prefill_cursor = sl.prefill_cursor,
                .max_new_tokens = sl.max_new_tokens,
                .shared_prefix_len = sl.shared_prefix_len,
                .cached_prompt_tokens = sl.cached_prompt_tokens,
                .prefix_snap_target = sl.prefix_snap_target,
                .next_snap_checkpoint = sl.next_snap_checkpoint,
                .snap_step = sl.snap_step,
                .generated = sl.generated,
                .last_taps_bf16 = sl.last_taps_bf16,
            };
            var snaps_saved: usize = 0;
            errdefer for (0..snaps_saved) |r| sw.snaps[r].deinit(self.allocator);
            for (0..w) |r| {
                const m_r: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                sw.snaps[r] = try prefill.SeqPrefixSnapshot.init(self.allocator, m_r, sl.seq_pos);
                snaps_saved = r + 1;
                try sw.snaps[r].saveFromSeq(m_r, slot_idx);
            }
            sw.swa_blocks = sw.snaps[0].swa_num_blocks;

            var kv_saved: usize = 0;
            errdefer for (0..kv_saved) |r| {
                if (self.rankOffloadStore(r)) |st_r| st_r.freeSwappedSeq(self.allocator, &sw.swapped_kv[r]);
            };
            for (0..w) |r| {
                const m_r: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                const st_r = self.rankOffloadStore(r).?;
                sw.swapped_kv[r] = try st_r.offloadSeqToRam(self.allocator, m_r.pager.kvPager(), self.radix.trackedLayers(), slot_idx, num_full_blocks);
                kv_saved = r + 1;
            }

            const item = PendingQueueItem{
                .req_id = sl.req_id,
                .prompt_tokens = sl.prompt_tokens,
                .images = try self.allocator.alloc(mm.DecodedImage, 0),
                .sampling = sl.sampling,
                .eos_token_id = sl.eos_token_id,
                .prior_generated = sl.prior_generated,
                .orig_prompt_tokens = sl.displayPromptTokens(),
                .swapped = sw,
            };
            try self.waiting.insert(self.allocator, 0, item);
            if (self.prof) |p| p.onPreempt(sl.req_id);
            self.releaseSlotVisPool(sl);
            sl.* = .{};
            self.total_preemptions += 1;
            self.total_seq_swaps_out += 1;
            return;
        }

        const gen_len = sl.generated.items.len;
        const orig_p = sl.displayPromptTokens();
        const combined = try self.allocator.alloc(u32, sl.prompt_tokens.len + gen_len);
        errdefer self.allocator.free(combined);
        @memcpy(combined[0..sl.prompt_tokens.len], sl.prompt_tokens);
        if (gen_len > 0) {
            @memcpy(combined[sl.prompt_tokens.len..], sl.generated.items);
        }

        var next_samp = sl.sampling;
        if (gen_len < next_samp.max_tokens) {
            next_samp.max_tokens -= @intCast(gen_len);
        } else {
            next_samp.max_tokens = 1;
        }

        const item = PendingQueueItem{
            .req_id = sl.req_id,
            .prompt_tokens = combined,
            .images = try self.allocator.alloc(mm.DecodedImage, 0),
            .sampling = next_samp,
            .eos_token_id = sl.eos_token_id,
            .prior_generated = sl.prior_generated + gen_len,
            .orig_prompt_tokens = orig_p,
            .preserved_cached_prompt_tokens = sl.cached_prompt_tokens,
        };
        try self.waiting.insert(self.allocator, 0, item);

        self.m.pager.freeSequence(slot_idx);
        if (PagerMod.isHi2Kv(self.kv_mode)) self.m.resetRkvSideSlot(slot_idx) catch {};
        if (self.tp) |tp| {
            for (1..w) |r| {
                tp.models[r].pager.freeSequence(slot_idx);
                if (PagerMod.isHi2Kv(self.kv_mode)) tp.models[r].resetRkvSideSlot(slot_idx) catch {};
            }
        }
        self.allocator.free(sl.prompt_tokens);
        if (sl.last_taps_bf16.len > 0) self.allocator.free(sl.last_taps_bf16);
        sl.generated.deinit(self.allocator);
        if (self.prof) |p| p.onPreempt(sl.req_id);
        self.releaseSlotVisPool(sl);
        sl.* = .{};
        self.total_preemptions += 1;
    }

    fn activeSlotCount(self: *const ContinuousBatchEngine) usize {
        var n: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) n += 1;
        }
        return n;
    }

    fn reservedPrefillBlocks(self: *const ContinuousBatchEngine) usize {
        var res: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.phase == .needs_prefill and sl.prompt_tokens.len > sl.prefill_cursor) {
                const rem = sl.prompt_tokens.len - sl.prefill_cursor;
                res += (rem + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            }
        }
        return res;
    }

    fn ensureKvBudgetWithPreempt(self: *ContinuousBatchEngine, min_free_blocks: usize, exclude_slot: ?usize) !bool {
        var free_now = self.m.pager.freeBlocksRemaining(5);
        if (free_now >= min_free_blocks) return true;

        _ = self.evictRadixLruAllRanks(min_free_blocks - free_now);
        free_now = self.m.pager.freeBlocksRemaining(5);
        if (free_now >= min_free_blocks) return true;

        while (free_now < min_free_blocks) {
            var victim: ?usize = null;
            // Prefer preempting the lowest-priority decoding slot (no vision lock, most tail position), else text prefill.
            var i: usize = self.slots.len;
            while (i > 0) {
                i -= 1;
                if (exclude_slot != null and exclude_slot.? == i) continue;
                const sl = &self.slots[i];
                if (!sl.in_use or sl.vis_pool_slot != null) continue;
                if (sl.phase == .decoding) {
                    victim = i;
                    break;
                }
                if (victim == null) victim = i;
            }
            const v_idx = victim orelse return false;
            try self.preemptSlot(v_idx);
            _ = self.evictRadixLruAllRanks(min_free_blocks -| self.m.pager.freeBlocksRemaining(5));
            free_now = self.m.pager.freeBlocksRemaining(5);
        }
        return true;
    }

    fn zeroSeqConvStatesForModel(self: *const ContinuousBatchEngine, m: *const decode.MegaModel, seq_idx: usize) !void {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const z_buf = try self.allocator.alloc(u8, h_bytes);
        defer self.allocator.free(z_buf);
        @memset(z_buf, 0);

        for (0..PagerMod.NUM_VISITS) |v| {
            try self.device.copyH2D(m.arena.buf, m.pager.k_state_slices[v].offset + seq_idx * k_bytes, z_buf[0..k_bytes]);
            try self.device.copyH2D(m.arena.buf, m.pager.v_state_slices[v].offset + seq_idx * k_bytes, z_buf[0..k_bytes]);
            try self.device.copyH2D(m.arena.buf, m.pager.attn_state_slices[v].offset + seq_idx * h_bytes, z_buf);
            try self.device.copyH2D(m.arena.buf, m.pager.mlp_state_slices[v].offset + seq_idx * h_bytes, z_buf);
        }
    }

    fn zeroSeqConvStates(self: *ContinuousBatchEngine, seq_idx: usize) !void {
        self.stopAllPersistentWorkers();
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        const num_descs: usize = 4 * PagerMod.NUM_VISITS;
        const total_descs: usize = @max(@as(usize, 1), self.slots.len) * num_descs;
        const H = cfg.hidden_size;
        const h_bytes = 3 * H * @sizeOf(f32);

        for (0..w) |r| {
            const m: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
            const copy_k_opt = if (r == 0) self.p3_k.batch_copy_u32 else self.tp.?.kernels[r].batch_copy_u32;
            if (copy_k_opt) |copy_k| {
                if (self.conv_zero_descs[r] == null) {
                    self.conv_zero_descs[r] = self.device.allocMem(
                        m.dev_idx,
                        total_descs * @sizeOf(abi.Hix2BatchCopyDesc),
                        .host_pinned,
                    ) catch null;
                }
                if (self.conv_zero_descs[r]) |dbuf| {
                    if (dbuf.host_ptr) |hp| {
                        const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(hp));
                        const slot_off = seq_idx * num_descs;
                        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
                        const k_bytes = 3 * kv_ch * @sizeOf(f32);
                        const k_u32: u32 = @intCast(k_bytes / @sizeOf(u32));
                        const h_u32: u32 = @intCast(h_bytes / @sizeOf(u32));
                        for (0..PagerMod.NUM_VISITS) |v| {
                            const b = slot_off + v * 4;
                            descs[b + 0] = .{ .dst_va = m.pager.k_state_slices[v].va + seq_idx * k_bytes, .src_va = 0, .count_u32 = k_u32, .pad = 0 };
                            descs[b + 1] = .{ .dst_va = m.pager.v_state_slices[v].va + seq_idx * k_bytes, .src_va = 0, .count_u32 = k_u32, .pad = 0 };
                            descs[b + 2] = .{ .dst_va = m.pager.attn_state_slices[v].va + seq_idx * h_bytes, .src_va = 0, .count_u32 = h_u32, .pad = 0 };
                            descs[b + 3] = .{ .dst_va = m.pager.mlp_state_slices[v].va + seq_idx * h_bytes, .src_va = 0, .count_u32 = h_u32, .pad = 0 };
                        }
                        if (@import("builtin").cpu.arch == .x86_64) {
                            asm volatile ("sfence" ::: .{ .memory = true });
                        } else {
                            asm volatile ("" ::: .{ .memory = true });
                        }
                        const q = if (r == 0) self.q else self.tp.?.queues[r];
                        const args = abi.Hix2BatchCopyArgs{
                            .descs_va = dbuf.va + @as(u64, slot_off) * @sizeOf(abi.Hix2BatchCopyDesc),
                            .num_descs = @intCast(num_descs),
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(q, copy_k, .{ @intCast(num_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .barrier = true, .acquire = .system, .flush_doorbell = false });
                        continue;
                    }
                }
            }
            try self.zeroSeqConvStatesForModel(m, seq_idx);
        }
    }

    fn useVramSnaps(self: *const ContinuousBatchEngine) bool {
        return self.p3_k.batch_copy_u32 != null;
    }

    fn savePrefixSnapToSlot(self: *ContinuousBatchEngine, seq_idx: usize, prefix_len: usize, ss_idx: u32) !void {
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        self.snap_lru_clock += 1;
        if (self.useVramSnaps()) {
            if (ss_idx >= self.vram_snaps.len) return;
            var vs = VramSnapSlot{ .used = true, .world = @intCast(w), .last_used_seq = self.snap_lru_clock };
            var inited: usize = 0;
            errdefer {
                for (0..inited) |r| vs.snaps[r].deinit(self.device);
            }
            for (0..w) |r| {
                const m: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                const q = if (r == 0) self.q else self.tp.?.queues[r];
                const sig = if (r == 0) &self.sig else &self.tp.?.sigs[r];
                const copy_k = if (r == 0) self.p3_k.batch_copy_u32.? else self.tp.?.kernels[r].batch_copy_u32.?;
                vs.snaps[r] = try prefill.VramSeqSnapshot.init(self.device, m, prefix_len);
                inited = r + 1;
                try vs.snaps[r].saveFromSeq(m, q, sig, copy_k, seq_idx);
            }
            self.vram_snaps[ss_idx] = vs;
        } else {
            if (ss_idx >= self.snaps.len) return;
            var cs = SnapSlot{ .used = true, .world = @intCast(w), .last_used_seq = self.snap_lru_clock };
            var inited: usize = 0;
            errdefer {
                for (0..inited) |r| cs.snaps[r].deinit(self.allocator);
            }
            for (0..w) |r| {
                const m: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                cs.snaps[r] = try prefill.SeqPrefixSnapshot.init(self.allocator, m, prefix_len);
                inited = r + 1;
                try cs.snaps[r].saveFromSeq(m, seq_idx);
            }
            self.snaps[ss_idx] = cs;
        }
    }

    fn restorePrefixSnapToSeq(self: *ContinuousBatchEngine, ss_idx: u32, matched_tokens: usize, seq_idx: usize) !bool {
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        if (self.useVramSnaps()) {
            if (ss_idx >= self.vram_snaps.len) return false;
            const vs = &self.vram_snaps[ss_idx];
            if (!vs.used or vs.world != w) return false;
            self.stopAllPersistentWorkers();
            for (0..w) |r| {
                const m: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                const q = if (r == 0) self.q else self.tp.?.queues[r];
                const sig = if (r == 0) &self.sig else &self.tp.?.sigs[r];
                const copy_k = if (r == 0) self.p3_k.batch_copy_u32.? else self.tp.?.kernels[r].batch_copy_u32.?;
                try vs.snaps[r].restoreToSeq(m, q, sig, copy_k, seq_idx);
            }
            self.touchSnapSlot(ss_idx);
            return true;
        } else {
            if (ss_idx >= self.snaps.len) return false;
            const cs = &self.snaps[ss_idx];
            if (!cs.used or cs.world != w or matched_tokens > cfg.sliding_window_size) return false;
            for (0..w) |r| {
                const m: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                try cs.snaps[r].restoreToSeq(m, seq_idx);
            }
            self.touchSnapSlot(ss_idx);
            return true;
        }
    }

    fn saveSpecSnaps(self: *ContinuousBatchEngine, seq_idx: usize, pos_before: usize, k_r: u32) !void {
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        const pos_count: usize = @as(usize, k_r) + 1;
        for (0..w) |r| {
            const m: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
            const q = if (r == 0) self.q else self.tp.?.queues[r];
            const copy_k = if (r == 0) self.p3_k.batch_copy_u32.? else self.tp.?.kernels[r].batch_copy_u32.?;
            if (self.spec_snaps[r] == null or self.spec_snaps[r].?.prefix_tokens < cfg.sliding_window_size) {
                if (self.spec_snaps[r]) |*sp| sp.deinit(self.device);
                self.spec_snaps[r] = try prefill.VramSeqSnapshot.init(self.device, m, cfg.sliding_window_size);
            }
            try self.spec_snaps[r].?.saveRangeAsync(m, q, copy_k, seq_idx, pos_before, pos_count);
        }
    }

    fn restoreSpecSnapsAndTruncate(self: *ContinuousBatchEngine, seq_idx: usize, pos_before: usize, k_r: u32) !void {
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        const pos_count: usize = @as(usize, k_r) + 1;
        for (0..w) |r| {
            const m: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
            const q = if (r == 0) self.q else self.tp.?.queues[r];
            const copy_k = if (r == 0) self.p3_k.batch_copy_u32.? else self.tp.?.kernels[r].batch_copy_u32.?;
            try self.spec_snaps[r].?.restoreRangeAsync(m, q, copy_k, seq_idx, pos_before, pos_count);
            m.pager.truncateSequence(seq_idx, pos_before);
        }
    }

    fn admitSingleItem(
        self: *ContinuousBatchEngine,
        s_idx: usize,
        item: *PendingQueueItem,
        vis_slot: ?usize,
        n_vis_cells: u32,
    ) !void {
        if (item.swapped) |*sw| {
            self.stopAllPersistentWorkers();
            const w: usize = @intCast(sw.world);
            for (0..w) |r| {
                const m_r: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                const q_r = if (r == 0) self.q else self.tp.?.queues[r];
                const st_r = self.rankOffloadStore(r).?;
                try st_r.restoreSeqFromRam(self.allocator, m_r.pager.kvPager(), self.radix.trackedLayers(), q_r, s_idx, &sw.swapped_kv[r]);
                try sw.snaps[r].restoreToSeq(m_r, s_idx);
                try m_r.pager.syncTablesToDevice(m_r.device, &m_r.arena);
                sw.snaps[r].deinit(self.allocator);
            }
            self.slots[s_idx] = .{
                .in_use = true,
                .req_id = item.req_id,
                .phase = .decoding,
                .prompt_tokens = item.prompt_tokens,
                .orig_prompt_tokens = item.orig_prompt_tokens,
                .prior_generated = item.prior_generated,
                .prefix_snap_target = sw.prefix_snap_target,
                .next_snap_checkpoint = sw.next_snap_checkpoint,
                .snap_step = sw.snap_step,
                .prefill_cursor = sw.prefill_cursor,
                .seq_pos = sw.seq_pos,
                .last_tok = sw.last_tok,
                .max_new_tokens = sw.max_new_tokens,
                .generated = sw.generated,
                .sampling = item.sampling,
                .shared_prefix_len = sw.shared_prefix_len,
                .cached_prompt_tokens = sw.cached_prompt_tokens,
                .eos_token_id = item.eos_token_id,
                .last_taps_bf16 = sw.last_taps_bf16,
            };
            item.swapped = null;
            self.total_seq_swaps_in += 1;
            return;
        }

        try self.zeroSeqConvStates(s_idx);

        const has_vision = (n_vis_cells > 0 and vis_slot != null);
        const steer_salt = self.effectiveSteerCacheSalt(item.sampling.steer_alpha);
        var start_pos: usize = 0;
        if (!has_vision) {
            const match = if (self.kv_offload) |*kvo| blk: {
                const probe_len = if (item.prompt_tokens.len > 1) item.prompt_tokens.len - 1 else 0;
                const probe = self.radix.matchPrefixSalted(item.prompt_tokens[0..probe_len], steer_salt);
                if (probe.snapshot_slot != null and probe.snapshot_tokens > 0 and self.steerSaltMatchesSnap(probe.snapshot_slot, steer_salt)) {
                    const max_blks = probe.snapshot_tokens / RadixMod.BLOCK_SIZE;
                    const prom_before = kvo.store.stats.promotions_h2d;
                    const m_res = try self.radix.bindPrefixWithOffloadSalted(self.m.pager.kvPager(), &kvo.store, self.q, s_idx, item.prompt_tokens, max_blks, steer_salt);
                    self.total_kv_offload_promotions += kvo.store.stats.promotions_h2d - prom_before;
                    break :blk m_res;
                }
                break :blk try self.radix.bindPrefixToSeqSalted(self.m.pager.kvPager(), s_idx, item.prompt_tokens, steer_salt);
            } else try self.radix.bindPrefixToSeqSalted(self.m.pager.kvPager(), s_idx, item.prompt_tokens, steer_salt);
            if (self.tp) |tp| {
                const w: usize = @intCast(tp.world);
                for (1..w) |r| {
                    const m_r = if (tp.kv_offloads[r]) |*kvo_r| blk: {
                        if (match.snapshot_slot != null and match.snapshot_tokens > 0 and self.steerSaltMatchesSnap(match.snapshot_slot, steer_salt)) {
                            const max_blks = match.snapshot_tokens / RadixMod.BLOCK_SIZE;
                            break :blk try tp.radices[r].bindPrefixWithOffloadSalted(tp.models[r].pager.kvPager(), &kvo_r.store, tp.queues[r], s_idx, item.prompt_tokens, max_blks, steer_salt);
                        }
                        break :blk try tp.radices[r].bindPrefixToSeqSalted(tp.models[r].pager.kvPager(), s_idx, item.prompt_tokens, steer_salt);
                    } else try tp.radices[r].bindPrefixToSeqSalted(tp.models[r].pager.kvPager(), s_idx, item.prompt_tokens, steer_salt);
                    std.debug.assert(m_r.matched_tokens == match.matched_tokens and m_r.snapshot_slot == match.snapshot_slot);
                }
            }
            // Partial-prefix restoration from deepest snapshot checkpoint <= min(matched, len - 1)
            const max_resumable = @min(match.matched_tokens, item.prompt_tokens.len - 1);
            if (match.snapshot_slot) |ss| {
                if (self.steerSaltMatchesSnap(ss, steer_salt) and match.snapshot_tokens > 0 and match.snapshot_tokens <= max_resumable) {
                    if (try self.restorePrefixSnapToSeq(ss, match.snapshot_tokens, s_idx)) {
                        start_pos = match.snapshot_tokens;
                        if (match.matched_tokens > start_pos) {
                            self.m.pager.truncateSequence(s_idx, start_pos);
                            if (self.tp) |tp| {
                                const w: usize = @intCast(tp.world);
                                for (1..w) |r| tp.models[r].pager.truncateSequence(s_idx, start_pos);
                            }
                        }
                        self.total_radix_hits += 1;
                        self.total_prefill_tokens_saved += start_pos;
                    }
                }
            }
            if (start_pos == 0 and match.matched_tokens > 0) {
                self.m.pager.freeSequence(s_idx);
                if (PagerMod.isHi2Kv(self.kv_mode)) self.m.resetRkvSideSlot(s_idx) catch {};
                if (self.tp) |tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| {
                        tp.models[r].pager.freeSequence(s_idx);
                        if (PagerMod.isHi2Kv(self.kv_mode)) tp.models[r].resetRkvSideSlot(s_idx) catch {};
                    }
                }
            }
        }

        const max_blk_prefix = ((item.prompt_tokens.len - 1) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
        const snap_cap: usize = if (self.useVramSnaps()) item.prompt_tokens.len else cfg.sliding_window_size;
        const capped_target = @min(max_blk_prefix, snap_cap);
        var snap_target: usize = 0;
        var next_cp: usize = 0;
        var snap_step: usize = 0;
        // Support both Turn 1 and multi-turn Turn 2+ snapshotting + intermediate checkpoints on long prompts
        if (!has_vision and capped_target >= start_pos + RadixMod.BLOCK_SIZE) {
            snap_target = capped_target;
            const raw_step = @max(self.prefill_chunk, RadixMod.BLOCK_SIZE * 2);
            snap_step = @max(RadixMod.BLOCK_SIZE, (raw_step / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE);
            next_cp = @min(snap_target, ((start_pos + snap_step) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE);
            if (next_cp <= start_pos) next_cp = @min(snap_target, start_pos + RadixMod.BLOCK_SIZE);
        }

        self.slots[s_idx] = .{
            .in_use = true,
            .req_id = item.req_id,
            .phase = .needs_prefill,
            .prompt_tokens = item.prompt_tokens,
            .orig_prompt_tokens = item.orig_prompt_tokens,
            .prior_generated = item.prior_generated,
            .prefix_snap_target = snap_target,
            .next_snap_checkpoint = next_cp,
            .snap_step = snap_step,
            .prefill_cursor = start_pos,
            .seq_pos = @intCast(start_pos),
            .last_tok = 0,
            .max_new_tokens = item.sampling.max_tokens,
            .generated = std.ArrayList(u32).empty,
            .sampling = item.sampling,
            .shared_prefix_len = start_pos,
            .cached_prompt_tokens = item.preserved_cached_prompt_tokens orelse start_pos,
            .eos_token_id = item.eos_token_id,
            .has_vision = has_vision,
            .vis_pool_slot = vis_slot,
            .vis_cursor = 0,
            .vis_total = n_vis_cells,
            .steer_cache_salt = steer_salt,
        };
        prof_mod.usdtProbe2("hix2", "req_admit", item.req_id, start_pos);
        if (self.prof) |p| p.onAdmit(item.req_id, item.preserved_cached_prompt_tokens orelse start_pos);
    }

    fn waitPendingVision(self: *ContinuousBatchEngine) !void {
        if (!self.q1_vis_pending) return;
        const q1 = self.q1 orelse {
            self.q1_vis_pending = false;
            return;
        };
        const q1_sig = &(self.q1_sig orelse {
            self.q1_vis_pending = false;
            return;
        });
        try self.device.waitSignal(q1, q1_sig, 10_000_000_000);
        self.q1_vis_pending = false;
    }

    fn admitVisionBatch(self: *ContinuousBatchEngine, slot_indices: []const usize, vis_slots: []const usize) !void {
        const batch_n = slot_indices.len;
        if (batch_n == 0) return;

        const vk = self.vit_k orelse return;
        const vm = &(self.vm orelse return);
        const q1 = self.q1 orelse return;
        const q1_sig = &(self.q1_sig orelse return);

        var all_imgs = std.ArrayList(mm.DecodedImage).empty;
        defer all_imgs.deinit(self.allocator);
        var req_img_cnt: [VIS_OUT_SLOTS]usize = @splat(0);
        var req_cells: [VIS_OUT_SLOTS]u32 = @splat(0);

        for (0..batch_n) |bi| {
            const imgs = self.waiting.items[bi].images;
            req_img_cnt[bi] = imgs.len;
            for (imgs) |im| {
                const rows: u32 = (im.height + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                const cols: u32 = (im.width + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                req_cells[bi] += rows * cols;
                try all_imgs.append(self.allocator, im);
            }
        }

        var fallback_imgs = std.ArrayList(mm.DecodedImage).empty;
        defer {
            for (fallback_imgs.items) |*im| im.deinit();
            fallback_imgs.deinit(self.allocator);
        }
        const hw_vcn_ok = (self.vcn_ctx != null and self.vcn_ctx.?.hasHardwareJpeg());
        for (all_imgs.items) |*im| {
            if (im.rgb.len == 0 and (im.hw_surface != null or (!hw_vcn_ok and im.jpeg_bytes != null))) {
                var dec = mm.DecodedImage{
                    .allocator = self.allocator,
                    .width = im.width,
                    .height = im.height,
                    .rgb = try im.materializeRgbAlloc(self.allocator),
                };
                errdefer dec.deinit();
                try fallback_imgs.append(self.allocator, dec);
                im.* = dec;
            }
        }

        const grids = try self.allocator.alloc([2]u32, all_imgs.items.len);
        defer self.allocator.free(grids);
        for (all_imgs.items, 0..) |im, i| {
            grids[i] = .{
                (im.height + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL,
                (im.width + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL,
            };
        }
        var plan = try vision.VisionPlan.build(self.allocator, grids);
        defer plan.deinit();

        self.stopAllPersistentWorkers();
        try self.waitPendingVision();
        if (vk.rgb_to_cells != null and vk.nv12_to_cells != null) {
            var pool = &(self.vcn_pool orelse return error.Unsupported);
            const vctx_ptr: ?*vcn.VcnContext = if (self.vcn_ctx) |*vc| vc else null;
            if (all_imgs.items.len == 1 and all_imgs.items[0].jpeg_bytes != null and hw_vcn_ok) {
                var dec = try vcn_pool_mod.decodeJpegWithCpuFallback(self.allocator, &pool.base, vctx_ptr, q1, 0, all_imgs.items[0].jpeg_bytes.?);
                defer dec.deinit();
                switch (dec) {
                    .nv12 => |frame| {
                        try vm.encodeNv12GraphAsync(q1, vk, frame, &plan, pool.base.slotDoneSignal(0));
                        pool.base.noteSlotGpuSubmitted(0);
                        self.total_vcn_decodes += 1;
                    },
                    .rgb => |rgb_img| {
                        try vm.uploadPlanTables(&plan);
                        const tmp_imgs = [_]mm.DecodedImage{rgb_img};
                        _ = try pool.ingestImagesAsync(vctx_ptr, vm, q1, vk, &tmp_imgs, grids);
                        try vm.encodeDeviceAsync(q1, vk, &plan, null);
                    },
                }
            } else {
                try vm.uploadPlanTables(&plan);
                self.total_vcn_decodes += try pool.ingestImagesAsync(vctx_ptr, vm, q1, vk, all_imgs.items, grids);
                try vm.encodeDeviceAsync(q1, vk, &plan, null);
            }
        } else {
            var prep = try mm.preprocessImages(self.allocator, all_imgs.items);
            defer prep.deinit();
            try vm.encodeAsync(q1, vk, prep.pixels_f16, &plan, null);
        }

        const out_dim: usize = @intCast(vm.cfg.out_dim);
        const copy_k = self.p3_k.copy_bytes_u32;
        var cell_off: u32 = 0;
        for (0..batch_n) |bi| {
            const bytes = @as(usize, req_cells[bi]) * out_dim * @sizeOf(u16);
            if (copy_k) |ck| {
                const n_u32: u32 = @intCast(bytes / 4);
                const blocks: u32 = @max(@as(u32, 1), (n_u32 + 255) / 256);
                const src_va = vm.out_va + @as(u64, cell_off) * out_dim * @sizeOf(u16);
                const dst_va = self.vis_out_slots[vis_slots[bi]].va;
                const args = abi.Hix2CopyBytesU32Args{ .src_va = src_va, .dst_va = dst_va, .count_u32 = n_u32, .pad = 0 };
                try self.device.submitKernel(q1, ck, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), if (bi + 1 == batch_n) q1_sig else null);
            } else if (bi + 1 == batch_n) {
                try self.device.submitBarrier(q1, &.{}, q1_sig);
            }
            cell_off += req_cells[bi];
        }
        try self.device.submitBarrier(self.q, &.{q1_sig.*}, null);
        self.q1_vis_pending = true;
        if (copy_k == null) {
            try self.waitPendingVision();
            const host_tmp = try self.allocator.alloc(u8, @as(usize, cell_off) * out_dim * @sizeOf(u16));
            defer self.allocator.free(host_tmp);
            try vm.arena.copyOut(self.device, host_tmp, .{ .va = vm.out_va, .offset = @intCast(vm.out_va - vm.arena.buf.va), .size = host_tmp.len });
            var byte_off: usize = 0;
            for (0..batch_n) |bi| {
                const bytes = @as(usize, req_cells[bi]) * out_dim * @sizeOf(u16);
                try self.device.copyH2D(self.vis_pool_arena.?.buf, self.vis_out_slots[vis_slots[bi]].offset, host_tmp[byte_off .. byte_off + bytes]);
                byte_off += bytes;
            }
        }
        self.total_vision_calls += 1;

        for (0..batch_n) |bi| {
            var item = self.waiting.orderedRemove(0);
            defer {
                for (item.images) |*im| im.deinit();
                self.allocator.free(item.images);
            }
            self.vis_out_used[vis_slots[bi]] = true;
            try self.admitSingleItem(slot_indices[bi], &item, vis_slots[bi], req_cells[bi]);
        }
    }

    fn admitWaiting(self: *ContinuousBatchEngine) !void {
        while (self.waiting.items.len > 0) {
            if (self.waiting.items[0].images.len > 0 and self.vm != null and self.vit_k != null) {
                const vm = &(self.vm.?);
                var cand_slots: [VIS_OUT_SLOTS]usize = undefined;
                var cand_vslots: [VIS_OUT_SLOTS]usize = undefined;
                var batch_n: usize = 0;
                var tot_cells: u32 = 0;
                var tot_imgs: u32 = 0;

                var free_s_mask = try self.allocator.alloc(bool, self.slots.len);
                defer self.allocator.free(free_s_mask);
                for (self.slots, 0..) |sl, i| free_s_mask[i] = !sl.in_use;
                var free_v_mask = self.vis_out_used;
                var planned_blks: usize = self.reservedPrefillBlocks();

                for (self.waiting.items) |wi| {
                    if (wi.images.len == 0 or batch_n >= VIS_OUT_SLOTS) break;
                    var req_c: u32 = 0;
                    for (wi.images) |im| {
                        const r: u32 = (im.height + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                        const c: u32 = (im.width + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                        req_c += r * c;
                    }
                    if (tot_cells + req_c > vm.max_cells or tot_imgs + wi.images.len > vm.max_images) break;
                    const min_blk = @max(@as(usize, 4), (wi.prompt_tokens.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE);
                    var eff_free = self.m.pager.freeBlocksRemaining(5) -| planned_blks;
                    if (eff_free < min_blk) {
                        _ = self.evictRadixLruAllRanks(min_blk - eff_free);
                        eff_free = self.m.pager.freeBlocksRemaining(5) -| planned_blks;
                    }
                    if (eff_free < min_blk and (self.activeSlotCount() > 0 or batch_n > 0)) break;

                    var s_pick: ?usize = null;
                    for (free_s_mask, 0..) |is_free, si| {
                        if (is_free) {
                            s_pick = si;
                            free_s_mask[si] = false;
                            break;
                        }
                    }
                    var v_pick: ?usize = null;
                    for (free_v_mask, 0..) |used, vi| {
                        if (!used) {
                            v_pick = vi;
                            free_v_mask[vi] = true;
                            break;
                        }
                    }
                    if (s_pick == null or v_pick == null) break;
                    cand_slots[batch_n] = s_pick.?;
                    cand_vslots[batch_n] = v_pick.?;
                    tot_cells += req_c;
                    tot_imgs += @intCast(wi.images.len);
                    planned_blks += min_blk;
                    batch_n += 1;
                }
                if (batch_n == 0) break;
                try self.admitVisionBatch(cand_slots[0..batch_n], cand_vslots[0..batch_n]);
                continue;
            }

            var free_slot: ?usize = null;
            for (self.slots, 0..) |sl, i| {
                if (!sl.in_use) {
                    free_slot = i;
                    break;
                }
            }
            const s_idx = free_slot orelse break;
            const res_blks = self.reservedPrefillBlocks();
            if (self.waiting.items[0].swapped) |*sw| {
                const need_full = sw.num_full_blocks + 2;
                const need_swa = sw.swa_blocks + 2;
                var eff_free = self.m.pager.freeBlocksRemaining(5) -| res_blks;
                if (eff_free < need_full) {
                    _ = self.evictRadixLruAllRanks(need_full - eff_free);
                    eff_free = self.m.pager.freeBlocksRemaining(5) -| res_blks;
                }
                const free_swa = self.m.pager.freeBlocksRemaining(0);
                if ((eff_free < need_full or free_swa < need_swa) and self.activeSlotCount() > 0) break;
            } else {
                const peek_tok = self.waiting.items[0].prompt_tokens;
                const full_blks = (peek_tok.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const reusable_blks: usize = if (self.waiting.items[0].images.len == 0 and peek_tok.len > 1) blk: {
                    const peek_salt = self.effectiveSteerCacheSalt(self.waiting.items[0].sampling.steer_alpha);
                    const probe = self.radix.matchPrefixSalted(peek_tok[0 .. peek_tok.len - 1], peek_salt);
                    break :blk if (self.steerSaltMatchesSnap(probe.snapshot_slot, peek_salt)) probe.vram_snapshot_blocks else 0;
                } else 0;
                const peek_blks = @max(@as(usize, 2), full_blks -| reusable_blks);
                var eff_free = self.m.pager.freeBlocksRemaining(5) -| res_blks;
                if (eff_free < peek_blks) {
                    _ = self.evictRadixLruAllRanks(peek_blks - eff_free);
                    eff_free = self.m.pager.freeBlocksRemaining(5) -| res_blks;
                }
                if (eff_free < peek_blks and self.activeSlotCount() > 0) break;
            }

            var item = self.waiting.orderedRemove(0);
            defer {
                for (item.images) |*im| im.deinit();
                self.allocator.free(item.images);
            }
            try self.admitSingleItem(s_idx, &item, null, 0);
        }
    }

    fn sampleFromLogits(self: *ContinuousBatchEngine, logits_in: []const f32, p: api.SamplingParams, already_softcapped: bool) u32 {
        const softcap: f32 = if (already_softcapped) 0.0 else decode.SOFTCAP;
        const u: f64 = if (p.temperature <= 0.0) 0.0 else util.sampling.nextPrngU01(&self.prng_state, p.seed);
        return util.sampling.sampleFromLogits(logits_in, p, softcap, u);
    }

    pub fn clampedEnsureLen(start_pos: usize, want_len: usize, max_seq_len: usize) usize {
        return @min(want_len, max_seq_len -| start_pos);
    }

    pub fn isTokenLengthLimitReached(
        generated_len: usize,
        max_new_tokens: usize,
        seq_pos_after: usize,
        max_seq_len: usize,
    ) bool {
        return (generated_len >= max_new_tokens) or (seq_pos_after >= max_seq_len);
    }

    fn recordCompletedRequest(self: *ContinuousBatchEngine, slot_idx: usize, tok: u32) !void {
        var sl = &self.slots[slot_idx];
        try sl.generated.append(self.allocator, tok);
        const hit_eos = self.eos.contains(sl.eos_token_id, tok);
        const hit_len = isTokenLengthLimitReached(sl.generated.items.len, sl.max_new_tokens, @as(usize, sl.seq_pos), self.m.pager.max_seq_len);
        const done = hit_eos or hit_len;
        const fr: []const u8 = if (hit_eos) "stop" else if (done) "length" else "";

        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = done,
            .finish_reason = fr,
            .prompt_tokens = sl.displayPromptTokens(),
            .completion_tokens = sl.prior_generated + sl.generated.items.len,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });

        if (done) {
            self.m.pager.freeSequence(slot_idx);
            if (PagerMod.isHi2Kv(self.kv_mode)) self.m.resetRkvSideSlot(slot_idx) catch {};
            if (self.tp) |tp| {
                const w: usize = @intCast(tp.world);
                for (1..w) |r| {
                    tp.models[r].pager.freeSequence(slot_idx);
                    if (PagerMod.isHi2Kv(self.kv_mode)) tp.models[r].resetRkvSideSlot(slot_idx) catch {};
                }
            }
            self.allocator.free(sl.prompt_tokens);
            if (sl.last_taps_bf16.len > 0) {
                self.allocator.free(sl.last_taps_bf16);
                sl.last_taps_bf16 = &.{};
            }
            self.releaseSlotVisPool(sl);
            sl.generated.deinit(self.allocator);
            sl.in_use = false;
            self.total_requests_completed += 1;
        }
        prof_mod.usdtProbe2("hix2", "req_token", sl.req_id, tok);
        if (self.prof) |p| p.onToken(sl.req_id, tok, done);
    }

    const ExecHandles = struct {
        w: usize,
        m_ptrs: [abi.HIX2_TP_MAX_WORLD]*decode.MegaModel = undefined,
        p_ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*prefill.PrefillWorkspace = undefined,
        b_ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*batched_decode.BatchedDecodeWorkspace = undefined,
        r_scratches: [abi.HIX2_TP_MAX_WORLD]prefill.RaggedDecodeScratch = undefined,
        queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
        sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
        kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined,
        b_kernels: [abi.HIX2_TP_MAX_WORLD]batched_decode.BatchedDecodeKernels = undefined,
        r_kernels: [abi.HIX2_TP_MAX_WORLD]prefill.RaggedDecodeKernels = undefined,
    };

    fn gatherExecHandles(self: *ContinuousBatchEngine, need_ragged: bool) !ExecHandles {
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        var h = ExecHandles{ .w = w };
        h.m_ptrs[0] = &self.m;
        h.p_ws_ptrs[0] = &self.p_ws;
        h.b_ws_ptrs[0] = &self.b_ws;
        h.r_scratches[0] = self.b_ws.asRaggedScratch();
        h.queues[0] = self.q;
        h.sigs[0] = self.sig;
        h.kernels[0] = self.p3_k;
        h.b_kernels[0] = self.bk;
        if (need_ragged) h.r_kernels[0] = try batched_decode.asRaggedKernels(self.bk);
        if (self.tp) |tp| {
            for (1..w) |r| {
                h.m_ptrs[r] = &tp.models[r];
                h.p_ws_ptrs[r] = &tp.workspaces[r];
                h.b_ws_ptrs[r] = &tp.b_workspaces[r];
                h.r_scratches[r] = tp.b_workspaces[r].asRaggedScratch();
                h.queues[r] = tp.queues[r];
                h.sigs[r] = tp.sigs[r];
                h.kernels[r] = tp.kernels[r];
                h.b_kernels[r] = tp.b_kernels[r];
                if (need_ragged) h.r_kernels[r] = try batched_decode.asRaggedKernels(tp.b_kernels[r]);
            }
        }
        return h;
    }

    fn commitExecSignals(self: *ContinuousBatchEngine, h: *const ExecHandles) !void {
        self.sig = h.sigs[0];
        if (self.tp) |tp| {
            for (1..h.w) |r| tp.sigs[r] = h.sigs[r];
            try tp.group.checkAbort();
        }
    }

    fn countMissingBlocksFull(self: *const ContinuousBatchEngine, si: usize, start_pos: usize, len: usize) usize {
        if (len == 0) return 0;
        const pager = self.m.pager.kvPagerConst();
        const max_l = pager.maxLogicalBlocksForLayer(5);
        const b0 = start_pos / RadixMod.BLOCK_SIZE;
        const b1 = (start_pos + len - 1) / RadixMod.BLOCK_SIZE;
        var missing: usize = 0;
        var lb = b0;
        while (lb <= b1 and lb < max_l) : (lb += 1) {
            if (pager.host_tables[5][si * max_l + lb] == PagerMod.TAP_NONE) missing += 1;
        }
        return missing;
    }

    fn ensureSeqRangeAllRanks(self: *ContinuousBatchEngine, si: usize, start_pos: usize, len: usize) !void {
        const prev_end = @max(@as(usize, self.slots[si].seq_pos), self.slots[si].prefill_cursor);
        var attempts: usize = 0;
        while (true) : (attempts += 1) {
            const missing = self.countMissingBlocksFull(si, start_pos, len);
            if (missing > 0) {
                if (!try self.ensureKvBudgetWithPreempt(missing, si)) return error.OutOfMemory;
            }
            const ok = blk: {
                self.m.pager.ensureRangeAllVisits(si, start_pos, len) catch |err| {
                    if (err != error.OutOfMemory) return err;
                    self.m.pager.truncateSequence(si, prev_end);
                    break :blk false;
                };
                if (self.tp) |tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| {
                        tp.models[r].pager.ensureRangeAllVisits(si, start_pos, len) catch |err| {
                            if (err != error.OutOfMemory) return err;
                            self.m.pager.truncateSequence(si, prev_end);
                            for (1..r + 1) |rr| tp.models[rr].pager.truncateSequence(si, prev_end);
                            break :blk false;
                        };
                    }
                }
                break :blk true;
            };
            if (ok) return;
            if (attempts >= self.slots.len + 2) return error.OutOfMemory;
            const cur_free = self.m.pager.freeBlocksRemaining(5);
            if (!try self.ensureKvBudgetWithPreempt(cur_free + @max(missing, 2), si)) return error.OutOfMemory;
        }
    }

    pub fn attachSteer(
        self: *ContinuousBatchEngine,
        io: std.Io,
        hsaco_dir: []const u8,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        mem_kind: hal.MemKind,
    ) !void {
        var dev_ids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        if (self.tp) |tp| {
            for (0..w) |r| dev_ids[r] = tp.models[r].dev_idx;
        } else {
            dev_ids[0] = self.m.dev_idx;
        }
        if (self.steer) |*old| {
            old.deinit();
            self.steer = null;
        }
        const max_toks: u32 = @intCast(@max(self.prefill_chunk, self.slots.len));
        self.steer = try steer_mod.Inkling2SteerRuntime.init(
            self.allocator,
            io,
            self.device,
            steer_file,
            steer_alpha,
            steer_layers,
            steer_allow_hook_mismatch,
            dev_ids[0..w],
            hsaco_dir,
            mem_kind,
            max_toks,
        );
        self.enable_megakernel = false;
    }

    pub fn attachActProg(
        self: *ContinuousBatchEngine,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
        alloc_probe_out: bool,
        mem_kind: hal.MemKind,
    ) !void {
        const st = if (self.steer) |*s| s else return error.SteerRuntimeNotAttached;
        try st.attachActProg(prog, hook_point, alloc_probe_out, mem_kind);
    }

    fn effectiveSteerCacheSalt(self: *const ContinuousBatchEngine, req_alpha: ?f32) u128 {
        const st = if (self.steer) |*s| s else return 0;
        return st.cacheSalt(req_alpha, null);
    }

    fn steerSaltMatchesSnap(self: *const ContinuousBatchEngine, snap_slot_opt: ?u32, salt: u128) bool {
        const ss = snap_slot_opt orelse return false;
        if (ss >= self.snaps.len) return false;
        if (self.steer == null) return true;
        return self.snaps[ss].steer_cache_salt == salt;
    }

    fn clearAllSteerBindings(self: *ContinuousBatchEngine) void {
        self.p_ws.active_steer = null;
        self.b_ws.active_steer = null;
        if (self.tp) |tp| {
            for (0..@as(usize, @intCast(tp.world))) |r| {
                tp.workspaces[r].active_steer = null;
                tp.b_workspaces[r].active_steer = null;
            }
        }
    }

    fn bindUniformSteer(self: *ContinuousBatchEngine, m_tokens: u32, req_alpha: ?f32) !void {
        const st = if (self.steer) |*s| s else {
            self.clearAllSteerBindings();
            return;
        };
        try st.prepareStepUniform(m_tokens, req_alpha, &self.steer_ctxs, &self.steer_ap_ctxs);
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        if (self.tp) |tp| {
            for (0..w) |r| {
                const sb = steer_mod.SteerStepBundle{
                    .rt = st,
                    .ctxs = self.steer_ctxs[0..w],
                    .ap_ctxs = self.steer_ap_ctxs[0..w],
                    .rank = r,
                };
                tp.workspaces[r].active_steer = sb;
                tp.b_workspaces[r].active_steer = sb;
            }
        } else {
            const sb = steer_mod.SteerStepBundle{
                .rt = st,
                .ctxs = self.steer_ctxs[0..1],
                .ap_ctxs = self.steer_ap_ctxs[0..1],
                .rank = 0,
            };
            self.p_ws.active_steer = sb;
            self.b_ws.active_steer = sb;
        }
    }

    fn bindBatchedSteer(self: *ContinuousBatchEngine, slot_indices: []const usize) !void {
        const st = if (self.steer) |*s| s else {
            self.clearAllSteerBindings();
            return;
        };
        if (slot_indices.len > st.host_tok_alphas.len) {
            st.host_tok_alphas = try st.allocator.realloc(st.host_tok_alphas, slot_indices.len);
        }
        for (slot_indices, 0..) |si, i| {
            st.host_tok_alphas[i] = self.slots[si].sampling.steer_alpha orelse st.default_alpha;
        }
        try st.prepareStepSlices(st.host_tok_alphas[0..slot_indices.len], null, &self.steer_ctxs, &self.steer_ap_ctxs);
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        if (self.tp) |tp| {
            for (0..w) |r| {
                const sb = steer_mod.SteerStepBundle{
                    .rt = st,
                    .ctxs = self.steer_ctxs[0..w],
                    .ap_ctxs = self.steer_ap_ctxs[0..w],
                    .rank = r,
                };
                tp.b_workspaces[r].active_steer = sb;
            }
        } else {
            self.b_ws.active_steer = .{
                .rt = st,
                .ctxs = self.steer_ctxs[0..1],
                .ap_ctxs = self.steer_ap_ctxs[0..1],
                .rank = 0,
            };
        }
    }

    fn fillRaggedSteerAlphas(
        out: []f32,
        slots: []const ActiveRequest,
        dec_slots: []const usize,
        pref_si: usize,
        pref_rows: usize,
        default_alpha: f32,
    ) void {
        std.debug.assert(out.len >= dec_slots.len + pref_rows);
        for (dec_slots, 0..) |si, i| {
            out[i] = slots[si].sampling.steer_alpha orelse default_alpha;
        }
        const pref_alpha = slots[pref_si].sampling.steer_alpha orelse default_alpha;
        @memset(out[dec_slots.len .. dec_slots.len + pref_rows], pref_alpha);
    }

    fn bindRaggedSteer(
        self: *ContinuousBatchEngine,
        dec_slots: []const usize,
        pref_si: usize,
        pref_rows: usize,
    ) !void {
        const st = if (self.steer) |*s| s else {
            self.clearAllSteerBindings();
            return;
        };
        const m_tot = dec_slots.len + pref_rows;
        if (m_tot > st.host_tok_alphas.len) {
            st.host_tok_alphas = try st.allocator.realloc(st.host_tok_alphas, m_tot);
        }
        fillRaggedSteerAlphas(st.host_tok_alphas[0..m_tot], self.slots, dec_slots, pref_si, pref_rows, st.default_alpha);
        try st.prepareStepSlices(st.host_tok_alphas[0..m_tot], null, &self.steer_ctxs, &self.steer_ap_ctxs);
        const w: usize = if (self.tp) |tp| @intCast(tp.world) else 1;
        if (self.tp) |tp| {
            for (0..w) |r| {
                tp.workspaces[r].active_steer = .{
                    .rt = st,
                    .ctxs = self.steer_ctxs[0..w],
                    .ap_ctxs = self.steer_ap_ctxs[0..w],
                    .rank = r,
                };
            }
        } else {
            self.p_ws.active_steer = .{
                .rt = st,
                .ctxs = self.steer_ctxs[0..1],
                .ap_ctxs = self.steer_ap_ctxs[0..1],
                .rank = 0,
            };
        }
    }

    fn syncAllPagerTables(self: *ContinuousBatchEngine) !void {
        try self.m.pager.syncTablesToDevice(self.device, &self.m.arena);
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                try tp.models[r].pager.syncTablesToDevice(self.device, &tp.models[r].arena);
            }
        }
    }

    fn savePrefillCheckpointIfReached(self: *ContinuousBatchEngine, si: usize) !void {
        var sl = &self.slots[si];
        if (sl.has_vision or sl.next_snap_checkpoint == 0 or sl.prefill_cursor != sl.next_snap_checkpoint) return;
        const cp_len = sl.next_snap_checkpoint;
        const steer_salt = self.effectiveSteerCacheSalt(sl.sampling.steer_alpha);
        const ss_opt = self.allocOrRecycleSnapSlot();
        if (ss_opt) |ss_idx| {
            try self.savePrefixSnapToSlot(si, cp_len, ss_idx);
            self.snaps[ss_idx].steer_cache_salt = steer_salt;
        }
        _ = try self.radix.insertFromSeqSalted(self.m.pager.kvPager(), si, sl.prompt_tokens[0..cp_len], ss_opt, steer_salt);
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                _ = try tp.radices[r].insertFromSeqSalted(tp.models[r].pager.kvPager(), si, sl.prompt_tokens[0..cp_len], ss_opt, steer_salt);
            }
        }
        sl.shared_prefix_len = cp_len;
        if (sl.prefix_snap_target > cp_len and sl.snap_step > 0) {
            const nxt = ((cp_len + sl.snap_step) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
            sl.next_snap_checkpoint = if (nxt > cp_len) @min(sl.prefix_snap_target, nxt) else sl.prefix_snap_target;
        } else {
            sl.next_snap_checkpoint = 0;
        }
    }

    fn finishPrefillSlot(self: *ContinuousBatchEngine, si: usize, first_tok: u32, want_taps: bool) !void {
        var sl = &self.slots[si];
        self.releaseSlotVisPool(sl);
        if (want_taps and sl.last_taps_bf16.len == decode.NUM_TAPS * cfg.hidden_size) {
            var dm = &(self.dm.?);
            if (self.dk) |dk| {
                const last_p = [1]u32{@intCast(sl.seq_pos - 1)};
                try dm.precomputeContextKv(self.q, &self.sig, dk, sl.last_taps_bf16, &last_p, si);
            }
        }
        sl.last_tok = first_tok;
        sl.phase = .decoding;
        try self.recordCompletedRequest(si, first_tok);
    }

    fn preparePrefillVisChunk(
        self: *ContinuousBatchEngine,
        sl: *ActiveRequest,
        cur_m: usize,
        vis_positions: *std.ArrayList(u32),
        vis_e_vas: *[abi.HIX2_TP_MAX_WORLD]u64,
        vis_p_vas: *[abi.HIX2_TP_MAX_WORLD]u64,
    ) !u32 {
        if (!sl.has_vision or sl.vis_pool_slot == null or self.vm == null) return 0;
        const vp_idx = sl.vis_pool_slot.?;
        const out_dim: usize = @intCast(self.vm.?.cfg.out_dim);
        for (sl.prompt_tokens[sl.prefill_cursor..][0..cur_m], 0..) |tid, local_i| {
            if (tid == self.image_token_id) {
                try vis_positions.append(self.allocator, @intCast(local_i));
            }
        }
        if (vis_positions.items.len == 0) return 0;
        if (sl.vis_cursor + vis_positions.items.len > sl.vis_total) {
            vis_positions.clearRetainingCapacity();
            return 0;
        }
        const v_cnt: u32 = @intCast(vis_positions.items.len);
        const slot_slice = self.vis_out_slots[vp_idx];
        const cell_byte_off = @as(usize, sl.vis_cursor) * out_dim * @sizeOf(u16);
        sl.vis_cursor += v_cnt;

        if (self.tp) |tp| {
            try self.waitPendingVision();
            const w: usize = @intCast(tp.world);
            const vis_bytes = @as(usize, v_cnt) * out_dim * @sizeOf(u16);
            const vis_host = try self.allocator.alloc(u8, vis_bytes);
            defer self.allocator.free(vis_host);
            try self.device.copyD2H(vis_host, self.vis_pool_arena.?.buf, slot_slice.offset + cell_byte_off);
            for (0..w) |r| {
                const ws_r = if (r == 0) &self.p_ws else &tp.workspaces[r];
                try ws_r.arena.copyIn(self.device, .{ .va = ws_r.hq_s.va, .offset = ws_r.hq_s.offset, .size = vis_bytes }, vis_host);
                try ws_r.arena.copyIn(self.device, .{ .va = ws_r.vis_pos_s.va, .offset = ws_r.vis_pos_s.offset, .size = vis_positions.items.len * @sizeOf(u32) }, std.mem.sliceAsBytes(vis_positions.items));
                vis_e_vas[r] = ws_r.hq_s.va;
                vis_p_vas[r] = ws_r.vis_pos_s.va;
            }
        } else {
            try self.p_ws.arena.copyIn(self.device, .{ .va = self.p_ws.vis_pos_s.va, .offset = self.p_ws.vis_pos_s.offset, .size = vis_positions.items.len * @sizeOf(u32) }, std.mem.sliceAsBytes(vis_positions.items));
            vis_e_vas[0] = slot_slice.va + cell_byte_off;
            vis_p_vas[0] = self.p_ws.vis_pos_s.va;
        }
        return v_cnt;
    }

    fn runDsparkForSlot(self: *ContinuousBatchEngine, h: *ExecHandles, si: usize, k_r_in: u32) !void {
        const H = cfg.hidden_size;
        const sl = &self.slots[si];
        var dm = &(self.dm.?);
        const dk = self.dk.?;
        const rem_new: u32 = @intCast(sl.max_new_tokens - sl.generated.items.len);
        const k_r: u32 = @min(k_r_in, @min(rem_new - 1, 6));
        const pos_before: usize = sl.seq_pos;
        const use_hot = (dm.hot_vocab_len > 0);
        const is_stoch = (sl.sampling.temperature > 0.0);

        try self.saveSpecSnaps(si, pos_before, k_r);

        var draft_toks: [6]u32 = undefined;
        const d_vocab: usize = if (use_hot) dm.hot_vocab_len else dm.cfg_m.vocab_rows;
        const draft_need = @as(usize, k_r) * d_vocab;
        if (is_stoch and self.spec_draft_logits_f16.len < draft_need) {
            self.spec_draft_logits_f16 = try self.allocator.realloc(self.spec_draft_logits_f16, draft_need);
        }
        const draft_logits_f16: ?[]u16 = if (is_stoch) self.spec_draft_logits_f16[0..draft_need] else null;

        if (is_stoch) {
            try dm.runDraftStepForReqSampled(
                self.q,
                &self.sig,
                dk,
                si,
                sl.last_tok,
                sl.seq_pos,
                sl.last_taps_bf16,
                k_r,
                use_hot,
                .{
                    .temperature = sl.sampling.temperature,
                    .top_k = sl.sampling.top_k,
                    .top_p = sl.sampling.top_p,
                    .seed = sl.sampling.seed,
                },
                &self.prng_state,
                draft_toks[0..k_r],
                draft_logits_f16.?,
            );
        } else {
            try dm.runDraftStepForReq(
                self.q,
                &self.sig,
                dk,
                si,
                sl.last_tok,
                sl.seq_pos,
                sl.last_taps_bf16,
                0,
                k_r,
                use_hot,
                draft_toks[0..k_r],
                null,
                null,
                null,
                null,
            );
        }

        var ver_in: [7]u32 = undefined;
        ver_in[0] = sl.last_tok;
        for (0..k_r) |i| ver_in[1 + i] = draft_toks[i];
        const ver_n: usize = @as(usize, k_r) + 1;
        var ver_out: [7]u32 = undefined;

        var accepted: usize = 0;
        try self.bindUniformSteer(@intCast(ver_n), sl.sampling.steer_alpha);
        if (is_stoch) {
            const ver_need = ver_n * @as(usize, self.m.vocab_size);
            if (self.spec_ver_logits_f32.len < ver_need) {
                self.spec_ver_logits_f32 = try self.allocator.realloc(self.spec_ver_logits_f32, ver_need);
            }
            const ver_logits = self.spec_ver_logits_f32[0..ver_need];
            if (self.tp) |tp| {
                try prefill.runVerifySeqRange48VisitTpLogitsDev(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    ver_logits,
                    true,
                    null,
                );
                try self.commitExecSignals(h);
            } else {
                try prefill.runVerifySeqRange48VisitLogitsDev(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    ver_logits,
                    true,
                );
            }
            const vres = try dspark.verifyStochasticFilteredWithScratch(
                self.allocator,
                &dm.verify_scratch,
                draft_toks[0..k_r],
                draft_logits_f16.?,
                dm.hot_ids_host,
                ver_logits,
                self.m.vocab_size,
                decode.SOFTCAP,
                sl.sampling.temperature,
                sl.sampling.top_k,
                sl.sampling.top_p,
                &self.prng_state,
            );
            accepted = vres.n_accepted;
            for (0..accepted) |ai| ver_out[ai] = draft_toks[ai];
            ver_out[accepted] = vres.bonus_or_fix_tok;
        } else {
            if (self.tp) |tp| {
                try prefill.runVerifySeqRange48VisitTpDev(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    ver_out[0..ver_n],
                    true,
                    null,
                );
                try self.commitExecSignals(h);
            } else {
                try prefill.runVerifySeqRange48VisitDev(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    .{},
                    ver_out[0..ver_n],
                    true,
                );
            }
            while (accepted < k_r) : (accepted += 1) {
                if (ver_out[accepted] != draft_toks[accepted]) break;
            }
        }

        var commit_n: usize = 0;
        var finished_in_spec = false;
        for (0..(accepted + 1)) |ci| {
            const ctok = ver_out[ci];
            commit_n += 1;
            const hit_eos = if (sl.eos_token_id) |eid| ctok == eid else false;
            const hit_len = (sl.generated.items.len + commit_n >= sl.max_new_tokens) or (pos_before + commit_n >= self.m.pager.max_seq_len);
            if (hit_eos or hit_len) {
                finished_in_spec = true;
                break;
            }
        }

        self.total_spec_steps += 1;
        self.total_spec_proposed += k_r;
        self.total_spec_accepted += accepted;
        self.dspark_sched.observe(@intCast(accepted), k_r);
        const k1 = self.dspark_sched.selectK(1);
        self.spec_k_r = @max(@as(u32, 1), @min(@as(u32, 6), if (k1 > 0) k1 else 1));

        if (!finished_in_spec and commit_n < ver_n) {
            try self.restoreSpecSnapsAndTruncate(si, pos_before, k_r);
            try self.bindUniformSteer(@intCast(commit_n), self.slots[si].sampling.steer_alpha);
            if (self.tp) |tp| {
                try prefill.runPrefillSeqRange48VisitTpEx(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..commit_n],
                    false,
                    null,
                    null,
                    0,
                    null,
                    null,
                );
                try self.commitExecSignals(h);
            } else {
                try prefill.runPrefillSeqRange48Visit(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..commit_n],
                    false,
                    null,
                    null,
                );
            }
        }

        if (!finished_in_spec and commit_n > 0) {
            var ctx_pos: [7]u32 = undefined;
            for (0..commit_n) |ci| ctx_pos[ci] = @intCast(pos_before + ci);
            try dm.precomputeContextKvAtVa(self.q, &self.sig, dk, self.p_ws.verify_taps_s.va, ctx_pos[0..commit_n], si);
            const last_tap_bytes = decode.NUM_TAPS * H * @sizeOf(u16);
            try self.device.copyD2H(
                std.mem.sliceAsBytes(sl.last_taps_bf16),
                self.p_ws.arena.buf,
                self.p_ws.verify_taps_s.offset + (commit_n - 1) * last_tap_bytes,
            );
        }

        for (0..commit_n) |ci| {
            if (sl.in_use) {
                sl.seq_pos = @intCast(pos_before + ci + 1);
                sl.last_tok = ver_out[ci];
                try self.recordCompletedRequest(si, ver_out[ci]);
            }
        }
        self.total_decode_steps += commit_n;
    }

    fn collectDecodingBatch(
        self: *ContinuousBatchEngine,
        dec_slots: *[MAX_ACTIVE_SEQS_LIMIT]usize,
        dec_tokens: *[MAX_ACTIVE_SEQS_LIMIT]u32,
        dec_pos: *[MAX_ACTIVE_SEQS_LIMIT]u32,
        dec_seq_ids: *[MAX_ACTIVE_SEQS_LIMIT]u32,
        need_logits: *bool,
        min_shared: *u32,
    ) usize {
        var n_dec: usize = 0;
        need_logits.* = false;
        min_shared.* = std.math.maxInt(u32);
        for (self.slots, 0..) |sl, si| {
            if (sl.in_use and sl.phase == .decoding) {
                dec_slots[n_dec] = si;
                dec_tokens[n_dec] = sl.last_tok;
                dec_pos[n_dec] = sl.seq_pos;
                dec_seq_ids[n_dec] = @intCast(si);
                if (sl.sampling.temperature > 0.0) need_logits.* = true;
                min_shared.* = @min(min_shared.*, @as(u32, @intCast(sl.shared_prefix_len)));
                n_dec += 1;
            }
        }
        return n_dec;
    }

    fn computeVerifiedSharedPrefix(
        self: *const ContinuousBatchEngine,
        dec_slots: []const usize,
        min_shared: u32,
    ) u32 {
        return verifiedCommonPrefixTokens(self.m.pager.kvPagerConst(), dec_slots, min_shared);
    }

    fn firstPrefillSlot(self: *const ContinuousBatchEngine) ?usize {
        for (self.slots, 0..) |sl, si| {
            if (sl.in_use and sl.phase == .needs_prefill) return si;
        }
        return null;
    }

    /// Executes one decode-first continuous-batching step:
    ///   1. Admits waiting requests (RadixTree prefix lookup + partial/multi-turn snapshots + batched Queue-1 ViT).
    ///   2. Pre-ensures KV headroom (evicting Radix LRU or preempting/requeueing victims on OOM).
    ///   3. Fuses active decoding slots + next prefill chunk via `runRaggedStep48VisitTp` when both exist;
    ///      otherwise runs adaptive DSpark (`n_dec=1..3`), persistent megakernel (`n_dec=1`), or single-pass
    ///      wide batched decode (`n_dec=1..max_active_seqs`), followed by standalone prefill if needed.
    pub fn step(self: *ContinuousBatchEngine) !bool {
        try self.admitWaiting();
        if (!self.hasActiveWork()) return false;

        const prof_opt = self.prof;
        const prof_t0_ns: u64 = if (prof_opt != null) prof_mod.nowMonotonicNs() else 0;
        const prof_dec0 = self.total_decode_steps;
        const prof_pf0 = self.total_prefill_tokens_computed;
        const prof_mega0 = self.total_megakernel_steps;
        const prof_spec0 = self.total_spec_steps;
        const prof_rag0 = self.total_ragged_steps;
        const prof_ghit0 = self.b_ws.graph_hits;

        // Pre-ensure +2 KV blocks for each currently decoding slot (preemption-safe before building batch lists),
        // clamped to remaining sequence capacity so block-aligned `max_seq_len` boundaries never request `max_full`.
        for (0..self.slots.len) |si| {
            const sl = &self.slots[si];
            if (sl.in_use and sl.phase == .decoding) {
                const ensure_len = clampedEnsureLen(sl.seq_pos, 2, self.m.pager.max_seq_len);
                if (ensure_len > 0) try self.ensureSeqRangeAllRanks(si, sl.seq_pos, ensure_len);
            }
        }

        var dec_slots: [MAX_ACTIVE_SEQS_LIMIT]usize = undefined;
        var dec_tokens: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_pos: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_seq_ids: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_out: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var need_logits = false;
        var min_shared: u32 = std.math.maxInt(u32);
        var n_dec = self.collectDecodingBatch(&dec_slots, &dec_tokens, &dec_pos, &dec_seq_ids, &need_logits, &min_shared);
        const pref_si_opt = self.firstPrefillSlot();

        // Ragged prefill + decode fusion when both active decode slots and a waiting prefill chunk coexist.
        const max_p = @min(self.p_ws.max_chunk -| n_dec, self.mixed_policy.prefillBudget(n_dec));
        const can_ragged = !self.b_ws.enforce_zero_eager_decode and (n_dec > 0) and (pref_si_opt != null) and
            (max_p > 0) and (n_dec <= self.b_ws.max_batch) and
            (self.bk.sconv_res_f32 != null) and
            (self.p3_k.moe_weighted_sum_f32 != null) and
            (self.p3_k.sconv_residual_f32 != null) and
            (self.p3_k.sconv_state_commit_f32 != null);
        if (can_ragged) {
            const pref_si = pref_si_opt.?;
            const psl = &self.slots[pref_si];
            var target_end: usize = psl.prompt_tokens.len;
            if (psl.next_snap_checkpoint > psl.prefill_cursor and psl.next_snap_checkpoint < target_end) {
                target_end = psl.next_snap_checkpoint;
            }
            const cur_m = @min(max_p, target_end - psl.prefill_cursor);
            if (cur_m > 0) {
                const prem_before = self.total_preemptions;
                const pf_ensure_len = clampedEnsureLen(psl.prefill_cursor, cur_m + 2, self.m.pager.max_seq_len);
                if (pf_ensure_len > 0) try self.ensureSeqRangeAllRanks(pref_si, psl.prefill_cursor, pf_ensure_len);
                if (self.total_preemptions != prem_before) {
                    n_dec = self.collectDecodingBatch(&dec_slots, &dec_tokens, &dec_pos, &dec_seq_ids, &need_logits, &min_shared);
                }
                if (n_dec > 0 and psl.in_use and psl.phase == .needs_prefill) {
                    self.stopAllPersistentWorkers();
                    var h = try self.gatherExecHandles(true);
                    const is_prompt_end = (psl.prefill_cursor + cur_m == psl.prompt_tokens.len);
                    const want_taps = is_prompt_end and self.dm != null and (pref_si < self.dm.?.cfg_m.max_reqs);
                    if (want_taps and psl.last_taps_bf16.len == 0) {
                        psl.last_taps_bf16 = try self.allocator.alloc(u16, decode.NUM_TAPS * cfg.hidden_size);
                    }

                    var vis_positions = std.ArrayList(u32).empty;
                    defer vis_positions.deinit(self.allocator);
                    var vis_e_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var vis_p_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    const v_cnt = try self.preparePrefillVisChunk(psl, cur_m, &vis_positions, &vis_e_vas, &vis_p_vas);

                    var dec_samp: [MAX_ACTIVE_SEQS_LIMIT]api.SamplingParams = undefined;
                    var any_stoch_rag = (is_prompt_end and psl.sampling.temperature > 0.0);
                    for (0..n_dec) |di| {
                        const sp = self.slots[dec_slots[di]].sampling;
                        if (sp.temperature > 0.0) any_stoch_rag = true;
                        dec_samp[di] = sp;
                    }
                    const pref_samp = psl.sampling;
                    const lm_m: usize = n_dec + @as(usize, if (is_prompt_end) 1 else 0);
                    const need_host_logits = any_stoch_rag and (h.w > 1 or self.p3_k.sample_logits == null);
                    const lm_lg_buf = if (need_host_logits) try self.allocator.alloc(f32, lm_m * @as(usize, self.m.vocab_size)) else null;
                    defer if (lm_lg_buf) |lb| self.allocator.free(lb);

                    var first_tok: u32 = 0;
                    const tp_grp: ?*p2p_tp.TpGroup = if (self.tp) |tp| &tp.group else null;
                    const rag_ts0 = util.common.nowNs();
                    try self.bindRaggedSteer(dec_slots[0..n_dec], pref_si, cur_m);
                    _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, (n_dec + cur_m) * cfg.hidden_size * 4);
                    try prefill.runRaggedStep48VisitTp(
                        h.m_ptrs[0..h.w],
                        h.p_ws_ptrs[0..h.w],
                        h.r_scratches[0..h.w],
                        h.queues[0..h.w],
                        h.sigs[0..h.w],
                        h.kernels[0..h.w],
                        h.r_kernels[0..h.w],
                        tp_grp,
                        self.kv_mode,
                        dec_tokens[0..n_dec],
                        dec_pos[0..n_dec],
                        dec_seq_ids[0..n_dec],
                        dec_samp[0..n_dec],
                        pref_si,
                        psl.prefill_cursor,
                        psl.prompt_tokens[psl.prefill_cursor..][0..cur_m],
                        is_prompt_end,
                        if (v_cnt > 0) vis_e_vas[0..h.w] else null,
                        if (v_cnt > 0) vis_p_vas[0..h.w] else null,
                        v_cnt,
                        pref_samp,
                        dec_out[0..n_dec],
                        if (is_prompt_end) &first_tok else null,
                        if (want_taps) psl.last_taps_bf16 else null,
                        lm_lg_buf,
                    );
                    self.hazards.flushBarrier();
                    try self.commitExecSignals(&h);
                    const rag_ts1 = util.common.nowNs();
                    const rag_ns: i128 = @as(i128, rag_ts1) - @as(i128, rag_ts0);
                    if (rag_ns > 0) {
                        self.mixed_policy.observeStep(n_dec, cur_m, @as(f64, @floatFromInt(rag_ns)) / 1.0e6);
                    }

                    self.total_ragged_steps += 1;
                    self.total_decode_steps += 1;
                    self.total_prefill_tokens_computed += cur_m;

                    const V: usize = self.m.vocab_size;
                    for (0..n_dec) |di| {
                        const si = dec_slots[di];
                        var d_tok = dec_out[di];
                        if (lm_lg_buf) |lb| {
                            if (self.slots[si].sampling.temperature > 0.0) {
                                d_tok = self.sampleFromLogits(lb[di * V ..][0..V], self.slots[si].sampling, false);
                            }
                        }
                        if (self.slots[si].in_use) {
                            self.slots[si].seq_pos += 1;
                            self.slots[si].last_tok = d_tok;
                            try self.recordCompletedRequest(si, d_tok);
                        }
                    }

                    if (is_prompt_end and lm_lg_buf != null and psl.sampling.temperature > 0.0) {
                        first_tok = self.sampleFromLogits(lm_lg_buf.?[n_dec * V ..][0..V], psl.sampling, false);
                    }
                    psl.prefill_cursor += cur_m;
                    psl.seq_pos = @intCast(psl.prefill_cursor);
                    try self.savePrefillCheckpointIfReached(pref_si);
                    if (is_prompt_end) {
                        try self.finishPrefillSlot(pref_si, first_tok, want_taps);
                    }
                    self.finishProfStep(prof_t0_ns, prof_dec0, prof_pf0, prof_mega0, prof_spec0, prof_rag0, prof_ghit0, n_dec, 1);
                    return true;
                }
            }
        }

        if (n_dec > 0) {
            const H = cfg.hidden_size;
            try self.syncAllPagerTables();
            var h = try self.gatherExecHandles(false);

            var all_can_spec = self.enable_dspark and !self.b_ws.enforce_zero_eager_decode and
                (n_dec <= 3) and (self.dm != null) and (self.dk != null) and
                (self.p3_k.batch_copy_u32 != null);
            if (all_can_spec and n_dec == 1) {
                const solo_req_id = self.slots[dec_slots[0]].req_id;
                if (self.dspark_last_req_id != solo_req_id) {
                    self.dspark_last_req_id = solo_req_id;
                    self.dspark_sched.resetForRequest();
                }
            }
            const k_spec_cfg: u32 = if (all_can_spec) self.dspark_sched.stepSelectK(@intCast(n_dec)) else 0;
            if (k_spec_cfg == 0) all_can_spec = false;
            if (all_can_spec) {
                for (0..n_dec) |di| {
                    const si = dec_slots[di];
                    const sl = &self.slots[si];
                    const has_rem = sl.generated.items.len + 1 < sl.max_new_tokens;
                    const k_r_slot: usize = if (has_rem) @min(@as(usize, k_spec_cfg), @min(sl.max_new_tokens - sl.generated.items.len - 1, 6)) else 0;
                    const ok_slot = (si < self.dm.?.cfg_m.max_reqs) and
                        (sl.last_taps_bf16.len == decode.NUM_TAPS * H) and
                        has_rem and
                        (@as(usize, sl.seq_pos) + k_r_slot + 3 < self.m.pager.max_seq_len);
                    if (!ok_slot) {
                        all_can_spec = false;
                        break;
                    }
                }
                if (all_can_spec) {
                    const prem_before = self.total_preemptions;
                    for (0..n_dec) |di| {
                        if (self.total_preemptions != prem_before) break;
                        const si = dec_slots[di];
                        const sl = &self.slots[si];
                        const k_r_slot: usize = @min(@as(usize, k_spec_cfg), @min(sl.max_new_tokens - sl.generated.items.len - 1, 6));
                        self.ensureSeqRangeAllRanks(si, sl.seq_pos, k_r_slot + 3) catch |err| {
                            if (err == error.OutOfMemory) {
                                all_can_spec = false;
                                break;
                            }
                            return err;
                        };
                    }
                    if (self.total_preemptions != prem_before) {
                        n_dec = self.collectDecodingBatch(&dec_slots, &dec_tokens, &dec_pos, &dec_seq_ids, &need_logits, &min_shared);
                        all_can_spec = false;
                    } else if (all_can_spec) {
                        try self.syncAllPagerTables();
                    }
                }
            }

            if (all_can_spec and n_dec > 0) {
                self.stopAllPersistentWorkers();
                for (0..n_dec) |di| {
                    try self.runDsparkForSlot(&h, dec_slots[di], k_spec_cfg);
                }
            } else if (self.tp != null and canUseSoloMegakernel(
                self.steer != null,
                n_dec,
                self.enable_megakernel,
                h.kernels[0].decode_megakernel != null,
                self.m.source_format,
                self.m.expert_format,
                self.m.is_real_weights or !need_logits or self.slots[dec_slots[0]].sampling.temperature > 0.0,
            )) {
                if (self.b_ws.enforce_zero_eager_decode) {
                    const mega_sink = aql_graph.GraphCaptureSink.forMegakernel(.strict_zero_eager);
                    _ = try mega_sink.resolveServeDecodePath(0, 1);
                }
                const tp = self.tp.?;
                const solo_si = dec_slots[0];
                const solo_sl = &self.slots[solo_si];
                for (0..h.w) |r| {
                    try h.m_ptrs[r].bindPersistentSeq(solo_si);
                    try h.m_ptrs[r].startPersistentWorker(h.queues[r], &h.sigs[r], h.kernels[r].decode_megakernel orelse return error.MissingKernelModule);
                }
                const need_w_logits = (solo_sl.sampling.temperature > 0.0);
                var doorbells: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..h.w) |r| {
                    doorbells[r] = try h.m_ptrs[r].submitRingDecodeStepOpt(solo_si, solo_sl.seq_pos, solo_sl.last_tok, self.kv_mode, self.dense_mode, false, decode.SOFTCAP, need_w_logits);
                }
                var tok0: u32 = 0;
                for (0..h.w) |r| {
                    const dec = try h.m_ptrs[r].waitRingDecodeStep(doorbells[r]);
                    if (r == 0) tok0 = dec.token_id else if (dec.token_id != tok0) return error.VerificationFailed;
                }
                try tp.group.checkAbort();

                var final_tok = tok0;
                if (solo_sl.sampling.temperature > 0.0) {
                    const full_lg = try self.allocator.alloc(f32, self.m.vocab_size);
                    defer self.allocator.free(full_lg);
                    for (0..h.w) |r| {
                        const mr = h.m_ptrs[r];
                        const raw_l = @as([*]const f32, @ptrCast(@alignCast(mr.out_logits_host_buf.host_ptr.?)))[0..mr.vocab_local];
                        @memcpy(full_lg[mr.vocab_start .. mr.vocab_start + mr.vocab_local], raw_l);
                    }
                    final_tok = self.sampleFromLogits(full_lg, solo_sl.sampling, true);
                }
                self.total_megakernel_steps += 1;
                self.total_decode_steps += 1;
                if (solo_sl.in_use) {
                    solo_sl.seq_pos += 1;
                    solo_sl.last_tok = final_tok;
                    try self.recordCompletedRequest(solo_si, final_tok);
                }
            } else if (self.tp == null and canUseSoloMegakernel(
                self.steer != null,
                n_dec,
                self.enable_megakernel,
                self.bk.decode_megakernel != null,
                self.m.source_format,
                self.m.expert_format,
                self.m.is_real_weights or !need_logits or self.slots[dec_slots[0]].sampling.temperature > 0.0,
            )) {
                if (self.b_ws.enforce_zero_eager_decode) {
                    const mega_sink = aql_graph.GraphCaptureSink.forMegakernel(.strict_zero_eager);
                    _ = try mega_sink.resolveServeDecodePath(0, 1);
                }
                const solo_si = dec_slots[0];
                const solo_sl = &self.slots[solo_si];
                try self.m.bindPersistentSeq(solo_si);
                try self.m.startPersistentWorker(self.q, &self.sig, self.bk.decode_megakernel.?);
                const sp = solo_sl.sampling;
                const do_gpu_sample = (sp.temperature > 0.0 and sp.top_k != 1);
                const rand_u01: f32 = if (do_gpu_sample) @floatCast(util.sampling.nextPrngU01(&self.prng_state, sp.seed)) else 0.0;
                const m_db = try self.m.submitRingDecodeStepEx(
                    solo_si,
                    solo_sl.seq_pos,
                    solo_sl.last_tok,
                    self.kv_mode,
                    self.dense_mode,
                    false,
                    decode.SOFTCAP,
                    false,
                    if (do_gpu_sample) sp.temperature else 0.0,
                    sp.top_p,
                    sp.top_k,
                    rand_u01,
                );
                const m_out = try self.m.waitRingDecodeStep(m_db);
                const final_tok = m_out.token_id;
                self.total_megakernel_steps += 1;
                self.total_decode_steps += 1;
                if (solo_sl.in_use) {
                    solo_sl.seq_pos += 1;
                    solo_sl.last_tok = final_tok;
                    try self.recordCompletedRequest(solo_si, final_tok);
                }
            } else if (n_dec > 0) {
                self.stopAllPersistentWorkers();
                var samp_arr: [MAX_ACTIVE_SEQS_LIMIT]api.SamplingParams = undefined;
                const dec_ts0 = util.common.nowNs();
                var dec_off: usize = 0;
                while (dec_off < n_dec) {
                    const chunk_n: usize = if (self.b_ws.enforce_zero_eager_decode)
                        @min(@as(usize, 32), n_dec - dec_off)
                    else
                        (n_dec - dec_off);
                    const chunk_slots = dec_slots[dec_off .. dec_off + chunk_n];
                    const chunk_toks = dec_tokens[dec_off .. dec_off + chunk_n];
                    const chunk_pos = dec_pos[dec_off .. dec_off + chunk_n];
                    const chunk_seq_ids = dec_seq_ids[dec_off .. dec_off + chunk_n];
                    const chunk_out = dec_out[dec_off .. dec_off + chunk_n];
                    var chunk_need_logits = false;
                    var chunk_min_shared: u32 = std.math.maxInt(u32);
                    for (chunk_slots, 0..) |si, di| {
                        const csl = &self.slots[si];
                        samp_arr[di] = csl.sampling;
                        if (csl.sampling.temperature > 0.0) chunk_need_logits = true;
                        chunk_min_shared = @min(chunk_min_shared, @as(u32, @intCast(csl.shared_prefix_len)));
                    }
                    if (chunk_min_shared == std.math.maxInt(u32)) chunk_min_shared = 0;
                    const l3_prefix: u32 = self.computeVerifiedSharedPrefix(chunk_slots, chunk_min_shared);
                    try self.bindBatchedSteer(chunk_slots);
                    if (self.tp) |tp| {
                        _ = self.hazards.recordWrite(self.b_ws.logits_s.va, @intCast(chunk_n * @as(usize, self.m.vocab_local) * 4));
                        try batched_decode.runBatchedDecodeStepTp(
                            h.m_ptrs[0..h.w],
                            h.b_ws_ptrs[0..h.w],
                            h.queues[0..h.w],
                            h.sigs[0..h.w],
                            h.b_kernels[0..h.w],
                            &tp.group,
                            self.kv_mode,
                            self.dense_mode,
                            chunk_toks,
                            chunk_pos,
                            chunk_seq_ids,
                            l3_prefix,
                            if (chunk_need_logits) samp_arr[0..chunk_n] else null,
                            chunk_out,
                            null,
                        );
                        self.hazards.flushBarrier();
                        try self.commitExecSignals(&h);
                        for (chunk_slots, 0..) |si, di| {
                            if (self.slots[si].in_use) {
                                self.slots[si].seq_pos += 1;
                                self.slots[si].last_tok = chunk_out[di];
                                try self.recordCompletedRequest(si, chunk_out[di]);
                            }
                        }
                    } else {
                        const use_gpu_sampling = chunk_need_logits and self.bk.sample_logits != null;
                        const logits_need = chunk_n * @as(usize, self.m.vocab_size);
                        if (chunk_need_logits and !use_gpu_sampling and self.dec_host_logits_f32.len < logits_need) {
                            self.dec_host_logits_f32 = try self.allocator.realloc(self.dec_host_logits_f32, logits_need);
                        }
                        const logits_buf: ?[]f32 = if (chunk_need_logits and !use_gpu_sampling) self.dec_host_logits_f32[0..logits_need] else null;

                        _ = self.hazards.recordWrite(self.b_ws.logits_s.va, @intCast(chunk_n * @as(usize, self.m.vocab_size) * 4));
                        try batched_decode.runBatchedDecodeStepWithSampling(
                            &self.m,
                            &self.b_ws,
                            self.q,
                            &self.sig,
                            self.bk,
                            self.kv_mode,
                            self.dense_mode,
                            chunk_toks,
                            chunk_pos,
                            chunk_seq_ids,
                            l3_prefix,
                            if (use_gpu_sampling) samp_arr[0..chunk_n] else null,
                            chunk_out,
                            logits_buf,
                        );
                        self.hazards.flushBarrier();

                        for (chunk_slots, 0..) |si, di| {
                            const tok = if (logits_buf) |lb|
                                self.sampleFromLogits(lb[di * @as(usize, self.m.vocab_size) ..][0..self.m.vocab_size], self.slots[si].sampling, false)
                            else
                                chunk_out[di];
                            if (self.slots[si].in_use) {
                                self.slots[si].seq_pos += 1;
                                self.slots[si].last_tok = tok;
                                try self.recordCompletedRequest(si, tok);
                            }
                        }
                    }
                    dec_off += chunk_n;
                }
                const dec_ts1 = util.common.nowNs();
                const dec_ns: i128 = @as(i128, dec_ts1) - @as(i128, dec_ts0);
                if (dec_ns > 0) {
                    self.mixed_policy.observeStep(n_dec, 0, @as(f64, @floatFromInt(dec_ns)) / 1.0e6);
                }
                self.total_decode_steps += 1;
            }
        }

        // 3. Standalone chunked prefill for the first `.needs_prefill` request
        if (self.firstPrefillSlot()) |si| {
            const sl = &self.slots[si];
            self.stopAllPersistentWorkers();
            var target_end: usize = sl.prompt_tokens.len;
            if (sl.next_snap_checkpoint > sl.prefill_cursor and sl.next_snap_checkpoint < target_end) {
                target_end = sl.next_snap_checkpoint;
            }
            const rem = target_end - sl.prefill_cursor;
            const cur_m = @min(self.prefill_chunk, rem);
            const is_prompt_end = (sl.prefill_cursor + cur_m == sl.prompt_tokens.len);

            const pf_ensure_len = clampedEnsureLen(sl.prefill_cursor, cur_m + 2, self.m.pager.max_seq_len);
            if (pf_ensure_len > 0) try self.ensureSeqRangeAllRanks(si, sl.prefill_cursor, pf_ensure_len);

            var vis_positions = std.ArrayList(u32).empty;
            defer vis_positions.deinit(self.allocator);
            var vis_e_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var vis_p_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            const v_cnt = try self.preparePrefillVisChunk(sl, cur_m, &vis_positions, &vis_e_vas, &vis_p_vas);

            const want_taps = is_prompt_end and self.dm != null and (si < self.dm.?.cfg_m.max_reqs);
            if (want_taps and sl.last_taps_bf16.len == 0) {
                sl.last_taps_bf16 = try self.allocator.alloc(u16, decode.NUM_TAPS * cfg.hidden_size);
            }

            var first_tok: u32 = 0;
            try self.bindUniformSteer(@intCast(cur_m), sl.sampling.steer_alpha);
            if (self.tp) |tp| {
                var h = try self.gatherExecHandles(false);
                _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, cur_m * cfg.hidden_size * 4);
                try prefill.runPrefillSeqRange48VisitTpEx(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    sl.prefill_cursor,
                    sl.prompt_tokens[sl.prefill_cursor..][0..cur_m],
                    is_prompt_end,
                    if (v_cnt > 0) vis_e_vas[0..h.w] else null,
                    if (v_cnt > 0) vis_p_vas[0..h.w] else null,
                    v_cnt,
                    if (want_taps) sl.last_taps_bf16 else null,
                    if (is_prompt_end) &first_tok else null,
                );
                self.hazards.flushBarrier();
                try self.commitExecSignals(&h);

                if (is_prompt_end and sl.sampling.temperature > 0.0) {
                    const full_lg = try self.allocator.alloc(f32, self.m.vocab_size);
                    defer self.allocator.free(full_lg);
                    for (0..h.w) |r| {
                        const mr = h.m_ptrs[r];
                        const seg = try self.allocator.alloc(f32, mr.vocab_local);
                        defer self.allocator.free(seg);
                        try mr.arena.copyOut(self.device, std.mem.sliceAsBytes(seg), mr.out_logits_slice);
                        @memcpy(full_lg[mr.vocab_start .. mr.vocab_start + mr.vocab_local], seg);
                    }
                    first_tok = self.sampleFromLogits(full_lg, sl.sampling, true);
                }
            } else {
                const use_gpu_sampling = is_prompt_end and (sl.sampling.temperature > 0.0) and (self.p3_k.sample_logits != null);
                const need_prefill_logits = is_prompt_end and (sl.sampling.temperature > 0.0) and !use_gpu_sampling;
                const lg_buf = if (need_prefill_logits) try self.allocator.alloc(f32, self.m.vocab_size) else null;
                defer if (lg_buf) |lb| self.allocator.free(lb);

                _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, cur_m * cfg.hidden_size * 4);
                try prefill.runPrefillSeqRange48VisitEx(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    sl.prefill_cursor,
                    sl.prompt_tokens[sl.prefill_cursor..][0..cur_m],
                    is_prompt_end,
                    if (v_cnt > 0) vis_e_vas[0] else null,
                    if (v_cnt > 0) vis_positions.items else null,
                    if (use_gpu_sampling) sl.sampling else .{},
                    lg_buf,
                    if (want_taps) sl.last_taps_bf16 else null,
                    if (is_prompt_end) &first_tok else null,
                );
                self.hazards.flushBarrier();
                if (lg_buf) |lb| {
                    first_tok = self.sampleFromLogits(lb, sl.sampling, false);
                }
            }

            self.total_prefill_tokens_computed += cur_m;
            sl.prefill_cursor += cur_m;
            sl.seq_pos = @intCast(sl.prefill_cursor);
            try self.savePrefillCheckpointIfReached(si);
            if (is_prompt_end) {
                try self.finishPrefillSlot(si, first_tok, want_taps);
            }
        }
        var dec_cnt: usize = 0;
        var pf_cnt: usize = 0;
        for (self.slots) |sl| {
            if (!sl.in_use) continue;
            if (sl.phase == .decoding) dec_cnt += 1 else pf_cnt += 1;
        }
        self.finishProfStep(prof_t0_ns, prof_dec0, prof_pf0, prof_mega0, prof_spec0, prof_rag0, prof_ghit0, dec_cnt, pf_cnt);
        return true;
    }

    fn finishProfStep(
        self: *ContinuousBatchEngine,
        t0_ns: u64,
        dec0: u64,
        pf0: u64,
        mega0: u64,
        spec0: u64,
        rag0: u64,
        ghit0: u64,
        n_dec_slots: usize,
        n_pf_slots: usize,
    ) void {
        const p = self.prof orelse return;
        const pf_toks: usize = @intCast(self.total_prefill_tokens_computed -| pf0);
        const is_mega = (self.total_megakernel_steps > mega0);
        const is_dspark = (self.total_spec_steps > spec0);
        const is_ragged = (self.total_ragged_steps > rag0);
        const graph_hit = (self.b_ws.graph_hits > ghit0);
        const sig_ts = self.device.readSignalTs(&self.sig);
        const harvested_ticks = if (p.wantPhases()) p.harvestPhaseSignals(sig_ts.end_ts) else 0;
        const gpu_ticks = if (harvested_ticks > 0) harvested_ticks else (sig_ts.end_ts -| sig_ts.start_ts);
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            if (w > 1) {
                var min_ts: u64 = std.math.maxInt(u64);
                var max_ts: u64 = 0;
                const ts0 = sig_ts;
                const e0 = if (ts0.end_ts != 0) ts0.end_ts else ts0.start_ts;
                if (e0 != 0) {
                    min_ts = @min(min_ts, e0);
                    max_ts = @max(max_ts, e0);
                }
                for (1..w) |r| {
                    const rts = self.device.readSignalTs(&tp.sigs[r]);
                    const er = if (rts.end_ts != 0) rts.end_ts else rts.start_ts;
                    if (er != 0) {
                        min_ts = @min(min_ts, er);
                        max_ts = @max(max_ts, er);
                    }
                }
                if (max_ts >= min_ts and min_ts != std.math.maxInt(u64)) {
                    p.onTpSkew((max_ts - min_ts) * 10);
                }
            }
        }
        const dec_n: usize = @max(n_dec_slots, @as(usize, @intCast(self.total_decode_steps -| dec0)));
        prof_mod.usdtProbe2("hix2", "inkling2_step", dec_n, pf_toks);
        p.recordStepEx(
            prof_mod.nowMonotonicNs() -| t0_ns,
            gpu_ticks,
            if (is_ragged) dec_n else if (pf_toks == 0 or is_mega or is_dspark) dec_n else 0,
            if (is_ragged) n_pf_slots else if (pf_toks > 0) 1 else 0,
            pf_toks,
            is_mega,
            graph_hit,
            is_dspark,
            0,
        );
        for (self.slots) |sl| {
            if (!sl.in_use) continue;
            const r_blks = if (sl.shared_prefix_len > 0) (sl.shared_prefix_len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE else 0;
            p.onReqContext(sl.req_id, sl.prompt_tokens.len + sl.generated.items.len, r_blks);
        }
        self.syncProfMem();
    }

    pub fn syncProfMem(self: *ContinuousBatchEngine) void {
        const p = self.prof orelse return;
        var kv_b: u64 = 0;
        for (self.m.pager.kv.kv_pool_slices) |s| kv_b += s.size;
        var w_arena_b: u64 = self.m.arena.offset;
        var scr_b: u64 = self.p_ws.arena.offset + self.b_ws.arena.offset;
        var aql_b: u64 = self.b_ws.graph_cache.totalVramBytes() + self.b_ws.split_graph_cache.totalVramBytes();
        var moe_off_b: u64 = 0;
        if (self.m.expert_pager) |*ep| {
            for (ep.core.layers) |lp| {
                if (lp.pool.vram_buf) |vb| moe_off_b += vb.size;
            }
        }
        var gtt_kv_b: u64 = 0;
        var disk_b: u64 = 0;
        if (self.kv_offload) |*kvo| {
            if (kvo.store.ram_buf) |rb| gtt_kv_b += rb.size;
            disk_b += kvo.store.stats.bytes_disk_write;
        }
        if (self.tp) |tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                w_arena_b += tp.models[r].arena.offset;
                scr_b += tp.workspaces[r].arena.offset + tp.b_workspaces[r].arena.offset;
                aql_b += tp.b_workspaces[r].graph_cache.totalVramBytes() + tp.b_workspaces[r].split_graph_cache.totalVramBytes();
                for (tp.models[r].pager.kv.kv_pool_slices) |s| kv_b += s.size;
                if (tp.models[r].expert_pager) |*ep| {
                    for (ep.core.layers) |lp| {
                        if (lp.pool.vram_buf) |vb| moe_off_b += vb.size;
                    }
                }
                if (tp.kv_offloads[r]) |*kvo| {
                    if (kvo.store.ram_buf) |rb| gtt_kv_b += rb.size;
                    disk_b += kvo.store.stats.bytes_disk_write;
                }
            }
        }
        var active_blks: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.prefill_cursor > 0) {
                active_blks += (sl.seq_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            }
        }
        const tot_b = @max(@as(usize, 1), self.m.pager.blocks_per_visit);
        const free_b = @min(self.m.pager.freeBlocksRemaining(5), tot_b);
        const used_b = tot_b -| free_b;
        const act_b = @min(active_blks, used_b);
        const radix_b = used_b -| act_b;

        p.updateMem(.{
            .vram_weights_bytes = w_arena_b -| kv_b,
            .vram_scratch_bytes = scr_b,
            .vram_kv_bytes = kv_b,
            .vram_kv_free_bytes = (kv_b * free_b) / tot_b,
            .vram_kv_active_bytes = (kv_b * act_b) / tot_b,
            .vram_kv_radix_bytes = (kv_b * radix_b) / tot_b,
            .vram_moe_offload_bytes = moe_off_b,
            .vram_aql_graph_bytes = aql_b,
            .gtt_kv_offload_bytes = gtt_kv_b,
            .disk_spill_bytes = disk_b,
        });
    }

    pub fn formatProfileJson(self: *const ContinuousBatchEngine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn profSessionOpaque(self: *const ContinuousBatchEngine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }
};

pub fn verifiedCommonPrefixTokens(
    pager: *const PagerMod.KvPager,
    slot_ids: []const usize,
    min_shared: u32,
) u32 {
    if (slot_ids.len < 2 or min_shared < 256 or min_shared == std.math.maxInt(u32)) return 0;
    const max_blks: usize = @as(usize, min_shared) / RadixMod.BLOCK_SIZE;
    if (max_blks == 0) return 0;

    var common_blks: usize = max_blks;
    var has_full_layer = false;
    for (0..pager.num_layers) |l| {
        if (pager.layer_specs[l].window > 0) continue;
        has_full_layer = true;
        const max_l = pager.maxLogicalBlocksForLayer(l);
        const limit = @min(common_blks, max_l);
        var layer_common: usize = 0;
        while (layer_common < limit) : (layer_common += 1) {
            const p0 = pager.host_tables[l][slot_ids[0] * max_l + layer_common];
            if (p0 == PagerMod.TAP_NONE) break;
            var all_match = true;
            for (slot_ids[1..]) |si| {
                if (pager.host_tables[l][si * max_l + layer_common] != p0) {
                    all_match = false;
                    break;
                }
            }
            if (!all_match) break;
        }
        common_blks = layer_common;
        if (common_blks * RadixMod.BLOCK_SIZE < 256) return 0;
    }
    if (!has_full_layer) return 0;
    const verified_toks = common_blks * RadixMod.BLOCK_SIZE;
    return if (verified_toks >= 256) @intCast(verified_toks) else 0;
}

test "verifiedCommonPrefixTokens requires identical physical prefix blocks" {
    const specs = [_]PagerMod.KvLayerSpec{
        .{ .window = 128 },
        .{ .window = 0 },
    };
    var pager = try PagerMod.KvPager.init(std.testing.allocator, null, null, .fp16, &specs, 4, 256, 1024, 2, 64);
    defer pager.deinit();

    // Slots 0 & 1 share 256 prefix tokens physically via sharePrefixBlocks.
    try pager.ensureRangeAllLayers(0, 0, 272);
    try pager.sharePrefixBlocks(0, 1, 256);
    try pager.ensureRangeAllLayers(1, 256, 16);
    try std.testing.expectEqual(@as(u32, 256), verifiedCommonPrefixTokens(&pager, &.{ 0, 1 }, 256));

    // Slot 2 independently allocates its own 272 tokens -> different physical blocks despite shared_prefix_len >= 256.
    try pager.ensureRangeAllLayers(2, 0, 272);
    try std.testing.expectEqual(@as(u32, 0), verifiedCommonPrefixTokens(&pager, &.{ 0, 2 }, 256));
    try std.testing.expectEqual(@as(u32, 0), verifiedCommonPrefixTokens(&pager, &.{ 0, 1, 2 }, 256));

    // Slots 0 & 1 with inflated min_shared=512 (only 256 tokens match) clamp to verified 256.
    try std.testing.expectEqual(@as(u32, 256), verifiedCommonPrefixTokens(&pager, &.{ 0, 1 }, 512));

    // Single slot returns 0.
    try std.testing.expectEqual(@as(u32, 0), verifiedCommonPrefixTokens(&pager, &.{0}, 256));
}

test "ContinuousBatchEngine basic state sizes" {
    try std.testing.expectEqual(@as(usize, 8), MAX_ACTIVE_SEQS);
    try std.testing.expectEqual(@as(usize, 4), VIS_OUT_SLOTS);
    const snap = api.EngineMetricsSnapshot{};
    try std.testing.expectEqual(@as(u64, 0), snap.total_preemptions);
    try std.testing.expectEqual(@as(u64, 0), snap.total_radix_evictions);
    try std.testing.expectEqual(@as(u64, 0), snap.total_ragged_steps);
}

test "resolveDenseMode and EngineConfig validation" {
    try std.testing.expectEqual(abi.HIX2_DENSE_MODE_FP16, resolveDenseMode(.auto, true));
    try std.testing.expectEqual(abi.HIX2_DENSE_MODE_W8A16, resolveDenseMode(.auto, false));
    try std.testing.expectEqual(abi.HIX2_DENSE_MODE_W8A16, resolveDenseMode(.w8a16, true));

    const valid = try validateEngineConfig(.{ .max_active_seqs = 16, .max_snapshots = 0, .prefill_chunk = 512, .spec_k_r = 5 });
    try std.testing.expectEqual(@as(usize, 16), valid.max_active_seqs);
    try std.testing.expectEqual(@as(usize, 0), valid.max_snapshots);
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_active_seqs = 0 }));
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_active_seqs = 65 }));
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_snapshots = 200 }));

    const off_valid = try validateEngineConfig(.{ .moe_offload_vram_mb = 256, .enable_megakernel = true });
    try std.testing.expect(!off_valid.enable_megakernel);
    try std.testing.expectEqual(@as(usize, 256), off_valid.moe_offload_vram_mb);
    try std.testing.expect(off_valid.moe_lookahead);

    const steer_valid = try validateEngineConfig(.{ .steer_file = "/tmp/steer.gguf", .enable_megakernel = true });
    try std.testing.expect(!steer_valid.enable_megakernel);
    try std.testing.expectEqualStrings("/tmp/steer.gguf", steer_valid.steer_file.?);
}

test "Inkling2 fillRaggedSteerAlphas packs per-slot decode and prefill alphas for M_tot rows" {
    var slots: [4]ActiveRequest = @splat(.{});
    slots[0].sampling.steer_alpha = 0.0;
    slots[1].sampling.steer_alpha = null; // fallback to default_alpha
    slots[2].sampling.steer_alpha = 1.75;
    slots[3].sampling.steer_alpha = 0.5; // prefill request
    const dec_slots = [_]usize{ 2, 0, 1 };
    var out: [7]f32 = @splat(-9.0);
    ContinuousBatchEngine.fillRaggedSteerAlphas(&out, &slots, &dec_slots, 3, 4, 1.25);
    try std.testing.expectEqualSlices(f32, &.{ 1.75, 0.0, 1.25, 0.5, 0.5, 0.5, 0.5 }, &out);
}

test "Inkling2 MixedBatchPolicy aligns ragged prefill cap to dense tile_bm=64" {
    var mp = chunk_policy.MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 64,
        .fast_path_max_m = 576,
        .max_chunk = 576,
    });
    const cap1 = mp.mixedTotalCap(2);
    try std.testing.expectEqual(@as(usize, 64), cap1);
    try std.testing.expectEqual(@as(usize, 62), cap1 - 2);
    mp.observeStep(2, 0, 8.0);
    for (0..4) |_| mp.observeStep(2, 62, 11.0);
    try std.testing.expectEqual(@as(usize, 128), mp.mixedTotalCap(2));
}

test "Inkling2 clamps KV ensure lookahead at block-aligned max_seq_len and checks speculative per-token stop" {
    // Block-aligned max_seq_len=4096 at seq_pos=4095: lookahead 2 must clamp to 1
    // (avoiding logical block 4096 / BLOCK_SIZE == max_full OOM).
    try std.testing.expectEqual(@as(usize, 2), ContinuousBatchEngine.clampedEnsureLen(4094, 2, 4096));
    try std.testing.expectEqual(@as(usize, 1), ContinuousBatchEngine.clampedEnsureLen(4095, 2, 4096));
    try std.testing.expectEqual(@as(usize, 0), ContinuousBatchEngine.clampedEnsureLen(4096, 2, 4096));

    // Speculative commit of 2 tokens starting at pos_before=4094 with max_seq_len=4096:
    // token 0 advances to seq_pos_after=4095 (must NOT terminate early and drop token 1),
    // token 1 advances to seq_pos_after=4096 (terminates cleanly with finish_reason="length").
    const pos_before: usize = 4094;
    try std.testing.expect(!ContinuousBatchEngine.isTokenLengthLimitReached(1, 16384, pos_before + 1, 4096));
    try std.testing.expect(ContinuousBatchEngine.isTokenLengthLimitReached(2, 16384, pos_before + 2, 4096));
}

test "Inkling2 Spotlight GQA wiring, ABI layout, and fail-closed validation" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(abi.Hix2SpotlightGqaArgs));
    try std.testing.expectEqual(@as(usize, 8), SPOTLIGHT_NUM_FULL_VISITS);
    try std.testing.expectEqual(@as(usize, 24), SPOTLIGHT_NUM_Q_HEADS);

    // Full-visit mapping matches Inkling-2's 8 global attention visits only.
    try std.testing.expectEqual(@as(?usize, 0), fullVisitSubIdx(5));
    try std.testing.expectEqual(@as(?usize, 7), fullVisitSubIdx(47));
    try std.testing.expectEqual(@as(?usize, null), fullVisitSubIdx(0));
    try std.testing.expectEqual(@as(?usize, null), fullVisitSubIdx(10));

    // Reject sliding-layer visit index and invalid shapes fail-closed.
    try std.testing.expectError(error.InvalidSpotlightRequest, buildSpotlightGqaArgs(.{
        .visit_idx = 0,
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .sinks_va = 0x4800,
        .out_scores_va = 0x5000,
        .num_q_heads = 24,
        .num_kv_heads = 8,
        .kv_mode = .int8_per32,
        .q_m = 4,
        .q_pos_start = 100,
        .ctx_start = 0,
        .ctx_len = 64,
        .inv_q_total = 0.25,
    }));

    const args = try buildSpotlightGqaArgs(.{
        .visit_idx = 47,
        .q_va = 0x1000,
        .q_scale_va = 0x1500,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .sinks_va = 0x4800,
        .out_scores_va = 0x5000,
        .num_q_heads = 24,
        .num_kv_heads = 8,
        .kv_mode = .int8_per32,
        .q_m = 4,
        .q_pos_start = 100,
        .ctx_start = 0,
        .ctx_len = 64,
        .inv_q_total = 0.25,
    });
    try std.testing.expectEqual(abi.HIX2_SPOTLIGHT_GQA_KV_TOKEN_MAJOR, args.kv_layout);
    try std.testing.expectEqual(abi.HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PER32, args.kv_mode);
    try std.testing.expectEqual(@as(u64, 0x4800), args.sinks_va);
    try std.testing.expectEqual(cfg.head_dim, args.head_dim);
    try std.testing.expectEqual(@as(u32, 0), args.window);
    try std.testing.expectApproxEqAbs(cfg.log_scaling_alpha, args.q_log_alpha, 1e-6);
    try std.testing.expectApproxEqAbs(cfg.qk_l2_clip_threshold, args.qk_clip, 1e-4);

    // Mismatched adapter shape [6, 16] fails closed; exact [8, 24] passes.
    var bad_hw: [6 * 16]f32 = @splat(1.0 / 96.0);
    const bad_st = try spotlight_head_mod.appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ 6, 16 }, .vals = &bad_hw },
    });
    defer a.free(bad_st);
    var bad_sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(a, bad_st, 6, 16);
    defer bad_sh.deinit();
    try std.testing.expectError(error.InvalidSpotlightHeadShape, validateSpotlightHeadShape(&bad_sh));

    var good_hw: [SPOTLIGHT_NUM_FULL_VISITS * SPOTLIGHT_NUM_Q_HEADS]f32 = @splat(1.0 / 192.0);
    const good_st = try spotlight_head_mod.appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ SPOTLIGHT_NUM_FULL_VISITS, SPOTLIGHT_NUM_Q_HEADS }, .vals = &good_hw },
    });
    defer a.free(good_st);
    var good_sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(a, good_st, SPOTLIGHT_NUM_FULL_VISITS, SPOTLIGHT_NUM_Q_HEADS);
    defer good_sh.deinit();
    try validateSpotlightHeadShape(&good_sh);

    // Compile-check EngineBackend vtable exports and confirm supportsSpotlight gating.
    _ = &ContinuousBatchEngine.supportsSpotlight;
    _ = &ContinuousBatchEngine.spotlightScore;
    _ = &ContinuousBatchEngine.loadSpotlightKernels;
    _ = &ContinuousBatchEngine.scoreQueryVisitQ;
    var dummy_eng: ContinuousBatchEngine = undefined;
    dummy_eng.tp = null;
    dummy_eng.spotlight_k = @splat(null);
    dummy_eng.spotlight_head = null;
    dummy_eng.m = undefined;
    dummy_eng.m.num_heads = SPOTLIGHT_NUM_Q_HEADS;
    dummy_eng.m.num_kv_heads = 8;
    try std.testing.expect(!dummy_eng.supportsSpotlight());
    const dummy_sk = SpotlightGqaKernels{
        .lse_f16 = std.mem.zeroes(hal.KernelDesc),
        .accum_f16 = std.mem.zeroes(hal.KernelDesc),
    };
    dummy_eng.spotlight_k[0] = dummy_sk;
    // Enabled with missing head (uniform / explicit req.heads fallback supported).
    try std.testing.expect(dummy_eng.supportsSpotlight());
    // Sidecar head presence keeps supportsSpotlight() true.
    dummy_eng.spotlight_head = good_sh;
    try std.testing.expect(dummy_eng.supportsSpotlight());
    // Mismatched head geometry fails closed.
    dummy_eng.m.num_heads = 16;
    try std.testing.expect(!dummy_eng.supportsSpotlight());
    dummy_eng.m.num_heads = SPOTLIGHT_NUM_Q_HEADS;
    dummy_eng.m.num_kv_heads = 0;
    try std.testing.expect(!dummy_eng.supportsSpotlight());
    dummy_eng.m.num_kv_heads = 7;
    try std.testing.expect(!dummy_eng.supportsSpotlight());
    dummy_eng.m.num_kv_heads = 8;
    // Fail-closed for TP > 1 until cross-rank Spotlight merge is wired.
    dummy_eng.tp = @ptrFromInt(@alignOf(TpRuntime) * 16);
    try std.testing.expect(!dummy_eng.supportsSpotlight());
    dummy_eng.tp = null;
    dummy_eng.spotlight_head = null;

    // Exercise SpotlightCaptureCtx.onVisit hook path (disabled vs sliding vs out-of-range vs overlapping).
    const MockSpotHal = struct {
        n_launches: usize = 0,
        last_args: [4]abi.Hix2SpotlightGqaArgs = undefined,
        last_syms: [4]u64 = undefined,
        fn submitKernelEx(
            ctx_ptr: *anyopaque,
            _: hal.QueueHandle,
            kern: hal.KernelDesc,
            _: [3]u32,
            _: [3]u32,
            _: u32,
            args_bytes: []const u8,
            _: ?*hal.Signal,
            _: hal.DispatchOpts,
        ) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (self.n_launches < self.last_args.len) {
                @memcpy(std.mem.asBytes(&self.last_args[self.n_launches]), args_bytes);
                self.last_syms[self.n_launches] = kern.symbol_ptr;
            }
            self.n_launches += 1;
        }
        fn vtable() hal.DeviceHAL.VTable {
            var vt: hal.DeviceHAL.VTable = undefined;
            vt.submitKernelEx = submitKernelEx;
            return vt;
        }
    };
    var mock_hal = MockSpotHal{};
    const mock_vt = MockSpotHal.vtable();
    var hook_eng: ContinuousBatchEngine = undefined;
    hook_eng.device = .{ .ctx = &mock_hal, .vtable = &mock_vt };
    hook_eng.kv_mode = .int8_per32;
    hook_eng.tp = null;
    hook_eng.spotlight_head = null;
    hook_eng.spotlight_k = @splat(null);
    hook_eng.spotlight_k[0] = .{
        .lse_f16 = .{ .module_idx = 0, .symbol_ptr = 0xA1, .kernarg_size = 160, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
        .accum_f16 = .{ .module_idx = 0, .symbol_ptr = 0xB2, .kernarg_size = 160, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
    };
    hook_eng.m = undefined;
    hook_eng.m.num_heads = SPOTLIGHT_NUM_Q_HEADS;
    hook_eng.m.num_kv_heads = 8;
    hook_eng.m.layer_descs[PagerMod.VISIT_TABLE[5].layer_idx].q_scale_va = 0x1500;
    hook_eng.m.visit_descs[5].kv_pool_va = 0x2000;
    var fake_max_logical: [PagerMod.NUM_VISITS]usize = @splat(1);
    var fake_bt_slices: [PagerMod.NUM_VISITS]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 });
    fake_bt_slices[5] = .{ .va = 0x3000, .offset = 0, .size = 4 };
    hook_eng.m.pager = undefined;
    hook_eng.m.pager.kv = undefined;
    hook_eng.m.pager.kv.max_logical_per_layer = &fake_max_logical;
    hook_eng.m.pager.kv.block_table_slices = &fake_bt_slices;

    var cap = ContinuousBatchEngine.SpotlightCaptureCtx{
        .eng = &hook_eng,
        .ctx_start = 0,
        .ctx_len = 64,
        .query_start = 16,
        .query_end = 24,
        .inv_q_total = 0.125,
        .per_head = false,
        .lse_va = 0x4000,
        .out_scores_va = 0x5000,
    };
    const fake_q: hal.QueueHandle = .{ .dev_idx = 0, .idx = 0 };
    const hook: prefill.SpotlightHook = .{ .ctx = &cap, .onVisit = ContinuousBatchEngine.SpotlightCaptureCtx.onVisit };

    // 1) Inactive layer -> 0 launches.
    try hook.onVisit(hook.ctx, fake_q, .{ .rank = 0, .visit_idx = 5, .seq_idx = 0, .q_raw_va = 0x10000, .sinks_va = 0x20000, .q_m = 8, .q_pos_start = 16 });
    try std.testing.expectEqual(@as(usize, 0), mock_hal.n_launches);

    // 2) Active full visit, sliding visit ignored, non-overlapping chunk ignored.
    cap.layer_active[0] = true;
    cap.layer_head_w_va[0] = 0x6000;
    try hook.onVisit(hook.ctx, fake_q, .{ .rank = 0, .visit_idx = 0, .seq_idx = 0, .q_raw_va = 0x10000, .sinks_va = 0x20000, .q_m = 8, .q_pos_start = 16 });
    try hook.onVisit(hook.ctx, fake_q, .{ .rank = 0, .visit_idx = 5, .seq_idx = 0, .q_raw_va = 0x10000, .sinks_va = 0x20000, .q_m = 8, .q_pos_start = 0 });
    try std.testing.expectEqual(@as(usize, 0), mock_hal.n_launches);

    // 3) Partial overlap [12..20) vs probe [16..24): slices q_raw/sinks at q_off=4, q_m=4, q_pos_start=16.
    try hook.onVisit(hook.ctx, fake_q, .{ .rank = 0, .visit_idx = 5, .seq_idx = 0, .q_raw_va = 0x10000, .sinks_va = 0x20000, .q_m = 8, .q_pos_start = 12 });
    try std.testing.expectEqual(@as(usize, 2), mock_hal.n_launches);
    try std.testing.expectEqual(@as(u64, 0xA1), mock_hal.last_syms[0]);
    try std.testing.expectEqual(@as(u64, 0xB2), mock_hal.last_syms[1]);
    try std.testing.expectEqual(@as(u64, 0x10000 + 4 * SPOTLIGHT_NUM_Q_HEADS * cfg.head_dim * @sizeOf(u16)), mock_hal.last_args[0].q_va);
    try std.testing.expectEqual(@as(u64, 0x20000 + 4 * SPOTLIGHT_NUM_Q_HEADS * @sizeOf(f32)), mock_hal.last_args[0].sinks_va);
    try std.testing.expectEqual(@as(u32, 4), mock_hal.last_args[0].q_m);
    try std.testing.expectEqual(@as(u32, 16), mock_hal.last_args[0].q_pos_start);
    try std.testing.expectEqual(@as(u64, 0x6000), mock_hal.last_args[0].head_weights_va);
    try std.testing.expectEqual(@as(u64, 0x5000), mock_hal.last_args[0].out_scores_va);

    // 4) Sidecar per-head decision helper (matches lfm3/qwen4: no MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS cap).
    try std.testing.expect(!ContinuousBatchEngine.spotlightSidecarNeedsPerHead(true, 0, 128, 64, 4096));
    try std.testing.expect(ContinuousBatchEngine.spotlightSidecarNeedsPerHead(true, 64, 128, 64, 4096));
    try std.testing.expect(ContinuousBatchEngine.spotlightSidecarNeedsPerHead(true, 64, 128, 131_072, 262_144));
    try std.testing.expect(!ContinuousBatchEngine.spotlightSidecarNeedsPerHead(true, 64, 128, 300_000, 262_144));
    try std.testing.expect(!ContinuousBatchEngine.spotlightSidecarNeedsPerHead(false, 64, 128, 64, 4096));
    try std.testing.expect(!ContinuousBatchEngine.spotlightSidecarNeedsPerHead(true, 64, 0, 64, 4096));
}

test "engine FITQ 2.0 runtime tail initializes DSpark MTP + hot vocab + compacted lm_head without Hix2PackStream" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const Sha256 = std.crypto.hash.sha2.Sha256;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const Part = struct { st_name: []const u8, dt: []const u8, s0: usize, s1: usize, rank: u8, data: []const u8 };
    const Rec = struct { name: []const u8, json: []u8, sha: [64]u8 };
    var parts = std.ArrayList(Part).empty;
    defer parts.deinit(alloc);
    var recs = std.ArrayList(Rec).empty;
    defer {
        for (recs.items) |r| alloc.free(r.json);
        recs.deinit(alloc);
    }
    var owned = std.ArrayList([]u8).empty;
    defer {
        for (owned.items) |b| alloc.free(b);
        owned.deinit(alloc);
    }
    const keep = struct {
        fn k(a: std.mem.Allocator, list: *std.ArrayList([]u8), b: []u8) ![]u8 {
            try list.append(a, b);
            return b;
        }
    }.k;
    const addExact = struct {
        fn go(a: std.mem.Allocator, ps: *std.ArrayList(Part), rs: *std.ArrayList(Rec), ow: *std.ArrayList([]u8), name: []const u8, role: []const u8, dt: []const u8, s0: usize, s1: usize, rank: u8, raw: []const u8) !void {
            const pk = try keep(a, ow, try std.fmt.allocPrint(a, "{s}::data", .{name}));
            try ps.append(a, .{ .st_name = pk, .dt = dt, .s0 = s0, .s1 = s1, .rank = rank, .data = raw });
            var dig: [32]u8 = undefined;
            Sha256.hash(raw, &dig, .{});
            var rj: std.Io.Writer.Allocating = .init(a);
            try rj.writer.print("{{\"dtype\":\"{s}\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":", .{ dt, pk, role });
            if (rank == 1) try rj.writer.print("[{d}]", .{s0}) else try rj.writer.print("[{d},{d}]", .{ s0, s1 });
            try rj.writer.writeAll(",\"shard\":0}");
            try rs.append(a, .{ .name = name, .json = try rj.toOwnedSlice(), .sha = std.fmt.bytesToHex(dig, .lower) });
        }
    }.go;
    const addF32Val = struct {
        fn go(a: std.mem.Allocator, ps: *std.ArrayList(Part), rs: *std.ArrayList(Rec), ow: *std.ArrayList([]u8), name: []const u8, role: []const u8, s0: usize, s1: usize, rank: u8, val: f32) !void {
            const n = s0 * (if (rank >= 2) s1 else 1);
            const buf = try keep(a, ow, try a.alloc(u8, n * 4));
            for (0..n) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast(val), .little);
            try addExact(a, ps, rs, ow, name, role, "F32", s0, s1, rank, buf);
        }
    }.go;

    const H: usize = 32;
    const I: usize = 32;
    const nh: usize = 2;
    const nkv: usize = 1;
    const D: usize = 16;
    const R: usize = 4;
    const V: usize = 16;
    const q_ch = nh * D;
    const kv_ch = nkv * D;

    // lm_head plain8 [16, 32] with all weights = (132-128)*0.25 = 1.0
    {
        const sr = try keep(alloc, &owned, try alloc.alloc(u8, V * 4));
        for (0..V) |r| std.mem.writeInt(u32, sr[r * 4 ..][0..4], @bitCast(@as(f32, 0.25)), .little);
        const u8b = try keep(alloc, &owned, try alloc.alloc(u8, V * H));
        @memset(u8b, 132);
        try parts.append(alloc, .{ .st_name = "lm_head.weight::s_row", .dt = "F32", .s0 = V, .s1 = 0, .rank = 1, .data = sr });
        try parts.append(alloc, .{ .st_name = "lm_head.weight::u8", .dt = "U8", .s0 = V, .s1 = H, .rank = 2, .data = u8b });
        var h = Sha256.init(.{});
        h.update(sr);
        h.update(u8b);
        const rj = try std.fmt.allocPrint(alloc, "{{\"kind\":\"plain8\",\"layer\":-1,\"parts\":{{\"s_row\":\"lm_head.weight::s_row\",\"u8\":\"lm_head.weight::u8\"}},\"role\":\"head\",\"rot_in\":1,\"rot_out\":1,\"shape\":[{d},{d}],\"shard\":0}}", .{ V, H });
        try recs.append(alloc, .{ .name = "lm_head.weight", .json = rj, .sha = std.fmt.bytesToHex(h.finalResult(), .lower) });
    }

    // Draft vocab IDs + MTP globals
    const ids_data = [_]u32{ 2, 5, 7, 11 };
    const ids_bytes = try keep(alloc, &owned, try alloc.dupe(u8, std.mem.sliceAsBytes(&ids_data)));
    try addExact(alloc, &parts, &recs, &owned, "mtp.draft_vocab_ids", "mtp", "U32", ids_data.len, 0, 1, ids_bytes);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.hidden_out_w", "mtp", H, R, 2, 0.5);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.hidden_out_b", "mtp", H, 0, 1, 0.25);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.fuse_weight", "mtp", 4, 4, 2, 1.0);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.dflare_backbone_w", "mtp", dspark.LAYERS, H, 2, 0.1);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.dflare_markov_w", "mtp", H, 0, 1, 0.1);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.mask_embed", "mtp", H, 0, 1, 0.1);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.norm_w", "mtp", H, 0, 1, 1.0);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.w1", "mtp", V, R, 2, 0.05);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.rnn_wt", "mtp", 2 * R, 3 * R, 2, 0.05);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.rnn_wh", "mtp", 3 * R, H, 2, 0.05);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.rnn_wf", "mtp", 3 * R, H, 2, 0.05);
    try addF32Val(alloc, &parts, &recs, &owned, "mtp.rnn_bias", "mtp", 3 * R, 0, 1, 0.0);

    for (0..dspark.LAYERS) |li| {
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.input_ln_w", .{li})), "mtp", H, 0, 1, 1.0);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.post_ln_w", .{li})), "mtp", H, 0, 1, 1.0);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.qkv_w", .{li})), "mtp", q_ch + 2 * kv_ch, H, 2, 0.02);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.kvctx_w", .{li})), "mtp", 2 * kv_ch, H, 2, 0.02);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.o_w", .{li})), "mtp", H, q_ch, 2, 0.02);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.q_norm_w", .{li})), "mtp", D, 0, 1, 1.0);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.k_norm_w", .{li})), "mtp", D, 0, 1, 1.0);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.kctx_norm_w", .{li})), "mtp", D, 0, 1, 1.0);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.gate_up_w", .{li})), "mtp", 2 * I, H, 2, 0.02);
        try addF32Val(alloc, &parts, &recs, &owned, try keep(alloc, &owned, try std.fmt.allocPrint(alloc, "mtp.L{d}.down_w", .{li})), "mtp", H, I, 2, 0.02);
    }
    try addF32Val(alloc, &parts, &recs, &owned, "vis.patch_w", "vision", 4, 4, 2, 0.5);

    std.sort.pdq(Rec, recs.items, {}, struct {
        fn lt(_: void, a: Rec, b: Rec) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);

    var st_hdr: std.Io.Writer.Allocating = .init(alloc);
    defer st_hdr.deinit();
    try st_hdr.writer.writeByte('{');
    var off: u64 = 0;
    for (parts.items, 0..) |p, pi| {
        if (pi > 0) try st_hdr.writer.writeByte(',');
        try st_hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ p.st_name, p.dt });
        if (p.rank == 1) try st_hdr.writer.print("[{d}]", .{p.s0}) else try st_hdr.writer.print("[{d},{d}]", .{ p.s0, p.s1 });
        try st_hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
        off += p.data.len;
    }
    try st_hdr.writer.writeByte('}');
    while ((st_hdr.written().len % 8) != 0) try st_hdr.writer.writeByte(' ');

    const shard_name = "model.safetensors";
    const shard_path = try std.fs.path.join(alloc, &.{ dir_path, shard_name });
    defer alloc.free(shard_path);
    const sf = try std.Io.Dir.cwd().createFile(io, shard_path, .{});
    defer sf.close(io);
    var sh_hash = Sha256.init(.{});
    var hl_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hl_le, st_hdr.written().len, .little);
    try sf.writeStreamingAll(io, &hl_le);
    sh_hash.update(&hl_le);
    try sf.writeStreamingAll(io, st_hdr.written());
    sh_hash.update(st_hdr.written());
    for (parts.items) |p| {
        try sf.writeStreamingAll(io, p.data);
        sh_hash.update(p.data);
    }
    const shard_sha = std.fmt.bytesToHex(sh_hash.finalResult(), .lower);

    var ts_buf: std.Io.Writer.Allocating = .init(alloc);
    defer ts_buf.deinit();
    var t_buf: std.Io.Writer.Allocating = .init(alloc);
    defer t_buf.deinit();
    try ts_buf.writer.writeByte('{');
    try t_buf.writer.writeByte('{');
    for (recs.items, 0..) |rb, ri| {
        if (ri > 0) {
            try ts_buf.writer.writeByte(',');
            try t_buf.writer.writeByte(',');
        }
        try ts_buf.writer.print("\"{s}\":\"{s}\"", .{ rb.name, &rb.sha });
        try t_buf.writer.print("\"{s}\":{s}", .{ rb.name, rb.json });
    }
    try ts_buf.writer.writeByte('}');
    try t_buf.writer.writeByte('}');

    const zeros64 = "0000000000000000000000000000000000000000000000000000000000000000";
    var man_aw: std.Io.Writer.Allocating = .init(alloc);
    defer man_aw.deinit();
    try man_aw.writer.print(
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"lm_head.weight\",\"layers\":\"L\"}},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"model\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
        .{ 8 + st_hdr.written().len + off, 8 + st_hdr.written().len, shard_name, &shard_sha, zeros64, ts_buf.written(), zeros64, t_buf.written() },
    );
    const man_bytes = man_aw.written();
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, t_buf.written(), .{});
    defer parsed.deinit();
    var wh = Sha256.init(.{});
    wh.update("{\"tensor_sha256\":");
    wh.update(ts_buf.written());
    wh.update(",\"tensors\":{");
    for (recs.items, 0..) |rb, ri| {
        if (ri > 0) wh.update(",");
        const kh = try std.fmt.allocPrint(alloc, "\"{s}\":{{", .{rb.name});
        defer alloc.free(kh);
        wh.update(kh);
        const obj = parsed.value.object.get(rb.name).?.object;
        var okeys = std.ArrayList([]const u8).empty;
        defer okeys.deinit(alloc);
        var it = obj.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "parts") or std.mem.eql(u8, e.key_ptr.*, "shard")) continue;
            try okeys.append(alloc, e.key_ptr.*);
        }
        std.sort.pdq([]const u8, okeys.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        for (okeys.items, 0..) |k, ki| {
            if (ki > 0) wh.update(",");
            const vj = try std.json.Stringify.valueAlloc(alloc, obj.get(k).?, .{ .whitespace = .minified });
            defer alloc.free(vj);
            const kvs = try std.fmt.allocPrint(alloc, "\"{s}\":{s}", .{ k, vj });
            defer alloc.free(kvs);
            wh.update(kvs);
        }
        wh.update("}");
    }
    wh.update("}}");
    const w_hex = std.fmt.bytesToHex(wh.finalResult(), .lower);
    const w_idx = std.mem.indexOf(u8, man_bytes, "\"weights_sha256\":\"").? + "\"weights_sha256\":\"".len;
    @memcpy(man_bytes[w_idx..][0..64], &w_hex);
    var sig_h = Sha256.init(.{});
    sig_h.update(man_bytes);
    const sig_hex = std.fmt.bytesToHex(sig_h.finalResult(), .lower);
    const s_idx = std.mem.indexOf(u8, man_bytes, "\"signature\":\"").? + "\"signature\":\"".len;
    @memcpy(man_bytes[s_idx..][0..64], &sig_hex);

    const cfg_json =
        \\{"model_type":"inkling2_loop","quantization_config":{"quant_method":"fitq","manifest":"fitq_manifest.json","tile_order":"input_major","version":"2.0"},"text_config":{"hidden_size":2304,"num_hidden_layers":24,"n_routed_experts":128,"intermediate_size":1152,"vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "fitq_manifest.json", .data = man_bytes });

    // Confirm sizing flags detect both vision and DSpark MTP without Hix2PackStream.
    const sz = try fitq2_loader.readPackSizing(alloc, io, dir_path, 1);
    try std.testing.expect(sz.has_vision);
    try std.testing.expect(sz.has_dspark);

    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(alloc, io, dir_path, .inkling2_loop, true);
    defer opened.c.close();
    const src = fitq2_loader.Fitq2Source{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };

    // "full" disables hot-vocab remap cleanly; null loads embedded mtp.draft_vocab_ids.
    try std.testing.expect((try ContinuousBatchEngine.resolveDraftVocabIdsFromFitq2Path(alloc, io, &src, "full", V)) == null);
    const hot_ids = (try ContinuousBatchEngine.resolveDraftVocabIdsFromFitq2Path(alloc, io, &src, null, V)) orelse return error.TestUnexpectedResult;
    defer alloc.free(hot_ids);
    try std.testing.expectEqualSlices(u32, &ids_data, hot_ids);

    const TailMockHal = struct {
        allocator: std.mem.Allocator,
        allocs: std.ArrayList([]align(4096) u8) = .empty,
        fn deinitAll(s: *@This()) void {
            for (s.allocs.items) |b| s.allocator.free(b);
            s.allocs.deinit(s.allocator);
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const b = s.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
            @memset(b, 0);
            s.allocs.append(s.allocator, b) catch return error.OutOfMemory;
            return .{ .va = @intFromPtr(b.ptr), .size = b.len, .dev_idx = dev, .kind = kind, .handle = 1, .host_ptr = b.ptr };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            unreachable;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            unreachable;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            unreachable;
        }
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            unreachable;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn copyH2D(_: *anyopaque, dst: hal.GpuBuf, doff: usize, data: []const u8) hal.Error!void {
            @memcpy(dst.host_ptr.?[doff..][0..data.len], data);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, src_b: hal.GpuBuf, soff: usize) hal.Error!void {
            @memcpy(dst, src_b.host_ptr.?[soff..][0..dst.len]);
        }
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            unreachable;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 0;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 0x1030;
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
            unreachable;
        }
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            unreachable;
        }
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        const vtable: hal.DeviceHAL.VTable = .{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeerAccess,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraphCapture,
            .endGraphCapture = endGraphCapture,
            .replayGraph = replayGraph,
        };
    };

    var mock = TailMockHal{ .allocator = alloc };
    defer mock.deinitAll();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TailMockHal.vtable };
    var dm = try ContinuousBatchEngine.initDsparkFromFitq2(
        alloc,
        dev,
        .host_pinned,
        &src,
        .{
            .hidden_size = H,
            .intermediate_size = I,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .markov_rank = R,
            .vocab_rows = V,
            .max_seq_len = 64,
            .max_reqs = 2,
        },
        0x1000,
        0x2000,
        0, // force compacted lm_head upload from plain8 FITQ 2.0
        hot_ids,
    );
    defer dm.deinit();

    try std.testing.expect(dm.lm_head_compacted);
    try std.testing.expectEqual(@as(u32, ids_data.len), dm.hot_vocab_len);
    try std.testing.expect(dm.hot_ids_va != 0 and dm.fold_w_va != 0 and dm.fold_b_va != 0);
    for (0..dspark.LAYERS) |li| {
        try std.testing.expect(dm.layer_vas[li].qkv_w_va != 0);
        try std.testing.expect(dm.layer_vas[li].down_w_va != 0);
    }
    // Check folded numerical values: H=32 * lm(1.0) * how(0.5) = 16.0, H=32 * lm(1.0) * hob(0.25) = 8.0
    var fw_out: [ids_data.len * R]u16 = undefined;
    var fb_out: [ids_data.len]f32 = undefined;
    try dm.arena.copyOut(dev, std.mem.sliceAsBytes(&fw_out), dm.hot_fold_w_s.?);
    try dm.arena.copyOut(dev, std.mem.sliceAsBytes(&fb_out), dm.hot_fold_b_s.?);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), @as(f32, @floatCast(@as(f16, @bitCast(fw_out[0])))), 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), fb_out[0], 0.01);
}

test "canUseSoloMegakernel bypasses HI2-v7 on both solo and TP paths" {
    try std.testing.expect(canUseSoloMegakernel(false, 1, true, true, .hi2blob1_legacy, .hi2blob1_legacy, true));
    try std.testing.expect(!canUseSoloMegakernel(false, 1, true, true, .hi2blob1_legacy, .hi2blob7_v7, true));
    try std.testing.expect(!canUseSoloMegakernel(false, 1, true, true, .fitq2_dir, .hi2blob1_legacy, true));
    try std.testing.expect(!canUseSoloMegakernel(false, 2, true, true, .hi2blob1_legacy, .hi2blob1_legacy, true));
    try std.testing.expect(!canUseSoloMegakernel(true, 1, true, true, .hi2blob1_legacy, .hi2blob1_legacy, true));
}
