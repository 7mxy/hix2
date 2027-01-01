const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const hi2 = @import("../../loader/hi2_repack.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const test_utils = @import("test_utils.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const hi2_v7_pack = @import("hi2_v7_pack.zig");
const inkling2_expert_pager = @import("expert_pager.zig");
const mega_diag = @import("../mega_diag.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const fitq2_loader = @import("fitq2_loader.zig");
const model_config = @import("../../loader/model_config.zig");
const tp_policy = @import("../../sched/tp_policy.zig");
pub const sharding = @import("sharding.zig");

pub fn dedupU32ModInto(raw_ids: []const u32, mod_val: u32, out_uniq: []u32) usize {
    var n: usize = 0;
    for (raw_ids) |rid| {
        const id: u32 = rid % mod_val;
        var seen = false;
        for (out_uniq[0..n]) |u| {
            if (u == id) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            out_uniq[n] = id;
            n += 1;
        }
    }
    return n;
}

pub const SEED_BASE: u64 = 0x5048_3200_0000_0000;
pub const VOCAB_SIZE: usize = 4096;
pub const EXPERT_MOD: usize = 16;
pub const NUM_STEPS: usize = 4;
pub const INIT_TOKEN_ID: u32 = 42;
pub const SOFTCAP: f32 = 30.0;
pub const NUM_TAPS: usize = 4;

comptime {
    if (@sizeOf(abi.Hix2KvPrepPagedArgs) != 120) @compileError("Hix2KvPrepPagedArgs size mismatch");
    if (@sizeOf(abi.Hix2RelAttnSplitArgs) != 144) @compileError("Hix2RelAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2RelAttnReduceArgs) != 64) @compileError("Hix2RelAttnReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2MegaLaunchArgs) != 8) @compileError("Hix2MegaLaunchArgs size mismatch");
    if (@alignOf(abi.Hix2LayerDesc) != 8) @compileError("Hix2LayerDesc align mismatch");
    if (@alignOf(abi.Hix2VisitDesc) != 8) @compileError("Hix2VisitDesc align mismatch");
    if (@alignOf(abi.Hix2StepPacket) != 8) @compileError("Hix2StepPacket align mismatch");
    if (@alignOf(abi.Hix2MegaState) != 8) @compileError("Hix2MegaState align mismatch");
}

pub const Phase2Kernels = struct {
    // Phase 2 new kernels
    kv_prep_paged: hal.KernelDesc,
    rel_attn_split: hal.KernelDesc,
    rel_attn_reduce: hal.KernelDesc,
    decode_megakernel: hal.KernelDesc,
    // Standalone Phase 1B kernels for Test C sequential AQL baseline
    fwht_scale: hal.KernelDesc,
    hi2_gemv: hal.KernelDesc,
    rms_norm: hal.KernelDesc,
    attn_res: hal.KernelDesc,
    msg_gate_down: hal.KernelDesc,
    msg_gate_mix: hal.KernelDesc,
    sconv: hal.KernelDesc,
    dense_gemv: hal.KernelDesc,
    router: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
};

pub const nowNs = util.common.nowNs;

pub const compareBf16 = util.common.compareBf16;

pub fn computeSplitKv(seq_pos: u32, window: u32) u32 {
    const lo_tok: u32 = if (window > 0 and seq_pos >= window) (seq_pos - window + 1) else 0;
    const span: u32 = if (seq_pos >= lo_tok) (seq_pos - lo_tok + 1) else 1;
    var sh: u5 = 4;
    while (sh < 14 and span > (@as(u32, 64) << sh)) : (sh += 1) {}
    return @as(u32, 1) << sh;
}

pub const cosineSimilarityF32 = util.common.cosineSimilarityF32;

const LayerWeightsHost = struct {
    allocator: std.mem.Allocator,
    is_sliding: bool,
    is_boundary: bool,
    is_loop: bool,
    attn_ar_q: []f32,
    mlp_ar_q: []f32,
    attn_norm_w: []f32,
    post_attn_norm_w: []f32,
    qkv_msg_wd: ?[]u16 = null,
    qkv_msg_wf: ?[]f32 = null,
    qkv_msg_wg: ?[]f32 = null,
    mlp_msg_wd: ?[]u16 = null,
    mlp_msg_wf: ?[]f32 = null,
    mlp_msg_wg: ?[]f32 = null,
    w_q: []u16,
    w_k: []u16,
    w_v: []u16,
    w_gate: []u16,
    w_rel: []u16,
    w_sink: []u16,
    w_o: []u16,
    w_dyn_k: ?[]u16 = null,
    w_dyn_v: ?[]u16 = null,
    q_scale: []f32,
    rel_scale: []f32,
    rel_proj_t: []u16,
    k_conv_w: []f32,
    v_conv_w: []f32,
    post_attn_conv_w: []f32,
    post_mlp_conv_w: []f32,
    w_router: []f32,
    router_bias: []f32,

    fn deinit(self: *LayerWeightsHost) void {
        const a = self.allocator;
        a.free(self.router_bias);
        a.free(self.w_router);
        a.free(self.post_mlp_conv_w);
        a.free(self.post_attn_conv_w);
        a.free(self.v_conv_w);
        a.free(self.k_conv_w);
        a.free(self.rel_proj_t);
        a.free(self.rel_scale);
        a.free(self.q_scale);
        if (self.w_dyn_v) |p| a.free(p);
        if (self.w_dyn_k) |p| a.free(p);
        a.free(self.w_o);
        a.free(self.w_sink);
        a.free(self.w_rel);
        a.free(self.w_gate);
        a.free(self.w_v);
        a.free(self.w_k);
        a.free(self.w_q);
        if (self.mlp_msg_wg) |p| a.free(p);
        if (self.mlp_msg_wf) |p| a.free(p);
        if (self.mlp_msg_wd) |p| a.free(p);
        if (self.qkv_msg_wg) |p| a.free(p);
        if (self.qkv_msg_wf) |p| a.free(p);
        if (self.qkv_msg_wd) |p| a.free(p);
        a.free(self.post_attn_norm_w);
        a.free(self.attn_norm_w);
        a.free(self.mlp_ar_q);
        a.free(self.attn_ar_q);
    }
};

const PackedExpertSlices = struct {
    rep_w13: hi2.RepackedSlice,
    rep_w2: hi2.RepackedSlice,
    desc_w13: abi.Hix2Hi2ExpertDesc,
    desc_w2: abi.Hix2Hi2ExpertDesc,
};

const LayerDeviceAddrs = struct {
    attn_ar_q_va: u64,
    mlp_ar_q_va: u64,
    qkv_msg_wd_va: u64,
    qkv_msg_wf_va: u64,
    qkv_msg_wg_va: u64,
    mlp_msg_wd_va: u64,
    mlp_msg_wf_va: u64,
    mlp_msg_wg_va: u64,
    attn_norm_w_va: u64,
    post_attn_norm_w_va: u64,
    w_q_va: u64,
    w_k_va: u64,
    w_v_va: u64,
    w_gate_va: u64,
    w_rel_va: u64,
    w_sink_va: u64,
    w_o_va: u64,
    w_dyn_k_va: u64,
    w_dyn_v_va: u64,
    q_scale_va: u64,
    rel_scale_va: u64,
    rel_proj_t_va: u64,
    k_conv_w_va: u64,
    v_conv_w_va: u64,
    post_attn_conv_w_va: u64,
    post_mlp_conv_w_va: u64,
    w_router_va: u64,
    router_bias_va: u64,
};

const DenseSymI8Vas = struct {
    w_va: u64,
    scale_va: u64,
};

fn uploadDenseSymI8Typed(
    comptime T: type,
    allocator: std.mem.Allocator,
    arena: *ArenaMod.VramArena,
    device: hal.DeviceHAL,
    w_in: []const T,
    rows: usize,
    cols: usize,
) !DenseSymI8Vas {
    const w_i8 = try allocator.alloc(u8, rows * cols);
    defer allocator.free(w_i8);
    const scales = try allocator.alloc(f32, rows);
    defer allocator.free(scales);

    for (0..rows) |r| {
        const row_in = w_in[r * cols ..][0..cols];
        var max_abs: f32 = 0.0;
        for (row_in) |elem| {
            const v: f32 = if (T == u16) @floatCast(@as(f16, @bitCast(elem))) else elem;
            max_abs = @max(max_abs, @abs(v));
        }
        const scale = @max(max_abs / 127.0, 1.0e-12);
        const inv = 1.0 / scale;
        scales[r] = scale;
        const row_out = w_i8[r * cols ..][0..cols];
        for (row_in, 0..) |elem, c| {
            const v: f32 = if (T == u16) @floatCast(@as(f16, @bitCast(elem))) else elem;
            const q = std.math.clamp(@as(i32, @intFromFloat(@round(v * inv))), -127, 127);
            row_out[c] = @intCast(q + 128);
        }
    }
    return .{
        .w_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(w_i8), 64)).va,
        .scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(scales), 64)).va,
    };
}

fn uploadDenseSymI8(
    allocator: std.mem.Allocator,
    arena: *ArenaMod.VramArena,
    device: hal.DeviceHAL,
    w_f16: []const u16,
    rows: usize,
    cols: usize,
) !DenseSymI8Vas {
    return uploadDenseSymI8Typed(u16, allocator, arena, device, w_f16, rows, cols);
}

fn uploadDenseF32SymI8(
    allocator: std.mem.Allocator,
    arena: *ArenaMod.VramArena,
    device: hal.DeviceHAL,
    w_f32: []const f32,
    rows: usize,
    cols: usize,
) !DenseSymI8Vas {
    return uploadDenseSymI8Typed(f32, allocator, arena, device, w_f32, rows, cols);
}

fn padF16RowsAlloc(
    allocator: std.mem.Allocator,
    src_f16: []const u16,
    src_rows: usize,
    dst_rows: usize,
    cols: usize,
) ![]u16 {
    const out = try allocator.alloc(u16, dst_rows * cols);
    @memset(out, 0);
    const cp_rows = @min(src_rows, dst_rows);
    @memcpy(out[0 .. cp_rows * cols], src_f16[0 .. cp_rows * cols]);
    return out;
}

fn sliceColMajorRowsF16(
    allocator: std.mem.Allocator,
    src_f16: []const u16,
    rows: usize,
    src_cols: usize,
    col_lo: usize,
    dst_cols: usize,
) ![]u16 {
    const out = try allocator.alloc(u16, rows * dst_cols);
    for (0..rows) |r| {
        @memcpy(out[r * dst_cols ..][0..dst_cols], src_f16[r * src_cols + col_lo ..][0..dst_cols]);
    }
    return out;
}

fn sliceHeadConvF32Alloc(
    allocator: std.mem.Allocator,
    src_f32: []const f32,
    kv_ch: usize,
    kv_ch_lo: usize,
    kv_ch_loc: usize,
    is_sliding: bool,
) ![]f32 {
    const out = try allocator.alloc(f32, 4 * kv_ch_loc);
    if (is_sliding) {
        // [kv_ch, 4]
        @memcpy(out, src_f32[kv_ch_lo * 4 ..][0 .. kv_ch_loc * 4]);
    } else {
        // [4, kv_ch]
        for (0..4) |t| {
            @memcpy(out[t * kv_ch_loc ..][0..kv_ch_loc], src_f32[t * kv_ch + kv_ch_lo ..][0..kv_ch_loc]);
        }
    }
    return out;
}

pub fn resolveMegaCtas(simd_count: u32) u32 {
    return hal.resolveMegaCtas(simd_count, abi.HIX2_MEGA_CTAS, abi.HIX2_MEGA_MAX_CTAS);
}

pub const MegaModel = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: ArenaMod.VramArena,
    pager: PagerMod.KvConvPager,
    pkt_buf: hal.GpuBuf,
    out_logits_host_buf: hal.GpuBuf,
    taps_bf16_host_buf: hal.GpuBuf,

    embed_table: []u16,
    embed_norm_w: []f32,
    final_ar_q: []f32,
    final_norm_w: []f32,
    lm_head_w: []u16,
    experts: [EXPERT_MOD]test_utils.ExpertRaw,
    packed_experts: [EXPERT_MOD]PackedExpertSlices,
    msg_queries: [cfg.loop_end - cfg.loop_start][]f32,
    layers: [cfg.num_hidden_layers]LayerWeightsHost,

    // Device state slices
    layers_va: u64,
    visits_va: u64,
    visits_slice: ArenaMod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    experts_w13_va: u64,
    experts_w2_va: u64,
    embed_norm_w_va: u64 = 0,
    is_real_weights: bool = false,
    has_host_weights: bool = true,
    has_split_w13: bool = false,
    source_format: fitq2_loader.Inkling2SourceFormat = .hi2blob1_legacy,
    fitq2_k: ?fitq_loader_common.Fitq2Kernels = null,
    fitq2_globals: ?fitq2_loader.Inkling2Fitq2GlobalWeights = null,
    fitq2_layers: ?[]fitq2_loader.Inkling2Fitq2LayerWeights = null,
    fitq2_expert_meta: ?[]fitq2_loader.LayerExpertMeta = null,
    fitq2_pager: ?fitq2_loader.Inkling2Fitq2Pager = null,
    fitq2_sign_cache: ?fitq2_loader.SignCache = null,
    expert_format: hi2_v7_pack.Inkling2ExpertFormat = .hi2blob1_legacy,
    hi2_v7_k: ?hi2_v7_loader.Hi2V7Kernels = null,
    hi2_v7_zero_u32_k: ?hal.KernelDesc = null,
    hi2_v7_w13: [cfg.num_hidden_layers][]hi2_v7_loader.Hi2V7Mat = @splat(&.{}),
    hi2_v7_w2: [cfg.num_hidden_layers][]hi2_v7_loader.Hi2V7Mat = @splat(&.{}),
    hi2_v7_w13_tbl_va: [cfg.num_hidden_layers]u64 = @splat(0),
    hi2_v7_w2_tbl_va: [cfg.num_hidden_layers]u64 = @splat(0),
    hi2_v7_x_i8_va: u64 = 0,
    hi2_v7_x_sc_va: u64 = 0,
    hi2_v7_x_clean_va: u64 = 0,
    hi2_v7_f32_scratch_va: u64 = 0,
    hi2_v7_f32_scratch_bytes: usize = 0,
    v7_moe_ep: bool = false,
    moe_prefill_fp16: bool = false,
    vocab_size: u32 = VOCAB_SIZE,
    padded_vocab_size: u32 = VOCAB_SIZE,
    expert_mod: u32 = EXPERT_MOD,
    dev_idx: u32 = 0,
    mega_ctas: u32 = abi.HIX2_MEGA_CTAS,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    num_heads: u32 = cfg.num_attention_heads,
    num_kv_heads: u32 = cfg.num_key_value_heads,
    inter_local: u32 = cfg.intermediate_size,
    inter_moe: u32 = cfg.intermediate_size,
    tp_col_off: u32 = 0,
    tp_act_off: u32 = 0,
    tp_k_pad: u32 = cfg.intermediate_size,
    vocab_start: u32 = 0,
    vocab_local: u32 = VOCAB_SIZE,
    max_tiles_dec_w1: u32 = 38,
    max_tiles_dec_w2: u32 = 20,
    max_tiles_a8_w1: u32 = 6,
    max_tiles_a8_w2: u32 = 4,
    worker_q: ?hal.QueueHandle = null,
    worker_sig: ?*hal.Signal = null,
    worker_active: bool = false,
    worker_next_seq: u64 = 1,
    worker_bound_seq: usize = 0,
    state_slice: ArenaMod.VramSlice,
    barrier_ctr_slice: ArenaMod.VramSlice,
    barrier_gen_slice: ArenaMod.VramSlice,
    out_logits_slice: ArenaMod.VramSlice,
    taps_bf16_slice: ArenaMod.VramSlice,
    layer_vas: [cfg.num_hidden_layers]LayerDeviceAddrs,
    embed_table_va: u64,
    final_ar_q_va: u64,
    final_norm_w_va: u64,
    lm_head_w_va: u64,
    msg_query_vas: [cfg.loop_end - cfg.loop_start]u64,
    state_struct: abi.Hix2MegaState,
    visit_descs: [PagerMod.NUM_VISITS]abi.Hix2VisitDesc,
    layer_descs: [cfg.num_hidden_layers]abi.Hix2LayerDesc,
    q_copy: ?hal.QueueHandle = null,
    expert_pager: ?inkling2_expert_pager.Inkling2ExpertPager = null,
    moe_lookahead: bool = true,
    host_rids: []u32 = &.{},
    host_wave_rids: []u32 = &.{},
    host_pred_rids: []u32 = &.{},
    host_pred_uniq: []u32 = &.{},
    host_uniq_eids: []u32 = &.{},
    host_embed: bool = false,
    host_embed_buf: ?hal.GpuBuf = null,

    pub fn ensureWaveRids(self: *MegaModel, rids_len: usize) ![]u32 {
        if (rids_len > self.host_wave_rids.len) {
            self.host_wave_rids = try self.allocator.realloc(self.host_wave_rids, rids_len);
        }
        return self.host_wave_rids[0..rids_len];
    }

    pub fn hasExpertPager(self: *const MegaModel) bool {
        return self.expert_pager != null or self.fitq2_pager != null;
    }

    pub fn layerVramSlots(self: *const MegaModel, layer_idx: usize) usize {
        if (self.expert_pager) |*ep| return ep.layerVramSlots(layer_idx);
        return self.fitq2_pager.?.layerVramSlots(layer_idx);
    }

    pub fn isExpertResidentInVram(self: *const MegaModel, layer_idx: usize, eid: u32) bool {
        if (self.expert_pager) |*ep| return ep.isExpertResidentInVram(layer_idx, eid);
        return self.fitq2_pager.?.isExpertResidentInVram(layer_idx, eid);
    }

    pub fn unpinLayer(self: *MegaModel, layer_idx: usize) void {
        if (self.expert_pager) |*ep| {
            ep.unpinLayer(layer_idx);
        } else if (self.fitq2_pager) |*fp| {
            fp.unpinLayer(layer_idx);
        }
    }

    pub fn unpinAllLayers(self: *MegaModel) void {
        if (self.expert_pager) |*ep| {
            ep.unpinAllLayers();
        } else if (self.fitq2_pager) |*fp| {
            fp.unpinAllLayers();
        }
    }

    pub fn prepareLayerExperts(self: *MegaModel, layer_idx: usize, expert_ids: []const u32, q_compute: ?hal.QueueHandle) !void {
        if (self.expert_pager) |*ep| return ep.prepareLayerExperts(layer_idx, expert_ids, q_compute);
        return self.fitq2_pager.?.prepareLayerExperts(layer_idx, expert_ids, q_compute);
    }

    pub fn prepareLayerExpertsEx(self: *MegaModel, layer_idx: usize, expert_ids: []const u32, q_compute: ?hal.QueueHandle, is_scan: bool) !void {
        if (self.expert_pager) |*ep| return ep.prepareLayerExpertsEx(layer_idx, expert_ids, q_compute, is_scan);
        return self.fitq2_pager.?.prepareLayerExpertsEx(layer_idx, expert_ids, q_compute, is_scan);
    }

    pub fn beginPrepareLayerExpertsEx(self: *MegaModel, layer_idx: usize, expert_ids: []const u32, is_scan: bool) !expert_pager.PrepareHandle {
        if (self.expert_pager) |*ep| return ep.beginPrepareLayerExpertsEx(layer_idx, expert_ids, is_scan);
        return self.fitq2_pager.?.beginPrepareLayerExpertsEx(layer_idx, expert_ids, is_scan);
    }

    pub fn finishPrepareLayerExperts(self: *MegaModel, handle: expert_pager.PrepareHandle, q_compute: ?hal.QueueHandle) !void {
        if (self.expert_pager) |*ep| return ep.finishPrepareLayerExperts(handle, q_compute);
        return self.fitq2_pager.?.finishPrepareLayerExperts(handle, q_compute);
    }

    pub fn prefetchLayerExperts(self: *MegaModel, layer_idx: usize, expert_ids: []const u32) !void {
        if (self.expert_pager) |*ep| return ep.prefetchLayerExperts(layer_idx, expert_ids);
        return self.fitq2_pager.?.prefetchLayerExperts(layer_idx, expert_ids);
    }

    pub fn minLayerVramSlots(models: []const *MegaModel, layer_idx: usize) usize {
        var cap = models[0].layerVramSlots(layer_idx);
        for (models[1..]) |m| {
            cap = @min(cap, m.layerVramSlots(layer_idx));
        }
        return cap;
    }

    fn initExpertPagerHostScratch(self: *MegaModel, n_exp: usize) !void {
        const max_rids: usize = 2048 * @as(usize, cfg.num_experts_per_tok);
        self.host_rids = try self.allocator.alloc(u32, max_rids);
        errdefer {
            self.allocator.free(self.host_rids);
            self.host_rids = &.{};
        }
        self.host_wave_rids = try self.allocator.alloc(u32, max_rids);
        errdefer {
            self.allocator.free(self.host_wave_rids);
            self.host_wave_rids = &.{};
        }
        self.host_pred_rids = try self.allocator.alloc(u32, cfg.num_experts_per_tok);
        errdefer {
            self.allocator.free(self.host_pred_rids);
            self.host_pred_rids = &.{};
        }
        self.host_pred_uniq = try self.allocator.alloc(u32, cfg.num_experts_per_tok);
        errdefer {
            self.allocator.free(self.host_pred_uniq);
            self.host_pred_uniq = &.{};
        }
        self.host_uniq_eids = try self.allocator.alloc(u32, n_exp);
    }

    pub fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, kind: hal.MemKind, kv_mode: PagerMod.KvCacheMode, blocks_per_visit: usize, max_seq_len: usize) !MegaModel {
        return initMultiSeq(allocator, device, kind, kv_mode, 1, blocks_per_visit, max_seq_len);
    }

    pub fn initMultiSeq(allocator: std.mem.Allocator, device: hal.DeviceHAL, kind: hal.MemKind, kv_mode: PagerMod.KvCacheMode, num_seqs: usize, blocks_per_visit: usize, max_seq_len: usize) !MegaModel {
        return initShardedEx(allocator, device, 0, kind, kv_mode, num_seqs, blocks_per_visit, max_seq_len, 1, 0, 0, false);
    }

    pub fn initMultiSeqWithOffload(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
    ) !MegaModel {
        return initShardedWithOffload(allocator, device, 0, kind, kv_mode, num_seqs, blocks_per_visit, max_seq_len, 1, 0, 0, moe_prefill_fp16, moe_offload, moe_lookahead);
    }

    pub fn initSharded(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
    ) !MegaModel {
        return initShardedEx(allocator, device, dev_idx, kind, kv_mode, num_seqs, blocks_per_visit, max_seq_len, tp_world, tp_rank, p2p_state_va, false);
    }

    pub fn initShardedEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
    ) !MegaModel {
        return initShardedWithOffload(allocator, device, dev_idx, kind, kv_mode, num_seqs, blocks_per_visit, max_seq_len, tp_world, tp_rank, p2p_state_va, moe_prefill_fp16, null, true);
    }

    pub fn initShardedWithOffload(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
    ) !MegaModel {
        const H = cfg.hidden_size;
        const nh_glob = cfg.num_attention_heads;
        const nkv_glob = cfg.num_key_value_heads;
        const inter_glob = cfg.intermediate_size;
        const sh_plan = sharding.Inkling2ShardingPlan.initForKernelAbi(
            nh_glob,
            nkv_glob,
            inter_glob,
            @as(u32, VOCAB_SIZE),
            tp_world,
            tp_rank,
        ) catch return error.InvalidTpGeometry;
        const nh = sh_plan.numHeadsLocal();
        const nkv = sh_plan.numKvHeadsLocal();
        const inter = sh_plan.interLocal();
        const D = cfg.head_dim;
        const q_ch_glob = nh_glob * D;
        const kv_ch_glob = nkv_glob * D;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const nh_sink_pad: usize = (nh + 3) & ~@as(usize, 3);
        const max_splits: u32 = 256;

        const tp_p = sh_plan.inter_tp;
        const vocab_start: u32 = sh_plan.vocabStart();
        const vocab_local: u32 = sh_plan.vocabLocal();

        const kv_block_bytes: usize = PagerMod.bytesPerBlock(kv_mode, nkv, D, PagerMod.BLOCK_SIZE);
        const full_kv_bytes: usize = 8 * blocks_per_visit * kv_block_bytes;
        const swa_kv_bytes: usize = 40 * @min(blocks_per_visit, num_seqs * 64) * kv_block_bytes;
        var rkv_side_bytes: usize = 0;
        if (PagerMod.isHi2Kv(kv_mode)) {
            for (PagerMod.VISIT_TABLE) |e| {
                rkv_side_bytes += num_seqs * nkv * PagerMod.rkvSideSlotBytesPerKvHead(e.window, D) + 256;
            }
        }
        const base_overhead_bytes: usize = if (tp_world == 1)
            4 * 1024 * 1024 * 1024
        else
            (@as(usize, 4) * 1024 * 1024 * 1024) / tp_world + 1024 * 1024 * 1024;
        const arena_bytes: usize = if (num_seqs == 1 and max_seq_len <= 4096)
            base_overhead_bytes + rkv_side_bytes
        else
            base_overhead_bytes + full_kv_bytes + swa_kv_bytes + rkv_side_bytes + 512 * 1024 * 1024;
        var arena = try ArenaMod.VramArena.init(device, dev_idx, arena_bytes, kind);
        errdefer arena.deinit(device);

        var pager = try PagerMod.KvConvPager.initWithHeads(allocator, device, &arena, kv_mode, num_seqs, blocks_per_visit, max_seq_len, nkv);
        errdefer pager.deinit();

        const pkt_buf = try device.allocMem(dev_idx, @max(@sizeOf(abi.Hix2StepPacket), 4096), .host_pinned);
        errdefer device.freeMem(pkt_buf);
        @memset(pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);

        const out_logits_host_buf = try device.allocMem(dev_idx, @as(usize, vocab_local) * @sizeOf(f32), .host_pinned);
        errdefer device.freeMem(out_logits_host_buf);
        @memset(out_logits_host_buf.host_ptr.?[0 .. @as(usize, vocab_local) * @sizeOf(f32)], 0);

        const taps_bf16_host_buf = try device.allocMem(dev_idx, NUM_TAPS * H * @sizeOf(u16), .host_pinned);
        errdefer device.freeMem(taps_bf16_host_buf);
        @memset(taps_bf16_host_buf.host_ptr.?[0 .. NUM_TAPS * H * @sizeOf(u16)], 0);

        var self = MegaModel{
            .allocator = allocator,
            .device = device,
            .arena = arena,
            .pager = pager,
            .pkt_buf = pkt_buf,
            .out_logits_host_buf = out_logits_host_buf,
            .taps_bf16_host_buf = taps_bf16_host_buf,
            .embed_table = try allocator.alloc(u16, VOCAB_SIZE * H),
            .embed_norm_w = try allocator.alloc(f32, H),
            .final_ar_q = try allocator.alloc(f32, H),
            .final_norm_w = try allocator.alloc(f32, H),
            .lm_head_w = try allocator.alloc(u16, @as(usize, vocab_local) * H),
            .experts = undefined,
            .packed_experts = undefined,
            .msg_queries = undefined,
            .layers = undefined,
            .layers_va = 0,
            .visits_va = 0,
            .experts_w13_va = 0,
            .experts_w2_va = 0,
            .has_split_w13 = (tp_world > 1),
            .moe_prefill_fp16 = moe_prefill_fp16,
            .dev_idx = dev_idx,
            .mega_ctas = resolveMegaCtas(device.simdCount(dev_idx)),
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .inter_local = inter,
            .inter_moe = inter,
            .tp_col_off = tp_p.col_off,
            .tp_act_off = tp_p.act_offset,
            .tp_k_pad = tp_p.k_pad,
            .vocab_start = vocab_start,
            .vocab_local = vocab_local,
            .max_tiles_dec_w1 = if (tp_world > 1) 1 else 38,
            .max_tiles_dec_w2 = if (tp_world > 1) 1 else 20,
            .max_tiles_a8_w1 = if (tp_world > 1) 1 else 6,
            .max_tiles_a8_w2 = if (tp_world > 1) 1 else 4,
            .state_slice = undefined,
            .barrier_ctr_slice = undefined,
            .barrier_gen_slice = undefined,
            .out_logits_slice = undefined,
            .taps_bf16_slice = undefined,
            .layer_vas = undefined,
            .embed_table_va = 0,
            .final_ar_q_va = 0,
            .final_norm_w_va = 0,
            .lm_head_w_va = 0,
            .msg_query_vas = undefined,
            .state_struct = undefined,
            .visit_descs = undefined,
            .layer_descs = undefined,
        };

        for (self.embed_table, 0..) |*v, i| v.* = test_utils.detF16Bits(SEED_BASE +% 1, i, 1.0 / 128.0);
        for (self.embed_norm_w, 0..) |*v, i| v.* = 1.0 + test_utils.detF32(SEED_BASE +% 2, i, 1.0 / 512.0);
        for (self.final_ar_q, 0..) |*v, i| v.* = test_utils.detF32(SEED_BASE +% 3, i, 1.0 / 256.0);
        for (self.final_norm_w, 0..) |*v, i| v.* = 1.0 + test_utils.detF32(SEED_BASE +% 4, i, 1.0 / 512.0);
        const lm_base_elem: usize = @as(usize, vocab_start) * H;
        for (self.lm_head_w, 0..) |*v, i| v.* = test_utils.detF16Bits(SEED_BASE +% 5, lm_base_elem + i, 1.0 / 256.0);

        const emb_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(self.embed_table), 64);
        const enw_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(self.embed_norm_w), 64);
        const farq_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(self.final_ar_q), 64);
        const fnw_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(self.final_norm_w), 64);
        const lmh_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(self.lm_head_w), 64);
        self.embed_table_va = emb_s.va;
        self.embed_norm_w_va = enw_s.va;
        self.final_ar_q_va = farq_s.va;
        self.final_norm_w_va = fnw_s.va;
        self.lm_head_w_va = lmh_s.va;

        var offload_w1_shared: []align(64) u8 = &.{};
        defer if (offload_w1_shared.len > 0) allocator.free(offload_w1_shared);
        var offload_w3_shared: []align(64) u8 = &.{};
        defer if (offload_w3_shared.len > 0) allocator.free(offload_w3_shared);
        var offload_w2_shared: []align(64) u8 = &.{};
        defer if (offload_w2_shared.len > 0) allocator.free(offload_w2_shared);

        var desc_w13_arr: [EXPERT_MOD]abi.Hix2Hi2ExpertDesc = undefined;
        var desc_w3_arr: [EXPERT_MOD]abi.Hix2Hi2ExpertDesc = undefined;
        var desc_w2_arr: [EXPERT_MOD]abi.Hix2Hi2ExpertDesc = undefined;
        var rep_w13_vals: [EXPERT_MOD]hi2.RepackedSlice = undefined;
        var rep_w2_vals: [EXPERT_MOD]hi2.RepackedSlice = undefined;
        for (0..EXPERT_MOD) |e| {
            self.experts[e].allocator = allocator;
            self.experts[e].cb2 = hi2.GAUSS_LM_2;
            self.experts[e].cb3 = hi2.GAUSS_LM_3;
            self.experts[e].cb4 = hi2.GAUSS_LM_4;
            try test_utils.buildSynthHi2Matrix(
                allocator,
                2 * inter_glob,
                H,
                SEED_BASE +% 0x10_0000 +% e * 101,
                &self.experts[e].w13_codes,
                &self.experts[e].w13_off,
                &self.experts[e].w13_rscale,
                &self.experts[e].w13_nbits,
                &self.experts[e].w13_cscale,
            );
            try test_utils.buildSynthHi2Matrix(
                allocator,
                H,
                inter_glob,
                SEED_BASE +% 0x20_0000 +% e * 107,
                &self.experts[e].w2_codes,
                &self.experts[e].w2_off,
                &self.experts[e].w2_rscale,
                &self.experts[e].w2_nbits,
                &self.experts[e].w2_cscale,
            );

            self.packed_experts[e].rep_w13 = try hi2.repackHi2Slice(allocator, self.experts[e].asW13());
            self.packed_experts[e].rep_w2 = try hi2.repackHi2Slice(allocator, self.experts[e].asW2());
            rep_w13_vals[e] = self.packed_experts[e].rep_w13;
            rep_w2_vals[e] = self.packed_experts[e].rep_w2;

            if (moe_offload != null) continue;

            if (tp_world == 1) {
                self.packed_experts[e].desc_w13 = try self.uploadPackedExpert(&self.packed_experts[e].rep_w13);
                self.packed_experts[e].desc_w2 = try self.uploadPackedExpert(&self.packed_experts[e].rep_w2);
                desc_w13_arr[e] = self.packed_experts[e].desc_w13;
                desc_w2_arr[e] = self.packed_experts[e].desc_w2;
            } else {
                const b13_full = try hi2_blob.buildSingleExpertHi2Blob(allocator, &self.packed_experts[e].rep_w13);
                defer allocator.free(b13_full);
                const w1_lo: u16 = @intCast(tp_rank * inter);
                const w1_hi: u16 = @intCast((tp_rank + 1) * inter);
                const b1_sl = try hi2_blob.sliceRowShardedHi2Blob(allocator, b13_full, w1_lo, w1_hi, 0);
                defer allocator.free(b1_sl);
                var one_desc: [1]abi.Hix2Hi2ExpertDesc = undefined;
                try self.uploadHi2Blob(allocator, b1_sl, &one_desc, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
                desc_w13_arr[e] = one_desc[0];
                self.packed_experts[e].desc_w13 = one_desc[0];

                const w3_lo: u16 = @intCast(inter_glob + tp_rank * inter);
                const w3_hi: u16 = @intCast(inter_glob + (tp_rank + 1) * inter);
                const b3_sl = try hi2_blob.sliceRowShardedHi2Blob(allocator, b13_full, w3_lo, w3_hi, @intCast(inter));
                defer allocator.free(b3_sl);
                try self.uploadHi2Blob(allocator, b3_sl, &one_desc, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
                desc_w3_arr[e] = one_desc[0];

                const b2_full = try hi2_blob.buildSingleExpertHi2Blob(allocator, &self.packed_experts[e].rep_w2);
                defer allocator.free(b2_full);
                const b2_sl = try hi2_blob.sliceKShardedHi2Blob(allocator, b2_full, inter_glob, tp_world, tp_rank);
                defer allocator.free(b2_sl);
                try self.uploadHi2Blob(allocator, b2_sl, &one_desc, &self.max_tiles_dec_w2, &self.max_tiles_a8_w2);
                desc_w2_arr[e] = one_desc[0];
                self.packed_experts[e].desc_w2 = one_desc[0];
            }
        }

        var offload_w13_slices: [cfg.num_hidden_layers]ArenaMod.VramSlice = undefined;
        var offload_w3_slices: [cfg.num_hidden_layers]?ArenaMod.VramSlice = @splat(null);
        var offload_w2_slices: [cfg.num_hidden_layers]ArenaMod.VramSlice = undefined;
        var ew3_va: u64 = 0;

        if (moe_offload != null) {
            const b13_full = try hi2_blob.buildMultiExpertHi2Blob(allocator, &rep_w13_vals);
            errdefer allocator.free(b13_full);
            const b2_full = try hi2_blob.buildMultiExpertHi2Blob(allocator, &rep_w2_vals);
            errdefer allocator.free(b2_full);

            if (tp_world == 1) {
                offload_w1_shared = b13_full;
                offload_w2_shared = b2_full;
            } else {
                defer allocator.free(b13_full);
                defer allocator.free(b2_full);
                const w1_lo: u16 = @intCast(tp_rank * inter);
                const w1_hi: u16 = @intCast((tp_rank + 1) * inter);
                offload_w1_shared = try hi2_blob.sliceRowShardedHi2Blob(allocator, b13_full, w1_lo, w1_hi, 0);
                const w3_lo: u16 = @intCast(inter_glob + tp_rank * inter);
                const w3_hi: u16 = @intCast(inter_glob + (tp_rank + 1) * inter);
                offload_w3_shared = try hi2_blob.sliceRowShardedHi2Blob(allocator, b13_full, w3_lo, w3_hi, @intCast(inter));
                offload_w2_shared = try hi2_blob.sliceKShardedHi2Blob(allocator, b2_full, inter_glob, tp_world, tp_rank);
            }

            try hi2_blob.fillExpertDescsFromBlob(offload_w1_shared, 0, &desc_w13_arr, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
            if (offload_w3_shared.len > 0) {
                try hi2_blob.fillExpertDescsFromBlob(offload_w3_shared, 0, &desc_w3_arr, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
            }
            try hi2_blob.fillExpertDescsFromBlob(offload_w2_shared, 0, &desc_w2_arr, &self.max_tiles_dec_w2, &self.max_tiles_a8_w2);
            for (0..EXPERT_MOD) |e| {
                self.packed_experts[e].desc_w13 = desc_w13_arr[e];
                self.packed_experts[e].desc_w2 = desc_w2_arr[e];
            }

            for (0..cfg.num_hidden_layers) |l| {
                offload_w13_slices[l] = try self.arena.alloc(@sizeOf(abi.Hix2Hi2ExpertDesc) * EXPERT_MOD, 64);
                try self.arena.zeroSlice(allocator, device, offload_w13_slices[l]);
                if (tp_world > 1) {
                    const s3 = try self.arena.alloc(@sizeOf(abi.Hix2Hi2ExpertDesc) * EXPERT_MOD, 64);
                    try self.arena.zeroSlice(allocator, device, s3);
                    offload_w3_slices[l] = s3;
                }
                offload_w2_slices[l] = try self.arena.alloc(@sizeOf(abi.Hix2Hi2ExpertDesc) * EXPERT_MOD, 64);
                try self.arena.zeroSlice(allocator, device, offload_w2_slices[l]);
            }
            self.experts_w13_va = offload_w13_slices[0].va;
            ew3_va = if (offload_w3_slices[0]) |s3| s3.va else 0;
            self.experts_w2_va = offload_w2_slices[0].va;
        } else {
            const ew13_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(&desc_w13_arr), 64);
            ew3_va = if (tp_world > 1) (try self.arena.allocUpload(device, std.mem.sliceAsBytes(&desc_w3_arr), 64)).va else 0;
            const ew2_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(&desc_w2_arr), 64);
            self.experts_w13_va = ew13_s.va;
            self.experts_w2_va = ew2_s.va;
        }

        for (0..(cfg.loop_end - cfg.loop_start)) |j| {
            self.msg_queries[j] = try allocator.alloc(f32, 4 * H);
            for (self.msg_queries[j], 0..) |*v, i| v.* = test_utils.detF32(SEED_BASE +% 0x200_0000 +% j * 17, i, 1.0 / 256.0);
            const mq_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(self.msg_queries[j]), 64);
            self.msg_query_vas[j] = mq_s.va;
        }

        for (0..cfg.num_hidden_layers) |l| {
            const lseed = SEED_BASE +% 0x100_0000 +% l * 0x1000;
            const is_sliding = cfg.isSlidingLayer(@intCast(l));
            const is_boundary = cfg.isBlockBoundary(@intCast(l));
            const is_loop = cfg.isLoopLayer(@intCast(l));
            const g_ar: usize = if (is_sliding) 1 else 3;

            var lw = LayerWeightsHost{
                .allocator = allocator,
                .is_sliding = is_sliding,
                .is_boundary = is_boundary,
                .is_loop = is_loop,
                .attn_ar_q = try allocator.alloc(f32, g_ar * H),
                .mlp_ar_q = try allocator.alloc(f32, H),
                .attn_norm_w = try allocator.alloc(f32, g_ar * H),
                .post_attn_norm_w = try allocator.alloc(f32, H),
                .w_q = try allocator.alloc(u16, q_ch * H),
                .w_k = try allocator.alloc(u16, kv_ch * H),
                .w_v = try allocator.alloc(u16, kv_ch * H),
                .w_gate = try allocator.alloc(u16, q_ch * H),
                .w_rel = try allocator.alloc(u16, nh * cfg.d_rel * H),
                .w_sink = try allocator.alloc(u16, nh_sink_pad * H),
                .w_o = try allocator.alloc(u16, H * q_ch),
                .q_scale = try allocator.alloc(f32, q_ch),
                .rel_scale = try allocator.alloc(f32, nh * cfg.d_rel),
                .rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel),
                .k_conv_w = try allocator.alloc(f32, 4 * kv_ch),
                .v_conv_w = try allocator.alloc(f32, 4 * kv_ch),
                .post_attn_conv_w = try allocator.alloc(f32, 4 * H),
                .post_mlp_conv_w = try allocator.alloc(f32, 4 * H),
                .w_router = try allocator.alloc(f32, cfg.n_routed_experts * H),
                .router_bias = try allocator.alloc(f32, cfg.n_routed_experts),
            };
            const q_elem_off: usize = tp_rank * q_ch * H;
            const kv_elem_off: usize = tp_rank * kv_ch * H;
            const rel_elem_off: usize = tp_rank * nh * cfg.d_rel * H;
            const sink_elem_off: usize = tp_rank * nh * H;
            const q_sc_off: usize = tp_rank * q_ch;
            const rel_sc_off: usize = tp_rank * nh * cfg.d_rel;
            const kv_ch_lo: usize = tp_rank * kv_ch;
            const q_ch_lo: usize = tp_rank * q_ch;

            for (lw.attn_ar_q, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 9, i, 1.0 / 256.0);
            for (lw.mlp_ar_q, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 10, i, 1.0 / 256.0);
            for (lw.attn_norm_w, 0..) |*v, i| v.* = 1.0 + test_utils.detF32(lseed +% 17, i, 1.0 / 512.0);
            for (lw.post_attn_norm_w, 0..) |*v, i| v.* = 1.0 + test_utils.detF32(lseed +% 18, i, 1.0 / 512.0);
            for (lw.w_q, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 19, q_elem_off + i, 1.0 / 4096.0);
            for (lw.w_k, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 20, kv_elem_off + i, 1.0 / 4096.0);
            for (lw.w_v, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 21, kv_elem_off + i, 1.0 / 4096.0);
            for (lw.w_gate, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 22, q_elem_off + i, 1.0 / 4096.0);
            for (lw.w_rel, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 23, rel_elem_off + i, 1.0 / 4096.0);
            @memset(lw.w_sink, 0);
            for (lw.w_sink[0 .. nh * H], 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 24, sink_elem_off + i, 1.0 / 4096.0);
            for (0..H) |r| {
                for (0..q_ch) |c| {
                    lw.w_o[r * q_ch + c] = test_utils.detF16Bits(lseed +% 25, r * q_ch_glob + q_ch_lo + c, 1.0 / 4096.0);
                }
            }
            for (lw.q_scale, 0..) |*v, i| v.* = 1.0 + test_utils.detF32(lseed +% 28, q_sc_off + i, 1.0 / 512.0);
            for (lw.rel_scale, 0..) |*v, i| v.* = 1.0 + test_utils.detF32(lseed +% 29, rel_sc_off + i, 1.0 / 512.0);
            for (lw.rel_proj_t, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 30, i, 1.0 / 512.0);
            if (is_sliding) {
                for (lw.k_conv_w, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 31, kv_ch_lo * 4 + i, 1.0 / 256.0);
                for (lw.v_conv_w, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 32, kv_ch_lo * 4 + i, 1.0 / 256.0);
            } else {
                for (0..4) |t| {
                    for (0..kv_ch) |ch| {
                        lw.k_conv_w[t * kv_ch + ch] = test_utils.detF32(lseed +% 31, t * kv_ch_glob + kv_ch_lo + ch, 1.0 / 256.0);
                        lw.v_conv_w[t * kv_ch + ch] = test_utils.detF32(lseed +% 32, t * kv_ch_glob + kv_ch_lo + ch, 1.0 / 256.0);
                    }
                }
            }
            for (lw.post_attn_conv_w, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 33, i, 1.0 / 256.0);
            for (lw.post_mlp_conv_w, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 34, i, 1.0 / 256.0);
            for (lw.w_router, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 35, i, 1.0 / 2048.0);
            for (lw.router_bias, 0..) |*v, i| {
                var b = test_utils.detF32(lseed +% 36, i, 1.0 / 256.0);
                const shifted = (i +% (128 - ((l * 5) % 128))) & 127;
                if (shifted < 8) b += 2.0;
                v.* = b;
            }

            if (!is_sliding) {
                const dyn_elem_off: usize = tp_rank * nkv * 4 * H;
                const dk = try allocator.alloc(u16, nkv * 4 * H);
                const dv = try allocator.alloc(u16, nkv * 4 * H);
                for (dk, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 26, dyn_elem_off + i, 1.0 / 4096.0);
                for (dv, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 27, dyn_elem_off + i, 1.0 / 4096.0);
                lw.w_dyn_k = dk;
                lw.w_dyn_v = dv;
            }
            if (is_loop) {
                const wd = try allocator.alloc(u16, 3 * cfg.loop_gate_rank * 2 * H);
                const wf = try allocator.alloc(f32, 3 * H * cfg.loop_gate_rank);
                const wg = try allocator.alloc(f32, 3 * H * cfg.loop_gate_rank);
                const mwd = try allocator.alloc(u16, cfg.loop_gate_rank * 2 * H);
                const mwf = try allocator.alloc(f32, H * cfg.loop_gate_rank);
                const mwg = try allocator.alloc(f32, H * cfg.loop_gate_rank);
                for (wd, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 11, i, 1.0 / 4096.0);
                for (wf, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 12, i, 1.0 / 512.0);
                for (wg, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 13, i, 1.0 / 512.0);
                for (mwd, 0..) |*v, i| v.* = test_utils.detF16Bits(lseed +% 14, i, 1.0 / 4096.0);
                for (mwf, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 15, i, 1.0 / 512.0);
                for (mwg, 0..) |*v, i| v.* = test_utils.detF32(lseed +% 16, i, 1.0 / 512.0);
                lw.qkv_msg_wd = wd;
                lw.qkv_msg_wf = wf;
                lw.qkv_msg_wg = wg;
                lw.mlp_msg_wd = mwd;
                lw.mlp_msg_wf = mwf;
                lw.mlp_msg_wg = mwg;
            }

            const q_i8 = try uploadDenseSymI8(allocator, &self.arena, device, lw.w_q, q_ch, H);
            const k_i8 = try uploadDenseSymI8(allocator, &self.arena, device, lw.w_k, kv_ch, H);
            const v_i8 = try uploadDenseSymI8(allocator, &self.arena, device, lw.w_v, kv_ch, H);
            const gate_i8 = try uploadDenseSymI8(allocator, &self.arena, device, lw.w_gate, q_ch, H);
            const rel_i8 = try uploadDenseSymI8(allocator, &self.arena, device, lw.w_rel, nh * cfg.d_rel, H);
            const sink_i8 = try uploadDenseSymI8(allocator, &self.arena, device, lw.w_sink, nh_sink_pad, H);
            const dk_i8: DenseSymI8Vas = if (lw.w_dyn_k) |p| try uploadDenseSymI8(allocator, &self.arena, device, p, nkv * 4, H) else .{ .w_va = 0, .scale_va = 0 };
            const dv_i8: DenseSymI8Vas = if (lw.w_dyn_v) |p| try uploadDenseSymI8(allocator, &self.arena, device, p, nkv * 4, H) else .{ .w_va = 0, .scale_va = 0 };
            const o_i8 = try uploadDenseSymI8(allocator, &self.arena, device, lw.w_o, H, q_ch);
            const w_router_f16 = try allocator.alloc(u16, cfg.n_routed_experts * H);
            defer allocator.free(w_router_f16);
            for (lw.w_router, 0..) |rv, ri| {
                w_router_f16[ri] = @bitCast(@as(f16, @floatCast(rv)));
            }
            const w_router_f16_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(w_router_f16), 64)).va;

            const qkv_wd_i8: DenseSymI8Vas = if (lw.qkv_msg_wd) |p| try uploadDenseSymI8(allocator, &self.arena, device, p, 3 * cfg.loop_gate_rank, 2 * H) else .{ .w_va = 0, .scale_va = 0 };
            const qkv_wf_i8: DenseSymI8Vas = if (lw.qkv_msg_wf) |p| try uploadDenseF32SymI8(allocator, &self.arena, device, p, 3 * H, cfg.loop_gate_rank) else .{ .w_va = 0, .scale_va = 0 };
            const qkv_wg_i8: DenseSymI8Vas = if (lw.qkv_msg_wg) |p| try uploadDenseF32SymI8(allocator, &self.arena, device, p, 3 * H, cfg.loop_gate_rank) else .{ .w_va = 0, .scale_va = 0 };
            const mlp_wd_i8: DenseSymI8Vas = if (lw.mlp_msg_wd) |p| try uploadDenseSymI8(allocator, &self.arena, device, p, cfg.loop_gate_rank, 2 * H) else .{ .w_va = 0, .scale_va = 0 };
            const mlp_wf_i8: DenseSymI8Vas = if (lw.mlp_msg_wf) |p| try uploadDenseF32SymI8(allocator, &self.arena, device, p, H, cfg.loop_gate_rank) else .{ .w_va = 0, .scale_va = 0 };
            const mlp_wg_i8: DenseSymI8Vas = if (lw.mlp_msg_wg) |p| try uploadDenseF32SymI8(allocator, &self.arena, device, p, H, cfg.loop_gate_rank) else .{ .w_va = 0, .scale_va = 0 };

            self.layers[l] = lw;
            self.layer_descs[l] = .{
                .attn_ar_q_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.attn_ar_q), 64)).va,
                .mlp_ar_q_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.mlp_ar_q), 64)).va,
                .qkv_msg_wd_va = if (lw.qkv_msg_wd) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .qkv_msg_wf_va = if (lw.qkv_msg_wf) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .qkv_msg_wg_va = if (lw.qkv_msg_wg) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .mlp_msg_wd_va = if (lw.mlp_msg_wd) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .mlp_msg_wf_va = if (lw.mlp_msg_wf) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .mlp_msg_wg_va = if (lw.mlp_msg_wg) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .attn_norm_w_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.attn_norm_w), 64)).va,
                .post_attn_norm_w_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.post_attn_norm_w), 64)).va,
                .w_q_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_q), 64)).va,
                .w_k_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_k), 64)).va,
                .w_v_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_v), 64)).va,
                .w_gate_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_gate), 64)).va,
                .w_rel_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_rel), 64)).va,
                .w_sink_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_sink), 64)).va,
                .w_o_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_o), 64)).va,
                .w_dyn_k_va = if (lw.w_dyn_k) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .w_dyn_v_va = if (lw.w_dyn_v) |p| (try self.arena.allocUpload(device, std.mem.sliceAsBytes(p), 64)).va else 0,
                .q_scale_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.q_scale), 64)).va,
                .rel_scale_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.rel_scale), 64)).va,
                .rel_proj_t_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.rel_proj_t), 64)).va,
                .k_conv_w_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.k_conv_w), 64)).va,
                .v_conv_w_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.v_conv_w), 64)).va,
                .post_attn_conv_w_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.post_attn_conv_w), 64)).va,
                .post_mlp_conv_w_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.post_mlp_conv_w), 64)).va,
                .w_router_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.w_router), 64)).va,
                .router_bias_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(lw.router_bias), 64)).va,
                .experts_w13_va = if (moe_offload != null) offload_w13_slices[l].va else self.experts_w13_va,
                .experts_w3_va = if (moe_offload != null) (if (offload_w3_slices[l]) |s3| s3.va else 0) else ew3_va,
                .experts_w2_va = if (moe_offload != null) offload_w2_slices[l].va else self.experts_w2_va,
                .expert_mod = EXPERT_MOD,
                .is_sliding = if (is_sliding) 1 else 0,
                .is_boundary = if (is_boundary) 1 else 0,
                .is_loop = if (is_loop) 1 else 0,
                .w_q_i8_va = q_i8.w_va,
                .w_q_scale_va = q_i8.scale_va,
                .w_k_i8_va = k_i8.w_va,
                .w_k_scale_va = k_i8.scale_va,
                .w_v_i8_va = v_i8.w_va,
                .w_v_scale_va = v_i8.scale_va,
                .w_gate_i8_va = gate_i8.w_va,
                .w_gate_scale_va = gate_i8.scale_va,
                .w_rel_i8_va = rel_i8.w_va,
                .w_rel_scale_va = rel_i8.scale_va,
                .w_sink_i8_va = sink_i8.w_va,
                .w_sink_scale_va = sink_i8.scale_va,
                .w_dyn_k_i8_va = dk_i8.w_va,
                .w_dyn_k_scale_va = dk_i8.scale_va,
                .w_dyn_v_i8_va = dv_i8.w_va,
                .w_dyn_v_scale_va = dv_i8.scale_va,
                .w_o_i8_va = o_i8.w_va,
                .w_o_scale_va = o_i8.scale_va,
                .w_router_f16_va = w_router_f16_va,
                .qkv_msg_wd_i8_va = qkv_wd_i8.w_va,
                .qkv_msg_wd_scale_va = qkv_wd_i8.scale_va,
                .qkv_msg_wf_i8_va = qkv_wf_i8.w_va,
                .qkv_msg_wf_scale_va = qkv_wf_i8.scale_va,
                .qkv_msg_wg_i8_va = qkv_wg_i8.w_va,
                .qkv_msg_wg_scale_va = qkv_wg_i8.scale_va,
                .mlp_msg_wd_i8_va = mlp_wd_i8.w_va,
                .mlp_msg_wd_scale_va = mlp_wd_i8.scale_va,
                .mlp_msg_wf_i8_va = mlp_wf_i8.w_va,
                .mlp_msg_wf_scale_va = mlp_wf_i8.scale_va,
                .mlp_msg_wg_i8_va = mlp_wg_i8.w_va,
                .mlp_msg_wg_scale_va = mlp_wg_i8.scale_va,
            };
        }

        var w1_blobs_arr: [cfg.num_hidden_layers][]const u8 = @splat(offload_w1_shared);
        var w3_blobs_arr: [cfg.num_hidden_layers][]const u8 = @splat(offload_w3_shared);
        var w2_blobs_arr: [cfg.num_hidden_layers][]const u8 = @splat(offload_w2_shared);
        var w1_slices_opt: [cfg.num_hidden_layers]?ArenaMod.VramSlice = undefined;
        for (0..cfg.num_hidden_layers) |l| w1_slices_opt[l] = offload_w13_slices[l];
        try self.finalizeInit(
            allocator,
            device,
            dev_idx,
            kind,
            enw_s.va,
            nh_sink_pad,
            max_splits,
            p2p_state_va,
            cfg.n_routed_experts,
            EXPERT_MOD,
            moe_offload,
            moe_lookahead,
            &w1_blobs_arr,
            if (offload_w3_shared.len > 0) &w3_blobs_arr else null,
            &w2_blobs_arr,
            &w1_slices_opt,
            &offload_w3_slices,
            &offload_w2_slices,
        );
        return self;
    }

    fn finalizeInit(
        self: *MegaModel,
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        embed_norm_w_va: u64,
        nh_sink_pad: usize,
        max_splits: u32,
        p2p_state_va: u64,
        num_experts: u32,
        pager_num_experts: usize,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
        w1_blobs: *const [cfg.num_hidden_layers][]const u8,
        w3_blobs_opt: ?*const [cfg.num_hidden_layers][]const u8,
        w2_blobs: *const [cfg.num_hidden_layers][]const u8,
        w1_desc_slices: *const [cfg.num_hidden_layers]?ArenaMod.VramSlice,
        w3_desc_slices: *const [cfg.num_hidden_layers]?ArenaMod.VramSlice,
        w2_desc_slices: *const [cfg.num_hidden_layers]ArenaMod.VramSlice,
    ) !void {
        const H = cfg.hidden_size;
        const D = cfg.head_dim;
        const nh = self.num_heads;
        const nkv = self.num_kv_heads;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const inter = self.inter_local;

        for (PagerMod.VISIT_TABLE, 0..) |ve, v| {
            self.visit_descs[v] = .{
                .kv_pool_va = self.pager.kv.kv_pool_slices[v].va,
                .block_table_va = self.pager.kv.block_table_slices[v].va,
                .k_state_va = self.pager.k_state_slices[v].va,
                .v_state_va = self.pager.v_state_slices[v].va,
                .attn_state_va = self.pager.attn_state_slices[v].va,
                .mlp_state_va = self.pager.mlp_state_slices[v].va,
                .msg_query_va = if (ve.has_msgs) self.msg_query_vas[ve.layer_idx - cfg.loop_start] else 0,
                .layer_idx = ve.layer_idx,
                .pass_idx = ve.pass_idx,
                .has_msgs = if (ve.has_msgs) 1 else 0,
                .tap_slot = ve.tap_slot,
                .window = ve.window,
                .pad = 0,
            };
        }

        const layers_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(&self.layer_descs), 64);
        const visits_s = try self.arena.allocUpload(device, std.mem.sliceAsBytes(&self.visit_descs), 64);
        self.layers_va = layers_s.va;
        self.visits_va = visits_s.va;
        self.visits_slice = visits_s;

        self.barrier_ctr_slice = try self.arena.alloc(abi.HIX2_MEGA_SYNC_BYTES, 256);
        self.barrier_gen_slice = try self.arena.alloc(abi.HIX2_MEGA_SYNC_BYTES, 256);
        try self.arena.zeroSlice(allocator, device, self.barrier_ctr_slice);
        try self.arena.zeroSlice(allocator, device, self.barrier_gen_slice);

        self.out_logits_slice = try self.arena.alloc(@as(usize, self.vocab_local) * @sizeOf(f32), 64);
        self.taps_bf16_slice = try self.arena.alloc(NUM_TAPS * H * @sizeOf(u16), 64);

        // Scratch allocations in arena (`hq_va` MUST hold 3 * H u16 for full AttnRes norm; `o_out_va` holds H f32 for TP AR)
        self.state_struct = .{
            .step_pkt_va = self.pkt_buf.va,
            .layers_va = self.layers_va,
            .visits_va = self.visits_va,
            .embed_table_va = self.embed_table_va,
            .embed_norm_w_va = embed_norm_w_va,
            .final_ar_q_va = self.final_ar_q_va,
            .final_norm_w_va = self.final_norm_w_va,
            .lm_head_w_va = self.lm_head_w_va,
            .barrier_ctr_va = self.barrier_ctr_slice.va,
            .barrier_gen_va = self.barrier_gen_slice.va,
            .hidden_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .pre_hidden_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .prev_hidden_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .residual_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .block_states_va = (try self.arena.alloc(16 * H * @sizeOf(f32), 64)).va,
            .prev_blocks_va = (try self.arena.alloc(16 * H * @sizeOf(f32), 64)).va,
            .messages_va = (try self.arena.alloc(4 * H * @sizeOf(f32), 64)).va,
            .ar_qkv_va = (try self.arena.alloc(4 * H * @sizeOf(f32), 64)).va,
            .msg_glow_va = (try self.arena.alloc(3 * cfg.loop_gate_rank * @sizeOf(f32), 64)).va,
            .gated_va = (try self.arena.alloc(3 * 2 * H * @sizeOf(f32), 64)).va,
            .hq_va = (try self.arena.alloc(3 * H * @sizeOf(u16), 64)).va,
            .hk_va = (try self.arena.alloc(H * @sizeOf(u16), 64)).va,
            .hv_va = (try self.arena.alloc(H * @sizeOf(u16), 64)).va,
            .q_raw_va = (try self.arena.alloc(q_ch * @sizeOf(u16), 64)).va,
            .k_raw_va = (try self.arena.alloc(kv_ch * @sizeOf(u16), 64)).va,
            .v_raw_va = (try self.arena.alloc(kv_ch * @sizeOf(u16), 64)).va,
            .gate_raw_va = (try self.arena.alloc(q_ch * @sizeOf(u16), 64)).va,
            .rel_raw_va = (try self.arena.alloc(nh * cfg.d_rel * @sizeOf(u16), 64)).va,
            .sinks_va = (try self.arena.alloc(nh_sink_pad * @sizeOf(f32), 64)).va,
            .dyn_k_va = (try self.arena.alloc(nkv * 4 * @sizeOf(f32), 64)).va,
            .dyn_v_va = (try self.arena.alloc(nkv * 4 * @sizeOf(f32), 64)).va,
            .split_m_va = (try self.arena.alloc(nh * max_splits * @sizeOf(f32), 64)).va,
            .split_l_va = (try self.arena.alloc(nh * max_splits * @sizeOf(f32), 64)).va,
            .split_o_va = (try self.arena.alloc(nh * max_splits * D * @sizeOf(f32), 64)).va,
            .attn_out_va = (try self.arena.alloc(q_ch * @sizeOf(u16), 64)).va,
            .o_out_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .post_attn_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .ln2_va = (try self.arena.alloc(H * @sizeOf(u16), 64)).va,
            .router_ids_va = (try self.arena.alloc(cfg.num_experts_per_tok * @sizeOf(u32), 64)).va,
            .router_wts_va = (try self.arena.alloc(cfg.num_experts_per_tok * @sizeOf(f32), 64)).va,
            .x_rot_va = (try self.arena.alloc(cfg.num_experts_per_tok * H * @sizeOf(u16), 64)).va,
            .gu_va = (try self.arena.alloc(cfg.num_experts_per_tok * 2 * inter * @sizeOf(u16), 64)).va,
            .swi_va = (try self.arena.alloc(@max(inter, self.tp_k_pad) * @sizeOf(u16), 64)).va,
            .expert_outs_va = (try self.arena.alloc(cfg.num_experts_per_tok * H * @sizeOf(u16), 64)).va,
            .moe_acc_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .post_mlp_va = (try self.arena.alloc(H * @sizeOf(f32), 64)).va,
            .logits_va = (try self.arena.alloc(@as(usize, self.vocab_local) * @sizeOf(f32), 64)).va,
            .argmax_val_va = (try self.arena.alloc(self.mega_ctas * @sizeOf(f32), 64)).va,
            .argmax_idx_va = (try self.arena.alloc(self.mega_ctas * @sizeOf(u32), 64)).va,
            .hidden_size = H,
            .intermediate_size = inter,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .gate_rank = cfg.loop_gate_rank,
            .num_experts = num_experts,
            .top_k = cfg.num_experts_per_tok,
            .loop_start = cfg.loop_start,
            .loop_end = cfg.loop_end,
            .loop_passes = cfg.loop_num_passes,
            .num_layers = cfg.num_hidden_layers,
            .block_size = PagerMod.BLOCK_SIZE,
            .split_kv = PagerMod.SPLIT_KV,
            .max_splits = max_splits,
            .rms_eps = cfg.rms_norm_eps,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            .route_scale = cfg.route_scale,
            .gate_cap = cfg.mlp_gate_softcap,
            .up_cap = cfg.mlp_up_softcap,
            .mega_ctas = self.mega_ctas,
            .p2p_state_va = p2p_state_va,
            .tp_rank = self.tp_rank,
            .tp_world = self.tp_world,
            .tp_col_off = self.tp_col_off,
            .tp_act_off = self.tp_act_off,
            .tp_k_pad = self.tp_k_pad,
            .vocab_start = self.vocab_start,
            .vocab_local = self.vocab_local,
            .pad_tp = 0,
        };
        self.state_slice = try self.arena.allocUpload(device, std.mem.asBytes(&self.state_struct), 64);

        if (moe_offload) |off_cfg| {
            self.moe_lookahead = moe_lookahead;
            self.q_copy = try device.createQueue(dev_idx, .normal);
            errdefer {
                if (self.q_copy) |qc| device.destroyQueue(qc);
                self.q_copy = null;
            }
            var cfg_eff = off_cfg;
            cfg_eff.dev_idx = dev_idx;
            cfg_eff.vram_kind = kind;
            self.expert_pager = try inkling2_expert_pager.Inkling2ExpertPager.initFromBlobs(
                allocator,
                device,
                self.q_copy,
                w1_blobs,
                if (w3_blobs_opt) |b| b else null,
                w2_blobs,
                cfg_eff,
            );
            errdefer {
                if (self.expert_pager) |*ep| ep.deinit();
                self.expert_pager = null;
            }
            for (0..cfg.num_hidden_layers) |l| {
                self.expert_pager.?.attachLayerDescTables(
                    l,
                    self.arena.buf,
                    w1_desc_slices[l].?.offset,
                    if (w3_desc_slices[l] != null) self.arena.buf else null,
                    if (w3_desc_slices[l]) |s3| s3.offset else 0,
                    self.arena.buf,
                    w2_desc_slices[l].offset,
                );
            }
            try self.initExpertPagerHostScratch(pager_num_experts);
        }
    }

    pub fn attachHi2V7Kernels(self: *MegaModel, k: hi2_v7_loader.Hi2V7Kernels) void {
        self.hi2_v7_k = k;
    }

    pub fn attachHi2V7ZeroKernel(self: *MegaModel, k: hal.KernelDesc) void {
        self.hi2_v7_zero_u32_k = k;
    }

    pub fn dispatchExpertProj(
        self: *const MegaModel,
        q: hal.QueueHandle,
        layer_idx: usize,
        expert_idx: usize,
        is_w2: bool,
        x_raw_va: u64,
        x_i8_va: u64,
        x_sc_va: u64,
        out_va: u64,
        f32_scratch_va: u64,
        f32_scratch_bytes: usize,
        m_tokens: u32,
        out_f32: bool,
        use_slc: bool,
        opts: hal.DispatchOpts,
    ) !void {
        if (self.expert_format != .hi2blob7_v7) return error.UnsupportedExpertFormat;
        const k = self.hi2_v7_k orelse return error.MissingHi2V7Kernels;
        if (layer_idx >= cfg.num_hidden_layers) return error.InvalidLayerIndex;
        const list = if (is_w2) self.hi2_v7_w2[layer_idx] else self.hi2_v7_w13[layer_idx];
        if (expert_idx >= list.len or list[expert_idx].desc_va == 0) return error.InvalidExpertIndex;
        return hi2_v7_pack.dispatchExpertProjV7(
            self.device,
            q,
            k,
            list[expert_idx],
            x_raw_va,
            self.hi2_v7_x_clean_va,
            x_i8_va,
            x_sc_va,
            out_va,
            f32_scratch_va,
            f32_scratch_bytes,
            m_tokens,
            out_f32,
            use_slc,
            opts,
        );
    }

    pub fn dispatchMoeLayerV7(
        self: *const MegaModel,
        q: hal.QueueHandle,
        layer_idx: usize,
        rids_host: []const u32,
        ln2_va: u64,
        gu_va: u64,
        exp_outs_va: u64,
        first_opts: hal.DispatchOpts,
    ) !void {
        if (self.expert_format != .hi2blob7_v7) return error.UnsupportedExpertFormat;
        const k = self.hi2_v7_k orelse return error.MissingHi2V7Kernels;
        if (layer_idx >= cfg.num_hidden_layers) return error.InvalidLayerIndex;
        return hi2_v7_pack.dispatchMoeExpertsV7(
            self.device,
            q,
            k,
            self.hi2_v7_w13[layer_idx],
            self.hi2_v7_w2[layer_idx],
            rids_host,
            ln2_va,
            gu_va,
            exp_outs_va,
            self.hi2_v7_x_i8_va,
            self.hi2_v7_x_sc_va,
            self.hi2_v7_x_clean_va,
            self.hi2_v7_f32_scratch_va,
            self.hi2_v7_f32_scratch_bytes,
            cfg.num_experts_per_tok,
            cfg.hidden_size,
            self.inter_moe,
            cfg.mlp_gate_softcap,
            cfg.mlp_up_softcap,
            self.tp_world,
            self.tp_rank,
            self.hi2_v7_zero_u32_k,
            first_opts,
        );
    }

    fn uploadStreamEntry(
        self: *MegaModel,
        stream: *hix2pack.Hix2PackStream,
        name: []const u8,
    ) !u64 {
        const bytes = try stream.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(bytes);
        return (try self.arena.allocUpload(self.device, bytes, 64)).va;
    }

    const UploadedF16SymI8 = struct { fp16_va: u64, i8s: DenseSymI8Vas };
    const UploadedF32SymI8 = struct { f32_va: u64, i8s: DenseSymI8Vas };

    fn uploadDenseSymI8F16Bytes(
        self: *MegaModel,
        name: []const u8,
        bytes: []align(64) const u8,
        rows: usize,
        cols: usize,
    ) !UploadedF16SymI8 {
        const sl = std.mem.bytesAsSlice(u16, bytes);
        if (sl.len != rows * cols) {
            return hi2_v7_pack.failShapeMismatchDetail(name, "expected {d}x{d} ({d} f16 elems), got {d}", .{ rows, cols, rows * cols, sl.len });
        }
        const fp16_va = (try self.arena.allocUpload(self.device, bytes, 64)).va;
        const i8s = try uploadDenseSymI8(self.allocator, &self.arena, self.device, sl, rows, cols);
        return .{ .fp16_va = fp16_va, .i8s = i8s };
    }

    fn uploadDenseSymI8F32Bytes(
        self: *MegaModel,
        name: []const u8,
        bytes: []align(64) const u8,
        rows: usize,
        cols: usize,
    ) !UploadedF32SymI8 {
        const sl = std.mem.bytesAsSlice(f32, bytes);
        if (sl.len != rows * cols) {
            return hi2_v7_pack.failShapeMismatchDetail(name, "expected {d}x{d} ({d} f32 elems), got {d}", .{ rows, cols, rows * cols, sl.len });
        }
        const f32_va = (try self.arena.allocUpload(self.device, bytes, 64)).va;
        const i8s = try uploadDenseF32SymI8(self.allocator, &self.arena, self.device, sl, rows, cols);
        return .{ .f32_va = f32_va, .i8s = i8s };
    }

    fn uploadRowSliceU16SymI8Bytes(
        self: *MegaModel,
        name: []const u8,
        bytes: []align(64) const u8,
        total_rows: usize,
        row_lo: usize,
        row_cnt: usize,
        pad_rows: usize,
        cols: usize,
    ) !UploadedF16SymI8 {
        const sl = std.mem.bytesAsSlice(u16, bytes);
        if (sl.len != total_rows * cols) {
            return hi2_v7_pack.failShapeMismatchDetail(name, "expected {d}x{d} ({d} f16 elems), got {d}", .{ total_rows, cols, total_rows * cols, sl.len });
        }
        const raw_slice = sl[row_lo * cols ..][0 .. row_cnt * cols];
        const up = if (pad_rows == row_cnt) raw_slice else try padF16RowsAlloc(self.allocator, raw_slice, row_cnt, pad_rows, cols);
        defer if (pad_rows != row_cnt) self.allocator.free(up);
        const fp16_va = (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(up), 64)).va;
        const i8s = try uploadDenseSymI8(self.allocator, &self.arena, self.device, up, pad_rows, cols);
        return .{ .fp16_va = fp16_va, .i8s = i8s };
    }

    fn uploadColSliceU16SymI8Bytes(
        self: *MegaModel,
        name: []const u8,
        bytes: []align(64) const u8,
        rows: usize,
        total_cols: usize,
        col_lo: usize,
        col_cnt: usize,
    ) !UploadedF16SymI8 {
        const sl = std.mem.bytesAsSlice(u16, bytes);
        if (sl.len != rows * total_cols) {
            return hi2_v7_pack.failShapeMismatchDetail(name, "expected {d}x{d} ({d} f16 elems), got {d}", .{ rows, total_cols, rows * total_cols, sl.len });
        }
        const up = if (col_cnt == total_cols and col_lo == 0) sl else try sliceColMajorRowsF16(self.allocator, sl, rows, total_cols, col_lo, col_cnt);
        defer if (col_cnt != total_cols or col_lo != 0) self.allocator.free(up);
        const fp16_va = (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(up), 64)).va;
        const i8s = try uploadDenseSymI8(self.allocator, &self.arena, self.device, up, rows, col_cnt);
        return .{ .fp16_va = fp16_va, .i8s = i8s };
    }

    fn uploadHeadConvF32Bytes(
        self: *MegaModel,
        name: []const u8,
        bytes: []align(64) const u8,
        kv_ch: usize,
        kv_ch_lo: usize,
        kv_ch_loc: usize,
        is_sliding: bool,
    ) !u64 {
        const sl = std.mem.bytesAsSlice(f32, bytes);
        if (sl.len != 4 * kv_ch) {
            return hi2_v7_pack.failShapeMismatchDetail(name, "expected 4x{d} ({d} f32 elems), got {d}", .{ kv_ch, 4 * kv_ch, sl.len });
        }
        if (kv_ch_loc == kv_ch and kv_ch_lo == 0) {
            return (try self.arena.allocUpload(self.device, bytes, 64)).va;
        }
        const up = try sliceHeadConvF32Alloc(self.allocator, sl, kv_ch, kv_ch_lo, kv_ch_loc, is_sliding);
        defer self.allocator.free(up);
        return (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(up), 64)).va;
    }

    fn uploadStreamDenseSymI8F16(
        self: *MegaModel,
        stream: *hix2pack.Hix2PackStream,
        name: []const u8,
        rows: usize,
        cols: usize,
    ) !UploadedF16SymI8 {
        const bytes = try stream.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(bytes);
        return self.uploadDenseSymI8F16Bytes(name, bytes, rows, cols);
    }

    fn uploadStreamDenseSymI8F32(
        self: *MegaModel,
        stream: *hix2pack.Hix2PackStream,
        name: []const u8,
        rows: usize,
        cols: usize,
    ) !UploadedF32SymI8 {
        const bytes = try stream.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(bytes);
        return self.uploadDenseSymI8F32Bytes(name, bytes, rows, cols);
    }

    fn uploadStreamRowSliceU16SymI8(
        self: *MegaModel,
        stream: *hix2pack.Hix2PackStream,
        name: []const u8,
        total_rows: usize,
        row_lo: usize,
        row_cnt: usize,
        pad_rows: usize,
        cols: usize,
    ) !UploadedF16SymI8 {
        const bytes = try stream.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(bytes);
        return self.uploadRowSliceU16SymI8Bytes(name, bytes, total_rows, row_lo, row_cnt, pad_rows, cols);
    }

    fn uploadStreamColSliceU16SymI8(
        self: *MegaModel,
        stream: *hix2pack.Hix2PackStream,
        name: []const u8,
        rows: usize,
        total_cols: usize,
        col_lo: usize,
        col_cnt: usize,
    ) !UploadedF16SymI8 {
        const bytes = try stream.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(bytes);
        return self.uploadColSliceU16SymI8Bytes(name, bytes, rows, total_cols, col_lo, col_cnt);
    }

    fn uploadStreamSliceBytes(
        self: *MegaModel,
        stream: *hix2pack.Hix2PackStream,
        name: []const u8,
        byte_off: usize,
        byte_len: usize,
        expected_total_bytes: usize,
    ) !u64 {
        const bytes = try stream.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(bytes);
        if (bytes.len != expected_total_bytes or byte_off + byte_len > bytes.len) {
            return hi2_v7_pack.failShapeMismatchDetail(name, "expected {d} bytes (slice {d}+{d}), got {d}", .{ expected_total_bytes, byte_off, byte_len, bytes.len });
        }
        return (try self.arena.allocUpload(self.device, bytes[byte_off..][0..byte_len], 64)).va;
    }

    fn uploadStreamHeadConvF32(
        self: *MegaModel,
        stream: *hix2pack.Hix2PackStream,
        name: []const u8,
        kv_ch: usize,
        kv_ch_lo: usize,
        kv_ch_loc: usize,
        is_sliding: bool,
    ) !u64 {
        const bytes = try stream.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(bytes);
        return self.uploadHeadConvF32Bytes(name, bytes, kv_ch, kv_ch_lo, kv_ch_loc, is_sliding);
    }

    fn computePackLlmArenaBytes(
        stream: *const hix2pack.Hix2PackStream,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        vocab_size: u32,
        tp_world: u32,
        tp_rank: u32,
        tp_k_pad: u32,
        vocab_local: u32,
        nkv_loc: usize,
        strip_legacy_i8: bool,
        offload_moe: bool,
        host_embed: bool,
    ) !usize {
        _ = vocab_size;
        const meta = stream.header.meta;
        const is_v7 = hi2_v7_pack.hasHi2V7Experts(stream);
        const n_exp: usize = if (meta.n_experts > 0) meta.n_experts else cfg.n_routed_experts;
        const inter_glob: usize = if (meta.intermediate_size > 0) meta.intermediate_size else cfg.intermediate_size;
        var static_bytes: usize = 0;
        var dense_i8_bytes: usize = 0;
        for (stream.entries) |e| {
            if (std.mem.startsWith(u8, e.name, "vis.") or std.mem.startsWith(u8, e.name, "mtp.")) continue;
            if (host_embed and (std.mem.eql(u8, e.name, "embed_tokens.weight") or (is_v7 and (std.mem.eql(u8, e.name, "model.llm.embed.weight") or std.mem.eql(u8, e.name, "model.language_model.embed_tokens.weight") or std.mem.eql(u8, e.name, "model.llm.embed.hi2v7blob"))))) continue;
            const raw_len: usize = @intCast(e.byte_len);
            const is_sharded_dense =
                std.mem.endsWith(u8, e.name, ".w_q") or
                std.mem.endsWith(u8, e.name, ".w_k") or
                std.mem.endsWith(u8, e.name, ".w_v") or
                std.mem.endsWith(u8, e.name, ".w_gate") or
                std.mem.endsWith(u8, e.name, ".w_rel") or
                std.mem.endsWith(u8, e.name, ".w_sink") or
                std.mem.endsWith(u8, e.name, ".w_o") or
                std.mem.endsWith(u8, e.name, ".w_dyn_k") or
                std.mem.endsWith(u8, e.name, ".w_dyn_v");
            const is_msg_dense =
                std.mem.endsWith(u8, e.name, "_msg_wd") or
                std.mem.endsWith(u8, e.name, "_msg_wf") or
                std.mem.endsWith(u8, e.name, "_msg_wg");
            const is_lm_head = std.mem.eql(u8, e.name, "lm_head.weight") or
                (is_v7 and (std.mem.eql(u8, e.name, "model.llm.unembed.weight") or std.mem.eql(u8, e.name, "model.llm.unembed.hi2v7blob") or std.mem.eql(u8, e.name, "lm_head.hi2v7blob")));

            if (is_lm_head) {
                static_bytes += std.mem.alignForward(usize, @as(usize, vocab_local) * cfg.hidden_size * @sizeOf(u16), 64) + 128;
            } else if (std.mem.endsWith(u8, e.name, ".w1.hi2blob") or std.mem.endsWith(u8, e.name, ".w3.hi2blob")) {
                if (!offload_moe) {
                    const eff_len = if (strip_legacy_i8) (raw_len * 9) / 16 else raw_len;
                    static_bytes += std.mem.alignForward(usize, eff_len / tp_world + 256 * 1024, 64);
                }
            } else if (std.mem.endsWith(u8, e.name, ".w2.hi2blob")) {
                if (!offload_moe) {
                    const eff_len = if (strip_legacy_i8) (raw_len * 9) / 16 else raw_len;
                    const scaled = (eff_len * @as(usize, tp_k_pad)) / inter_glob + 256 * 1024;
                    static_bytes += std.mem.alignForward(usize, scaled, 64);
                }
            } else if (std.mem.endsWith(u8, e.name, ".hi2v7blob")) {
                if (hi2_v7_pack.parseV7MoeExpertIdx(e.name)) |eid| {
                    if (!offload_moe and hi2_v7_pack.isV7ExpertOwned(eid, tp_world, tp_rank)) {
                        static_bytes += std.mem.alignForward(usize, raw_len + 1024, 256);
                    }
                } else {
                    // Size decoded FP16 (+ sym-I8 shadow) from exact HI2BLOB7 header dimensions.
                    const dec = try hi2_v7_pack.denseHi2V7DecodedBytes(stream, &e);
                    const is_embed_blob = std.mem.eql(u8, e.name, "model.llm.embed.hi2v7blob") or
                        std.mem.eql(u8, e.name, "embed_tokens.hi2v7blob");
                    static_bytes += dec.fp16_bytes;
                    if (!is_embed_blob) {
                        dense_i8_bytes += dec.i8_bytes;
                    }
                }
            } else if (is_v7 and hi2_v7_pack.isV7MoeEntry(e.name)) {
                const eid = hi2_v7_pack.parseV7MoeExpertIdx(e.name).?;
                if (!offload_moe and hi2_v7_pack.isV7ExpertOwned(eid, tp_world, tp_rank)) {
                    static_bytes += std.mem.alignForward(usize, raw_len, 64) + 128;
                }
            } else if (is_sharded_dense or std.mem.endsWith(u8, e.name, ".q_scale") or std.mem.endsWith(u8, e.name, ".rel_scale") or std.mem.endsWith(u8, e.name, ".k_conv_w") or std.mem.endsWith(u8, e.name, ".v_conv_w")) {
                static_bytes += std.mem.alignForward(usize, (raw_len + tp_world - 1) / tp_world + 8192, 64);
            } else if (is_v7 and (e.dtype == .bf16 or e.dtype == .f16)) {
                // Allow headroom for BF16/F16 -> F32 promotion and router F16 shadow.
                static_bytes += std.mem.alignForward(usize, raw_len * 2 + 128, 64);
                if (std.mem.startsWith(u8, e.name, "model.llm.layers.") or std.mem.startsWith(u8, e.name, "model.language_model.layers.")) {
                    dense_i8_bytes += std.mem.alignForward(usize, raw_len + 4096, 64);
                }
            } else {
                static_bytes += std.mem.alignForward(usize, raw_len, 64) + 128;
            }

            if (is_sharded_dense or is_msg_dense) {
                const rows: usize = if (e.ndim >= 2)
                    (if (e.ndim == 3) @intCast(e.shape[0] * e.shape[1]) else @intCast(e.shape[0]))
                else
                    1;
                const cols: usize = if (e.ndim >= 2) @intCast(e.shape[e.ndim - 1]) else 1;
                const tot_i8 = std.mem.alignForward(usize, rows * cols, 64) + std.mem.alignForward(usize, rows * @sizeOf(f32), 64) + 128;
                dense_i8_bytes += if (is_sharded_dense) ((tot_i8 + tp_world - 1) / tp_world + 4096) else tot_i8;
            } else if (std.mem.endsWith(u8, e.name, ".w_router")) {
                dense_i8_bytes += std.mem.alignForward(usize, @intCast(e.byte_len / 2), 64) + 64;
            }
        }
        const pager_bytes = PagerMod.KvConvPager.requiredArenaBytesWithHeads(kv_mode, num_seqs, blocks_per_visit, max_seq_len, nkv_loc);
        const expert_desc_bytes: usize = cfg.num_hidden_layers * 3 * n_exp * @sizeOf(abi.Hix2Hi2ExpertDesc) + 64 * 1024;
        const hi2_v7_scratch_bytes: usize = if (is_v7)
            std.mem.alignForward(usize, @max(@as(usize, cfg.hidden_size), inter_glob), 64) +
                64 +
                std.mem.alignForward(usize, @max(@as(usize, cfg.hidden_size), inter_glob) * @sizeOf(u16), 64) +
                std.mem.alignForward(usize, @max(2 * inter_glob, @as(usize, cfg.hidden_size)) * @sizeOf(f32), 64) +
                cfg.num_hidden_layers * 2 * (std.mem.alignForward(usize, n_exp * @sizeOf(abi.Hix2Hi2V7MoeExpertEntry), 64) + 64) +
                256
        else
            0;
        const scratch_bytes: usize = @as(usize, vocab_local) * @sizeOf(f32) * 2 + 48 * 1024 * 1024;
        return static_bytes + dense_i8_bytes + pager_bytes + expert_desc_bytes + hi2_v7_scratch_bytes + scratch_bytes;
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
    ) !MegaModel {
        return initFromPackShardedEx(allocator, device, 0, kind, pack_path, kv_mode, num_seqs, blocks_per_visit, max_seq_len, verify_sha256, 1, 0, 0, false);
    }

    pub fn initFromPackWithOffload(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
    ) !MegaModel {
        return initFromPackWithOffloadEx(allocator, device, kind, pack_path, kv_mode, num_seqs, blocks_per_visit, max_seq_len, verify_sha256, moe_prefill_fp16, moe_offload, moe_lookahead, false);
    }

    pub fn initFromPackWithOffloadEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
        host_embed: bool,
    ) !MegaModel {
        return initFromPackShardedWithOffloadEx(allocator, device, 0, kind, pack_path, kv_mode, num_seqs, blocks_per_visit, max_seq_len, verify_sha256, 1, 0, 0, moe_prefill_fp16, moe_offload, moe_lookahead, host_embed);
    }

    /// Streaming zero-copy VRAM loader from an aligned `.hix2pack` file produced by `--pack-model`,
    /// sliced for TP=N (validated by `Inkling2ShardingPlan`) directly from K-first `.hi2blob` and projection tensors.
    pub fn initFromPackSharded(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
    ) !MegaModel {
        return initFromPackShardedEx(allocator, device, dev_idx, kind, pack_path, kv_mode, num_seqs, blocks_per_visit, max_seq_len, verify_sha256, tp_world, tp_rank, p2p_state_va, false);
    }

    pub fn initFromPackShardedEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
    ) !MegaModel {
        return initFromPackShardedWithOffload(allocator, device, dev_idx, kind, pack_path, kv_mode, num_seqs, blocks_per_visit, max_seq_len, verify_sha256, tp_world, tp_rank, p2p_state_va, moe_prefill_fp16, null, true);
    }

    pub fn initFromPackShardedWithOffload(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
    ) !MegaModel {
        return initFromPackShardedWithOffloadEx(allocator, device, dev_idx, kind, pack_path, kv_mode, num_seqs, blocks_per_visit, max_seq_len, verify_sha256, tp_world, tp_rank, p2p_state_va, moe_prefill_fp16, moe_offload, moe_lookahead, false);
    }

    pub fn initFromPackShardedWithOffloadEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
        host_embed: bool,
    ) !MegaModel {
        return initFromPackShardedWithOffloadAndSharedEmbed(
            allocator,
            device,
            dev_idx,
            kind,
            pack_path,
            kv_mode,
            num_seqs,
            blocks_per_visit,
            max_seq_len,
            verify_sha256,
            tp_world,
            tp_rank,
            p2p_state_va,
            moe_prefill_fp16,
            moe_offload,
            moe_lookahead,
            host_embed,
            0,
        );
    }

    pub fn initFromPackShardedWithOffloadAndSharedEmbed(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        pack_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
        host_embed: bool,
        shared_embed_va: u64,
    ) !MegaModel {
        tp_policy.validateTpWorld(tp_world) catch return error.InvalidTpGeometry;
        if (tp_world > sharding.MAX_TP_WORLD or tp_rank >= tp_world) {
            return error.InvalidTpGeometry;
        }
        {
            var threaded = std.Io.Threaded.init_single_threaded;
            if (fitq2_loader.isFitq2Path(threaded.io(), pack_path)) {
                return initFromFitq2ShardedWithOffloadAndSharedEmbed(
                    allocator,
                    threaded.io(),
                    device,
                    dev_idx,
                    kind,
                    pack_path,
                    kv_mode,
                    num_seqs,
                    blocks_per_visit,
                    max_seq_len,
                    verify_sha256,
                    tp_world,
                    tp_rank,
                    p2p_state_va,
                    moe_prefill_fp16,
                    moe_offload,
                    moe_lookahead,
                    host_embed,
                    shared_embed_va,
                );
            }
        }
        var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, true, verify_sha256);
        defer stream.deinit();

        const meta = stream.header.meta;
        const H = cfg.hidden_size;
        const nh_glob = cfg.num_attention_heads;
        const nkv_glob = cfg.num_key_value_heads;
        const inter_glob: usize = if (meta.intermediate_size > 0) meta.intermediate_size else cfg.intermediate_size;
        const vocab_size: u32 = if (meta.vocab_size > 0) meta.vocab_size else cfg.vocab_size;
        const sh_plan = sharding.Inkling2ShardingPlan.initForKernelAbi(
            nh_glob,
            nkv_glob,
            @intCast(inter_glob),
            vocab_size,
            tp_world,
            tp_rank,
        ) catch return error.InvalidTpGeometry;
        const nh = sh_plan.numHeadsLocal();
        const nkv = sh_plan.numKvHeadsLocal();
        const inter: usize = sh_plan.interLocal();
        const D = cfg.head_dim;
        const q_ch_glob = nh_glob * D;
        const kv_ch_glob = nkv_glob * D;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const nh_sink_pad: usize = (nh + 3) & ~@as(usize, 3);
        const max_splits: u32 = 256;
        const expert_format = hi2_v7_pack.detectExpertFormat(&stream);
        const is_v7 = (expert_format == .hi2blob7_v7);
        if (is_v7 and moe_offload != null) return error.UnsupportedHi2V7Offload;
        const v7_moe_ep: bool = is_v7 and (tp_world > 1);
        const inter_moe: usize = hi2_v7_pack.interMoe(expert_format, @intCast(inter_glob), @intCast(inter), tp_world);
        const padded_vocab: u32 = if (!is_v7)
            @intCast((stream.getEntry("embed_tokens.weight") orelse return error.MissingEntry).shape[0])
        else
            try hi2_v7_pack.staticRowCount(
                allocator,
                &stream,
                true,
                "embed_tokens.weight",
                &.{ "model.llm.embed.weight", "model.language_model.embed_tokens.weight" },
                &.{ "model.llm.embed.hi2v7blob", "embed_tokens.hi2v7blob" },
            );
        const n_exp: usize = if (meta.n_experts > 0) meta.n_experts else cfg.n_routed_experts;
        if (v7_moe_ep and n_exp < tp_world) return error.InvalidTpGeometry;
        const has_split_w13: bool = (meta.flags & 4) != 0;
        const pack_single_copy: bool = (meta.flags & hix2pack.PACK_FLAG_SINGLE_COPY_MOE) != 0;

        const tp_p = sh_plan.inter_tp;
        const vocab_start: u32 = sh_plan.vocabStart();
        const vocab_local: u32 = sh_plan.vocabLocal();

        const arena_bytes = try computePackLlmArenaBytes(&stream, kv_mode, num_seqs, blocks_per_visit, max_seq_len, vocab_size, tp_world, tp_rank, tp_p.k_pad, vocab_local, nkv, !pack_single_copy, moe_offload != null, host_embed);
        var arena = try ArenaMod.VramArena.init(device, dev_idx, arena_bytes, kind);
        errdefer arena.deinit(device);

        var pager = try PagerMod.KvConvPager.initWithHeads(allocator, device, &arena, kv_mode, num_seqs, blocks_per_visit, max_seq_len, nkv);
        errdefer pager.deinit();

        const pkt_buf = try device.allocMem(dev_idx, @sizeOf(abi.Hix2StepPacket), .host_pinned);
        errdefer device.freeMem(pkt_buf);
        @memset(pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);

        const out_logits_host_buf = try device.allocMem(dev_idx, @as(usize, vocab_local) * @sizeOf(f32), .host_pinned);
        errdefer device.freeMem(out_logits_host_buf);
        @memset(out_logits_host_buf.host_ptr.?[0 .. @as(usize, vocab_local) * @sizeOf(f32)], 0);

        const taps_bf16_host_buf = try device.allocMem(dev_idx, NUM_TAPS * H * @sizeOf(u16), .host_pinned);
        errdefer device.freeMem(taps_bf16_host_buf);
        @memset(taps_bf16_host_buf.host_ptr.?[0 .. NUM_TAPS * H * @sizeOf(u16)], 0);

        var self = MegaModel{
            .allocator = allocator,
            .device = device,
            .arena = arena,
            .pager = pager,
            .pkt_buf = pkt_buf,
            .out_logits_host_buf = out_logits_host_buf,
            .taps_bf16_host_buf = taps_bf16_host_buf,
            .embed_table = &.{},
            .embed_norm_w = &.{},
            .final_ar_q = &.{},
            .final_norm_w = &.{},
            .lm_head_w = &.{},
            .experts = undefined,
            .packed_experts = undefined,
            .msg_queries = @splat(@as([]f32, &.{})),
            .layers = undefined,
            .layers_va = 0,
            .visits_va = 0,
            .visits_slice = .{ .va = 0, .offset = 0, .size = 0 },
            .experts_w13_va = 0,
            .experts_w2_va = 0,
            .embed_norm_w_va = 0,
            .is_real_weights = true,
            .has_host_weights = false,
            .has_split_w13 = has_split_w13,
            .expert_format = expert_format,
            .v7_moe_ep = v7_moe_ep,
            .moe_prefill_fp16 = moe_prefill_fp16,
            .vocab_size = vocab_size,
            .padded_vocab_size = padded_vocab,
            .expert_mod = @intCast(n_exp),
            .dev_idx = dev_idx,
            .mega_ctas = resolveMegaCtas(device.simdCount(dev_idx)),
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .inter_local = @intCast(inter),
            .inter_moe = @intCast(inter_moe),
            .tp_col_off = tp_p.col_off,
            .tp_act_off = tp_p.act_offset,
            .tp_k_pad = tp_p.k_pad,
            .vocab_start = vocab_start,
            .vocab_local = vocab_local,
            .max_tiles_dec_w1 = 1,
            .max_tiles_dec_w2 = 1,
            .max_tiles_a8_w1 = 1,
            .max_tiles_a8_w2 = 1,
            .state_slice = undefined,
            .barrier_ctr_slice = undefined,
            .barrier_gen_slice = undefined,
            .out_logits_slice = undefined,
            .taps_bf16_slice = undefined,
            .layer_vas = undefined,
            .embed_table_va = 0,
            .final_ar_q_va = 0,
            .final_norm_w_va = 0,
            .lm_head_w_va = 0,
            .msg_query_vas = undefined,
            .state_struct = undefined,
            .visit_descs = undefined,
            .layer_descs = undefined,
            .host_embed = host_embed,
            .host_embed_buf = null,
        };

        errdefer {
            for (&self.hi2_v7_w13) |*sl| {
                if (sl.len > 0) {
                    allocator.free(sl.*);
                    sl.* = &.{};
                }
            }
            for (&self.hi2_v7_w2) |*sl| {
                if (sl.len > 0) {
                    allocator.free(sl.*);
                    sl.* = &.{};
                }
            }
        }
        errdefer if (self.host_embed_buf) |hb| {
            device.freeMem(hb);
            self.host_embed_buf = null;
        };
        if (host_embed) {
            if (shared_embed_va != 0) {
                self.embed_table_va = shared_embed_va;
            } else if (!is_v7) {
                const emb_ent = stream.getEntry("embed_tokens.weight") orelse return error.MissingEntry;
                const emb_len: usize = @intCast(emb_ent.byte_len);
                const aligned_emb = std.mem.alignForward(usize, @max(emb_len, 64), 4096);
                const hbuf = try device.allocMem(dev_idx, aligned_emb, .host_pinned);
                self.host_embed_buf = hbuf;
                if (hbuf.host_ptr) |hp| {
                    if (emb_len > 0) try stream.readEntryInto(emb_ent, hp[0..emb_len]);
                    if (aligned_emb > emb_len) @memset(hp[emb_len..aligned_emb], 0);
                    if (stream.drop_page_cache) stream.dropEntryPageCache(emb_ent);
                } else {
                    const emb_bytes = try stream.readEntryAlloc(allocator, "embed_tokens.weight");
                    defer allocator.free(emb_bytes);
                    try device.copyH2D(hbuf, 0, emb_bytes);
                }
                self.embed_table_va = hbuf.va;
            } else {
                const emb_bytes = try hi2_v7_pack.readStaticAsF16(
                    allocator,
                    &stream,
                    true,
                    "embed_tokens.weight",
                    &.{ "model.llm.embed.weight", "model.language_model.embed_tokens.weight" },
                    &.{ "model.llm.embed.hi2v7blob", "embed_tokens.hi2v7blob" },
                    padded_vocab,
                    H,
                );
                defer allocator.free(emb_bytes);
                const aligned_emb = std.mem.alignForward(usize, @max(emb_bytes.len, 64), 4096);
                const hbuf = try device.allocMem(dev_idx, aligned_emb, .host_pinned);
                self.host_embed_buf = hbuf;
                if (hbuf.host_ptr) |hp| {
                    if (emb_bytes.len > 0) @memcpy(hp[0..emb_bytes.len], emb_bytes);
                    if (aligned_emb > emb_bytes.len) @memset(hp[emb_bytes.len..aligned_emb], 0);
                } else {
                    try device.copyH2D(hbuf, 0, emb_bytes);
                }
                self.embed_table_va = hbuf.va;
            }
        } else if (!is_v7) {
            self.embed_table_va = try self.uploadStreamEntry(&stream, "embed_tokens.weight");
        } else {
            const emb_bytes = try hi2_v7_pack.readStaticAsF16(
                allocator,
                &stream,
                true,
                "embed_tokens.weight",
                &.{ "model.llm.embed.weight", "model.language_model.embed_tokens.weight" },
                &.{ "model.llm.embed.hi2v7blob", "embed_tokens.hi2v7blob" },
                padded_vocab,
                H,
            );
            defer allocator.free(emb_bytes);
            self.embed_table_va = (try self.arena.allocUpload(device, emb_bytes, 64)).va;
        }
        if (!is_v7) {
            self.embed_norm_w_va = try self.uploadStreamEntry(&stream, "embed_norm.weight");
            self.final_norm_w_va = try self.uploadStreamEntry(&stream, "norm.weight");
            self.final_ar_q_va = try self.uploadStreamEntry(&stream, "final_ar_q");
            self.lm_head_w_va = try self.uploadStreamSliceBytes(
                &stream,
                "lm_head.weight",
                @as(usize, vocab_start) * H * @sizeOf(u16),
                @as(usize, vocab_local) * H * @sizeOf(u16),
                @as(usize, vocab_size) * H * @sizeOf(u16),
            );
        } else {
            const en_b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, "embed_norm.weight", &.{ "model.llm.embed_norm.weight", "model.language_model.embed_tokens.embed_norm.weight" });
            defer allocator.free(en_b);
            self.embed_norm_w_va = (try self.arena.allocUpload(device, en_b, 64)).va;
            const fn_b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, "norm.weight", &.{ "model.llm.norm.weight", "model.language_model.norm.weight" });
            defer allocator.free(fn_b);
            self.final_norm_w_va = (try self.arena.allocUpload(device, fn_b, 64)).va;
            const faq_b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, "final_ar_q", &.{ "model.llm.attn_res.output_query", "model.language_model.final_input.query" });
            defer allocator.free(faq_b);
            self.final_ar_q_va = (try self.arena.allocUpload(device, faq_b, 64)).va;
            const lm_b = try hi2_v7_pack.readStaticAsF16(
                allocator,
                &stream,
                true,
                "lm_head.weight",
                &.{"model.llm.unembed.weight"},
                &.{ "model.llm.unembed.hi2v7blob", "lm_head.hi2v7blob" },
                vocab_size,
                H,
            );
            defer allocator.free(lm_b);
            const lm_off = @as(usize, vocab_start) * H * @sizeOf(u16);
            const lm_len = @as(usize, vocab_local) * H * @sizeOf(u16);
            if (lm_b.len != @as(usize, vocab_size) * H * @sizeOf(u16) or lm_off + lm_len > lm_b.len) {
                return hi2_v7_pack.failShapeMismatchDetail("lm_head.weight/model.llm.unembed", "expected {d} bytes (slice {d}+{d}), got {d}", .{ @as(usize, vocab_size) * H * @sizeOf(u16), lm_off, lm_len, lm_b.len });
            }
            self.lm_head_w_va = (try self.arena.allocUpload(device, lm_b[lm_off..][0..lm_len], 64)).va;
        }

        {
            const mq_bytes: []u8 = if (!is_v7)
                try stream.readEntryAlloc(allocator, "msg_queries")
            else blk_mq: {
                const n_loop = cfg.loop_end - cfg.loop_start;
                const row_bytes = H * @sizeOf(f32);
                const cp_q_opt = hi2_v7_pack.resolveStaticEntry(&stream, true, "msg_queries", &.{"model.llm.middle_cycle_cross_pass_queries"});
                const cp_kv_opt = hi2_v7_pack.resolveStaticEntry(&stream, true, "middle_cycle_cross_pass_kv_queries", &.{"model.llm.middle_cycle_cross_pass_kv_queries"});
                if (cp_q_opt != null and cp_kv_opt != null) {
                    const cp_q = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, "middle_cycle_cross_pass_queries", &.{"model.llm.middle_cycle_cross_pass_queries"});
                    defer allocator.free(cp_q);
                    const cp_kv = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, "middle_cycle_cross_pass_kv_queries", &.{"model.llm.middle_cycle_cross_pass_kv_queries"});
                    defer allocator.free(cp_kv);
                    if (cp_q.len != n_loop * 2 * row_bytes) {
                        return hi2_v7_pack.failShapeMismatch("model.llm.middle_cycle_cross_pass_queries", n_loop * 2 * row_bytes, cp_q.len);
                    }
                    if (cp_kv.len != n_loop * 2 * row_bytes) {
                        return hi2_v7_pack.failShapeMismatch("model.llm.middle_cycle_cross_pass_kv_queries", n_loop * 2 * row_bytes, cp_kv.len);
                    }
                    const out_mq = try allocator.alloc(u8, n_loop * 4 * row_bytes);
                    for (0..n_loop) |jo| {
                        const dst = out_mq[jo * 4 * row_bytes ..];
                        @memcpy(dst[0 * row_bytes ..][0..row_bytes], cp_q[(2 * jo + 0) * row_bytes ..][0..row_bytes]); // m_q
                        @memcpy(dst[1 * row_bytes ..][0..row_bytes], cp_kv[(2 * jo + 0) * row_bytes ..][0..row_bytes]); // m_k
                        @memcpy(dst[2 * row_bytes ..][0..row_bytes], cp_kv[(2 * jo + 1) * row_bytes ..][0..row_bytes]); // m_v
                        @memcpy(dst[3 * row_bytes ..][0..row_bytes], cp_q[(2 * jo + 1) * row_bytes ..][0..row_bytes]); // m_m
                    }
                    break :blk_mq out_mq;
                }
                break :blk_mq try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, "msg_queries", &.{ "model.llm.middle_cycle_cross_pass_queries", "model.language_model.message_input.query" });
            };
            defer allocator.free(mq_bytes);
            const per_mq = 4 * H * @sizeOf(f32);
            if (mq_bytes.len != (cfg.loop_end - cfg.loop_start) * per_mq) {
                return hi2_v7_pack.failShapeMismatch("msg_queries", (cfg.loop_end - cfg.loop_start) * per_mq, mq_bytes.len);
            }
            for (0..(cfg.loop_end - cfg.loop_start)) |i| {
                self.msg_query_vas[i] = (try self.arena.allocUpload(device, mq_bytes[i * per_mq ..][0..per_mq], 64)).va;
            }
        }

        if (is_v7) {
            const x_i8_bytes = std.mem.alignForward(usize, @max(H, inter_moe), 64);
            const x_clean_bytes = std.mem.alignForward(usize, @max(H, inter_moe) * @sizeOf(u16), 64);
            const f32_bytes = std.mem.alignForward(usize, @max(2 * inter_moe, H) * @sizeOf(f32), 64);
            self.hi2_v7_x_i8_va = (try self.arena.alloc(x_i8_bytes, 64)).va;
            self.hi2_v7_x_sc_va = (try self.arena.alloc(64, 64)).va;
            self.hi2_v7_x_clean_va = (try self.arena.alloc(x_clean_bytes, 64)).va;
            self.hi2_v7_f32_scratch_va = (try self.arena.alloc(f32_bytes, 64)).va;
            self.hi2_v7_f32_scratch_bytes = f32_bytes;
        }

        const desc_buf = try allocator.alloc(abi.Hix2Hi2ExpertDesc, n_exp);
        defer allocator.free(desc_buf);
        var offload_w1_blobs: [cfg.num_hidden_layers][]align(64) u8 = @splat(&.{});
        defer for (offload_w1_blobs) |b| if (b.len > 0) allocator.free(b);
        var offload_w3_blobs: [cfg.num_hidden_layers][]align(64) u8 = @splat(&.{});
        defer for (offload_w3_blobs) |b| if (b.len > 0) allocator.free(b);
        var offload_w2_blobs: [cfg.num_hidden_layers][]align(64) u8 = @splat(&.{});
        defer for (offload_w2_blobs) |b| if (b.len > 0) allocator.free(b);
        var offload_w1_slices: [cfg.num_hidden_layers]ArenaMod.VramSlice = undefined;
        var offload_w3_slices: [cfg.num_hidden_layers]ArenaMod.VramSlice = undefined;
        var offload_w2_slices: [cfg.num_hidden_layers]ArenaMod.VramSlice = undefined;
        var kbuf: [128]u8 = undefined;

        for (0..cfg.num_hidden_layers) |l| {
            const is_sliding = cfg.isSlidingLayer(@intCast(l));
            const is_boundary = cfg.isBlockBoundary(@intCast(l));
            const is_loop = cfg.isLoopLayer(@intCast(l));

            const attn_ar_q_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.attn_ar_q", .{l}))
            else blk_aq: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var a2: [128]u8 = undefined;
                const alts = if (l > 0)
                    [_][]const u8{
                        try std.fmt.bufPrint(&a0, "model.llm.attn_res.attn_queries.{d}", .{l - 1}),
                        try std.fmt.bufPrint(&a1, "model.llm.layers.{d}.attn_res.attn_query", .{l}),
                        try std.fmt.bufPrint(&a2, "model.language_model.layers.{d}.attention_input.query", .{l}),
                    }
                else
                    [_][]const u8{
                        try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn_res.attn_query", .{l}),
                        try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.attention_input.query", .{l}),
                        "",
                    };
                if (l == 0 and hi2_v7_pack.resolveStaticEntry(&stream, true, "L0.attn_ar_q", &alts) == null) {
                    const z = try allocator.alloc(u8, H * @sizeOf(f32));
                    defer allocator.free(z);
                    @memset(z, 0);
                    break :blk_aq (try self.arena.allocUpload(device, z, 64)).va;
                }
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.attn_ar_q", .{l}), &alts);
                defer allocator.free(b);
                break :blk_aq (try self.arena.allocUpload(device, b, 64)).va;
            };
            const mlp_ar_q_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_ar_q", .{l}))
            else blk_mq: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var a2: [128]u8 = undefined;
                const alts = [_][]const u8{
                    try std.fmt.bufPrint(&a0, "model.llm.attn_res.mlp_queries.{d}", .{l}),
                    try std.fmt.bufPrint(&a1, "model.llm.layers.{d}.attn_res.mlp_query", .{l}),
                    try std.fmt.bufPrint(&a2, "model.language_model.layers.{d}.mlp_input.query", .{l}),
                };
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_ar_q", .{l}), &alts);
                defer allocator.free(b);
                break :blk_mq (try self.arena.allocUpload(device, b, 64)).va;
            };
            const attn_norm_w_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.attn_norm_w", .{l}))
            else blk_an: {
                if (is_sliding) {
                    var a0: [128]u8 = undefined;
                    var a1: [128]u8 = undefined;
                    const alts = [_][]const u8{
                        try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn_norm.weight", .{l}),
                        try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.input_layernorm.weight", .{l}),
                    };
                    const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.attn_norm_w", .{l}), &alts);
                    defer allocator.free(b);
                    break :blk_an (try self.arena.allocUpload(device, b, 64)).va;
                }
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var a2: [128]u8 = undefined;
                var b0: [128]u8 = undefined;
                var b1: [128]u8 = undefined;
                var b2: [128]u8 = undefined;
                const g0 = [_][]const u8{
                    try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.q_input_norm.weight", .{l}),
                    try std.fmt.bufPrint(&a1, "model.llm.layers.{d}.k_input_norm.weight", .{l}),
                    try std.fmt.bufPrint(&a2, "model.llm.layers.{d}.v_input_norm.weight", .{l}),
                };
                const g1 = [_][]const u8{
                    try std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.q_input_layernorm.weight", .{l}),
                    try std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.k_input_layernorm.weight", .{l}),
                    try std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.v_input_layernorm.weight", .{l}),
                };
                const b = try hi2_v7_pack.readStaticStackedAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.attn_norm_w", .{l}), &.{ &g0, &g1 });
                defer allocator.free(b);
                break :blk_an (try self.arena.allocUpload(device, b, 64)).va;
            };
            const post_attn_norm_w_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.post_attn_norm_w", .{l}))
            else blk_pan: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const alts = [_][]const u8{
                    try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.mlp_norm.weight", .{l}),
                    try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{l}),
                };
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.post_attn_norm_w", .{l}), &alts);
                defer allocator.free(b);
                break :blk_pan (try self.arena.allocUpload(device, b, 64)).va;
            };

            var qkv_wd_va: u64 = 0;
            var qkv_wf_va: u64 = 0;
            var qkv_wg_va: u64 = 0;
            var mlp_wd_va: u64 = 0;
            var mlp_wf_va: u64 = 0;
            var mlp_wg_va: u64 = 0;
            var qkv_wd_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            var qkv_wf_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            var qkv_wg_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            var mlp_wd_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            var mlp_wf_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            var mlp_wg_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            if (is_loop) {
                if (!is_v7) {
                    const r1 = try self.uploadStreamDenseSymI8F16(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wd", .{l}), 3 * cfg.loop_gate_rank, 2 * H);
                    qkv_wd_va = r1.fp16_va;
                    qkv_wd_i8 = r1.i8s;
                    const r2 = try self.uploadStreamDenseSymI8F32(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wf", .{l}), 3 * H, cfg.loop_gate_rank);
                    qkv_wf_va = r2.f32_va;
                    qkv_wf_i8 = r2.i8s;
                    const r3 = try self.uploadStreamDenseSymI8F32(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wg", .{l}), 3 * H, cfg.loop_gate_rank);
                    qkv_wg_va = r3.f32_va;
                    qkv_wg_i8 = r3.i8s;
                    const r4 = try self.uploadStreamDenseSymI8F16(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wd", .{l}), cfg.loop_gate_rank, 2 * H);
                    mlp_wd_va = r4.fp16_va;
                    mlp_wd_i8 = r4.i8s;
                    const r5 = try self.uploadStreamDenseSymI8F32(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wf", .{l}), H, cfg.loop_gate_rank);
                    mlp_wf_va = r5.f32_va;
                    mlp_wf_i8 = r5.i8s;
                    const r6 = try self.uploadStreamDenseSymI8F32(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wg", .{l}), H, cfg.loop_gate_rank);
                    mlp_wg_va = r6.f32_va;
                    mlp_wg_i8 = r6.i8s;
                } else {
                    var a0: [128]u8 = undefined;
                    var a1: [128]u8 = undefined;
                    var a2: [128]u8 = undefined;
                    var a3: [128]u8 = undefined;
                    var a4: [128]u8 = undefined;
                    var a5: [128]u8 = undefined;
                    const g_wd_llm = [_][]const u8{
                        try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.controllers.attn.down_weight", .{l}),
                        try std.fmt.bufPrint(&a1, "model.llm.layers.{d}.controllers.k.down_weight", .{l}),
                        try std.fmt.bufPrint(&a2, "model.llm.layers.{d}.controllers.v.down_weight", .{l}),
                    };
                    const g_wd_hf = [_][]const u8{
                        try std.fmt.bufPrint(&a3, "model.language_model.layers.{d}.q_message_gate.down_proj.weight", .{l}),
                        try std.fmt.bufPrint(&a4, "model.language_model.layers.{d}.k_message_gate.down_proj.weight", .{l}),
                        try std.fmt.bufPrint(&a5, "model.language_model.layers.{d}.v_message_gate.down_proj.weight", .{l}),
                    };
                    const b1 = try hi2_v7_pack.readStaticStackedAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wd", .{l}), &.{ &g_wd_llm, &g_wd_hf }, cfg.loop_gate_rank, 2 * H);
                    defer allocator.free(b1);
                    const r1 = try self.uploadDenseSymI8F16Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wd", .{l}), b1, 3 * cfg.loop_gate_rank, 2 * H);
                    qkv_wd_va = r1.fp16_va;
                    qkv_wd_i8 = r1.i8s;
                    const g_wf_llm = [_][]const u8{
                        try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.controllers.attn.forget_weight", .{l}),
                        try std.fmt.bufPrint(&a1, "model.llm.layers.{d}.controllers.k.forget_weight", .{l}),
                        try std.fmt.bufPrint(&a2, "model.llm.layers.{d}.controllers.v.forget_weight", .{l}),
                    };
                    const g_wf_hf = [_][]const u8{
                        try std.fmt.bufPrint(&a3, "model.language_model.layers.{d}.q_message_gate.forget_gate_proj.weight", .{l}),
                        try std.fmt.bufPrint(&a4, "model.language_model.layers.{d}.k_message_gate.forget_gate_proj.weight", .{l}),
                        try std.fmt.bufPrint(&a5, "model.language_model.layers.{d}.v_message_gate.forget_gate_proj.weight", .{l}),
                    };
                    const b2 = try hi2_v7_pack.readStaticStackedAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wf", .{l}), &.{ &g_wf_llm, &g_wf_hf });
                    defer allocator.free(b2);
                    const r2 = try self.uploadDenseSymI8F32Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wf", .{l}), b2, 3 * H, cfg.loop_gate_rank);
                    qkv_wf_va = r2.f32_va;
                    qkv_wf_i8 = r2.i8s;
                    const g_wg_llm = [_][]const u8{
                        try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.controllers.attn.gain_weight", .{l}),
                        try std.fmt.bufPrint(&a1, "model.llm.layers.{d}.controllers.k.gain_weight", .{l}),
                        try std.fmt.bufPrint(&a2, "model.llm.layers.{d}.controllers.v.gain_weight", .{l}),
                    };
                    const g_wg_hf = [_][]const u8{
                        try std.fmt.bufPrint(&a3, "model.language_model.layers.{d}.q_message_gate.message_gate_proj.weight", .{l}),
                        try std.fmt.bufPrint(&a4, "model.language_model.layers.{d}.k_message_gate.message_gate_proj.weight", .{l}),
                        try std.fmt.bufPrint(&a5, "model.language_model.layers.{d}.v_message_gate.message_gate_proj.weight", .{l}),
                    };
                    const b3 = try hi2_v7_pack.readStaticStackedAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wg", .{l}), &.{ &g_wg_llm, &g_wg_hf });
                    defer allocator.free(b3);
                    const r3 = try self.uploadDenseSymI8F32Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.qkv_msg_wg", .{l}), b3, 3 * H, cfg.loop_gate_rank);
                    qkv_wg_va = r3.f32_va;
                    qkv_wg_i8 = r3.i8s;
                    const b4 = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wd", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.controllers.mlp.down_weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.mlp_message_gate.down_proj.weight", .{l}) }, &.{}, cfg.loop_gate_rank, 2 * H);
                    defer allocator.free(b4);
                    const r4 = try self.uploadDenseSymI8F16Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wd", .{l}), b4, cfg.loop_gate_rank, 2 * H);
                    mlp_wd_va = r4.fp16_va;
                    mlp_wd_i8 = r4.i8s;
                    const b5 = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wf", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.controllers.mlp.forget_weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.mlp_message_gate.forget_gate_proj.weight", .{l}) });
                    defer allocator.free(b5);
                    const r5 = try self.uploadDenseSymI8F32Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wf", .{l}), b5, H, cfg.loop_gate_rank);
                    mlp_wf_va = r5.f32_va;
                    mlp_wf_i8 = r5.i8s;
                    const b6 = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wg", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.controllers.mlp.gain_weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.mlp_message_gate.message_gate_proj.weight", .{l}) });
                    defer allocator.free(b6);
                    const r6 = try self.uploadDenseSymI8F32Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.mlp_msg_wg", .{l}), b6, H, cfg.loop_gate_rank);
                    mlp_wg_va = r6.f32_va;
                    mlp_wg_i8 = r6.i8s;
                }
            }

            const q_up = if (!is_v7)
                try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_q", .{l}), q_ch_glob, tp_rank * q_ch, q_ch, q_ch, H)
            else blk_q: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var ba0: [128]u8 = undefined;
                var ba1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_q", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.wq_du.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.q_proj.linear.weight", .{l}) }, &.{ try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.wq_du.hi2v7blob", .{l}), try std.fmt.bufPrint(&ba1, "L{d}.w_q.hi2v7blob", .{l}) }, q_ch_glob, H);
                defer allocator.free(b);
                break :blk_q try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_q", .{l}), b, q_ch_glob, tp_rank * q_ch, q_ch, q_ch, H);
            };
            const k_up = if (!is_v7)
                try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_k", .{l}), kv_ch_glob, tp_rank * kv_ch, kv_ch, kv_ch, H)
            else blk_k: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var ba0: [128]u8 = undefined;
                var ba1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_k", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.wk_dv.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.k_proj.linear.weight", .{l}) }, &.{ try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.wk_dv.hi2v7blob", .{l}), try std.fmt.bufPrint(&ba1, "L{d}.w_k.hi2v7blob", .{l}) }, kv_ch_glob, H);
                defer allocator.free(b);
                break :blk_k try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_k", .{l}), b, kv_ch_glob, tp_rank * kv_ch, kv_ch, kv_ch, H);
            };
            const v_up = if (!is_v7)
                try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_v", .{l}), kv_ch_glob, tp_rank * kv_ch, kv_ch, kv_ch, H)
            else blk_v: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var ba0: [128]u8 = undefined;
                var ba1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_v", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.wv_dv.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.v_proj.linear.weight", .{l}) }, &.{ try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.wv_dv.hi2v7blob", .{l}), try std.fmt.bufPrint(&ba1, "L{d}.w_v.hi2v7blob", .{l}) }, kv_ch_glob, H);
                defer allocator.free(b);
                break :blk_v try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_v", .{l}), b, kv_ch_glob, tp_rank * kv_ch, kv_ch, kv_ch, H);
            };
            const gate_up = if (!is_v7)
                try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_gate", .{l}), q_ch_glob, tp_rank * q_ch, q_ch, q_ch, H)
            else blk_g: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var ba0: [128]u8 = undefined;
                var ba1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_gate", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.gate_attn.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.o_proj.gate_proj.weight", .{l}) }, &.{ try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.gate_attn.hi2v7blob", .{l}), try std.fmt.bufPrint(&ba1, "L{d}.w_gate.hi2v7blob", .{l}) }, q_ch_glob, H);
                defer allocator.free(b);
                break :blk_g try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_gate", .{l}), b, q_ch_glob, tp_rank * q_ch, q_ch, q_ch, H);
            };
            const rel_up = if (!is_v7)
                try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_rel", .{l}), nh_glob * cfg.d_rel, tp_rank * nh * cfg.d_rel, nh * cfg.d_rel, nh * cfg.d_rel, H)
            else blk_r: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var ba0: [128]u8 = undefined;
                var ba1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_rel", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.wr_du.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.relative_position_bias.linear.weight", .{l}) }, &.{ try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.wr_du.hi2v7blob", .{l}), try std.fmt.bufPrint(&ba1, "L{d}.w_rel.hi2v7blob", .{l}) }, nh_glob * cfg.d_rel, H);
                defer allocator.free(b);
                break :blk_r try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_rel", .{l}), b, nh_glob * cfg.d_rel, tp_rank * nh * cfg.d_rel, nh * cfg.d_rel, nh * cfg.d_rel, H);
            };
            const sink_up = if (!is_v7)
                try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_sink", .{l}), nh_glob, tp_rank * nh, nh, nh_sink_pad, H)
            else blk_s: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var ba0: [128]u8 = undefined;
                var ba1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_sink", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.sink_proj.weight", .{l}) }, &.{ try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.attn_sink_proj.hi2v7blob", .{l}), try std.fmt.bufPrint(&ba1, "L{d}.w_sink.hi2v7blob", .{l}) }, nh_glob, H);
                defer allocator.free(b);
                break :blk_s try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_sink", .{l}), b, nh_glob, tp_rank * nh, nh, nh_sink_pad, H);
            };
            const o_up = if (!is_v7)
                try self.uploadStreamColSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_o", .{l}), H, q_ch_glob, tp_rank * q_ch, q_ch)
            else blk_o: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                var ba0: [128]u8 = undefined;
                var ba1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_o", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.wo_ud.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.o_proj.linear.weight", .{l}) }, &.{ try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.wo_ud.hi2v7blob", .{l}), try std.fmt.bufPrint(&ba1, "L{d}.w_o.hi2v7blob", .{l}) }, H, q_ch_glob);
                defer allocator.free(b);
                break :blk_o try self.uploadColSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_o", .{l}), b, H, q_ch_glob, tp_rank * q_ch, q_ch);
            };

            var dk_va: u64 = 0;
            var dv_va: u64 = 0;
            var dk_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            var dv_i8: DenseSymI8Vas = .{ .w_va = 0, .scale_va = 0 };
            if (!is_sliding) {
                const dk_up = if (!is_v7)
                    try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_dyn_k", .{l}), nkv_glob * 4, tp_rank * nkv * 4, nkv * 4, nkv * 4, H)
                else blk_dk: {
                    var a0: [128]u8 = undefined;
                    var a1: [128]u8 = undefined;
                    var ba0: [128]u8 = undefined;
                    const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_dyn_k", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.k_proj.sconv.weight_proj.weight", .{l}) }, &.{try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.k_sconv.hi2v7blob", .{l})}, nkv_glob * 4, H);
                    defer allocator.free(b);
                    break :blk_dk try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_dyn_k", .{l}), b, nkv_glob * 4, tp_rank * nkv * 4, nkv * 4, nkv * 4, H);
                };
                dk_va = dk_up.fp16_va;
                dk_i8 = dk_up.i8s;
                const dv_up = if (!is_v7)
                    try self.uploadStreamRowSliceU16SymI8(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.w_dyn_v", .{l}), nkv_glob * 4, tp_rank * nkv * 4, nkv * 4, nkv * 4, H)
                else blk_dv: {
                    var a0: [128]u8 = undefined;
                    var a1: [128]u8 = undefined;
                    var ba0: [128]u8 = undefined;
                    const b = try hi2_v7_pack.readStaticAsF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_dyn_v", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.v_proj.sconv.weight_proj.weight", .{l}) }, &.{try std.fmt.bufPrint(&ba0, "model.llm.layers.{d}.attn.v_sconv.hi2v7blob", .{l})}, nkv_glob * 4, H);
                    defer allocator.free(b);
                    break :blk_dv try self.uploadRowSliceU16SymI8Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.w_dyn_v", .{l}), b, nkv_glob * 4, tp_rank * nkv * 4, nkv * 4, nkv * 4, H);
                };
                dv_va = dv_up.fp16_va;
                dv_i8 = dv_up.i8s;
            }

            const q_scale_va = if (!is_v7)
                try self.uploadStreamSliceBytes(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.q_scale", .{l}), tp_rank * q_ch * @sizeOf(f32), q_ch * @sizeOf(f32), q_ch_glob * @sizeOf(f32))
            else blk_qs: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.q_scale", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.q_proj.norm.scale", .{l}) });
                defer allocator.free(b);
                const off = tp_rank * q_ch * @sizeOf(f32);
                const len = q_ch * @sizeOf(f32);
                if (b.len != q_ch_glob * @sizeOf(f32) or off + len > b.len) {
                    return hi2_v7_pack.failShapeMismatchDetail(try std.fmt.bufPrint(&kbuf, "L{d}.q_scale", .{l}), "expected {d} bytes (slice {d}+{d}), got {d}", .{ q_ch_glob * @sizeOf(f32), off, len, b.len });
                }
                break :blk_qs (try self.arena.allocUpload(device, b[off..][0..len], 64)).va;
            };
            const rel_scale_va = if (!is_v7)
                try self.uploadStreamSliceBytes(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.rel_scale", .{l}), tp_rank * nh * cfg.d_rel * @sizeOf(f32), nh * cfg.d_rel * @sizeOf(f32), nh_glob * cfg.d_rel * @sizeOf(f32))
            else blk_rs: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.rel_scale", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.relative_position_bias.norm.scale", .{l}) });
                defer allocator.free(b);
                const off = tp_rank * nh * cfg.d_rel * @sizeOf(f32);
                const len = nh * cfg.d_rel * @sizeOf(f32);
                if (b.len != nh_glob * cfg.d_rel * @sizeOf(f32) or off + len > b.len) {
                    return hi2_v7_pack.failShapeMismatchDetail(try std.fmt.bufPrint(&kbuf, "L{d}.rel_scale", .{l}), "expected {d} bytes (slice {d}+{d}), got {d}", .{ nh_glob * cfg.d_rel * @sizeOf(f32), off, len, b.len });
                }
                break :blk_rs (try self.arena.allocUpload(device, b[off..][0..len], 64)).va;
            };
            const rel_proj_t_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.rel_proj_t", .{l}))
            else blk_rpt: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticRelProjTransposedF16(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.rel_proj_t", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.relative_position_bias.proj", .{l}) }, cfg.d_rel, cfg.rel_extent);
                defer allocator.free(b);
                break :blk_rpt (try self.arena.allocUpload(device, b, 64)).va;
            };
            const k_conv_w_va = if (!is_v7)
                try self.uploadStreamHeadConvF32(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.k_conv_w", .{l}), kv_ch_glob, tp_rank * kv_ch, kv_ch, is_sliding)
            else blk_kc: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const alts = if (is_sliding)
                    [_][]const u8{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.k_sconv.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.k_proj.sconv.conv1d.weight", .{l}) }
                else
                    [_][]const u8{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.k_sconv.static_w", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.k_proj.sconv.static_weight", .{l}) };
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.k_conv_w", .{l}), &alts);
                defer allocator.free(b);
                break :blk_kc try self.uploadHeadConvF32Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.k_conv_w", .{l}), b, kv_ch_glob, tp_rank * kv_ch, kv_ch, is_sliding);
            };
            const v_conv_w_va = if (!is_v7)
                try self.uploadStreamHeadConvF32(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.v_conv_w", .{l}), kv_ch_glob, tp_rank * kv_ch, kv_ch, is_sliding)
            else blk_vc: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const alts = if (is_sliding)
                    [_][]const u8{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.v_sconv.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.v_proj.sconv.conv1d.weight", .{l}) }
                else
                    [_][]const u8{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn.v_sconv.static_w", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.self_attn.v_proj.sconv.static_weight", .{l}) };
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.v_conv_w", .{l}), &alts);
                defer allocator.free(b);
                break :blk_vc try self.uploadHeadConvF32Bytes(try std.fmt.bufPrint(&kbuf, "L{d}.v_conv_w", .{l}), b, kv_ch_glob, tp_rank * kv_ch, kv_ch, is_sliding);
            };
            const post_attn_conv_w_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.post_attn_conv_w", .{l}))
            else blk_pac: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.post_attn_conv_w", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.attn_sconv.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.post_attention_convolution.conv1d.weight", .{l}) });
                defer allocator.free(b);
                break :blk_pac (try self.arena.allocUpload(device, b, 64)).va;
            };
            const post_mlp_conv_w_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.post_mlp_conv_w", .{l}))
            else blk_pmc: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.post_mlp_conv_w", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.mlp_sconv.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.post_mlp_convolution.conv1d.weight", .{l}) });
                defer allocator.free(b);
                break :blk_pmc (try self.arena.allocUpload(device, b, 64)).va;
            };

            const w_router_bytes = if (!is_v7)
                try stream.readEntryAlloc(allocator, try std.fmt.bufPrint(&kbuf, "L{d}.w_router", .{l}))
            else blk_wr: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                break :blk_wr try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.w_router", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.mlp.gate.weight", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.mlp.gate.weight", .{l}) });
            };
            defer allocator.free(w_router_bytes);
            const w_router_f32 = std.mem.bytesAsSlice(f32, w_router_bytes);
            if (w_router_f32.len != n_exp * H) {
                return hi2_v7_pack.failShapeMismatchDetail(try std.fmt.bufPrint(&kbuf, "L{d}.w_router", .{l}), "expected {d}x{d} ({d} f32 elems), got {d}", .{ n_exp, H, n_exp * H, w_router_f32.len });
            }
            const w_router_va = (try self.arena.allocUpload(device, w_router_bytes, 64)).va;
            const w_router_f16 = try allocator.alloc(u16, n_exp * H);
            defer allocator.free(w_router_f16);
            for (w_router_f32, 0..) |rv, ri| {
                w_router_f16[ri] = @bitCast(@as(f16, @floatCast(rv)));
            }
            const w_router_f16_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(w_router_f16), 64)).va;
            const router_bias_va = if (!is_v7)
                try self.uploadStreamEntry(&stream, try std.fmt.bufPrint(&kbuf, "L{d}.router_bias", .{l}))
            else blk_rb: {
                var a0: [128]u8 = undefined;
                var a1: [128]u8 = undefined;
                const b = try hi2_v7_pack.readStaticAsF32(allocator, &stream, true, try std.fmt.bufPrint(&kbuf, "L{d}.router_bias", .{l}), &.{ try std.fmt.bufPrint(&a0, "model.llm.layers.{d}.mlp.gate.bias", .{l}), try std.fmt.bufPrint(&a1, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{l}) });
                defer allocator.free(b);
                break :blk_rb (try self.arena.allocUpload(device, b, 64)).va;
            };

            var w1_descs_va: u64 = 0;
            var w3_descs_va: u64 = 0;
            var w2_descs_va: u64 = 0;
            if (is_v7) {
                const list13 = try allocator.alloc(hi2_v7_loader.Hi2V7Mat, n_exp);
                errdefer allocator.free(list13);
                const list2 = try allocator.alloc(hi2_v7_loader.Hi2V7Mat, n_exp);
                errdefer allocator.free(list2);
                @memset(list13, std.mem.zeroes(hi2_v7_loader.Hi2V7Mat));
                @memset(list2, std.mem.zeroes(hi2_v7_loader.Hi2V7Mat));
                var first_owned: ?usize = null;
                for (0..n_exp) |e| {
                    if (!hi2_v7_pack.isV7ExpertOwned(e, tp_world, tp_rank)) continue;
                    const p13 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w13", .{ l, e });
                    list13[e] = (try hi2_v7_loader.loadHi2V7FromPack(
                        allocator,
                        device,
                        &self.arena,
                        &stream,
                        p13,
                        2 * inter_moe,
                        H,
                    )) orelse return error.MissingEntry;
                    const p2 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w2", .{ l, e });
                    list2[e] = (try hi2_v7_loader.loadHi2V7FromPack(
                        allocator,
                        device,
                        &self.arena,
                        &stream,
                        p2,
                        H,
                        inter_moe,
                    )) orelse return error.MissingEntry;
                    if (first_owned == null) first_owned = e;
                }
                const e0 = first_owned orelse return error.InvalidTpGeometry;
                const tbl13 = try allocator.alloc(abi.Hix2Hi2V7MoeExpertEntry, n_exp);
                defer allocator.free(tbl13);
                const tbl2 = try allocator.alloc(abi.Hix2Hi2V7MoeExpertEntry, n_exp);
                defer allocator.free(tbl2);
                @memset(tbl13, std.mem.zeroes(abi.Hix2Hi2V7MoeExpertEntry));
                @memset(tbl2, std.mem.zeroes(abi.Hix2Hi2V7MoeExpertEntry));
                for (0..n_exp) |e| {
                    if (!hi2_v7_pack.isV7ExpertOwned(e, tp_world, tp_rank)) continue;
                    tbl13[e] = .{
                        .desc_va = list13[e].desc_va,
                        .inv_col_scale_va = list13[e].inv_col_scale_va,
                        .post_unrot_scale_va = list13[e].post_unrot_scale_va,
                        .pad0 = 0,
                    };
                    tbl2[e] = .{
                        .desc_va = list2[e].desc_va,
                        .inv_col_scale_va = list2[e].inv_col_scale_va,
                        .post_unrot_scale_va = list2[e].post_unrot_scale_va,
                        .pad0 = 0,
                    };
                }
                const tbl13_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(tbl13), 64)).va;
                const tbl2_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(tbl2), 64)).va;
                self.hi2_v7_w13[l] = list13;
                self.hi2_v7_w2[l] = list2;
                self.hi2_v7_w13_tbl_va[l] = tbl13_va;
                self.hi2_v7_w2_tbl_va[l] = tbl2_va;
                w1_descs_va = list13[e0].desc_va;
                w2_descs_va = list2[e0].desc_va;
                w3_descs_va = 0;
            } else {
                {
                    const b1_raw = try stream.readEntryAlloc(allocator, try std.fmt.bufPrint(&kbuf, "L{d}.w1.hi2blob", .{l}));
                    var b1_active: []align(64) u8 = b1_raw;
                    if (tp_world > 1) {
                        const b1_sl = hi2_blob.sliceRowShardedHi2Blob(allocator, b1_raw, @intCast(tp_rank * inter), @intCast((tp_rank + 1) * inter), 0) catch |err| {
                            allocator.free(b1_raw);
                            return err;
                        };
                        allocator.free(b1_raw);
                        b1_active = b1_sl;
                    }
                    if (moe_offload != null) {
                        if (hi2_blob.hi2BlobHasI8(b1_active)) {
                            const stripped = hi2_blob.stripI8FromHi2Blob(allocator, b1_active) catch |err| {
                                allocator.free(b1_active);
                                return err;
                            };
                            allocator.free(b1_active);
                            b1_active = stripped;
                        }
                        errdefer allocator.free(b1_active);
                        try hi2_blob.fillExpertDescsFromBlob(b1_active, 0, desc_buf, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
                        offload_w1_slices[l] = try self.arena.alloc(@sizeOf(abi.Hix2Hi2ExpertDesc) * n_exp, 64);
                        try self.arena.zeroSlice(allocator, device, offload_w1_slices[l]);
                        w1_descs_va = offload_w1_slices[l].va;
                        offload_w1_blobs[l] = b1_active;
                    } else {
                        defer allocator.free(b1_active);
                        try self.uploadHi2Blob(allocator, b1_active, desc_buf, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
                        w1_descs_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(desc_buf), 64)).va;
                    }
                }
                {
                    const b3_raw = try stream.readEntryAlloc(allocator, try std.fmt.bufPrint(&kbuf, "L{d}.w3.hi2blob", .{l}));
                    var b3_active: []align(64) u8 = b3_raw;
                    if (tp_world > 1) {
                        const b3_sl = hi2_blob.sliceRowShardedHi2Blob(allocator, b3_raw, @intCast(inter_glob + tp_rank * inter), @intCast(inter_glob + (tp_rank + 1) * inter), @intCast(inter)) catch |err| {
                            allocator.free(b3_raw);
                            return err;
                        };
                        allocator.free(b3_raw);
                        b3_active = b3_sl;
                    }
                    if (moe_offload != null) {
                        if (hi2_blob.hi2BlobHasI8(b3_active)) {
                            const stripped = hi2_blob.stripI8FromHi2Blob(allocator, b3_active) catch |err| {
                                allocator.free(b3_active);
                                return err;
                            };
                            allocator.free(b3_active);
                            b3_active = stripped;
                        }
                        errdefer allocator.free(b3_active);
                        try hi2_blob.fillExpertDescsFromBlob(b3_active, 0, desc_buf, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
                        offload_w3_slices[l] = try self.arena.alloc(@sizeOf(abi.Hix2Hi2ExpertDesc) * n_exp, 64);
                        try self.arena.zeroSlice(allocator, device, offload_w3_slices[l]);
                        w3_descs_va = offload_w3_slices[l].va;
                        offload_w3_blobs[l] = b3_active;
                    } else {
                        defer allocator.free(b3_active);
                        try self.uploadHi2Blob(allocator, b3_active, desc_buf, &self.max_tiles_dec_w1, &self.max_tiles_a8_w1);
                        w3_descs_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(desc_buf), 64)).va;
                    }
                }
                {
                    const b2_raw = try stream.readEntryAlloc(allocator, try std.fmt.bufPrint(&kbuf, "L{d}.w2.hi2blob", .{l}));
                    var b2_active: []align(64) u8 = b2_raw;
                    if (tp_world > 1) {
                        const b2_sl = hi2_blob.sliceKShardedHi2Blob(allocator, b2_raw, @intCast(inter_glob), tp_world, tp_rank) catch |err| {
                            allocator.free(b2_raw);
                            return err;
                        };
                        allocator.free(b2_raw);
                        b2_active = b2_sl;
                    }
                    if (moe_offload != null) {
                        if (hi2_blob.hi2BlobHasI8(b2_active)) {
                            const stripped = hi2_blob.stripI8FromHi2Blob(allocator, b2_active) catch |err| {
                                allocator.free(b2_active);
                                return err;
                            };
                            allocator.free(b2_active);
                            b2_active = stripped;
                        }
                        errdefer allocator.free(b2_active);
                        try hi2_blob.fillExpertDescsFromBlob(b2_active, 0, desc_buf, &self.max_tiles_dec_w2, &self.max_tiles_a8_w2);
                        offload_w2_slices[l] = try self.arena.alloc(@sizeOf(abi.Hix2Hi2ExpertDesc) * n_exp, 64);
                        try self.arena.zeroSlice(allocator, device, offload_w2_slices[l]);
                        w2_descs_va = offload_w2_slices[l].va;
                        offload_w2_blobs[l] = b2_active;
                    } else {
                        defer allocator.free(b2_active);
                        try self.uploadHi2Blob(allocator, b2_active, desc_buf, &self.max_tiles_dec_w2, &self.max_tiles_a8_w2);
                        w2_descs_va = (try self.arena.allocUpload(device, std.mem.sliceAsBytes(desc_buf), 64)).va;
                    }
                }
            }
            if (l == 0) {
                self.experts_w13_va = w1_descs_va;
                self.experts_w2_va = w2_descs_va;
            }

            self.layer_vas[l] = .{
                .attn_ar_q_va = attn_ar_q_va,
                .mlp_ar_q_va = mlp_ar_q_va,
                .qkv_msg_wd_va = qkv_wd_va,
                .qkv_msg_wf_va = qkv_wf_va,
                .qkv_msg_wg_va = qkv_wg_va,
                .mlp_msg_wd_va = mlp_wd_va,
                .mlp_msg_wf_va = mlp_wf_va,
                .mlp_msg_wg_va = mlp_wg_va,
                .attn_norm_w_va = attn_norm_w_va,
                .post_attn_norm_w_va = post_attn_norm_w_va,
                .w_q_va = q_up.fp16_va,
                .w_k_va = k_up.fp16_va,
                .w_v_va = v_up.fp16_va,
                .w_gate_va = gate_up.fp16_va,
                .w_rel_va = rel_up.fp16_va,
                .w_sink_va = sink_up.fp16_va,
                .w_o_va = o_up.fp16_va,
                .w_dyn_k_va = dk_va,
                .w_dyn_v_va = dv_va,
                .q_scale_va = q_scale_va,
                .rel_scale_va = rel_scale_va,
                .rel_proj_t_va = rel_proj_t_va,
                .k_conv_w_va = k_conv_w_va,
                .v_conv_w_va = v_conv_w_va,
                .post_attn_conv_w_va = post_attn_conv_w_va,
                .post_mlp_conv_w_va = post_mlp_conv_w_va,
                .w_router_va = w_router_va,
                .router_bias_va = router_bias_va,
            };

            self.layer_descs[l] = .{
                .attn_ar_q_va = attn_ar_q_va,
                .mlp_ar_q_va = mlp_ar_q_va,
                .qkv_msg_wd_va = qkv_wd_va,
                .qkv_msg_wf_va = qkv_wf_va,
                .qkv_msg_wg_va = qkv_wg_va,
                .mlp_msg_wd_va = mlp_wd_va,
                .mlp_msg_wf_va = mlp_wf_va,
                .mlp_msg_wg_va = mlp_wg_va,
                .attn_norm_w_va = attn_norm_w_va,
                .post_attn_norm_w_va = post_attn_norm_w_va,
                .w_q_va = q_up.fp16_va,
                .w_k_va = k_up.fp16_va,
                .w_v_va = v_up.fp16_va,
                .w_gate_va = gate_up.fp16_va,
                .w_rel_va = rel_up.fp16_va,
                .w_sink_va = sink_up.fp16_va,
                .w_o_va = o_up.fp16_va,
                .w_dyn_k_va = dk_va,
                .w_dyn_v_va = dv_va,
                .q_scale_va = q_scale_va,
                .rel_scale_va = rel_scale_va,
                .rel_proj_t_va = rel_proj_t_va,
                .k_conv_w_va = k_conv_w_va,
                .v_conv_w_va = v_conv_w_va,
                .post_attn_conv_w_va = post_attn_conv_w_va,
                .post_mlp_conv_w_va = post_mlp_conv_w_va,
                .w_router_va = w_router_va,
                .router_bias_va = router_bias_va,
                .experts_w13_va = w1_descs_va,
                .experts_w3_va = w3_descs_va,
                .experts_w2_va = w2_descs_va,
                .expert_mod = @intCast(n_exp),
                .is_sliding = if (is_sliding) 1 else 0,
                .is_boundary = if (is_boundary) 1 else 0,
                .is_loop = if (is_loop) 1 else 0,
                .w_q_i8_va = q_up.i8s.w_va,
                .w_q_scale_va = q_up.i8s.scale_va,
                .w_k_i8_va = k_up.i8s.w_va,
                .w_k_scale_va = k_up.i8s.scale_va,
                .w_v_i8_va = v_up.i8s.w_va,
                .w_v_scale_va = v_up.i8s.scale_va,
                .w_gate_i8_va = gate_up.i8s.w_va,
                .w_gate_scale_va = gate_up.i8s.scale_va,
                .w_rel_i8_va = rel_up.i8s.w_va,
                .w_rel_scale_va = rel_up.i8s.scale_va,
                .w_sink_i8_va = sink_up.i8s.w_va,
                .w_sink_scale_va = sink_up.i8s.scale_va,
                .w_dyn_k_i8_va = dk_i8.w_va,
                .w_dyn_k_scale_va = dk_i8.scale_va,
                .w_dyn_v_i8_va = dv_i8.w_va,
                .w_dyn_v_scale_va = dv_i8.scale_va,
                .w_o_i8_va = o_up.i8s.w_va,
                .w_o_scale_va = o_up.i8s.scale_va,
                .w_router_f16_va = w_router_f16_va,
                .qkv_msg_wd_i8_va = qkv_wd_i8.w_va,
                .qkv_msg_wd_scale_va = qkv_wd_i8.scale_va,
                .qkv_msg_wf_i8_va = qkv_wf_i8.w_va,
                .qkv_msg_wf_scale_va = qkv_wf_i8.scale_va,
                .qkv_msg_wg_i8_va = qkv_wg_i8.w_va,
                .qkv_msg_wg_scale_va = qkv_wg_i8.scale_va,
                .mlp_msg_wd_i8_va = mlp_wd_i8.w_va,
                .mlp_msg_wd_scale_va = mlp_wd_i8.scale_va,
                .mlp_msg_wf_i8_va = mlp_wf_i8.w_va,
                .mlp_msg_wf_scale_va = mlp_wf_i8.scale_va,
                .mlp_msg_wg_i8_va = mlp_wg_i8.w_va,
                .mlp_msg_wg_scale_va = mlp_wg_i8.scale_va,
            };
        }

        var w1_blobs_c: [cfg.num_hidden_layers][]const u8 = undefined;
        var w3_blobs_c: [cfg.num_hidden_layers][]const u8 = undefined;
        var w2_blobs_c: [cfg.num_hidden_layers][]const u8 = undefined;
        var w1_slices_opt: [cfg.num_hidden_layers]?ArenaMod.VramSlice = undefined;
        var w3_slices_opt: [cfg.num_hidden_layers]?ArenaMod.VramSlice = undefined;
        for (0..cfg.num_hidden_layers) |l| {
            w1_blobs_c[l] = offload_w1_blobs[l];
            w3_blobs_c[l] = offload_w3_blobs[l];
            w2_blobs_c[l] = offload_w2_blobs[l];
            w1_slices_opt[l] = offload_w1_slices[l];
            w3_slices_opt[l] = offload_w3_slices[l];
        }
        try self.finalizeInit(
            allocator,
            device,
            dev_idx,
            kind,
            self.embed_norm_w_va,
            nh_sink_pad,
            max_splits,
            p2p_state_va,
            @intCast(n_exp),
            n_exp,
            moe_offload,
            moe_lookahead,
            &w1_blobs_c,
            &w3_blobs_c,
            &w2_blobs_c,
            &w1_slices_opt,
            &w3_slices_opt,
            &offload_w2_slices,
        );

        return self;
    }

    /// Streaming loader for native `FITQ 2.0` (`fitq_manifest.json`) Inkling-2 checkpoints,
    /// populating `MegaModel` dense projections, MoE expert descriptor tables (resident or
    /// `Inkling2Fitq2Pager` offload), norms, convs, routers, and `layer_descs` for TP=1/2/4/8.
    pub fn computeFitq2ArenaBytes(
        sz: fitq2_loader.Fitq2PackSizing,
        tp_world: u32,
        host_embed: bool,
        has_moe_offload: bool,
        pager_bytes: usize,
        n_exp: usize,
        vocab_size: u32,
        vocab_local: u32,
    ) usize {
        const w64: u64 = @max(@as(u64, 1), tp_world);
        const emb_f16_bytes: u64 = @as(u64, vocab_size) * @as(u64, cfg.hidden_size) * @sizeOf(u16);
        const emb_vram_bytes: u64 = if (host_embed) 0 else @max(sz.embed_bytes, emb_f16_bytes);
        const lm_head_rank_bytes: u64 = if (sz.lm_head_bytes > 0) (sz.lm_head_bytes + w64 - 1) / w64 else 0;
        const sharded_dense_rank_bytes: u64 = if (sz.sharded_dense_bytes > 0) (sz.sharded_dense_bytes + w64 - 1) / w64 else 0;
        const non_moe_bytes: usize = @intCast(emb_vram_bytes +| lm_head_rank_bytes +| sharded_dense_rank_bytes +| sz.replicated_other_bytes +| sz.dense_i8_bytes +| 32 * 1024 * 1024);
        const moe_rank_bytes: u64 = if (sz.hi2_bytes > 0) (sz.hi2_bytes + w64 - 1) / w64 else 0;
        const moe_bytes: usize = if (!has_moe_offload) @intCast(moe_rank_bytes +| 16 * 1024 * 1024) else 0;
        const desc_bytes: usize = cfg.num_hidden_layers * (3 * n_exp * @sizeOf(abi.Hix2FitqDesc) + 1024) + 64 * 1024;
        const scratch_bytes: usize = @as(usize, vocab_local) * @sizeOf(f32) * 2 + 48 * 1024 * 1024;
        return non_moe_bytes +| moe_bytes +| pager_bytes +| desc_bytes +| scratch_bytes;
    }

    pub fn initFromFitq2ShardedWithOffloadEx(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        fitq2_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
        host_embed: bool,
    ) !MegaModel {
        return initFromFitq2ShardedWithOffloadAndSharedEmbed(
            allocator,
            io,
            device,
            dev_idx,
            kind,
            fitq2_path,
            kv_mode,
            num_seqs,
            blocks_per_visit,
            max_seq_len,
            verify_sha256,
            tp_world,
            tp_rank,
            p2p_state_va,
            moe_prefill_fp16,
            moe_offload,
            moe_lookahead,
            host_embed,
            0,
        );
    }

    pub fn initFromFitq2ShardedWithOffloadAndSharedEmbed(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        kind: hal.MemKind,
        fitq2_path: []const u8,
        kv_mode: PagerMod.KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        verify_sha256: bool,
        tp_world: u32,
        tp_rank: u32,
        p2p_state_va: u64,
        moe_prefill_fp16: bool,
        moe_offload: ?inkling2_expert_pager.Inkling2OffloadConfig,
        moe_lookahead: bool,
        host_embed: bool,
        shared_embed_va: u64,
    ) !MegaModel {
        tp_policy.validateTpWorld(tp_world) catch return error.InvalidTpGeometry;
        if (tp_world > sharding.MAX_TP_WORLD or tp_rank >= tp_world) return error.InvalidTpGeometry;

        var opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, fitq2_path, .inkling2_loop, verify_sha256);
        defer opened.c.close();
        const mc: model_config.ModelConfig = opened.mc;
        const src = fitq2_loader.Fitq2Source{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
        const sz = fitq2_loader.readPackSizingFromHead(&opened.c.head, tp_world);

        const H = cfg.hidden_size;
        const nh_glob = cfg.num_attention_heads;
        const nkv_glob = cfg.num_key_value_heads;
        const inter_glob: u32 = if (mc.intermediate_size > 0) mc.intermediate_size else cfg.intermediate_size;
        const vocab_size: u32 = if (mc.vocab_size > 0) mc.vocab_size else cfg.vocab_size;
        const n_exp: usize = if (mc.n_routed_experts > 0) mc.n_routed_experts else cfg.n_routed_experts;
        const sh_plan = sharding.Inkling2ShardingPlan.initForKernelAbi(nh_glob, nkv_glob, inter_glob, vocab_size, tp_world, tp_rank) catch return error.InvalidTpGeometry;
        const nh = sh_plan.numHeadsLocal();
        const nkv = sh_plan.numKvHeadsLocal();
        const nh_sink_pad: usize = (nh + 3) & ~@as(usize, 3);
        const max_splits: u32 = 256;
        const tp_p = sh_plan.inter_tp;
        const vocab_start: u32 = sh_plan.vocabStart();
        const vocab_local: u32 = sh_plan.vocabLocal();

        const pager_bytes = PagerMod.KvConvPager.requiredArenaBytesWithHeads(kv_mode, num_seqs, blocks_per_visit, max_seq_len, nkv);
        const arena_bytes = computeFitq2ArenaBytes(sz, tp_world, host_embed, moe_offload != null, pager_bytes, n_exp, vocab_size, vocab_local);

        var arena = try ArenaMod.VramArena.init(device, dev_idx, arena_bytes, kind);
        errdefer arena.deinit(device);
        var pager = try PagerMod.KvConvPager.initWithHeads(allocator, device, &arena, kv_mode, num_seqs, blocks_per_visit, max_seq_len, nkv);
        errdefer pager.deinit();

        const pkt_buf = try device.allocMem(dev_idx, @sizeOf(abi.Hix2StepPacket), .host_pinned);
        errdefer device.freeMem(pkt_buf);
        @memset(pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);

        const out_logits_host_buf = try device.allocMem(dev_idx, @as(usize, vocab_local) * @sizeOf(f32), .host_pinned);
        errdefer device.freeMem(out_logits_host_buf);
        @memset(out_logits_host_buf.host_ptr.?[0 .. @as(usize, vocab_local) * @sizeOf(f32)], 0);

        const taps_bf16_host_buf = try device.allocMem(dev_idx, NUM_TAPS * H * @sizeOf(u16), .host_pinned);
        errdefer device.freeMem(taps_bf16_host_buf);
        @memset(taps_bf16_host_buf.host_ptr.?[0 .. NUM_TAPS * H * @sizeOf(u16)], 0);

        var sign_cache = fitq2_loader.SignCache.init(allocator);
        var sign_cache_moved = false;
        errdefer if (!sign_cache_moved) sign_cache.deinit();

        const gl = try fitq2_loader.loadGlobals(allocator, device, &arena, &src, &sign_cache, &mc, sh_plan, false, host_embed);
        const f2_layers = try allocator.alloc(fitq2_loader.Inkling2Fitq2LayerWeights, cfg.num_hidden_layers);
        errdefer allocator.free(f2_layers);
        const f2_emeta = try allocator.alloc(fitq2_loader.LayerExpertMeta, cfg.num_hidden_layers);
        errdefer allocator.free(f2_emeta);

        var self = MegaModel{
            .allocator = allocator,
            .device = device,
            .arena = arena,
            .pager = pager,
            .pkt_buf = pkt_buf,
            .out_logits_host_buf = out_logits_host_buf,
            .taps_bf16_host_buf = taps_bf16_host_buf,
            .embed_table = &.{},
            .embed_norm_w = &.{},
            .final_ar_q = &.{},
            .final_norm_w = &.{},
            .lm_head_w = &.{},
            .experts = undefined,
            .packed_experts = undefined,
            .msg_queries = @splat(@as([]f32, &.{})),
            .layers = undefined,
            .layers_va = 0,
            .visits_va = 0,
            .visits_slice = .{ .va = 0, .offset = 0, .size = 0 },
            .experts_w13_va = 0,
            .experts_w2_va = 0,
            .embed_norm_w_va = gl.embed_norm_va,
            .is_real_weights = true,
            .has_host_weights = false,
            .has_split_w13 = false,
            .source_format = .fitq2_dir,
            .fitq2_globals = gl,
            .fitq2_layers = f2_layers,
            .fitq2_expert_meta = f2_emeta,
            .fitq2_sign_cache = sign_cache,
            .moe_prefill_fp16 = moe_prefill_fp16,
            .vocab_size = vocab_size,
            .padded_vocab_size = vocab_size,
            .expert_mod = @intCast(n_exp),
            .dev_idx = dev_idx,
            .mega_ctas = resolveMegaCtas(device.simdCount(dev_idx)),
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .inter_local = sh_plan.interLocal(),
            .inter_moe = sh_plan.interLocal(),
            .tp_col_off = tp_p.col_off,
            .tp_act_off = tp_p.act_offset,
            .tp_k_pad = tp_p.k_pad,
            .vocab_start = vocab_start,
            .vocab_local = vocab_local,
            .state_slice = undefined,
            .barrier_ctr_slice = undefined,
            .barrier_gen_slice = undefined,
            .out_logits_slice = undefined,
            .taps_bf16_slice = undefined,
            .layer_vas = undefined,
            .embed_table_va = gl.embed_tokens.f16_va,
            .final_ar_q_va = gl.final_ar_q_va,
            .final_norm_w_va = gl.norm_va,
            .lm_head_w_va = if (gl.lm_head.f16_va != 0) gl.lm_head.f16_va else gl.lm_head.desc_va,
            .msg_query_vas = undefined,
            .state_struct = undefined,
            .visit_descs = undefined,
            .layer_descs = undefined,
            .host_embed = host_embed,
            .host_embed_buf = null,
        };
        sign_cache_moved = true;
        errdefer if (self.fitq2_sign_cache) |*sc| {
            sc.deinit();
            self.fitq2_sign_cache = null;
        };
        errdefer if (self.q_copy) |qc| {
            device.destroyQueue(qc);
            self.q_copy = null;
        };
        errdefer if (self.fitq2_pager) |*fp| {
            fp.deinit();
            self.fitq2_pager = null;
        };
        for (0..(cfg.loop_end - cfg.loop_start)) |i| {
            self.msg_query_vas[i] = if (gl.msg_queries_va != 0)
                gl.msg_queries_va + @as(u64, i) * 4 * H * @sizeOf(f32)
            else
                0;
        }

        errdefer if (self.host_embed_buf) |hb| {
            device.freeMem(hb);
            self.host_embed_buf = null;
        };
        if (host_embed) {
            if (shared_embed_va != 0) {
                self.embed_table_va = shared_embed_va;
            } else {
                const hbuf = try fitq2_loader.loadEmbedTableHostPinned(allocator, device, dev_idx, &src, &mc);
                self.host_embed_buf = hbuf;
                self.embed_table_va = hbuf.va;
            }
        }

        var s1_slices: [cfg.num_hidden_layers]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 });
        var s2_slices: [cfg.num_hidden_layers]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 });
        for (0..cfg.num_hidden_layers) |l| {
            var lw = try fitq2_loader.loadDenseLayer(allocator, device, &self.arena, &src, &self.fitq2_sign_cache.?, &mc, sh_plan, l, false);
            var w1_va: u64 = 0;
            var w3_va: u64 = 0;
            var w2_va: u64 = 0;
            if (moe_offload == null) {
                const re = try fitq2_loader.loadLayerExpertsResident(allocator, device, &self.arena, &src, &self.fitq2_sign_cache.?, &mc, sh_plan, l);
                lw.moe_layout = re.layout;
                lw.w1_descs_va = re.w1_or_w13_va;
                lw.w3_descs_va = re.w3_va;
                lw.w2_descs_va = re.w2_va;
                lw.has_fitq2_moe = true;
                f2_emeta[l] = re.meta;
                w1_va = re.w1_or_w13_va;
                w3_va = re.w3_va;
                w2_va = re.w2_va;
                self.has_split_w13 = (re.layout == .split_w1_w3_w2);
            } else {
                const s1 = try self.arena.alloc(@sizeOf(abi.Hix2FitqDesc) * n_exp, 64);
                try self.arena.zeroSlice(allocator, device, s1);
                const s2 = try self.arena.alloc(@sizeOf(abi.Hix2FitqDesc) * n_exp, 64);
                try self.arena.zeroSlice(allocator, device, s2);
                s1_slices[l] = s1;
                s2_slices[l] = s2;
                w1_va = s1.va;
                w2_va = s2.va;
                lw.w1_descs_va = w1_va;
                lw.w2_descs_va = w2_va;
                lw.has_fitq2_moe = true;
                f2_emeta[l] = .{};
            }
            if (l == 0) {
                self.experts_w13_va = w1_va;
                self.experts_w2_va = w2_va;
            }
            f2_layers[l] = lw;
            self.layer_descs[l] = .{
                .attn_ar_q_va = lw.attn_ar_q_va,
                .mlp_ar_q_va = lw.mlp_ar_q_va,
                .qkv_msg_wd_va = if (lw.qkv_msg_wd) |m| m.f16_va else 0,
                .qkv_msg_wf_va = if (lw.qkv_msg_wf) |m| m.f16_va else 0,
                .qkv_msg_wg_va = if (lw.qkv_msg_wg) |m| m.f16_va else 0,
                .mlp_msg_wd_va = if (lw.mlp_msg_wd) |m| m.f16_va else 0,
                .mlp_msg_wf_va = if (lw.mlp_msg_wf) |m| m.f16_va else 0,
                .mlp_msg_wg_va = if (lw.mlp_msg_wg) |m| m.f16_va else 0,
                .attn_norm_w_va = lw.attn_norm_w_va,
                .post_attn_norm_w_va = lw.post_attn_norm_w_va,
                .w_q_va = lw.w_q.f16_va,
                .w_k_va = lw.w_k.f16_va,
                .w_v_va = lw.w_v.f16_va,
                .w_gate_va = lw.w_gate.f16_va,
                .w_rel_va = lw.w_rel.f16_va,
                .w_sink_va = lw.w_sink.f16_va,
                .w_o_va = lw.w_o.f16_va,
                .w_dyn_k_va = if (lw.w_dyn_k) |m| m.f16_va else 0,
                .w_dyn_v_va = if (lw.w_dyn_v) |m| m.f16_va else 0,
                .q_scale_va = lw.q_scale_va,
                .rel_scale_va = lw.rel_scale_va,
                .rel_proj_t_va = lw.rel_proj_t_va,
                .k_conv_w_va = lw.k_conv_w_va,
                .v_conv_w_va = lw.v_conv_w_va,
                .post_attn_conv_w_va = lw.post_attn_conv_w_va,
                .post_mlp_conv_w_va = lw.post_mlp_conv_w_va,
                .w_router_va = lw.w_router_va,
                .router_bias_va = lw.router_bias_va,
                .experts_w13_va = w1_va,
                .experts_w3_va = w3_va,
                .experts_w2_va = w2_va,
                .expert_mod = @intCast(n_exp),
                .is_sliding = if (lw.is_sliding) 1 else 0,
                .is_boundary = if (cfg.isBlockBoundary(@intCast(l))) 1 else 0,
                .is_loop = if (lw.is_loop) 1 else 0,
            };
        }

        if (moe_offload) |mo| {
            self.moe_lookahead = moe_lookahead;
            self.q_copy = try device.createQueue(dev_idx, .normal);
            var cfg_eff = mo;
            cfg_eff.dev_idx = dev_idx;
            cfg_eff.vram_kind = kind;
            self.fitq2_pager = try fitq2_loader.Inkling2Fitq2Pager.initFromSource(allocator, device, self.q_copy, &src, &mc, sh_plan, cfg_eff);
            for (0..cfg.num_hidden_layers) |l| {
                self.fitq2_pager.?.attachLayerDescTables(l, self.arena.buf, s1_slices[l].offset, self.arena.buf, s2_slices[l].offset);
                const si13_words = self.fitq2_pager.?.shared_w13_sign_in[l];
                const si2_words = self.fitq2_pager.?.shared_w2_sign_in[l];
                const si13_va: u64 = if (si13_words.len > 0)
                    (try self.arena.allocUpload(device, std.mem.sliceAsBytes(si13_words), 64)).va
                else
                    0;
                const si2_va: u64 = if (si2_words.len > 0)
                    (try self.arena.allocUpload(device, std.mem.sliceAsBytes(si2_words), 64)).va
                else
                    0;
                f2_emeta[l] = self.fitq2_pager.?.layerExpertMeta(l, si13_va, si2_va);
            }
            try self.initExpertPagerHostScratch(n_exp);
        }

        var empty_b1: [cfg.num_hidden_layers][]const u8 = @splat(&.{});
        var empty_b3: [cfg.num_hidden_layers][]const u8 = @splat(&.{});
        var empty_b2: [cfg.num_hidden_layers][]const u8 = @splat(&.{});
        var empty_s1: [cfg.num_hidden_layers]?ArenaMod.VramSlice = @splat(null);
        var empty_s3: [cfg.num_hidden_layers]?ArenaMod.VramSlice = @splat(null);
        var empty_s2: [cfg.num_hidden_layers]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 });
        try self.finalizeInit(
            allocator,
            device,
            dev_idx,
            kind,
            self.embed_norm_w_va,
            nh_sink_pad,
            max_splits,
            p2p_state_va,
            @intCast(n_exp),
            n_exp,
            null,
            moe_lookahead,
            &empty_b1,
            &empty_b3,
            &empty_b2,
            &empty_s1,
            &empty_s3,
            &empty_s2,
        );
        return self;
    }

    pub fn bindPersistentSeq(self: *MegaModel, seq_idx: usize) !void {
        if (self.worker_bound_seq == seq_idx) return;
        if (self.worker_active) self.stopPersistentWorker();
        for (0..PagerMod.NUM_VISITS) |v| {
            self.visit_descs[v].block_table_va = self.pager.blockTableVaForSeq(v, seq_idx);
            self.visit_descs[v].k_state_va = self.pager.kStateVaForSeq(v, seq_idx);
            self.visit_descs[v].v_state_va = self.pager.vStateVaForSeq(v, seq_idx);
            self.visit_descs[v].attn_state_va = self.pager.attnStateVaForSeq(v, seq_idx);
            self.visit_descs[v].mlp_state_va = self.pager.mlpStateVaForSeq(v, seq_idx);
        }
        try self.arena.copyIn(self.device, self.visits_slice, std.mem.sliceAsBytes(&self.visit_descs));
        self.worker_bound_seq = seq_idx;
    }

    pub fn readBarrierAbortDiag(self: *const MegaModel) ?mega_diag.MegaAbortDiag {
        var buf: [abi.HIX2_MEGA_SYNC_BYTES]u8 = @splat(0);
        if (self.barrier_gen_slice.size < buf.len) return null;
        self.arena.copyOut(self.device, &buf, self.barrier_gen_slice) catch return null;
        return mega_diag.decode(&buf);
    }

    pub fn readBarrierAbort(self: *const MegaModel) bool {
        return self.readBarrierAbortDiag() != null;
    }

    pub fn submitMegakernel(
        self: *const MegaModel,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        mega_k: hal.KernelDesc,
    ) !void {
        if (self.expert_format == .hi2blob7_v7) return error.UnsupportedHi2V7Megakernel;
        _ = try hal.checkMegakernelResidency(self.device.gpuInfo(self.dev_idx), self.mega_ctas, 256, 0, mega_k);
        const launch_args = abi.Hix2MegaLaunchArgs{ .state_va = self.state_slice.va };
        try self.device.submitKernel(q, mega_k, .{ self.mega_ctas, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&launch_args), sig);
    }

    pub fn startPersistentWorker(
        self: *MegaModel,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        mega_k: hal.KernelDesc,
    ) !void {
        if (self.expert_format == .hi2blob7_v7) return error.UnsupportedHi2V7Megakernel;
        if (self.worker_active) return;
        @memset(self.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice);
        self.worker_q = q;
        self.worker_sig = sig;
        self.worker_next_seq = 1;
        try self.submitMegakernel(q, sig, mega_k);
        self.worker_active = true;
    }

    pub const PersistentDecodeOut = struct {
        token_id: u32,
        cycles: u64,
    };

    pub fn submitRingDecodeStepEx(
        self: *MegaModel,
        seq_idx: usize,
        seq_pos: u32,
        token_id: u32,
        kv_mode: PagerMod.KvCacheMode,
        dense_mode: u32,
        capture_taps: bool,
        softcap: f32,
        write_logits: bool,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        rand_u01: f32,
    ) !u64 {
        if (!self.worker_active) return error.WorkerNotStarted;
        if (self.worker_bound_seq != seq_idx) {
            try self.bindPersistentSeq(seq_idx);
        }
        const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        pkt.seq_pos = seq_pos;
        pkt.token_id = token_id;
        pkt.kv_mode = @backingInt(kv_mode);
        pkt.dense_mode = dense_mode;
        pkt.num_visits = abi.HIX2_NUM_VISITS;
        pkt.vocab_size = self.vocab_local;
        pkt.capture_taps = if (capture_taps) 1 else 0;
        pkt.softcap = softcap;
        pkt.temperature = temperature;
        pkt.top_p = top_p;
        pkt.top_k = top_k;
        pkt.rand_u01 = rand_u01;
        pkt.out_logits_va = if (write_logits) self.out_logits_host_buf.va else 0;
        pkt.taps_bf16_va = self.taps_bf16_host_buf.va;
        @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);

        const doorbell_id = self.worker_next_seq;
        self.worker_next_seq += 1;
        writeRingDoorbell(pkt, doorbell_id);
        return doorbell_id;
    }

    pub fn submitRingDecodeStepOpt(
        self: *MegaModel,
        seq_idx: usize,
        seq_pos: u32,
        token_id: u32,
        kv_mode: PagerMod.KvCacheMode,
        dense_mode: u32,
        capture_taps: bool,
        softcap: f32,
        write_logits: bool,
    ) !u64 {
        return try self.submitRingDecodeStepEx(
            seq_idx,
            seq_pos,
            token_id,
            kv_mode,
            dense_mode,
            capture_taps,
            softcap,
            write_logits,
            0.0,
            1.0,
            0,
            0.0,
        );
    }

    pub fn submitRingDecodeStep(
        self: *MegaModel,
        seq_idx: usize,
        seq_pos: u32,
        token_id: u32,
        kv_mode: PagerMod.KvCacheMode,
        dense_mode: u32,
        capture_taps: bool,
        softcap: f32,
    ) !u64 {
        return try self.submitRingDecodeStepOpt(seq_idx, seq_pos, token_id, kv_mode, dense_mode, capture_taps, softcap, true);
    }

    pub fn waitRingDecodeStep(self: *MegaModel, doorbell_id: u64) !PersistentDecodeOut {
        const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        pollRingComplete(pkt, doorbell_id, 10_000_000_000) catch |err| {
            if (self.readBarrierAbortDiag()) |d| {
                mega_diag.logAbort("inkling2 mega", self.dev_idx, d);
                return error.BarrierAborted;
            }
            std.log.err("inkling2 mega waitRingDecodeStep failed: dev={d} doorbell={d} err={s} abort=false", .{
                self.dev_idx, doorbell_id, @errorName(err),
            });
            return err;
        };
        return .{
            .token_id = pkt.out_token_id,
            .cycles = pkt.step_cycles,
        };
    }

    pub fn ringDecodeStep(
        self: *MegaModel,
        seq_idx: usize,
        seq_pos: u32,
        token_id: u32,
        kv_mode: PagerMod.KvCacheMode,
        dense_mode: u32,
        capture_taps: bool,
        softcap: f32,
    ) !PersistentDecodeOut {
        const doorbell_id = try self.submitRingDecodeStep(seq_idx, seq_pos, token_id, kv_mode, dense_mode, capture_taps, softcap);
        return try self.waitRingDecodeStep(doorbell_id);
    }

    pub fn stopPersistentWorker(self: *MegaModel) void {
        if (!self.worker_active) return;
        const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        if (self.worker_q) |q| {
            if (self.worker_sig) |sig| {
                shutdownAndWaitMegakernel(self.device, q, sig, pkt, self.worker_next_seq);
            }
        }
        self.worker_active = false;
    }

    fn uploadHi2Blob(
        self: *MegaModel,
        allocator: std.mem.Allocator,
        blob_bytes: []const u8,
        out_descs: []abi.Hix2Hi2ExpertDesc,
        max_tiles_dec_out: ?*u32,
        max_tiles_a8_out: ?*u32,
    ) !void {
        if (hi2_blob.hi2BlobHasI8(blob_bytes)) {
            const stripped = try hi2_blob.stripI8FromHi2Blob(allocator, blob_bytes);
            defer allocator.free(stripped);
            const sl = try self.arena.allocUpload(self.device, stripped, 64);
            try hi2_blob.fillExpertDescsFromBlob(stripped, sl.va, out_descs, max_tiles_dec_out, max_tiles_a8_out);
        } else {
            const sl = try self.arena.allocUpload(self.device, blob_bytes, 64);
            try hi2_blob.fillExpertDescsFromBlob(blob_bytes, sl.va, out_descs, max_tiles_dec_out, max_tiles_a8_out);
        }
    }

    fn uploadPackedExpert(self: *MegaModel, rep: *const hi2.RepackedSlice) !abi.Hix2Hi2ExpertDesc {
        return .{
            .w_i3_va = if (rep.w_i3.len > 0) (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(rep.w_i3), 64)).va else 0,
            .w_i4_va = if (rep.w_i4.len > 0) (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(rep.w_i4), 64)).va else 0,
            .w_i2_va = if (rep.w_i2.len > 0) (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(rep.w_i2), 64)).va else 0,
            .row_scale_va = (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(rep.row_scale_sorted), 64)).va,
            .row_id_va = (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(rep.row_id), 64)).va,
            .inv_col_scale_va = if (rep.inv_col_scale) |ics| (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(ics), 64)).va else 0,
            .cb2_va = (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(&rep.cb2), 64)).va,
            .cb4_va = (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(&rep.cb4), 64)).va,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = (try self.arena.allocUpload(self.device, std.mem.sliceAsBytes(rep.row_scale_i8), 64)).va,
            .cb3_pack = rep.cb3_pack,
            .cb2_i8 = rep.cb2_i8,
            .cb3_i8 = rep.cb3_i8,
            .cb4_i8 = rep.cb4_i8,
            .r_total = rep.r_total,
            .c3 = rep.c3,
            .c4 = rep.c4,
            .c2 = rep.c2,
            .k_pad = rep.k_pad,
        };
    }

    pub fn deinit(self: *MegaModel) void {
        self.stopPersistentWorker();
        if (self.has_host_weights) {
            for (&self.layers) |*l| l.deinit();
            for (self.msg_queries) |mq| if (mq.len > 0) self.allocator.free(mq);
            for (&self.packed_experts) |*pe| {
                pe.rep_w13.deinit();
                pe.rep_w2.deinit();
            }
            for (&self.experts) |*e| e.deinit();
        }
        if (self.lm_head_w.len > 0) self.allocator.free(self.lm_head_w);
        if (self.final_norm_w.len > 0) self.allocator.free(self.final_norm_w);
        if (self.final_ar_q.len > 0) self.allocator.free(self.final_ar_q);
        if (self.embed_norm_w.len > 0) self.allocator.free(self.embed_norm_w);
        if (self.embed_table.len > 0) self.allocator.free(self.embed_table);
        if (self.host_uniq_eids.len > 0) self.allocator.free(self.host_uniq_eids);
        for (&self.hi2_v7_w13) |*sl| {
            if (sl.len > 0) {
                self.allocator.free(sl.*);
                sl.* = &.{};
            }
        }
        for (&self.hi2_v7_w2) |*sl| {
            if (sl.len > 0) {
                self.allocator.free(sl.*);
                sl.* = &.{};
            }
        }
        if (self.host_pred_uniq.len > 0) self.allocator.free(self.host_pred_uniq);
        if (self.host_pred_rids.len > 0) self.allocator.free(self.host_pred_rids);
        if (self.host_wave_rids.len > 0) self.allocator.free(self.host_wave_rids);
        if (self.host_rids.len > 0) self.allocator.free(self.host_rids);
        if (self.fitq2_pager) |*fp| {
            fp.deinit();
            self.fitq2_pager = null;
        }
        if (self.fitq2_sign_cache) |*sc| {
            sc.deinit();
            self.fitq2_sign_cache = null;
        }
        if (self.fitq2_expert_meta) |em| {
            self.allocator.free(em);
            self.fitq2_expert_meta = null;
        }
        if (self.fitq2_layers) |fl| {
            self.allocator.free(fl);
            self.fitq2_layers = null;
        }
        if (self.expert_pager) |*ep| {
            ep.deinit();
            self.expert_pager = null;
        }
        if (self.q_copy) |qc| {
            self.device.destroyQueue(qc);
            self.q_copy = null;
        }
        if (self.host_embed_buf) |hb| {
            self.device.freeMem(hb);
            self.host_embed_buf = null;
        }
        self.device.freeMem(self.taps_bf16_host_buf);
        self.device.freeMem(self.out_logits_host_buf);
        self.device.freeMem(self.pkt_buf);
        self.pager.deinit();
        self.arena.deinit(self.device);
    }

    pub fn resetForKvMode(self: *MegaModel, kv_mode: PagerMod.KvCacheMode) !void {
        self.pager.freeSequence(0);
        self.pager.mode = kv_mode;
        try self.pager.resetConvStates(self.allocator, self.device, &self.arena);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice);
    }

    pub fn resetAllSeqsForKvMode(self: *MegaModel, kv_mode: PagerMod.KvCacheMode) !void {
        for (0..self.pager.num_seqs) |s| {
            self.pager.freeSequence(s);
        }
        self.pager.mode = kv_mode;
        try self.pager.resetConvStates(self.allocator, self.device, &self.arena);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice);
    }

    pub fn resetConvAndBarriers(self: *const MegaModel) !void {
        try self.pager.resetConvStates(self.allocator, self.device, &self.arena);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice);
        try self.arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice);
    }

    pub fn resetRkvSideSlot(self: *const MegaModel, seq_idx: usize) !void {
        try self.pager.zeroRkvSideSlotForSeq(self.allocator, self.device, &self.arena, seq_idx);
    }

    pub fn syncBlockTableForRange(self: *MegaModel, start_pos: usize, count: usize) !void {
        try self.pager.ensureRangeAllVisits(0, start_pos, count);
        try self.pager.syncTablesToDevice(self.device, &self.arena);
    }

    pub fn syncBlockTableForSeqRange(self: *MegaModel, seq_idx: usize, start_pos: usize, count: usize) !void {
        try self.pager.ensureRangeAllVisits(seq_idx, start_pos, count);
        try self.pager.syncTablesToDevice(self.device, &self.arena);
    }
};

// ---------------------------------------------------------------------------
// Test B: Persistent Megakernel 48-Visit 4-Step Autoregressive Greedy Parity
// ---------------------------------------------------------------------------

pub fn writeRingDoorbell(pkt: *volatile abi.Hix2StepPacket, seq: u64) void {
    @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(&pkt.doorbell_seq))), seq, .release);
}

pub fn pollRingComplete(pkt: *const volatile abi.Hix2StepPacket, expected: u64, timeout_ns: i128) !void {
    const t0 = nowNs();
    var spin_i: u32 = 0;
    while (true) {
        const cur = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(&pkt.complete_seq))), .acquire);
        if (cur >= expected) {
            if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("lfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishld" ::: .{ .memory = true });
            if (pkt.status == abi.HIX2_STEP_STATUS_ABORT) return error.BarrierAborted;
            if (pkt.status != abi.HIX2_STEP_STATUS_OK) return error.KernelFailed;
            return;
        }
        if ((spin_i & 255) == 0 and nowNs() - t0 > timeout_ns) return error.Timeout;
        spin_i +%= 1;
        std.atomic.spinLoopHint();
    }
}

pub fn shutdownAndWaitMegakernel(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    pkt: *volatile abi.Hix2StepPacket,
    cur_seq: u64,
) void {
    @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_SHUTDOWN, .release);
    writeRingDoorbell(pkt, cur_seq);
    device.waitSignal(q, sig, 5_000_000_000) catch {};
}

test "resolveMegaCtas auto-detects CU count and clamps" {
    try std.testing.expectEqual(@as(u32, 1), resolveMegaCtas(2));
    try std.testing.expectEqual(@as(u32, 2), resolveMegaCtas(4));
    try std.testing.expectEqual(@as(u32, 6), resolveMegaCtas(12));
    try std.testing.expectEqual(@as(u32, 60), resolveMegaCtas(120));
    try std.testing.expectEqual(@as(u32, 72), resolveMegaCtas(144));
    try std.testing.expectEqual(@as(u32, 80), resolveMegaCtas(160));
    try std.testing.expectEqual(@as(u32, 84), resolveMegaCtas(168));
    try std.testing.expectEqual(@as(u32, 96), resolveMegaCtas(192));
    try std.testing.expectEqual(abi.HIX2_MEGA_CTAS, resolveMegaCtas(0));
}

test "computeSplitKv dynamically caps num_splits <= 65 from 1K through 1M" {
    try std.testing.expectEqual(@as(u32, 16), computeSplitKv(512, 1024));
    try std.testing.expectEqual(@as(u32, 32), computeSplitKv(2047, 0));
    try std.testing.expectEqual(@as(u32, 64), computeSplitKv(2048, 0));
    try std.testing.expectEqual(@as(u32, 256), computeSplitKv(16383, 0));
    try std.testing.expectEqual(@as(u32, 512), computeSplitKv(32767, 0));
    try std.testing.expectEqual(@as(u32, 2048), computeSplitKv(131_071, 0));
    try std.testing.expectEqual(@as(u32, 4096), computeSplitKv(131_072, 0));
    try std.testing.expectEqual(@as(u32, 16384), computeSplitKv(1_048_575, 0));
    const sk_1m = computeSplitKv(1_048_575, 0);
    try std.testing.expectEqual(@as(u32, 64), 1_048_575 / sk_1m + 1);
}

test "pollRingComplete detects BarrierAborted and KernelFailed statuses" {
    var pkt: abi.Hix2StepPacket = std.mem.zeroes(abi.Hix2StepPacket);
    pkt.complete_seq = 1;
    pkt.status = abi.HIX2_STEP_STATUS_OK;
    try pollRingComplete(&pkt, 1, 1_000_000);

    pkt.status = abi.HIX2_STEP_STATUS_ABORT;
    try std.testing.expectError(error.BarrierAborted, pollRingComplete(&pkt, 1, 1_000_000));

    pkt.status = 7;
    try std.testing.expectError(error.KernelFailed, pollRingComplete(&pkt, 1, 1_000_000));
}

test "computeFitq2ArenaBytes divides sharded weights by tp_world and honors host_embed/moe_offload" {
    const emb_f16: u64 = @as(u64, 200_000) * @as(u64, cfg.hidden_size) * @sizeOf(u16);
    const sz = fitq2_loader.Fitq2PackSizing{
        .has_pack = true,
        .is_single_copy = true,
        .embed_bytes = emb_f16 / 2, // simulate packed/plain8 embeddings smaller than FP16
        .lm_head_bytes = 1000 * 1024 * 1024 + 1,
        .sharded_dense_bytes = 2000 * 1024 * 1024 + 3,
        .replicated_other_bytes = 128 * 1024 * 1024,
        .dense_i8_bytes = 64 * 1024 * 1024,
        .hi2_bytes = 8000 * 1024 * 1024 + 5,
    };
    const tp1 = MegaModel.computeFitq2ArenaBytes(sz, 1, false, false, 16 * 1024 * 1024, 64, 200_000, 200_000);
    const tp4 = MegaModel.computeFitq2ArenaBytes(sz, 4, false, false, 16 * 1024 * 1024, 64, 200_000, 200_000);
    const saved_lm = sz.lm_head_bytes - (sz.lm_head_bytes + 3) / 4;
    const saved_dense = sz.sharded_dense_bytes - (sz.sharded_dense_bytes + 3) / 4;
    const saved_moe = sz.hi2_bytes - (sz.hi2_bytes + 3) / 4;
    try std.testing.expectEqual(@as(usize, @intCast(saved_lm + saved_dense + saved_moe)), tp1 - tp4);

    // host_embed drops full decoded FP16 embed_bytes from VRAM arena; moe_offload drops per-rank MoE + 16 MiB slack
    const tp4_he = MegaModel.computeFitq2ArenaBytes(sz, 4, true, false, 16 * 1024 * 1024, 64, 200_000, 200_000);
    try std.testing.expectEqual(@as(usize, @intCast(emb_f16)), tp4 - tp4_he);
    const tp4_off = MegaModel.computeFitq2ArenaBytes(sz, 4, true, true, 16 * 1024 * 1024, 64, 200_000, 200_000);
    try std.testing.expectEqual(@as(usize, @intCast((sz.hi2_bytes + 3) / 4 + 16 * 1024 * 1024)), tp4_he - tp4_off);
}

test "computePackLlmArenaBytes scales HI2-v7 EP MoE entries by tp_world" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pack_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/v7_ep_arena.hix2pack", .{tmp.sub_path});
    defer alloc.free(pack_path);
    const pz = try alloc.allocSentinel(u8, pack_path.len, 0);
    defer alloc.free(pz);
    @memcpy(pz, pack_path);

    const e0_bytes = 64 * 1024;
    const e1_bytes = 512 * 1024;
    const e2_bytes = 128 * 1024;
    const sc_bytes = 4 * 1024;
    const items = [_]hix2pack.PackPlanItem{
        .{ .name = "L0.moe.e0.w13.hi2v7blob", .dtype = .u8, .shape = &.{e0_bytes}, .byte_len = e0_bytes },
        .{ .name = "L0.moe.e0.w13.hi2v7_scale_mult", .dtype = .u8, .shape = &.{sc_bytes}, .byte_len = sc_bytes },
        .{ .name = "L0.moe.e1.w13.hi2v7blob", .dtype = .u8, .shape = &.{e1_bytes}, .byte_len = e1_bytes },
        .{ .name = "L0.moe.e1.w13.hi2v7_scale_mult", .dtype = .u8, .shape = &.{sc_bytes}, .byte_len = sc_bytes },
        .{ .name = "L0.moe.e2.w13.hi2v7blob", .dtype = .u8, .shape = &.{e2_bytes}, .byte_len = e2_bytes },
        .{ .name = "L0.moe.e2.w13.hi2v7_scale_mult", .dtype = .u8, .shape = &.{sc_bytes}, .byte_len = sc_bytes },
    };
    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = cfg.hidden_size,
        .num_layers = 1,
        .vocab_size = cfg.vocab_size,
        .n_experts = 3,
        .intermediate_size = 1152,
        .flags = hix2pack.PACK_FLAG_SINGLE_COPY_MOE | hix2pack.PACK_FLAG_HI2_V7,
    };
    var sw = try hix2pack.PackStreamWriter.begin(alloc, pz, meta, &items);
    const payload = try alloc.alloc(u8, e1_bytes);
    defer alloc.free(payload);
    @memset(payload, 0);
    try sw.writeNextEntry("L0.moe.e0.w13.hi2v7blob", payload[0..e0_bytes]);
    try sw.writeNextEntry("L0.moe.e0.w13.hi2v7_scale_mult", payload[0..sc_bytes]);
    try sw.writeNextEntry("L0.moe.e1.w13.hi2v7blob", payload[0..e1_bytes]);
    try sw.writeNextEntry("L0.moe.e1.w13.hi2v7_scale_mult", payload[0..sc_bytes]);
    try sw.writeNextEntry("L0.moe.e2.w13.hi2v7blob", payload[0..e2_bytes]);
    try sw.writeNextEntry("L0.moe.e2.w13.hi2v7_scale_mult", payload[0..sc_bytes]);
    _ = try sw.finish();
    sw.deinit();

    var stream = try hix2pack.Hix2PackStream.open(alloc, pack_path, false, false);
    defer stream.deinit();
    const tp1 = try MegaModel.computePackLlmArenaBytes(&stream, .fp16, 1, 16, 1024, cfg.vocab_size, 1, 0, 1152, cfg.vocab_size, cfg.num_key_value_heads, false, false, false);
    const tp2_r0 = try MegaModel.computePackLlmArenaBytes(&stream, .fp16, 1, 16, 1024, cfg.vocab_size, 2, 0, 576, cfg.vocab_size, cfg.num_key_value_heads, false, false, false);
    const tp2_r1 = try MegaModel.computePackLlmArenaBytes(&stream, .fp16, 1, 16, 1024, cfg.vocab_size, 2, 1, 576, cfg.vocab_size, cfg.num_key_value_heads, false, false, false);
    // Heterogeneous codecs: rank 0 owns e0+e2 (saves e1); rank 1 owns e1 (saves e0+e2).
    const r0_saved = (e1_bytes + 1024) + (sc_bytes + 128);
    const r1_saved = (e0_bytes + 1024) + (e2_bytes + 1024) + 2 * (sc_bytes + 128);
    try std.testing.expectEqual(r0_saved, tp1 - tp2_r0);
    try std.testing.expectEqual(r1_saved, tp1 - tp2_r1);
    try std.testing.expect(tp2_r1 > tp2_r0);
}

test {
    _ = sharding;
    _ = fitq2_loader;
}
