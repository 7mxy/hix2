//! DeepSeek-V4.1 Lossless MXFP4/MXFP8 DSpark / MTP (`mtp.0/1/2`) Weights & Speculative Drafter.
//!
//! Shared identically across AMD RDNA (`hix2-kir`) and Apple Silicon (`hix2-kir-metal`).
//! Matches `DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`, and `DSparkConfidenceHead`
//! from `inference/model.py`, reusing body `embed.weight` and `head.weight` without duplication.

const std = @import("std");
const FitqTrace = @import("fitq2_trace.zig");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const kernel_bundle = @import("../../hal/kernel_bundle.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const st = @import("../../loader/safetensors.zig");
const model_config = @import("../../loader/model_config.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const mtp_core = @import("../../spec/mtp_core.zig");
const ds41_cfg = @import("config.zig");
const engram_mod = @import("engram.zig");
const tp_group_mod = @import("../../sched/p2p_tp.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");
const fitq2_dense = @import("fitq2_dense.zig");
const fitq2_proj = @import("fitq2_projection.zig");
const fitq2_experts = @import("fitq2_experts.zig");

const SafetensorsDir = st_dir_mod.SafetensorsDir;
const VramArena = arena_mod.VramArena;

pub const MAX_MTP_STAGES: usize = 8;
pub const MAX_DRAFT_BLOCK: usize = 8;

pub const Mxfp8MatrixGpu = struct {
    q_va: u64,
    sc_va: u64,
    n_rows: u32,
    k_cols: u32,
    group_size: u32 = 32,
    scale_2d32: bool = true,
    is_mxfp4: bool = false,
};

pub fn isMxfp8WeightTensor(
    w_dtype: st.DType,
    n_rows: u32,
    raw_cols: u32,
    s_shape0: u64,
    s_shape1: u64,
    quant_format: model_config.QuantFormat,
) bool {
    if (w_dtype == .f8_e4m3) return true;
    if (w_dtype != .u8) return false;
    if (quant_format == .mxfp8) return true;
    if (quant_format == .mxfp4) return false;
    const tiled_rows = (n_rows + 31) / 32;
    return raw_cols >= 32 and (s_shape0 == n_rows or s_shape0 == tiled_rows) and s_shape1 == raw_cols / 32;
}

pub const MhcGpu = struct {
    fn_va: u64,
    base_va: u64,
    scale_va: u64,
};

pub const MtpStageWeights = struct {
    arena: VramArena,
    hc_attn: MhcGpu,
    hc_ffn: MhcGpu,
    attn_norm_va: u64,
    attn_norm_is_bf16: bool,
    q_norm_va: u64,
    q_norm_is_bf16: bool,
    kv_norm_va: u64,
    kv_norm_is_bf16: bool,
    attn_sink_va: u64,
    wq_a: Mxfp8MatrixGpu,
    wq_b: Mxfp8MatrixGpu,
    wkv: Mxfp8MatrixGpu,
    wo_a_q_va: u64,
    wo_a_sc_va: u64,
    wo_a_group_n: u32,
    wo_a_group_k: u32,
    wo_a_q_stride: u64,
    wo_a_sc_stride: u64,
    wo_a_scale_2d32: bool,
    wo_a_is_mxfp4: bool = false,
    wo_b: Mxfp8MatrixGpu,

    ffn_norm_va: u64,
    ffn_norm_is_bf16: bool,
    gate_w_va: u64,
    gate_w_is_bf16: bool,
    gate_bias_va: u64,
    shared_w1: Mxfp8MatrixGpu,
    shared_w3: Mxfp8MatrixGpu,
    shared_w2: Mxfp8MatrixGpu,

    experts_is_mxfp4: bool = true,
    experts_w1_q_va: u64,
    experts_w1_sc_va: u64,
    experts_w3_q_va: u64,
    experts_w3_sc_va: u64,
    experts_w2_q_va: u64,
    experts_w2_sc_va: u64,
    w13_weight_stride: u32,
    w13_scales_stride: u32,
    w2_weight_stride: u32,
    w2_scales_stride: u32,

    // Bundled FITQ 2.0 (`fq4`) DSpark weights (null on MXFP4/MXFP8 companions).
    wq_a_fitq: ?fitq2_proj.Projection = null,
    wq_b_fitq: ?fitq2_proj.Projection = null,
    wkv_fitq: ?fitq2_proj.Projection = null,
    wo_a_fitq: [fitq2_dense.MAX_O_GROUPS_LOCAL]?fitq2_proj.Projection = @splat(null),
    n_wo_a_fitq: u32 = 0,
    wo_b_fitq: ?fitq2_proj.Projection = null,
    shared_w1_fitq: ?fitq2_proj.Projection = null,
    shared_w3_fitq: ?fitq2_proj.Projection = null,
    shared_w2_fitq: ?fitq2_proj.Projection = null,
    experts_fitq: ?fitq2_experts.Bank = null,
};

pub const MtpEpPlan = struct {
    ep_world: u32,
    ep_rank: u32,
    n_experts_local: u32,
    is_ep: bool,
};

pub fn canUseMtpWithHeadPlan(n_experts: u32, tp_world: u32, head_sharded: bool) bool {
    if (!head_sharded or tp_world <= 1) return true;
    return planMtpEpSharding(n_experts, tp_world, 0).is_ep;
}

pub fn validateCompanionConfig(target: *const model_config.ModelConfig, draft: *const model_config.ModelConfig) !void {
    _ = try validateDsparkTargets(target);
    _ = try validateDsparkTargets(draft);
    if (draft.arch != .deepseek41 or target.vocab_size != draft.vocab_size or
        target.hidden_size != draft.hidden_size or target.head_dim != draft.head_dim or
        target.num_attention_heads != draft.num_attention_heads or target.q_lora_rank != draft.q_lora_rank or
        target.o_lora_rank != draft.o_lora_rank or ds41_cfg.oGroups(target) != ds41_cfg.oGroups(draft) or
        target.qk_rope_head_dim != draft.qk_rope_head_dim or
        target.rope_theta != draft.rope_theta or
        target.rms_norm_eps != draft.rms_norm_eps or
        target.swiglu_limit != draft.swiglu_limit or
        target.routed_scaling_factor != draft.routed_scaling_factor or
        target.norm_topk_prob != draft.norm_topk_prob or
        target.scoring_func_sqrtsoftplus != draft.scoring_func_sqrtsoftplus or
        target.hc_count != draft.hc_count or
        target.hc_eps != draft.hc_eps or
        target.hc_sinkhorn_iters != draft.hc_sinkhorn_iters or
        target.sliding_window_size != draft.sliding_window_size or
        target.mtp_num_hidden_layers == 0 or target.mtp_num_hidden_layers != draft.mtp_num_hidden_layers or
        mtpInterDim(target) != mtpInterDim(draft) or target.mtp_markov_rank != draft.mtp_markov_rank or
        target.dspark_noise_token_id != draft.dspark_noise_token_id or
        ds41_cfg.dsparkExperts(target) != ds41_cfg.dsparkExperts(draft) or
        ds41_cfg.dsparkTopK(target) != ds41_cfg.dsparkTopK(draft) or
        ds41_cfg.dsparkBlockSize(target) != ds41_cfg.dsparkBlockSize(draft) or
        !std.mem.eql(
            u32,
            target.dspark_target_layer_ids[0..target.dspark_target_layer_ids_len],
            draft.dspark_target_layer_ids[0..draft.dspark_target_layer_ids_len],
        )) return error.IncompatibleDsparkCompanion;
}

pub fn planMtpEpSharding(n_experts: u32, tp_world: u32, tp_rank: u32) MtpEpPlan {
    if (tp_world > 1 and n_experts > 0 and (n_experts % tp_world) == 0 and tp_rank < tp_world) {
        return .{
            .ep_world = tp_world,
            .ep_rank = tp_rank,
            .n_experts_local = n_experts / tp_world,
            .is_ep = true,
        };
    }
    return .{
        .ep_world = 1,
        .ep_rank = 0,
        .n_experts_local = n_experts,
        .is_ep = false,
    };
}

pub const MtpWeights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    globals_arena: VramArena,
    stages: []MtpStageWeights,
    n_taps: u32,
    block_size: u32,
    noise_token_id: u32,
    markov_rank: u32,
    n_experts: u32,
    n_experts_local: u32 = 0,
    ep_world: u32 = 1,
    ep_rank: u32 = 0,
    top_k: u32,

    main_proj: Mxfp8MatrixGpu,
    main_norm_va: u64,
    main_norm_is_bf16: bool,
    norm_va: u64,
    norm_is_bf16: bool,
    markov_embed_va: u64,
    markov_head_va: u64,
    markov_is_bf16: bool,
    confidence_proj_va: u64,
    confidence_w_dtype: u32, // 0=f16, 1=bf16, 2=f32
    total_vram_bytes: u64,
    is_fitq2: bool = false,
    main_proj_fitq: ?fitq2_proj.Projection = null,

    pub fn deinit(self: *MtpWeights) void {
        for (self.stages) |*st_w| st_w.arena.deinit(self.device);
        self.allocator.free(self.stages);
        self.globals_arena.deinit(self.device);
    }

    pub fn hasFitq2Mtp(src: *const fitq.Fitq2Source) bool {
        const meta = src.lookupMeta("mtp.0.attn.wq_a.weight") catch return false;
        return meta.kind == .@"packed" or meta.kind == .plain8;
    }

    pub fn hasFitq2MtpInPath(allocator: std.mem.Allocator, io: std.Io, model_path: []const u8) bool {
        var opened = fitq.openFitq2ContainerAndConfig(allocator, io, model_path, .deepseek41, false) catch return false;
        defer opened.c.close();
        const src: fitq.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
        return hasFitq2Mtp(&src);
    }

    pub fn hasMtpInDir(dir: *const SafetensorsDir) bool {
        if (dir.key_to_shard.contains("mtp.0.attn.wq_a.weight")) return true;
        if (dir.mtp_file) |*mf| {
            return mf.getTensor("mtp.0.attn.wq_a.weight") != null;
        }
        return false;
    }

    fn resolveFitq2Expert(
        src: *const fitq.Fitq2Source,
        name: []const u8,
        want_rows: u32,
        want_cols: u32,
    ) !fitq2_dense.MatPlan {
        const meta = try src.lookupMeta(name);
        switch (meta.kind) {
            .@"packed", .plain8 => {},
            else => return error.UnexpectedFitq2Kind,
        }
        if (meta.rank != 2) return error.InvalidFitqShape;
        const n_full: u32 = @intCast(meta.shape[0]);
        const k_full: u32 = @intCast(meta.shape[1]);
        if (n_full != want_rows or k_full != want_cols) return error.InvalidFitq2DenseShape;
        const plan = try fitq.ResolvedMatrixPlan.resolve(meta, .full, fitq.v2_codec_opts);
        if (plan.needs_reencode_plain8) return error.UnsupportedFitqExpertRotation;
        return .{ .name = meta.name, .plan = plan };
    }

    fn estimateFitq2StageBytes(
        src: *const fitq.Fitq2Source,
        dir: *SafetensorsDir,
        mc: *const model_config.ModelConfig,
        stage_idx: u32,
        ep_plan: MtpEpPlan,
    ) !struct { bytes: usize, sh_inter: u32 } {
        const h = mc.hidden_size;
        const hd = mc.head_dim;
        const q_rank = mc.q_lora_rank;
        const o_groups = ds41_cfg.oGroups(mc);
        const o_rank = mc.o_lora_rank;
        const o_grp_in = (mc.num_attention_heads * hd) / o_groups;
        const inter = mtpInterDim(mc);
        if (o_groups > fitq2_dense.MAX_O_GROUPS_LOCAL) return error.InvalidFitq2DenseShape;

        var pb: [160]u8 = undefined;
        var nb: [160]u8 = undefined;
        var total: usize = 2 * 1024 * 1024;
        const wq_a = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wq_a", .{stage_idx}), .{}, q_rank, h);
        const wq_b = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wq_b", .{stage_idx}), .{}, mc.num_attention_heads * hd, q_rank);
        const wkv = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wkv", .{stage_idx}), .{}, hd, h);
        const wo_b = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wo_b", .{stage_idx}), .{}, h, o_groups * o_rank);
        total += wq_a.arenaBytes() + wq_b.arenaBytes() + wkv.arenaBytes() + wo_b.arenaBytes();
        for (0..o_groups) |g| {
            const mp = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wo_a", .{stage_idx}), .{ .row_start = @as(u32, @intCast(g)) * o_rank, .row_count = o_rank }, o_groups * o_rank, o_grp_in);
            total += mp.arenaBytes();
        }
        const sh_w1_meta = try src.lookupMeta(try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w1.weight", .{stage_idx}));
        if (sh_w1_meta.rank != 2) return error.InvalidFitqShape;
        const sh_inter: u32 = @intCast(sh_w1_meta.shape[0]);
        const sh_w1 = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w1", .{stage_idx}), .{}, sh_inter, h);
        const sh_w3 = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w3", .{stage_idx}), .{}, sh_inter, h);
        const sh_w2 = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w2", .{stage_idx}), .{}, h, sh_inter);
        total += sh_w1.arenaBytes() + sh_w3.arenaBytes() + sh_w2.arenaBytes();

        const small_names = [_][]const u8{
            "hc_attn_fn",       "hc_attn_base",       "hc_attn_scale",
            "hc_ffn_fn",        "hc_ffn_base",        "hc_ffn_scale",
            "attn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight",
            "attn.attn_sink",   "ffn_norm.weight",    "ffn.gate.weight",
            "ffn.gate.bias",
        };
        for (small_names) |sn| {
            if (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.{s}", .{ stage_idx, sn }))) |tr| {
                total += tr.meta.numel() * 4 + 512;
            }
        }
        // Descriptor arrays for local routed experts
        total += 2 * @as(usize, ep_plan.n_experts_local) * @sizeOf(abi.Hix2FitqDesc) + 2 * 256;
        for (0..ep_plan.n_experts_local) |ei_loc| {
            const geid: u32 = @intCast(ei_loc * ep_plan.ep_world + ep_plan.ep_rank);
            const gu = try resolveFitq2Expert(src, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.gate_up", .{ stage_idx, geid }), 2 * inter, h);
            const dn = try resolveFitq2Expert(src, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.down", .{ stage_idx, geid }), h, inter);
            total += gu.arenaBytes() + dn.arenaBytes();
        }
        return .{ .bytes = total, .sh_inter = sh_inter };
    }

    /// Loads bundled FITQ 2.0 (`fq4`) DSpark weights (`mtp.0/1/2`) from an open Fitq2Source
    /// plus exact control tensors from `dir`. Preserves striped EP sharding across TP ranks.
    pub fn loadFitq2FromSourceEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        src: *const fitq.Fitq2Source,
        dir: *SafetensorsDir,
        mc: *const model_config.ModelConfig,
        ep_world_in: u32,
        ep_rank_in: u32,
        out_log: anytype,
    ) !MtpWeights {
        const n_stages: usize = @min(@max(@as(usize, mc.mtp_num_hidden_layers), 1), MAX_MTP_STAGES);
        const last_stage = n_stages - 1;
        const n_experts = ds41_cfg.dsparkExperts(mc);
        const ep_plan = planMtpEpSharding(n_experts, ep_world_in, ep_rank_in);
        const top_k = ds41_cfg.dsparkTopK(mc);
        const block_size = @min(ds41_cfg.dsparkBlockSize(mc), @as(u32, MAX_DRAFT_BLOCK));
        const n_taps: u32 = try validateDsparkTargets(mc);
        const markov_rank = if (mc.mtp_markov_rank > 0) mc.mtp_markov_rank else 256;
        const h = mc.hidden_size;
        const hd = mc.head_dim;
        const q_rank = mc.q_lora_rank;
        const o_groups = ds41_cfg.oGroups(mc);
        const o_rank = mc.o_lora_rank;
        const o_grp_in = (mc.num_attention_heads * hd) / o_groups;
        const mtp_inter = mtpInterDim(mc);
        if (o_groups > fitq2_dense.MAX_O_GROUPS_LOCAL) return error.InvalidFitq2DenseShape;

        var pb: [160]u8 = undefined;
        var nb: [256]u8 = undefined;
        const mp_plan = try fitq2_dense.resolveMat(src, &nb, "mtp.0.main_proj", .{}, h, n_taps * h);
        const main_norm_tr = try reqMtpTensor(dir, "mtp.0.main_norm.weight");
        const final_norm_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_emb_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.embed.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_head_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.head.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const conf_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.confidence_head.proj.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const glob_bytes: usize = 1024 * 1024 + mp_plan.arenaBytes() + main_norm_tr.bytes.len +
            final_norm_res.bytes.len + m_emb_res.bytes.len + m_head_res.bytes.len + conf_res.bytes.len + 8192;

        var globals_arena = try VramArena.init(device, dev_idx, glob_bytes, mem_kind);
        errdefer globals_arena.deinit(device);

        var glob_signs = fitq.SignCache.init(allocator);
        defer glob_signs.deinit();
        const main_proj_fitq = try mp_plan.upload(allocator, device, &globals_arena, src, &glob_signs);
        const main_norm = try uploadRawF16OrBf16(device, &globals_arena, main_norm_tr);
        const final_norm = try uploadNormF16OrBf16(allocator, device, &globals_arena, final_norm_res);

        if (m_emb_res.meta.dtype != m_head_res.meta.dtype) return error.UnsupportedDType;
        if (m_emb_res.meta.dtype != .bf16 and m_emb_res.meta.dtype != .f16) return error.UnsupportedDType;
        const markov_is_bf16 = (m_emb_res.meta.dtype == .bf16);
        const m_emb = try globals_arena.allocUpload(device, m_emb_res.bytes, 256);
        const m_head = try globals_arena.allocUpload(device, m_head_res.bytes, 256);
        const conf_w = try globals_arena.allocUpload(device, conf_res.bytes, 256);
        const conf_dtype: u32 = switch (conf_res.meta.dtype) {
            .f16 => 0,
            .bf16 => 1,
            .f32 => 2,
            else => return error.UnsupportedDType,
        };
        dir.releaseShards();

        var total_vram: u64 = globals_arena.usedBytes();
        const stages = try allocator.alloc(MtpStageWeights, n_stages);
        errdefer allocator.free(stages);
        var inited: usize = 0;
        errdefer for (stages[0..inited]) |*s| s.arena.deinit(device);

        for (0..n_stages) |si| {
            const s_u32: u32 = @intCast(si);
            const est = try estimateFitq2StageBytes(src, dir, mc, s_u32, ep_plan);
            var s_arena = try VramArena.init(device, dev_idx, est.bytes, mem_kind);
            errdefer s_arena.deinit(device);

            var s_signs = fitq.SignCache.init(allocator);
            defer s_signs.deinit();

            const hc_attn = MhcGpu{
                .fn_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_fn", .{s_u32}))),
                .base_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_base", .{s_u32}))),
                .scale_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_scale", .{s_u32}))),
            };
            const hc_ffn = MhcGpu{
                .fn_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_fn", .{s_u32}))),
                .base_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_base", .{s_u32}))),
                .scale_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_scale", .{s_u32}))),
            };
            const attn_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn_norm.weight", .{s_u32})));
            const q_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.q_norm.weight", .{s_u32})));
            const kv_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.kv_norm.weight", .{s_u32})));
            const attn_sink_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.attn_sink", .{s_u32})));

            const wq_a_p = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wq_a", .{s_u32}), .{}, q_rank, h);
            const wq_a_fitq = try wq_a_p.upload(allocator, device, &s_arena, src, &s_signs);
            const wq_b_p = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wq_b", .{s_u32}), .{}, mc.num_attention_heads * hd, q_rank);
            const wq_b_fitq = try wq_b_p.upload(allocator, device, &s_arena, src, &s_signs);
            const wkv_p = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wkv", .{s_u32}), .{}, hd, h);
            const wkv_fitq = try wkv_p.upload(allocator, device, &s_arena, src, &s_signs);
            var wo_a_fitq: [fitq2_dense.MAX_O_GROUPS_LOCAL]?fitq2_proj.Projection = @splat(null);
            for (0..o_groups) |g| {
                const mp = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wo_a", .{s_u32}), .{ .row_start = @as(u32, @intCast(g)) * o_rank, .row_count = o_rank }, o_groups * o_rank, o_grp_in);
                wo_a_fitq[g] = try mp.upload(allocator, device, &s_arena, src, &s_signs);
            }
            const wo_b_p = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.wo_b", .{s_u32}), .{}, h, o_groups * o_rank);
            const wo_b_fitq = try wo_b_p.upload(allocator, device, &s_arena, src, &s_signs);

            const ffn_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn_norm.weight", .{s_u32})));
            const gate_w = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.gate.weight", .{s_u32})));
            const gate_bias_va: u64 = if (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.gate.bias", .{s_u32}))) |br|
                try uploadConvertedF32(allocator, device, &s_arena, br)
            else
                0;

            const sh_w1_p = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w1", .{s_u32}), .{}, est.sh_inter, h);
            const sh_w1_fitq = try sh_w1_p.upload(allocator, device, &s_arena, src, &s_signs);
            const sh_w3_p = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w3", .{s_u32}), .{}, est.sh_inter, h);
            const sh_w3_fitq = try sh_w3_p.upload(allocator, device, &s_arena, src, &s_signs);
            const sh_w2_p = try fitq2_dense.resolveMat(src, &nb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w2", .{s_u32}), .{}, h, est.sh_inter);
            const sh_w2_fitq = try sh_w2_p.upload(allocator, device, &s_arena, src, &s_signs);

            var experts_fitq: ?fitq2_experts.Bank = null;
            if (ep_plan.n_experts_local > 0) {
                const gu_descs = try allocator.alloc(abi.Hix2FitqDesc, ep_plan.n_experts_local);
                defer allocator.free(gu_descs);
                const dn_descs = try allocator.alloc(abi.Hix2FitqDesc, ep_plan.n_experts_local);
                defer allocator.free(dn_descs);
                var gu_codes: u32 = 0;
                var dn_codes: u32 = 0;
                var gu_rot_in: u32 = 0;
                var gu_sign_va: u64 = 0;
                for (0..ep_plan.n_experts_local) |ei_loc| {
                    const geid: u32 = @intCast(ei_loc * ep_plan.ep_world + ep_plan.ep_rank);
                    const gu = try resolveFitq2Expert(src, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.gate_up", .{ s_u32, geid }), 2 * mtp_inter, h);
                    const dn = try resolveFitq2Expert(src, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.down", .{ s_u32, geid }), h, mtp_inter);
                    if ((dn.plan.rot_in != 1 and dn.plan.rot_in != 128) or mtp_inter % @max(gu.plan.rot_out, 1) != 0) {
                        return error.UnsupportedFitqExpertRotation;
                    }
                    const gu_desc = try fitq.uploadMatrixPlan(fitq.Fitq2Source, allocator, device, &s_arena, src, &s_signs, fitq.v2_codec_opts, gu.name, &gu.plan, null);
                    const dn_desc = try fitq.uploadMatrixPlan(fitq.Fitq2Source, allocator, device, &s_arena, src, &s_signs, fitq.v2_codec_opts, dn.name, &dn.plan, null);
                    if (ei_loc == 0) {
                        gu_rot_in = gu_desc.rot_in;
                        gu_sign_va = gu_desc.sign_in_va;
                    } else if (gu_desc.rot_in != gu_rot_in or gu_desc.sign_in_va != gu_sign_va) {
                        return error.NonUniformFitq2GateUpRotation;
                    }
                    gu_descs[ei_loc] = gu_desc;
                    dn_descs[ei_loc] = dn_desc;
                    gu_codes |= @as(u32, 1) << @intCast(gu_desc.code);
                    dn_codes |= @as(u32, 1) << @intCast(dn_desc.code);
                }
                const gu_sl = try s_arena.allocUpload(device, std.mem.sliceAsBytes(gu_descs), 64);
                const dn_sl = try s_arena.allocUpload(device, std.mem.sliceAsBytes(dn_descs), 64);
                experts_fitq = .{
                    .gate_up_descs_va = gu_sl.va,
                    .down_descs_va = dn_sl.va,
                    .gate_up_sign_va = gu_sign_va,
                    .gate_up_rot_in = gu_rot_in,
                    .gate_up_codes = gu_codes,
                    .down_codes = dn_codes,
                    .n_experts_local = ep_plan.n_experts_local,
                    .ep_rank = ep_plan.ep_rank,
                    .ep_world = ep_plan.ep_world,
                    .host_experts = 0,
                };
            }

            total_vram += s_arena.usedBytes();
            dir.releaseShards();

            const zero_mat: Mxfp8MatrixGpu = .{ .q_va = 0, .sc_va = 0, .n_rows = 0, .k_cols = 0 };
            var sh_w1_meta_mat = zero_mat;
            sh_w1_meta_mat.n_rows = est.sh_inter;
            sh_w1_meta_mat.k_cols = h;
            stages[si] = .{
                .arena = s_arena,
                .hc_attn = hc_attn,
                .hc_ffn = hc_ffn,
                .attn_norm_va = attn_norm.va,
                .attn_norm_is_bf16 = attn_norm.is_bf16,
                .q_norm_va = q_norm.va,
                .q_norm_is_bf16 = q_norm.is_bf16,
                .kv_norm_va = kv_norm.va,
                .kv_norm_is_bf16 = kv_norm.is_bf16,
                .attn_sink_va = attn_sink_va,
                .wq_a = zero_mat,
                .wq_b = zero_mat,
                .wkv = zero_mat,
                .wo_a_q_va = 0,
                .wo_a_sc_va = 0,
                .wo_a_group_n = o_rank,
                .wo_a_group_k = o_grp_in,
                .wo_a_q_stride = 0,
                .wo_a_sc_stride = 0,
                .wo_a_scale_2d32 = false,
                .wo_b = zero_mat,
                .ffn_norm_va = ffn_norm.va,
                .ffn_norm_is_bf16 = ffn_norm.is_bf16,
                .gate_w_va = gate_w.va,
                .gate_w_is_bf16 = gate_w.is_bf16,
                .gate_bias_va = gate_bias_va,
                .shared_w1 = sh_w1_meta_mat,
                .shared_w3 = zero_mat,
                .shared_w2 = zero_mat,
                .experts_w1_q_va = 0,
                .experts_w1_sc_va = 0,
                .experts_w3_q_va = 0,
                .experts_w3_sc_va = 0,
                .experts_w2_q_va = 0,
                .experts_w2_sc_va = 0,
                .w13_weight_stride = 0,
                .w13_scales_stride = 0,
                .w2_weight_stride = 0,
                .w2_scales_stride = 0,
                .wq_a_fitq = wq_a_fitq,
                .wq_b_fitq = wq_b_fitq,
                .wkv_fitq = wkv_fitq,
                .wo_a_fitq = wo_a_fitq,
                .n_wo_a_fitq = o_groups,
                .wo_b_fitq = wo_b_fitq,
                .shared_w1_fitq = sh_w1_fitq,
                .shared_w3_fitq = sh_w3_fitq,
                .shared_w2_fitq = sh_w2_fitq,
                .experts_fitq = experts_fitq,
            };
            inited += 1;
        }

        try out_log.print(
            "[dsv41-mtp] loaded {d} bundled FITQ2 DSpark/MTP stages (block={d} experts={d}/{d} ep={d}/{d} top_k={d} resident={d:.2} GiB)\n",
            .{ n_stages, block_size, ep_plan.n_experts_local, n_experts, ep_plan.ep_rank, ep_plan.ep_world, top_k, @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0) },
        );
        try out_log.flush();

        return .{
            .allocator = allocator,
            .device = device,
            .globals_arena = globals_arena,
            .stages = stages,
            .n_taps = n_taps,
            .block_size = block_size,
            .noise_token_id = mc.dspark_noise_token_id,
            .markov_rank = markov_rank,
            .n_experts = n_experts,
            .n_experts_local = ep_plan.n_experts_local,
            .ep_world = ep_plan.ep_world,
            .ep_rank = ep_plan.ep_rank,
            .top_k = top_k,
            .main_proj = .{ .q_va = 0, .sc_va = 0, .n_rows = h, .k_cols = n_taps * h },
            .main_norm_va = main_norm.va,
            .main_norm_is_bf16 = main_norm.is_bf16,
            .norm_va = final_norm.va,
            .norm_is_bf16 = final_norm.is_bf16,
            .markov_embed_va = m_emb.va,
            .markov_head_va = m_head.va,
            .markov_is_bf16 = markov_is_bf16,
            .confidence_proj_va = conf_w.va,
            .confidence_w_dtype = conf_dtype,
            .total_vram_bytes = total_vram,
            .is_fitq2 = true,
            .main_proj_fitq = main_proj_fitq,
        };
    }

    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        dir: *SafetensorsDir,
        mc: *const model_config.ModelConfig,
        out_log: anytype,
    ) !MtpWeights {
        return loadFromDirEx(allocator, device, dev_idx, mem_kind, dir, mc, 1, 0, out_log);
    }

    pub fn loadFromDirEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        dir: *SafetensorsDir,
        mc: *const model_config.ModelConfig,
        ep_world_in: u32,
        ep_rank_in: u32,
        out_log: anytype,
    ) !MtpWeights {
        const n_stages: usize = @min(@max(@as(usize, mc.mtp_num_hidden_layers), 1), MAX_MTP_STAGES);
        const last_stage = n_stages - 1;
        const n_experts = ds41_cfg.dsparkExperts(mc);
        const ep_plan = planMtpEpSharding(n_experts, ep_world_in, ep_rank_in);
        const top_k = ds41_cfg.dsparkTopK(mc);
        const block_size = @min(ds41_cfg.dsparkBlockSize(mc), @as(u32, MAX_DRAFT_BLOCK));
        const n_taps: u32 = try validateDsparkTargets(mc);
        const markov_rank = if (mc.mtp_markov_rank > 0) mc.mtp_markov_rank else 256;

        var nb: [256]u8 = undefined;
        // Measure globals (main_proj, main_norm, final norm, markov_head, confidence_head)
        const main_proj_w = try reqMtpTensor(dir, "mtp.0.main_proj.weight");
        const main_proj_s = (try getScaleTensor(dir, "mtp.0.main_proj")) orelse return error.MissingMtpWeights;
        const main_norm_tr = try reqMtpTensor(dir, "mtp.0.main_norm.weight");
        var glob_bytes: usize = 512 * 1024 + main_proj_w.bytes.len + main_proj_s.bytes.len + main_norm_tr.bytes.len + 3 * 512;
        const final_norm_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_emb_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.embed.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_head_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.head.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const conf_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.confidence_head.proj.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        glob_bytes += final_norm_res.bytes.len + m_emb_res.bytes.len + m_head_res.bytes.len + conf_res.bytes.len + 4096;

        var globals_arena = try VramArena.init(device, dev_idx, glob_bytes, mem_kind);
        errdefer globals_arena.deinit(device);

        const main_proj = try uploadMxfpMatrix(device, &globals_arena, dir, "mtp.0.main_proj", mc.quant_format);
        if (main_proj.k_cols != n_taps * mc.hidden_size) return error.InvalidWeightShape;
        const main_norm = try uploadRawF16OrBf16(device, &globals_arena, (try dir.getTensor("mtp.0.main_norm.weight")).?);
        const final_norm = try uploadNormF16OrBf16(allocator, device, &globals_arena, final_norm_res);

        if (m_emb_res.meta.dtype != m_head_res.meta.dtype) return error.UnsupportedDType;
        if (m_emb_res.meta.dtype != .bf16 and m_emb_res.meta.dtype != .f16) return error.UnsupportedDType;
        const markov_is_bf16 = (m_emb_res.meta.dtype == .bf16);
        const m_emb = try globals_arena.allocUpload(device, m_emb_res.bytes, 256);
        const m_head = try globals_arena.allocUpload(device, m_head_res.bytes, 256);
        const conf_w = try globals_arena.allocUpload(device, conf_res.bytes, 256);
        const conf_dtype: u32 = switch (conf_res.meta.dtype) {
            .f16 => 0,
            .bf16 => 1,
            .f32 => 2,
            else => return error.UnsupportedDType,
        };
        dir.releaseShards();

        var total_vram: u64 = globals_arena.usedBytes();
        const stages = try allocator.alloc(MtpStageWeights, n_stages);
        errdefer allocator.free(stages);
        var inited: usize = 0;
        errdefer for (stages[0..inited]) |*s| s.arena.deinit(device);

        const o_groups = ds41_cfg.oGroups(mc);
        const o_rank = mc.o_lora_rank;
        const o_grp_in = (mc.num_attention_heads * mc.head_dim) / o_groups;

        for (0..n_stages) |si| {
            const s_u32: u32 = @intCast(si);
            const s_bytes = try measureStageBytesEx(dir, s_u32, n_experts, ep_plan.ep_world, ep_plan.ep_rank);
            var s_arena = try VramArena.init(device, dev_idx, s_bytes, mem_kind);
            errdefer s_arena.deinit(device);

            const hc_attn = MhcGpu{
                .fn_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_fn", .{s_u32}))),
                .base_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_base", .{s_u32}))),
                .scale_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_attn_scale", .{s_u32}))),
            };
            const hc_ffn = MhcGpu{
                .fn_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_fn", .{s_u32}))),
                .base_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_base", .{s_u32}))),
                .scale_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.hc_ffn_scale", .{s_u32}))),
            };

            const attn_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn_norm.weight", .{s_u32})));
            const q_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.q_norm.weight", .{s_u32})));
            const kv_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.kv_norm.weight", .{s_u32})));
            const attn_sink_va = try uploadConvertedF32(allocator, device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.attn_sink", .{s_u32})));

            const wq_a = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wq_a", .{s_u32}), mc.quant_format);
            const wq_b = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wq_b", .{s_u32}), mc.quant_format);
            const wkv = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wkv", .{s_u32}), mc.quant_format);
            const wo_a = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wo_a", .{s_u32}), mc.quant_format);
            const wo_b = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wo_b", .{s_u32}), mc.quant_format);

            if (o_rank % 32 != 0 or o_grp_in % 32 != 0) return error.UnsupportedModelDimensions;
            const wo_a_q_stride = if (wo_a.is_mxfp4)
                @as(u64, o_rank) * (o_grp_in / 2)
            else
                @as(u64, o_rank) * o_grp_in;
            const wo_a_sc_stride: u64 = if (wo_a.scale_2d32)
                @as(u64, o_rank / 32) * (o_grp_in / 32)
            else
                @as(u64, o_rank) * (o_grp_in / 32);

            const ffn_norm = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn_norm.weight", .{s_u32})));
            const gate_w = try uploadRawF16OrBf16(device, &s_arena, try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.gate.weight", .{s_u32})));
            const gate_bias_va: u64 = if (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.gate.bias", .{s_u32}))) |br|
                try uploadConvertedF32(allocator, device, &s_arena, br)
            else
                0;

            const sh_w1 = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w1", .{s_u32}), mc.quant_format);
            const sh_w3 = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w3", .{s_u32}), mc.quant_format);
            const sh_w2 = try uploadMxfpMatrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w2", .{s_u32}), mc.quant_format);

            const mtp_inter = mtpInterDim(mc);
            var st_pbuf: [64]u8 = undefined;
            const st_pref = try std.fmt.bufPrint(&st_pbuf, "mtp.{d}", .{s_u32});
            const exp_is_mxfp4 = if (n_experts == 0) true else try detectStageExpertsIsMxfp4(dir, s_u32, mc.quant_format);
            const exp_w1 = try uploadStackedMxfpExpertsEx(allocator, device, &s_arena, dir, st_pref, n_experts, ep_plan.ep_world, ep_plan.ep_rank, "w1", mtp_inter, mc.hidden_size, exp_is_mxfp4);
            const exp_w3 = try uploadStackedMxfpExpertsEx(allocator, device, &s_arena, dir, st_pref, n_experts, ep_plan.ep_world, ep_plan.ep_rank, "w3", mtp_inter, mc.hidden_size, exp_is_mxfp4);
            const exp_w2 = try uploadStackedMxfpExpertsEx(allocator, device, &s_arena, dir, st_pref, n_experts, ep_plan.ep_world, ep_plan.ep_rank, "w2", mc.hidden_size, mtp_inter, exp_is_mxfp4);

            total_vram += s_arena.usedBytes();
            dir.releaseShards();

            stages[si] = .{
                .arena = s_arena,
                .hc_attn = hc_attn,
                .hc_ffn = hc_ffn,
                .attn_norm_va = attn_norm.va,
                .attn_norm_is_bf16 = attn_norm.is_bf16,
                .q_norm_va = q_norm.va,
                .q_norm_is_bf16 = q_norm.is_bf16,
                .kv_norm_va = kv_norm.va,
                .kv_norm_is_bf16 = kv_norm.is_bf16,
                .attn_sink_va = attn_sink_va,
                .wq_a = wq_a,
                .wq_b = wq_b,
                .wkv = wkv,
                .wo_a_q_va = wo_a.q_va,
                .wo_a_sc_va = wo_a.sc_va,
                .wo_a_group_n = o_rank,
                .wo_a_group_k = o_grp_in,
                .wo_a_q_stride = wo_a_q_stride,
                .wo_a_sc_stride = wo_a_sc_stride,
                .wo_a_scale_2d32 = wo_a.scale_2d32,
                .wo_a_is_mxfp4 = wo_a.is_mxfp4,
                .wo_b = wo_b,
                .ffn_norm_va = ffn_norm.va,
                .ffn_norm_is_bf16 = ffn_norm.is_bf16,
                .gate_w_va = gate_w.va,
                .gate_w_is_bf16 = gate_w.is_bf16,
                .gate_bias_va = gate_bias_va,
                .shared_w1 = sh_w1,
                .shared_w3 = sh_w3,
                .shared_w2 = sh_w2,
                .experts_is_mxfp4 = exp_is_mxfp4,
                .experts_w1_q_va = exp_w1.q_va,
                .experts_w1_sc_va = exp_w1.sc_va,
                .experts_w3_q_va = exp_w3.q_va,
                .experts_w3_sc_va = exp_w3.sc_va,
                .experts_w2_q_va = exp_w2.q_va,
                .experts_w2_sc_va = exp_w2.sc_va,
                .w13_weight_stride = exp_w1.weight_stride_u32,
                .w13_scales_stride = exp_w1.scales_stride,
                .w2_weight_stride = exp_w2.weight_stride_u32,
                .w2_scales_stride = exp_w2.scales_stride,
            };
            inited += 1;
        }

        try out_log.print(
            "[dsv41-mtp] loaded {d} DSpark/MTP stages (block={d} experts={d}/{d} ep={d}/{d} top_k={d} resident={d:.2} GiB)\n",
            .{ n_stages, block_size, ep_plan.n_experts_local, n_experts, ep_plan.ep_rank, ep_plan.ep_world, top_k, @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0) },
        );
        try out_log.flush();

        return .{
            .allocator = allocator,
            .device = device,
            .globals_arena = globals_arena,
            .stages = stages,
            .n_taps = n_taps,
            .block_size = block_size,
            .noise_token_id = mc.dspark_noise_token_id,
            .markov_rank = markov_rank,
            .n_experts = n_experts,
            .n_experts_local = ep_plan.n_experts_local,
            .ep_world = ep_plan.ep_world,
            .ep_rank = ep_plan.ep_rank,
            .top_k = top_k,
            .main_proj = main_proj,
            .main_norm_va = main_norm.va,
            .main_norm_is_bf16 = main_norm.is_bf16,
            .norm_va = final_norm.va,
            .norm_is_bf16 = final_norm.is_bf16,
            .markov_embed_va = m_emb.va,
            .markov_head_va = m_head.va,
            .markov_is_bf16 = markov_is_bf16,
            .confidence_proj_va = conf_w.va,
            .confidence_w_dtype = conf_dtype,
            .total_vram_bytes = total_vram,
        };
    }

    fn reqMtpTensor(dir: *SafetensorsDir, name: []const u8) !SafetensorsDir.LookupResult {
        return (try dir.getTensor(name)) orelse return error.MissingMtpWeights;
    }

    fn measureStageBytes(dir: *SafetensorsDir, stage_idx: u32, n_experts: u32) !usize {
        return measureStageBytesEx(dir, stage_idx, n_experts, 1, 0);
    }

    fn measureStageBytesEx(dir: *SafetensorsDir, stage_idx: u32, n_experts: u32, ep_world: u32, ep_rank: u32) !usize {
        var nb: [256]u8 = undefined;
        var total: usize = 2 * 1024 * 1024;
        const dense_prefixes = [_][]const u8{
            "attn.wq_a",             "attn.wq_b",             "attn.wkv",              "attn.wo_a", "attn.wo_b",
            "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2",
        };
        for (dense_prefixes) |p| {
            var pfx_buf: [256]u8 = undefined;
            const pfx = try std.fmt.bufPrint(&pfx_buf, "mtp.{d}.{s}", .{ stage_idx, p });
            const w_tr = (try dir.getTensor(try std.fmt.bufPrint(&nb, "{s}.weight", .{pfx}))) orelse return error.MissingMtpWeights;
            const s_tr = (try getScaleTensor(dir, pfx)) orelse return error.MissingMtpWeights;
            total += w_tr.bytes.len + s_tr.bytes.len + 512;
        }
        const small_names = [_][]const u8{
            "hc_attn_fn",       "hc_attn_base",       "hc_attn_scale",
            "hc_ffn_fn",        "hc_ffn_base",        "hc_ffn_scale",
            "attn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight",
            "attn.attn_sink",   "ffn_norm.weight",    "ffn.gate.weight",
            "ffn.gate.bias",
        };
        for (small_names) |sn| {
            if (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.{s}", .{ stage_idx, sn }))) |tr| {
                total += tr.meta.numel() * 4 + 512;
            }
        }
        const ep_plan = planMtpEpSharding(n_experts, ep_world, ep_rank);
        for (0..ep_plan.n_experts_local) |ei_loc| {
            const geid: usize = ei_loc * ep_plan.ep_world + ep_plan.ep_rank;
            inline for (.{ "w1", "w3", "w2" }) |part| {
                var pfx_buf: [256]u8 = undefined;
                const pfx = try std.fmt.bufPrint(&pfx_buf, "mtp.{d}.ffn.experts.{d}.{s}", .{ stage_idx, geid, part });
                const w_tr = (try dir.getTensor(try std.fmt.bufPrint(&nb, "{s}.weight", .{pfx}))) orelse return error.MissingMtpWeights;
                const s_tr = (try getScaleTensor(dir, pfx)) orelse return error.MissingMtpWeights;
                total += w_tr.bytes.len + s_tr.bytes.len + 64;
            }
        }
        return total;
    }

    pub const MtpFootprint = struct {
        weights_bytes: u64 = 0,
        kv_bytes: u64 = 0,
        scratch_bytes: u64 = 0,

        pub fn runtimeBytes(self: MtpFootprint) u64 {
            return self.kv_bytes +| self.scratch_bytes;
        }
    };

    pub fn estimateDirectoryFootprint(
        allocator: std.mem.Allocator,
        model_path: []const u8,
        mc: *const model_config.ModelConfig,
        max_prefill_chunk: u32,
    ) !MtpFootprint {
        return estimateDirectoryFootprintEx(allocator, model_path, mc, max_prefill_chunk, 1);
    }

    pub fn estimateDirectoryFootprintEx(
        allocator: std.mem.Allocator,
        model_path: []const u8,
        mc: *const model_config.ModelConfig,
        max_prefill_chunk: u32,
        tp_world: u32,
    ) !MtpFootprint {
        return estimateDirectoryFootprintWithIoEx(allocator, null, model_path, mc, max_prefill_chunk, tp_world);
    }

    pub fn estimateDirectoryFootprintWithIoEx(
        allocator: std.mem.Allocator,
        io_opt: ?std.Io,
        model_path: []const u8,
        mc: *const model_config.ModelConfig,
        max_prefill_chunk: u32,
        tp_world: u32,
    ) !MtpFootprint {
        if (std.mem.endsWith(u8, model_path, ".hix2pack") or mc.mtp_num_hidden_layers == 0) return .{};
        if (io_opt) |io| {
            if (mc.quant_format == .fitq and mc.quant_version == 2) {
                if (fitq.openFitq2ContainerAndConfig(allocator, io, model_path, .deepseek41, false)) |opened_val| {
                    var opened = opened_val;
                    defer opened.c.close();
                    const src: fitq.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
                    if (hasFitq2Mtp(&src)) {
                        var dir = try SafetensorsDir.open(allocator, model_path);
                        defer dir.deinit();
                        const n_stages: usize = @min(@max(@as(usize, mc.mtp_num_hidden_layers), 1), MAX_MTP_STAGES);
                        const last_stage = n_stages - 1;
                        const n_experts = ds41_cfg.dsparkExperts(mc);
                        const ep_plan = planMtpEpSharding(n_experts, tp_world, 0);
                        const top_k = ds41_cfg.dsparkTopK(mc);
                        const block_size: usize = @min(ds41_cfg.dsparkBlockSize(mc), @as(u32, MAX_DRAFT_BLOCK));
                        const n_taps: u32 = try validateDsparkTargets(mc);
                        const markov_rank = if (mc.mtp_markov_rank > 0) mc.mtp_markov_rank else 256;
                        var nb: [256]u8 = undefined;
                        const mp_plan = try fitq2_dense.resolveMat(&src, &nb, "mtp.0.main_proj", .{}, mc.hidden_size, n_taps * mc.hidden_size);
                        const main_norm_tr = try reqMtpTensor(&dir, "mtp.0.main_norm.weight");
                        const final_norm_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
                        const m_emb_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.embed.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
                        const m_head_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.head.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
                        const conf_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.confidence_head.proj.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
                        var weights_total: u64 = 1024 * 1024 + mp_plan.arenaBytes() + main_norm_tr.bytes.len +
                            final_norm_res.bytes.len + m_emb_res.bytes.len + m_head_res.bytes.len + conf_res.bytes.len + 8192;
                        var sh_inter: usize = if (mc.shared_expert_intermediate_size > 0) mc.shared_expert_intermediate_size else mtpInterDim(mc);
                        for (0..n_stages) |si| {
                            const est = try estimateFitq2StageBytes(&src, &dir, mc, @intCast(si), ep_plan);
                            weights_total += est.bytes;
                            sh_inter = @max(sh_inter, est.sh_inter);
                        }
                        const win_cap: u64 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
                        const hd: u64 = mc.head_dim;
                        const taps_elems: u64 = @as(u64, n_taps) * mc.hidden_size;
                        const kv_bytes: u64 = @as(u64, n_stages) * win_cap * hd * 2 + taps_elems * 2 + @as(u64, n_stages) * (MAX_DRAFT_BLOCK + 1) * hd * 2 + 4096;
                        const max_m: u64 = @max(@as(u64, max_prefill_chunk), block_size);
                        const h: u64 = mc.hidden_size;
                        const hc: u64 = @max(mc.hc_count, 4);
                        const n_heads: u64 = mc.num_attention_heads;
                        const o_groups: u64 = ds41_cfg.oGroups(mc);
                        const o_grp_in: u64 = (n_heads * hd) / o_groups;
                        const o_tot: u64 = ds41_cfg.oTotalRank(mc);
                        const inter: u64 = mtpInterDim(mc);
                        const tk: u64 = top_k;
                        const ne: u64 = n_experts;
                        const max_seed_k: usize = @intCast(@max(n_taps * h, @max(h, @max(mc.q_lora_rank, @max(o_grp_in, @max(o_tot, sh_inter))))));
                        var scr: u64 = 0;
                        scr += block_size * 4 + 256;
                        scr += max_m * n_taps * h * 2 + 256;
                        scr += max_m * h * 2 + 256;
                        scr += block_size * hc * h * 4 + 256;
                        scr += block_size * 24 * 4 * 2 + 512;
                        scr += block_size * 64 * 25 * 4 + 256;
                        scr += max_m * h * 4 + max_m * h * 2 * 2 + 1024;
                        scr += block_size * mc.q_lora_rank * 2 + 256;
                        scr += block_size * n_heads * hd * 2 * 2 + 512;
                        scr += max_m * hd * 2 + block_size * hd * 2 + 512;
                        scr += block_size * o_grp_in * 2 + block_size * mc.o_lora_rank * 2 + block_size * o_tot * 2 + 1024;
                        scr += block_size * ne * 4 * 2 + 512;
                        scr += block_size * tk * 4 * 2 + 512;
                        const max_padded = block_size * tk + ne * 32 + 64;
                        scr += max_padded * 4 + (max_padded / 4 + 16) * 4 + 256;
                        scr += @max(block_size * tk * inter, block_size * sh_inter) * 2 * 2 + 512;
                        scr += block_size * tk * h * 2 + block_size * h * 2 + 512;
                        scr += block_size * h * 2 * 2 + 512;
                        scr += block_size * mc.vocab_size * 4 + 256;
                        scr += block_size * markov_rank * 2 + 256;
                        scr += block_size * 4 + 256;
                        scr += @as(u64, max_m) * (max_seed_k + 8 * ((max_seed_k + 127) / 128)) + 3 * 128;
                        scr += fitq2_experts.Forward.scratchBytes(block_size, top_k, @intCast(h), @intCast(inter));
                        scr += 2 * 1024 * 1024 + 64;
                        return .{ .weights_bytes = weights_total, .kv_bytes = kv_bytes, .scratch_bytes = scr };
                    }
                } else |_| {}
            }
        }
        var dir = try SafetensorsDir.open(allocator, model_path);
        defer dir.deinit();
        if (!hasMtpInDir(&dir)) return .{};

        const n_stages: usize = @min(@max(@as(usize, mc.mtp_num_hidden_layers), 1), MAX_MTP_STAGES);
        const last_stage = n_stages - 1;
        const n_experts = ds41_cfg.dsparkExperts(mc);
        const ep_plan = planMtpEpSharding(n_experts, tp_world, 0);
        const top_k = ds41_cfg.dsparkTopK(mc);
        const block_size: usize = @min(ds41_cfg.dsparkBlockSize(mc), @as(u32, MAX_DRAFT_BLOCK));
        const n_taps: u32 = try validateDsparkTargets(mc);
        const markov_rank = if (mc.mtp_markov_rank > 0) mc.mtp_markov_rank else 256;

        var nb: [256]u8 = undefined;
        const main_proj_w = try reqMtpTensor(&dir, "mtp.0.main_proj.weight");
        const main_proj_s = (try getScaleTensor(&dir, "mtp.0.main_proj")) orelse return error.MissingMtpWeights;
        const main_norm_tr = try reqMtpTensor(&dir, "mtp.0.main_norm.weight");
        var weights_total: u64 = 512 * 1024 + main_proj_w.bytes.len + main_proj_s.bytes.len + main_norm_tr.bytes.len + 3 * 512;
        const final_norm_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_emb_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.embed.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_head_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.head.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const conf_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.confidence_head.proj.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        weights_total += final_norm_res.bytes.len + m_emb_res.bytes.len + m_head_res.bytes.len + conf_res.bytes.len + 4096;

        var sh_inter: usize = if (mc.shared_expert_intermediate_size > 0) mc.shared_expert_intermediate_size else mtpInterDim(mc);
        for (0..n_stages) |si| {
            const s_u32: u32 = @intCast(si);
            weights_total += try measureStageBytesEx(&dir, s_u32, n_experts, ep_plan.ep_world, 0);
            const sw1_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w1.weight", .{s_u32}))) orelse return error.MissingMtpWeights;
            if (sw1_res.meta.ndim == 2) sh_inter = @max(sh_inter, sw1_res.meta.shape[0]);
        }

        const win_cap: u64 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const hd: u64 = mc.head_dim;
        const taps_elems: u64 = @as(u64, n_taps) * mc.hidden_size;
        const win_bytes: u64 = win_cap * hd * 2;
        const kv_bytes: u64 = @as(u64, n_stages) * win_bytes + taps_elems * 2 + @as(u64, n_stages) * (MAX_DRAFT_BLOCK + 1) * hd * 2 + 4096;

        const max_m: u64 = @max(@as(u64, max_prefill_chunk), block_size);
        const h: u64 = mc.hidden_size;
        const hc: u64 = @max(mc.hc_count, 4);
        const n_heads: u64 = mc.num_attention_heads;
        const o_groups: u64 = ds41_cfg.oGroups(mc);
        const o_grp_in: u64 = (n_heads * hd) / o_groups;
        const o_tot: u64 = ds41_cfg.oTotalRank(mc);
        const inter: u64 = mtpInterDim(mc);
        const tk: u64 = top_k;
        const ne: u64 = n_experts;

        var scr: u64 = 0;
        scr += block_size * 4 + 256;
        scr += max_m * n_taps * h * 2 + 256;
        scr += max_m * h * 2 + 256;
        scr += block_size * hc * h * 4 + 256;
        scr += block_size * 24 * 4 * 2 + 512;
        scr += block_size * 64 * 25 * 4 + 256;
        scr += max_m * h * 4 + max_m * h * 2 * 2 + 1024;
        scr += block_size * mc.q_lora_rank * 2 + 256;
        scr += block_size * n_heads * hd * 2 * 2 + 512;
        scr += max_m * hd * 2 + block_size * hd * 2 + 512;
        scr += block_size * o_grp_in * 2 + block_size * mc.o_lora_rank * 2 + block_size * o_tot * 2 + 1024;
        scr += block_size * ne * 4 * 2 + 512;
        scr += block_size * tk * 4 * 2 + 512;
        const max_padded = block_size * tk + ne * 32 + 64;
        scr += max_padded * 4 + (max_padded / 4 + 16) * 4 + 256;
        scr += @max(block_size * tk * inter, block_size * sh_inter) * 2 * 2 + 512;
        scr += block_size * tk * h * 2 + block_size * h * 2 + 512;
        scr += block_size * h * 2 * 2 + 512;
        scr += block_size * mc.vocab_size * 4 + 256;
        scr += block_size * markov_rank * 2 + 256;
        scr += block_size * 4 + 256;
        scr += 2 * 1024 * 1024 + 64;

        return .{
            .weights_bytes = weights_total,
            .kv_bytes = kv_bytes,
            .scratch_bytes = scr,
        };
    }

    pub fn getScaleTensor(dir: *SafetensorsDir, prefix: []const u8) !?SafetensorsDir.LookupResult {
        var nb: [256]u8 = undefined;
        if (try dir.getTensor(try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix}))) |tr| return tr;
        if (try dir.getTensor(try std.fmt.bufPrint(&nb, "{s}.weight_scale_inv", .{prefix}))) |tr| return tr;
        return null;
    }

    pub fn detectStageExpertsIsMxfp4(
        dir: *SafetensorsDir,
        stage_idx: u32,
        quant_format: model_config.QuantFormat,
    ) !bool {
        var nb: [256]u8 = undefined;
        const pfx = try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.0.w1", .{stage_idx});
        var wb: [256]u8 = undefined;
        const q_tr = (try dir.getTensor(try std.fmt.bufPrint(&wb, "{s}.weight", .{pfx}))) orelse return error.MissingMtpWeights;
        const s_tr = (try getScaleTensor(dir, pfx)) orelse return error.MissingMtpWeights;
        if (q_tr.meta.ndim != 2 or s_tr.meta.ndim != 2) return error.InvalidWeightShape;
        if (q_tr.meta.dtype == .f8_e4m3) return false;
        if (q_tr.meta.dtype == .i8) return true;
        if (q_tr.meta.dtype != .u8) return error.InvalidWeightDType;
        const n_rows: u32 = @intCast(q_tr.meta.shape[0]);
        const raw_cols: u32 = @intCast(q_tr.meta.shape[1]);
        return !isMxfp8WeightTensor(q_tr.meta.dtype, n_rows, raw_cols, s_tr.meta.shape[0], s_tr.meta.shape[1], quant_format);
    }

    pub fn uploadMxfpMatrix(
        device: hal.DeviceHAL,
        arena: *VramArena,
        dir: *SafetensorsDir,
        prefix: []const u8,
        quant_format: model_config.QuantFormat,
    ) !Mxfp8MatrixGpu {
        var nb: [256]u8 = undefined;
        const q_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}))) orelse return error.MissingMtpWeights;
        const s_res = (try getScaleTensor(dir, prefix)) orelse return error.MissingMtpWeights;
        if (s_res.meta.dtype != .f8_e8m0 and s_res.meta.dtype != .u8) return error.InvalidScaleDType;
        if (q_res.meta.ndim != 2 or s_res.meta.ndim != 2) return error.InvalidWeightShape;
        const n_rows: u32 = @intCast(q_res.meta.shape[0]);
        const raw_cols: u32 = @intCast(q_res.meta.shape[1]);

        const is_mxfp8 = isMxfp8WeightTensor(q_res.meta.dtype, n_rows, raw_cols, s_res.meta.shape[0], s_res.meta.shape[1], quant_format);
        if (is_mxfp8) {
            if (q_res.meta.dtype != .f8_e4m3 and q_res.meta.dtype != .u8) return error.InvalidWeightDType;
            const tiled_rows = (n_rows + 31) / 32;
            const scale_2d32 = (s_res.meta.shape[0] == tiled_rows and n_rows != tiled_rows);
            if (!scale_2d32 and s_res.meta.shape[0] != n_rows) return error.InvalidScaleShape;
            if (s_res.meta.shape[1] != raw_cols / 32) return error.InvalidScaleShape;
            const q_s = try arena.allocUpload(device, q_res.bytes, 256);
            const sc_s = try arena.allocUpload(device, s_res.bytes, 256);
            return .{
                .q_va = q_s.va,
                .sc_va = sc_s.va,
                .n_rows = n_rows,
                .k_cols = raw_cols,
                .group_size = 32,
                .scale_2d32 = scale_2d32,
                .is_mxfp4 = false,
            };
        }
        if (q_res.meta.dtype != .i8 and q_res.meta.dtype != .u8) return error.InvalidWeightDType;
        const k_cols = raw_cols * 2;
        if (s_res.meta.shape[0] != n_rows or s_res.meta.shape[1] != k_cols / 32) return error.InvalidScaleShape;
        const q_s = try arena.allocUpload(device, q_res.bytes, 256);
        const sc_s = try arena.allocUpload(device, s_res.bytes, 256);
        return .{
            .q_va = q_s.va,
            .sc_va = sc_s.va,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .group_size = 32,
            .scale_2d32 = false,
            .is_mxfp4 = true,
        };
    }

    pub fn uploadMxfp8Matrix(
        device: hal.DeviceHAL,
        arena: *VramArena,
        dir: *SafetensorsDir,
        prefix: []const u8,
    ) !Mxfp8MatrixGpu {
        return uploadMxfpMatrix(device, arena, dir, prefix, .mxfp8);
    }

    pub const MxfpStackedExperts = struct {
        q_va: u64,
        sc_va: u64,
        weight_stride_u32: u32,
        scales_stride: u32,
    };

    pub fn uploadStackedMxfpExperts(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *VramArena,
        dir: *SafetensorsDir,
        layer_prefix: []const u8,
        n_experts: u32,
        part: []const u8,
        expected_n: u32,
        expected_k: u32,
        is_mxfp4: bool,
    ) !MxfpStackedExperts {
        return uploadStackedMxfpExpertsEx(allocator, device, arena, dir, layer_prefix, n_experts, 1, 0, part, expected_n, expected_k, is_mxfp4);
    }

    pub fn uploadStackedMxfpExpertsEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *VramArena,
        dir: *SafetensorsDir,
        layer_prefix: []const u8,
        n_experts: u32,
        ep_world: u32,
        ep_rank: u32,
        part: []const u8,
        expected_n: u32,
        expected_k: u32,
        is_mxfp4: bool,
    ) !MxfpStackedExperts {
        const ep_plan = planMtpEpSharding(n_experts, ep_world, ep_rank);
        const n_loc: usize = ep_plan.n_experts_local;
        var nb: [256]u8 = undefined;
        const q_bytes_per_exp = if (is_mxfp4)
            @as(usize, expected_n) * (expected_k / 2)
        else
            @as(usize, expected_n) * expected_k;
        const sc_bytes_per_exp = @as(usize, expected_n) * (expected_k / 32);
        const q_slice = try arena.alloc(n_loc * q_bytes_per_exp, 256);
        const sc_slice = try arena.alloc(n_loc * sc_bytes_per_exp, 256);

        if (arena.buf.host_ptr) |hp| {
            if (n_loc >= 8 and dir.mtp_file == null) {
                const ExpertReadLoc = struct {
                    q_fd_idx: u32 = 0,
                    q_off: u64 = 0,
                    sc_fd_idx: u32 = 0,
                    sc_off: u64 = 0,
                };
                var fd_map = std.StringHashMap(u32).init(allocator);
                defer {
                    var it = fd_map.keyIterator();
                    while (it.next()) |kp| allocator.free(kp.*);
                    fd_map.deinit();
                }
                var fds: std.ArrayList(st.Fd) = .empty;
                defer {
                    for (fds.items) |fd| engram_mod.closeNvmeFd(fd);
                    fds.deinit(allocator);
                }
                const jobs = try allocator.alloc(ExpertReadLoc, n_loc);
                defer allocator.free(jobs);

                var used_fast = true;
                for (0..n_loc) |ei_loc| {
                    const geid: usize = ei_loc * ep_plan.ep_world + ep_plan.ep_rank;
                    const p_pref = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.{s}", .{ layer_prefix, geid, part });
                    var wb: [256]u8 = undefined;
                    var q_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&wb, "{s}.weight", .{p_pref}))) orelse {
                        used_fast = false;
                        break;
                    };
                    defer q_loc.deinit(allocator);
                    var s_loc_opt = try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&wb, "{s}.scale", .{p_pref}));
                    if (s_loc_opt == null) {
                        s_loc_opt = try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&wb, "{s}.weight_scale_inv", .{p_pref}));
                    }
                    var s_loc = s_loc_opt orelse return error.MissingMtpWeights;
                    defer s_loc.deinit(allocator);

                    if (is_mxfp4) {
                        if (q_loc.dtype != .i8 and q_loc.dtype != .u8) return error.InvalidWeightDType;
                    } else {
                        if (q_loc.dtype != .f8_e4m3 and q_loc.dtype != .u8) return error.InvalidWeightDType;
                    }
                    if (s_loc.dtype != .f8_e8m0 and s_loc.dtype != .u8) return error.InvalidScaleDType;
                    if (q_loc.byte_len != q_bytes_per_exp or s_loc.byte_len != sc_bytes_per_exp) return error.InvalidWeightShape;

                    const q_fd_idx = fd_map.get(q_loc.shard_path) orelse blk_q: {
                        const fd = try engram_mod.openNvmeFd(q_loc.shard_path, true);
                        errdefer engram_mod.closeNvmeFd(fd);
                        const dup = try allocator.dupe(u8, q_loc.shard_path);
                        errdefer allocator.free(dup);
                        const idx: u32 = @intCast(fds.items.len);
                        try fds.append(allocator, fd);
                        try fd_map.put(dup, idx);
                        break :blk_q idx;
                    };
                    const sc_fd_idx = fd_map.get(s_loc.shard_path) orelse blk_s: {
                        const fd = try engram_mod.openNvmeFd(s_loc.shard_path, true);
                        errdefer engram_mod.closeNvmeFd(fd);
                        const dup = try allocator.dupe(u8, s_loc.shard_path);
                        errdefer allocator.free(dup);
                        const idx: u32 = @intCast(fds.items.len);
                        try fds.append(allocator, fd);
                        try fd_map.put(dup, idx);
                        break :blk_s idx;
                    };
                    jobs[ei_loc] = .{
                        .q_fd_idx = q_fd_idx,
                        .q_off = q_loc.file_offset,
                        .sc_fd_idx = sc_fd_idx,
                        .sc_off = s_loc.file_offset,
                    };
                }

                if (used_fast) {
                    const LoadWorker = struct {
                        hp: [*]u8,
                        q_off_base: usize,
                        sc_off_base: usize,
                        q_bytes: usize,
                        sc_bytes: usize,
                        fds: []const st.Fd,
                        jobs: []const ExpertReadLoc,
                        next_idx: std.atomic.Value(usize),
                        err: ?anyerror = null,
                        err_lock: std.atomic.Mutex = .unlocked,

                        fn run(ctx: *@This()) void {
                            while (true) {
                                const ei = ctx.next_idx.fetchAdd(1, .monotonic);
                                if (ei >= ctx.jobs.len) break;
                                const j = ctx.jobs[ei];
                                const qd = ctx.hp[ctx.q_off_base + ei * ctx.q_bytes ..][0..ctx.q_bytes];
                                const sd = ctx.hp[ctx.sc_off_base + ei * ctx.sc_bytes ..][0..ctx.sc_bytes];
                                engram_mod.preadExact(ctx.fds[j.q_fd_idx], qd, j.q_off) catch |e| {
                                    while (!ctx.err_lock.tryLock()) {}
                                    if (ctx.err == null) ctx.err = e;
                                    ctx.err_lock.unlock();
                                    return;
                                };
                                engram_mod.preadExact(ctx.fds[j.sc_fd_idx], sd, j.sc_off) catch |e| {
                                    while (!ctx.err_lock.tryLock()) {}
                                    if (ctx.err == null) ctx.err = e;
                                    ctx.err_lock.unlock();
                                    return;
                                };
                            }
                        }
                    };
                    var lctx = LoadWorker{
                        .hp = hp,
                        .q_off_base = q_slice.offset,
                        .sc_off_base = sc_slice.offset,
                        .q_bytes = q_bytes_per_exp,
                        .sc_bytes = sc_bytes_per_exp,
                        .fds = fds.items,
                        .jobs = jobs,
                        .next_idx = std.atomic.Value(usize).init(0),
                    };
                    const nw = @min(@as(usize, 8), jobs.len);
                    var ths: [8]?std.Thread = @splat(null);
                    for (0..nw) |wi| {
                        ths[wi] = std.Thread.spawn(.{}, LoadWorker.run, .{&lctx}) catch null;
                        if (ths[wi] == null) break;
                    }
                    var any = false;
                    for (ths[0..nw]) |t| {
                        if (t != null) any = true;
                    }
                    if (!any) {
                        LoadWorker.run(&lctx);
                    } else {
                        for (ths[0..nw]) |t| {
                            if (t) |th| th.join();
                        }
                    }
                    if (lctx.err) |e| return e;
                    return .{
                        .q_va = q_slice.va,
                        .sc_va = sc_slice.va,
                        .weight_stride_u32 = @intCast(q_bytes_per_exp / 4),
                        .scales_stride = @intCast(sc_bytes_per_exp),
                    };
                }
            }
        }

        for (0..n_loc) |ei_loc| {
            const geid: usize = ei_loc * ep_plan.ep_world + ep_plan.ep_rank;
            const p_pref = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.{s}", .{ layer_prefix, geid, part });
            var wb: [256]u8 = undefined;
            const q_res = try reqMtpTensor(dir, try std.fmt.bufPrint(&wb, "{s}.weight", .{p_pref}));
            const s_res = (try getScaleTensor(dir, p_pref)) orelse return error.MissingMtpWeights;
            if (is_mxfp4) {
                if (q_res.meta.dtype != .i8 and q_res.meta.dtype != .u8) return error.InvalidWeightDType;
            } else {
                if (q_res.meta.dtype != .f8_e4m3 and q_res.meta.dtype != .u8) return error.InvalidWeightDType;
            }
            if (s_res.meta.dtype != .f8_e8m0 and s_res.meta.dtype != .u8) return error.InvalidScaleDType;
            if (q_res.bytes.len != q_bytes_per_exp or s_res.bytes.len != sc_bytes_per_exp) return error.InvalidWeightShape;
            try arena.copyIn(device, .{ .va = q_slice.va + ei_loc * q_bytes_per_exp, .offset = q_slice.offset + ei_loc * q_bytes_per_exp, .size = q_bytes_per_exp }, q_res.bytes);
            try arena.copyIn(device, .{ .va = sc_slice.va + ei_loc * sc_bytes_per_exp, .offset = sc_slice.offset + ei_loc * sc_bytes_per_exp, .size = sc_bytes_per_exp }, s_res.bytes);
        }
        return .{
            .q_va = q_slice.va,
            .sc_va = sc_slice.va,
            .weight_stride_u32 = @intCast(q_bytes_per_exp / 4),
            .scales_stride = @intCast(sc_bytes_per_exp),
        };
    }

    const Uploaded = struct { va: u64, is_bf16: bool };

    fn uploadRawF16OrBf16(device: hal.DeviceHAL, arena: *VramArena, res: SafetensorsDir.LookupResult) !Uploaded {
        if (res.meta.dtype != .bf16 and res.meta.dtype != .f16) return error.UnsupportedDType;
        const s = try arena.allocUpload(device, res.bytes, 256);
        return .{ .va = s.va, .is_bf16 = (res.meta.dtype == .bf16) };
    }

    fn uploadNormF16OrBf16(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *VramArena, res: SafetensorsDir.LookupResult) !Uploaded {
        if (res.meta.dtype == .f32) {
            if (res.bytes.len % 4 != 0) return error.LengthMismatch;
            const n = res.bytes.len / 4;
            const f16_b = try allocator.alloc(u8, n * 2);
            defer allocator.free(f16_b);
            for (0..n) |i| {
                const f: f32 = @bitCast(std.mem.readInt(u32, res.bytes[i * 4 ..][0..4], .little));
                const h: f16 = @floatCast(f);
                std.mem.writeInt(u16, f16_b[i * 2 ..][0..2], @bitCast(h), .little);
            }
            const s = try arena.allocUpload(device, f16_b, 256);
            return .{ .va = s.va, .is_bf16 = false };
        }
        return uploadRawF16OrBf16(device, arena, res);
    }

    fn uploadConvertedF32(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *VramArena, res: SafetensorsDir.LookupResult) !u64 {
        const n = res.meta.numel();
        switch (res.meta.dtype) {
            .f32 => return (try arena.allocUpload(device, res.bytes, 256)).va,
            .f16 => {
                const tmp = try allocator.alloc(f32, n);
                defer allocator.free(tmp);
                for (0..n) |i| tmp[i] = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little))));
                return (try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256)).va;
            },
            .bf16 => {
                const tmp = try allocator.alloc(f32, n);
                defer allocator.free(tmp);
                for (0..n) |i| tmp[i] = @bitCast(@as(u32, std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little)) << 16);
                return (try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256)).va;
            },
            else => return error.UnsupportedDType,
        }
    }
};

pub const MtpKvState = struct {
    arena: VramArena,
    window_vas: [MAX_MTP_STAGES]u64,
    last_main_hidden_va: u64,
    backup_win_va: u64, // [n_stages, MAX_DRAFT_BLOCK + 1, head_dim] f16
    window_cap: u32,
    head_dim: u32,
    taps_elems: u32,
    next_main_pos: u32 = 0,
    has_seeded: bool = false,

    pub fn setRdnaMode(self: *MtpRuntime, is_rdna: bool) void {
        self.mk.is_rdna = is_rdna;
        for (self.peers) |*p| p.mk.is_rdna = is_rdna;
    }

    pub fn init(device: hal.DeviceHAL, dev_idx: u32, mem_kind: hal.MemKind, mc: *const model_config.ModelConfig, n_stages: usize, n_taps: u32) !MtpKvState {
        const win_cap: u32 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const hd: u32 = mc.head_dim;
        const taps_elems: u32 = n_taps * mc.hidden_size;
        const win_bytes = @as(usize, win_cap) * hd * 2;
        const total = n_stages * win_bytes + taps_elems * 2 + n_stages * (MAX_DRAFT_BLOCK + 1) * hd * 2 + 4096;
        var arena = try VramArena.init(device, dev_idx, total, mem_kind);
        errdefer arena.deinit(device);

        var window_vas: [MAX_MTP_STAGES]u64 = @splat(0);
        for (0..n_stages) |si| {
            window_vas[si] = (try arena.alloc(win_bytes, 256)).va;
        }
        const last_mh = (try arena.alloc(taps_elems * 2, 256)).va;
        const bkup = (try arena.alloc(n_stages * (MAX_DRAFT_BLOCK + 1) * hd * 2, 256)).va;
        return .{
            .arena = arena,
            .window_vas = window_vas,
            .last_main_hidden_va = last_mh,
            .backup_win_va = bkup,
            .window_cap = win_cap,
            .head_dim = hd,
            .taps_elems = taps_elems,
        };
    }

    pub fn deinit(self: *MtpKvState, device: hal.DeviceHAL) void {
        self.arena.deinit(device);
    }

    pub fn reset(self: *MtpKvState) void {
        self.next_main_pos = 0;
        self.has_seeded = false;
    }
};

pub const MtpKernels = struct {
    mxfp8_gemv: hal.KernelDesc,
    mxfp8_gemv_fast: ?hal.KernelDesc,
    mxfp8_gemv_fast_w1: ?hal.KernelDesc,
    mxfp8_gemv_m8: ?hal.KernelDesc,
    mxfp8_gemv_m8_w1: ?hal.KernelDesc,
    mxfp8_gemv_m8_16t: ?hal.KernelDesc = null,
    mxfp8_w13_swiglu_m8: ?hal.KernelDesc = null,
    mxfp8_w13_swiglu_m8_w1: ?hal.KernelDesc = null,
    mxfp8_gemm: hal.KernelDesc,
    mxfp8_gemm_64: ?hal.KernelDesc,
    mxfp8_gemm_64x128: ?hal.KernelDesc = null,
    mxfp8_w8a8_sdot4_64x128: ?hal.KernelDesc = null,
    mxfp4_gemv: hal.KernelDesc,
    mxfp4_gemv_m8: ?hal.KernelDesc,
    mxfp4_gemm: hal.KernelDesc,
    mxfp4_gemm_64: ?hal.KernelDesc,
    mxfp4_moe_gemv: hal.KernelDesc,
    mxfp4_moe_gemm: hal.KernelDesc,
    mxfp4_moe_gemm_16x128: ?hal.KernelDesc = null,
    mxfp8_moe_gemv: hal.KernelDesc,
    mxfp8_moe_gemm: hal.KernelDesc,
    mxfp8_moe_gemm_16x128: ?hal.KernelDesc = null,
    mxfp8_wo_a_gemv: ?hal.KernelDesc,
    mxfp8_wo_a_gemm: ?hal.KernelDesc,
    concat_taps: hal.KernelDesc,
    kv_commit: hal.KernelDesc,
    sparse_attn: hal.KernelDesc,
    sparse_attn_mqa: ?hal.KernelDesc,
    markov_bias: hal.KernelDesc,
    markov_bias_step: ?hal.KernelDesc,
    confidence: hal.KernelDesc,
    mxfp_moe_sort: hal.KernelDesc,
    safe_scale_f32_to_f16: hal.KernelDesc,
    /// True on AMD RDNA (HIP) backends; prefers 4-wave GEMV over 1-wave `_w1` and avoids over-tiled `16x128` MXFP4 MoE at low local pairs.
    is_rdna: bool = false,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, dev_idx: u32, hsaco_dir: []const u8) !MtpKernels {
        const mxfp_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mxfp_gemm.hsaco");
        const em_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_engram_mtp.hsaco");
        var out: MtpKernels = undefined;
        out.is_rdna = false;
        try kernel_bundle.loadRequiredInto(&out, device, mxfp_mod, .{
            .mxfp8_gemv = "hix2_mxfp8_w8a16_gemv",
            .mxfp8_gemm = "hix2_mxfp8_w8a16_gemm",
            .mxfp4_gemv = "hix2_mxfp4_gemv_f16",
            .mxfp4_gemm = "hix2_mxfp4_gemm_f16",
            .mxfp4_moe_gemv = "hix2_mxfp4_moe_gemv_f16",
            .mxfp4_moe_gemm = "hix2_mxfp4_moe_gemm_f16",
            .mxfp8_moe_gemv = "hix2_mxfp8_moe_w8a16_gemv",
            .mxfp8_moe_gemm = "hix2_mxfp8_moe_w8a16_gemm",
        });
        try kernel_bundle.loadOptionalInto(&out, device, mxfp_mod, .{
            .mxfp8_gemv_fast = "hix2_mxfp8_w8a16_gemv_fast",
            .mxfp8_gemv_fast_w1 = "hix2_mxfp8_w8a16_gemv_fast_w1",
            .mxfp8_gemv_m8 = "hix2_mxfp8_w8a16_gemv_m8",
            .mxfp8_gemv_m8_w1 = "hix2_mxfp8_w8a16_gemv_m8_w1",
            .mxfp8_gemv_m8_16t = "hix2_mxfp8_w8a16_gemv_m8_16t",
            .mxfp8_w13_swiglu_m8 = "hix2_mxfp8_w13_swiglu_m8",
            .mxfp8_w13_swiglu_m8_w1 = "hix2_mxfp8_w13_swiglu_m8_w1",
            .mxfp8_gemm_64 = "hix2_mxfp8_w8a16_gemm_64x64",
            .mxfp8_gemm_64x128 = "hix2_mxfp8_w8a16_gemm_64x128",
            .mxfp8_w8a8_sdot4_64x128 = "hix2_mxfp8_w8a8_sdot4_gemm_64x128",
            .mxfp4_gemv_m8 = "hix2_mxfp4_gemv_f16_m8",
            .mxfp4_gemm_64 = "hix2_mxfp4_gemm_64x64",
            .mxfp4_moe_gemm_16x128 = "hix2_mxfp4_moe_gemm_16x128_f16",
            .mxfp8_moe_gemm_16x128 = "hix2_mxfp8_moe_w8a16_gemm_16x128",
            .mxfp8_wo_a_gemv = "hix2_mxfp8_wo_a_gemv",
            .mxfp8_wo_a_gemm = "hix2_mxfp8_wo_a_gemm",
        }, .allow_missing);
        try kernel_bundle.loadRequiredInto(&out, device, em_mod, .{
            .concat_taps = "hix2_ds41_dspark_concat_taps",
            .kv_commit = "hix2_ds41_dspark_kv_commit",
            .sparse_attn = "hix2_ds41_dspark_sparse_attn",
            .markov_bias = "hix2_ds41_dspark_markov_bias",
            .confidence = "hix2_ds41_dspark_confidence",
            .mxfp_moe_sort = "hix2_ds41_mxfp_moe_sort",
            .safe_scale_f32_to_f16 = "hix2_ds41_safe_scale_f32_to_f16",
        });
        try kernel_bundle.loadOptionalInto(&out, device, em_mod, .{
            .sparse_attn_mqa = "hix2_ds41_dspark_sparse_attn_mqa",
            .markov_bias_step = "hix2_ds41_dspark_markov_bias_step",
        }, .allow_missing);
        return out;
    }
};

pub const BaseDs41Kernels = struct {
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    mhc_gates_p1: hal.KernelDesc,
    mhc_gates_p2: hal.KernelDesc,
    mhc_pre_mix: hal.KernelDesc,
    mhc_combine: hal.KernelDesc,
    mhc_collapse: hal.KernelDesc,
    rope_partial: hal.KernelDesc,
    strided_copy_2d: hal.KernelDesc,
    copy_rows: hal.KernelDesc,
    router_p1: hal.KernelDesc,
    router_p2: hal.KernelDesc,
    clamped_swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    dense_bf16_gemv: hal.KernelDesc,
    argmax_f32: hal.KernelDesc,
    argmax_pair_f32: ?hal.KernelDesc = null,
    ep_filter_routes: ?hal.KernelDesc = null,
};

comptime {
    if (@sizeOf(abi.Hix2Ds41Bf16GemvArgs) != 48) {
        @compileError("Hix2Ds41Bf16GemvArgs must be 48 bytes");
    }
}

pub fn launchMxfpMatmul(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    mk: *const MtpKernels,
    mat: Mxfp8MatrixGpu,
    is_mxfp4: bool,
    a_va: u64,
    m_tokens: u32,
    out_va: u64,
) !void {
    if (is_mxfp4) {
        const args = abi.Hix2Mxfp4GemmArgs{
            .a_va = a_va,
            .a_scale_va = 0,
            .b_q_va = mat.q_va,
            .b_scale_va = mat.sc_va,
            .c_va = out_va,
            .m_tokens = m_tokens,
            .n_rows = mat.n_rows,
            .k_cols = mat.k_cols,
            .ldc = mat.n_rows,
            .out_f32 = 0,
            .use_slc = 0,
            .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
            .split_k = 1,
        };
        if (m_tokens > 1 and m_tokens <= 8 and mk.mxfp4_gemv_m8 != null) {
            try device.submitKernelEx(q, mk.mxfp4_gemv_m8.?, .{ (mat.n_rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
        } else if (m_tokens <= 8) {
            try device.submitKernelEx(q, mk.mxfp4_gemv, .{ (mat.n_rows + 1) / 2, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
        } else if (m_tokens > 32 and mk.mxfp4_gemm_64 != null) {
            try device.submitKernelEx(q, mk.mxfp4_gemm_64.?, .{ (mat.n_rows + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
        } else {
            try device.submitKernelEx(q, mk.mxfp4_gemm, .{ (mat.n_rows + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
        }
        return;
    }

    const lflags: u32 = abi.HIX2_MXFP_LAYOUT_N_MAJOR |
        (if (mat.scale_2d32) abi.HIX2_MXFP_LAYOUT_SCALE_2D32 else 0);
    const args = abi.Hix2Mxfp8GemmArgs{
        .a_va = a_va,
        .a_scale_va = 0,
        .b_q_va = mat.q_va,
        .b_scale_va = mat.sc_va,
        .c_va = out_va,
        .m_tokens = m_tokens,
        .n_rows = mat.n_rows,
        .k_cols = mat.k_cols,
        .ldc = mat.n_rows,
        .group_size = mat.group_size,
        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
        .a_scale_k_groups = 0,
        .out_f32 = 0,
        .use_slc = 0,
        .layout_flags = lflags,
    };
    const aligned_nm32 = mat.group_size == 32 and (mat.k_cols & 31) == 0 and (mat.q_va & 15) == 0 and (a_va & 15) == 0;
    if (m_tokens == 1 and mk.mxfp8_gemv_fast_w1 != null and aligned_nm32 and mat.n_rows <= 32768 and mat.k_cols <= 8192) {
        try device.submitKernelEx(q, mk.mxfp8_gemv_fast_w1.?, .{ (mat.n_rows + 1) / 2, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else if (m_tokens == 1 and mk.mxfp8_gemv_fast != null and aligned_nm32) {
        try device.submitKernelEx(q, mk.mxfp8_gemv_fast.?, .{ (mat.n_rows + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else if (m_tokens > 1 and m_tokens <= 8 and mk.mxfp8_gemv_m8_16t != null and aligned_nm32 and mat.n_rows >= 8192 and mat.k_cols >= 512 and mat.k_cols <= 1536) {
        try device.submitKernelEx(q, mk.mxfp8_gemv_m8_16t.?, .{ (mat.n_rows + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else if (!mk.is_rdna and m_tokens > 1 and m_tokens <= 8 and mk.mxfp8_gemv_m8_w1 != null and aligned_nm32 and mat.n_rows <= 8192) {
        try device.submitKernelEx(q, mk.mxfp8_gemv_m8_w1.?, .{ mat.n_rows, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else if (m_tokens > 1 and m_tokens <= 8 and mk.mxfp8_gemv_m8 != null) {
        try device.submitKernelEx(q, mk.mxfp8_gemv_m8.?, .{ (mat.n_rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else if (m_tokens <= 8) {
        try device.submitKernelEx(q, mk.mxfp8_gemv, .{ (mat.n_rows + 1) / 2, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else if ((mat.k_cols % 32 == 0) and (mat.group_size >= 16 and mat.group_size % 16 == 0) and mk.mxfp8_gemm_64x128 != null) {
        try device.submitKernelEx(q, mk.mxfp8_gemm_64x128.?, .{ (mat.n_rows + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else if (m_tokens > 32 and mk.mxfp8_gemm_64 != null) {
        try device.submitKernelEx(q, mk.mxfp8_gemm_64.?, .{ (mat.n_rows + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else {
        try device.submitKernelEx(q, mk.mxfp8_gemm, .{ (mat.n_rows + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }
}

/// Dispatches the MXFP8 W8A8 sdot4 64x128 kernel. Callers must pass VRAM-resident
/// `a_q_va` / `a_sc_va` (never `.host_pinned`, which triggers N_tiles x PCIe re-reads).
pub fn launchMxfp8W8a8Sdot4Matmul(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    mk: *const MtpKernels,
    mat: Mxfp8MatrixGpu,
    a_q_va: u64,
    a_sc_va: u64,
    m_tokens: u32,
    embed_head_dim: u32,
    out_va: u64,
) !bool {
    const k = mk.mxfp8_w8a8_sdot4_64x128 orelse return false;
    if (mat.is_mxfp4 or m_tokens <= 8 or mat.group_size != 32 or (mat.k_cols & 31) != 0 or (embed_head_dim & 31) != 0 or a_q_va == 0 or a_sc_va == 0) {
        return false;
    }
    const lflags: u32 = abi.HIX2_MXFP_LAYOUT_N_MAJOR |
        (if (mat.scale_2d32) abi.HIX2_MXFP_LAYOUT_SCALE_2D32 else 0);
    const args = abi.Hix2Mxfp8GemmArgs{
        .a_va = a_q_va,
        .a_scale_va = a_sc_va,
        .b_q_va = mat.q_va,
        .b_scale_va = mat.sc_va,
        .c_va = out_va,
        .m_tokens = m_tokens,
        .n_rows = mat.n_rows,
        .k_cols = mat.k_cols,
        .ldc = mat.n_rows,
        .group_size = 32,
        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
        .a_scale_k_groups = mat.k_cols / 32,
        .out_f32 = 0,
        .use_slc = 0,
        .layout_flags = lflags,
    };
    try device.submitKernelEx(q, k, .{ (mat.n_rows + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    return true;
}

pub fn launchMxfp8Matmul(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    mk: *const MtpKernels,
    mat: Mxfp8MatrixGpu,
    a_va: u64,
    m_tokens: u32,
    out_va: u64,
) !void {
    return launchMxfpMatmul(device, q, mk, mat, mat.is_mxfp4, a_va, m_tokens, out_va);
}

pub fn canUseMxfp8W13Swiglu(
    mk: *const MtpKernels,
    w1: Mxfp8MatrixGpu,
    w3: Mxfp8MatrixGpu,
    m_tokens: u32,
    a_va: u64,
) bool {
    if (m_tokens == 0 or m_tokens > 8) return false;
    if (w1.is_mxfp4 or w3.is_mxfp4) return false;
    if (w1.n_rows != w3.n_rows or w1.k_cols != w3.k_cols) return false;
    if (w1.group_size != 32 or w3.group_size != 32 or (w1.k_cols & 31) != 0) return false;
    if (w1.scale_2d32 != w3.scale_2d32) return false;
    if ((a_va & 15) != 0 or (w1.q_va & 15) != 0 or (w3.q_va & 15) != 0) return false;
    if (m_tokens == 1) return mk.mxfp8_w13_swiglu_m8_w1 != null;
    return mk.mxfp8_w13_swiglu_m8 != null;
}

pub fn buildMxfp8W13SwigluArgs(
    w1: Mxfp8MatrixGpu,
    w3: Mxfp8MatrixGpu,
    a_va: u64,
    m_tokens: u32,
    out_va: u64,
    limit: f32,
) abi.Hix2Mxfp8W13SwigluArgs {
    const lflags: u32 = abi.HIX2_MXFP_LAYOUT_N_MAJOR |
        (if (w1.scale_2d32) abi.HIX2_MXFP_LAYOUT_SCALE_2D32 else 0);
    return .{
        .a_va = a_va,
        .w1_q_va = w1.q_va,
        .w1_scale_va = w1.sc_va,
        .w3_q_va = w3.q_va,
        .w3_scale_va = w3.sc_va,
        .c_va = out_va,
        .m_tokens = m_tokens,
        .n_rows = w1.n_rows,
        .k_cols = w1.k_cols,
        .ldc = w1.n_rows,
        .group_size = w1.group_size,
        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
        .layout_flags = lflags,
        .limit = limit,
    };
}

pub const DraftMoeDispatch = struct {
    block_m: u32,
    max_blocks: u32,
    use_16x128: bool,
};

pub fn selectDraftMoeDispatchEx(
    mk: *const MtpKernels,
    is_mxfp4: bool,
    ep_world: u32,
    b: u32,
    pairs: u32,
    n_experts: u32,
    h: u32,
    inter: u32,
    w13_weight_stride: u32,
    w2_weight_stride: u32,
) DraftMoeDispatch {
    const ep_w = @max(@as(u32, 1), ep_world);
    const pairs_per_rank = (pairs + ep_w - 1) / ep_w;
    const rdna_sparse_mxfp4 = mk.is_rdna and is_mxfp4 and pairs_per_rank <= 16;
    const has_16 = if (is_mxfp4) mk.mxfp4_moe_gemm_16x128 != null else mk.mxfp8_moe_gemm_16x128 != null;
    const can_16 = !rdna_sparse_mxfp4 and b > 1 and has_16 and (h & 31) == 0 and (inter & 31) == 0 and (w13_weight_stride & 3) == 0 and (w2_weight_stride & 3) == 0;
    if (can_16) {
        return .{
            .block_m = 16,
            .max_blocks = @min(pairs, n_experts) + (pairs + 15) / 16,
            .use_16x128 = true,
        };
    }
    return .{
        .block_m = 4,
        .max_blocks = (pairs + @min(pairs, n_experts) * 3) / 4 + 1,
        .use_16x128 = false,
    };
}

pub fn selectDraftMoeDispatch(
    mk: *const MtpKernels,
    is_mxfp4: bool,
    b: u32,
    pairs: u32,
    n_experts: u32,
    h: u32,
    inter: u32,
    w13_weight_stride: u32,
    w2_weight_stride: u32,
) DraftMoeDispatch {
    return selectDraftMoeDispatchEx(mk, is_mxfp4, 1, b, pairs, n_experts, h, inter, w13_weight_stride, w2_weight_stride);
}

pub const MtpDraftOutput = struct {
    tokens: [MAX_DRAFT_BLOCK]u32,
    confidences: [MAX_DRAFT_BLOCK]f32,
    len: usize,
};

pub const DsparkPatch = struct {
    ka_off: u32,
    kind: enum(u8) { main_pos, draft_pos, last_main_hidden, window_va },
    stage: u8 = 0,
    lane: u8 = 0,
};

pub const MtpPeerInit = struct {
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mw: *const MtpWeights,
    bk: BaseDs41Kernels,
};

const MtpPeerRank = struct {
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mw: *const MtpWeights,
    mk: MtpKernels,
    bk: BaseDs41Kernels,
    scratch: VramArena,
    ids_s: arena_mod.VramSlice,
    taps_f16_va: u64,
    main_x_va: u64,
    res_va: u64,
    gates_va: u64,
    prev_gates_va: u64,
    mhc_part_va: u64,
    layer_in_va: u64,
    norm_out_va: u64,
    qr_va: u64,
    q_va: u64,
    kv_va: u64,
    draft_kv_va: u64,
    o_va: u64,
    wo_a_in_va: u64,
    wo_a_out_va: u64,
    grouped_va: u64,
    delta_va: u64,
    router_sc_va: u64,
    router_ch_va: u64,
    eids_va: u64,
    eweights_va: u64,
    filt_eids_va: u64,
    filt_wts_va: u64,
    sorted_ids_va: u64,
    expert_ids_va: u64,
    num_pad_va: u64,
    gate_buf_va: u64,
    up_buf_va: u64,
    routed_out_va: u64,
    shared_out_va: u64,
    hidden_pre_va: u64 = 0,
    hidden_norm_va: u64 = 0,
    logits_s: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    argmax_val_s: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    next_tok_s: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    fitq2_kernels: ?fitq.Fitq2Kernels = null,
    fitq2_proj_scratch: ?fitq2_proj.Scratch = null,
    fitq2_moe: ?fitq2_experts.Forward = null,
};

const MtpRankView = struct {
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mw: *const MtpWeights,
    mk: *const MtpKernels,
    bk: *const BaseDs41Kernels,
    scratch: *VramArena,
    fitq2_kernels: ?*const fitq.Fitq2Kernels = null,
    fitq2_proj_scratch: ?fitq2_proj.Scratch = null,
    fitq2_moe: ?*const fitq2_experts.Forward = null,
    ids_s: arena_mod.VramSlice,
    taps_f16_va: u64,
    main_x_va: u64,
    res_va: u64,
    gates_va: u64,
    prev_gates_va: u64,
    mhc_part_va: u64,
    layer_in_va: u64,
    norm_out_va: u64,
    qr_va: u64,
    q_va: u64,
    kv_va: u64,
    draft_kv_va: u64,
    o_va: u64,
    wo_a_in_va: u64,
    wo_a_out_va: u64,
    grouped_va: u64,
    delta_va: u64,
    router_sc_va: u64,
    router_ch_va: u64,
    eids_va: u64,
    eweights_va: u64,
    filt_eids_va: u64,
    filt_wts_va: u64,
    sorted_ids_va: u64,
    expert_ids_va: u64,
    num_pad_va: u64,
    gate_buf_va: u64,
    up_buf_va: u64,
    routed_out_va: u64,
    shared_out_va: u64,

    fn sub(self: MtpRankView, device: hal.DeviceHAL, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try device.submitKernelEx(self.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }

    fn launchMat(
        self: MtpRankView,
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mxfp: Mxfp8MatrixGpu,
        fitq_opt: ?fitq2_proj.Projection,
        x_va: u64,
        tokens: u32,
        out_va: u64,
        cap_patches: ?*std.ArrayList(DsparkPatch),
        cap_graph: ?*const aql_graph.AqlGraph,
        patch_kind: ?@FieldType(DsparkPatch, "kind"),
        patch_stage: u8,
    ) !void {
        const opts: hal.DispatchOpts = .{ .flush_doorbell = false };
        if (fitq_opt) |proj| {
            const fk = self.fitq2_kernels orelse return error.MissingFitq2Kernels;
            const scr = self.fitq2_proj_scratch orelse return error.InsufficientFitq2ProjectionScratch;
            const k = proj.desc.k_cols;
            const quant = abi.Hix2FitqQuantA8Blk128Args{
                .x_va = x_va,
                .sign_in_va = proj.desc.sign_in_va,
                .out_i8_va = scr.activation.va,
                .out_sc_va = scr.scales.va,
                .out_sum_va = scr.sums.va,
                .n_rows = tokens,
                .k_cols = k,
                .rot_in = proj.desc.rot_in,
                .x_stride = k,
                .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
                ._pad = 0,
            };
            const lds: u32 = if (proj.desc.rot_in > 1024) 16384 else 0;
            try device.submitKernelEx(self.q, fk.quant_a8_blk128, .{ tokens, 1, 1 }, .{ 256, 1, 1 }, lds, std.mem.asBytes(&quant), null, opts);
            if (patch_kind) |pk| {
                try MtpRuntime.recordPatchTo(allocator, cap_patches, cap_graph, pk, patch_stage, @offsetOf(abi.Hix2FitqQuantA8Blk128Args, "x_va"));
            }
            try proj.submitWithOpts(device, self.q, fk, scr, x_va, k, out_va, proj.desc.r_total, tokens, opts, .{ .skip_quant = true });
        } else {
            try launchMxfp8Matmul(device, self.q, self.mk, mxfp, x_va, tokens, out_va);
            if (patch_kind) |pk| {
                try MtpRuntime.recordPatchTo(allocator, cap_patches, cap_graph, pk, patch_stage, if (mxfp.is_mxfp4) @offsetOf(abi.Hix2Mxfp4GemmArgs, "a_va") else @offsetOf(abi.Hix2Mxfp8GemmArgs, "a_va"));
            }
        }
    }
};

// The packed 20-row draft path uses the MXFP companion's GEMV kernels.
// Bundled FITQ2 drafts keep the upstream projection and scratch path.
pub fn batchEligible(bundled_fitq2: bool, world: u32, block: u32, sharded: bool, stages: usize, top_k: u32, cap: usize) bool {
    return !bundled_fitq2 and world == 4 and sharded and block == 5 and stages == 3 and top_k == 3 and cap >= 20;
}

/// GEMV and GEMM have different reduction trees. Keep the GEMV path for
/// each packed slice, including the final four or two rows.
fn batchMatmul(device: hal.DeviceHAL, q: hal.QueueHandle, mk: *const MtpKernels, mat: Mxfp8MatrixGpu, a: u64, b: u32, out: u64) !void {
    var start: u32 = 0;
    while (start < b) : (start += 8) {
        try launchMxfp8Matmul(device, q, mk, mat, a + @as(u64, start) * mat.k_cols * 2, @min(8, b - start), out + @as(u64, start) * mat.n_rows * 2);
    }
}

/// The denoiser is lane-major. Only the sampled IDs are step-major so
/// the TP argmax sees contiguous independent lanes at each Markov step.
pub const DraftBatch = struct {
    n: usize,
    kv: [4][4]*const MtpKvState = undefined,
    anchors: [4]u32 = undefined,
    embeds: [4]u64,
    heads: [4]u64,
    embed_bf16: bool,
    head_bf16: bool,

    pub fn compare(a: MtpDraftOutput, b: MtpDraftOutput) !void {
        if (a.len != 5 or b.len != 5 or !std.mem.eql(u32, a.tokens[0..5], b.tokens[0..5])) return error.DraftBatchIdMismatch;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(a.confidences[0..5]), std.mem.sliceAsBytes(b.confidences[0..5]))) return error.DraftBatchScoreMismatch;
    }
    pub fn snapshotSize(self: *const DraftBatch) usize {
        const kv = self.kv[0][0];
        return self.n * 4 * 3 * kv.window_cap * kv.head_dim * 2;
    }
    pub fn windows(self: *const DraftBatch, device: hal.DeviceHAL, buf: []u8, restore: bool) !void {
        try self.check();
        var cursor: usize = 0;
        for (0..4) |ri| for (self.kv[ri][0..self.n]) |kv| {
            const size = @as(usize, kv.window_cap) * kv.head_dim * 2;
            for (kv.window_vas[0..3]) |va| {
                const dst = buf[cursor..][0..size];
                const offset = va - kv.arena.buf.va;
                if (restore) try device.copyH2D(kv.arena.buf, offset, dst) else try device.copyD2H(dst, kv.arena.buf, offset);
                cursor += size;
            }
        };
        if (cursor != buf.len) return error.InvalidDraftWindow;
    }
    fn check(self: *const DraftBatch) !void {
        if (self.n < 2 or self.n > 4) return error.InvalidDraftLanes;
        for (0..4) |ri| {
            for (self.kv[ri][0..self.n], 0..) |kv, i| {
                if (!kv.has_seeded or kv.window_cap != 128 or kv.next_main_pos != self.kv[0][i].next_main_pos) return error.InvalidDraftWindow;
                for (self.kv[ri][0..i]) |prev| if (prev == kv or prev.window_vas[0] == kv.window_vas[0]) return error.AliasedDraftLanes;
            }
        }
    }
};

test "deepseek41 FITQ2 batched DSpark restricts sharding and isolates lanes" {
    try std.testing.expect(batchEligible(false, 4, 5, true, 3, 3, 20));
    try std.testing.expect(!batchEligible(true, 4, 5, true, 3, 3, 4096));
    for ([_]u32{ 1, 2, 3, 8 }) |tp| try std.testing.expect(!batchEligible(false, tp, 5, true, 3, 3, 4096));
    try std.testing.expect(!batchEligible(false, 4, 5, false, 3, 3, 4096));
    try std.testing.expect(!batchEligible(false, 4, 6, true, 3, 3, 4096));
    try std.testing.expect(!batchEligible(false, 4, 5, true, 3, 3, 19));
    var input: DraftBatch = undefined;
    for ([_]usize{ 0, 1, 5 }) |invalid| {
        input.n = invalid;
        try std.testing.expectError(error.InvalidDraftLanes, input.check());
    }
    var kv: [4][4]MtpKvState = undefined;
    for (0..4) |r| for (0..4) |i| {
        kv[r][i].has_seeded = true;
        kv[r][i].window_cap = 128;
        kv[r][i].next_main_pos = @intCast(i * 233 + 3);
        kv[r][i].window_vas[0] = i + 1;
        input.kv[r][i] = &kv[r][i];
    };
    input.n = 4;
    try input.check();
    kv[3][3].next_main_pos += 1;
    try std.testing.expectError(error.InvalidDraftWindow, input.check());
    input.n = 3;
    try input.check();
    kv[3][2].next_main_pos += 1;
    try std.testing.expectError(error.InvalidDraftWindow, input.check());
    input.n = 2;
    try input.check();
    input.kv[0][1] = input.kv[0][0];
    try std.testing.expectError(error.AliasedDraftLanes, input.check());
}

pub const MtpRuntime = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mc: model_config.ModelConfig,
    mw: *const MtpWeights,
    mk: MtpKernels,
    bk: BaseDs41Kernels,

    scratch: VramArena,
    ids_s: arena_mod.VramSlice,
    taps_f16_va: u64,
    main_x_va: u64,
    res_va: u64,
    gates_va: u64,
    prev_gates_va: u64,
    mhc_part_va: u64,
    layer_in_va: u64,
    norm_out_va: u64,
    qr_va: u64,
    q_va: u64,
    kv_va: u64,
    draft_kv_va: u64,
    o_va: u64,
    wo_a_in_va: u64,
    wo_a_out_va: u64,
    grouped_va: u64,
    delta_va: u64,
    router_sc_va: u64,
    router_ch_va: u64,
    eids_va: u64,
    eweights_va: u64,
    filt_eids_va: u64 = 0,
    filt_wts_va: u64 = 0,
    sorted_ids_va: u64,
    expert_ids_va: u64,
    num_pad_va: u64,
    gate_buf_va: u64,
    up_buf_va: u64,
    routed_out_va: u64,
    shared_out_va: u64,
    hidden_pre_va: u64,
    hidden_norm_va: u64,
    logits_s: arena_mod.VramSlice,
    argmax_val_s: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    markov_embeds_va: u64,
    conf_s: arena_mod.VramSlice,
    next_tok_s: arena_mod.VramSlice,
    logits_row_host: []f32,
    draft_graphs: [abi.HIX2_TP_MAX_WORLD]?aql_graph.AqlGraph = @splat(null),
    draft_patches: [abi.HIX2_TP_MAX_WORLD]std.ArrayList(DsparkPatch) = @splat(.empty),
    markov_graphs: [MAX_DRAFT_BLOCK][abi.HIX2_TP_MAX_WORLD]?aql_graph.AqlGraph = @splat(@splat(null)),
    conf_graph: ?aql_graph.AqlGraph = null,
    draft_graph_embed_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    draft_graph_head_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    draft_graph_b: u32 = 0,
    draft_graph_score_count: u32 = 0,
    draft_graph_lm_rows: u32 = 0,
    joint_lm_prefix: bool = false,
    batch_enabled: bool = false,
    fitq_trace: ?*FitqTrace = null,
    greedy_score_limit: u32 = 0,
    draft_graph_n_ranks: usize = 0,
    draft_graph_markov_ranks: usize = 0,
    draft_graph_fused: bool = false,
    draft_graph_need_argmax: bool = false,
    draft_graph_head_sharded: bool = false,
    enforce_zero_eager_decode: bool = false,
    peers: []MtpPeerRank = &.{},
    tp_group: ?*tp_group_mod.TpGroup = null,
    tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    head_sharded: bool = false,
    head_vocab_local: u32 = 0,
    fitq2_kernels: ?fitq.Fitq2Kernels = null,
    fitq2_proj_scratch: ?fitq2_proj.Scratch = null,
    fitq2_moe: ?fitq2_experts.Forward = null,

    pub fn setRdnaMode(self: *MtpRuntime, is_rdna: bool) void {
        self.mk.is_rdna = is_rdna;
        for (self.peers) |*p| p.mk.is_rdna = is_rdna;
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
        mc: model_config.ModelConfig,
        mw: *const MtpWeights,
        bk: BaseDs41Kernels,
        max_prefill_chunk: u32,
    ) !MtpRuntime {
        return initEx(allocator, io, device, dev_idx, q, sig, hsaco_dir, mem_kind, mc, mw, bk, max_prefill_chunk, &.{}, null, false, 0);
    }

    pub fn initEx(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        mc: model_config.ModelConfig,
        mw: *const MtpWeights,
        bk: BaseDs41Kernels,
        max_prefill_chunk: u32,
        peer_inits: []const MtpPeerInit,
        tp_group: ?*tp_group_mod.TpGroup,
        head_sharded: bool,
        head_vocab_local: u32,
    ) !MtpRuntime {
        const is_ep = (mw.ep_world > 1);
        if (is_ep and (peer_inits.len + 1 != mw.ep_world or tp_group == null or bk.ep_filter_routes == null)) {
            return error.UnsupportedTpGeometry;
        }
        if (head_sharded and (!is_ep or head_vocab_local == 0 or head_vocab_local * mw.ep_world != mc.vocab_size or bk.argmax_pair_f32 == null)) {
            return error.UnsupportedTpGeometry;
        }
        const mk = try MtpKernels.load(allocator, io, device, dev_idx, hsaco_dir);
        const fitq2_k0: ?fitq.Fitq2Kernels = if (mw.is_fitq2) try fitq.Fitq2Kernels.load(allocator, io, device, dev_idx, hsaco_dir) else null;
        const batch_enabled = batchEligible(mw.is_fitq2, mw.ep_world, mw.block_size, head_sharded, mw.stages.len, mw.top_k, max_prefill_chunk) and
            util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_DRAFT_BATCH") orelse "0");
        const b: usize = if (batch_enabled) 20 else mw.block_size;
        const max_m: usize = @max(@as(usize, max_prefill_chunk), b);
        const h: usize = mc.hidden_size;
        const hc: usize = @max(mc.hc_count, 4);
        const n_heads: usize = mc.num_attention_heads;
        const hd: usize = mc.head_dim;
        const o_groups = ds41_cfg.oGroups(&mc);
        const o_grp_in = (n_heads * hd) / o_groups;
        const o_tot = ds41_cfg.oTotalRank(&mc);
        const inter = mtpInterDim(&mc);
        var sh_inter: usize = if (mc.shared_expert_intermediate_size > 0) mc.shared_expert_intermediate_size else inter;
        for (mw.stages) |st_w| sh_inter = @max(sh_inter, st_w.shared_w1.n_rows);
        const tk = mw.top_k;
        const ne = mw.n_experts;

        var tot: usize = 0;
        tot += b * 4 + 256; // ids
        tot += max_m * mw.n_taps * h * 2 + 256; // taps_f16
        tot += max_m * h * 2 + 256; // main_x
        tot += b * hc * h * 4 + 256; // res (f32)
        tot += b * 24 * 4 * 2 + 512; // gates + prev_gates
        tot += b * 64 * 25 * 4 + 256; // mhc_part
        tot += max_m * h * 4 + max_m * h * 2 * 2 + 1024; // layer_in (f32), norm_out, delta
        tot += b * mc.q_lora_rank * 2 + 256;
        tot += b * n_heads * hd * 2 * 2 + 512; // q, o
        tot += max_m * hd * 2 + b * hd * 2 + 512; // kv (main), draft_kv
        tot += b * o_grp_in * 2 + b * mc.o_lora_rank * 2 + b * o_tot * 2 + 1024;
        tot += b * ne * 4 * 2 + 512;
        tot += b * tk * 4 * 2 + 512;
        if (is_ep) tot += b * tk * 4 * 2 + 512; // filt_eids + filt_wts
        const max_padded = b * tk + ne * 32 + 64;
        tot += max_padded * 4 + (max_padded / 4 + 16) * 4 + 256;
        tot += @max(b * tk * inter, b * sh_inter) * 2 * 2 + 512; // gate_buf, up_buf
        tot += b * tk * h * 2 + b * h * 2 + 512; // routed_out, shared_out
        const fitq2_max_k: usize = @max(mw.n_taps * h, @max(h, @max(mc.q_lora_rank, @max(o_grp_in, @max(o_tot, sh_inter)))));
        if (mw.is_fitq2) {
            tot += max_m * (fitq2_max_k + 8 * ((fitq2_max_k + 127) / 128)) + 3 * 128;
            tot += fitq2_experts.Forward.scratchBytes(b, tk, @intCast(h), @intCast(inter));
        }
        const r0_tot = tot + b * h * 2 * 2 + 512 + b * mc.vocab_size * 4 + 256 + b * mw.markov_rank * 2 + 256 + b * 4 + 256 + 128;
        const peer_head_extra: usize = if (head_sharded) b * h * 2 * 2 + 512 + b * @as(usize, head_vocab_local) * 4 + 256 + 128 else 0;
        const peer_tot = tot + peer_head_extra;

        var scratch = try VramArena.init(device, dev_idx, r0_tot + 2 * 1024 * 1024, mem_kind);
        errdefer scratch.deinit(device);

        const logits_row_host = try allocator.alloc(f32, mc.vocab_size);
        errdefer allocator.free(logits_row_host);

        var peers: []MtpPeerRank = &.{};
        var peers_inited: usize = 0;
        var tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        tp_queues[0] = q;
        errdefer {
            for (peers[0..peers_inited]) |*p| p.scratch.deinit(device);
            if (peers.len > 0) allocator.free(peers);
        }
        if (is_ep) {
            peers = try allocator.alloc(MtpPeerRank, peer_inits.len);
            for (peer_inits, 0..) |pi, idx| {
                const p_mk = try MtpKernels.load(allocator, io, device, pi.dev_idx, hsaco_dir);
                const p_fk: ?fitq.Fitq2Kernels = if (mw.is_fitq2) try fitq.Fitq2Kernels.load(allocator, io, device, pi.dev_idx, hsaco_dir) else null;
                var p_scr = try VramArena.init(device, pi.dev_idx, peer_tot + 2 * 1024 * 1024, mem_kind);
                errdefer p_scr.deinit(device);
                const p_fitq_proj_scr: ?fitq2_proj.Scratch = if (mw.is_fitq2) try fitq2_proj.Scratch.alloc(&p_scr, @intCast(max_m), @intCast(fitq2_max_k)) else null;
                const p_fitq_moe: ?fitq2_experts.Forward = if (mw.is_fitq2) try fitq2_experts.Forward.init(&p_scr, p_fk.?, @intCast(b), tk, @intCast(h), @intCast(inter)) else null;
                peers[idx] = .{
                    .dev_idx = pi.dev_idx,
                    .q = pi.q,
                    .sig = pi.sig,
                    .mw = pi.mw,
                    .mk = p_mk,
                    .bk = pi.bk,
                    .scratch = p_scr,
                    .fitq2_kernels = p_fk,
                    .fitq2_proj_scratch = p_fitq_proj_scr,
                    .fitq2_moe = p_fitq_moe,
                    .ids_s = try p_scr.alloc(b * 4, 256),
                    .taps_f16_va = (try p_scr.alloc(max_m * mw.n_taps * h * 2, 256)).va,
                    .main_x_va = (try p_scr.alloc(max_m * h * 2, 256)).va,
                    .res_va = (try p_scr.alloc(b * hc * h * 4, 256)).va,
                    .gates_va = (try p_scr.alloc(b * 24 * 4, 256)).va,
                    .prev_gates_va = (try p_scr.alloc(b * 24 * 4, 256)).va,
                    .mhc_part_va = (try p_scr.alloc(b * 64 * 25 * 4, 256)).va,
                    .layer_in_va = (try p_scr.alloc(max_m * h * 4, 256)).va,
                    .norm_out_va = (try p_scr.alloc(max_m * h * 2, 256)).va,
                    .qr_va = (try p_scr.alloc(b * mc.q_lora_rank * 2, 256)).va,
                    .q_va = (try p_scr.alloc(b * n_heads * hd * 2, 256)).va,
                    .kv_va = (try p_scr.alloc(max_m * hd * 2, 256)).va,
                    .draft_kv_va = (try p_scr.alloc(b * hd * 2, 256)).va,
                    .o_va = (try p_scr.alloc(b * n_heads * hd * 2, 256)).va,
                    .wo_a_in_va = (try p_scr.alloc(b * o_grp_in * 2, 256)).va,
                    .wo_a_out_va = (try p_scr.alloc(b * mc.o_lora_rank * 2, 256)).va,
                    .grouped_va = (try p_scr.alloc(b * o_tot * 2, 256)).va,
                    .delta_va = (try p_scr.alloc(b * h * 2, 256)).va,
                    .router_sc_va = (try p_scr.alloc(b * ne * 4, 256)).va,
                    .router_ch_va = (try p_scr.alloc(b * ne * 4, 256)).va,
                    .eids_va = (try p_scr.alloc(b * tk * 4, 256)).va,
                    .eweights_va = (try p_scr.alloc(b * tk * 4, 256)).va,
                    .filt_eids_va = (try p_scr.alloc(b * tk * 4, 256)).va,
                    .filt_wts_va = (try p_scr.alloc(b * tk * 4, 256)).va,
                    .sorted_ids_va = (try p_scr.alloc(max_padded * 4, 256)).va,
                    .expert_ids_va = (try p_scr.alloc((max_padded / 4 + 16) * 4, 256)).va,
                    .num_pad_va = (try p_scr.alloc(64, 64)).va,
                    .gate_buf_va = (try p_scr.alloc(@max(b * tk * inter, b * sh_inter) * 2, 256)).va,
                    .up_buf_va = (try p_scr.alloc(@max(b * tk * inter, b * sh_inter) * 2, 256)).va,
                    .routed_out_va = (try p_scr.alloc(b * tk * h * 2, 256)).va,
                    .shared_out_va = (try p_scr.alloc(b * h * 2, 256)).va,
                    .hidden_pre_va = if (head_sharded) (try p_scr.alloc(b * h * 2, 256)).va else 0,
                    .hidden_norm_va = if (head_sharded) (try p_scr.alloc(b * h * 2, 256)).va else 0,
                    .logits_s = if (head_sharded) try p_scr.alloc(b * @as(usize, head_vocab_local) * 4, 256) else .{ .va = 0, .offset = 0, .size = 0 },
                    .argmax_val_s = if (head_sharded) try p_scr.alloc(64, 64) else .{ .va = 0, .offset = 0, .size = 0 },
                    .next_tok_s = if (head_sharded) try p_scr.alloc(if (batch_enabled) 128 else 64, 64) else .{ .va = 0, .offset = 0, .size = 0 },
                };
                tp_queues[idx + 1] = pi.q;
                peers_inited += 1;
            }
        }

        const fitq_proj_scr0: ?fitq2_proj.Scratch = if (mw.is_fitq2) try fitq2_proj.Scratch.alloc(&scratch, @intCast(max_m), @intCast(fitq2_max_k)) else null;
        const fitq_moe0: ?fitq2_experts.Forward = if (mw.is_fitq2) try fitq2_experts.Forward.init(&scratch, fitq2_k0.?, @intCast(b), tk, @intCast(h), @intCast(inter)) else null;

        return .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .mc = mc,
            .mw = mw,
            .mk = mk,
            .bk = bk,
            .batch_enabled = batch_enabled,
            .ids_s = try scratch.alloc(b * 4, 256),
            .taps_f16_va = (try scratch.alloc(max_m * mw.n_taps * h * 2, 256)).va,
            .main_x_va = (try scratch.alloc(max_m * h * 2, 256)).va,
            .res_va = (try scratch.alloc(b * hc * h * 4, 256)).va,
            .gates_va = (try scratch.alloc(b * 24 * 4, 256)).va,
            .prev_gates_va = (try scratch.alloc(b * 24 * 4, 256)).va,
            .mhc_part_va = (try scratch.alloc(b * 64 * 25 * 4, 256)).va,
            .layer_in_va = (try scratch.alloc(max_m * h * 4, 256)).va,
            .norm_out_va = (try scratch.alloc(max_m * h * 2, 256)).va,
            .qr_va = (try scratch.alloc(b * mc.q_lora_rank * 2, 256)).va,
            .q_va = (try scratch.alloc(b * n_heads * hd * 2, 256)).va,
            .kv_va = (try scratch.alloc(max_m * hd * 2, 256)).va,
            .draft_kv_va = (try scratch.alloc(b * hd * 2, 256)).va,
            .o_va = (try scratch.alloc(b * n_heads * hd * 2, 256)).va,
            .wo_a_in_va = (try scratch.alloc(b * o_grp_in * 2, 256)).va,
            .wo_a_out_va = (try scratch.alloc(b * mc.o_lora_rank * 2, 256)).va,
            .grouped_va = (try scratch.alloc(b * o_tot * 2, 256)).va,
            .delta_va = (try scratch.alloc(b * h * 2, 256)).va,
            .router_sc_va = (try scratch.alloc(b * ne * 4, 256)).va,
            .router_ch_va = (try scratch.alloc(b * ne * 4, 256)).va,
            .eids_va = (try scratch.alloc(b * tk * 4, 256)).va,
            .eweights_va = (try scratch.alloc(b * tk * 4, 256)).va,
            .filt_eids_va = if (is_ep) (try scratch.alloc(b * tk * 4, 256)).va else 0,
            .filt_wts_va = if (is_ep) (try scratch.alloc(b * tk * 4, 256)).va else 0,
            .sorted_ids_va = (try scratch.alloc(max_padded * 4, 256)).va,
            .expert_ids_va = (try scratch.alloc((max_padded / 4 + 16) * 4, 256)).va,
            .num_pad_va = (try scratch.alloc(64, 64)).va,
            .gate_buf_va = (try scratch.alloc(@max(b * tk * inter, b * sh_inter) * 2, 256)).va,
            .up_buf_va = (try scratch.alloc(@max(b * tk * inter, b * sh_inter) * 2, 256)).va,
            .routed_out_va = (try scratch.alloc(b * tk * h * 2, 256)).va,
            .shared_out_va = (try scratch.alloc(b * h * 2, 256)).va,
            .hidden_pre_va = (try scratch.alloc(b * h * 2, 256)).va,
            .hidden_norm_va = (try scratch.alloc(b * h * 2, 256)).va,
            .logits_s = try scratch.alloc(b * mc.vocab_size * 4, 256),
            .argmax_val_s = try scratch.alloc(64, 64),
            .markov_embeds_va = (try scratch.alloc(b * mw.markov_rank * 2, 256)).va,
            .conf_s = try scratch.alloc(b * 4, 256),
            .next_tok_s = try scratch.alloc(if (batch_enabled) 128 else 64, 64),
            .scratch = scratch,
            .logits_row_host = logits_row_host,
            .peers = peers,
            .tp_group = tp_group,
            .tp_queues = tp_queues,
            .head_sharded = head_sharded,
            .head_vocab_local = head_vocab_local,
            .fitq2_kernels = fitq2_k0,
            .fitq2_proj_scratch = fitq_proj_scr0,
            .fitq2_moe = fitq_moe0,
        };
    }

    fn deinitDraftGraphs(self: *MtpRuntime) void {
        for (&self.draft_graphs) |*og| {
            if (og.*) |*g| g.deinit();
            og.* = null;
        }
        for (&self.draft_patches) |*dp| {
            dp.deinit(self.allocator);
            dp.* = .empty;
        }
        for (&self.markov_graphs) |*row| {
            for (row) |*og| {
                if (og.*) |*g| g.deinit();
                og.* = null;
            }
        }
        if (self.conf_graph) |*g| g.deinit();
        self.conf_graph = null;
        self.draft_graph_n_ranks = 0;
        self.draft_graph_markov_ranks = 0;
        self.draft_graph_b = 0;
        self.draft_graph_score_count = 0;
        self.draft_graph_lm_rows = 0;
    }

    pub fn deinit(self: *MtpRuntime) void {
        self.deinitDraftGraphs();
        for (self.peers) |*p| p.scratch.deinit(self.device);
        if (self.peers.len > 0) self.allocator.free(self.peers);
        self.allocator.free(self.logits_row_host);
        self.scratch.deinit(self.device);
    }

    fn rank0View(self: *MtpRuntime) MtpRankView {
        return .{
            .q = self.q,
            .sig = self.sig,
            .mw = self.mw,
            .mk = &self.mk,
            .bk = &self.bk,
            .scratch = &self.scratch,
            .fitq2_kernels = if (self.fitq2_kernels) |*fk| fk else null,
            .fitq2_proj_scratch = self.fitq2_proj_scratch,
            .fitq2_moe = if (self.fitq2_moe) |*fm| fm else null,
            .ids_s = self.ids_s,
            .taps_f16_va = self.taps_f16_va,
            .main_x_va = self.main_x_va,
            .res_va = self.res_va,
            .gates_va = self.gates_va,
            .prev_gates_va = self.prev_gates_va,
            .mhc_part_va = self.mhc_part_va,
            .layer_in_va = self.layer_in_va,
            .norm_out_va = self.norm_out_va,
            .qr_va = self.qr_va,
            .q_va = self.q_va,
            .kv_va = self.kv_va,
            .draft_kv_va = self.draft_kv_va,
            .o_va = self.o_va,
            .wo_a_in_va = self.wo_a_in_va,
            .wo_a_out_va = self.wo_a_out_va,
            .grouped_va = self.grouped_va,
            .delta_va = self.delta_va,
            .router_sc_va = self.router_sc_va,
            .router_ch_va = self.router_ch_va,
            .eids_va = self.eids_va,
            .eweights_va = self.eweights_va,
            .filt_eids_va = self.filt_eids_va,
            .filt_wts_va = self.filt_wts_va,
            .sorted_ids_va = self.sorted_ids_va,
            .expert_ids_va = self.expert_ids_va,
            .num_pad_va = self.num_pad_va,
            .gate_buf_va = self.gate_buf_va,
            .up_buf_va = self.up_buf_va,
            .routed_out_va = self.routed_out_va,
            .shared_out_va = self.shared_out_va,
        };
    }

    fn peerView(p: *MtpPeerRank) MtpRankView {
        return .{
            .q = p.q,
            .sig = p.sig,
            .mw = p.mw,
            .mk = &p.mk,
            .bk = &p.bk,
            .scratch = &p.scratch,
            .fitq2_kernels = if (p.fitq2_kernels) |*fk| fk else null,
            .fitq2_proj_scratch = p.fitq2_proj_scratch,
            .fitq2_moe = if (p.fitq2_moe) |*fm| fm else null,
            .ids_s = p.ids_s,
            .taps_f16_va = p.taps_f16_va,
            .main_x_va = p.main_x_va,
            .res_va = p.res_va,
            .gates_va = p.gates_va,
            .prev_gates_va = p.prev_gates_va,
            .mhc_part_va = p.mhc_part_va,
            .layer_in_va = p.layer_in_va,
            .norm_out_va = p.norm_out_va,
            .qr_va = p.qr_va,
            .q_va = p.q_va,
            .kv_va = p.kv_va,
            .draft_kv_va = p.draft_kv_va,
            .o_va = p.o_va,
            .wo_a_in_va = p.wo_a_in_va,
            .wo_a_out_va = p.wo_a_out_va,
            .grouped_va = p.grouped_va,
            .delta_va = p.delta_va,
            .router_sc_va = p.router_sc_va,
            .router_ch_va = p.router_ch_va,
            .eids_va = p.eids_va,
            .eweights_va = p.eweights_va,
            .filt_eids_va = p.filt_eids_va,
            .filt_wts_va = p.filt_wts_va,
            .sorted_ids_va = p.sorted_ids_va,
            .expert_ids_va = p.expert_ids_va,
            .num_pad_va = p.num_pad_va,
            .gate_buf_va = p.gate_buf_va,
            .up_buf_va = p.up_buf_va,
            .routed_out_va = p.routed_out_va,
            .shared_out_va = p.shared_out_va,
        };
    }

    fn recordPatchTo(
        allocator: std.mem.Allocator,
        patches: ?*std.ArrayList(DsparkPatch),
        graph: ?*const aql_graph.AqlGraph,
        kind: @FieldType(DsparkPatch, "kind"),
        stage: u8,
        field_byte_offset: usize,
    ) !void {
        const list = patches orelse return;
        const g = graph orelse return;
        try list.append(allocator, .{
            .ka_off = g.last_ka_off + @as(u32, @intCast(field_byte_offset)),
            .kind = kind,
            .stage = stage,
        });
    }

    fn recordDraftPatchAt(self: *MtpRuntime, rank_idx: usize, cap: bool, kind: @FieldType(DsparkPatch, "kind"), stage: u8, field_byte_offset: usize) !void {
        if (!cap) return;
        const g = &(self.draft_graphs[rank_idx].?);
        try recordPatchTo(self.allocator, &self.draft_patches[rank_idx], g, kind, stage, field_byte_offset);
    }

    fn recordDraftPatch(self: *MtpRuntime, cap: bool, kind: @FieldType(DsparkPatch, "kind"), stage: u8, field_byte_offset: usize) !void {
        return self.recordDraftPatchAt(0, cap, kind, stage, field_byte_offset);
    }

    fn patchDraftGraphAt(self: *MtpRuntime, rank_idx: usize, m_kv: *const MtpKvState, main_pos: u32, draft_pos: u32) void {
        const g = &(self.draft_graphs[rank_idx].?);
        const hp = g.kernarg_buf.host_ptr orelse return;
        for (self.draft_patches[rank_idx].items) |p| {
            switch (p.kind) {
                .main_pos => std.mem.writeInt(u32, hp[p.ka_off..][0..4], main_pos, .little),
                .draft_pos => std.mem.writeInt(u32, hp[p.ka_off..][0..4], draft_pos, .little),
                .last_main_hidden => std.mem.writeInt(u64, hp[p.ka_off..][0..8], m_kv.last_main_hidden_va, .little),
                .window_va => std.mem.writeInt(u64, hp[p.ka_off..][0..8], m_kv.window_vas[p.stage], .little),
            }
        }
    }

    fn sub(self: *const MtpRuntime, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }

    fn seedRankFromTaps(self: *const MtpRuntime, rv: MtpRankView, m_kv: *MtpKvState, taps_va: u64, m_tokens: u32, start_pos: u32) !void {
        const h = self.mc.hidden_size;
        const hd = self.mc.head_dim;
        const eps = self.mc.rms_norm_eps;
        try rv.sub(self.device, rv.mk.safe_scale_f32_to_f16, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41SafeScaleF32ToF16Args{
            .src_va = taps_va,
            .dst_va = rv.taps_f16_va,
            .m_tokens = m_tokens,
            .row_elems = m_kv.taps_elems,
            .max_abs_target = 16384.0,
            .pad0 = 0,
        });
        const last_off = @as(u64, m_tokens - 1) * m_kv.taps_elems * 2;
        try rv.sub(self.device, rv.bk.copy_rows, .{ (m_kv.taps_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
            .src_va = rv.taps_f16_va + last_off,
            .dst_va = m_kv.last_main_hidden_va,
            .n_elems = m_kv.taps_elems,
            .pad0 = 0,
        });
        m_kv.next_main_pos = start_pos + m_tokens - 1;
        m_kv.has_seeded = true;

        try rv.launchMat(self.allocator, self.device, rv.mw.main_proj, rv.mw.main_proj_fitq, rv.taps_f16_va, m_tokens, rv.main_x_va, null, null, null, 0);
        try rv.sub(self.device, rv.bk.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
            .x_va = rv.main_x_va,
            .w_va = rv.mw.main_norm_va,
            .out_va = rv.main_x_va,
            .m_tokens = m_tokens,
            .hidden = h,
            .in_stride = h,
            .out_stride = h,
            .w_is_bf16 = @intFromBool(rv.mw.main_norm_is_bf16),
            .in_is_f32 = 0,
            .out_is_f32 = 0,
            .eps = eps,
        });

        const win_rows = @min(m_tokens, m_kv.window_cap);
        for (rv.mw.stages, 0..) |*st_w, si| {
            try rv.launchMat(self.allocator, self.device, st_w.wkv, st_w.wkv_fitq, rv.main_x_va, m_tokens, rv.kv_va, null, null, null, 0);
            try rv.sub(self.device, rv.bk.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = rv.kv_va,
                .w_va = st_w.kv_norm_va,
                .out_va = rv.kv_va,
                .m_tokens = m_tokens,
                .hidden = hd,
                .in_stride = hd,
                .out_stride = hd,
                .w_is_bf16 = @intFromBool(st_w.kv_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try rv.sub(self.device, rv.bk.rope_partial, .{ 1, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = rv.kv_va,
                .m_tokens = m_tokens,
                .n_heads = 1,
                .head_dim = hd,
                .rope_dim = self.mc.qk_rope_head_dim,
                .start_pos = start_pos,
                .pos_stride = 1,
                .inverse = 0,
                .compressed = 0,
                .orig_max_pos = 0,
                .theta = self.mc.rope_theta,
                .factor = 1.0,
                .beta_fast = 32.0,
                .beta_slow = 1.0,
                .pad0 = 0,
            });
            try rv.sub(self.device, rv.mk.kv_commit, .{ win_rows, (hd + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkKvCommitArgs{
                .kv_va = rv.kv_va,
                .window_va = m_kv.window_vas[si],
                .m_tokens = m_tokens,
                .start_pos = start_pos,
                .head_dim = hd,
                .window_cap = m_kv.window_cap,
            });
        }
        try self.device.submitBarrier(rv.q, &.{}, rv.sig);
    }

    /// Seeds all MTP stage SWA-128 KV window caches from body target taps (`m_tokens` at `start_pos`)
    /// and saves the final row's tap (`last_main_hidden_va`) for the next draft step.
    pub fn seedFromTaps(self: *MtpRuntime, m_kv: *MtpKvState, taps_va: u64, m_tokens: u32, start_pos: u32) !void {
        try self.seedFromTapsEx(m_kv, &.{}, &.{taps_va}, m_tokens, start_pos);
    }

    pub fn seedFromTapsEx(
        self: *MtpRuntime,
        m_kv: *MtpKvState,
        peer_kvs: []const ?*MtpKvState,
        taps_vas: []const u64,
        m_tokens: u32,
        start_pos: u32,
    ) !void {
        if (m_tokens == 0) return;
        try self.seedRankFromTaps(self.rank0View(), m_kv, taps_vas[0], m_tokens, start_pos);
        for (self.peers, 0..) |*p, idx| {
            const p_kv = peer_kvs[idx].?;
            try self.seedRankFromTaps(peerView(p), p_kv, taps_vas[idx + 1], m_tokens, start_pos);
        }
        try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        for (self.peers) |*p| {
            try self.device.waitSignal(p.q, p.sig, 60_000_000_000);
        }
    }

    fn runRankStageEpPart1(
        self: *const MtpRuntime,
        rv: MtpRankView,
        lane_kvs: []const *const MtpKvState,
        st_w: *const MtpStageWeights,
        si: usize,
        b: u32,
        has_prev: bool,
        cap_patches: ?*std.ArrayList(DsparkPatch),
        cap_graph: ?*const aql_graph.AqlGraph,
    ) !void {
        const block = @divExact(b, @as(u32, @intCast(lane_kvs.len)));
        const h = self.mc.hidden_size;
        const n_heads = self.mc.num_attention_heads;
        const hd = self.mc.head_dim;
        const q_rank = self.mc.q_lora_rank;
        const o_groups = ds41_cfg.oGroups(&self.mc);
        const o_rank = self.mc.o_lora_rank;
        const o_grp_in = (n_heads * hd) / o_groups;
        const o_tot = o_groups * o_rank;
        const ne = rv.mw.n_experts;
        const ne_loc = rv.mw.n_experts_local;
        const tk = rv.mw.top_k;
        const inter = mtpInterDim(&self.mc);
        const eps = self.mc.rms_norm_eps;
        const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        const attn_mhc = abi.Hix2Ds41MhcGatesSplitArgs{
            .res_va = rv.res_va,
            .fn_va = st_w.hc_attn.fn_va,
            .base_va = st_w.hc_attn.base_va,
            .scale_va = st_w.hc_attn.scale_va,
            .part_va = rv.mhc_part_va,
            .out_gates_va = rv.gates_va,
            .m_tokens = b,
            .hidden = h,
            .n_chunks = 64,
            .sinkhorn_iters = self.mc.hc_sinkhorn_iters,
            .hc_eps = self.mc.hc_eps,
            .rms_eps = eps,
            .res_is_f32 = 1,
            .pad0 = 0,
        };
        try rv.sub(self.device, rv.bk.mhc_gates_p1, .{ b, 64, 1 }, .{ 128, 1, 1 }, attn_mhc);
        try rv.sub(self.device, rv.bk.mhc_gates_p2, .{ b, 1, 1 }, .{ 32, 1, 1 }, attn_mhc);
        try rv.sub(self.device, rv.bk.mhc_pre_mix, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
            .res_va = rv.res_va,
            .prev_gates_va = if (has_prev) rv.prev_gates_va else 0,
            .out_va = rv.layer_in_va,
            .m_tokens = b,
            .hidden = h,
            .has_prev = @intFromBool(has_prev),
            .io_flags = 3,
        });
        try rv.sub(self.device, rv.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
            .x_va = rv.layer_in_va,
            .w_va = st_w.attn_norm_va,
            .out_va = rv.norm_out_va,
            .m_tokens = b,
            .hidden = h,
            .in_stride = h,
            .out_stride = h,
            .w_is_bf16 = @intFromBool(st_w.attn_norm_is_bf16),
            .in_is_f32 = 1,
            .out_is_f32 = 0,
            .eps = eps,
        });

        for (lane_kvs, 0..) |m_kv, lane| {
            const before = if (cap_patches) |p| p.items.len else 0;
            try rv.launchMat(self.allocator, self.device, st_w.wkv, st_w.wkv_fitq, (rv.main_x_va + @as(u64, lane) * h * 2), 1, rv.kv_va, cap_patches, cap_graph, null, @intCast(si));
            try rv.sub(self.device, rv.bk.rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = rv.kv_va,
                .w_va = st_w.kv_norm_va,
                .out_va = rv.kv_va,
                .m_tokens = 1,
                .hidden = hd,
                .in_stride = hd,
                .out_stride = hd,
                .w_is_bf16 = @intFromBool(st_w.kv_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try rv.sub(self.device, rv.bk.rope_partial, .{ 1, 1, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = rv.kv_va,
                .m_tokens = 1,
                .n_heads = 1,
                .head_dim = hd,
                .rope_dim = self.mc.qk_rope_head_dim,
                .start_pos = m_kv.next_main_pos,
                .pos_stride = 1,
                .inverse = 0,
                .compressed = 0,
                .orig_max_pos = 0,
                .theta = self.mc.rope_theta,
                .factor = 1.0,
                .beta_fast = 32.0,
                .beta_slow = 1.0,
                .pad0 = 0,
            });
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .main_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));
            try rv.sub(self.device, rv.mk.kv_commit, .{ 1, (hd + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkKvCommitArgs{
                .kv_va = rv.kv_va,
                .window_va = m_kv.window_vas[si],
                .m_tokens = 1,
                .start_pos = m_kv.next_main_pos,
                .head_dim = hd,
                .window_cap = m_kv.window_cap,
            });
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .main_pos, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkKvCommitArgs, "start_pos"));
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .window_va, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkKvCommitArgs, "window_va"));

            if (cap_patches) |p| {
                for (p.items[before..]) |*patch| patch.lane = @intCast(lane);
            }
        }

        if (b > 8)
            try batchMatmul(self.device, rv.q, rv.mk, st_w.wq_a, rv.norm_out_va, b, rv.qr_va)
        else
            try rv.launchMat(self.allocator, self.device, st_w.wq_a, st_w.wq_a_fitq, rv.norm_out_va, b, rv.qr_va, cap_patches, cap_graph, null, @intCast(si));
        try rv.sub(self.device, rv.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
            .x_va = rv.qr_va,
            .w_va = st_w.q_norm_va,
            .out_va = rv.qr_va,
            .m_tokens = b,
            .hidden = q_rank,
            .in_stride = q_rank,
            .out_stride = q_rank,
            .w_is_bf16 = @intFromBool(st_w.q_norm_is_bf16),
            .in_is_f32 = 0,
            .out_is_f32 = 0,
            .eps = eps,
        });
        if (b > 8)
            try batchMatmul(self.device, rv.q, rv.mk, st_w.wq_b, rv.qr_va, b, rv.q_va)
        else
            try rv.launchMat(self.allocator, self.device, st_w.wq_b, st_w.wq_b_fitq, rv.qr_va, b, rv.q_va, cap_patches, cap_graph, null, @intCast(si));

        for (lane_kvs, 0..) |m_kv, lane| {
            const before = if (cap_patches) |p| p.items.len else 0;
            try rv.sub(self.device, rv.bk.rope_partial, .{ n_heads, block, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = (rv.q_va + @as(u64, lane) * block * n_heads * hd * 2),
                .m_tokens = block,
                .n_heads = n_heads,
                .head_dim = hd,
                .rope_dim = self.mc.qk_rope_head_dim,
                .start_pos = m_kv.next_main_pos + 1,
                .pos_stride = 1,
                .inverse = 0,
                .compressed = 0,
                .orig_max_pos = 0,
                .theta = self.mc.rope_theta,
                .factor = 1.0,
                .beta_fast = 32.0,
                .beta_slow = 1.0,
                .pad0 = 0,
            });
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .draft_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));

            if (cap_patches) |p| {
                for (p.items[before..]) |*patch| patch.lane = @intCast(lane);
            }
        }

        if (b > 8)
            try batchMatmul(self.device, rv.q, rv.mk, st_w.wkv, rv.norm_out_va, b, rv.draft_kv_va)
        else
            try rv.launchMat(self.allocator, self.device, st_w.wkv, st_w.wkv_fitq, rv.norm_out_va, b, rv.draft_kv_va, cap_patches, cap_graph, null, @intCast(si));
        try rv.sub(self.device, rv.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
            .x_va = rv.draft_kv_va,
            .w_va = st_w.kv_norm_va,
            .out_va = rv.draft_kv_va,
            .m_tokens = b,
            .hidden = hd,
            .in_stride = hd,
            .out_stride = hd,
            .w_is_bf16 = @intFromBool(st_w.kv_norm_is_bf16),
            .in_is_f32 = 0,
            .out_is_f32 = 0,
            .eps = eps,
        });

        for (lane_kvs, 0..) |m_kv, lane| {
            const before = if (cap_patches) |p| p.items.len else 0;
            try rv.sub(self.device, rv.bk.rope_partial, .{ 1, block, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = (rv.draft_kv_va + @as(u64, lane) * block * hd * 2),
                .m_tokens = block,
                .n_heads = 1,
                .head_dim = hd,
                .rope_dim = self.mc.qk_rope_head_dim,
                .start_pos = m_kv.next_main_pos + 1,
                .pos_stride = 1,
                .inverse = 0,
                .compressed = 0,
                .orig_max_pos = 0,
                .theta = self.mc.rope_theta,
                .factor = 1.0,
                .beta_fast = 32.0,
                .beta_slow = 1.0,
                .pad0 = 0,
            });
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .draft_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));
            try rv.sub(self.device, rv.mk.sparse_attn, .{ n_heads, block, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkSparseAttnArgs{
                .q_va = (rv.q_va + @as(u64, lane) * block * n_heads * hd * 2),
                .window_va = m_kv.window_vas[si],
                .draft_kv_va = (rv.draft_kv_va + @as(u64, lane) * block * hd * 2),
                .sink_va = st_w.attn_sink_va,
                .out_va = (rv.o_va + @as(u64, lane) * block * n_heads * hd * 2),
                .block_size = block,
                .start_pos = m_kv.next_main_pos,
                .n_heads = n_heads,
                .head_dim = hd,
                .window_cap = m_kv.window_cap,
                .scale = mla_scale,
            });
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .main_pos, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkSparseAttnArgs, "start_pos"));
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .window_va, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkSparseAttnArgs, "window_va"));
            try rv.sub(self.device, rv.bk.rope_partial, .{ n_heads, block, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = (rv.o_va + @as(u64, lane) * block * n_heads * hd * 2),
                .m_tokens = block,
                .n_heads = n_heads,
                .head_dim = hd,
                .rope_dim = self.mc.qk_rope_head_dim,
                .start_pos = m_kv.next_main_pos + 1,
                .pos_stride = 1,
                .inverse = 1,
                .compressed = 0,
                .orig_max_pos = 0,
                .theta = self.mc.rope_theta,
                .factor = 1.0,
                .beta_fast = 32.0,
                .beta_slow = 1.0,
                .pad0 = 0,
            });
            try recordPatchTo(self.allocator, cap_patches, cap_graph, .draft_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));

            if (cap_patches) |p| {
                for (p.items[before..]) |*patch| patch.lane = @intCast(lane);
            }
        }

        const row_in_stride = n_heads * hd;
        const row_out_stride = o_tot;
        if (st_w.n_wo_a_fitq > 0) {
            for (0..o_groups) |g| {
                try rv.sub(self.device, rv.bk.strided_copy_2d, .{ (b * o_grp_in + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                    .src_va = rv.o_va + @as(u64, g) * o_grp_in * 2,
                    .dst_va = rv.wo_a_in_va,
                    .m_tokens = b,
                    .width = o_grp_in,
                    .src_stride = row_in_stride,
                    .dst_stride = o_grp_in,
                });
                try rv.launchMat(self.allocator, self.device, .{ .q_va = 0, .sc_va = 0, .n_rows = 0, .k_cols = 0 }, st_w.wo_a_fitq[g], rv.wo_a_in_va, b, rv.wo_a_out_va, cap_patches, cap_graph, null, @intCast(si));
                try rv.sub(self.device, rv.bk.strided_copy_2d, .{ (b * o_rank + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                    .src_va = rv.wo_a_out_va,
                    .dst_va = rv.grouped_va + @as(u64, g) * o_rank * 2,
                    .m_tokens = b,
                    .width = o_rank,
                    .src_stride = o_rank,
                    .dst_stride = row_out_stride,
                });
            }
        } else if (!st_w.wo_a_is_mxfp4 and rv.mk.mxfp8_wo_a_gemv != null and row_in_stride == o_groups * o_grp_in and row_out_stride == o_groups * o_rank) {
            var start: u32 = 0;
            while (start < b) : (start += 8) {
                const tile = @min(8, b - start);
                try rv.sub(self.device, rv.mk.mxfp8_wo_a_gemv.?, .{ (st_w.wo_a_group_n + 3) / 4, o_groups, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Mxfp8WoAArgs{
                    .a_va = (rv.o_va + @as(u64, start) * row_in_stride * 2),
                    .b_q_va = st_w.wo_a_q_va,
                    .b_scale_va = st_w.wo_a_sc_va,
                    .c_va = (rv.grouped_va + @as(u64, start) * row_out_stride * 2),
                    .m_tokens = tile,
                    .o_groups = o_groups,
                    .group_n = st_w.wo_a_group_n,
                    .group_k = st_w.wo_a_group_k,
                    .q_stride = @intCast(st_w.wo_a_q_stride),
                    .sc_stride = @intCast(st_w.wo_a_sc_stride),
                    .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                    .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR | (if (st_w.wo_a_scale_2d32) abi.HIX2_MXFP_LAYOUT_SCALE_2D32 else 0),
                });
            }
        } else {
            for (0..o_groups) |g| {
                try rv.sub(self.device, rv.bk.strided_copy_2d, .{ (b * o_grp_in + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                    .src_va = rv.o_va + @as(u64, g) * o_grp_in * 2,
                    .dst_va = rv.wo_a_in_va,
                    .m_tokens = b,
                    .width = o_grp_in,
                    .src_stride = row_in_stride,
                    .dst_stride = o_grp_in,
                });
                const gmat = Mxfp8MatrixGpu{
                    .q_va = st_w.wo_a_q_va + g * st_w.wo_a_q_stride,
                    .sc_va = st_w.wo_a_sc_va + g * st_w.wo_a_sc_stride,
                    .n_rows = st_w.wo_a_group_n,
                    .k_cols = st_w.wo_a_group_k,
                    .group_size = 32,
                    .scale_2d32 = st_w.wo_a_scale_2d32,
                    .is_mxfp4 = st_w.wo_a_is_mxfp4,
                };
                try batchMatmul(self.device, rv.q, rv.mk, gmat, rv.wo_a_in_va, b, rv.wo_a_out_va);
                try rv.sub(self.device, rv.bk.strided_copy_2d, .{ (b * o_rank + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                    .src_va = rv.wo_a_out_va,
                    .dst_va = rv.grouped_va + @as(u64, g) * o_rank * 2,
                    .m_tokens = b,
                    .width = o_rank,
                    .src_stride = o_rank,
                    .dst_stride = row_out_stride,
                });
            }
        }
        if (b > 8)
            try batchMatmul(self.device, rv.q, rv.mk, st_w.wo_b, rv.grouped_va, b, rv.delta_va)
        else
            try rv.launchMat(self.allocator, self.device, st_w.wo_b, st_w.wo_b_fitq, rv.grouped_va, b, rv.delta_va, cap_patches, cap_graph, null, @intCast(si));
        try rv.sub(self.device, rv.bk.mhc_combine, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
            .res_va = rv.res_va,
            .delta_va = rv.delta_va,
            .gates_va = rv.gates_va,
            .m_tokens = b,
            .hidden = h,
            .res_is_f32 = 1,
            .pad0 = 0,
        });
        try rv.sub(self.device, rv.bk.copy_rows, .{ (b * 48 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
            .src_va = rv.gates_va,
            .dst_va = rv.prev_gates_va,
            .n_elems = b * 48,
            .pad0 = 0,
        });

        const ffn_mhc = abi.Hix2Ds41MhcGatesSplitArgs{
            .res_va = rv.res_va,
            .fn_va = st_w.hc_ffn.fn_va,
            .base_va = st_w.hc_ffn.base_va,
            .scale_va = st_w.hc_ffn.scale_va,
            .part_va = rv.mhc_part_va,
            .out_gates_va = rv.gates_va,
            .m_tokens = b,
            .hidden = h,
            .n_chunks = 64,
            .sinkhorn_iters = self.mc.hc_sinkhorn_iters,
            .hc_eps = self.mc.hc_eps,
            .rms_eps = eps,
            .res_is_f32 = 1,
            .pad0 = 0,
        };
        try rv.sub(self.device, rv.bk.mhc_gates_p1, .{ b, 64, 1 }, .{ 128, 1, 1 }, ffn_mhc);
        try rv.sub(self.device, rv.bk.mhc_gates_p2, .{ b, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc);
        try rv.sub(self.device, rv.bk.mhc_pre_mix, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
            .res_va = rv.res_va,
            .prev_gates_va = rv.prev_gates_va,
            .out_va = rv.layer_in_va,
            .m_tokens = b,
            .hidden = h,
            .has_prev = 1,
            .io_flags = 3,
        });
        try rv.sub(self.device, rv.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
            .x_va = rv.layer_in_va,
            .w_va = st_w.ffn_norm_va,
            .out_va = rv.norm_out_va,
            .m_tokens = b,
            .hidden = h,
            .in_stride = h,
            .out_stride = h,
            .w_is_bf16 = @intFromBool(st_w.ffn_norm_is_bf16),
            .in_is_f32 = 1,
            .out_is_f32 = 0,
            .eps = eps,
        });

        // Shared expert computed on rank 0 only so AllReduce adds shared exactly once.
        if (rv.mw.ep_rank == 0) {
            const sh_inter = st_w.shared_w1.n_rows;
            if (st_w.shared_w1_fitq != null) {
                try rv.launchMat(self.allocator, self.device, st_w.shared_w1, st_w.shared_w1_fitq, rv.norm_out_va, b, rv.gate_buf_va, cap_patches, cap_graph, null, @intCast(si));
                try rv.launchMat(self.allocator, self.device, st_w.shared_w3, st_w.shared_w3_fitq, rv.norm_out_va, b, rv.up_buf_va, cap_patches, cap_graph, null, @intCast(si));
                try rv.sub(self.device, rv.bk.clamped_swiglu, .{ (b * sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                    .gate_va = rv.gate_buf_va,
                    .up_va = rv.up_buf_va,
                    .out_va = rv.gate_buf_va,
                    .n_rows = b,
                    .inter_dim = sh_inter,
                    .in_stride = sh_inter,
                    .out_stride = sh_inter,
                    .limit = self.mc.swiglu_limit,
                    .pad0 = 0,
                });
                try rv.launchMat(self.allocator, self.device, st_w.shared_w2, st_w.shared_w2_fitq, rv.gate_buf_va, b, rv.shared_out_va, cap_patches, cap_graph, null, @intCast(si));
            } else {
                var start: u32 = 0;
                while (start < b) : (start += 8) {
                    const tile = @min(8, b - start);
                    if (canUseMxfp8W13Swiglu(rv.mk, st_w.shared_w1, st_w.shared_w3, tile, (rv.norm_out_va + @as(u64, start) * h * 2))) {
                        const sw_k = if (tile == 1) rv.mk.mxfp8_w13_swiglu_m8_w1.? else rv.mk.mxfp8_w13_swiglu_m8.?;
                        const sw_gx: u32 = if (tile == 1) sh_inter else (sh_inter + 3) / 4;
                        const sw_bx: u32 = if (tile == 1) 32 else 128;
                        try rv.sub(self.device, sw_k, .{ sw_gx, 1, 1 }, .{ sw_bx, 1, 1 }, buildMxfp8W13SwigluArgs(st_w.shared_w1, st_w.shared_w3, (rv.norm_out_va + @as(u64, start) * h * 2), tile, (rv.gate_buf_va + @as(u64, start) * sh_inter * 2), self.mc.swiglu_limit));
                    } else {
                        try batchMatmul(self.device, rv.q, rv.mk, st_w.shared_w1, (rv.norm_out_va + @as(u64, start) * h * 2), tile, (rv.gate_buf_va + @as(u64, start) * sh_inter * 2));
                        try batchMatmul(self.device, rv.q, rv.mk, st_w.shared_w3, (rv.norm_out_va + @as(u64, start) * h * 2), tile, (rv.up_buf_va + @as(u64, start) * sh_inter * 2));
                        try rv.sub(self.device, rv.bk.clamped_swiglu, .{ (tile * sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = (rv.gate_buf_va + @as(u64, start) * sh_inter * 2),
                            .up_va = (rv.up_buf_va + @as(u64, start) * sh_inter * 2),
                            .out_va = (rv.gate_buf_va + @as(u64, start) * sh_inter * 2),
                            .n_rows = tile,
                            .inter_dim = sh_inter,
                            .in_stride = sh_inter,
                            .out_stride = sh_inter,
                            .limit = self.mc.swiglu_limit,
                            .pad0 = 0,
                        });
                    }
                    try batchMatmul(self.device, rv.q, rv.mk, st_w.shared_w2, (rv.gate_buf_va + @as(u64, start) * sh_inter * 2), tile, (rv.shared_out_va + @as(u64, start) * h * 2));
                }
            }
        }

        const rt_args = abi.Hix2Ds41RouterSplitArgs{
            .x_va = rv.norm_out_va,
            .gate_w_va = st_w.gate_w_va,
            .gate_bias_va = st_w.gate_bias_va,
            .scores_va = rv.router_sc_va,
            .choices_va = rv.router_ch_va,
            .out_eids_va = rv.eids_va,
            .out_weights_va = rv.eweights_va,
            .m_tokens = b,
            .hidden = h,
            .n_experts = ne,
            .top_k = tk,
            .w_is_bf16 = @intFromBool(st_w.gate_w_is_bf16),
            .scoring_sqrtsoftplus = @intFromBool(self.mc.scoring_func_sqrtsoftplus),
            .norm_topk_prob = @intFromBool(self.mc.norm_topk_prob),
            .routed_scaling_factor = self.mc.routed_scaling_factor,
        };
        try rv.sub(self.device, rv.bk.router_p1, .{ (ne + 7) / 8, b, 1 }, .{ 256, 1, 1 }, rt_args);
        try rv.sub(self.device, rv.bk.router_p2, .{ b, 1, 1 }, .{ 256, 1, 1 }, rt_args);

        const pairs = b * tk;
        try rv.sub(self.device, rv.bk.ep_filter_routes.?, .{ (pairs + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EpFilterArgs{
            .in_eids_va = rv.eids_va,
            .in_weights_va = rv.eweights_va,
            .out_eids_va = rv.filt_eids_va,
            .out_weights_va = rv.filt_wts_va,
            .pairs = pairs,
            .n_experts = ne,
            .ep_rank = rv.mw.ep_rank,
            .ep_world = rv.mw.ep_world,
        });
        try self.runDraftRoutedMoe(rv, st_w, rv.filt_eids_va, b, tk, pairs, ne_loc, h, inter);

        try rv.sub(self.device, rv.bk.moe_accum, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumArgs{
            .routed_va = rv.routed_out_va,
            .shared_va = rv.shared_out_va,
            .weights_va = rv.filt_wts_va,
            .out_va = rv.delta_va,
            .m_tokens = b,
            .hidden = h,
            .top_k = tk,
            .has_shared = @intFromBool(rv.mw.ep_rank == 0),
        });
    }

    fn runDraftRoutedMoe(
        self: *const MtpRuntime,
        rv: MtpRankView,
        st_w: *const MtpStageWeights,
        eids_va: u64,
        b: u32,
        tk: u32,
        pairs: u32,
        n_experts: u32,
        h: u32,
        inter: u32,
    ) !void {
        if (st_w.experts_fitq) |bank| {
            const fm = rv.fitq2_moe orelse return error.MissingFitq2ClampedSwiglu;
            try fm.submit(self.device, rv.q, bank, rv.norm_out_va, eids_va, rv.routed_out_va, b, tk, h, inter, self.mc.swiglu_limit, .routed);
            return;
        }
        const disp = selectDraftMoeDispatchEx(
            rv.mk,
            st_w.experts_is_mxfp4,
            rv.mw.ep_world,
            b,
            pairs,
            n_experts,
            h,
            inter,
            st_w.w13_weight_stride,
            st_w.w2_weight_stride,
        );
        try rv.sub(self.device, rv.mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MxfpMoeSortArgs{
            .eids_va = eids_va,
            .sorted_token_ids_va = rv.sorted_ids_va,
            .expert_ids_va = rv.expert_ids_va,
            .num_tokens_post_padded_va = rv.num_pad_va,
            .size_m = b,
            .top_k = tk,
            .n_experts = n_experts,
            .block_m = disp.block_m,
            .identity_routes = 0,
            .pad0 = 0,
        });
        const w13_grid: [3]u32 = if (disp.use_16x128) .{ (inter + 127) / 128, disp.max_blocks, 1 } else .{ (inter + 1) / 2, disp.max_blocks, 1 };
        const w2_grid: [3]u32 = if (disp.use_16x128) .{ (h + 127) / 128, disp.max_blocks, 1 } else .{ (h + 1) / 2, disp.max_blocks, 1 };
        const moe_blk: [3]u32 = if (disp.use_16x128) .{ 256, 1, 1 } else .{ 64, 1, 1 };
        if (st_w.experts_is_mxfp4) {
            const kd = if (disp.use_16x128) rv.mk.mxfp4_moe_gemm_16x128.? else rv.mk.mxfp4_moe_gemv;
            const w1_moe_args = abi.Hix2Mxfp4MoeArgs{
                .a_va = rv.norm_out_va,
                .a_scale_va = 0,
                .c_va = rv.gate_buf_va,
                .b_q_va = st_w.experts_w1_q_va,
                .b_scale_va = st_w.experts_w1_sc_va,
                .topk_weights_va = 0,
                .sorted_token_ids_va = rv.sorted_ids_va,
                .expert_ids_va = rv.expert_ids_va,
                .num_tokens_post_padded_va = rv.num_pad_va,
                .size_m = b,
                .size_n = inter,
                .size_k = h,
                .top_k = tk,
                .expert_weight_stride = st_w.w13_weight_stride,
                .expert_scales_stride = st_w.w13_scales_stride,
                .mul_topk_weight = 0,
                .output_topk = 0,
                .use_slc = 0,
                .out_f32 = 0,
            };
            try rv.sub(self.device, kd, w13_grid, moe_blk, w1_moe_args);
            var w3_moe_args = w1_moe_args;
            w3_moe_args.c_va = rv.up_buf_va;
            w3_moe_args.b_q_va = st_w.experts_w3_q_va;
            w3_moe_args.b_scale_va = st_w.experts_w3_sc_va;
            try rv.sub(self.device, kd, w13_grid, moe_blk, w3_moe_args);
        } else {
            const kd = if (disp.use_16x128) rv.mk.mxfp8_moe_gemm_16x128.? else rv.mk.mxfp8_moe_gemv;
            const w1_moe8_args = abi.Hix2Mxfp8MoeArgs{
                .a_va = rv.norm_out_va,
                .a_scale_va = 0,
                .c_va = rv.gate_buf_va,
                .b_q_va = st_w.experts_w1_q_va,
                .b_scale_va = st_w.experts_w1_sc_va,
                .topk_weights_va = 0,
                .sorted_token_ids_va = rv.sorted_ids_va,
                .expert_ids_va = rv.expert_ids_va,
                .num_tokens_post_padded_va = rv.num_pad_va,
                .size_m = b,
                .size_n = inter,
                .size_k = h,
                .group_size = 32,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .top_k = tk,
                .expert_weight_stride = st_w.w13_weight_stride * 4,
                .expert_scales_stride = st_w.w13_scales_stride,
                .mul_topk_weight = 0,
                .output_topk = 0,
                .use_slc = 0,
                .a_scale_k_groups = 0,
                .out_f32 = 0,
                .pad = 0,
            };
            try rv.sub(self.device, kd, w13_grid, moe_blk, w1_moe8_args);
            var w3_moe8_args = w1_moe8_args;
            w3_moe8_args.c_va = rv.up_buf_va;
            w3_moe8_args.b_q_va = st_w.experts_w3_q_va;
            w3_moe8_args.b_scale_va = st_w.experts_w3_sc_va;
            try rv.sub(self.device, kd, w13_grid, moe_blk, w3_moe8_args);
        }

        try rv.sub(self.device, rv.bk.clamped_swiglu, .{ (pairs * inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
            .gate_va = rv.gate_buf_va,
            .up_va = rv.up_buf_va,
            .out_va = rv.gate_buf_va,
            .n_rows = pairs,
            .inter_dim = inter,
            .in_stride = inter,
            .out_stride = inter,
            .limit = self.mc.swiglu_limit,
            .pad0 = 0,
        });
        if (st_w.experts_is_mxfp4) {
            const kd = if (disp.use_16x128) rv.mk.mxfp4_moe_gemm_16x128.? else rv.mk.mxfp4_moe_gemv;
            const w2_moe_args = abi.Hix2Mxfp4MoeArgs{
                .a_va = rv.gate_buf_va,
                .a_scale_va = 0,
                .c_va = rv.routed_out_va,
                .b_q_va = st_w.experts_w2_q_va,
                .b_scale_va = st_w.experts_w2_sc_va,
                .topk_weights_va = 0,
                .sorted_token_ids_va = rv.sorted_ids_va,
                .expert_ids_va = rv.expert_ids_va,
                .num_tokens_post_padded_va = rv.num_pad_va,
                .size_m = pairs,
                .size_n = h,
                .size_k = inter,
                .top_k = 1,
                .expert_weight_stride = st_w.w2_weight_stride,
                .expert_scales_stride = st_w.w2_scales_stride,
                .mul_topk_weight = 0,
                .output_topk = 0,
                .use_slc = 0,
                .out_f32 = 0,
            };
            try rv.sub(self.device, kd, w2_grid, moe_blk, w2_moe_args);
        } else {
            const kd = if (disp.use_16x128) rv.mk.mxfp8_moe_gemm_16x128.? else rv.mk.mxfp8_moe_gemv;
            const w2_moe8_args = abi.Hix2Mxfp8MoeArgs{
                .a_va = rv.gate_buf_va,
                .a_scale_va = 0,
                .c_va = rv.routed_out_va,
                .b_q_va = st_w.experts_w2_q_va,
                .b_scale_va = st_w.experts_w2_sc_va,
                .topk_weights_va = 0,
                .sorted_token_ids_va = rv.sorted_ids_va,
                .expert_ids_va = rv.expert_ids_va,
                .num_tokens_post_padded_va = rv.num_pad_va,
                .size_m = pairs,
                .size_n = h,
                .size_k = inter,
                .group_size = 32,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .top_k = 1,
                .expert_weight_stride = st_w.w2_weight_stride * 4,
                .expert_scales_stride = st_w.w2_scales_stride,
                .mul_topk_weight = 0,
                .output_topk = 0,
                .use_slc = 0,
                .a_scale_k_groups = 0,
                .out_f32 = 0,
                .pad = 0,
            };
            try rv.sub(self.device, kd, w2_grid, moe_blk, w2_moe8_args);
        }
    }

    fn runRankStageEpPart2(self: *const MtpRuntime, rv: MtpRankView, b: u32, h: u32) !void {
        try rv.sub(self.device, rv.bk.mhc_combine, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
            .res_va = rv.res_va,
            .delta_va = rv.delta_va,
            .gates_va = rv.gates_va,
            .m_tokens = b,
            .hidden = h,
            .res_is_f32 = 1,
            .pad0 = 0,
        });
        try rv.sub(self.device, rv.bk.copy_rows, .{ (b * 48 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
            .src_va = rv.gates_va,
            .dst_va = rv.prev_gates_va,
            .n_elems = b * 48,
            .pad0 = 0,
        });
    }

    /// Runs `DSpark` (`mtp.0/1/2`) to draft `block_size` (`5`) candidate tokens and their confidence scores.
    pub fn draftBlock(
        self: *MtpRuntime,
        m_kv: *MtpKvState,
        anchor_tok: u32,
        body_embed_va: u64,
        body_embed_is_bf16: bool,
        body_head_va: u64,
        body_head_is_bf16: bool,
        sampling: api.SamplingParams,
        prng_state: *u64,
        out_draft_logits: ?[]f32, // if non-null, length = block_size * vocab_size
    ) !MtpDraftOutput {
        return self.draftBlockEx(m_kv, &.{}, anchor_tok, body_embed_va, &.{}, body_embed_is_bf16, body_head_va, &.{}, body_head_is_bf16, sampling, prng_state, out_draft_logits);
    }

    fn captureLanes(self: *MtpRuntime, inp: *const DraftBatch) !void {
        const b: u32 = @intCast(inp.n * 5);
        const h = self.mc.hidden_size;
        const hc: u32 = @max(self.mc.hc_count, 4);
        const eps = self.mc.rms_norm_eps;
        const v_loc = self.head_vocab_local;
        const v_sz = self.mc.vocab_size;
        var ranks: [4]MtpRankView = undefined;
        ranks[0] = self.rank0View();
        for (self.peers, 1..) |*p, ri| ranks[ri] = peerView(p);
        var delta: [4]u64 = undefined;
        for (ranks, 0..) |rv, ri| {
            delta[ri] = rv.delta_va;
            for (inp.kv[ri][0..inp.n], 0..) |m_kv, lane| {
                const main_x = rv.main_x_va + lane * h * 2;
                try launchMxfp8Matmul(self.device, rv.q, rv.mk, rv.mw.main_proj, m_kv.last_main_hidden_va, 1, main_x);
                try self.recordDraftPatchAt(ri, true, .last_main_hidden, 0, if (rv.mw.main_proj.is_mxfp4) @offsetOf(abi.Hix2Mxfp4GemmArgs, "a_va") else @offsetOf(abi.Hix2Mxfp8GemmArgs, "a_va"));
                try rv.sub(self.device, rv.bk.rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = main_x,
                    .w_va = rv.mw.main_norm_va,
                    .out_va = main_x,
                    .m_tokens = 1,
                    .hidden = h,
                    .in_stride = h,
                    .out_stride = h,
                    .w_is_bf16 = @intFromBool(rv.mw.main_norm_is_bf16),
                    .in_is_f32 = 0,
                    .out_is_f32 = 0,
                    .eps = eps,
                });

                const ps = self.draft_patches[ri].items;
                ps[ps.len - 1].lane = @intCast(lane);
            }
            try rv.sub(self.device, rv.bk.embed_gather, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
                .ids_va = rv.ids_s.va,
                .embed_va = inp.embeds[ri],
                .out_va = rv.res_va,
                .m_tokens = b,
                .hidden = h,
                .stream_count = hc,
                .embed_is_bf16 = @intFromBool(inp.embed_bf16),
                .out_is_f32 = 1,
                .pad0 = 0,
            });
        }
        for (0..3) |si| {
            for (ranks, 0..) |rv, ri| {
                try self.runRankStageEpPart1(rv, inp.kv[ri][0..inp.n], &rv.mw.stages[si], si, b, si != 0, &self.draft_patches[ri], &(self.draft_graphs[ri].?));
            }
            // Keep the serial FP16 reduction plan. The primary TP group
            // can select TI8 at 32768 elements. A five-row draft has 25600,
            // but even the two-lane batch exceeds that threshold.
            const elems = @as(usize, self.mw.block_size) * h;
            for (0..inp.n) |lane| {
                var segment: [4]u64 = undefined;
                for (&segment, delta) |*dst, base| dst.* = base + lane * elems * @sizeOf(f16);
                try self.tp_group.?.allReduceF16Async(&segment, &segment, elems, self.tp_queues[0..4]);
            }
            for (ranks) |rv| try self.runRankStageEpPart2(rv, b, h);
        }
        for (ranks, 0..) |rv, ri| {
            const pre = if (ri == 0) self.hidden_pre_va else self.peers[ri - 1].hidden_pre_va;
            const norm = if (ri == 0) self.hidden_norm_va else self.peers[ri - 1].hidden_norm_va;
            const logits = if (ri == 0) self.logits_s.va else self.peers[ri - 1].logits_s.va;
            try rv.sub(self.device, rv.bk.mhc_collapse, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                .res_va = rv.res_va,
                .prev_gates_va = rv.prev_gates_va,
                .norm_w_va = 0,
                .out_va = pre,
                .m_tokens = b,
                .hidden = h,
                .has_prev = 1,
                .w_is_bf16 = 0,
                .rms_eps = eps,
                .res_is_f32 = 1,
            });
            try rv.sub(self.device, rv.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = pre,
                .w_va = rv.mw.norm_va,
                .out_va = norm,
                .m_tokens = b,
                .hidden = h,
                .in_stride = h,
                .out_stride = h,
                .w_is_bf16 = @intFromBool(rv.mw.norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try rv.sub(self.device, rv.bk.dense_bf16_gemv, .{ (v_loc + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                .x_va = norm,
                .w_va = inp.heads[ri],
                .out_va = logits,
                .m_tokens = b,
                .n_rows = v_loc,
                .k_cols = h,
                .w_is_bf16 = @intFromBool(inp.head_bf16),
                .out_f32 = 1,
                .pad0 = 1,
            });
        }
        for (0..5) |step| {
            var vals: [4]u64 = undefined;
            var ids: [4]u64 = undefined;
            var offs: [4]u32 = undefined;
            for (ranks, 0..) |rv, ri| {
                const logits = if (ri == 0) self.logits_s.va else self.peers[ri - 1].logits_s.va;
                const next = if (ri == 0) self.next_tok_s.va else self.peers[ri - 1].next_tok_s.va;
                vals[ri] = if (ri == 0) self.argmax_val_s.va else self.peers[ri - 1].argmax_val_s.va;
                ids[ri] = next + (step + 1) * inp.n * 4;
                offs[ri] = @as(u32, @intCast(ri)) * v_loc;
                for (0..inp.n) |lane| {
                    const row = lane * 5 + step;
                    const lrow = logits + row * v_loc * 4;
                    try rv.sub(self.device, rv.mk.markov_bias_step.?, .{ (v_loc + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovStepArgs{
                        .markov_embed_va = rv.mw.markov_embed_va,
                        .markov_head_va = rv.mw.markov_head_va + @as(u64, offs[ri]) * rv.mw.markov_rank * 2,
                        .logits_va = lrow,
                        .out_embed_va = if (ri == 0) self.markov_embeds_va + row * rv.mw.markov_rank * 2 else 0,
                        .tok_ids_va = next,
                        .tok_idx = @intCast(step * inp.n + lane),
                        .vocab = v_loc,
                        .rank = rv.mw.markov_rank,
                        .w_is_bf16 = @intFromBool(rv.mw.markov_is_bf16),
                        .out_embed_f16 = 1,
                        .pad0 = v_sz,
                    });
                    try rv.sub(self.device, rv.bk.argmax_pair_f32.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                        .logits_va = lrow,
                        .out_vals_va = vals[ri] + lane * 4,
                        .out_ids_va = ids[ri] + lane * 4,
                        .m_tokens = 1,
                        .vocab = v_loc,
                    });
                }
            }
            try self.tp_group.?.argmaxF32Async(&vals, &ids, &ids, &offs, inp.n, self.tp_queues[0..4], null);
        }
        try self.sub(self.mk.confidence, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkConfidenceArgs{
            .hidden_va = self.hidden_pre_va,
            .markov_embed_va = self.markov_embeds_va,
            .proj_w_va = self.mw.confidence_proj_va,
            .out_conf_va = self.conf_s.va,
            .block_size = b,
            .hidden = h,
            .rank = self.mw.markov_rank,
            .w_dtype = self.mw.confidence_w_dtype,
        });
    }

    pub fn draftBatch(self: *MtpRuntime, inp: *const DraftBatch) ![4]MtpDraftOutput {
        if (!self.batch_enabled or self.peers.len != 3 or self.mw.block_size != 5 or !self.head_sharded or self.tp_group == null or self.mk.markov_bias_step == null or self.bk.argmax_pair_f32 == null) return error.UnsupportedDraftBatch;
        for (self.peers) |p| if (p.mk.markov_bias_step == null or p.bk.argmax_pair_f32 == null) return error.UnsupportedDraftBatch;
        try inp.check();
        const n = inp.n;
        const b: u32 = @intCast(n * 5);
        var ids: [20]u32 = @splat(self.mw.noise_token_id);
        for (0..n) |i| ids[5 * i] = inp.anchors[i];
        var sigs: [4]*hal.Signal = undefined;
        sigs[0] = self.sig;
        for (0..4) |ri| {
            const rv = if (ri == 0) self.rank0View() else peerView(&self.peers[ri - 1]);
            const next = if (ri == 0) self.next_tok_s else self.peers[ri - 1].next_tok_s;
            sigs[ri] = rv.sig;
            try rv.scratch.copyIn(self.device, rv.ids_s, std.mem.sliceAsBytes(ids[0..b]));
            try rv.scratch.copyIn(self.device, next, std.mem.sliceAsBytes(inp.anchors[0..n]));
        }
        // A scalar block never has 10, 15 or 20 rows. Width changes, including a
        // transition through serial decode, invalidate the previous capture.
        const hit = self.draft_graph_b == b and self.draft_graphs[0] != null and self.draft_graph_n_ranks == 4 and
            std.mem.eql(u64, self.draft_graph_embed_vas[0..4], &inp.embeds) and std.mem.eql(u64, self.draft_graph_head_vas[0..4], &inp.heads);
        if (!hit) {
            self.deinitDraftGraphs();
            var live: usize = 0;
            errdefer {
                for (self.tp_queues[0..live]) |q| self.device.endGraphCapture(q) catch {};
                self.deinitDraftGraphs();
            }
            for (self.tp_queues[0..4], 0..) |q, ri| {
                const dev = if (ri == 0) self.scratch.buf.dev_idx else self.peers[ri - 1].dev_idx;
                self.draft_graphs[ri] = try aql_graph.AqlGraph.init(self.allocator, self.device, dev, 256 * 1024);
                try self.device.beginGraphCapture(q, &self.draft_graphs[ri].?);
                live += 1;
            }
            try self.captureLanes(inp);
            while (live > 0) {
                try self.device.endGraphCapture(self.tp_queues[live - 1]);
                live -= 1;
            }
            @memcpy(self.draft_graph_embed_vas[0..4], &inp.embeds);
            @memcpy(self.draft_graph_head_vas[0..4], &inp.heads);
            self.draft_graph_b = b;
            self.draft_graph_n_ranks = 4;
        }
        var gs: [4]*const aql_graph.AqlGraph = undefined;
        for (0..4) |ri| {
            const g = &self.draft_graphs[ri].?;
            gs[ri] = g;
            const hp = g.kernarg_buf.host_ptr orelse return error.InvalidDraftCapture;
            const patches = self.draft_patches[ri].items;
            var seen: [4]u32 = @splat(0);
            for (patches) |p| {
                if (p.lane >= n) return error.InvalidDraftLane;
                seen[p.lane] += 1;
                const m_kv = inp.kv[ri][p.lane];
                const main_pos = m_kv.next_main_pos;
                const draft_pos = main_pos + 1;
                switch (p.kind) {
                    .main_pos => std.mem.writeInt(u32, hp[p.ka_off..][0..4], main_pos, .little),
                    .draft_pos => std.mem.writeInt(u32, hp[p.ka_off..][0..4], draft_pos, .little),
                    .last_main_hidden => std.mem.writeInt(u64, hp[p.ka_off..][0..8], m_kv.last_main_hidden_va, .little),
                    .window_va => std.mem.writeInt(u64, hp[p.ka_off..][0..8], m_kv.window_vas[p.stage], .little),
                }
            }
            // Main projection plus eight relocations per stage and lane.
            for (seen[0..n]) |count| if (count != 25) return error.InvalidDraftPatchCount;
        }
        try aql_graph.validateMultiRankGraphsNonEmpty(&gs, true);
        for (0..4) |ri| {
            if (self.fitq_trace) |t| {
                try t.replay(ri, self.device, self.tp_queues[ri], gs[ri], sigs[ri]);
            } else try self.device.replayGraph(self.tp_queues[ri], gs[ri], sigs[ri]);
            self.device.flushQueue(self.tp_queues[ri]);
        }
        for (0..4) |ri| try self.device.waitSignal(self.tp_queues[ri], sigs[ri], 60_000_000_000);
        try self.tp_group.?.checkAbort();
        var toks: [24]u32 = undefined;
        var cs: [20]f32 = undefined;
        try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(toks[0 .. 6 * n]), self.next_tok_s);
        try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(cs[0..b]), self.conf_s);
        var out: [4]MtpDraftOutput = @splat(.{ .tokens = @splat(0), .confidences = @splat(0), .len = 0 });
        for (0..n) |i| {
            if (toks[i] != inp.anchors[i]) return error.InvalidDraftAnchor;
            out[i].len = 5;
            for (0..5) |k| {
                out[i].tokens[k] = toks[(k + 1) * n + i];
                out[i].confidences[k] = cs[i * 5 + k];
            }
        }
        return out;
    }

    pub fn draftBlockEx(
        self: *MtpRuntime,
        m_kv: *MtpKvState,
        peer_kvs: []const ?*MtpKvState,
        anchor_tok: u32,
        body_embed_va: u64,
        peer_embed_vas: []const u64,
        body_embed_is_bf16: bool,
        body_head_va: u64,
        peer_head_vas: []const u64,
        body_head_is_bf16: bool,
        sampling: api.SamplingParams,
        prng_state: *u64,
        out_draft_logits: ?[]f32, // if non-null, length = block_size * vocab_size
    ) !MtpDraftOutput {
        if (!m_kv.has_seeded) return error.MtpWindowNotSeeded;
        const is_ep = (self.mw.ep_world > 1);
        const b = self.mw.block_size;
        const h = self.mc.hidden_size;
        const hc: u32 = @max(self.mc.hc_count, 4);
        const n_heads = self.mc.num_attention_heads;
        const hd = self.mc.head_dim;
        const q_rank = self.mc.q_lora_rank;
        const o_groups = ds41_cfg.oGroups(&self.mc);
        const o_rank = self.mc.o_lora_rank;
        const o_grp_in = (n_heads * hd) / o_groups;
        const o_tot = o_groups * o_rank;
        const ne = self.mw.n_experts;
        const tk = self.mw.top_k;
        const inter = mtpInterDim(&self.mc);
        const eps = self.mc.rms_norm_eps;
        const main_pos = m_kv.next_main_pos;
        const draft_pos = main_pos + 1;
        const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        if (is_ep and (peer_kvs.len != self.peers.len or peer_embed_vas.len != self.peers.len)) {
            return error.UnsupportedTpGeometry;
        }
        if (self.head_sharded and peer_head_vas.len != self.peers.len) {
            return error.UnsupportedTpGeometry;
        }
        const greedy = util.sampling.isGreedy(sampling);
        const need_argmax = greedy and out_draft_logits == null;
        // Denoising always uses the entire block. TP4 joint greedy decoding
        // can skip independent output rows past the longest requested prefix.
        const score_count = if (need_argmax and self.greedy_score_limit > 0) @min(b, self.greedy_score_limit) else b;
        const lm_rows = if (self.joint_lm_prefix and need_argmax and self.peers.len == 3 and self.head_sharded) score_count else b;
        const can_graph = (self.mk.markov_bias_step != null and b + 1 <= 16 and b <= MAX_DRAFT_BLOCK);
        if (self.enforce_zero_eager_decode and !can_graph) return error.EagerDecodeForbidden;
        const fused_head_sharded = blk: {
            if (!can_graph or !need_argmax or !self.head_sharded or self.tp_group == null) break :blk false;
            if (self.bk.argmax_pair_f32 == null) break :blk false;
            for (self.peers) |*p| {
                if (p.bk.argmax_pair_f32 == null) break :blk false;
            }
            break :blk true;
        };
        const fused_mode = (can_graph and need_argmax and !self.head_sharded) or fused_head_sharded;
        const n_ranks: usize = if (is_ep) self.peers.len + 1 else 1;
        const markov_ranks: usize = if (self.head_sharded) n_ranks else 1;

        var draft_ids: [MAX_DRAFT_BLOCK]u32 = @splat(self.mw.noise_token_id);
        draft_ids[0] = anchor_tok;
        try self.scratch.copyIn(self.device, self.ids_s, std.mem.sliceAsBytes(draft_ids[0..b]));
        if (is_ep) {
            for (self.peers) |*p| {
                try p.scratch.copyIn(self.device, p.ids_s, std.mem.sliceAsBytes(draft_ids[0..b]));
            }
        }
        if (fused_mode) {
            const anc_arr = [_]u32{anchor_tok};
            try self.scratch.copyIn(self.device, .{ .va = self.next_tok_s.va, .offset = self.next_tok_s.offset, .size = 4 }, std.mem.sliceAsBytes(&anc_arr));
            if (fused_head_sharded) {
                for (self.peers) |*p| {
                    try p.scratch.copyIn(self.device, .{ .va = p.next_tok_s.va, .offset = p.next_tok_s.offset, .size = 4 }, std.mem.sliceAsBytes(&anc_arr));
                }
            }
        }

        var out = MtpDraftOutput{
            .tokens = @splat(0),
            .confidences = @splat(0.0),
            .len = score_count,
        };

        var vas_match = (self.draft_graph_embed_vas[0] == body_embed_va and self.draft_graph_head_vas[0] == body_head_va);
        if (vas_match and is_ep) {
            for (peer_embed_vas, 0..) |eva, idx| {
                if (self.draft_graph_embed_vas[idx + 1] != eva) {
                    vas_match = false;
                    break;
                }
            }
        }
        if (vas_match and self.head_sharded) {
            for (peer_head_vas, 0..) |hva, idx| {
                if (self.draft_graph_head_vas[idx + 1] != hva) {
                    vas_match = false;
                    break;
                }
            }
        }

        const graph_hit = can_graph and
            self.draft_graphs[0] != null and
            self.draft_graph_n_ranks == n_ranks and
            self.draft_graph_markov_ranks == markov_ranks and
            self.draft_graph_b == b and
            self.draft_graph_score_count == score_count and
            self.draft_graph_lm_rows == lm_rows and
            self.draft_graph_fused == fused_mode and
            self.draft_graph_need_argmax == need_argmax and
            self.draft_graph_head_sharded == self.head_sharded and
            vas_match;

        var capturing = false;
        var cap_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        var cap_count: usize = 0;
        errdefer {
            for (0..cap_count) |ri| {
                _ = self.device.endGraphCapture(cap_queues[ri]) catch {};
            }
            if (capturing) self.deinitDraftGraphs();
        }

        if (can_graph and !graph_hit) {
            self.deinitDraftGraphs();
            self.draft_graph_embed_vas = @splat(0);
            self.draft_graph_head_vas = @splat(0);
            self.draft_graph_embed_vas[0] = body_embed_va;
            self.draft_graph_head_vas[0] = body_head_va;
            if (is_ep) {
                for (peer_embed_vas, 0..) |eva, idx| self.draft_graph_embed_vas[idx + 1] = eva;
            }
            if (self.head_sharded) {
                for (peer_head_vas, 0..) |hva, idx| self.draft_graph_head_vas[idx + 1] = hva;
            }
            self.draft_graph_b = b;
            self.draft_graph_score_count = score_count;
            self.draft_graph_lm_rows = lm_rows;
            self.draft_graph_n_ranks = n_ranks;
            self.draft_graph_markov_ranks = markov_ranks;
            self.draft_graph_fused = fused_mode;
            self.draft_graph_need_argmax = need_argmax;
            self.draft_graph_head_sharded = self.head_sharded;

            capturing = true;
            const g_bytes: usize = 128 * 1024;
            self.draft_graphs[0] = try aql_graph.AqlGraph.init(self.allocator, self.device, self.scratch.buf.dev_idx, g_bytes);
            try self.device.beginGraphCapture(self.q, &(self.draft_graphs[0].?));
            cap_queues[0] = self.q;
            cap_count = 1;
            if (is_ep) {
                for (self.peers, 0..) |*p, idx| {
                    self.draft_graphs[idx + 1] = try aql_graph.AqlGraph.init(self.allocator, self.device, p.dev_idx, g_bytes);
                    try self.device.beginGraphCapture(p.q, &(self.draft_graphs[idx + 1].?));
                    cap_queues[idx + 1] = p.q;
                    cap_count += 1;
                }
            }
        }

        if (!(can_graph and graph_hit)) {
            const r0_v = self.rank0View();
            const cap_p0: ?*std.ArrayList(DsparkPatch) = if (capturing) &self.draft_patches[0] else null;
            const cap_g0: ?*const aql_graph.AqlGraph = if (capturing) &(self.draft_graphs[0].?) else null;
            // main_x = main_norm(main_proj(last_main_hidden))
            try r0_v.launchMat(self.allocator, self.device, self.mw.main_proj, self.mw.main_proj_fitq, m_kv.last_main_hidden_va, 1, self.main_x_va, cap_p0, cap_g0, .last_main_hidden, 0);
            try self.sub(self.bk.rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.main_x_va,
                .w_va = self.mw.main_norm_va,
                .out_va = self.main_x_va,
                .m_tokens = 1,
                .hidden = h,
                .in_stride = h,
                .out_stride = h,
                .w_is_bf16 = @intFromBool(self.mw.main_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });

            try self.sub(self.bk.embed_gather, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
                .ids_va = self.ids_s.va,
                .embed_va = body_embed_va,
                .out_va = self.res_va,
                .m_tokens = b,
                .hidden = h,
                .stream_count = hc,
                .embed_is_bf16 = @intFromBool(body_embed_is_bf16),
                .out_is_f32 = 1,
                .pad0 = 0,
            });

            var has_prev = false;
            if (is_ep) {
                const w = self.mw.ep_world;
                const r0 = self.rank0View();
                for (self.peers, 0..) |*p, idx| {
                    const pv = peerView(p);
                    const p_kv = peer_kvs[idx].?;
                    try pv.launchMat(self.allocator, self.device, pv.mw.main_proj, pv.mw.main_proj_fitq, p_kv.last_main_hidden_va, 1, pv.main_x_va, if (capturing) &self.draft_patches[idx + 1] else null, if (capturing) &(self.draft_graphs[idx + 1].?) else null, .last_main_hidden, 0);
                    try pv.sub(self.device, pv.bk.rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = pv.main_x_va,
                        .w_va = pv.mw.main_norm_va,
                        .out_va = pv.main_x_va,
                        .m_tokens = 1,
                        .hidden = h,
                        .in_stride = h,
                        .out_stride = h,
                        .w_is_bf16 = @intFromBool(pv.mw.main_norm_is_bf16),
                        .in_is_f32 = 0,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });
                    try pv.sub(self.device, pv.bk.embed_gather, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
                        .ids_va = pv.ids_s.va,
                        .embed_va = peer_embed_vas[idx],
                        .out_va = pv.res_va,
                        .m_tokens = b,
                        .hidden = h,
                        .stream_count = hc,
                        .embed_is_bf16 = @intFromBool(body_embed_is_bf16),
                        .out_is_f32 = 1,
                        .pad0 = 0,
                    });
                }
                var delta_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                delta_vas[0] = r0.delta_va;
                for (self.peers, 0..) |*p, idx| delta_vas[idx + 1] = p.delta_va;
                for (0..self.mw.stages.len) |si| {
                    try self.runRankStageEpPart1(
                        r0,
                        &.{m_kv},
                        &r0.mw.stages[si],
                        si,
                        b,
                        has_prev,
                        if (capturing) &self.draft_patches[0] else null,
                        if (capturing) &(self.draft_graphs[0].?) else null,
                    );
                    for (self.peers, 0..) |*p, idx| {
                        try self.runRankStageEpPart1(
                            peerView(p),
                            &.{peer_kvs[idx].?},
                            &p.mw.stages[si],
                            si,
                            b,
                            has_prev,
                            if (capturing) &self.draft_patches[idx + 1] else null,
                            if (capturing) &(self.draft_graphs[idx + 1].?) else null,
                        );
                    }
                    try self.tp_group.?.allReduceF16Async(delta_vas[0..w], delta_vas[0..w], @as(usize, b) * h, self.tp_queues[0..w]);
                    try self.runRankStageEpPart2(r0, b, h);
                    for (self.peers) |*p| try self.runRankStageEpPart2(peerView(p), b, h);
                    has_prev = true;
                }
            } else for (self.mw.stages, 0..) |*st_w, si| {
                // Save slot `main_pos % window_cap` for rollback on verify rejection? Actually `main_pos` IS committed!
                // `main_kv` at `main_pos` belongs permanently to the accepted anchor prefix, so committing it directly is exact!
                const attn_mhc = abi.Hix2Ds41MhcGatesSplitArgs{
                    .res_va = self.res_va,
                    .fn_va = st_w.hc_attn.fn_va,
                    .base_va = st_w.hc_attn.base_va,
                    .scale_va = st_w.hc_attn.scale_va,
                    .part_va = self.mhc_part_va,
                    .out_gates_va = self.gates_va,
                    .m_tokens = b,
                    .hidden = h,
                    .n_chunks = 64,
                    .sinkhorn_iters = self.mc.hc_sinkhorn_iters,
                    .hc_eps = self.mc.hc_eps,
                    .rms_eps = eps,
                    .res_is_f32 = 1,
                    .pad0 = 0,
                };
                try self.sub(self.bk.mhc_gates_p1, .{ b, 64, 1 }, .{ 128, 1, 1 }, attn_mhc);
                try self.sub(self.bk.mhc_gates_p2, .{ b, 1, 1 }, .{ 32, 1, 1 }, attn_mhc);
                try self.sub(self.bk.mhc_pre_mix, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                    .res_va = self.res_va,
                    .prev_gates_va = if (has_prev) self.prev_gates_va else 0,
                    .out_va = self.layer_in_va,
                    .m_tokens = b,
                    .hidden = h,
                    .has_prev = @intFromBool(has_prev),
                    .io_flags = 3,
                });
                try self.sub(self.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.layer_in_va,
                    .w_va = st_w.attn_norm_va,
                    .out_va = self.norm_out_va,
                    .m_tokens = b,
                    .hidden = h,
                    .in_stride = h,
                    .out_stride = h,
                    .w_is_bf16 = @intFromBool(st_w.attn_norm_is_bf16),
                    .in_is_f32 = 1,
                    .out_is_f32 = 0,
                    .eps = eps,
                });

                // main_kv at main_pos -> commit to window
                try r0_v.launchMat(self.allocator, self.device, st_w.wkv, st_w.wkv_fitq, self.main_x_va, 1, self.kv_va, cap_p0, cap_g0, null, @intCast(si));
                try self.sub(self.bk.rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.kv_va,
                    .w_va = st_w.kv_norm_va,
                    .out_va = self.kv_va,
                    .m_tokens = 1,
                    .hidden = hd,
                    .in_stride = hd,
                    .out_stride = hd,
                    .w_is_bf16 = @intFromBool(st_w.kv_norm_is_bf16),
                    .in_is_f32 = 0,
                    .out_is_f32 = 0,
                    .eps = eps,
                });
                try self.sub(self.bk.rope_partial, .{ 1, 1, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                    .x_va = self.kv_va,
                    .m_tokens = 1,
                    .n_heads = 1,
                    .head_dim = hd,
                    .rope_dim = self.mc.qk_rope_head_dim,
                    .start_pos = main_pos,
                    .pos_stride = 1,
                    .inverse = 0,
                    .compressed = 0,
                    .orig_max_pos = 0,
                    .theta = self.mc.rope_theta,
                    .factor = 1.0,
                    .beta_fast = 32.0,
                    .beta_slow = 1.0,
                    .pad0 = 0,
                });
                try self.recordDraftPatch(capturing, .main_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));
                try self.sub(self.mk.kv_commit, .{ 1, (hd + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkKvCommitArgs{
                    .kv_va = self.kv_va,
                    .window_va = m_kv.window_vas[si],
                    .m_tokens = 1,
                    .start_pos = main_pos,
                    .head_dim = hd,
                    .window_cap = m_kv.window_cap,
                });
                try self.recordDraftPatch(capturing, .main_pos, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkKvCommitArgs, "start_pos"));
                try self.recordDraftPatch(capturing, .window_va, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkKvCommitArgs, "window_va"));

                // Draft Q & draft KV at draft_pos..draft_pos+b
                try r0_v.launchMat(self.allocator, self.device, st_w.wq_a, st_w.wq_a_fitq, self.norm_out_va, b, self.qr_va, cap_p0, cap_g0, null, @intCast(si));
                try self.sub(self.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.qr_va,
                    .w_va = st_w.q_norm_va,
                    .out_va = self.qr_va,
                    .m_tokens = b,
                    .hidden = q_rank,
                    .in_stride = q_rank,
                    .out_stride = q_rank,
                    .w_is_bf16 = @intFromBool(st_w.q_norm_is_bf16),
                    .in_is_f32 = 0,
                    .out_is_f32 = 0,
                    .eps = eps,
                });
                try r0_v.launchMat(self.allocator, self.device, st_w.wq_b, st_w.wq_b_fitq, self.qr_va, b, self.q_va, cap_p0, cap_g0, null, @intCast(si));
                try self.sub(self.bk.rope_partial, .{ n_heads, b, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                    .x_va = self.q_va,
                    .m_tokens = b,
                    .n_heads = n_heads,
                    .head_dim = hd,
                    .rope_dim = self.mc.qk_rope_head_dim,
                    .start_pos = draft_pos,
                    .pos_stride = 1,
                    .inverse = 0,
                    .compressed = 0,
                    .orig_max_pos = 0,
                    .theta = self.mc.rope_theta,
                    .factor = 1.0,
                    .beta_fast = 32.0,
                    .beta_slow = 1.0,
                    .pad0 = 0,
                });
                try self.recordDraftPatch(capturing, .draft_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));

                try r0_v.launchMat(self.allocator, self.device, st_w.wkv, st_w.wkv_fitq, self.norm_out_va, b, self.draft_kv_va, cap_p0, cap_g0, null, @intCast(si));
                try self.sub(self.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.draft_kv_va,
                    .w_va = st_w.kv_norm_va,
                    .out_va = self.draft_kv_va,
                    .m_tokens = b,
                    .hidden = hd,
                    .in_stride = hd,
                    .out_stride = hd,
                    .w_is_bf16 = @intFromBool(st_w.kv_norm_is_bf16),
                    .in_is_f32 = 0,
                    .out_is_f32 = 0,
                    .eps = eps,
                });
                try self.sub(self.bk.rope_partial, .{ 1, b, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                    .x_va = self.draft_kv_va,
                    .m_tokens = b,
                    .n_heads = 1,
                    .head_dim = hd,
                    .rope_dim = self.mc.qk_rope_head_dim,
                    .start_pos = draft_pos,
                    .pos_stride = 1,
                    .inverse = 0,
                    .compressed = 0,
                    .orig_max_pos = 0,
                    .theta = self.mc.rope_theta,
                    .factor = 1.0,
                    .beta_fast = 32.0,
                    .beta_slow = 1.0,
                    .pad0 = 0,
                });
                try self.recordDraftPatch(capturing, .draft_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));

                try self.sub(self.mk.sparse_attn, .{ n_heads, b, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkSparseAttnArgs{
                    .q_va = self.q_va,
                    .window_va = m_kv.window_vas[si],
                    .draft_kv_va = self.draft_kv_va,
                    .sink_va = st_w.attn_sink_va,
                    .out_va = self.o_va,
                    .block_size = b,
                    .start_pos = main_pos,
                    .n_heads = n_heads,
                    .head_dim = hd,
                    .window_cap = m_kv.window_cap,
                    .scale = mla_scale,
                });
                try self.recordDraftPatch(capturing, .main_pos, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkSparseAttnArgs, "start_pos"));
                try self.recordDraftPatch(capturing, .window_va, @intCast(si), @offsetOf(abi.Hix2Ds41DsparkSparseAttnArgs, "window_va"));
                try self.sub(self.bk.rope_partial, .{ n_heads, b, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                    .x_va = self.o_va,
                    .m_tokens = b,
                    .n_heads = n_heads,
                    .head_dim = hd,
                    .rope_dim = self.mc.qk_rope_head_dim,
                    .start_pos = draft_pos,
                    .pos_stride = 1,
                    .inverse = 1,
                    .compressed = 0,
                    .orig_max_pos = 0,
                    .theta = self.mc.rope_theta,
                    .factor = 1.0,
                    .beta_fast = 32.0,
                    .beta_slow = 1.0,
                    .pad0 = 0,
                });
                try self.recordDraftPatch(capturing, .draft_pos, @intCast(si), @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"));

                // Grouped wo_a -> wo_b
                const row_in_stride = n_heads * hd;
                const row_out_stride = o_tot;
                if (st_w.n_wo_a_fitq > 0) {
                    for (0..o_groups) |g| {
                        try self.sub(self.bk.strided_copy_2d, .{ (b * o_grp_in + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                            .src_va = self.o_va + @as(u64, g) * o_grp_in * 2,
                            .dst_va = self.wo_a_in_va,
                            .m_tokens = b,
                            .width = o_grp_in,
                            .src_stride = row_in_stride,
                            .dst_stride = o_grp_in,
                        });
                        try r0_v.launchMat(self.allocator, self.device, .{ .q_va = 0, .sc_va = 0, .n_rows = 0, .k_cols = 0 }, st_w.wo_a_fitq[g], self.wo_a_in_va, b, self.wo_a_out_va, cap_p0, cap_g0, null, @intCast(si));
                        try self.sub(self.bk.strided_copy_2d, .{ (b * o_rank + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                            .src_va = self.wo_a_out_va,
                            .dst_va = self.grouped_va + @as(u64, g) * o_rank * 2,
                            .m_tokens = b,
                            .width = o_rank,
                            .src_stride = o_rank,
                            .dst_stride = row_out_stride,
                        });
                    }
                } else if (!st_w.wo_a_is_mxfp4 and self.mk.mxfp8_wo_a_gemv != null and row_in_stride == o_groups * o_grp_in and row_out_stride == o_groups * o_rank) {
                    try self.sub(self.mk.mxfp8_wo_a_gemv.?, .{ (st_w.wo_a_group_n + 3) / 4, o_groups, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Mxfp8WoAArgs{
                        .a_va = self.o_va,
                        .b_q_va = st_w.wo_a_q_va,
                        .b_scale_va = st_w.wo_a_sc_va,
                        .c_va = self.grouped_va,
                        .m_tokens = b,
                        .o_groups = o_groups,
                        .group_n = st_w.wo_a_group_n,
                        .group_k = st_w.wo_a_group_k,
                        .q_stride = @intCast(st_w.wo_a_q_stride),
                        .sc_stride = @intCast(st_w.wo_a_sc_stride),
                        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                        .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR | (if (st_w.wo_a_scale_2d32) abi.HIX2_MXFP_LAYOUT_SCALE_2D32 else 0),
                    });
                } else {
                    for (0..o_groups) |g| {
                        try self.sub(self.bk.strided_copy_2d, .{ (b * o_grp_in + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                            .src_va = self.o_va + @as(u64, g) * o_grp_in * 2,
                            .dst_va = self.wo_a_in_va,
                            .m_tokens = b,
                            .width = o_grp_in,
                            .src_stride = row_in_stride,
                            .dst_stride = o_grp_in,
                        });
                        const gmat = Mxfp8MatrixGpu{
                            .q_va = st_w.wo_a_q_va + g * st_w.wo_a_q_stride,
                            .sc_va = st_w.wo_a_sc_va + g * st_w.wo_a_sc_stride,
                            .n_rows = st_w.wo_a_group_n,
                            .k_cols = st_w.wo_a_group_k,
                            .group_size = 32,
                            .scale_2d32 = st_w.wo_a_scale_2d32,
                            .is_mxfp4 = st_w.wo_a_is_mxfp4,
                        };
                        try launchMxfp8Matmul(self.device, self.q, &self.mk, gmat, self.wo_a_in_va, b, self.wo_a_out_va);
                        try self.sub(self.bk.strided_copy_2d, .{ (b * o_rank + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                            .src_va = self.wo_a_out_va,
                            .dst_va = self.grouped_va + @as(u64, g) * o_rank * 2,
                            .m_tokens = b,
                            .width = o_rank,
                            .src_stride = o_rank,
                            .dst_stride = row_out_stride,
                        });
                    }
                }
                try r0_v.launchMat(self.allocator, self.device, st_w.wo_b, st_w.wo_b_fitq, self.grouped_va, b, self.delta_va, cap_p0, cap_g0, null, @intCast(si));
                try self.sub(self.bk.mhc_combine, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                    .res_va = self.res_va,
                    .delta_va = self.delta_va,
                    .gates_va = self.gates_va,
                    .m_tokens = b,
                    .hidden = h,
                    .res_is_f32 = 1,
                    .pad0 = 0,
                });
                try self.sub(self.bk.copy_rows, .{ (b * 48 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = self.gates_va,
                    .dst_va = self.prev_gates_va,
                    .n_elems = b * 48,
                    .pad0 = 0,
                });
                has_prev = true;

                // FFN Delayed mHC + Shared MXFP8 + Routed MXFP4 MoE
                const ffn_mhc = abi.Hix2Ds41MhcGatesSplitArgs{
                    .res_va = self.res_va,
                    .fn_va = st_w.hc_ffn.fn_va,
                    .base_va = st_w.hc_ffn.base_va,
                    .scale_va = st_w.hc_ffn.scale_va,
                    .part_va = self.mhc_part_va,
                    .out_gates_va = self.gates_va,
                    .m_tokens = b,
                    .hidden = h,
                    .n_chunks = 64,
                    .sinkhorn_iters = self.mc.hc_sinkhorn_iters,
                    .hc_eps = self.mc.hc_eps,
                    .rms_eps = eps,
                    .res_is_f32 = 1,
                    .pad0 = 0,
                };
                try self.sub(self.bk.mhc_gates_p1, .{ b, 64, 1 }, .{ 128, 1, 1 }, ffn_mhc);
                try self.sub(self.bk.mhc_gates_p2, .{ b, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc);
                try self.sub(self.bk.mhc_pre_mix, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                    .res_va = self.res_va,
                    .prev_gates_va = self.prev_gates_va,
                    .out_va = self.layer_in_va,
                    .m_tokens = b,
                    .hidden = h,
                    .has_prev = 1,
                    .io_flags = 3,
                });
                try self.sub(self.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.layer_in_va,
                    .w_va = st_w.ffn_norm_va,
                    .out_va = self.norm_out_va,
                    .m_tokens = b,
                    .hidden = h,
                    .in_stride = h,
                    .out_stride = h,
                    .w_is_bf16 = @intFromBool(st_w.ffn_norm_is_bf16),
                    .in_is_f32 = 1,
                    .out_is_f32 = 0,
                    .eps = eps,
                });

                // Shared expert (MXFP8 or FITQ2)
                const sh_inter = st_w.shared_w1.n_rows;
                if (st_w.shared_w1_fitq != null) {
                    try r0_v.launchMat(self.allocator, self.device, st_w.shared_w1, st_w.shared_w1_fitq, self.norm_out_va, b, self.gate_buf_va, cap_p0, cap_g0, null, @intCast(si));
                    try r0_v.launchMat(self.allocator, self.device, st_w.shared_w3, st_w.shared_w3_fitq, self.norm_out_va, b, self.up_buf_va, cap_p0, cap_g0, null, @intCast(si));
                    try self.sub(self.bk.clamped_swiglu, .{ (b * sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = self.gate_buf_va,
                        .up_va = self.up_buf_va,
                        .out_va = self.gate_buf_va,
                        .n_rows = b,
                        .inter_dim = sh_inter,
                        .in_stride = sh_inter,
                        .out_stride = sh_inter,
                        .limit = self.mc.swiglu_limit,
                        .pad0 = 0,
                    });
                } else if (canUseMxfp8W13Swiglu(&self.mk, st_w.shared_w1, st_w.shared_w3, b, self.norm_out_va)) {
                    const sw_k = if (b == 1) self.mk.mxfp8_w13_swiglu_m8_w1.? else self.mk.mxfp8_w13_swiglu_m8.?;
                    const sw_gx: u32 = if (b == 1) sh_inter else (sh_inter + 3) / 4;
                    const sw_bx: u32 = if (b == 1) 32 else 128;
                    try self.sub(sw_k, .{ sw_gx, 1, 1 }, .{ sw_bx, 1, 1 }, buildMxfp8W13SwigluArgs(st_w.shared_w1, st_w.shared_w3, self.norm_out_va, b, self.gate_buf_va, self.mc.swiglu_limit));
                } else {
                    try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.shared_w1, self.norm_out_va, b, self.gate_buf_va);
                    try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.shared_w3, self.norm_out_va, b, self.up_buf_va);
                    try self.sub(self.bk.clamped_swiglu, .{ (b * sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = self.gate_buf_va,
                        .up_va = self.up_buf_va,
                        .out_va = self.gate_buf_va,
                        .n_rows = b,
                        .inter_dim = sh_inter,
                        .in_stride = sh_inter,
                        .out_stride = sh_inter,
                        .limit = self.mc.swiglu_limit,
                        .pad0 = 0,
                    });
                }
                try r0_v.launchMat(self.allocator, self.device, st_w.shared_w2, st_w.shared_w2_fitq, self.gate_buf_va, b, self.shared_out_va, cap_p0, cap_g0, null, @intCast(si));

                // Router + Routed MXFP4 MoE
                const rt_args = abi.Hix2Ds41RouterSplitArgs{
                    .x_va = self.norm_out_va,
                    .gate_w_va = st_w.gate_w_va,
                    .gate_bias_va = st_w.gate_bias_va,
                    .scores_va = self.router_sc_va,
                    .choices_va = self.router_ch_va,
                    .out_eids_va = self.eids_va,
                    .out_weights_va = self.eweights_va,
                    .m_tokens = b,
                    .hidden = h,
                    .n_experts = ne,
                    .top_k = tk,
                    .w_is_bf16 = @intFromBool(st_w.gate_w_is_bf16),
                    .scoring_sqrtsoftplus = @intFromBool(self.mc.scoring_func_sqrtsoftplus),
                    .norm_topk_prob = @intFromBool(self.mc.norm_topk_prob),
                    .routed_scaling_factor = self.mc.routed_scaling_factor,
                };
                try self.sub(self.bk.router_p1, .{ (ne + 7) / 8, b, 1 }, .{ 256, 1, 1 }, rt_args);
                try self.sub(self.bk.router_p2, .{ b, 1, 1 }, .{ 256, 1, 1 }, rt_args);

                const pairs = b * tk;
                try self.runDraftRoutedMoe(self.rank0View(), st_w, self.eids_va, b, tk, pairs, ne, h, inter);

                try self.sub(self.bk.moe_accum, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumArgs{
                    .routed_va = self.routed_out_va,
                    .shared_va = self.shared_out_va,
                    .weights_va = self.eweights_va,
                    .out_va = self.delta_va,
                    .m_tokens = b,
                    .hidden = h,
                    .top_k = tk,
                    .has_shared = 1,
                });
                try self.sub(self.bk.mhc_combine, .{ b, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                    .res_va = self.res_va,
                    .delta_va = self.delta_va,
                    .gates_va = self.gates_va,
                    .m_tokens = b,
                    .hidden = h,
                    .res_is_f32 = 1,
                    .pad0 = 0,
                });
                try self.sub(self.bk.copy_rows, .{ (b * 48 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = self.gates_va,
                    .dst_va = self.prev_gates_va,
                    .n_elems = b * 48,
                    .pad0 = 0,
                });
            }
        }

        const lm_batched = (b > 1 and b <= 8);
        const v_sz = self.mc.vocab_size;
        const v_loc = if (self.head_sharded) self.head_vocab_local else v_sz;

        if (!(can_graph and graph_hit)) {
            // Collapse pre-norm hidden (for confidence_head), norm, and compute base LM head logits[lm_rows, vocab_local]
            try self.sub(self.bk.mhc_collapse, .{ lm_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                .res_va = self.res_va,
                .prev_gates_va = self.prev_gates_va,
                .norm_w_va = 0,
                .out_va = self.hidden_pre_va,
                .m_tokens = lm_rows,
                .hidden = h,
                .has_prev = 1,
                .w_is_bf16 = 0,
                .rms_eps = eps,
                .res_is_f32 = 1,
            });
            try self.sub(self.bk.rmsnorm, .{ lm_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.hidden_pre_va,
                .w_va = self.mw.norm_va,
                .out_va = self.hidden_norm_va,
                .m_tokens = lm_rows,
                .hidden = h,
                .in_stride = h,
                .out_stride = h,
                .w_is_bf16 = @intFromBool(self.mw.norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try self.sub(self.bk.dense_bf16_gemv, .{ (v_loc + 3) / 4, if (lm_batched) 1 else lm_rows, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                .x_va = self.hidden_norm_va,
                .w_va = body_head_va,
                .out_va = self.logits_s.va,
                .m_tokens = lm_rows,
                .n_rows = v_loc,
                .k_cols = h,
                .w_is_bf16 = @intFromBool(body_head_is_bf16),
                .out_f32 = 1,
                .pad0 = if (lm_batched) 1 else 0,
            });
            if (self.head_sharded) {
                for (self.peers, 0..) |*p, idx| {
                    const pv = peerView(p);
                    try pv.sub(self.device, pv.bk.mhc_collapse, .{ lm_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                        .res_va = pv.res_va,
                        .prev_gates_va = pv.prev_gates_va,
                        .norm_w_va = 0,
                        .out_va = p.hidden_pre_va,
                        .m_tokens = lm_rows,
                        .hidden = h,
                        .has_prev = 1,
                        .w_is_bf16 = 0,
                        .rms_eps = eps,
                        .res_is_f32 = 1,
                    });
                    try pv.sub(self.device, pv.bk.rmsnorm, .{ lm_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = p.hidden_pre_va,
                        .w_va = pv.mw.norm_va,
                        .out_va = p.hidden_norm_va,
                        .m_tokens = lm_rows,
                        .hidden = h,
                        .in_stride = h,
                        .out_stride = h,
                        .w_is_bf16 = @intFromBool(pv.mw.norm_is_bf16),
                        .in_is_f32 = 0,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });
                    try pv.sub(self.device, pv.bk.dense_bf16_gemv, .{ (v_loc + 3) / 4, if (lm_batched) 1 else lm_rows, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                        .x_va = p.hidden_norm_va,
                        .w_va = peer_head_vas[idx],
                        .out_va = p.logits_s.va,
                        .m_tokens = lm_rows,
                        .n_rows = v_loc,
                        .k_cols = h,
                        .w_is_bf16 = @intFromBool(body_head_is_bf16),
                        .out_f32 = 1,
                        .pad0 = if (lm_batched) 1 else 0,
                    });
                }
            }
        }

        // Mode 1: Fuse the body, LM head, requested Markov steps and confidence on rank 0.
        // Applies to single-rank, EP non-head_sharded, AND head_sharded TP via in-graph P2P argmaxF32Async,
        // eliminating b+1 extra replays and 6 host<->GPU sync round-trips per draft block.
        if (fused_mode) {
            if (!graph_hit) {
                for (0..score_count) |bi| {
                    const lrow_va = self.logits_s.va + @as(u64, bi) * v_loc * 4;
                    const emb_out_va = self.markov_embeds_va + @as(u64, bi) * self.mw.markov_rank * 2;
                    try self.sub(self.mk.markov_bias_step.?, .{ (v_loc + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovStepArgs{
                        .markov_embed_va = self.mw.markov_embed_va,
                        .markov_head_va = self.mw.markov_head_va,
                        .logits_va = lrow_va,
                        .out_embed_va = emb_out_va,
                        .tok_ids_va = self.next_tok_s.va,
                        .tok_idx = @intCast(bi),
                        .vocab = v_loc,
                        .rank = self.mw.markov_rank,
                        .w_is_bf16 = @intFromBool(self.mw.markov_is_bf16),
                        .out_embed_f16 = 1,
                        .pad0 = v_sz,
                    });
                    if (fused_head_sharded) {
                        const tok_out_off: u64 = @as(u64, bi + 1) * 4;
                        try self.sub(self.bk.argmax_pair_f32.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                            .logits_va = lrow_va,
                            .out_vals_va = self.argmax_val_s.va,
                            .out_ids_va = self.next_tok_s.va + tok_out_off,
                            .m_tokens = 1,
                            .vocab = v_loc,
                        });
                        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                        var id_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                        var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                        val_vas[0] = self.argmax_val_s.va;
                        id_vas[0] = self.next_tok_s.va + tok_out_off;
                        vocab_offs[0] = 0;
                        for (self.peers, 0..) |*p, idx| {
                            const pv = peerView(p);
                            const v_off: u64 = @as(u64, idx + 1) * v_loc;
                            const plrow_va = p.logits_s.va + @as(u64, bi) * v_loc * 4;
                            try pv.sub(self.device, pv.mk.markov_bias_step.?, .{ (v_loc + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovStepArgs{
                                .markov_embed_va = pv.mw.markov_embed_va,
                                .markov_head_va = pv.mw.markov_head_va + v_off * pv.mw.markov_rank * 2,
                                .logits_va = plrow_va,
                                .out_embed_va = 0,
                                .tok_ids_va = p.next_tok_s.va,
                                .tok_idx = @intCast(bi),
                                .vocab = v_loc,
                                .rank = pv.mw.markov_rank,
                                .w_is_bf16 = @intFromBool(pv.mw.markov_is_bf16),
                                .out_embed_f16 = 1,
                                .pad0 = v_sz,
                            });
                            try pv.sub(self.device, pv.bk.argmax_pair_f32.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                                .logits_va = plrow_va,
                                .out_vals_va = p.argmax_val_s.va,
                                .out_ids_va = p.next_tok_s.va + tok_out_off,
                                .m_tokens = 1,
                                .vocab = v_loc,
                            });
                            val_vas[idx + 1] = p.argmax_val_s.va;
                            id_vas[idx + 1] = p.next_tok_s.va + tok_out_off;
                            vocab_offs[idx + 1] = @intCast(v_off);
                        }
                        try self.tp_group.?.argmaxF32Async(
                            val_vas[0..n_ranks],
                            id_vas[0..n_ranks],
                            id_vas[0..n_ranks],
                            vocab_offs[0..n_ranks],
                            1,
                            self.tp_queues[0..n_ranks],
                            null,
                        );
                    } else {
                        try self.sub(self.bk.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxArgs{
                            .logits_va = lrow_va,
                            .out_ids_va = self.next_tok_s.va + @as(u64, bi + 1) * 4,
                            .m_tokens = 1,
                            .vocab = v_sz,
                        });
                    }
                }
                try self.sub(self.mk.confidence, .{ score_count, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkConfidenceArgs{
                    .hidden_va = self.hidden_pre_va,
                    .markov_embed_va = self.markov_embeds_va,
                    .proj_w_va = self.mw.confidence_proj_va,
                    .out_conf_va = self.conf_s.va,
                    .block_size = score_count,
                    .hidden = h,
                    .rank = self.mw.markov_rank,
                    .w_dtype = self.mw.confidence_w_dtype,
                });
                for (0..cap_count) |ri| {
                    try self.device.endGraphCapture(cap_queues[ri]);
                }
                cap_count = 0;
                capturing = false;
            } else {
                self.patchDraftGraphAt(0, m_kv, main_pos, draft_pos);
                if (is_ep) {
                    for (self.peers, 0..) |_, idx| {
                        self.patchDraftGraphAt(idx + 1, peer_kvs[idx].?, main_pos, draft_pos);
                    }
                }
            }
            var g_ptrs: [abi.HIX2_TP_MAX_WORLD]*const aql_graph.AqlGraph = undefined;
            for (0..n_ranks) |ri| g_ptrs[ri] = &(self.draft_graphs[ri].?);
            try aql_graph.validateMultiRankGraphsNonEmpty(g_ptrs[0..n_ranks], self.enforce_zero_eager_decode);
            try self.device.replayGraph(self.q, g_ptrs[0], self.sig);
            if (is_ep) {
                self.device.flushQueue(self.q);
                for (self.peers, 0..) |*p, idx| {
                    try self.device.replayGraph(p.q, g_ptrs[idx + 1], p.sig);
                    self.device.flushQueue(p.q);
                }
            }
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
            if (is_ep) {
                for (self.peers) |*p| try self.device.waitSignal(p.q, p.sig, 60_000_000_000);
                if (self.tp_group) |tp| try tp.checkAbort();
            }
            try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(out.tokens[0..score_count]), .{
                .va = self.next_tok_s.va + 4,
                .offset = self.next_tok_s.offset + 4,
                .size = score_count * 4,
            });
            try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(out.confidences[0..score_count]), .{
                .va = self.conf_s.va,
                .offset = self.conf_s.offset,
                .size = score_count * 4,
            });
            return out;
        }

        // Mode 2: Multi-rank EP / head_sharded / sampled / out_draft_logits via segmented AQL graphs.
        if (can_graph) {
            if (!graph_hit) {
                for (0..cap_count) |ri| {
                    try self.device.endGraphCapture(cap_queues[ri]);
                }
                cap_count = 0;

                const step_bytes: usize = 32 * 1024;
                for (0..score_count) |bi| {
                    const emb_out_va = self.markov_embeds_va + @as(u64, bi) * self.mw.markov_rank * 2;
                    const lrow0_va = self.logits_s.va + @as(u64, bi) * v_loc * 4;
                    self.markov_graphs[bi][0] = try aql_graph.AqlGraph.init(self.allocator, self.device, self.scratch.buf.dev_idx, step_bytes);
                    try self.device.beginGraphCapture(self.q, &(self.markov_graphs[bi][0].?));
                    cap_queues[0] = self.q;
                    cap_count = 1;
                    if (self.head_sharded) {
                        for (self.peers, 0..) |*p, idx| {
                            self.markov_graphs[bi][idx + 1] = try aql_graph.AqlGraph.init(self.allocator, self.device, p.dev_idx, step_bytes);
                            try self.device.beginGraphCapture(p.q, &(self.markov_graphs[bi][idx + 1].?));
                            cap_queues[idx + 1] = p.q;
                            cap_count += 1;
                        }
                    }

                    try self.sub(self.mk.markov_bias_step.?, .{ (v_loc + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovStepArgs{
                        .markov_embed_va = self.mw.markov_embed_va,
                        .markov_head_va = self.mw.markov_head_va,
                        .logits_va = lrow0_va,
                        .out_embed_va = emb_out_va,
                        .tok_ids_va = self.next_tok_s.va,
                        .tok_idx = @intCast(bi),
                        .vocab = v_loc,
                        .rank = self.mw.markov_rank,
                        .w_is_bf16 = @intFromBool(self.mw.markov_is_bf16),
                        .out_embed_f16 = 1,
                        .pad0 = v_sz,
                    });
                    if (need_argmax) {
                        if (self.head_sharded) {
                            try self.sub(self.bk.argmax_pair_f32.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                                .logits_va = lrow0_va,
                                .out_vals_va = self.argmax_val_s.va,
                                .out_ids_va = self.next_tok_s.va + @as(u64, bi + 1) * 4,
                                .m_tokens = 1,
                                .vocab = v_loc,
                            });
                        } else {
                            try self.sub(self.bk.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxArgs{
                                .logits_va = lrow0_va,
                                .out_ids_va = self.next_tok_s.va + @as(u64, bi + 1) * 4,
                                .m_tokens = 1,
                                .vocab = v_loc,
                            });
                        }
                    }
                    if (self.head_sharded) {
                        for (self.peers, 0..) |*p, idx| {
                            const pv = peerView(p);
                            const v_off: u64 = @as(u64, idx + 1) * v_loc;
                            const lrow_va = p.logits_s.va + @as(u64, bi) * v_loc * 4;
                            try pv.sub(self.device, pv.mk.markov_bias_step.?, .{ (v_loc + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovStepArgs{
                                .markov_embed_va = pv.mw.markov_embed_va,
                                .markov_head_va = pv.mw.markov_head_va + v_off * pv.mw.markov_rank * 2,
                                .logits_va = lrow_va,
                                .out_embed_va = 0,
                                .tok_ids_va = p.next_tok_s.va,
                                .tok_idx = @intCast(bi),
                                .vocab = v_loc,
                                .rank = pv.mw.markov_rank,
                                .w_is_bf16 = @intFromBool(pv.mw.markov_is_bf16),
                                .out_embed_f16 = 1,
                                .pad0 = v_sz,
                            });
                            if (need_argmax) {
                                try pv.sub(self.device, pv.bk.argmax_pair_f32.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                                    .logits_va = lrow_va,
                                    .out_vals_va = p.argmax_val_s.va,
                                    .out_ids_va = p.next_tok_s.va + @as(u64, bi + 1) * 4,
                                    .m_tokens = 1,
                                    .vocab = v_loc,
                                });
                            }
                        }
                    }

                    for (0..cap_count) |ri| {
                        try self.device.endGraphCapture(cap_queues[ri]);
                    }
                    cap_count = 0;
                }

                self.conf_graph = try aql_graph.AqlGraph.init(self.allocator, self.device, self.scratch.buf.dev_idx, step_bytes);
                try self.device.beginGraphCapture(self.q, &(self.conf_graph.?));
                cap_queues[0] = self.q;
                cap_count = 1;
                try self.sub(self.mk.confidence, .{ score_count, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkConfidenceArgs{
                    .hidden_va = self.hidden_pre_va,
                    .markov_embed_va = self.markov_embeds_va,
                    .proj_w_va = self.mw.confidence_proj_va,
                    .out_conf_va = self.conf_s.va,
                    .block_size = score_count,
                    .hidden = h,
                    .rank = self.mw.markov_rank,
                    .w_dtype = self.mw.confidence_w_dtype,
                });
                try self.device.endGraphCapture(self.q);
                cap_count = 0;
                capturing = false;
            } else {
                self.patchDraftGraphAt(0, m_kv, main_pos, draft_pos);
                if (is_ep) {
                    for (self.peers, 0..) |_, idx| {
                        self.patchDraftGraphAt(idx + 1, peer_kvs[idx].?, main_pos, draft_pos);
                    }
                }
            }

            // Replay Segment 0 (body + LM head) across all n_ranks.
            var body_ptrs: [abi.HIX2_TP_MAX_WORLD]*const aql_graph.AqlGraph = undefined;
            for (0..n_ranks) |ri| body_ptrs[ri] = &(self.draft_graphs[ri].?);
            try aql_graph.validateMultiRankGraphsNonEmpty(body_ptrs[0..n_ranks], self.enforce_zero_eager_decode);
            try self.device.replayGraph(self.q, body_ptrs[0], self.sig);
            if (is_ep) {
                self.device.flushQueue(self.q);
                for (self.peers, 0..) |*p, idx| {
                    try self.device.replayGraph(p.q, body_ptrs[idx + 1], p.sig);
                    self.device.flushQueue(p.q);
                }
            }
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
            if (is_ep) {
                for (self.peers) |*p| try self.device.waitSignal(p.q, p.sig, 60_000_000_000);
                if (self.tp_group) |tp| try tp.checkAbort();
            }

            // Replay only the requested prefix of the segmented Markov graphs.
            var cur_tok = anchor_tok;
            for (0..score_count) |bi| {
                const tok_arr = [_]u32{cur_tok};
                try self.scratch.copyIn(self.device, .{
                    .va = self.next_tok_s.va + @as(u64, bi) * 4,
                    .offset = self.next_tok_s.offset + bi * 4,
                    .size = 4,
                }, std.mem.sliceAsBytes(&tok_arr));
                if (self.head_sharded) {
                    for (self.peers) |*p| {
                        try p.scratch.copyIn(self.device, .{
                            .va = p.next_tok_s.va + @as(u64, bi) * 4,
                            .offset = p.next_tok_s.offset + bi * 4,
                            .size = 4,
                        }, std.mem.sliceAsBytes(&tok_arr));
                    }
                }

                var m_ptrs: [abi.HIX2_TP_MAX_WORLD]*const aql_graph.AqlGraph = undefined;
                for (0..markov_ranks) |ri| m_ptrs[ri] = &(self.markov_graphs[bi][ri].?);
                try aql_graph.validateMultiRankGraphsNonEmpty(m_ptrs[0..markov_ranks], self.enforce_zero_eager_decode);
                try self.device.replayGraph(self.q, m_ptrs[0], self.sig);
                if (self.head_sharded) {
                    self.device.flushQueue(self.q);
                    for (self.peers, 0..) |*p, idx| {
                        try self.device.replayGraph(p.q, m_ptrs[idx + 1], p.sig);
                        self.device.flushQueue(p.q);
                    }
                }
                try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
                if (self.head_sharded) {
                    for (self.peers) |*p| try self.device.waitSignal(p.q, p.sig, 60_000_000_000);
                    if (self.tp_group) |tp| try tp.checkAbort();
                }

                if (need_argmax) {
                    if (self.head_sharded) {
                        var vals: [abi.HIX2_TP_MAX_WORLD]f32 = undefined;
                        var lids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                        var offs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                        try self.scratch.copyOut(self.device, std.mem.asBytes(&vals[0]), .{ .va = self.argmax_val_s.va, .offset = self.argmax_val_s.offset, .size = 4 });
                        try self.scratch.copyOut(self.device, std.mem.asBytes(&lids[0]), .{ .va = self.next_tok_s.va + @as(u64, bi + 1) * 4, .offset = self.next_tok_s.offset + (bi + 1) * 4, .size = 4 });
                        offs[0] = 0;
                        for (self.peers, 0..) |*p, idx| {
                            try p.scratch.copyOut(self.device, std.mem.asBytes(&vals[idx + 1]), .{ .va = p.argmax_val_s.va, .offset = p.argmax_val_s.offset, .size = 4 });
                            try p.scratch.copyOut(self.device, std.mem.asBytes(&lids[idx + 1]), .{ .va = p.next_tok_s.va + @as(u64, bi + 1) * 4, .offset = p.next_tok_s.offset + (bi + 1) * 4, .size = 4 });
                            offs[idx + 1] = @as(u32, @intCast(idx + 1)) * v_loc;
                        }
                        cur_tok = pickGlobalArgmaxPair(vals[0..n_ranks], lids[0..n_ranks], offs[0..n_ranks]);
                    } else {
                        var next_id: u32 = 0;
                        try self.scratch.copyOut(self.device, std.mem.asBytes(&next_id), .{
                            .va = self.next_tok_s.va + @as(u64, bi + 1) * 4,
                            .offset = self.next_tok_s.offset + (bi + 1) * 4,
                            .size = 4,
                        });
                        cur_tok = next_id;
                    }
                } else {
                    const lrow0_va = self.logits_s.va + @as(u64, bi) * v_loc * 4;
                    const lrow0_off = self.logits_s.offset + bi * v_loc * 4;
                    try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(self.logits_row_host[0..v_loc]), .{
                        .va = lrow0_va,
                        .offset = lrow0_off,
                        .size = v_loc * 4,
                    });
                    if (self.head_sharded) {
                        for (self.peers, 0..) |*p, idx| {
                            const off_i = (idx + 1) * v_loc;
                            try p.scratch.copyOut(self.device, std.mem.sliceAsBytes(self.logits_row_host[off_i .. off_i + v_loc]), .{
                                .va = p.logits_s.va + @as(u64, bi) * v_loc * 4,
                                .offset = p.logits_s.offset + bi * v_loc * 4,
                                .size = v_loc * 4,
                            });
                        }
                    }
                    if (out_draft_logits) |dl| {
                        @memcpy(dl[bi * v_sz ..][0..v_sz], self.logits_row_host);
                    }
                    if (greedy) {
                        cur_tok = util.sampling.argmaxRawLogits(self.logits_row_host).idx;
                    } else {
                        const rand_u = util.sampling.nextPrngU01(prng_state, sampling.seed);
                        cur_tok = util.sampling.sampleFromLogits(self.logits_row_host, sampling, 0.0, rand_u);
                    }
                }
                out.tokens[bi] = cur_tok;
            }

            // Replay confidence graph on rank 0.
            const c_ptrs = [_]*const aql_graph.AqlGraph{&(self.conf_graph.?)};
            try aql_graph.validateMultiRankGraphsNonEmpty(&c_ptrs, self.enforce_zero_eager_decode);
            try self.device.replayGraph(self.q, c_ptrs[0], self.sig);
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
            try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(out.confidences[0..score_count]), .{
                .va = self.conf_s.va,
                .offset = self.conf_s.offset,
                .size = score_count * 4,
            });
            return out;
        }

        // Eager fallback (only reachable when enforce_zero_eager_decode == false and markov_bias_step == null or b + 1 > 16).
        if (self.head_sharded) {
            var cur_tok = anchor_tok;
            for (0..score_count) |bi| {
                const emb_out_va = self.markov_embeds_va + @as(u64, bi) * self.mw.markov_rank * 2;
                const lrow0_va = self.logits_s.va + @as(u64, bi) * v_loc * 4;
                const lrow0_off = self.logits_s.offset + bi * v_loc * 4;
                try self.sub(self.mk.markov_bias, .{ (v_loc + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovArgs{
                    .markov_embed_va = self.mw.markov_embed_va,
                    .markov_head_va = self.mw.markov_head_va,
                    .logits_va = lrow0_va,
                    .out_embed_va = emb_out_va,
                    .token_id = cur_tok,
                    .vocab = v_loc,
                    .rank = self.mw.markov_rank,
                    .w_is_bf16 = @intFromBool(self.mw.markov_is_bf16),
                    .out_embed_f16 = 1,
                    .pad0 = 0,
                });
                for (self.peers, 0..) |*p, idx| {
                    const pv = peerView(p);
                    const v_off: u64 = @as(u64, idx + 1) * v_loc;
                    const lrow_va = p.logits_s.va + @as(u64, bi) * v_loc * 4;
                    try pv.sub(self.device, pv.mk.markov_bias, .{ (v_loc + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovArgs{
                        .markov_embed_va = pv.mw.markov_embed_va,
                        .markov_head_va = pv.mw.markov_head_va + v_off * pv.mw.markov_rank * 2,
                        .logits_va = lrow_va,
                        .out_embed_va = 0,
                        .token_id = cur_tok,
                        .vocab = v_loc,
                        .rank = pv.mw.markov_rank,
                        .w_is_bf16 = @intFromBool(pv.mw.markov_is_bf16),
                        .out_embed_f16 = 1,
                        .pad0 = 0,
                    });
                }

                if (need_argmax) {
                    try self.sub(self.bk.argmax_pair_f32.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                        .logits_va = lrow0_va,
                        .out_vals_va = self.argmax_val_s.va,
                        .out_ids_va = self.next_tok_s.va,
                        .m_tokens = 1,
                        .vocab = v_loc,
                    });
                    try self.device.submitBarrier(self.q, &.{}, self.sig);
                    for (self.peers) |*p| {
                        const pv = peerView(p);
                        try pv.sub(self.device, pv.bk.argmax_pair_f32.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                            .logits_va = p.logits_s.va + @as(u64, bi) * v_loc * 4,
                            .out_vals_va = p.argmax_val_s.va,
                            .out_ids_va = p.next_tok_s.va,
                            .m_tokens = 1,
                            .vocab = v_loc,
                        });
                        try self.device.submitBarrier(p.q, &.{}, p.sig);
                    }
                    try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
                    for (self.peers) |*p| try self.device.waitSignal(p.q, p.sig, 60_000_000_000);

                    var vals: [abi.HIX2_TP_MAX_WORLD]f32 = undefined;
                    var lids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                    var offs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                    try self.scratch.copyOut(self.device, std.mem.asBytes(&vals[0]), .{ .va = self.argmax_val_s.va, .offset = self.argmax_val_s.offset, .size = 4 });
                    try self.scratch.copyOut(self.device, std.mem.asBytes(&lids[0]), .{ .va = self.next_tok_s.va, .offset = self.next_tok_s.offset, .size = 4 });
                    offs[0] = 0;
                    for (self.peers, 0..) |*p, idx| {
                        try p.scratch.copyOut(self.device, std.mem.asBytes(&vals[idx + 1]), .{ .va = p.argmax_val_s.va, .offset = p.argmax_val_s.offset, .size = 4 });
                        try p.scratch.copyOut(self.device, std.mem.asBytes(&lids[idx + 1]), .{ .va = p.next_tok_s.va, .offset = p.next_tok_s.offset, .size = 4 });
                        offs[idx + 1] = @as(u32, @intCast(idx + 1)) * v_loc;
                    }
                    cur_tok = pickGlobalArgmaxPair(vals[0..n_ranks], lids[0..n_ranks], offs[0..n_ranks]);
                } else {
                    try self.device.submitBarrier(self.q, &.{}, self.sig);
                    for (self.peers) |*p| try self.device.submitBarrier(p.q, &.{}, p.sig);
                    try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
                    for (self.peers) |*p| try self.device.waitSignal(p.q, p.sig, 60_000_000_000);

                    try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(self.logits_row_host[0..v_loc]), .{
                        .va = lrow0_va,
                        .offset = lrow0_off,
                        .size = v_loc * 4,
                    });
                    for (self.peers, 0..) |*p, idx| {
                        const off_i = (idx + 1) * v_loc;
                        try p.scratch.copyOut(self.device, std.mem.sliceAsBytes(self.logits_row_host[off_i .. off_i + v_loc]), .{
                            .va = p.logits_s.va + @as(u64, bi) * v_loc * 4,
                            .offset = p.logits_s.offset + bi * v_loc * 4,
                            .size = v_loc * 4,
                        });
                    }
                    if (out_draft_logits) |dl| {
                        @memcpy(dl[bi * v_sz ..][0..v_sz], self.logits_row_host);
                    }
                    if (greedy) {
                        cur_tok = util.sampling.argmaxRawLogits(self.logits_row_host).idx;
                    } else {
                        const rand_u = util.sampling.nextPrngU01(prng_state, sampling.seed);
                        cur_tok = util.sampling.sampleFromLogits(self.logits_row_host, sampling, 0.0, rand_u);
                    }
                }
                out.tokens[bi] = cur_tok;
            }

            try self.sub(self.mk.confidence, .{ score_count, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkConfidenceArgs{
                .hidden_va = self.hidden_pre_va,
                .markov_embed_va = self.markov_embeds_va,
                .proj_w_va = self.mw.confidence_proj_va,
                .out_conf_va = self.conf_s.va,
                .block_size = score_count,
                .hidden = h,
                .rank = self.mw.markov_rank,
                .w_dtype = self.mw.confidence_w_dtype,
            });
            try self.device.submitBarrier(self.q, &.{}, self.sig);
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
            try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(out.confidences[0..score_count]), .{
                .va = self.conf_s.va,
                .offset = self.conf_s.offset,
                .size = score_count * 4,
            });
            return out;
        }

        var cur_tok = anchor_tok;
        for (0..score_count) |bi| {
            const lrow_va = self.logits_s.va + @as(u64, bi) * v_sz * 4;
            const lrow_off = self.logits_s.offset + bi * v_sz * 4;
            const emb_out_va = self.markov_embeds_va + @as(u64, bi) * self.mw.markov_rank * 2;
            try self.sub(self.mk.markov_bias, .{ (v_sz + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41DsparkMarkovArgs{
                .markov_embed_va = self.mw.markov_embed_va,
                .markov_head_va = self.mw.markov_head_va,
                .logits_va = lrow_va,
                .out_embed_va = emb_out_va,
                .token_id = cur_tok,
                .vocab = v_sz,
                .rank = self.mw.markov_rank,
                .w_is_bf16 = @intFromBool(self.mw.markov_is_bf16),
                .out_embed_f16 = 1,
                .pad0 = 0,
            });
            if (greedy and out_draft_logits == null) {
                try self.sub(self.bk.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxArgs{
                    .logits_va = lrow_va,
                    .out_ids_va = self.next_tok_s.va,
                    .m_tokens = 1,
                    .vocab = v_sz,
                });
                try self.device.submitBarrier(self.q, &.{}, self.sig);
                try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
                var next_id: u32 = 0;
                try self.scratch.copyOut(self.device, std.mem.asBytes(&next_id), .{
                    .va = self.next_tok_s.va,
                    .offset = self.next_tok_s.offset,
                    .size = 4,
                });
                cur_tok = next_id;
            } else {
                try self.device.submitBarrier(self.q, &.{}, self.sig);
                try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
                try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(self.logits_row_host), .{
                    .va = lrow_va,
                    .offset = lrow_off,
                    .size = v_sz * 4,
                });
                if (out_draft_logits) |dl| {
                    @memcpy(dl[bi * v_sz ..][0..v_sz], self.logits_row_host);
                }
                if (greedy) {
                    cur_tok = util.sampling.argmaxRawLogits(self.logits_row_host).idx;
                } else {
                    const rand_u = util.sampling.nextPrngU01(prng_state, sampling.seed);
                    cur_tok = util.sampling.sampleFromLogits(self.logits_row_host, sampling, 0.0, rand_u);
                }
            }
            out.tokens[bi] = cur_tok;
        }

        try self.sub(self.mk.confidence, .{ score_count, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkConfidenceArgs{
            .hidden_va = self.hidden_pre_va,
            .markov_embed_va = self.markov_embeds_va,
            .proj_w_va = self.mw.confidence_proj_va,
            .out_conf_va = self.conf_s.va,
            .block_size = score_count,
            .hidden = h,
            .rank = self.mw.markov_rank,
            .w_dtype = self.mw.confidence_w_dtype,
        });
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(out.confidences[0..score_count]), .{
            .va = self.conf_s.va,
            .offset = self.conf_s.offset,
            .size = score_count * 4,
        });
        return out;
    }
};

// ---------------------------------------------------------------------------
// CPU f64 Reference Oracle for DSpark Ops
// ---------------------------------------------------------------------------

pub fn dsparkConcatTapsF64(res: []const f64, hc_mult: usize, hidden: usize, out_tap: []f64) void {
    const inv = 1.0 / @as(f64, @floatFromInt(hc_mult));
    for (0..hidden) |d| {
        var sum: f64 = 0.0;
        for (0..hc_mult) |c| sum += res[c * hidden + d];
        out_tap[d] = sum * inv;
    }
}

pub fn dsparkMarkovLogitBiasF64(
    markov_embed: []const f64, // [V, R]
    markov_head: []const f64, // [V, R]
    token_id: usize,
    vocab: usize,
    rank: usize,
    logits_io: []f64,
    out_embed: []f64,
) void {
    const emb = markov_embed[token_id * rank ..][0..rank];
    @memcpy(out_embed, emb);
    for (0..vocab) |v| {
        var acc: f64 = 0.0;
        const wr = markov_head[v * rank ..][0..rank];
        for (0..rank) |r| acc += emb[r] * wr[r];
        logits_io[v] += acc;
    }
}

pub fn pickGlobalArgmaxPair(vals: []const f32, local_ids: []const u32, vocab_offs: []const u32) u32 {
    return mtp_core.pickGlobalArgmaxPair(vals, local_ids, vocab_offs);
}

pub fn mtpInterDim(mc: *const model_config.ModelConfig) u32 {
    return if (mc.mtp_intermediate_size > 0) mc.mtp_intermediate_size else mc.intermediate_size;
}

pub fn validateDsparkTargets(mc: *const model_config.ModelConfig) !u32 {
    if (mc.dspark_target_layer_ids_len == 0) return error.MissingDsparkTargetLayers;
    for (mc.dspark_target_layer_ids[0..mc.dspark_target_layer_ids_len]) |lid| {
        if (lid >= mc.num_hidden_layers) return error.InvalidDsparkTargetLayer;
    }
    return @intCast(mc.dspark_target_layer_ids_len);
}

test "deepseek41 validateDsparkTargets rejects empty or out-of-range tap target layers" {
    var mc = model_config.ModelConfig{};
    mc.num_hidden_layers = 40;
    mc.dspark_target_layer_ids_len = 0;
    try std.testing.expectError(error.MissingDsparkTargetLayers, validateDsparkTargets(&mc));

    mc.dspark_target_layer_ids_len = 1;
    mc.dspark_target_layer_ids[0] = 40;
    try std.testing.expectError(error.InvalidDsparkTargetLayer, validateDsparkTargets(&mc));

    mc.dspark_target_layer_ids_len = 3;
    mc.dspark_target_layer_ids[0] = 37;
    mc.dspark_target_layer_ids[1] = 38;
    mc.dspark_target_layer_ids[2] = 39;
    try std.testing.expectEqual(@as(u32, 3), try validateDsparkTargets(&mc));
}

test "deepseek41 DSpark companion requires matching target geometry and tap order" {
    var target = ds41_cfg.defaultModelConfig();
    target.num_hidden_layers = 40;
    target.dspark_target_layer_ids[0..3].* = .{ 37, 38, 39 };
    target.dspark_target_layer_ids_len = 3;
    var draft = target;
    draft.quant_format = .mxfp4_mxfp8;
    try validateCompanionConfig(&target, &draft);
    draft.dspark_target_layer_ids[1] = 36;
    try std.testing.expectError(error.IncompatibleDsparkCompanion, validateCompanionConfig(&target, &draft));
    draft = target;
    draft.vocab_size += 1;
    try std.testing.expectError(error.IncompatibleDsparkCompanion, validateCompanionConfig(&target, &draft));
    draft = target;
    draft.rope_theta *= 2.0;
    try std.testing.expectError(error.IncompatibleDsparkCompanion, validateCompanionConfig(&target, &draft));
    draft = target;
    draft.rms_norm_eps *= 10.0;
    try std.testing.expectError(error.IncompatibleDsparkCompanion, validateCompanionConfig(&target, &draft));
}

test "deepseek41 planMtpEpSharding splits divisible expert counts and falls back cleanly" {
    const p8_0 = planMtpEpSharding(128, 8, 0);
    try std.testing.expect(p8_0.is_ep);
    try std.testing.expectEqual(@as(u32, 8), p8_0.ep_world);
    try std.testing.expectEqual(@as(u32, 0), p8_0.ep_rank);
    try std.testing.expectEqual(@as(u32, 16), p8_0.n_experts_local);

    const p8_7 = planMtpEpSharding(128, 8, 7);
    try std.testing.expect(p8_7.is_ep);
    try std.testing.expectEqual(@as(u32, 7), p8_7.ep_rank);
    try std.testing.expectEqual(@as(u32, 16), p8_7.n_experts_local);

    const p_indiv = planMtpEpSharding(12, 8, 3);
    try std.testing.expect(!p_indiv.is_ep);
    try std.testing.expectEqual(@as(u32, 1), p_indiv.ep_world);
    try std.testing.expectEqual(@as(u32, 0), p_indiv.ep_rank);
    try std.testing.expectEqual(@as(u32, 12), p_indiv.n_experts_local);

    const p1 = planMtpEpSharding(128, 1, 0);
    try std.testing.expect(!p1.is_ep);
    try std.testing.expectEqual(@as(u32, 128), p1.n_experts_local);
    try std.testing.expect(canUseMtpWithHeadPlan(128, 8, true));
    try std.testing.expect(!canUseMtpWithHeadPlan(12, 8, true));
    try std.testing.expect(canUseMtpWithHeadPlan(12, 8, false));
    try std.testing.expect(canUseMtpWithHeadPlan(12, 1, true));
}

test "deepseek41 TP=8 sharded lm_head pickGlobalArgmaxPair and tie-breaking" {
    const v_loc: u32 = 16160; // 129280 / 8
    var vals = [_]f32{ 1.5, 3.25, 3.25, 2.0, -4.0, 3.25, 0.0, 3.0 };
    var lids = [_]u32{ 10, 42, 7, 100, 0, 5, 99, 1 };
    var offs: [8]u32 = undefined;
    for (0..8) |r| offs[r] = @as(u32, @intCast(r)) * v_loc;
    // Tie across ranks 1, 2, 5 at 3.25 -> lowest global id wins (rank 1).
    try std.testing.expectEqual(v_loc + 42, pickGlobalArgmaxPair(&vals, &lids, &offs));
    vals[7] = 9.5;
    try std.testing.expectEqual(7 * v_loc + 1, pickGlobalArgmaxPair(&vals, &lids, &offs));
}

test "deepseek41 MtpWeights.hasMtpInDir checks safely without opening shards" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    {
        var f = try tmp.dir.createFile(io, "model.safetensors.index.json", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "{\"weight_map\":{\"embed.weight\":\"a.safetensors\",\"mtp.0.attn.wq_a.weight\":\"mtp-1.safetensors\"}}");
    }
    const path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(path);
    var dir = try SafetensorsDir.open(allocator, path);
    defer dir.deinit();
    try std.testing.expect(MtpWeights.hasMtpInDir(&dir));

    var mc = model_config.defaultsForArch(.deepseek41);
    mc.intermediate_size = 2304;
    try std.testing.expectEqual(@as(u32, 2304), mtpInterDim(&mc));
    mc.mtp_intermediate_size = 1024;
    try std.testing.expectEqual(@as(u32, 1024), mtpInterDim(&mc));
}

test "deepseek41 MtpWeights.detectStageExpertsIsMxfp4 distinguishes pure mxfp8, mxfp4, and mixed" {
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const Case = struct {
        dtype_str: []const u8,
        w_cols: u32,
        qfmt: model_config.QuantFormat,
        want_mxfp4: bool,
    };
    const cases = [_]Case{
        .{ .dtype_str = "F8_E4M3", .w_cols = 64, .qfmt = .mxfp8, .want_mxfp4 = false },
        .{ .dtype_str = "U8", .w_cols = 64, .qfmt = .mxfp8, .want_mxfp4 = false },
        .{ .dtype_str = "I8", .w_cols = 32, .qfmt = .mxfp4, .want_mxfp4 = true },
        .{ .dtype_str = "U8", .w_cols = 32, .qfmt = .mxfp4, .want_mxfp4 = true },
        .{ .dtype_str = "U8", .w_cols = 64, .qfmt = .mxfp4_mxfp8, .want_mxfp4 = false },
        .{ .dtype_str = "U8", .w_cols = 32, .qfmt = .mxfp4_mxfp8, .want_mxfp4 = true },
    };

    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const hdr = try std.fmt.allocPrint(
            allocator,
            "{{\"mtp.0.ffn.experts.0.w1.weight\":{{\"dtype\":\"{s}\",\"shape\":[32,{d}],\"data_offsets\":[0,{d}]}},\"mtp.0.ffn.experts.0.w1.scale\":{{\"dtype\":\"U8\",\"shape\":[32,2],\"data_offsets\":[{d},{d}]}}}}",
            .{ c.dtype_str, c.w_cols, 32 * c.w_cols, 32 * c.w_cols, 32 * c.w_cols + 64 },
        );
        defer allocator.free(hdr);
        const total = 8 + hdr.len + 32 * c.w_cols + 64;
        const buf = try allocator.alloc(u8, total);
        defer allocator.free(buf);
        @memset(buf, 0);
        std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
        @memcpy(buf[8 .. 8 + hdr.len], hdr);
        {
            var f = try tmp.dir.createFile(io, "model.safetensors", .{});
            defer f.close(io);
            try f.writeStreamingAll(io, buf);
        }
        const path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(path);
        var dir = try SafetensorsDir.open(allocator, path);
        defer dir.deinit();
        try std.testing.expectEqual(c.want_mxfp4, try MtpWeights.detectStageExpertsIsMxfp4(&dir, 0, c.qfmt));
    }
}

test "deepseek41 MtpKernels.load forwards non-zero dev_idx to loadHsaco for all modules" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    {
        var f1 = try tmp.dir.createFile(io, "mxfp_gemm.hsaco", .{});
        defer f1.close(io);
        try f1.writeStreamingAll(io, "ELF0");
    }
    {
        var f2 = try tmp.dir.createFile(io, "dsv41_engram_mtp.hsaco", .{});
        defer f2.close(io);
        try f2.writeStreamingAll(io, "ELF1");
    }
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    const MockState = struct {
        devs: [2]u32 = .{ 999, 999 },
        n_loads: usize = 0,
        fn deinit(_: *anyopaque) void {}
        fn initDevs(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn importDma(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn peer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.InvalidGpu;
        }
        fn loadHsaco(ctx: *anyopaque, dev: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            const mock_st: *@This() = @ptrCast(@alignCast(ctx));
            if (mock_st.n_loads < mock_st.devs.len) mock_st.devs[mock_st.n_loads] = dev;
            mock_st.n_loads += 1;
            return .{ .dev_idx = dev, .idx = mock_st.n_loads - 1 };
        }
        fn getKernel(_: *anyopaque, mod: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return .{ .module_idx = mod.idx, .symbol_ptr = 1, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null, .vgpr_count = 16 };
        }
        fn createQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn destroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn barrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSig(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSig(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn copyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn copyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn freeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simd(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfx(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn info(_: *anyopaque, dev: u32) hal.GpuInfo {
            return .{ .dev_idx = dev, .gpu_id = 0, .drm_render_minor = 128, .simd_count = 144, .gfx_target = 1030 };
        }
        fn beginG(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endG(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayG(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };
    var mock_st: MockState = .{};
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockState.deinit,
        .initDevices = MockState.initDevs,
        .allocMem = MockState.allocMem,
        .importDmabuf = MockState.importDma,
        .freeMem = MockState.freeMem,
        .enablePeerAccess = MockState.peer,
        .loadHsaco = MockState.loadHsaco,
        .getKernel = MockState.getKernel,
        .createQueue = MockState.createQ,
        .destroyQueue = MockState.destroyQ,
        .submitKernel = MockState.submit,
        .submitKernelEx = MockState.submitEx,
        .flushQueue = MockState.flushQ,
        .submitBarrier = MockState.barrier,
        .waitSignal = MockState.waitSig,
        .pollSignal = MockState.pollSig,
        .submitCopyAsync = MockState.copyAsync,
        .submitCopyBatchAsync = MockState.copyBatchAsync,
        .copyH2D = MockState.copyH2D,
        .copyD2H = MockState.copyD2H,
        .allocSignal = MockState.allocSig,
        .freeSignal = MockState.freeSig,
        .simdCount = MockState.simd,
        .gfxTarget = MockState.gfx,
        .gpuInfo = MockState.info,
        .beginGraphCapture = MockState.beginG,
        .endGraphCapture = MockState.endG,
        .replayGraph = MockState.replayG,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &mock_st, .vtable = &vt };
    const mk = try MtpKernels.load(allocator, io, dev, 5, dir_path);
    try std.testing.expectEqual(@as(usize, 2), mock_st.n_loads);
    try std.testing.expectEqual(@as(u32, 5), mock_st.devs[0]);
    try std.testing.expectEqual(@as(u32, 5), mock_st.devs[1]);
    try std.testing.expectEqual(@as(usize, 0), mk.mxfp8_gemv.module_idx);
    try std.testing.expectEqual(@as(usize, 1), mk.concat_taps.module_idx);
}

test "deepseek41 TP=8 EP draftBlockEx captures and replays all 8 AQL graphs (greedy and sampled, head_sharded)" {
    try draftMockCase(false);
}

test "deepseek41 FITQ2 batched DSpark captures, retargets and switches widths" {
    try draftMockCase(true);
}

fn draftMockCase(comptime batch_case: bool) !void {
    const allocator = std.testing.allocator;
    const MockEp = struct {
        allocs: std.ArrayList([]align(256) u8) = .empty,
        capturing: [8]?*hal.AqlGraph = @splat(null),
        eager_submits: usize = 0,
        cursor: [8]u32 = @splat(0),
        captured_submits: usize = 0,
        begin_count: usize = 0,
        end_count: usize = 0,
        replay_count: usize = 0,
        replays_by_dev: [8]usize = @splat(0),
        sig_id: u64 = 1,

        fn deinit(ctx: *anyopaque) void {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            for (mst.allocs.items) |buf| allocator.free(buf);
            mst.allocs.deinit(allocator);
        }
        fn initDevs(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(ctx: *anyopaque, dev: u32, size: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            const buf = allocator.alignedAlloc(u8, .fromByteUnits(256), @max(size, 256)) catch return error.OutOfMemory;
            @memset(buf, 0);
            mst.allocs.append(allocator, buf) catch {
                allocator.free(buf);
                return error.OutOfMemory;
            };
            return .{ .va = @intFromPtr(buf.ptr), .size = size, .dev_idx = dev, .kind = .host_pinned, .handle = 0, .host_ptr = buf.ptr };
        }
        fn importDma(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn peer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return 0;
        }
        fn loadHsaco(_: *anyopaque, dev: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return .{ .dev_idx = dev, .idx = 0 };
        }
        fn getKernel(_: *anyopaque, mod: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return .{ .module_idx = mod.idx, .symbol_ptr = 1, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null, .vgpr_count = 16 };
        }
        fn createQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn destroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            return error.InvalidGpu;
        }
        fn submitEx(ctx: *anyopaque, q: hal.QueueHandle, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, lds: u32, args: []const u8, _: ?*hal.Signal, opts: hal.DispatchOpts) hal.Error!void {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            if (mst.capturing[q.dev_idx]) |g| {
                mst.captured_submits += 1;
                g.uses_fallback_replay = true;
                if (batch_case) g.last_ka_off = mst.cursor[q.dev_idx];
                g.fallback_ops.append(g.allocator, .{ .kernel = .{
                    .k = kd,
                    .grid = grid,
                    .block = block,
                    .lds_bytes = lds,
                    .ka_off = g.last_ka_off,
                    .ka_len = @intCast(args.len),
                    .opts = opts,
                } }) catch return error.OutOfMemory;
                const off = g.last_ka_off;
                if (g.kernarg_buf.host_ptr) |hp| {
                    if (off + args.len <= g.kernarg_buf.size) {
                        @memcpy(hp[off .. off + args.len], args);
                        const advance: u32 = @intCast(std.mem.alignForward(usize, @max(args.len, 16), 16));
                        if (batch_case) mst.cursor[q.dev_idx] += advance else g.last_ka_off += advance;
                    }
                }
            } else {
                mst.eager_submits += 1;
            }
        }
        fn flushQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn barrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSig(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSig(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn copyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn copyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, dst: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            if (dst.host_ptr) |hp| @memcpy(hp[off .. off + src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, src: hal.GpuBuf, off: usize) hal.Error!void {
            if (src.host_ptr) |hp| @memcpy(dst, hp[off .. off + dst.len]);
        }
        fn allocSig(ctx: *anyopaque, _: u32) hal.Error!hal.Signal {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            const id = mst.sig_id;
            mst.sig_id += 1;
            return .{ .handle_va = id, .host_ptr = null };
        }
        fn freeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simd(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfx(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn info(_: *anyopaque, dev: u32) hal.GpuInfo {
            return .{ .dev_idx = dev, .gpu_id = 0, .drm_render_minor = 128, .simd_count = 144, .gfx_target = 1030 };
        }
        fn beginG(ctx: *anyopaque, q: hal.QueueHandle, g: *hal.AqlGraph) hal.Error!void {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            mst.capturing[q.dev_idx] = g;
            mst.begin_count += 1;
            g.last_ka_off = 0;
        }
        fn endG(ctx: *anyopaque, q: hal.QueueHandle) hal.Error!void {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            mst.capturing[q.dev_idx] = null;
            mst.end_count += 1;
        }
        fn replayG(ctx: *anyopaque, q: hal.QueueHandle, g: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            if (g.fallback_ops.items.len == 0) return error.EagerDecodeForbidden;
            mst.replay_count += 1;
            mst.replays_by_dev[q.dev_idx] += 1;
        }
        fn isCap(ctx: *anyopaque, q: hal.QueueHandle) bool {
            const mst: *@This() = @ptrCast(@alignCast(ctx));
            return mst.capturing[q.dev_idx] != null;
        }
    };

    var mst: MockEp = .{};
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockEp.deinit,
        .initDevices = MockEp.initDevs,
        .allocMem = MockEp.allocMem,
        .importDmabuf = MockEp.importDma,
        .freeMem = MockEp.freeMem,
        .enablePeerAccess = MockEp.peer,
        .loadHsaco = MockEp.loadHsaco,
        .getKernel = MockEp.getKernel,
        .createQueue = MockEp.createQ,
        .destroyQueue = MockEp.destroyQ,
        .submitKernel = MockEp.submit,
        .submitKernelEx = MockEp.submitEx,
        .flushQueue = MockEp.flushQ,
        .submitBarrier = MockEp.barrier,
        .waitSignal = MockEp.waitSig,
        .pollSignal = MockEp.pollSig,
        .submitCopyAsync = MockEp.copyAsync,
        .submitCopyBatchAsync = MockEp.copyBatchAsync,
        .copyH2D = MockEp.copyH2D,
        .copyD2H = MockEp.copyD2H,
        .allocSignal = MockEp.allocSig,
        .freeSignal = MockEp.freeSig,
        .simdCount = MockEp.simd,
        .gfxTarget = MockEp.gfx,
        .gpuInfo = MockEp.info,
        .beginGraphCapture = MockEp.beginG,
        .endGraphCapture = MockEp.endG,
        .replayGraph = MockEp.replayG,
        .isCapturingQueue = MockEp.isCap,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &mst, .vtable = &vt };
    defer dev.deinit();

    var mc = ds41_cfg.defaultModelConfig();
    mc.hidden_size = 64;
    mc.vocab_size = 128;
    mc.num_attention_heads = 4;
    mc.head_dim = 16;
    mc.q_lora_rank = 16;
    mc.o_lora_rank = 16;
    mc.o_groups = 1;
    mc.hc_count = 4;
    mc.n_routed_experts = 16;
    mc.num_experts_per_tok = 2;

    const fake_kd: hal.KernelDesc = .{ .module_idx = 0, .symbol_ptr = 1, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null, .vgpr_count = 16 };
    const mk: MtpKernels = .{
        .mxfp8_gemv = fake_kd,
        .mxfp8_gemv_fast = null,
        .mxfp8_gemv_fast_w1 = null,
        .mxfp8_gemv_m8 = null,
        .mxfp8_gemv_m8_w1 = null,
        .mxfp8_gemm = fake_kd,
        .mxfp8_gemm_64 = null,
        .mxfp4_gemv = fake_kd,
        .mxfp4_gemv_m8 = null,
        .mxfp4_gemm = fake_kd,
        .mxfp4_gemm_64 = null,
        .mxfp4_moe_gemv = fake_kd,
        .mxfp4_moe_gemm = fake_kd,
        .mxfp8_moe_gemv = fake_kd,
        .mxfp8_moe_gemm = fake_kd,
        .mxfp8_wo_a_gemv = null,
        .mxfp8_wo_a_gemm = null,
        .concat_taps = fake_kd,
        .kv_commit = fake_kd,
        .sparse_attn = fake_kd,
        .sparse_attn_mqa = null,
        .markov_bias = fake_kd,
        .markov_bias_step = fake_kd,
        .confidence = fake_kd,
        .mxfp_moe_sort = fake_kd,
        .safe_scale_f32_to_f16 = fake_kd,
    };
    const bk: BaseDs41Kernels = .{
        .embed_gather = fake_kd,
        .rmsnorm = fake_kd,
        .mhc_gates_p1 = fake_kd,
        .mhc_gates_p2 = fake_kd,
        .mhc_pre_mix = fake_kd,
        .mhc_combine = fake_kd,
        .mhc_collapse = fake_kd,
        .rope_partial = fake_kd,
        .strided_copy_2d = fake_kd,
        .copy_rows = fake_kd,
        .router_p1 = fake_kd,
        .router_p2 = fake_kd,
        .clamped_swiglu = fake_kd,
        .moe_accum = fake_kd,
        .dense_bf16_gemv = fake_kd,
        .argmax_f32 = fake_kd,
        .argmax_pair_f32 = fake_kd,
        .ep_filter_routes = fake_kd,
    };

    const zero_mat: Mxfp8MatrixGpu = .{ .q_va = 0, .sc_va = 0, .n_rows = 16, .k_cols = 64, .group_size = 32 };
    var stages: [1]MtpStageWeights = .{.{
        .arena = undefined,
        .hc_attn = .{ .fn_va = 0, .base_va = 0, .scale_va = 0 },
        .hc_ffn = .{ .fn_va = 0, .base_va = 0, .scale_va = 0 },
        .attn_norm_va = 0,
        .attn_norm_is_bf16 = false,
        .wq_a = zero_mat,
        .q_norm_va = 0,
        .q_norm_is_bf16 = false,
        .wq_b = zero_mat,
        .wkv = zero_mat,
        .kv_norm_va = 0,
        .kv_norm_is_bf16 = false,
        .wo_a_q_va = 0,
        .wo_a_sc_va = 0,
        .wo_a_q_stride = 0,
        .wo_a_sc_stride = 0,
        .wo_a_group_n = 16,
        .wo_a_group_k = 64,
        .wo_a_scale_2d32 = false,
        .wo_a_is_mxfp4 = false,
        .wo_b = zero_mat,
        .attn_sink_va = 0,
        .ffn_norm_va = 0,
        .ffn_norm_is_bf16 = false,
        .shared_w1 = zero_mat,
        .shared_w3 = zero_mat,
        .shared_w2 = zero_mat,
        .gate_w_va = 0,
        .gate_w_is_bf16 = false,
        .gate_bias_va = 0,
        .experts_w1_q_va = 0,
        .experts_w1_sc_va = 0,
        .experts_w3_q_va = 0,
        .experts_w3_sc_va = 0,
        .experts_w2_q_va = 0,
        .experts_w2_sc_va = 0,
        .w13_weight_stride = 0,
        .w13_scales_stride = 0,
        .w2_weight_stride = 0,
        .w2_scales_stride = 0,
        .experts_is_mxfp4 = false,
    }};

    var mw_ranks: [8]MtpWeights = undefined;
    var sigs: [8]hal.Signal = undefined;
    var queues: [8]hal.QueueHandle = undefined;
    var kvs: [8]MtpKvState = undefined;
    var peer_kvs: [7]?*MtpKvState = undefined;
    var peer_embed_vas: [7]u64 = undefined;
    var peer_head_vas: [7]u64 = undefined;
    for (0..8) |ri| {
        mw_ranks[ri] = .{
            .allocator = allocator,
            .device = dev,
            .globals_arena = undefined,
            .stages = &stages,
            .block_size = 3,
            .n_taps = 1,
            .markov_rank = 16,
            .noise_token_id = 1,
            .n_experts = 16,
            .n_experts_local = 2,
            .ep_world = 8,
            .ep_rank = @intCast(ri),
            .top_k = 2,
            .main_proj = zero_mat,
            .main_norm_va = 0,
            .main_norm_is_bf16 = false,
            .norm_va = 0,
            .norm_is_bf16 = false,
            .markov_embed_va = 0,
            .markov_head_va = 0,
            .markov_is_bf16 = false,
            .confidence_proj_va = 0,
            .confidence_w_dtype = 0,
            .total_vram_bytes = 0,
        };
        sigs[ri] = try dev.allocSignal(@intCast(ri));
        queues[ri] = .{ .dev_idx = @intCast(ri), .idx = ri + 1 };
        kvs[ri] = .{
            .arena = try VramArena.init(dev, @intCast(ri), 4096, .host_pinned),
            .window_vas = @splat(0x1000 + @as(u64, ri) * 0x100),
            .last_main_hidden_va = 0x2000 + @as(u64, ri) * 0x100,
            .backup_win_va = 0,
            .window_cap = 16,
            .head_dim = 16,
            .taps_elems = 64,
            .next_main_pos = 4,
            .has_seeded = true,
        };
        if (ri > 0) {
            peer_kvs[ri - 1] = &kvs[ri];
            peer_embed_vas[ri - 1] = 0x3000 + @as(u64, ri) * 0x100;
            peer_head_vas[ri - 1] = 0x4000 + @as(u64, ri) * 0x100;
        }
    }
    defer for (0..8) |ri| kvs[ri].deinit(dev);

    var tp_g: tp_group_mod.TpGroup = undefined;
    tp_g.device = dev;
    tp_g.world = 8;
    tp_g.max_bytes = 1024 * 1024;
    tp_g.prio_queue_handoff = false;
    tp_g.host_mailbox = false;
    tp_g.use_ti8 = false;
    tp_g.has_asymmetric_shards = false;
    tp_g.piecewise_mode = .off;
    tp_g.coded_mode = .off;
    tp_g.hier_mode = .off;
    tp_g.hier_prefill_mode = .auto;
    tp_g.hier_group_size = 0;
    tp_g.handoff_seq = 0;
    tp_g.shard_weights = @splat(1);
    tp_g.state_vas = @splat(0);
    tp_g.ar_f16 = @splat(fake_kd);
    tp_g.ar_ti8_f16 = @splat(fake_kd);
    tp_g.ar_f32 = @splat(fake_kd);
    tp_g.ar_pipe_f16 = @splat(fake_kd);
    tp_g.ar_pipe_f32 = @splat(fake_kd);
    tp_g.ar_pipe_bf16 = @splat(fake_kd);
    tp_g.ar_coded_u4_f16 = @splat(fake_kd);
    tp_g.ar_coded_u4_bf16 = @splat(fake_kd);
    tp_g.ar_hier_f16 = @splat(null);
    tp_g.argmax_f32 = @splat(fake_kd);
    tp_g.queues = queues;
    tp_g.sigs = sigs;
    for (0..8) |ri| {
        tp_g.report_bufs[ri] = try dev.allocMem(@intCast(ri), 64, .host_pinned);
    }

    var peers: [7]MtpPeerRank = undefined;
    for (0..7) |i| {
        const ri = i + 1;
        var p_scr = try VramArena.init(dev, @intCast(ri), 65536, .host_pinned);
        peers[i] = .{
            .dev_idx = @intCast(ri),
            .q = queues[ri],
            .sig = &sigs[ri],
            .mw = &mw_ranks[ri],
            .mk = mk,
            .bk = bk,
            .ids_s = try p_scr.alloc(256, 256),
            .taps_f16_va = 0,
            .main_x_va = 0,
            .res_va = 0,
            .gates_va = 0,
            .prev_gates_va = 0,
            .mhc_part_va = 0,
            .layer_in_va = 0,
            .norm_out_va = 0,
            .qr_va = 0,
            .q_va = 0,
            .kv_va = 0,
            .draft_kv_va = 0,
            .o_va = 0,
            .wo_a_in_va = 0,
            .wo_a_out_va = 0,
            .grouped_va = 0,
            .delta_va = 0,
            .router_sc_va = 0,
            .router_ch_va = 0,
            .eids_va = 0,
            .eweights_va = 0,
            .filt_eids_va = 0,
            .filt_wts_va = 0,
            .sorted_ids_va = 0,
            .expert_ids_va = 0,
            .num_pad_va = 0,
            .gate_buf_va = 0,
            .up_buf_va = 0,
            .routed_out_va = 0,
            .shared_out_va = 0,
            .logits_s = try p_scr.alloc(3 * 16 * 4, 256),
            .argmax_val_s = try p_scr.alloc(64, 64),
            .next_tok_s = try p_scr.alloc(if (batch_case) 128 else 64, 64),
            .scratch = p_scr,
        };
    }

    var r0_scr = try VramArena.init(dev, 0, 65536, .host_pinned);
    const logits_host = try allocator.alloc(f32, mc.vocab_size);
    var rt: MtpRuntime = .{
        .allocator = allocator,
        .device = dev,
        .q = queues[0],
        .sig = &sigs[0],
        .mc = mc,
        .mw = &mw_ranks[0],
        .mk = mk,
        .bk = bk,
        .ids_s = try r0_scr.alloc(256, 256),
        .taps_f16_va = 0,
        .main_x_va = 0,
        .res_va = 0,
        .gates_va = 0,
        .prev_gates_va = 0,
        .mhc_part_va = 0,
        .layer_in_va = 0,
        .norm_out_va = 0,
        .qr_va = 0,
        .q_va = 0,
        .kv_va = 0,
        .draft_kv_va = 0,
        .o_va = 0,
        .wo_a_in_va = 0,
        .wo_a_out_va = 0,
        .grouped_va = 0,
        .delta_va = 0,
        .router_sc_va = 0,
        .router_ch_va = 0,
        .eids_va = 0,
        .eweights_va = 0,
        .filt_eids_va = 0,
        .filt_wts_va = 0,
        .sorted_ids_va = 0,
        .expert_ids_va = 0,
        .num_pad_va = 0,
        .gate_buf_va = 0,
        .up_buf_va = 0,
        .routed_out_va = 0,
        .shared_out_va = 0,
        .hidden_pre_va = 0,
        .hidden_norm_va = 0,
        .logits_s = try r0_scr.alloc(3 * 128 * 4, 256),
        .argmax_val_s = try r0_scr.alloc(64, 64),
        .markov_embeds_va = 0,
        .conf_s = try r0_scr.alloc(256, 256),
        .next_tok_s = try r0_scr.alloc(if (batch_case) 128 else 64, 64),
        .scratch = r0_scr,
        .logits_row_host = logits_host,
        .peers = try allocator.dupe(MtpPeerRank, &peers),
        .tp_group = &tp_g,
        .tp_queues = queues,
        .head_sharded = true,
        .head_vocab_local = 16,
        .enforce_zero_eager_decode = true,
    };
    defer rt.deinit();

    if (batch_case) {
        rt.batch_enabled = true;
        const saved = rt.peers;
        rt.peers = saved[0..3];
        defer rt.peers = saved;
        tp_g.world = 4;
        var triple: [3]MtpStageWeights = @splat(stages[0]);
        var many: [4][4]MtpKvState = undefined;
        var inp: DraftBatch = .{ .n = 4, .anchors = .{ 7, 9, 11, 13 }, .embeds = @splat(0x3000), .heads = @splat(0x4000), .embed_bf16 = false, .head_bf16 = false };
        for (0..4) |ri| {
            mw_ranks[ri].ep_world = 4;
            mw_ranks[ri].top_k = 3;
            mw_ranks[ri].block_size = 5;
            mw_ranks[ri].stages = &triple;
            for (0..4) |i| {
                const kv = &many[ri][i];
                kv.* = kvs[ri];
                kv.window_cap = 128;
                kv.next_main_pos = @intCast(100 * i + 7);
                kv.last_main_hidden_va = 0x100000 + 0x1000 * ri + 0x100 * i;
                for (0..3) |si| kv.window_vas[si] = kv.last_main_hidden_va + 16 * (si + 1);
                inp.kv[ri][i] = kv;
            }
        }
        for ([_]usize{ 4, 3, 2, 3, 4 }, 0..) |n, round| {
            mst.cursor = @splat(0);
            inp.n = n;
            _ = try rt.draftBatch(&inp);
            for (&inp.kv) |*kv| std.mem.reverse(*const MtpKvState, kv[0..n]);
            std.mem.reverse(u32, inp.anchors[0..n]);
            _ = try rt.draftBatch(&inp);
            try std.testing.expectEqual(4 * (round + 1), mst.begin_count);
            try std.testing.expectEqual(4 * (round + 1), mst.end_count);
            try std.testing.expectEqual(8 * (round + 1), mst.replay_count);
            for (0..4) |ri| {
                const hp = rt.draft_graphs[ri].?.kernarg_buf.host_ptr.?;
                try std.testing.expectEqual(n * 25, rt.draft_patches[ri].items.len);
                for (rt.draft_patches[ri].items) |p| {
                    const kv = inp.kv[ri][p.lane];
                    const raw = hp[p.ka_off..];
                    switch (p.kind) {
                        .main_pos => try std.testing.expectEqual(kv.next_main_pos, std.mem.readInt(u32, raw[0..4], .little)),
                        .draft_pos => try std.testing.expectEqual(kv.next_main_pos + 1, std.mem.readInt(u32, raw[0..4], .little)),
                        .window_va => try std.testing.expectEqual(kv.window_vas[p.stage], std.mem.readInt(u64, raw[0..8], .little)),
                        .last_main_hidden => try std.testing.expectEqual(kv.last_main_hidden_va, std.mem.readInt(u64, raw[0..8], .little)),
                    }
                }
            }
        }
        try std.testing.expectEqual(0, mst.eager_submits);
        return;
    }

    var prng: u64 = 12345;
    // Greedy TP=8 EP head_sharded: fuses body + sharded LM head + 3 Markov + P2P argmaxF32Async + conf into 8 graphs total (0 extra host round-trips).
    _ = try rt.draftBlockEx(&kvs[0], &peer_kvs, 7, 0x3000, &peer_embed_vas, false, 0x4000, &peer_head_vas, false, .{}, &prng, null);
    try std.testing.expectEqual(@as(usize, 0), mst.eager_submits);
    try std.testing.expectEqual(@as(usize, 8), mst.begin_count);
    try std.testing.expectEqual(@as(usize, 8), mst.end_count);
    try std.testing.expectEqual(@as(usize, 8), mst.replay_count);
    for (0..8) |ri| {
        try std.testing.expectEqual(@as(usize, 1), mst.replays_by_dev[ri]);
    }
    kvs[0].next_main_pos = 5;
    _ = try rt.draftBlockEx(&kvs[0], &peer_kvs, 9, 0x3000, &peer_embed_vas, false, 0x4000, &peer_head_vas, false, .{}, &prng, null);
    try std.testing.expectEqual(@as(usize, 0), mst.eager_submits);
    try std.testing.expectEqual(@as(usize, 8), mst.begin_count);
    try std.testing.expectEqual(@as(usize, 16), mst.replay_count);

    // Sampled + out_draft_logits TP=8 EP head_sharded: re-captures 33 segmented graphs (8 body + 24 markov + 1 conf) and replays with zero eager submits.
    const draft_logits = try allocator.alloc(f32, 3 * 128);
    defer allocator.free(draft_logits);
    const sampled_params: api.SamplingParams = .{ .temperature = 0.8, .top_p = 0.9 };
    _ = try rt.draftBlockEx(&kvs[0], &peer_kvs, 11, 0x3000, &peer_embed_vas, false, 0x4000, &peer_head_vas, false, sampled_params, &prng, draft_logits);
    try std.testing.expectEqual(@as(usize, 0), mst.eager_submits);
    try std.testing.expectEqual(@as(usize, 41), mst.begin_count);
    try std.testing.expectEqual(@as(usize, 41), mst.end_count);
    try std.testing.expectEqual(@as(usize, 49), mst.replay_count);

    // enforce_zero_eager_decode rejects fallback when markov_bias_step is missing.
    rt.mk.markov_bias_step = null;
    try std.testing.expectError(
        error.EagerDecodeForbidden,
        rt.draftBlockEx(&kvs[0], &peer_kvs, 11, 0x3000, &peer_embed_vas, false, 0x4000, &peer_head_vas, false, .{}, &prng, null),
    );

    // Greedy TP=8 EP non-head_sharded: fuses Markov+argmax+confidence into rank 0 body graph (8 graphs total, 0 extra round-trips).
    rt.head_sharded = false;
    rt.head_vocab_local = mc.vocab_size;
    rt.mk.markov_bias_step = fake_kd;
    const pre_begin = mst.begin_count;
    const pre_end = mst.end_count;
    const pre_submits = mst.captured_submits;
    const pre_replay = mst.replay_count;
    _ = try rt.draftBlockEx(&kvs[0], &peer_kvs, 13, 0x3000, &peer_embed_vas, false, 0x4000, &.{}, false, .{}, &prng, null);
    try std.testing.expectEqual(@as(usize, 0), mst.eager_submits);
    try std.testing.expectEqual(pre_begin + 8, mst.begin_count);
    try std.testing.expectEqual(pre_end + 8, mst.end_count);
    try std.testing.expectEqual(pre_replay + 8, mst.replay_count);

    const full_submits = mst.captured_submits - pre_submits;
    const full_total = mst.captured_submits;
    rt.greedy_score_limit = 2;
    rt.joint_lm_prefix = true;
    const shorter = try rt.draftBlockEx(&kvs[0], &peer_kvs, 13, 0x3000, &peer_embed_vas, false, 0x4000, &.{}, false, .{}, &prng, null);
    try std.testing.expectEqual(@as(u32, 2), shorter.len);
    try std.testing.expectEqual(@as(u32, 3), rt.draft_graph_b);
    try std.testing.expectEqual(@as(u32, 2), rt.draft_graph_score_count);
    try std.testing.expectEqual(@as(u32, 3), rt.draft_graph_lm_rows);
    try std.testing.expectEqual(full_submits - 2, mst.captured_submits - full_total);
    try std.testing.expectEqual(pre_begin + 16, mst.begin_count);
    _ = try rt.draftBlockEx(&kvs[0], &peer_kvs, 15, 0x3000, &peer_embed_vas, false, 0x4000, &.{}, false, .{}, &prng, null);
    try std.testing.expectEqual(pre_begin + 16, mst.begin_count);
    try std.testing.expectEqual(pre_replay + 24, mst.replay_count);
}

test "deepseek41 selectDraftMoeDispatch chooses 16x128 when aligned and falls back safely" {
    const fake_kd: hal.KernelDesc = .{ .module_idx = 0, .symbol_ptr = 1, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null, .vgpr_count = 16 };
    var mk: MtpKernels = .{
        .mxfp8_gemv = fake_kd,
        .mxfp8_gemv_fast = null,
        .mxfp8_gemv_fast_w1 = null,
        .mxfp8_gemv_m8 = null,
        .mxfp8_gemv_m8_w1 = null,
        .mxfp8_gemm = fake_kd,
        .mxfp8_gemm_64 = null,
        .mxfp4_gemv = fake_kd,
        .mxfp4_gemv_m8 = null,
        .mxfp4_gemm = fake_kd,
        .mxfp4_gemm_64 = null,
        .mxfp4_moe_gemv = fake_kd,
        .mxfp4_moe_gemm = fake_kd,
        .mxfp4_moe_gemm_16x128 = fake_kd,
        .mxfp8_moe_gemv = fake_kd,
        .mxfp8_moe_gemm = fake_kd,
        .mxfp8_moe_gemm_16x128 = fake_kd,
        .mxfp8_wo_a_gemv = null,
        .mxfp8_wo_a_gemm = null,
        .concat_taps = fake_kd,
        .kv_commit = fake_kd,
        .sparse_attn = fake_kd,
        .sparse_attn_mqa = null,
        .markov_bias = fake_kd,
        .markov_bias_step = fake_kd,
        .confidence = fake_kd,
        .mxfp_moe_sort = fake_kd,
        .safe_scale_f32_to_f16 = fake_kd,
    };

    const d4 = selectDraftMoeDispatch(&mk, true, 6, 48, 32, 5120, 1536, 4096, 4096);
    try std.testing.expect(d4.use_16x128);
    try std.testing.expectEqual(@as(u32, 16), d4.block_m);
    try std.testing.expectEqual(@as(u32, 35), d4.max_blocks);

    const d8 = selectDraftMoeDispatch(&mk, false, 6, 48, 64, 5120, 1536, 4096, 4096);
    try std.testing.expect(d8.use_16x128);
    try std.testing.expectEqual(@as(u32, 16), d8.block_m);
    try std.testing.expectEqual(@as(u32, 51), d8.max_blocks);

    // Fallback on b=1, unaligned K/inter, unaligned stride, or missing kernel.
    try std.testing.expect(!selectDraftMoeDispatch(&mk, true, 1, 8, 32, 5120, 1536, 4096, 4096).use_16x128);
    try std.testing.expect(!selectDraftMoeDispatch(&mk, true, 6, 48, 32, 5120, 1520, 4096, 4096).use_16x128);
    try std.testing.expect(!selectDraftMoeDispatch(&mk, false, 6, 48, 32, 5120, 1536, 4098, 4096).use_16x128);
    mk.mxfp4_moe_gemm_16x128 = null;
    const fb = selectDraftMoeDispatch(&mk, true, 6, 48, 32, 5120, 1536, 4096, 4096);
    try std.testing.expect(!fb.use_16x128);
    try std.testing.expectEqual(@as(u32, 4), fb.block_m);
    try std.testing.expectEqual(@as(u32, 37), fb.max_blocks);

    // RDNA prefers Wave32 MXFP4 GEMV (block_m=4) over over-tiled 16x128 at sparse EP=8 local pairs,
    // while keeping 16x128 for dense batches or MXFP8.
    mk.mxfp4_moe_gemm_16x128 = fake_kd;
    mk.is_rdna = true;
    const rdna_ep8_15 = selectDraftMoeDispatchEx(&mk, true, 8, 5, 15, 32, 5120, 1536, 4096, 4096);
    try std.testing.expect(!rdna_ep8_15.use_16x128);
    try std.testing.expectEqual(@as(u32, 4), rdna_ep8_15.block_m);
    const rdna_ep8_48 = selectDraftMoeDispatchEx(&mk, true, 8, 6, 48, 32, 5120, 1536, 4096, 4096);
    try std.testing.expect(!rdna_ep8_48.use_16x128);
    try std.testing.expectEqual(@as(u32, 4), rdna_ep8_48.block_m);
    const rdna_ep1_big = selectDraftMoeDispatchEx(&mk, true, 1, 6, 48, 32, 5120, 1536, 4096, 4096);
    try std.testing.expect(rdna_ep1_big.use_16x128);
    const rdna_fp8_ep8 = selectDraftMoeDispatchEx(&mk, false, 8, 6, 48, 32, 5120, 1536, 4096, 4096);
    try std.testing.expect(rdna_fp8_ep8.use_16x128);
}

test "deepseek41 launchMxfpMatmul prefers 4-wave mxfp8_gemv_m8 on RDNA over 1-wave w1" {
    const Cap = struct {
        sym: u64 = 0,
        gx: u32 = 0,
        bx: u32 = 0,
        fn submitEx(
            ctx: *anyopaque,
            _: hal.QueueHandle,
            kd: hal.KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            _: u32,
            _: []const u8,
            _: ?*hal.Signal,
            _: hal.DispatchOpts,
        ) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.sym = kd.symbol_ptr;
            self.gx = grid[0];
            self.bx = block[0];
        }
    };
    var cap: Cap = .{};
    const vt: hal.DeviceHAL.VTable = .{
        .initDevices = undefined,
        .deinit = undefined,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = undefined,
        .getKernel = undefined,
        .createQueue = undefined,
        .destroyQueue = undefined,
        .submitKernel = undefined,
        .submitKernelEx = Cap.submitEx,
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
        .gfxTarget = undefined,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &cap, .vtable = &vt };
    const q_dummy: hal.QueueHandle = .{ .dev_idx = 0, .idx = 0 };
    const mk_kd = struct {
        fn d(s: u64) hal.KernelDesc {
            return .{ .module_idx = 0, .symbol_ptr = s, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null, .vgpr_count = 16 };
        }
    }.d;
    var mk: MtpKernels = .{
        .mxfp8_gemv = mk_kd(1),
        .mxfp8_gemv_fast = null,
        .mxfp8_gemv_fast_w1 = null,
        .mxfp8_gemv_m8 = mk_kd(2),
        .mxfp8_gemv_m8_w1 = mk_kd(3),
        .mxfp8_gemv_m8_16t = null,
        .mxfp8_w13_swiglu_m8 = mk_kd(4),
        .mxfp8_w13_swiglu_m8_w1 = mk_kd(5),
        .mxfp8_gemm = mk_kd(6),
        .mxfp8_gemm_64 = null,
        .mxfp4_gemv = mk_kd(7),
        .mxfp4_gemv_m8 = mk_kd(8),
        .mxfp4_gemm = mk_kd(9),
        .mxfp4_gemm_64 = null,
        .mxfp4_moe_gemv = mk_kd(10),
        .mxfp4_moe_gemm = mk_kd(11),
        .mxfp8_moe_gemv = mk_kd(12),
        .mxfp8_moe_gemm = mk_kd(13),
        .mxfp8_wo_a_gemv = mk_kd(14),
        .mxfp8_wo_a_gemm = null,
        .concat_taps = mk_kd(15),
        .kv_commit = mk_kd(16),
        .sparse_attn = mk_kd(17),
        .sparse_attn_mqa = null,
        .markov_bias = mk_kd(18),
        .markov_bias_step = null,
        .confidence = mk_kd(19),
        .mxfp_moe_sort = mk_kd(20),
        .safe_scale_f32_to_f16 = mk_kd(21),
        .is_rdna = true,
    };
    const mat: Mxfp8MatrixGpu = .{ .q_va = 0x1000, .sc_va = 0x2000, .n_rows = 5120, .k_cols = 512, .group_size = 32 };
    // RDNA picks 4-wave mxfp8_gemv_m8 (block=128) over 1-wave _w1 (block=32).
    try launchMxfpMatmul(dev, q_dummy, &mk, mat, false, 0x3000, 5, 0x4000);
    try std.testing.expectEqual(@as(u64, 2), cap.sym);
    try std.testing.expectEqual(@as(u32, 1280), cap.gx);
    try std.testing.expectEqual(@as(u32, 128), cap.bx);
    // RDNA picks mxfp4_gemv_f16_m8 for m=5.
    try launchMxfpMatmul(dev, q_dummy, &mk, mat, true, 0x3000, 5, 0x4000);
    try std.testing.expectEqual(@as(u64, 8), cap.sym);
    try std.testing.expectEqual(@as(u32, 1280), cap.gx);
    try std.testing.expectEqual(@as(u32, 128), cap.bx);
    // Metal keeps 1-wave _w1 preference for n_rows <= 8192.
    mk.is_rdna = false;
    try launchMxfpMatmul(dev, q_dummy, &mk, mat, false, 0x3000, 5, 0x4000);
    try std.testing.expectEqual(@as(u64, 3), cap.sym);
    try std.testing.expectEqual(@as(u32, 5120), cap.gx);
    try std.testing.expectEqual(@as(u32, 32), cap.bx);
}

test "estimateDirectoryFootprintWithIoEx falls back to SafetensorsDir for non-FITQ2 companion" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"mtp.0.attn.wq_a.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    var st_buf: [256]u8 = undefined;
    std.mem.writeInt(u64, st_buf[0..8], hdr.len, .little);
    @memcpy(st_buf[8 .. 8 + hdr.len], hdr);
    @memset(st_buf[8 + hdr.len .. 8 + hdr.len + 8], 0);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = st_buf[0 .. 8 + hdr.len + 8] });
    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_path);

    var mc: model_config.ModelConfig = .{};
    mc.arch = .deepseek41;
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    mc.mtp_num_hidden_layers = 1;
    mc.dspark_target_layer_ids = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    mc.dspark_target_layer_ids_len = 1;
    // Non-FITQ2 companion must fall through to SafetensorsDir (missing main_proj -> MissingMtpWeights), NOT return empty .{}.
    try std.testing.expectError(error.MissingMtpWeights, MtpWeights.estimateDirectoryFootprintWithIoEx(a, std.testing.io, dir_path, &mc, 128, 1));
}
