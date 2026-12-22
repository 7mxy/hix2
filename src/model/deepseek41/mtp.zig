//! DeepSeek-V4.1 Lossless MXFP4/MXFP8 DSpark / MTP (`mtp.0/1/2`) Weights & Speculative Drafter.
//!
//! Shared identically across AMD RDNA (`hix2-kir`) and Apple Silicon (`hix2-kir-metal`).
//! Matches `DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`, and `DSparkConfidenceHead`
//! from `inference/model.py`, reusing body `embed.weight` and `head.weight` without duplication.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const st = @import("../../loader/safetensors.zig");
const model_config = @import("../../loader/model_config.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const ds41_cfg = @import("config.zig");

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
};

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
    wo_b: Mxfp8MatrixGpu,

    ffn_norm_va: u64,
    ffn_norm_is_bf16: bool,
    gate_w_va: u64,
    gate_w_is_bf16: bool,
    gate_bias_va: u64,
    shared_w1: Mxfp8MatrixGpu,
    shared_w3: Mxfp8MatrixGpu,
    shared_w2: Mxfp8MatrixGpu,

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
};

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

    pub fn deinit(self: *MtpWeights) void {
        for (self.stages) |*st_w| st_w.arena.deinit(self.device);
        self.allocator.free(self.stages);
        self.globals_arena.deinit(self.device);
    }

    pub fn hasMtpInDir(dir: *const SafetensorsDir) bool {
        if (dir.key_to_shard.contains("mtp.0.attn.wq_a.weight")) return true;
        if (dir.mtp_file) |*mf| {
            return mf.getTensor("mtp.0.attn.wq_a.weight") != null;
        }
        return false;
    }

    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        dir: *SafetensorsDir,
        mc: *const model_config.ModelConfig,
        out_log: anytype,
    ) !MtpWeights {
        const n_stages: usize = @min(@max(@as(usize, mc.mtp_num_hidden_layers), 1), MAX_MTP_STAGES);
        const last_stage = n_stages - 1;
        const n_experts = ds41_cfg.dsparkExperts(mc);
        const top_k = ds41_cfg.dsparkTopK(mc);
        const block_size = @min(ds41_cfg.dsparkBlockSize(mc), @as(u32, MAX_DRAFT_BLOCK));
        const n_taps: u32 = try validateDsparkTargets(mc);
        const markov_rank = if (mc.mtp_markov_rank > 0) mc.mtp_markov_rank else 256;

        var nb: [256]u8 = undefined;
        // Measure globals (main_proj, main_norm, final norm, markov_head, confidence_head)
        const glob_names = [_][]const u8{
            "mtp.0.main_proj.weight",
            "mtp.0.main_proj.scale",
            "mtp.0.main_norm.weight",
        };
        var glob_bytes: usize = 512 * 1024;
        for (glob_names) |gn| {
            const tr = (try dir.getTensor(gn)) orelse return error.MissingMtpWeights;
            glob_bytes += tr.bytes.len + 512;
        }
        const final_norm_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_emb_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.embed.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const m_head_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.markov_head.head.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        const conf_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.confidence_head.proj.weight", .{last_stage}))) orelse return error.MissingMtpWeights;
        glob_bytes += final_norm_res.bytes.len + m_emb_res.bytes.len + m_head_res.bytes.len + conf_res.bytes.len + 4096;

        var globals_arena = try VramArena.init(device, 0, glob_bytes, mem_kind);
        errdefer globals_arena.deinit(device);

        const main_proj = try uploadMxfp8Matrix(device, &globals_arena, dir, "mtp.0.main_proj");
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
            const s_bytes = try measureStageBytes(dir, s_u32, n_experts);
            var s_arena = try VramArena.init(device, 0, s_bytes, mem_kind);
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

            const wq_a = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wq_a", .{s_u32}));
            const wq_b = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wq_b", .{s_u32}));
            const wkv = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wkv", .{s_u32}));
            const wo_a = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wo_a", .{s_u32}));
            const wo_b = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.wo_b", .{s_u32}));

            if (o_rank % 32 != 0 or o_grp_in % 32 != 0) return error.UnsupportedModelDimensions;
            const wo_a_q_stride = @as(u64, o_rank) * o_grp_in;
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

            const sh_w1 = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w1", .{s_u32}));
            const sh_w3 = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w3", .{s_u32}));
            const sh_w2 = try uploadMxfp8Matrix(device, &s_arena, dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.shared_experts.w2", .{s_u32}));

            const mtp_inter = mtpInterDim(mc);
            const exp_w1 = try uploadStackedMxfp4Experts(device, &s_arena, dir, s_u32, n_experts, "w1", mtp_inter, mc.hidden_size);
            const exp_w3 = try uploadStackedMxfp4Experts(device, &s_arena, dir, s_u32, n_experts, "w3", mtp_inter, mc.hidden_size);
            const exp_w2 = try uploadStackedMxfp4Experts(device, &s_arena, dir, s_u32, n_experts, "w2", mc.hidden_size, mtp_inter);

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
                .wo_b = wo_b,
                .ffn_norm_va = ffn_norm.va,
                .ffn_norm_is_bf16 = ffn_norm.is_bf16,
                .gate_w_va = gate_w.va,
                .gate_w_is_bf16 = gate_w.is_bf16,
                .gate_bias_va = gate_bias_va,
                .shared_w1 = sh_w1,
                .shared_w3 = sh_w3,
                .shared_w2 = sh_w2,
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
            "[dsv41-mtp] loaded {d} DSpark/MTP stages (block={d} experts={d} top_k={d} resident={d:.2} GiB)\n",
            .{ n_stages, block_size, n_experts, top_k, @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0) },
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
        var nb: [256]u8 = undefined;
        var total: usize = 2 * 1024 * 1024;
        const dense_prefixes = [_][]const u8{
            "attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
            "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2",
        };
        for (dense_prefixes) |p| {
            const w_tr = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.{s}.weight", .{ stage_idx, p }))) orelse return error.MissingMtpWeights;
            const s_tr = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.{s}.scale", .{ stage_idx, p }))) orelse return error.MissingMtpWeights;
            total += w_tr.bytes.len + s_tr.bytes.len + 512;
        }
        const small_names = [_][]const u8{
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
            "hc_ffn_fn",  "hc_ffn_base",  "hc_ffn_scale",
            "attn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight", "attn.attn_sink",
            "ffn_norm.weight", "ffn.gate.weight", "ffn.gate.bias",
        };
        for (small_names) |sn| {
            if (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.{s}", .{ stage_idx, sn }))) |tr| {
                total += tr.meta.numel() * 4 + 512;
            }
        }
        for (0..n_experts) |ei| {
            inline for (.{ "w1", "w3", "w2" }) |part| {
                const w_tr = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.{s}.weight", .{ stage_idx, ei, part }))) orelse return error.MissingMtpWeights;
                const s_tr = (try dir.getTensor(try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.{s}.scale", .{ stage_idx, ei, part }))) orelse return error.MissingMtpWeights;
                total += w_tr.bytes.len + s_tr.bytes.len + 64;
            }
        }
        return total;
    }

    pub fn uploadMxfp8Matrix(
        device: hal.DeviceHAL,
        arena: *VramArena,
        dir: *SafetensorsDir,
        prefix: []const u8,
    ) !Mxfp8MatrixGpu {
        var nb: [256]u8 = undefined;
        const q_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}))) orelse return error.MissingMtpWeights;
        const s_res = (try dir.getTensor(try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix}))) orelse return error.MissingMtpWeights;
        if (q_res.meta.dtype != .f8_e4m3 and q_res.meta.dtype != .u8) return error.InvalidWeightDType;
        if (s_res.meta.dtype != .f8_e8m0 and s_res.meta.dtype != .u8) return error.InvalidScaleDType;
        if (q_res.meta.ndim != 2 or s_res.meta.ndim != 2) return error.InvalidWeightShape;
        const n_rows: u32 = @intCast(q_res.meta.shape[0]);
        const k_cols: u32 = @intCast(q_res.meta.shape[1]);
        const tiled_rows = (n_rows + 31) / 32;
        const scale_2d32 = (s_res.meta.shape[0] == tiled_rows and n_rows != tiled_rows);
        if (!scale_2d32 and s_res.meta.shape[0] != n_rows) return error.InvalidScaleShape;
        if (s_res.meta.shape[1] != k_cols / 32) return error.InvalidScaleShape;

        const q_s = try arena.allocUpload(device, q_res.bytes, 256);
        const sc_s = try arena.allocUpload(device, s_res.bytes, 256);
        return .{
            .q_va = q_s.va,
            .sc_va = sc_s.va,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .group_size = 32,
            .scale_2d32 = scale_2d32,
        };
    }

    const StackedMxfp4 = struct {
        q_va: u64,
        sc_va: u64,
        weight_stride_u32: u32,
        scales_stride: u32,
    };

    fn uploadStackedMxfp4Experts(
        device: hal.DeviceHAL,
        arena: *VramArena,
        dir: *SafetensorsDir,
        stage_idx: u32,
        n_experts: u32,
        part: []const u8,
        expected_n: u32,
        expected_k: u32,
    ) !StackedMxfp4 {
        var nb: [256]u8 = undefined;
        const q_bytes_per_exp = @as(usize, expected_n) * (expected_k / 2);
        const sc_bytes_per_exp = @as(usize, expected_n) * (expected_k / 32);
        const q_slice = try arena.alloc(n_experts * q_bytes_per_exp, 256);
        const sc_slice = try arena.alloc(n_experts * sc_bytes_per_exp, 256);

        for (0..n_experts) |ei| {
            const q_res = try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.{s}.weight", .{ stage_idx, ei, part }));
            const s_res = try reqMtpTensor(dir, try std.fmt.bufPrint(&nb, "mtp.{d}.ffn.experts.{d}.{s}.scale", .{ stage_idx, ei, part }));
            if (q_res.meta.dtype != .i8 and q_res.meta.dtype != .u8) return error.InvalidWeightDType;
            if (s_res.meta.dtype != .f8_e8m0 and s_res.meta.dtype != .u8) return error.InvalidScaleDType;
            if (q_res.bytes.len != q_bytes_per_exp or s_res.bytes.len != sc_bytes_per_exp) return error.InvalidWeightShape;
            try arena.copyIn(device, .{ .va = q_slice.va + ei * q_bytes_per_exp, .offset = q_slice.offset + ei * q_bytes_per_exp, .size = q_bytes_per_exp }, q_res.bytes);
            try arena.copyIn(device, .{ .va = sc_slice.va + ei * sc_bytes_per_exp, .offset = sc_slice.offset + ei * sc_bytes_per_exp, .size = sc_bytes_per_exp }, s_res.bytes);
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

    pub fn init(device: hal.DeviceHAL, mem_kind: hal.MemKind, mc: *const model_config.ModelConfig, n_stages: usize, n_taps: u32) !MtpKvState {
        const win_cap: u32 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const hd: u32 = mc.head_dim;
        const taps_elems: u32 = n_taps * mc.hidden_size;
        const win_bytes = @as(usize, win_cap) * hd * 2;
        const total = n_stages * win_bytes + taps_elems * 2 + n_stages * (MAX_DRAFT_BLOCK + 1) * hd * 2 + 4096;
        var arena = try VramArena.init(device, 0, total, mem_kind);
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
    mxfp8_gemm: hal.KernelDesc,
    mxfp4_moe_gemv: hal.KernelDesc,
    mxfp4_moe_gemm: hal.KernelDesc,
    concat_taps: hal.KernelDesc,
    kv_commit: hal.KernelDesc,
    sparse_attn: hal.KernelDesc,
    markov_bias: hal.KernelDesc,
    confidence: hal.KernelDesc,
    mxfp_moe_sort: hal.KernelDesc,
    safe_scale_f32_to_f16: hal.KernelDesc,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !MtpKernels {
        const mxfp_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "mxfp_gemm.hsaco");
        const em_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_engram_mtp.hsaco");
        return .{
            .mxfp8_gemv = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv"),
            .mxfp8_gemm = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm"),
            .mxfp4_moe_gemv = try device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemv_f16"),
            .mxfp4_moe_gemm = try device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_f16"),
            .concat_taps = try device.getKernel(em_mod, "hix2_ds41_dspark_concat_taps"),
            .kv_commit = try device.getKernel(em_mod, "hix2_ds41_dspark_kv_commit"),
            .sparse_attn = try device.getKernel(em_mod, "hix2_ds41_dspark_sparse_attn"),
            .markov_bias = try device.getKernel(em_mod, "hix2_ds41_dspark_markov_bias"),
            .confidence = try device.getKernel(em_mod, "hix2_ds41_dspark_confidence"),
            .mxfp_moe_sort = try device.getKernel(em_mod, "hix2_ds41_mxfp_moe_sort"),
            .safe_scale_f32_to_f16 = try device.getKernel(em_mod, "hix2_ds41_safe_scale_f32_to_f16"),
        };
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
};

const Hix2Ds41Bf16GemvArgs = extern struct {
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    w_is_bf16: u32,
    out_f32: u32,
    pad0: u32 = 0,
};

pub fn launchMxfp8Matmul(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    mk: *const MtpKernels,
    mat: Mxfp8MatrixGpu,
    a_va: u64,
    m_tokens: u32,
    out_va: u64,
) !void {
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
    if (m_tokens <= 8) {
        try device.submitKernelEx(q, mk.mxfp8_gemv, .{ (mat.n_rows + 1) / 2, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    } else {
        try device.submitKernelEx(q, mk.mxfp8_gemm, .{ (mat.n_rows + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }
}

pub const MtpDraftOutput = struct {
    tokens: [MAX_DRAFT_BLOCK]u32,
    confidences: [MAX_DRAFT_BLOCK]f32,
    len: usize,
};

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
    markov_embeds_va: u64,
    conf_s: arena_mod.VramSlice,
    next_tok_s: arena_mod.VramSlice,
    logits_row_host: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        mc: model_config.ModelConfig,
        mw: *const MtpWeights,
        bk: BaseDs41Kernels,
        max_prefill_chunk: u32,
    ) !MtpRuntime {
        const mk = try MtpKernels.load(allocator, io, device, hsaco_dir);
        const max_m: usize = @max(@as(usize, max_prefill_chunk), mw.block_size);
        const b: usize = mw.block_size;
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
        const max_padded = b * tk + ne * 32 + 64;
        tot += max_padded * 4 + (max_padded / 4 + 16) * 4 + 256;
        tot += @max(b * tk * inter, b * sh_inter) * 2 * 2 + 512; // gate_buf, up_buf
        tot += b * tk * h * 2 + b * h * 2 + 512; // routed_out, shared_out
        tot += b * h * 2 * 2 + 512; // hidden_pre, hidden_norm
        tot += b * mc.vocab_size * 4 + 256; // logits f32
        tot += b * mw.markov_rank * 2 + 256;
        tot += b * 4 + 256; // conf
        tot += 64;

        var scratch = try VramArena.init(device, 0, tot + 2 * 1024 * 1024, mem_kind);
        errdefer scratch.deinit(device);

        const logits_row_host = try allocator.alloc(f32, mc.vocab_size);
        errdefer allocator.free(logits_row_host);

        return .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .mc = mc,
            .mw = mw,
            .mk = mk,
            .bk = bk,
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
            .markov_embeds_va = (try scratch.alloc(b * mw.markov_rank * 2, 256)).va,
            .conf_s = try scratch.alloc(b * 4, 256),
            .next_tok_s = try scratch.alloc(64, 64),
            .scratch = scratch,
            .logits_row_host = logits_row_host,
        };
    }

    pub fn deinit(self: *MtpRuntime) void {
        self.allocator.free(self.logits_row_host);
        self.scratch.deinit(self.device);
    }

    fn sub(self: *const MtpRuntime, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }

    /// Seeds all MTP stage SWA-128 KV window caches from body target taps (`m_tokens` at `start_pos`)
    /// and saves the final row's tap (`last_main_hidden_va`) for the next draft step.
    pub fn seedFromTaps(self: *MtpRuntime, m_kv: *MtpKvState, taps_va: u64, m_tokens: u32, start_pos: u32) !void {
        if (m_tokens == 0) return;
        const h = self.mc.hidden_size;
        const hd = self.mc.head_dim;
        const eps = self.mc.rms_norm_eps;
        try self.sub(self.mk.safe_scale_f32_to_f16, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41SafeScaleF32ToF16Args{
            .src_va = taps_va,
            .dst_va = self.taps_f16_va,
            .m_tokens = m_tokens,
            .row_elems = m_kv.taps_elems,
            .max_abs_target = 16384.0,
            .pad0 = 0,
        });
        const last_off = @as(u64, m_tokens - 1) * m_kv.taps_elems * 2;
        try self.sub(self.bk.copy_rows, .{ (m_kv.taps_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
            .src_va = self.taps_f16_va + last_off,
            .dst_va = m_kv.last_main_hidden_va,
            .n_elems = m_kv.taps_elems,
            .pad0 = 0,
        });
        m_kv.next_main_pos = start_pos + m_tokens - 1;
        m_kv.has_seeded = true;

        try launchMxfp8Matmul(self.device, self.q, &self.mk, self.mw.main_proj, self.taps_f16_va, m_tokens, self.main_x_va);
        try self.sub(self.bk.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
            .x_va = self.main_x_va,
            .w_va = self.mw.main_norm_va,
            .out_va = self.main_x_va,
            .m_tokens = m_tokens,
            .hidden = h,
            .in_stride = h,
            .out_stride = h,
            .w_is_bf16 = @intFromBool(self.mw.main_norm_is_bf16),
            .in_is_f32 = 0,
            .out_is_f32 = 0,
            .eps = eps,
        });

        const win_rows = @min(m_tokens, m_kv.window_cap);
        for (self.mw.stages, 0..) |*st_w, si| {
            try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.wkv, self.main_x_va, m_tokens, self.kv_va);
            try self.sub(self.bk.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.kv_va,
                .w_va = st_w.kv_norm_va,
                .out_va = self.kv_va,
                .m_tokens = m_tokens,
                .hidden = hd,
                .in_stride = hd,
                .out_stride = hd,
                .w_is_bf16 = @intFromBool(st_w.kv_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try self.sub(self.bk.rope_partial, .{ 1, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = self.kv_va,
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
            try self.sub(self.mk.kv_commit, .{ win_rows, (hd + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkKvCommitArgs{
                .kv_va = self.kv_va,
                .window_va = m_kv.window_vas[si],
                .m_tokens = m_tokens,
                .start_pos = start_pos,
                .head_dim = hd,
                .window_cap = m_kv.window_cap,
            });
        }
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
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
        if (!m_kv.has_seeded) return error.MtpWindowNotSeeded;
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

        var draft_ids: [MAX_DRAFT_BLOCK]u32 = @splat(self.mw.noise_token_id);
        draft_ids[0] = anchor_tok;
        try self.scratch.copyIn(self.device, self.ids_s, std.mem.sliceAsBytes(draft_ids[0..b]));

        // main_x = main_norm(main_proj(last_main_hidden))
        try launchMxfp8Matmul(self.device, self.q, &self.mk, self.mw.main_proj, m_kv.last_main_hidden_va, 1, self.main_x_va);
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
        for (self.mw.stages, 0..) |*st_w, si| {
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
            try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.wkv, self.main_x_va, 1, self.kv_va);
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
            try self.sub(self.mk.kv_commit, .{ 1, (hd + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkKvCommitArgs{
                .kv_va = self.kv_va,
                .window_va = m_kv.window_vas[si],
                .m_tokens = 1,
                .start_pos = main_pos,
                .head_dim = hd,
                .window_cap = m_kv.window_cap,
            });

            // Draft Q & draft KV at draft_pos..draft_pos+b
            try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.wq_a, self.norm_out_va, b, self.qr_va);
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
            try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.wq_b, self.qr_va, b, self.q_va);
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

            try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.wkv, self.norm_out_va, b, self.draft_kv_va);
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

            // Grouped wo_a -> wo_b
            const row_in_stride = n_heads * hd;
            const row_out_stride = o_tot;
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
            try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.wo_b, self.grouped_va, b, self.delta_va);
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

            // Shared expert (MXFP8)
            const sh_inter = st_w.shared_w1.n_rows;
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
            try launchMxfp8Matmul(self.device, self.q, &self.mk, st_w.shared_w2, self.gate_buf_va, b, self.shared_out_va);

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
            try self.sub(self.mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MxfpMoeSortArgs{
                .eids_va = self.eids_va,
                .sorted_token_ids_va = self.sorted_ids_va,
                .expert_ids_va = self.expert_ids_va,
                .num_tokens_post_padded_va = self.num_pad_va,
                .size_m = b,
                .top_k = tk,
                .n_experts = ne,
                .block_m = 4,
                .identity_routes = 0,
                .pad0 = 0,
            });
            const max_blocks: u32 = (pairs + @min(pairs, ne) * 3) / 4 + 1;
            const w1_moe_args = abi.Hix2Mxfp4MoeArgs{
                .a_va = self.norm_out_va,
                .a_scale_va = 0,
                .c_va = self.gate_buf_va,
                .b_q_va = st_w.experts_w1_q_va,
                .b_scale_va = st_w.experts_w1_sc_va,
                .topk_weights_va = 0,
                .sorted_token_ids_va = self.sorted_ids_va,
                .expert_ids_va = self.expert_ids_va,
                .num_tokens_post_padded_va = self.num_pad_va,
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
            try self.sub(self.mk.mxfp4_moe_gemv, .{ (inter + 1) / 2, max_blocks, 1 }, .{ 64, 1, 1 }, w1_moe_args);
            var w3_moe_args = w1_moe_args;
            w3_moe_args.c_va = self.up_buf_va;
            w3_moe_args.b_q_va = st_w.experts_w3_q_va;
            w3_moe_args.b_scale_va = st_w.experts_w3_sc_va;
            try self.sub(self.mk.mxfp4_moe_gemv, .{ (inter + 1) / 2, max_blocks, 1 }, .{ 64, 1, 1 }, w3_moe_args);

            try self.sub(self.bk.clamped_swiglu, .{ (pairs * inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                .gate_va = self.gate_buf_va,
                .up_va = self.up_buf_va,
                .out_va = self.gate_buf_va,
                .n_rows = pairs,
                .inter_dim = inter,
                .in_stride = inter,
                .out_stride = inter,
                .limit = self.mc.swiglu_limit,
                .pad0 = 0,
            });
            const w2_moe_args = abi.Hix2Mxfp4MoeArgs{
                .a_va = self.gate_buf_va,
                .a_scale_va = 0,
                .c_va = self.routed_out_va,
                .b_q_va = st_w.experts_w2_q_va,
                .b_scale_va = st_w.experts_w2_sc_va,
                .topk_weights_va = 0,
                .sorted_token_ids_va = self.sorted_ids_va,
                .expert_ids_va = self.expert_ids_va,
                .num_tokens_post_padded_va = self.num_pad_va,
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
            try self.sub(self.mk.mxfp4_moe_gemv, .{ (h + 1) / 2, max_blocks, 1 }, .{ 64, 1, 1 }, w2_moe_args);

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

        // Collapse pre-norm hidden (for confidence_head), norm, and compute base LM head logits[b, vocab]
        try self.sub(self.bk.mhc_collapse, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
            .res_va = self.res_va,
            .prev_gates_va = self.prev_gates_va,
            .norm_w_va = 0,
            .out_va = self.hidden_pre_va,
            .m_tokens = b,
            .hidden = h,
            .has_prev = 1,
            .w_is_bf16 = 0,
            .rms_eps = eps,
            .res_is_f32 = 1,
        });
        try self.sub(self.bk.rmsnorm, .{ b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
            .x_va = self.hidden_pre_va,
            .w_va = self.mw.norm_va,
            .out_va = self.hidden_norm_va,
            .m_tokens = b,
            .hidden = h,
            .in_stride = h,
            .out_stride = h,
            .w_is_bf16 = @intFromBool(self.mw.norm_is_bf16),
            .in_is_f32 = 0,
            .out_is_f32 = 0,
            .eps = eps,
        });
        const lm_batched = (b > 1 and b <= 8);
        try self.sub(self.bk.dense_bf16_gemv, .{ (self.mc.vocab_size + 3) / 4, if (lm_batched) 1 else b, 1 }, .{ 128, 1, 1 }, Hix2Ds41Bf16GemvArgs{
            .x_va = self.hidden_norm_va,
            .w_va = body_head_va,
            .out_va = self.logits_s.va,
            .m_tokens = b,
            .n_rows = self.mc.vocab_size,
            .k_cols = h,
            .w_is_bf16 = @intFromBool(body_head_is_bf16),
            .out_f32 = 1,
            .pad0 = if (lm_batched) 1 else 0,
        });

        // Sequential markov_head loop i = 0..b-1
        var out = MtpDraftOutput{
            .tokens = @splat(0),
            .confidences = @splat(0.0),
            .len = b,
        };
        var cur_tok = anchor_tok;
        const v_sz = self.mc.vocab_size;
        const greedy = util.sampling.isGreedy(sampling);

        for (0..b) |bi| {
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

        // Confidence scores [b]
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
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        try self.scratch.copyOut(self.device, std.mem.sliceAsBytes(out.confidences[0..b]), .{
            .va = self.conf_s.va,
            .offset = self.conf_s.offset,
            .size = b * 4,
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
