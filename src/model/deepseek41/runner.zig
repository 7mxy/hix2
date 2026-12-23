//! DeepSeek-V4.1 unified forward runner (Metal + RDNA `HI2 v6.x` and native `MXFP4`/`MXFP8`).
//!
//! Shares one orchestration path for Delayed mHC, YaRN tail RoPE, SWA-128 + 2:1
//! compressed KV/Indexer sparse MLA, top-k MoE (resident, TP, EP, or 3-tier
//! paged offload), and BF16/F16 dense LM head + argmax across Metal and RDNA GPUs.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const tp_group_mod = @import("../../sched/p2p_tp.zig");
const model_config = @import("../../loader/model_config.zig");
const ds41_cfg = @import("config.zig");
const engram_mod = @import("engram.zig");
const mtp_mod = @import("mtp.zig");
const weights_mod = @import("weights.zig");
const test_ops = @import("test_ops.zig");

const VramArena = arena_mod.VramArena;
const VramSlice = arena_mod.VramSlice;

pub const indexer_sub_chunk: u32 = 64;

pub const RunnerConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    prefill_nax_min_m: u32 = 16,
    nax_row_chunk: u32 = 5120,
    allow_no_engram: bool = false,
};

pub fn validateEngramSupport(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    if (allow_no_engram) return;
    if (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0) {
        const max_ngram = if (mc.engram_max_ngram_size > 0) mc.engram_max_ngram_size else ds41_cfg.DeepSeek41Defaults.engram_max_ngram_size;
        const n_heads = if (mc.engram_n_heads > 0) mc.engram_n_heads else ds41_cfg.DeepSeek41Defaults.engram_n_heads;
        const head_dim = if (mc.engram_head_dim > 0) mc.engram_head_dim else ds41_cfg.DeepSeek41Defaults.engram_head_dim;
        if (max_ngram < 2 or n_heads == 0 or
            head_dim == 0 or (head_dim % 32) != 0)
        {
            return error.UnsupportedEngramLayers;
        }
    }
}

pub fn validateRunnerConfigEx(
    mc: *const model_config.ModelConfig,
    allow_no_engram: bool,
    backend_kind: hal.BackendKind,
) !void {
    _ = backend_kind;
    if (!mc.quant_format.isHi2V6() and !mc.quant_format.isMxfp()) {
        return error.UnsupportedQuantMethod;
    }
    try validateEngramSupport(mc, allow_no_engram);
    if (mc.n_routed_experts > 512) {
        return error.UnsupportedModelDimensions;
    }
    for (0..mc.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        if (ds41_cfg.isKvSourceLayer(mc, l)) {
            const r = ds41_cfg.compressRatioAt(mc, l);
            if (r != 1 and r != 2) return error.UnsupportedModelDimensions;
        }
    }
}

pub fn validateRunnerConfig(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    return validateRunnerConfigEx(mc, allow_no_engram, .metal);
}

pub const RankKvState = struct {
    arena: VramArena,
    window_va: u64, // [n_layers, window_cap, kv_dim] f16
    main_kv_vas: [16]u64, // [owner][cap, kv_dim] f16
    index_k_vas: [16]u64, // [owner][cap, idx_dim] f16
    partial_kv_vas: [16]u64, // [owner][2, kv_dim] f16
    partial_gate_vas: [16]u64, // [owner][2, kv_dim] f16
    window_backup_va: u64, // [n_layers, MAX_VERIFY, kv_dim] f16
    verify_comp_kv_va: u64, // [n_owners, MAX_VERIFY, kv_dim] f16
    verify_comp_gate_va: u64, // [n_owners, MAX_VERIFY, kv_dim] f16
    owner_ratios: [16]u32,
};

pub const KvState = struct {
    ranks: [abi.HIX2_TP_MAX_WORLD]RankKvState = undefined,
    n_ranks: usize = 0,
    // Convenience aliases to rank 0 for single-GPU compatibility:
    arena: VramArena,
    window_va: u64,
    main_kv_vas: [16]u64,
    index_k_vas: [16]u64,
    partial_kv_vas: [16]u64,
    partial_gate_vas: [16]u64,
    window_backup_va: u64,
    verify_comp_kv_va: u64,
    verify_comp_gate_va: u64,
    owner_ratios: [16]u32,
    n_owners: usize,
    n_layers: u32,
    kv_stride_elems: u32,
    idx_stride_elems: u32,
    max_seq_len: u32,
    window_cap: u32,
    max_verify_tokens: u32,

    pub fn estimateBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        const kv_dim: usize = mc.head_dim; // 512
        const idx_dim: usize = mc.indexer_head_dim; // 128
        const win_cap: usize = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const win_bytes = @as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2;
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        const n_owners: usize = @max(@as(usize, mc.kv_source_layer_ids_len), 1);
        const backup_bytes = @as(usize, mc.num_hidden_layers) * max_v * kv_dim * 2 +
            n_owners * max_v * kv_dim * 2 * 2 + 1024;
        var comp_bytes: usize = 0;
        for (0..n_owners) |oi| {
            const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
            const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
            const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
            comp_bytes += cap * (kv_dim + idx_dim) * 2 + 4 * kv_dim * 2 + 1024;
        }
        return win_bytes + backup_bytes + comp_bytes + 1024 * 1024;
    }

    pub fn init(device: hal.DeviceHAL, mem_kind: hal.MemKind, mc: *const model_config.ModelConfig, rcfg: RunnerConfig) !KvState {
        return initEx(device, &.{0}, mem_kind, mc, rcfg);
    }

    pub fn initEx(
        device: hal.DeviceHAL,
        dev_indices: []const u32,
        mem_kind: hal.MemKind,
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
    ) !KvState {
        if (dev_indices.len == 0 or dev_indices.len > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;
        const total = estimateBytes(mc, rcfg);
        const kv_dim: usize = mc.head_dim;
        const idx_dim: usize = mc.indexer_head_dim;
        const win_cap: u32 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        const n_owners: usize = @min(@as(usize, @max(mc.kv_source_layer_ids_len, 1)), 16);

        var out: KvState = .{
            .n_ranks = 0,
            .arena = undefined,
            .window_va = 0,
            .main_kv_vas = @splat(0),
            .index_k_vas = @splat(0),
            .partial_kv_vas = @splat(0),
            .partial_gate_vas = @splat(0),
            .window_backup_va = 0,
            .verify_comp_kv_va = 0,
            .verify_comp_gate_va = 0,
            .owner_ratios = @splat(1),
            .n_owners = n_owners,
            .n_layers = mc.num_hidden_layers,
            .kv_stride_elems = @intCast(kv_dim),
            .idx_stride_elems = @intCast(idx_dim),
            .max_seq_len = rcfg.max_seq_len,
            .window_cap = win_cap,
            .max_verify_tokens = @intCast(max_v),
        };
        errdefer out.deinit(device);

        for (dev_indices, 0..) |dev_i, ri| {
            var arena = try VramArena.init(device, dev_i, total, mem_kind);
            errdefer arena.deinit(device);

            const win_s = try arena.alloc(@as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2, 256);
            const win_bk_s = try arena.alloc(@as(usize, mc.num_hidden_layers) * max_v * kv_dim * 2, 256);
            var main_vas: [16]u64 = @splat(0);
            var idx_vas: [16]u64 = @splat(0);
            var pkv_vas: [16]u64 = @splat(0);
            var pg_vas: [16]u64 = @splat(0);
            var owner_ratios: [16]u32 = @splat(1);
            for (0..n_owners) |oi| {
                const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
                const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
                owner_ratios[oi] = @intCast(ratio);
                const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
                main_vas[oi] = (try arena.alloc(cap * kv_dim * 2, 256)).va;
                idx_vas[oi] = (try arena.alloc(cap * idx_dim * 2, 256)).va;
                pkv_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
                pg_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
            }
            const vcomp_kv_s = try arena.alloc(n_owners * max_v * kv_dim * 2, 256);
            const vcomp_g_s = try arena.alloc(n_owners * max_v * kv_dim * 2, 256);

            out.ranks[ri] = .{
                .arena = arena,
                .window_va = win_s.va,
                .main_kv_vas = main_vas,
                .index_k_vas = idx_vas,
                .partial_kv_vas = pkv_vas,
                .partial_gate_vas = pg_vas,
                .window_backup_va = win_bk_s.va,
                .verify_comp_kv_va = vcomp_kv_s.va,
                .verify_comp_gate_va = vcomp_g_s.va,
                .owner_ratios = owner_ratios,
            };
            out.n_ranks += 1;
        }
        out.arena = out.ranks[0].arena;
        out.window_va = out.ranks[0].window_va;
        out.main_kv_vas = out.ranks[0].main_kv_vas;
        out.index_k_vas = out.ranks[0].index_k_vas;
        out.partial_kv_vas = out.ranks[0].partial_kv_vas;
        out.partial_gate_vas = out.ranks[0].partial_gate_vas;
        out.window_backup_va = out.ranks[0].window_backup_va;
        out.verify_comp_kv_va = out.ranks[0].verify_comp_kv_va;
        out.verify_comp_gate_va = out.ranks[0].verify_comp_gate_va;
        out.owner_ratios = out.ranks[0].owner_ratios;
        return out;
    }

    pub fn deinit(self: *KvState, device: hal.DeviceHAL) void {
        for (0..self.n_ranks) |ri| {
            self.ranks[ri].arena.deinit(device);
        }
        self.n_ranks = 0;
    }
};

const DecodePatch = struct {
    op_idx: u32 = 0,
    ka_off: u32,
    kind: enum {
        rope_pos,
        kv_copy_dst,
        kv_comp_out,
        kv_rmsnorm,
        kv_quant_x,
        kv_idx_wk_out,
        kv_dense_wk,
        kv_mxfp8_wk,
        kv_mxfp4_wk,
        kv_rope_idx,
        kv_rope_main,
        idx_score,
        idx_score_nax,
        idx_topk,
        sparse_mla_pos,
        sparse_mla_mqa_pos,
        win_store_pos,
    },
    owner: u8 = 0,
    row_delta: u8 = 0,
    ratio: u32 = 1,
    m_tokens: u32 = 1,
    seg_idx: u8 = 0,
};

const RankDecodeGraph = struct {
    segs: [3]?aql_graph.AqlGraph = .{ null, null, null },
    seg_slot_masks: [3]u32 = .{ 0, 0, 0 },
    seg_count: u8 = 0,
    patches: std.ArrayList(DecodePatch) = std.ArrayList(DecodePatch).empty,

    fn deinit(self: *RankDecodeGraph, allocator: std.mem.Allocator) void {
        for (&self.segs) |*sg| {
            if (sg.*) |*g| g.deinit();
            sg.* = null;
        }
        self.seg_slot_masks = .{ 0, 0, 0 };
        self.seg_count = 0;
        self.patches.deinit(allocator);
        self.patches = std.ArrayList(DecodePatch).empty;
    }
};

pub const EngramPrefetchHint = struct {
    tokens: []const u32,
    start_pos: u32,
    ngram_opt: ?*engram_mod.NgramHashState,
};

const PrefetchEngramState = struct {
    active: bool = false,
    kv_window_va: u64 = 0,
    start_pos: u32 = 0,
    m_tokens: usize = 0,
    first_tok: u32 = 0,
    last_tok: u32 = 0,
    buf_idx: u1 = 0,

    fn matches(self: *const PrefetchEngramState, kv_window_va: u64, start_pos: u32, tokens: []const u32) bool {
        return self.active and self.kv_window_va == kv_window_va and self.start_pos == start_pos and
            self.m_tokens == tokens.len and tokens.len > 0 and
            self.first_tok == tokens[0] and self.last_tok == tokens[tokens.len - 1];
    }
};

const DecodeParityGraph = struct {
    ranks: [abi.HIX2_TP_MAX_WORLD]RankDecodeGraph = @splat(.{}),
    n_ranks: usize = 0,

    fn deinit(self: *DecodeParityGraph, allocator: std.mem.Allocator) void {
        for (0..self.n_ranks) |ri| self.ranks[ri].deinit(allocator);
        self.n_ranks = 0;
    }
};

const KvDecodeGraphSet = struct {
    kv_window_va: u64 = 0,
    parity: [2]DecodeParityGraph = .{ .{}, .{} },

    fn deinit(self: *KvDecodeGraphSet, allocator: std.mem.Allocator) void {
        for (&self.parity) |*p| p.deinit(allocator);
        self.kv_window_va = 0;
    }
};

const KvVerifyGraphSet = struct {
    kv_window_va: u64 = 0,
    by_m: [mtp_mod.MAX_DRAFT_BLOCK + 2][2]DecodeParityGraph = @splat(.{ .{}, .{} }),

    fn deinit(self: *KvVerifyGraphSet, allocator: std.mem.Allocator) void {
        for (&self.by_m) |*pair| {
            for (pair) |*p| p.deinit(allocator);
        }
        self.kv_window_va = 0;
    }
};

pub const Ds41Kernels = struct {
    // Common DeepSeek-V4.1 kernels (identical symbols on Metal & RDNA)
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    mhc_gates: hal.KernelDesc,
    mhc_gates_p1: hal.KernelDesc,
    mhc_gates_p2: hal.KernelDesc,
    mhc_pre_mix: hal.KernelDesc,
    mhc_combine: hal.KernelDesc,
    mhc_collapse: hal.KernelDesc,
    rope_partial: hal.KernelDesc,
    kv_window_store: hal.KernelDesc,
    compress_pool: hal.KernelDesc,
    indexer_score: hal.KernelDesc,
    indexer_score_b8: hal.KernelDesc,
    indexer_score_bm32: ?hal.KernelDesc = null,
    indexer_topk: hal.KernelDesc,
    sparse_mla: hal.KernelDesc,
    sparse_mla_mqa8: ?hal.KernelDesc = null,
    copy_rows: hal.KernelDesc,
    strided_copy_2d: hal.KernelDesc,
    router: hal.KernelDesc,
    router_p1: hal.KernelDesc,
    router_p2: hal.KernelDesc,
    clamped_swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    dense_bf16_gemv: hal.KernelDesc,
    dense_bf16_gemm: ?hal.KernelDesc = null,
    argmax_f32: hal.KernelDesc,
    argmax_pair_f32: ?hal.KernelDesc = null,
    moe_bucket: hal.KernelDesc,
    ds41_ep_filter_routes: ?hal.KernelDesc = null,
    ds41_rmsnorm_fwht_i8: ?hal.KernelDesc = null,
    ds41_clamped_swiglu_fwht_i8: ?hal.KernelDesc = null,

    // Metal HI2 v6 kernels (loaded only on Metal)
    metal: ?test_ops.MetalKernels = null,

    // RDNA HI2 v6 kernels
    v5_fwht_quant: ?hal.KernelDesc = null,
    v5_fwht_quant_multirow: ?hal.KernelDesc = null,
    v6_gemv_a8: ?hal.KernelDesc = null,
    v6_gemv_a8_cta_sk4: ?hal.KernelDesc = null,
    v6_gemv_a8_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_m6: ?hal.KernelDesc = null,
    v6_gemv_a8_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_cid18_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid18_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid2_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid2_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid5_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid5_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid6_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid6_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid6_soa_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_plain8_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_plain8_soa_m8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm16: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64: ?hal.KernelDesc = null,
    v6_gemm_a8_bm32_bn128_plain8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_plain8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid18: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid2: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid5: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_soa: ?hal.KernelDesc = null,
    v6_gemm_a8_bm32_bn128_soa: ?hal.KernelDesc = null,
    v6_decode_i8_soa_coop: ?hal.KernelDesc = null,
    v6_decode_i8_nosoa: ?hal.KernelDesc = null,
    v6_pf_dot4_64x128x64: ?hal.KernelDesc = null,
    v6_pf_dot4_64x128x64_blk: ?hal.KernelDesc = null,
    qwen4_moe_sort_tiles_1cta: ?hal.KernelDesc = null,
    qwen4_moe_group_small_m: ?hal.KernelDesc = null,

    // RDNA MXFP4 / MXFP8 kernels
    mxfp4_gemv_f16: ?hal.KernelDesc = null,
    mxfp4_gemm_f16: ?hal.KernelDesc = null,
    mxfp4_gemm_64x128_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemv_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemm_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemm_16x128_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemm_32x128_f16: ?hal.KernelDesc = null,
    mxfp8_w8a16_gemv: ?hal.KernelDesc = null,
    mxfp8_w8a16_gemm: ?hal.KernelDesc = null,
    mxfp8_w8a16_gemm_64x128: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemv: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemm: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemm_16x128: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemm_32x128: ?hal.KernelDesc = null,
    mxfp_moe_sort_1cta: ?hal.KernelDesc = null,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
        is_metal: bool,
        qmode: weights_mod.QuantMode,
    ) !Ds41Kernels {
        const mhc_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_mhc.hsaco");
        const mla_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_sparse_mla.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_moe.hsaco");

        var out = Ds41Kernels{
            .embed_gather = try device.getKernel(mhc_mod, "hix2_ds41_embed_gather"),
            .rmsnorm = try device.getKernel(mhc_mod, "hix2_ds41_rmsnorm"),
            .mhc_gates = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates"),
            .mhc_gates_p1 = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p1"),
            .mhc_gates_p2 = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p2"),
            .mhc_pre_mix = try device.getKernel(mhc_mod, "hix2_ds41_mhc_pre_mix"),
            .mhc_combine = try device.getKernel(mhc_mod, "hix2_ds41_mhc_combine"),
            .mhc_collapse = try device.getKernel(mhc_mod, "hix2_ds41_mhc_collapse"),
            .rope_partial = try device.getKernel(mla_mod, "hix2_ds41_rope_partial"),
            .kv_window_store = try device.getKernel(mla_mod, "hix2_ds41_kv_window_store"),
            .compress_pool = try device.getKernel(mla_mod, "hix2_ds41_compress_pool"),
            .indexer_score = try device.getKernel(mla_mod, "hix2_ds41_indexer_score"),
            .indexer_score_b8 = try device.getKernel(mla_mod, "hix2_ds41_indexer_score_b8"),
            .indexer_score_bm32 = if (!is_metal) device.getKernel(mla_mod, "hix2_ds41_indexer_score_bm32") catch null else null,
            .indexer_topk = try device.getKernel(mla_mod, "hix2_ds41_indexer_topk"),
            .sparse_mla = try device.getKernel(mla_mod, "hix2_ds41_sparse_mla"),
            .sparse_mla_mqa8 = if (!is_metal) device.getKernel(mla_mod, "hix2_ds41_sparse_mla_mqa8") catch null else null,
            .copy_rows = try device.getKernel(mla_mod, "hix2_ds41_copy_rows"),
            .strided_copy_2d = try device.getKernel(mla_mod, "hix2_ds41_strided_copy_2d"),
            .router = try device.getKernel(moe_mod, "hix2_ds41_router"),
            .router_p1 = try device.getKernel(moe_mod, "hix2_ds41_router_p1"),
            .router_p2 = try device.getKernel(moe_mod, "hix2_ds41_router_p2"),
            .clamped_swiglu = try device.getKernel(moe_mod, "hix2_ds41_clamped_swiglu"),
            .moe_accum = try device.getKernel(moe_mod, "hix2_ds41_moe_accum"),
            .dense_bf16_gemv = try device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemv"),
            .dense_bf16_gemm = device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemm") catch null,
            .argmax_f32 = try device.getKernel(moe_mod, "hix2_ds41_argmax_f32"),
            .argmax_pair_f32 = if (!is_metal) device.getKernel(moe_mod, "hix2_ds41_argmax_pair_f32") catch null else null,
            .moe_bucket = try device.getKernel(moe_mod, "hix2_ds41_moe_bucket"),
            .ds41_ep_filter_routes = if (!is_metal) device.getKernel(moe_mod, "hix2_ds41_ep_filter_routes") catch null else null,
            .ds41_rmsnorm_fwht_i8 = if (!is_metal) device.getKernel(moe_mod, "hix2_ds41_rmsnorm_fwht_i8") catch null else null,
            .ds41_clamped_swiglu_fwht_i8 = if (!is_metal) device.getKernel(moe_mod, "hix2_ds41_clamped_swiglu_fwht_i8") catch null else null,
        };

        if (is_metal) {
            out.metal = try test_ops.MetalKernels.load(allocator, io, device, hsaco_dir);
            return out;
        }

        if (qmode == .hi2_v6) {
            const v5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco");
            const v6_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco");
            const qmoe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
            out.v5_fwht_quant = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8");
            out.v5_fwht_quant_multirow = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8_multirow");
            out.v6_gemv_a8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8");
            out.v6_gemv_a8_cta_sk4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cta_sk4");
            out.v6_gemv_a8_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m4");
            out.v6_gemv_a8_m6 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m6");
            out.v6_gemv_a8_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m8");
            out.v6_gemv_a8_grouped = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_grouped");
            out.v6_gemv_a8_cid18_soa_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid18_soa_m4");
            out.v6_gemv_a8_cid18_soa_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid18_soa_m8");
            out.v6_gemv_a8_cid2_soa_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid2_soa_m4");
            out.v6_gemv_a8_cid2_soa_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid2_soa_m8");
            out.v6_gemv_a8_cid5_soa_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid5_soa_m4");
            out.v6_gemv_a8_cid5_soa_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid5_soa_m8");
            out.v6_gemv_a8_cid6_soa_m4 = device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid6_soa_m4") catch null;
            out.v6_gemv_a8_cid6_soa_m8 = device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid6_soa_m8") catch null;
            out.v6_gemv_a8_cid6_soa_grouped = device.getKernel(v6_mod, "hix2_v6_gemv_a8_cid6_soa_grouped") catch null;
            out.v6_gemv_a8_plain8_soa_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_plain8_soa_m4");
            out.v6_gemv_a8_plain8_soa_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_plain8_soa_m8");
            out.v6_gemm_a8_bm16 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16");
            out.v6_gemm_a8_bm64 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64");
            out.v6_gemm_a8_bm32_bn128_plain8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm32_bn128_plain8");
            out.v6_gemm_a8_bm64_bn128_plain8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_plain8");
            out.v6_gemm_a8_bm64_bn128_cid18 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_cid18");
            out.v6_gemm_a8_bm64_bn128_cid2 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_cid2");
            out.v6_gemm_a8_bm64_bn128_cid5 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_cid5");
            out.v6_gemm_a8_bm64_bn128_soa = device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_soa") catch null;
            out.v6_gemm_a8_bm32_bn128_soa = device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm32_bn128_soa") catch null;
            out.v6_decode_i8_soa_coop = device.getKernel(v6_mod, "hix2_v6_decode_to_i8_soa_coop") catch null;
            out.v6_decode_i8_nosoa = device.getKernel(v6_mod, "hix2_v6_decode_to_i8_nosoa") catch null;
            out.v6_pf_dot4_64x128x64 = device.getKernel(v6_mod, "hix2_v6_pf_dot4_64x128x64") catch null;
            out.v6_pf_dot4_64x128x64_blk = device.getKernel(v6_mod, "hix2_v6_pf_dot4_64x128x64_blk") catch null;
            out.qwen4_moe_sort_tiles_1cta = try device.getKernel(qmoe_mod, "hix2_qwen4_moe_sort_tiles_1cta");
            out.qwen4_moe_group_small_m = try device.getKernel(qmoe_mod, "hix2_qwen4_moe_group_small_m");
        } else {
            const mxfp_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mxfp_gemm.hsaco");
            const m5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mistral5_ops.hsaco");
            out.mxfp4_gemv_f16 = try device.getKernel(mxfp_mod, "hix2_mxfp4_gemv_f16");
            out.mxfp4_gemm_f16 = try device.getKernel(mxfp_mod, "hix2_mxfp4_gemm_f16");
            out.mxfp4_gemm_64x128_f16 = device.getKernel(mxfp_mod, "hix2_mxfp4_gemm_64x128_f16") catch null;
            out.mxfp4_moe_gemv_f16 = try device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemv_f16");
            out.mxfp4_moe_gemm_f16 = try device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_f16");
            out.mxfp4_moe_gemm_16x128_f16 = device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_16x128_f16") catch null;
            out.mxfp4_moe_gemm_32x128_f16 = device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_32x128_f16") catch null;
            out.mxfp8_w8a16_gemv = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv");
            out.mxfp8_w8a16_gemm = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm");
            out.mxfp8_w8a16_gemm_64x128 = device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_64x128") catch null;
            out.mxfp8_moe_w8a16_gemv = try device.getKernel(mxfp_mod, "hix2_mxfp8_moe_w8a16_gemv");
            out.mxfp8_moe_w8a16_gemm = try device.getKernel(mxfp_mod, "hix2_mxfp8_moe_w8a16_gemm");
            out.mxfp8_moe_w8a16_gemm_16x128 = device.getKernel(mxfp_mod, "hix2_mxfp8_moe_w8a16_gemm_16x128") catch null;
            out.mxfp8_moe_w8a16_gemm_32x128 = device.getKernel(mxfp_mod, "hix2_mxfp8_moe_w8a16_gemm_32x128") catch null;
            out.mxfp_moe_sort_1cta = try device.getKernel(m5_mod, "hix2_mistral5_mxfp_moe_sort_1cta");
        }
        return out;
    }
};

pub const RankState = struct {
    rank: u32,
    dev_idx: u32,
    is_rdna2: bool,
    is_rdna3: bool,
    owns_q: bool,
    q: hal.QueueHandle,
    sig: hal.Signal,
    owns_sig: bool,
    sig_ptr: *hal.Signal,
    w: *weights_mod.DeepSeek41Weights,
    k: Ds41Kernels,
    remap_i32_k: ?hal.KernelDesc = null,
    mk_opt: ?mtp_mod.MtpKernels = null,
    engram_dequant_k: ?hal.KernelDesc = null,
    engram_gate_k: ?hal.KernelDesc = null,
    dspark_concat_taps_k: ?hal.KernelDesc = null,
    engram_arena: ?VramArena = null,
    engram_raw_q_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
    engram_raw_sc_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
    engram_emb_va: u64 = 0,
    engram_kv_va: u64 = 0,

    scratch_arena: VramArena,
    ids_s: VramSlice,
    res_va: u64,
    gates_va: u64,
    prev_gates_va: u64,
    mhc_part_va: u64,
    router_sc_va: u64,
    router_ch_va: u64,
    layer_in_va: u64,
    norm_out_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    x_i8_alt_va: u64,
    x_sc_alt_va: u64,
    w_i8_pf_va: u64,
    qr_va: u64,
    q_va: u64,
    kv_va: u64,
    q_idx_va: u64,
    w_idx_va: u64,
    scores_va: u64,
    cand_mask_va: u64,
    selected_slots: [16]u64,
    o_va: u64,
    mla_part_o_va: u64,
    mla_part_lse_va: u64,
    grouped_va: u64,
    delta_va: u64,
    comp_kv_tmp_va: u64,
    comp_gate_tmp_va: u64,
    eids_s: VramSlice,
    eweights_s: VramSlice,
    eids_offset: usize,
    eids_va: u64,
    eweights_va: u64,
    wave_eids_va: u64 = 0,
    wave_eweights_va: u64 = 0,
    moe_act_eids_va: u64,
    moe_act_offs_va: u64,
    moe_sorted_pairs_va: u64,
    moe_num_pad_va: u64,
    moe_chunks_va: u64,
    moe_slot_map_s: VramSlice,
    moe_sorted_ids_va: u64,
    moe_expert_ids_va: u64,
    moe_n_pad_va: u64,
    moe_cta_info_va: u64,
    moe_n_cta_va: u64,
    moe_groups_va: u64,
    moe_num_uniq_va: u64,
    gate_buf_va: u64,
    up_buf_va: u64,
    routed_out_va: u64,
    shared_out_va: u64,
    hidden_last_va: u64,
    logits_s: VramSlice,
    argmax_val_s: VramSlice,
    next_tok_s: VramSlice,
    host_wave_rids: []u32 = &.{},
    host_wave_wts: []f32 = &.{},
    host_uniq_eids: []u32 = &.{},
};

pub const Runner = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    is_metal: bool,
    rcfg: RunnerConfig,
    prof_phases: bool = false,
    m1_kernel_override: u8 = 0,
    ranks: []RankState,
    tp_group: ?tp_group_mod.TpGroup = null,
    tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    host_rids: []i32 = &.{},
    host_wts: []f32 = &.{},
    eids_host: []i32 = &.{},
    engram_row_ids_host: []u64 = &.{},
    engram_row_slot_stride: usize = 0,
    engram_async_slots: [2]AsyncEngramState = .{ .{}, .{} },
    prefetch_eng: PrefetchEngramState = .{},
    dspark_taps_va: u64 = 0,
    verify_logits_cap: usize = 1,

    // Kept for rank-0 scratch accounting compatibility
    scratch_arena: VramArena,
    decode_graphs: [8]KvDecodeGraphSet = @splat(.{}),
    next_graph_slot: usize = 0,
    verify_graphs: [4]KvVerifyGraphSet = @splat(.{}),
    next_verify_graph_slot: usize = 0,

    pub fn sharedInterDim(mc: *const model_config.ModelConfig) u32 {
        return if (mc.shared_expert_intermediate_size > 0) mc.shared_expert_intermediate_size else mc.intermediate_size;
    }

    pub fn maxCompressedLen(mc: *const model_config.ModelConfig, max_seq_len: u32) usize {
        var min_ratio: u32 = if (mc.kv_source_layer_ids_len > 0) std.math.maxInt(u32) else 1;
        if (mc.kv_source_layer_ids_len > 0) {
            for (0..mc.kv_source_layer_ids_len) |oi| {
                const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
                min_ratio = @min(min_ratio, @max(ds41_cfg.compressRatioAt(mc, lid), 1));
            }
        }
        return (max_seq_len + min_ratio - 1) / min_ratio + 8;
    }

    pub fn estimateScratchBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        return estimateScratchBytesEx(mc, rcfg, 1, 0, true, true, true, .hi2_v6);
    }

    pub fn estimateScratchBytesEx(
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
        tp_world: u32,
        tp_rank: u32,
        is_metal: bool,
        has_engram: bool,
        has_mtp: bool,
        quant_mode: weights_mod.QuantMode,
    ) usize {
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size; // 5120
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const plan = weights_mod.planTpSharding(mc, tp_world, tp_rank) catch weights_mod.TpShardPlan{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .n_heads_local = @max(@as(u32, 1), mc.num_attention_heads / @max(tp_world, 1)),
            .head_start = 0,
            .o_groups_local = @max(@as(u32, 1), ds41_cfg.oGroups(mc) / @max(tp_world, 1)),
            .o_group_start = 0,
            .shared_active = true,
            .shared_sharded = false,
            .shared_inter_local = sharedInterDim(mc),
            .shared_inter_start = 0,
            .moe_is_ep = false,
            .n_experts_local = @max(@as(u32, 1), mc.n_routed_experts),
            .moe_inter_local = mc.intermediate_size,
            .moe_inter_start = 0,
        };
        const n_heads_loc: usize = plan.n_heads_local;
        const o_groups_loc: usize = plan.o_groups_local;
        const o_tot_loc: usize = o_groups_loc * mc.o_lora_rank;
        const inter_loc: usize = plan.moe_inter_local;
        const sh_inter_loc: usize = plan.shared_inter_local;
        const o_grp: usize = @max(o_groups_loc, 1);
        const o_grp_in_sz: usize = (n_heads_loc * mc.head_dim) / o_grp;
        const max_k: usize = @max(h, @max(mc.q_lora_rank, @max(o_tot_loc, @max(inter_loc, sh_inter_loc))));
        const nax_k: usize = @max(h, @max(mc.q_lora_rank, @max(ds41_cfg.oTotalRank(mc), @max(mc.intermediate_size, sharedInterDim(mc)))));
        const x_i8_elems: usize = @max(tk * max_k, o_grp * o_grp_in_sz);
        const x_sc_slots: usize = @max(tk, o_grp);
        const w_i8_pf_bytes: usize = if (is_metal)
            @max(@as(usize, rcfg.nax_row_chunk) * nax_k, o_tot_loc * o_grp_in_sz)
        else
            2048 * nax_k;
        const gate_buf_bytes: usize = @max(m * tk * inter_loc, @max(@as(usize, 2), m) * sh_inter_loc) * 2;
        const up_buf_bytes: usize = @max(m * tk * inter_loc, m * sh_inter_loc) * 2;
        const max_pairs: usize = m * tk;
        const ne: usize = @max(@as(usize, mc.n_routed_experts), 1);
        const need_i8_act = (quant_mode == .hi2_v6);
        const max_comp_len = maxCompressedLen(mc, rcfg.max_seq_len);

        var tot: usize = 0;
        tot += m * 4 + 256; // ids
        tot += m * hc * h * 4 + 256; // res (f32: avoids FP16 65504 overflow on BOS/outliers)
        tot += m * 24 * 4 * 2 + 512; // gates + prev_gates
        tot += m * 64 * 25 * 4 + 512; // mhc_part
        tot += m * ne * 4 * 2 + 512; // router scores + choices
        tot += m * h * 4 + m * h * 2 * 3 + 1024; // layer_in (f32), norm_out, delta, shared_out
        if (need_i8_act) {
            tot += m * x_i8_elems + 256; // x_i8
            tot += m * x_sc_slots * 4 + 256; // x_sc
            tot += m * @max(mc.q_lora_rank, @max(inter_loc, sh_inter_loc)) + 256; // x_i8_alt
            tot += m * 4 + 256; // x_sc_alt
        }
        if (is_metal or need_i8_act) {
            tot += w_i8_pf_bytes + 256; // w_i8_pf
        }
        tot += m * mc.q_lora_rank * 2 + 256; // qr
        tot += m * n_heads_loc * mc.head_dim * 2 * 2 + 512; // q, o
        tot += m * mc.head_dim * 2 * 3 + 512; // kv, comp_kv_tmp, comp_gate_tmp
        const o_grp_in: usize = (n_heads_loc * mc.head_dim) / @max(o_groups_loc, 1);
        const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
        tot += m * q_idx_elems * 2 + 256; // q_idx
        tot += m * mc.indexer_n_heads * 2 + 256; // w_idx
        const idx_sub_m: usize = @min(m, indexer_sub_chunk);
        tot += idx_sub_m * max_comp_len * 4 + 256; // scores (sub-batched by indexer_sub_chunk)
        tot += m * max_comp_len + 256; // cand_mask (per-rank runner scratch, not per-slot KvState)
        tot += 16 * m * mc.indexer_budget * 4 + 4096; // selected_slots
        tot += m * o_tot_loc * 2 + 256; // grouped
        tot += m * tk * 4 * 4 + 1024; // eids, eweights, wave_eids, wave_eweights
        const max_moe_blocks: usize = @max(@as(usize, 512), (max_pairs + 512 * 32 + 3) / 4 + 64);
        const max_moe_chunks: usize = @max(ne, 512) + max_pairs / 64 + 64;
        tot += max_moe_blocks * 4 * 2 + 512 * 8 + (max_pairs + 512 * 32) * 4 + max_moe_chunks * 4 + @max(ne, 512) * 4 + 1024; // moe bucket/slot_map/chunk scratch
        tot += (max_pairs + ne * 32 + 64) * 4 + (max_pairs + ne + 64) * (4 + @sizeOf(abi.Hix2MoeCtaInfo)) + 128 * @sizeOf(abi.Hix2MoeUniqueGroup) + 2048; // RDNA MoE sort scratch
        tot += gate_buf_bytes + up_buf_bytes + 512; // gate_buf, up_buf
        tot += m * tk * h * 2 + 256; // routed_out
        tot += h * 2 + 256; // hidden_last
        const verify_cap: usize = if (has_mtp) mtp_mod.MAX_DRAFT_BLOCK + 1 else 1;
        const head_vocab_loc: usize = if (plan.head_sharded) mc.vocab_size / @max(tp_world, 1) else if (tp_rank == 0) mc.vocab_size else 0;
        if (head_vocab_loc > 0) {
            tot += verify_cap * h * 2 + 256; // hidden_last verify extension
            tot += verify_cap * head_vocab_loc * 4 + 256; // logits f32
            tot += verify_cap * 4 + 64; // argmax_val_s
        }
        if (tp_rank == 0 and has_mtp) {
            tot += m * @max(@as(usize, mc.dspark_target_layer_ids_len), 1) * h * 4 + 256; // dspark_taps (f32)
        }
        if (is_metal) {
            const mla_part_m: usize = @max(@as(usize, 8), mtp_mod.MAX_DRAFT_BLOCK + 1);
            tot += 16 * mla_part_m * n_heads_loc * @as(usize, mc.head_dim) * 4 + 256; // mla_part_o
            tot += 16 * mla_part_m * n_heads_loc * 8 + 256; // mla_part_lse
        }
        tot += verify_cap * 4 + 64 + 256; // next_tok
        if (has_engram) {
            const n_hash_cols: usize = (@max(mc.engram_max_ngram_size, 2) - 1) * @max(mc.engram_n_heads, 1);
            tot += m * n_hash_cols * @max(mc.engram_head_dim, 256) * 2 + 256; // engram_emb
            tot += m * (hc + 1) * h * 2 + 256; // engram_kv
        }
        return tot + 4 * 1024 * 1024;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        w: *weights_mod.DeepSeek41Weights,
        rcfg: RunnerConfig,
    ) !Runner {
        return initEx(allocator, io, device, null, &.{0}, q, sig, hsaco_dir, mem_kind, &.{w}, rcfg);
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
        w_ranks: []const *weights_mod.DeepSeek41Weights,
        rcfg: RunnerConfig,
    ) !Runner {
        if (dev_indices.len == 0 or dev_indices.len != w_ranks.len or dev_indices.len > abi.HIX2_TP_MAX_WORLD) {
            return error.UnsupportedTpWorld;
        }
        const backend_kind: hal.BackendKind = if (topo_opt) |tp| tp.backend else if (device.gfxTarget(dev_indices[0]) == hal.METAL_GFX_TARGET) .metal else .kfd_aql;
        const is_metal = (backend_kind == .metal);
        try validateRunnerConfigEx(&w_ranks[0].mc, rcfg.allow_no_engram, backend_kind);
        if (is_metal and dev_indices.len != 1) return error.UnsupportedTpWorld;

        const mc = &w_ranks[0].mc;
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size;
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const inter: usize = mc.intermediate_size;
        const sh_inter: usize = sharedInterDim(mc);
        const max_comp_len = maxCompressedLen(mc, rcfg.max_seq_len);
        const eids_host: []i32 = if (w_ranks[0].has_offloaded_moe)
            try allocator.alloc(i32, m * tk + @max(@as(usize, mc.n_routed_experts), 512))
        else
            &.{};
        errdefer if (eids_host.len > 0) allocator.free(eids_host);

        const verify_cap: usize = if (w_ranks[0].mtp != null) mtp_mod.MAX_DRAFT_BLOCK + 1 else 1;
        const res_elem_bytes: usize = 4;
        const ranks = try allocator.alloc(RankState, dev_indices.len);
        errdefer allocator.free(ranks);
        var inited_ranks: usize = 0;
        errdefer {
            for (ranks[0..inited_ranks]) |*rk| {
                if (rk.host_uniq_eids.len > 0) allocator.free(rk.host_uniq_eids);
                if (rk.host_wave_wts.len > 0) allocator.free(rk.host_wave_wts);
                if (rk.host_wave_rids.len > 0) allocator.free(rk.host_wave_rids);
                if (rk.engram_arena) |*ea| ea.deinit(device);
                rk.scratch_arena.deinit(device);
                if (rk.owns_sig) device.freeSignal(rk.dev_idx, rk.sig);
                if (rk.owns_q) device.destroyQueue(rk.q);
            }
        }

        var dspark_taps_va: u64 = 0;
        var max_engram_cols: usize = 0;
        var tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        for (dev_indices, w_ranks, 0..) |dev_i, w_r, ri| {
            const owns_q = (ri > 0 or q0_opt == null);
            const q = if (!owns_q) q0_opt.? else try device.createQueue(dev_i, .normal);
            errdefer if (owns_q) device.destroyQueue(q);

            const owns_sig = (ri > 0 or sig0_opt == null);
            var sig_val: hal.Signal = undefined;
            if (owns_sig) sig_val = try device.allocSignal(dev_i);
            errdefer if (owns_sig) device.freeSignal(dev_i, sig_val);

            const k = try Ds41Kernels.load(allocator, io, device, dev_i, hsaco_dir, is_metal, w_r.quant_mode);
            var rk_mk_opt: ?mtp_mod.MtpKernels = null;
            var rk_remap_i32_k: ?hal.KernelDesc = null;
            var rk_engram_dequant_k: ?hal.KernelDesc = null;
            var rk_engram_gate_k: ?hal.KernelDesc = null;
            var rk_dspark_concat_taps_k: ?hal.KernelDesc = null;
            const need_dspark_taps = (ri == 0 and w_r.mtp != null);
            if ((is_metal and w_r.mc.quant_format.isMxfp()) or w_r.has_offloaded_moe or w_r.engram != null or need_dspark_taps) {
                rk_mk_opt = try mtp_mod.MtpKernels.load(allocator, io, device, dev_i, hsaco_dir);
                if (w_r.has_offloaded_moe or w_r.engram != null or need_dspark_taps) {
                    const em_mod = try device.loadHsacoFile(allocator, io, dev_i, hsaco_dir, "dsv41_engram_mtp.hsaco");
                    if (w_r.has_offloaded_moe) {
                        rk_remap_i32_k = device.getKernel(em_mod, "hix2_ds41_remap_i32") catch null;
                    }
                    if (w_r.engram != null) {
                        rk_engram_dequant_k = try device.getKernel(em_mod, "hix2_ds41_engram_dequant_f8_to_f16");
                        rk_engram_gate_k = try device.getKernel(em_mod, "hix2_ds41_engram_gate_add");
                    }
                    if (need_dspark_taps) {
                        rk_dspark_concat_taps_k = try device.getKernel(em_mod, "hix2_ds41_dspark_concat_taps");
                    }
                }
            }
            const scratch_bytes = estimateScratchBytesEx(
                &w_r.mc,
                rcfg,
                @intCast(w_ranks.len),
                @intCast(ri),
                is_metal,
                w_r.engram != null,
                w_r.mtp != null,
                w_r.quant_mode,
            );
            const plan_r = w_r.tp_plan;
            const n_heads_loc: usize = plan_r.n_heads_local;
            const o_groups_loc: usize = plan_r.o_groups_local;
            const o_tot_loc: usize = o_groups_loc * w_r.mc.o_lora_rank;
            const inter_loc: usize = plan_r.moe_inter_local;
            const sh_inter_loc: usize = plan_r.shared_inter_local;
            const need_i8_act = (w_r.quant_mode == .hi2_v6);
            const max_k_act: usize = @max(h, @max(mc.q_lora_rank, @max(o_tot_loc, @max(inter_loc, sh_inter_loc))));
            const nax_k: usize = @max(h, @max(mc.q_lora_rank, @max(ds41_cfg.oTotalRank(mc), @max(inter, sh_inter))));
            const gate_buf_bytes: usize = @max(m * tk * inter_loc, @max(@as(usize, 2), m) * sh_inter_loc) * 2;
            const up_buf_bytes: usize = @max(m * tk * inter_loc, m * sh_inter_loc) * 2;

            var arena = try VramArena.init(device, dev_i, scratch_bytes, mem_kind);
            errdefer arena.deinit(device);

            const ids_s = try arena.alloc(m * 4, 256);
            const res_va = (try arena.alloc(m * hc * h * res_elem_bytes, 256)).va;
            const gates_va = (try arena.alloc(m * 24 * 4, 256)).va;
            const prev_gates_va = (try arena.alloc(m * 24 * 4, 256)).va;
            const mhc_part_va = (try arena.alloc(m * 64 * 25 * 4, 256)).va;
            const router_sc_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
            const router_ch_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
            const layer_in_va = (try arena.alloc(m * h * res_elem_bytes, 256)).va;
            const norm_out_va = (try arena.alloc(m * h * 2, 256)).va;
            const o_grp_in: usize = (n_heads_loc * mc.head_dim) / @max(o_groups_loc, 1);
            const x_i8_elems: usize = @max(tk * max_k_act, @max(o_groups_loc, 1) * o_grp_in);
            const x_sc_slots: usize = @max(tk, @max(o_groups_loc, 1));
            const w_i8_pf_bytes: usize = if (is_metal)
                @max(@as(usize, rcfg.nax_row_chunk) * nax_k, o_tot_loc * o_grp_in)
            else
                2048 * nax_k;
            const x_i8_va: u64 = if (need_i8_act) (try arena.alloc(m * x_i8_elems, 256)).va else 0;
            const x_sc_va: u64 = if (need_i8_act) (try arena.alloc(m * x_sc_slots * 4, 256)).va else 0;
            const x_i8_alt_va: u64 = if (need_i8_act) (try arena.alloc(m * @max(mc.q_lora_rank, @max(inter_loc, sh_inter_loc)), 256)).va else 0;
            const x_sc_alt_va: u64 = if (need_i8_act) (try arena.alloc(m * 4, 256)).va else 0;
            const w_i8_pf_va: u64 = if (is_metal or need_i8_act) (try arena.alloc(w_i8_pf_bytes, 256)).va else 0;
            const qr_va = (try arena.alloc(m * mc.q_lora_rank * 2, 256)).va;
            const q_va = (try arena.alloc(m * n_heads_loc * mc.head_dim * 2, 256)).va;
            const kv_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
            const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
            const q_idx_va = (try arena.alloc(m * q_idx_elems * 2, 256)).va;
            const w_idx_va = (try arena.alloc(m * mc.indexer_n_heads * 2, 256)).va;
            const idx_sub_m: usize = @min(m, indexer_sub_chunk);
            const scores_va = (try arena.alloc(idx_sub_m * max_comp_len * 4, 256)).va;
            const cand_mask_va = (try arena.alloc(m * max_comp_len, 256)).va;
            var selected_slots: [16]u64 = undefined;
            for (&selected_slots) |*slot| {
                slot.* = (try arena.alloc(m * mc.indexer_budget * 4, 256)).va;
            }
            const o_va = (try arena.alloc(m * n_heads_loc * mc.head_dim * 2, 256)).va;
            const mla_part_m: usize = @max(@as(usize, 8), mtp_mod.MAX_DRAFT_BLOCK + 1);
            const mla_part_o_va: u64 = if (is_metal) (try arena.alloc(@as(usize, 16) * mla_part_m * n_heads_loc * mc.head_dim * 4, 256)).va else 0;
            const mla_part_lse_va: u64 = if (is_metal) (try arena.alloc(@as(usize, 16) * mla_part_m * n_heads_loc * 8, 256)).va else 0;
            const grouped_va = (try arena.alloc(m * o_tot_loc * 2, 256)).va;
            const delta_va = (try arena.alloc(m * h * 2, 256)).va;
            const comp_kv_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
            const comp_gate_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
            const eids_s = try arena.alloc(m * tk * 4, 256);
            const eweights_s = try arena.alloc(m * tk * 4, 256);
            const wave_eids_va = (try arena.alloc(m * tk * 4, 256)).va;
            const wave_eweights_va = (try arena.alloc(m * tk * 4, 256)).va;
            const max_moe_blocks: usize = @max(@as(usize, 512), (m * tk + 512 * 32 + 3) / 4 + 64);
            const moe_act_eids_va = (try arena.alloc(max_moe_blocks * 4, 256)).va;
            const moe_act_offs_va = (try arena.alloc(512 * 8, 256)).va;
            const moe_sorted_pairs_va = (try arena.alloc((m * tk + 512 * 32) * 4, 256)).va;
            const moe_num_pad_va = (try arena.alloc(64, 64)).va;
            const max_moe_chunks: usize = @max(@as(usize, mc.n_routed_experts), 512) + (m * tk) / 64 + 64;
            const moe_chunks_va = (try arena.alloc(max_moe_chunks * 4, 256)).va;
            const moe_slot_map_s = try arena.alloc(@max(@as(usize, mc.n_routed_experts), 512) * 4, 256);
            const ne_l: usize = @max(@as(usize, mc.n_routed_experts), 1);
            const max_pairs = m * tk;
            const moe_sorted_ids_va = (try arena.alloc((max_pairs + ne_l * 32 + 64) * 4, 256)).va;
            const moe_expert_ids_va = (try arena.alloc((max_pairs + ne_l + 64) * 4, 256)).va;
            const moe_n_pad_va = (try arena.alloc(64, 64)).va;
            const moe_cta_info_va = (try arena.alloc((max_pairs + ne_l + 64) * @sizeOf(abi.Hix2MoeCtaInfo), 256)).va;
            const moe_n_cta_va = (try arena.alloc(64, 64)).va;
            const moe_groups_va = (try arena.alloc(128 * @sizeOf(abi.Hix2MoeUniqueGroup), 256)).va;
            const moe_num_uniq_va = (try arena.alloc(64, 64)).va;
            const gate_buf_va = (try arena.alloc(gate_buf_bytes, 256)).va;
            const up_buf_va = (try arena.alloc(up_buf_bytes, 256)).va;
            const routed_out_va = (try arena.alloc(m * tk * h * 2, 256)).va;
            const shared_out_va = (try arena.alloc(m * h * 2, 256)).va;
            const head_vocab_loc: usize = w_r.tp_plan.head_vocab_local;
            const hidden_last_va = (try arena.alloc((if (head_vocab_loc > 0) verify_cap else 1) * h * 2, 256)).va;
            const logits_s: VramSlice = if (head_vocab_loc > 0) try arena.alloc(verify_cap * head_vocab_loc * 4, 256) else .{ .va = 0, .offset = 0, .size = 0 };
            const argmax_val_s: VramSlice = if (head_vocab_loc > 0) try arena.alloc(verify_cap * 4 + 64, 64) else .{ .va = 0, .offset = 0, .size = 0 };
            const next_tok_s = try arena.alloc(verify_cap * 4 + 64, 64);

            if (ri == 0) {
                if (w_r.mtp) |*mw| {
                    dspark_taps_va = (try arena.alloc(m * mw.n_taps * h * 4, 256)).va;
                }
            }

            var engram_arena: ?VramArena = null;
            errdefer if (engram_arena) |*ea| ea.deinit(device);
            var engram_raw_q_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
            var engram_raw_sc_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
            var engram_emb_va: u64 = 0;
            var engram_kv_va: u64 = 0;
            if (w_r.engram) |*er| {
                var stage_bytes: usize = 4096;
                var max_wkv_k: usize = 0;
                var max_cols: usize = 1;
                for (0..er.layout.n_layers) |es| {
                    const tbl = er.nvme.tables[es].?;
                    const n_cols = er.layout.layers[es].n_hash_cols;
                    max_cols = @max(max_cols, n_cols);
                    max_wkv_k = @max(max_wkv_k, n_cols * tbl.head_dim);
                    stage_bytes += (m * n_cols * tbl.head_dim + m * n_cols * tbl.n_scales + 1024) * 2;
                }
                max_engram_cols = @max(max_engram_cols, max_cols);
                const stage_kind: hal.MemKind = if (is_metal) .host_gpu_cached else .host_pinned;
                var ea = try VramArena.init(device, dev_i, stage_bytes, stage_kind);
                errdefer ea.deinit(device);
                for (0..2) |bi| {
                    for (0..er.layout.n_layers) |es| {
                        const tbl = er.nvme.tables[es].?;
                        const n_cols = er.layout.layers[es].n_hash_cols;
                        engram_raw_q_s[bi][es] = try ea.alloc(m * n_cols * tbl.head_dim, 256);
                        engram_raw_sc_s[bi][es] = try ea.alloc(m * n_cols * tbl.n_scales, 256);
                    }
                }
                engram_emb_va = (try arena.alloc(m * max_wkv_k * 2, 256)).va;
                engram_kv_va = (try arena.alloc(m * (hc + 1) * h * 2, 256)).va;
                engram_arena = ea;
            }

            const max_p = m * tk;
            const rk_wave_rids = try allocator.alloc(u32, max_p);
            errdefer allocator.free(rk_wave_rids);
            const rk_wave_wts = try allocator.alloc(f32, max_p);
            errdefer allocator.free(rk_wave_wts);
            const rk_uniq_eids = try allocator.alloc(u32, max_p);
            errdefer allocator.free(rk_uniq_eids);

            const fam = if (is_metal) arch_spec.ArchFamily.rdna2 else arch_spec.specForGfxTarget(device.gfxTarget(dev_i)).family;
            ranks[ri] = .{
                .rank = @intCast(ri),
                .dev_idx = dev_i,
                .is_rdna2 = (!is_metal and fam == .rdna2),
                .is_rdna3 = (!is_metal and (fam == .rdna3 or fam == .rdna4)),
                .owns_q = owns_q,
                .q = q,
                .sig = sig_val,
                .owns_sig = owns_sig,
                .sig_ptr = undefined,
                .w = w_r,
                .k = k,
                .remap_i32_k = rk_remap_i32_k,
                .mk_opt = rk_mk_opt,
                .engram_dequant_k = rk_engram_dequant_k,
                .engram_gate_k = rk_engram_gate_k,
                .dspark_concat_taps_k = rk_dspark_concat_taps_k,
                .engram_arena = engram_arena,
                .engram_raw_q_s = engram_raw_q_s,
                .engram_raw_sc_s = engram_raw_sc_s,
                .engram_emb_va = engram_emb_va,
                .engram_kv_va = engram_kv_va,
                .scratch_arena = arena,
                .ids_s = ids_s,
                .res_va = res_va,
                .gates_va = gates_va,
                .prev_gates_va = prev_gates_va,
                .mhc_part_va = mhc_part_va,
                .router_sc_va = router_sc_va,
                .router_ch_va = router_ch_va,
                .layer_in_va = layer_in_va,
                .norm_out_va = norm_out_va,
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_i8_alt_va = x_i8_alt_va,
                .x_sc_alt_va = x_sc_alt_va,
                .w_i8_pf_va = w_i8_pf_va,
                .qr_va = qr_va,
                .q_va = q_va,
                .kv_va = kv_va,
                .q_idx_va = q_idx_va,
                .w_idx_va = w_idx_va,
                .scores_va = scores_va,
                .cand_mask_va = cand_mask_va,
                .selected_slots = selected_slots,
                .o_va = o_va,
                .mla_part_o_va = mla_part_o_va,
                .mla_part_lse_va = mla_part_lse_va,
                .grouped_va = grouped_va,
                .delta_va = delta_va,
                .comp_kv_tmp_va = comp_kv_tmp_va,
                .comp_gate_tmp_va = comp_gate_tmp_va,
                .eids_s = eids_s,
                .eweights_s = eweights_s,
                .eids_offset = eids_s.offset,
                .eids_va = eids_s.va,
                .eweights_va = eweights_s.va,
                .wave_eids_va = wave_eids_va,
                .wave_eweights_va = wave_eweights_va,
                .moe_act_eids_va = moe_act_eids_va,
                .moe_act_offs_va = moe_act_offs_va,
                .moe_sorted_pairs_va = moe_sorted_pairs_va,
                .moe_num_pad_va = moe_num_pad_va,
                .moe_chunks_va = moe_chunks_va,
                .moe_slot_map_s = moe_slot_map_s,
                .moe_sorted_ids_va = moe_sorted_ids_va,
                .moe_expert_ids_va = moe_expert_ids_va,
                .moe_n_pad_va = moe_n_pad_va,
                .moe_cta_info_va = moe_cta_info_va,
                .moe_n_cta_va = moe_n_cta_va,
                .moe_groups_va = moe_groups_va,
                .moe_num_uniq_va = moe_num_uniq_va,
                .gate_buf_va = gate_buf_va,
                .up_buf_va = up_buf_va,
                .routed_out_va = routed_out_va,
                .shared_out_va = shared_out_va,
                .hidden_last_va = hidden_last_va,
                .logits_s = logits_s,
                .argmax_val_s = argmax_val_s,
                .next_tok_s = next_tok_s,
                .host_wave_rids = rk_wave_rids,
                .host_wave_wts = rk_wave_wts,
                .host_uniq_eids = rk_uniq_eids,
            };
            tp_queues[ri] = q;
            inited_ranks += 1;
        }
        for (ranks) |*rk| {
            rk.sig_ptr = if (rk.owns_sig) &rk.sig else sig0_opt.?;
        }

        var tp_group: ?tp_group_mod.TpGroup = null;
        if (dev_indices.len > 1) {
            const topo = topo_opt orelse return error.MissingTopologyInfo;
            const tp_bytes = m * h * 2 + 4096;
            tp_group = try tp_group_mod.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, dev_indices, tp_bytes);
        }
        errdefer if (tp_group) |*tp| tp.deinit();

        const max_p = m * tk;
        const host_rids = try allocator.alloc(i32, max_p);
        errdefer allocator.free(host_rids);
        const host_wts = try allocator.alloc(f32, max_p);
        errdefer allocator.free(host_wts);
        const engram_row_slot_stride: usize = if (max_engram_cols > 0) m * max_engram_cols else 0;
        const engram_row_ids_host: []u64 = if (engram_row_slot_stride > 0)
            try allocator.alloc(u64, 2 * engram_mod.MAX_ENGRAM_LAYERS * engram_row_slot_stride)
        else
            &.{};
        errdefer if (engram_row_ids_host.len > 0) allocator.free(engram_row_ids_host);

        const prof_phases = if (std.c.getenv("HIX2_DSV41_PHASE_PROF")) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else
            false;
        const m1_ov: u8 = if (std.c.getenv("HIX2_DSV41_M1")) |raw| blk_ov: {
            const s = std.mem.sliceTo(raw, 0);
            if (std.mem.eql(u8, s, "sk16")) break :blk_ov 1;
            if (std.mem.eql(u8, s, "sk16_h4")) break :blk_ov 2;
            if (std.mem.eql(u8, s, "c32_h4")) break :blk_ov 3;
            break :blk_ov 0;
        } else 0;

        return .{
            .allocator = allocator,
            .io = io,
            .device = device,
            .is_metal = is_metal,
            .rcfg = rcfg,
            .prof_phases = prof_phases,
            .m1_kernel_override = m1_ov,
            .ranks = ranks,
            .tp_group = tp_group,
            .tp_queues = tp_queues,
            .host_rids = host_rids,
            .host_wts = host_wts,
            .eids_host = eids_host,
            .engram_row_ids_host = engram_row_ids_host,
            .engram_row_slot_stride = engram_row_slot_stride,
            .dspark_taps_va = dspark_taps_va,
            .verify_logits_cap = verify_cap,
            .scratch_arena = ranks[0].scratch_arena,
        };
    }

    pub fn deinit(self: *Runner) void {
        self.cancelPrefetchEngram();
        for (&self.engram_async_slots) |*st| st.join();
        for (&self.decode_graphs) |*gs| gs.deinit(self.allocator);
        for (&self.verify_graphs) |*gs| gs.deinit(self.allocator);
        if (self.eids_host.len > 0) self.allocator.free(self.eids_host);
        if (self.engram_row_ids_host.len > 0) self.allocator.free(self.engram_row_ids_host);
        if (self.tp_group) |*tp| tp.deinit();
        self.allocator.free(self.host_wts);
        self.allocator.free(self.host_rids);
        for (self.ranks) |*rk| {
            if (rk.host_uniq_eids.len > 0) self.allocator.free(rk.host_uniq_eids);
            if (rk.host_wave_wts.len > 0) self.allocator.free(rk.host_wave_wts);
            if (rk.host_wave_rids.len > 0) self.allocator.free(rk.host_wave_rids);
            if (rk.engram_arena) |*ea| ea.deinit(self.device);
            rk.scratch_arena.deinit(self.device);
            if (rk.owns_sig) self.device.freeSignal(rk.dev_idx, rk.sig);
            if (rk.owns_q) self.device.destroyQueue(rk.q);
        }
        self.allocator.free(self.ranks);
    }

    pub fn baseKernels(self: *const Runner) mtp_mod.BaseDs41Kernels {
        const rk0 = &self.ranks[0];
        return .{
            .embed_gather = rk0.k.embed_gather,
            .rmsnorm = rk0.k.rmsnorm,
            .mhc_gates_p1 = rk0.k.mhc_gates_p1,
            .mhc_gates_p2 = rk0.k.mhc_gates_p2,
            .mhc_pre_mix = rk0.k.mhc_pre_mix,
            .mhc_combine = rk0.k.mhc_combine,
            .mhc_collapse = rk0.k.mhc_collapse,
            .rope_partial = rk0.k.rope_partial,
            .strided_copy_2d = rk0.k.strided_copy_2d,
            .copy_rows = rk0.k.copy_rows,
            .router_p1 = rk0.k.router_p1,
            .router_p2 = rk0.k.router_p2,
            .clamped_swiglu = rk0.k.clamped_swiglu,
            .moe_accum = rk0.k.moe_accum,
            .dense_bf16_gemv = rk0.k.dense_bf16_gemv,
            .argmax_f32 = rk0.k.argmax_f32,
        };
    }

    const AsyncEngramState = struct {
        er: *engram_mod.EngramRuntimeData = undefined,
        ea_host: [*]u8 = undefined,
        raw_q_s: [engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
        raw_sc_s: [engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
        n_ranks: usize = 1,
        rank_ea_hosts: [abi.HIX2_TP_MAX_WORLD]?[*]u8 = @splat(null),
        rank_raw_q_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
        rank_raw_sc_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
        row_ids_base: [*]u64 = undefined,
        slot_stride: usize = 0,
        m_tokens: usize = 0,
        ready: [engram_mod.MAX_ENGRAM_LAYERS]std.atomic.Value(bool) = @splat(std.atomic.Value(bool).init(false)),
        err: ?anyerror = null,
        thread: ?std.Thread = null,

        fn run(st: *@This()) void {
            for (0..st.er.layout.n_layers) |es| {
                const tbl = st.er.nvme.tables[es] orelse {
                    st.err = error.MissingEngramWeights;
                    st.markRemainingReady(es);
                    return;
                };
                const n_cols = st.er.layout.layers[es].n_hash_cols;
                const row_ids = st.row_ids_base[es * st.slot_stride .. es * st.slot_stride + st.m_tokens * n_cols];
                const q_buf = st.ea_host + st.raw_q_s[es].offset;
                const sc_buf = st.ea_host + st.raw_sc_s[es].offset;
                const q_bytes = st.m_tokens * n_cols * tbl.head_dim;
                const sc_bytes = st.m_tokens * n_cols * tbl.n_scales;
                st.er.nvme.gatherRows(es, row_ids, q_buf[0..q_bytes], sc_buf[0..sc_bytes]) catch |e| {
                    st.err = e;
                    st.markRemainingReady(es);
                    return;
                };
                for (1..st.n_ranks) |ri| {
                    if (st.rank_ea_hosts[ri]) |dst_host| {
                        @memcpy((dst_host + st.rank_raw_q_s[ri][es].offset)[0..q_bytes], q_buf[0..q_bytes]);
                        @memcpy((dst_host + st.rank_raw_sc_s[ri][es].offset)[0..sc_bytes], sc_buf[0..sc_bytes]);
                    }
                }
                st.ready[es].store(true, .release);
            }
        }

        fn markRemainingReady(st: *@This(), from_es: usize) void {
            for (from_es..st.er.layout.n_layers) |es| st.ready[es].store(true, .release);
        }

        fn waitSlot(st: *const @This(), es: usize) !void {
            while (!st.ready[es].load(.acquire)) std.Thread.yield() catch {};
            if (st.err) |e| return e;
        }

        fn join(st: *@This()) void {
            if (st.thread) |th| {
                th.join();
                st.thread = null;
            }
        }
    };

    fn cancelPrefetchEngram(self: *Runner) void {
        if (self.prefetch_eng.active) {
            self.engram_async_slots[self.prefetch_eng.buf_idx].join();
            self.prefetch_eng.active = false;
        }
    }

    fn startEngramAsync(
        self: *Runner,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        buf_idx: u1,
        out_state: *AsyncEngramState,
    ) !bool {
        if (self.rcfg.allow_no_engram) return false;
        const rk0 = &self.ranks[0];
        const er = if (rk0.w.engram) |*e| e else return false;
        out_state.join();
        var tmp_ng: engram_mod.NgramHashState = undefined;
        var ng: *engram_mod.NgramHashState = undefined;
        var own_ng = false;
        if (ngram_opt) |ext_ng| {
            ng = ext_ng;
        } else {
            tmp_ng = engram_mod.NgramHashState.init(self.allocator);
            own_ng = true;
            ng = &tmp_ng;
        }
        defer if (own_ng) tmp_ng.deinit();

        const hash_start: u32 = if (own_ng) 0 else start_pos;
        const m_tokens = tokens.len;
        const ea = rk0.engram_arena orelse return error.MissingHostPtr;
        const ea_host = ea.buf.host_ptr orelse return error.MissingHostPtr;
        const slot_stride = self.engram_row_slot_stride;
        const row_base_off = @as(usize, buf_idx) * er.layout.n_layers * slot_stride;
        for (0..er.layout.n_layers) |es| {
            const n_cols = er.layout.layers[es].n_hash_cols;
            const row_ids = self.engram_row_ids_host[row_base_off + es * slot_stride ..][0 .. m_tokens * n_cols];
            try ng.computeLayerHashes(&er.layout, &er.tmap, tokens, hash_start, null, es, row_ids);
        }
        var rank_ea_hosts: [abi.HIX2_TP_MAX_WORLD]?[*]u8 = @splat(null);
        var rank_raw_q_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
        var rank_raw_sc_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
        for (self.ranks[1..], 1..) |*rk, ri| {
            const ea_r = rk.engram_arena orelse return error.MissingHostPtr;
            rank_ea_hosts[ri] = ea_r.buf.host_ptr orelse return error.MissingHostPtr;
            rank_raw_q_s[ri] = rk.engram_raw_q_s[buf_idx];
            rank_raw_sc_s[ri] = rk.engram_raw_sc_s[buf_idx];
        }
        out_state.* = .{
            .er = er,
            .ea_host = ea_host,
            .raw_q_s = rk0.engram_raw_q_s[buf_idx],
            .raw_sc_s = rk0.engram_raw_sc_s[buf_idx],
            .n_ranks = self.ranks.len,
            .rank_ea_hosts = rank_ea_hosts,
            .rank_raw_q_s = rank_raw_q_s,
            .rank_raw_sc_s = rank_raw_sc_s,
            .row_ids_base = self.engram_row_ids_host[row_base_off..].ptr,
            .slot_stride = slot_stride,
            .m_tokens = m_tokens,
        };
        out_state.thread = try std.Thread.spawn(.{}, AsyncEngramState.run, .{out_state});
        return true;
    }

    fn startPrefetchEngram(
        self: *Runner,
        kv: *const KvState,
        hint: EngramPrefetchHint,
        buf_idx: u1,
    ) !void {
        const rk0 = &self.ranks[0];
        if (hint.tokens.len == 0 or hint.tokens.len > self.rcfg.max_chunk) return;
        if (rk0.w.has_offloaded_moe or self.prof_phases or self.rcfg.allow_no_engram or rk0.w.engram == null) return;
        self.cancelPrefetchEngram();
        if (try self.startEngramAsync(hint.tokens, hint.start_pos, hint.ngram_opt, buf_idx, &self.engram_async_slots[buf_idx])) {
            self.prefetch_eng = .{
                .active = true,
                .kv_window_va = kv.window_va,
                .start_pos = hint.start_pos,
                .m_tokens = hint.tokens.len,
                .first_tok = hint.tokens[0],
                .last_tok = hint.tokens[hint.tokens.len - 1],
                .buf_idx = buf_idx,
            };
        }
    }

    fn prepareEngram(
        self: *Runner,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
    ) !void {
        if (self.rcfg.allow_no_engram) return;
        const rk0 = &self.ranks[0];
        const er = if (rk0.w.engram) |*e| e else return;
        var tmp_ng: engram_mod.NgramHashState = undefined;
        var ng: *engram_mod.NgramHashState = undefined;
        var own_ng = false;
        if (ngram_opt) |ext_ng| {
            ng = ext_ng;
        } else {
            tmp_ng = engram_mod.NgramHashState.init(self.allocator);
            own_ng = true;
            ng = &tmp_ng;
        }
        defer if (own_ng) tmp_ng.deinit();

        const hash_start: u32 = if (own_ng) 0 else start_pos;
        const m_tokens = tokens.len;
        const ea0 = rk0.engram_arena orelse return error.MissingHostPtr;
        const ea0_host = ea0.buf.host_ptr orelse return error.MissingHostPtr;
        for (0..er.layout.n_layers) |es| {
            const tbl = er.nvme.tables[es] orelse return error.MissingEngramWeights;
            const n_cols = er.layout.layers[es].n_hash_cols;
            const row_ids = self.engram_row_ids_host[0 .. m_tokens * n_cols];
            try ng.computeLayerHashes(&er.layout, &er.tmap, tokens, hash_start, null, es, row_ids);
            const q_buf = ea0_host + rk0.engram_raw_q_s[0][es].offset;
            const sc_buf = ea0_host + rk0.engram_raw_sc_s[0][es].offset;
            const q_bytes = m_tokens * n_cols * tbl.head_dim;
            const sc_bytes = m_tokens * n_cols * tbl.n_scales;
            try er.nvme.gatherRows(es, row_ids, q_buf[0..q_bytes], sc_buf[0..sc_bytes]);
            for (self.ranks[1..]) |*rk| {
                const ea = rk.engram_arena orelse return error.MissingHostPtr;
                const ea_host = ea.buf.host_ptr orelse return error.MissingHostPtr;
                @memcpy((ea_host + rk.engram_raw_q_s[0][es].offset)[0..q_bytes], q_buf[0..q_bytes]);
                @memcpy((ea_host + rk.engram_raw_sc_s[0][es].offset)[0..sc_bytes], sc_buf[0..sc_bytes]);
            }
        }
    }

    fn copyWindowRange(
        self: *const Runner,
        rk: *const RankState,
        src_va: u64,
        src_stride: u32,
        dst_va: u64,
        dst_stride: u32,
        n_layers: u32,
        n_elems: u32,
    ) !void {
        const tot = n_layers * n_elems;
        if (tot == 0) return;
        try self.sub(rk, rk.k.strided_copy_2d, .{ (tot + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
            .src_va = src_va,
            .dst_va = dst_va,
            .m_tokens = n_layers,
            .width = n_elems,
            .src_stride = src_stride,
            .dst_stride = dst_stride,
        });
    }

    fn saveVerifyBackup(self: *const Runner, kv: *const KvState, start_pos: u32, m_tokens: u32) !void {
        const hd = kv.kv_stride_elems;
        const win_cap = kv.window_cap;
        const s0 = start_pos % win_cap;
        const part1 = @min(m_tokens, win_cap - s0);
        const part2 = m_tokens - part1;
        const win_stride = win_cap * hd;
        const bk_stride = kv.max_verify_tokens * hd;
        const rk0 = &self.ranks[0];
        try self.copyWindowRange(
            rk0,
            kv.window_va + @as(u64, s0) * hd * 2,
            win_stride,
            kv.window_backup_va,
            bk_stride,
            kv.n_layers,
            part1 * hd,
        );
        if (part2 > 0) {
            try self.copyWindowRange(
                rk0,
                kv.window_va,
                win_stride,
                kv.window_backup_va + @as(u64, part1) * hd * 2,
                bk_stride,
                kv.n_layers,
                part2 * hd,
            );
        }
    }

    /// Restores rejected KV window slots and uneven ratio-2 partial buffers after MTP verify mismatch.
    pub fn restoreVerifyBackup(
        self: *const Runner,
        kv: *const KvState,
        start_pos: u32,
        n_acc: u32,
        n_drafted: u32,
    ) !void {
        const hd = kv.kv_stride_elems;
        const win_cap = kv.window_cap;
        const valid_end = start_pos + n_acc + 1;
        const n_rej = n_drafted - n_acc;
        const win_stride = win_cap * hd;
        const bk_stride = kv.max_verify_tokens * hd;
        const rk0 = &self.ranks[0];

        if (n_rej > 0) {
            const s_rej = valid_end % win_cap;
            const part1 = @min(n_rej, win_cap - s_rej);
            const part2 = n_rej - part1;
            const bk_off = @as(u64, n_acc + 1) * hd * 2;
            try self.copyWindowRange(
                rk0,
                kv.window_backup_va + bk_off,
                bk_stride,
                kv.window_va + @as(u64, s_rej) * hd * 2,
                win_stride,
                kv.n_layers,
                part1 * hd,
            );
            if (part2 > 0) {
                try self.copyWindowRange(
                    rk0,
                    kv.window_backup_va + bk_off + @as(u64, part1) * hd * 2,
                    bk_stride,
                    kv.window_va,
                    win_stride,
                    kv.n_layers,
                    part2 * hd,
                );
            }
        }

        if ((valid_end & 1) == 1) {
            const row_off = @as(u64, n_acc) * hd * 2;
            for (0..kv.n_owners) |oi| {
                if (kv.owner_ratios[oi] <= 1) continue;
                const owner_off = @as(u64, oi) * kv.max_verify_tokens * hd * 2;
                try self.sub(rk0, rk0.k.copy_rows, .{ (hd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = kv.verify_comp_kv_va + owner_off + row_off,
                    .dst_va = kv.partial_kv_vas[oi],
                    .n_elems = hd,
                    .pad0 = 0,
                });
                try self.sub(rk0, rk0.k.copy_rows, .{ (hd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = kv.verify_comp_gate_va + owner_off + row_off,
                    .dst_va = kv.partial_gate_vas[oi],
                    .n_elems = hd,
                    .pad0 = 0,
                });
            }
        }

        try self.device.submitBarrier(rk0.q, &.{}, rk0.sig_ptr);
        try self.device.waitSignal(rk0.q, rk0.sig_ptr, 60_000_000_000);
    }

    fn sub(self: *const Runner, rk: *const RankState, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(rk.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }

    const M1KernelSel = struct { kd: hal.KernelDesc, blk: [3]u32, row_div: u32 = 16 };

    fn selectM1Kernel(self: *const Runner, rk: *const RankState, allow_fast: bool) M1KernelSel {
        const mk = rk.k.metal.?;
        if (!allow_fast) return .{ .kd = mk.v6_gemv_a8_sk16, .blk = .{ 512, 1, 1 } };
        return switch (self.m1_kernel_override) {
            1 => .{ .kd = mk.v6_gemv_a8_dsv41_sk16, .blk = .{ 512, 1, 1 } },
            2 => .{ .kd = mk.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
            3 => .{ .kd = mk.v6_gemv_a8_dsv41_c32_h4, .blk = .{ 256, 1, 1 } },
            4 => if (mk.v6_gemv_a8_dsv41_soa_mlp) |m| .{ .kd = m, .blk = .{ 256, 1, 1 } } else .{ .kd = mk.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
            else => if (mk.v6_gemv_a8_dsv41_soa_h4) |m|
                .{ .kd = m, .blk = .{ 256, 1, 1 } }
            else if (mk.v6_gemv_a8_dsv41_soa_u4_c32) |m|
                .{ .kd = m, .blk = .{ 256, 1, 1 } }
            else
                .{ .kd = mk.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
        };
    }

    fn selectM1KernelForDesc(self: *const Runner, rk: *const RankState, desc: abi.Hix2Hi2V6Desc, allow_fast: bool) M1KernelSel {
        const mk = rk.k.metal.?;
        if (allow_fast and self.m1_kernel_override != 1 and
            (desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
            desc.uniform_cid == 23 and desc.blk_k == 0)
        {
            if (mk.v6_gemv_a8_dsv41_p8_r4) |m| return .{ .kd = m, .blk = .{ 128, 1, 1 }, .row_div = 4 };
            if (mk.v6_gemv_a8_dsv41_soa_u4_c32) |m| return .{ .kd = m, .blk = .{ 256, 1, 1 } };
            return .{ .kd = mk.v6_gemv_a8_dsv41_soa_u4, .blk = .{ 128, 1, 1 } };
        }
        return self.selectM1Kernel(rk, allow_fast);
    }

    fn syncRank(self: *Runner, rk: *RankState) !void {
        try self.device.submitBarrier(rk.q, &.{}, rk.sig_ptr);
        self.device.flushQueue(rk.q);
        try self.device.waitSignal(rk.q, rk.sig_ptr, 65_000_000_000);
    }

    fn syncAll(self: *Runner) !void {
        for (self.ranks) |*rk| {
            try self.device.submitBarrier(rk.q, &.{}, rk.sig_ptr);
            self.device.flushQueue(rk.q);
        }
        for (self.ranks) |*rk| {
            try self.device.waitSignal(rk.q, rk.sig_ptr, 65_000_000_000);
        }
        if (self.tp_group) |*tp| try tp.checkAbort();
    }

    fn runRankMoEOffloadWaves(
        self: *Runner,
        rk: *RankState,
        li: usize,
        m_tokens: u32,
        tk: u32,
        h: u32,
        clamp_lim: f32,
        ne: u32,
        pairs: u32,
    ) !void {
        const lay = &rk.w.layers[li];
        const plan = rk.w.tp_plan;
        const is_ep = plan.moe_is_ep;
        const ep_w = plan.tp_world;
        const ep_r = plan.tp_rank;

        var raw_cnt: usize = 0;
        for (0..pairs) |pi| {
            const raw_id = self.host_rids[pi];
            if (raw_id < 0) {
                rk.host_wave_wts[pi] = 0.0;
                continue;
            }
            const geid: u32 = @as(u32, @intCast(raw_id)) % ne;
            if (is_ep and ((geid % ep_w) != ep_r)) {
                rk.host_wave_wts[pi] = 0.0;
                continue;
            }
            rk.host_wave_wts[pi] = self.host_wts[pi];
            const le: u32 = if (is_ep) (geid / ep_w) else geid;
            rk.host_wave_rids[raw_cnt] = le;
            raw_cnt += 1;
        }
        if (is_ep) {
            try self.device.copyH2D(rk.scratch_arena.buf, rk.eweights_s.offset, std.mem.sliceAsBytes(rk.host_wave_wts[0..pairs]));
        }

        const uniq_n = dedupU32Into(rk.host_wave_rids[0..raw_cnt], rk.host_uniq_eids);
        const pager_opt = rk.w.expert_pager;
        const slot_budget: usize = if (pager_opt) |ep| ep.layerVramSlots(li) else plan.n_experts_local;
        const dyn_budget: usize = if (pager_opt) |ep| ep.layerDynamicSlots(li) else slot_budget;
        if (pager_opt) |ep| {
            var res_end: usize = 0;
            for (0..uniq_n) |ui| {
                const eid_loc = rk.host_uniq_eids[ui];
                if (ep.expertVramSlot(li, eid_loc) != null) {
                    const tmp = rk.host_uniq_eids[res_end];
                    rk.host_uniq_eids[res_end] = eid_loc;
                    rk.host_uniq_eids[ui] = tmp;
                    res_end += 1;
                }
            }
        }

        var w_start: usize = 0;
        while (w_start < uniq_n) {
            if (w_start > 0 and lay.experts == .hi2v6) {
                try self.quantizeAct(rk, rk.norm_out_va, m_tokens, h, rk.x_i8_va, rk.x_sc_va);
            }
            var w_end: usize = w_start;
            if (pager_opt) |ep| {
                var dyn_used: usize = 0;
                while (w_end < uniq_n and (w_end - w_start) < slot_budget) {
                    const eid_loc = rk.host_uniq_eids[w_end];
                    const uses_dyn = !ep.isExpertPinned(li, eid_loc);
                    if (uses_dyn) {
                        if (dyn_used >= dyn_budget) break;
                        dyn_used += 1;
                    }
                    w_end += 1;
                }
                if (w_end == w_start) w_end = @min(uniq_n, w_start + 1);
            } else {
                w_end = @min(uniq_n, w_start + slot_budget);
            }
            const wave_slice = rk.host_uniq_eids[w_start..w_end];
            if (pager_opt) |ep| {
                try ep.prepareLayerExperts(li, wave_slice);
            }
            for (0..pairs) |pi| {
                const raw_id = self.host_rids[pi];
                if (raw_id < 0) {
                    rk.host_wave_rids[pi] = abi.HIX2_MOE_SKIP_EID;
                    continue;
                }
                const geid: u32 = @as(u32, @intCast(raw_id)) % ne;
                if (is_ep and ((geid % ep_w) != ep_r)) {
                    rk.host_wave_rids[pi] = abi.HIX2_MOE_SKIP_EID;
                    continue;
                }
                const le: u32 = if (is_ep) (geid / ep_w) else geid;
                if (std.mem.indexOfScalar(u32, wave_slice, le) != null) {
                    rk.host_wave_rids[pi] = switch (lay.experts) {
                        .hi2v6 => le,
                        .mxfp => if (pager_opt) |ep| ep.expertVramSlot(li, le).? else le,
                    };
                } else {
                    rk.host_wave_rids[pi] = abi.HIX2_MOE_SKIP_EID;
                }
            }
            try self.device.copyH2D(rk.scratch_arena.buf, rk.eids_s.offset, std.mem.sliceAsBytes(rk.host_wave_rids[0..pairs]));
            const n_exp_arg: u32 = switch (lay.experts) {
                .hi2v6 => |eb| eb.n_experts_local,
                .mxfp => |eb| eb.n_vram_slots,
            };
            try self.submitRdnaRoutedMoeDispatch(rk, lay, m_tokens, tk, plan.moe_inter_local, h, clamp_lim, rk.eids_va, n_exp_arg, pairs);
            if (w_end < uniq_n) try self.syncRank(rk);
            w_start = w_end;
        }
    }

    fn runRankMoEOffloadWorker(
        self: *Runner,
        rk: *RankState,
        li: usize,
        m_tokens: u32,
        tk: u32,
        h: u32,
        clamp_lim: f32,
        ne: u32,
        pairs: u32,
        err_out: *?anyerror,
    ) void {
        self.runRankMoEOffloadWaves(rk, li, m_tokens, tk, h, clamp_lim, ne, pairs) catch |e| {
            err_out.* = e;
        };
    }

    fn getDeltaVa(rk: *RankState) u64 {
        return rk.delta_va;
    }

    fn allReduceF16(self: *Runner, comptime getVa: fn (*RankState) u64, n_elems: usize) !void {
        const w = self.ranks.len;
        if (w <= 1) return;
        var vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (0..w) |ri| vas[ri] = getVa(&self.ranks[ri]);
        try self.tp_group.?.allReduceF16Async(vas[0..w], vas[0..w], n_elems, self.tp_queues[0..w]);
    }

    fn quantizeAct(self: *const Runner, rk: *const RankState, src_va: u64, n_rows: u32, k_cols: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        if (rk.w.quant_mode != .hi2_v6) return;
        const qa = abi.Hix2FwhtQuantI8Args{
            .x_va = src_va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = dst_i8_va,
            .out_sc_va = dst_sc_va,
            .n_rows = n_rows,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = k_cols,
            .rot_in = rk.w.mc.hi2_rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .seed = rk.w.mc.hi2_col_seed,
        };
        if (self.is_metal) {
            try self.sub(rk, rk.k.metal.?.fwht_quant_i8, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
            return;
        }
        const tiles = k_cols >> 7;
        if (n_rows > 1 and tiles > 0 and tiles <= 4 and rk.k.v5_fwht_quant_multirow != null) {
            const rows_per_cta = 8 / tiles;
            const grid_x = (n_rows + rows_per_cta - 1) / rows_per_cta;
            try self.sub(rk, rk.k.v5_fwht_quant_multirow.?, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, qa);
        } else {
            try self.sub(rk, rk.k.v5_fwht_quant.?, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
        }
    }

    fn quantizeActWithOff(self: *const Runner, rk: *const RankState, src_va: u64, n_rows: u32, k_cols: u32, col_off: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        if (rk.w.quant_mode != .hi2_v6) return;
        if (col_off == 0) {
            return self.quantizeAct(rk, src_va, n_rows, k_cols, dst_i8_va, dst_sc_va);
        }
        const qa = abi.Hix2FwhtQuantI8Args{
            .x_va = src_va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = dst_i8_va,
            .out_sc_va = dst_sc_va,
            .n_rows = n_rows,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = k_cols,
            .rot_in = rk.w.mc.hi2_rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = col_off,
            .seed = rk.w.mc.hi2_col_seed,
        };
        if (self.is_metal) {
            try self.sub(rk, rk.k.metal.?.fwht_quant_i8, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
        } else {
            try self.sub(rk, rk.k.v5_fwht_quant.?, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
        }
    }

    fn submitMat(
        self: *const Runner,
        rk: *const RankState,
        mat: weights_mod.Ds41Mat,
        x_f16_va: u64,
        x_i8_va: u64,
        x_sc_va: u64,
        m_tokens: u32,
        out_va: u64,
    ) !void {
        switch (mat) {
            .hi2v6 => |hm| {
                const r = hm.desc.r_total;
                const k_cols = hm.desc.k_cols;
                if (self.is_metal) {
                    const mk = rk.k.metal.?;
                    const use_dsv41_fast = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
                    if (m_tokens < self.rcfg.prefill_nax_min_m) {
                        if (m_tokens > 1 and m_tokens <= 8) {
                            const is_soa = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                            const has_blk = (hm.desc.blk_scale_va != 0) and (hm.desc.blk_k > 0);
                            const use_p8_r4_m8 = use_dsv41_fast and is_soa and !has_blk and hm.desc.uniform_cid == 23 and (k_cols & 15) == 0 and self.m1_kernel_override != 1 and (mk.v6_gemv_a8_dsv41_p8_r4_m8 != null);
                            if (use_p8_r4_m8) {
                                try self.sub(rk, mk.v6_gemv_a8_dsv41_p8_r4_m8.?, .{ (r + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2V5GemvA8Args{
                                    .x_i8_va = x_i8_va,
                                    .x_sc_va = x_sc_va,
                                    .desc_va = hm.desc_va,
                                    .router_ids_va = 0,
                                    .out_va = out_va,
                                    .m_tokens = m_tokens,
                                    .out_stride = r,
                                    .expert_mod = 1,
                                    .x_src_div = 1,
                                    .out_f32 = 0,
                                    .use_slc = 0,
                                });
                                return;
                            }
                            const use_soa_h4_m8 = use_dsv41_fast and self.m1_kernel_override != 1 and (mk.v6_gemv_a8_dsv41_soa_h4_m8 != null);
                            const k_m8 = if (use_soa_h4_m8) mk.v6_gemv_a8_dsv41_soa_h4_m8.? else if (use_dsv41_fast) mk.v6_gemv_a8_dsv41_sk16_m8 else mk.v6_gemv_a8_sk16_m8;
                            const blk_m8: [3]u32 = if (use_soa_h4_m8) .{ 256, 1, 1 } else .{ 512, 1, 1 };
                            try self.sub(rk, k_m8, .{ (r + 15) / 16, 1, 1 }, blk_m8, abi.Hix2V5GemvA8Args{
                                .x_i8_va = x_i8_va,
                                .x_sc_va = x_sc_va,
                                .desc_va = hm.desc_va,
                                .router_ids_va = 0,
                                .out_va = out_va,
                                .m_tokens = m_tokens,
                                .out_stride = r,
                                .expert_mod = 1,
                                .x_src_div = 1,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                            return;
                        }
                        const m1_sel = self.selectM1KernelForDesc(rk, hm.desc, use_dsv41_fast);
                        try self.sub(rk, m1_sel.kd, .{ (r + m1_sel.row_div - 1) / m1_sel.row_div, m_tokens, 1 }, m1_sel.blk, abi.Hix2V5GemvA8Args{
                            .x_i8_va = x_i8_va,
                            .x_sc_va = x_sc_va,
                            .desc_va = hm.desc_va,
                            .router_ids_va = 0,
                            .out_va = out_va,
                            .m_tokens = m_tokens,
                            .out_stride = r,
                            .expert_mod = 1,
                            .x_src_div = 1,
                            .out_f32 = 0,
                            .use_slc = 0,
                        });
                        return;
                    }
                    const n_kt = k_cols / 16;
                    const is_soa = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                    const apply_rs = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;
                    const use_dec_u4 = is_soa and use_dsv41_fast and (k_cols & 15) == 0;

                    var r0: u32 = 0;
                    while (r0 < r) {
                        const ns = @min(self.rcfg.nax_row_chunk, r - r0);
                        const dec_grid: [3]u32 = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                            .{ ns / 16, ((n_kt + 15) / 16), 1 }
                        else
                            .{ ((ns / 16) * n_kt + 7) / 8, 1, 1 };
                        const dec_blk: [3]u32 = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                            .{ 128, 1, 1 }
                        else
                            .{ 256, 1, 1 };
                        const actual_dec_k = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                            mk.v6_decode_i8_soa_u4
                        else if (is_soa)
                            mk.v6_decode_i8_soa
                        else
                            mk.v6_decode_i8_nosoa;
                        try self.sub(rk, actual_dec_k, dec_grid, dec_blk, abi.Hix2V6DecodeToI8Args{
                            .desc_va = hm.desc_va,
                            .out_i8_va = rk.w_i8_pf_va,
                            .r0 = r0,
                            .ns = ns,
                            .n_kt = n_kt,
                            ._pad = 0,
                        });
                        const n_blk: u32 = if (hm.desc.blk_k > 0) k_cols / hm.desc.blk_k else 0;
                        const bs_va: u64 = if (hm.desc.blk_scale_va != 0)
                            hm.desc.blk_scale_va + @as(u64, r0) * n_blk * 2
                        else
                            0;
                        const rs_va: u64 = if (apply_rs) hm.desc.row_scale_va + @as(u64, r0) * 4 else 0;
                        try self.sub(rk, mk.v6_pf_nax_64x64, .{ (ns + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2V6PfDot4Args{
                            .x_q_va = x_i8_va,
                            .x_sc_va = x_sc_va,
                            .w_i8_va = rk.w_i8_pf_va,
                            .blk_scale_va = bs_va,
                            .row_scale_va = rs_va,
                            .out_va = out_va + @as(u64, r0) * 2,
                            .M = m_tokens,
                            .ns = ns,
                            .K = k_cols,
                            .out_stride = r,
                            .blk_k = hm.desc.blk_k,
                            .n_blk = n_blk,
                            .flags = if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0,
                            .split_k = 1,
                        });
                        r0 += ns;
                    }
                    return;
                }

                // RDNA HI2 v6 dispatch
                const n_rt: u32 = (r + 15) / 16;
                const v6_soa = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const no_cb3 = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
                if (m_tokens <= 8) {
                    const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                    const bpw_x16: u32 = arch_spec.hi2V6BpwX16(hm.desc.n_words);
                    const slc_bit: u32 = if (arch_spec.useSlcForMatrix(spec, m_tokens, 16, r, k_cols, bpw_x16, false)) 1 else 0;
                    const dv = abi.Hix2V5GemvA8Args{
                        .x_i8_va = x_i8_va,
                        .x_sc_va = x_sc_va,
                        .desc_va = hm.desc_va,
                        .router_ids_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = r,
                        .expert_mod = 1,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = slc_bit,
                    };
                    const fast_k: ?hal.KernelDesc = if (v6_soa and no_cb3) switch (hm.desc.uniform_cid) {
                        18 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid18_soa_m4 else rk.k.v6_gemv_a8_cid18_soa_m8,
                        2 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid2_soa_m4 else rk.k.v6_gemv_a8_cid2_soa_m8,
                        5 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid5_soa_m4 else rk.k.v6_gemv_a8_cid5_soa_m8,
                        6 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid6_soa_m4 else rk.k.v6_gemv_a8_cid6_soa_m8,
                        23 => if (m_tokens <= 4) rk.k.v6_gemv_a8_plain8_soa_m4 else rk.k.v6_gemv_a8_plain8_soa_m8,
                        else => null,
                    } else null;
                    if (fast_k) |fk| {
                        try self.sub(rk, fk, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv);
                    } else if (m_tokens >= 2) {
                        const m_blk: u32 = if (v6_soa) 128 else 256;
                        const kern = if (m_tokens <= 4) rk.k.v6_gemv_a8_m4.? else if (m_tokens <= 6) rk.k.v6_gemv_a8_m6.? else rk.k.v6_gemv_a8_m8.?;
                        try self.sub(rk, kern, .{ n_rt, 1, 1 }, .{ m_blk, 1, 1 }, dv);
                    } else if (k_cols >= 512 and r <= 16384) {
                        try self.sub(rk, rk.k.v6_gemv_a8_cta_sk4.?, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv);
                    } else {
                        try self.sub(rk, rk.k.v6_gemv_a8.?, .{ n_rt, 1, 1 }, .{ 64, 1, 1 }, dv);
                    }
                    return;
                }

                const mm = abi.Hix2V5GemmA8Args{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = hm.desc_va,
                    .out_va = out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = r,
                    .expert_mod = 0,
                    .out_f32 = 0,
                    .split_k = 0,
                };
                const use_bm64 = m_tokens >= 32;
                const apply_rs = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;
                const is_plain8_bm64 = use_bm64 and v6_soa and no_cb3 and (hm.desc.uniform_cid == 23) and hm.desc.blk_k == 0 and r >= 128 and (r & 127) == 0;
                const is_plain8_bm32 = (rk.is_rdna2 or m_tokens >= 17) and v6_soa and no_cb3 and (hm.desc.uniform_cid == 23) and hm.desc.blk_k == 0 and r >= 128 and (r & 127) == 0;
                const two_pass_k: ?hal.KernelDesc = if (use_bm64 and !is_plain8_bm64 and rk.w_i8_pf_va != 0 and (r & 15) == 0 and (k_cols & 63) == 0 and (hm.desc.blk_k == 0 or hm.desc.blk_k >= 64))
                    (if (hm.desc.blk_k >= 64) rk.k.v6_pf_dot4_64x128x64_blk else rk.k.v6_pf_dot4_64x128x64)
                else
                    null;
                const dec_pass_k: ?hal.KernelDesc = if (v6_soa) (if (no_cb3) rk.k.v6_decode_i8_soa_coop else null) else rk.k.v6_decode_i8_nosoa;
                if (is_plain8_bm64) {
                    try self.sub(rk, rk.k.v6_gemm_a8_bm64_bn128_plain8.?, .{ (r + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, mm);
                } else if (two_pass_k != null and dec_pass_k != null) {
                    const max_chunk_rows: u32 = @min(@max(self.rcfg.nax_row_chunk, 2048), 2048);
                    const n_kt = k_cols / 16;
                    const n_blk: u32 = if (hm.desc.blk_k > 0) k_cols / hm.desc.blk_k else 0;
                    var r0: u32 = 0;
                    while (r0 < r) {
                        const ns = @min(max_chunk_rows, r - r0);
                        const n_tiles = ((ns + 15) / 16) * n_kt;
                        try self.sub(rk, dec_pass_k.?, .{ (n_tiles + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6DecodeToI8Args{
                            .desc_va = hm.desc_va,
                            .out_i8_va = rk.w_i8_pf_va,
                            .r0 = r0,
                            .ns = ns,
                            .n_kt = n_kt,
                            ._pad = 0,
                        });
                        const bs_va: u64 = if (hm.desc.blk_scale_va != 0)
                            hm.desc.blk_scale_va + @as(u64, r0) * n_blk * 2
                        else
                            0;
                        const rs_va: u64 = if (apply_rs) hm.desc.row_scale_va + @as(u64, r0) * 4 else 0;
                        const pf_grid_x = ((m_tokens + 63) / 64) * ((ns + 127) / 128);
                        try self.sub(rk, two_pass_k.?, .{ pf_grid_x, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6PfDot4Args{
                            .x_q_va = x_i8_va,
                            .x_sc_va = x_sc_va,
                            .w_i8_va = rk.w_i8_pf_va,
                            .blk_scale_va = bs_va,
                            .row_scale_va = rs_va,
                            .out_va = out_va + @as(u64, r0) * 2,
                            .M = m_tokens,
                            .ns = ns,
                            .K = k_cols,
                            .out_stride = r,
                            .blk_k = hm.desc.blk_k,
                            .n_blk = n_blk,
                            .flags = if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0,
                            .split_k = 1,
                        });
                        r0 += ns;
                    }
                } else if (is_plain8_bm32) {
                    try self.sub(rk, rk.k.v6_gemm_a8_bm32_bn128_plain8.?, .{ (r + 127) / 128, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, mm);
                } else if (use_bm64) {
                    try self.sub(rk, rk.k.v6_gemm_a8_bm64.?, .{ (m_tokens + 63) / 64, n_rt, 1 }, .{ 128, 1, 1 }, mm);
                } else {
                    const bm16_blk: u32 = if (rk.is_rdna3) 128 else 64;
                    try self.sub(rk, rk.k.v6_gemm_a8_bm16.?, .{ (m_tokens + 15) / 16, n_rt, 1 }, .{ bm16_blk, 1, 1 }, mm);
                }
            },
            .mxfp4 => |mm| {
                if (self.is_metal) {
                    try mtp_mod.launchMxfpMatmul(self.device, rk.q, &rk.mk_opt.?, mm.toMtpMat(true), true, x_f16_va, m_tokens, out_va);
                    return;
                }
                const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                const slc_bit: u32 = if (arch_spec.useSlcForMatrix(spec, m_tokens, 1, mm.rows, mm.cols, 68, m_tokens > 1)) 1 else 0;
                const args = abi.Hix2Mxfp4GemmArgs{
                    .a_va = x_f16_va,
                    .a_scale_va = 0,
                    .b_q_va = mm.b_q_va,
                    .b_scale_va = mm.b_sc_va,
                    .c_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = mm.rows,
                    .k_cols = mm.cols,
                    .ldc = mm.rows,
                    .out_f32 = 0,
                    .use_slc = slc_bit,
                    .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
                };
                if (m_tokens <= 8) {
                    try self.sub(rk, rk.k.mxfp4_gemv_f16.?, .{ (mm.rows + 1) / 2, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, args);
                } else if ((mm.cols % 32 == 0) and rk.k.mxfp4_gemm_64x128_f16 != null) {
                    try self.sub(rk, rk.k.mxfp4_gemm_64x128_f16.?, .{ (mm.rows + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, args);
                } else {
                    try self.sub(rk, rk.k.mxfp4_gemm_f16.?, .{ (mm.rows + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, args);
                }
            },
            .mxfp8 => |mm| {
                if (self.is_metal) {
                    try mtp_mod.launchMxfpMatmul(self.device, rk.q, &rk.mk_opt.?, mm.toMtpMat(false), false, x_f16_va, m_tokens, out_va);
                    return;
                }
                const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                const slc_bit: u32 = if (arch_spec.useSlcForMatrix(spec, m_tokens, 1, mm.rows, mm.cols, 132, m_tokens > 1)) 1 else 0;
                const args = abi.Hix2Mxfp8GemmArgs{
                    .a_va = x_f16_va,
                    .a_scale_va = 0,
                    .b_q_va = mm.b_q_va,
                    .b_scale_va = mm.b_sc_va,
                    .c_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = mm.rows,
                    .k_cols = mm.cols,
                    .ldc = mm.rows,
                    .group_size = mm.group_size,
                    .scale_mode = mm.scale_mode,
                    .a_scale_k_groups = 0,
                    .out_f32 = 0,
                    .use_slc = slc_bit,
                    .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
                };
                if (m_tokens <= 8) {
                    try self.sub(rk, rk.k.mxfp8_w8a16_gemv.?, .{ (mm.rows + 1) / 2, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, args);
                } else if ((mm.cols % 32 == 0) and (mm.group_size >= 16 and mm.group_size % 16 == 0) and rk.k.mxfp8_w8a16_gemm_64x128 != null) {
                    try self.sub(rk, rk.k.mxfp8_w8a16_gemm_64x128.?, .{ (mm.rows + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, args);
                } else {
                    try self.sub(rk, rk.k.mxfp8_w8a16_gemm.?, .{ (mm.rows + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, args);
                }
            },
            .f16_or_bf16 => |fm| {
                if (self.is_metal and m_tokens >= self.rcfg.prefill_nax_min_m and fm.fp16_range_safe) {
                    if (rk.k.dense_bf16_gemm) |gemm_k| {
                        try self.sub(rk, gemm_k, .{ (fm.rows + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                            .x_va = x_f16_va,
                            .w_va = fm.va,
                            .out_va = out_va,
                            .m_tokens = m_tokens,
                            .n_rows = fm.rows,
                            .k_cols = fm.cols,
                            .w_is_bf16 = @intFromBool(fm.is_bf16),
                            .out_f32 = 0,
                            .pad0 = 0,
                        });
                        return;
                    }
                }
                const batched = self.is_metal and (m_tokens > 1 and m_tokens <= 8);
                try self.sub(rk, rk.k.dense_bf16_gemv, .{ (fm.rows + 3) / 4, if (batched) 1 else m_tokens, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                    .x_va = x_f16_va,
                    .w_va = fm.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = fm.rows,
                    .k_cols = fm.cols,
                    .w_is_bf16 = @intFromBool(fm.is_bf16),
                    .out_f32 = 0,
                    .pad0 = if (batched) 1 else 0,
                });
            },
        }
    }

    fn resolveOffloadedMoEMap(self: *Runner, rk: *RankState, pool_layer_idx: u32, pairs: u32) !void {
        const pool = rk.w.moe_pool orelse return error.MissingExpertPool;
        try self.device.submitBarrier(rk.q, &.{}, rk.sig_ptr);
        try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
        const n_pairs: usize = pairs;
        const ne_usize: usize = rk.w.mc.n_routed_experts;
        const raw_slice = self.eids_host[0..n_pairs];
        const map_slice = self.eids_host[n_pairs .. n_pairs + ne_usize];
        if (rk.scratch_arena.buf.host_ptr) |hp| {
            const dev_eids: [*]align(4) const i32 = @ptrCast(@alignCast(hp + rk.eids_offset));
            @memcpy(raw_slice, dev_eids[0..n_pairs]);
            try pool.prepareBatchSlotMap(pool_layer_idx, raw_slice, map_slice);
            const dev_map: [*]align(4) i32 = @ptrCast(@alignCast(hp + rk.moe_slot_map_s.offset));
            @memcpy(dev_map[0..ne_usize], map_slice);
        } else {
            const eids_s = arena_mod.VramSlice{ .va = rk.eids_va, .offset = rk.eids_offset, .size = n_pairs * 4 };
            try rk.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(raw_slice), eids_s);
            try pool.prepareBatchSlotMap(pool_layer_idx, raw_slice, map_slice);
            const map_s = arena_mod.VramSlice{ .va = rk.moe_slot_map_s.va, .offset = rk.moe_slot_map_s.offset, .size = ne_usize * 4 };
            try rk.scratch_arena.copyIn(self.device, map_s, std.mem.sliceAsBytes(map_slice));
        }
    }

    fn recordPatch(cap: ?*std.ArrayList(DecodePatch), g_opt: *const ?aql_graph.AqlGraph, patch: DecodePatch) !void {
        if (cap) |list| {
            const g = g_opt.*.?;
            var p = patch;
            p.ka_off = g.last_ka_off;
            p.op_idx = if (g.packets.items.len > 0)
                @intCast(g.packets.items.len - 1)
            else
                @intCast(g.fallback_ops.items.len - 1);
            try list.append(g.allocator, p);
        }
    }

    fn writeScalar(hp: [*]u8, ka_off: u32, comptime T: type, val: T) void {
        const bytes = std.mem.asBytes(&val);
        @memcpy(hp[ka_off..][0..@sizeOf(T)], bytes);
    }

    fn patchDecodeGraphRank(dg: *RankDecodeGraph, rkv: *const RankKvState, start_pos: u32, mc: *const model_config.ModelConfig) void {
        const head_dim = mc.head_dim;
        const idx_dim = mc.indexer_head_dim;

        for (dg.patches.items) |p| {
            var g = &(dg.segs[p.seg_idx].?);
            const hp = g.kernarg_buf.host_ptr orelse continue;
            switch (p.kind) {
                .rope_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, start_pos),
                .kv_copy_dst => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CopyRowsArgs, "dst_va"), u64, dst_va);
                },
                .kv_comp_out => {
                    const row_start: u32 = (start_pos / p.ratio) + p.row_delta;
                    const dst_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CompressPoolArgs, "out_va"), u64, dst_va);
                },
                .kv_rmsnorm => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (p.owner & 0x80 != 0)
                        rkv.index_k_vas[p.owner & 0x7F] + @as(u64, row_start) * idx_dim * 2
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "out_va"), u64, dst_va);
                },
                .kv_quant_x => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2FwhtQuantI8Args, "x_va"), u64, dst_va);
                },
                .kv_idx_wk_out => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2V5GemvA8Args, "out_va"), u64, dst_va);
                },
                .kv_dense_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Bf16GemvArgs, "x_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Bf16GemvArgs, "out_va"), u64, dst_va);
                },
                .kv_mxfp8_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp8GemmArgs, "a_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp8GemmArgs, "c_va"), u64, dst_va);
                },
                .kv_mxfp4_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp4GemmArgs, "a_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp4GemmArgs, "c_va"), u64, dst_va);
                },
                .kv_rope_idx => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .kv_rope_main => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .idx_score => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    if (g.packets.items.len > 0) {
                        const pkt = &g.packets.items[p.op_idx];
                        const wg_x = std.mem.readInt(u16, pkt[4..6], .little);
                        const grid_x = if (wg_x == 256) (max_c_rows + 7) / 8 else max_c_rows;
                        std.mem.writeInt(u32, pkt[12..16], grid_x * @as(u32, wg_x), .little);
                    } else {
                        const wg_x = g.fallback_ops.items[p.op_idx].kernel.block[0];
                        g.fallback_ops.items[p.op_idx].kernel.grid[0] = if (wg_x == 256) (max_c_rows + 7) / 8 else max_c_rows;
                    }
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos"), u32, start_pos);
                },
                .idx_score_nax => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    if (g.packets.items.len == 0) {
                        g.fallback_ops.items[p.op_idx].kernel.grid[0] = (max_c_rows + 31) / 32;
                    }
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos"), u32, start_pos);
                },
                .idx_topk => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "score_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "start_pos"), u32, start_pos);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "fixed_kv_len"), u32, max_c_rows);
                },
                .sparse_mla_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaArgs, "start_pos"), u32, start_pos),
                .sparse_mla_mqa_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaMqaArgs, "start_pos"), u32, start_pos),
                .win_store_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41KvWindowStoreArgs, "start_pos"), u32, start_pos),
            }
        }
    }

    fn replaySegmentedGraphRank(self: *Runner, rk: *const RankState, dg: *const RankDecodeGraph, engram_async: ?*const AsyncEngramState) !void {
        var si: u8 = 0;
        while (si < dg.seg_count) : (si += 1) {
            if (engram_async) |ea_st| {
                var mask = dg.seg_slot_masks[si];
                while (mask != 0) {
                    const slot: usize = @ctz(mask);
                    try ea_st.waitSlot(slot);
                    mask &= mask - 1;
                }
            }
            const is_last = (si + 1 == dg.seg_count);
            try self.device.replayGraph(rk.q, &(dg.segs[si].?), if (is_last) rk.sig_ptr else null);
        }
        try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
    }

    fn dedupU32Into(src: []const u32, dst: []u32) usize {
        var bits: [16]u64 = @splat(0);
        var n: usize = 0;
        for (src) |v| {
            if (n >= dst.len) break;
            if (v < 1024) {
                const w = v >> 6;
                const mask = @as(u64, 1) << @as(u6, @intCast(v & 63));
                if ((bits[w] & mask) != 0) continue;
                bits[w] |= mask;
            } else {
                if (std.mem.indexOfScalar(u32, dst[0..n], v) != null) continue;
            }
            dst[n] = v;
            n += 1;
        }
        return n;
    }

    fn submitRdnaRoutedMoeDispatch(
        self: *const Runner,
        rk: *const RankState,
        lay: *const weights_mod.LayerWeights,
        m_tokens: u32,
        tk: u32,
        inter_loc: u32,
        h: u32,
        clamp_lim: f32,
        rids_va: u64,
        n_exp_arg: u32,
        active_pairs_for_mxfp: u32,
    ) !void {
        _ = active_pairs_for_mxfp;
        const pairs = m_tokens * tk;
        switch (lay.experts) {
            .hi2v6 => |eb| {
                if (m_tokens <= 8 and pairs <= 128) {
                    const ga = abi.Hix2Qwen4MoeGroupSmallMArgs{
                        .router_ids_va = rids_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .pairs = pairs,
                        .top_k = tk,
                        .expert_mod = n_exp_arg,
                        .pad = 2,
                    };
                    try self.sub(rk, rk.k.qwen4_moe_group_small_m.?, .{ 1, 1, 1 }, .{ 64, 1, 1 }, ga);
                    const g1 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .desc_va = eb.w1_descs_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.gate_buf_va,
                        .out_stride = inter_loc,
                        .out_f32 = 0,
                        .use_slc = 0,
                        .x_is_pid = 0,
                    };
                    try self.sub(rk, rk.k.v6_gemv_a8_grouped.?, .{ (inter_loc + 15) / 16, pairs, 1 }, .{ 256, 1, 1 }, g1);
                    const g3 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .desc_va = eb.w3_descs_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.up_buf_va,
                        .out_stride = inter_loc,
                        .out_f32 = 0,
                        .use_slc = 0,
                        .x_is_pid = 0,
                    };
                    try self.sub(rk, rk.k.v6_gemv_a8_grouped.?, .{ (inter_loc + 15) / 16, pairs, 1 }, .{ 256, 1, 1 }, g3);

                    if (rk.k.ds41_clamped_swiglu_fwht_i8 != null and (inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                    } else {
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_va = rk.gate_buf_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .out_stride = inter_loc,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                        try self.quantizeActWithOff(rk, rk.gate_buf_va, pairs, inter_loc, eb.w2_col_off, rk.x_i8_va, rk.x_sc_va);
                    }

                    const g2 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .desc_va = eb.w2_descs_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.routed_out_va,
                        .out_stride = h,
                        .out_f32 = 0,
                        .use_slc = 0,
                        .x_is_pid = 1,
                    };
                    try self.sub(rk, rk.k.v6_gemv_a8_grouped.?, .{ (h + 15) / 16, pairs, 1 }, .{ 256, 1, 1 }, g2);
                } else {
                    const use_bm32_bn128 = (m_tokens >= 256 and m_tokens < 1536 and
                        eb.all_soa and !eb.has_cb3 and !eb.has_blk_scales and
                        (inter_loc & 127) == 0 and (h & 127) == 0 and
                        rk.k.v6_gemm_a8_bm32_bn128_soa != null);
                    const tile_bm: u32 = if (m_tokens >= 1536 or (!use_bm32_bn128 and m_tokens >= 768)) 64 else if (use_bm32_bn128) 32 else 16;
                    const sa = abi.Hix2MoeSortTilesArgs{
                        .router_ids_va = rids_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .m_tokens = m_tokens,
                        .top_k = tk,
                        .expert_mod = n_exp_arg,
                        .tile_bm = tile_bm,
                    };
                    try self.sub(rk, rk.k.qwen4_moe_sort_tiles_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, sa);

                    const max_ctas: u32 = @min(pairs, n_exp_arg) + (pairs + tile_bm - 1) / tile_bm;
                    const gk = if (use_bm32_bn128) rk.k.v6_gemm_a8_bm32_bn128_soa.? else if (tile_bm == 64) rk.k.v6_gemm_a8_bm64.? else rk.k.v6_gemm_a8_bm16.?;
                    const blk: u32 = if (use_bm32_bn128) 128 else if (tile_bm == 64 or rk.is_rdna3) 128 else 64;

                    const mm1 = abi.Hix2V5GemmA8Args{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .descs_va = eb.w1_descs_va,
                        .out_va = rk.gate_buf_va,
                        .pairs = pairs,
                        .x_src_div = tk,
                        .out_stride = inter_loc,
                        .expert_mod = n_exp_arg,
                        .out_f32 = 0,
                        .split_k = 0,
                    };
                    const gx13: u32 = if (use_bm32_bn128) (inter_loc + 127) / 128 else max_ctas;
                    const gy13: u32 = if (use_bm32_bn128) max_ctas else (inter_loc + 15) / 16;
                    try self.sub(rk, gk, .{ gx13, gy13, 1 }, .{ blk, 1, 1 }, mm1);

                    var mm3 = mm1;
                    mm3.descs_va = eb.w3_descs_va;
                    mm3.out_va = rk.up_buf_va;
                    try self.sub(rk, gk, .{ gx13, gy13, 1 }, .{ blk, 1, 1 }, mm3);

                    if (rk.k.ds41_clamped_swiglu_fwht_i8 != null and (inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                    } else {
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_va = rk.gate_buf_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .out_stride = inter_loc,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                        try self.quantizeActWithOff(rk, rk.gate_buf_va, pairs, inter_loc, eb.w2_col_off, rk.x_i8_va, rk.x_sc_va);
                    }

                    const mm2 = abi.Hix2V5GemmA8Args{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .descs_va = eb.w2_descs_va,
                        .out_va = rk.routed_out_va,
                        .pairs = pairs,
                        .x_src_div = 1,
                        .out_stride = h,
                        .expert_mod = n_exp_arg,
                        .out_f32 = 0,
                        .split_k = 0,
                    };
                    const gx2: u32 = if (use_bm32_bn128) (h + 127) / 128 else max_ctas;
                    const gy2: u32 = if (use_bm32_bn128) max_ctas else (h + 15) / 16;
                    try self.sub(rk, gk, .{ gx2, gy2, 1 }, .{ blk, 1, 1 }, mm2);
                }
            },
            .mxfp => |eb| {
                const use_gemv = (m_tokens <= 8);
                const use_16 = (!use_gemv and (pairs < n_exp_arg * 24) and
                    (if (eb.is_mxfp8) rk.k.mxfp8_moe_w8a16_gemm_16x128 != null else rk.k.mxfp4_moe_gemm_16x128_f16 != null));
                const bm: u32 = if (use_gemv) 4 else if (use_16) 16 else 32;
                const sa = abi.Hix2Mistral5MoeSortArgs{
                    .router_ids_va = rids_va,
                    .sorted_ids_va = rk.moe_sorted_ids_va,
                    .expert_ids_va = rk.moe_expert_ids_va,
                    .num_tokens_post_padded_va = rk.moe_n_pad_va,
                    .m_tokens = m_tokens,
                    .top_k = tk,
                    .num_experts = n_exp_arg,
                    .tile_bm = bm,
                };
                try self.sub(rk, rk.k.mxfp_moe_sort_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, sa);

                const max_blks: u32 = @min(pairs, n_exp_arg) + (pairs + bm - 1) / bm;
                const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                const bpw: u32 = if (eb.is_mxfp8) 132 else 68;
                const slc1: u32 = if (arch_spec.useSlcForMoe(spec, m_tokens, eb.n_vram_slots, inter_loc, h, bpw)) 1 else 0;
                const slc2: u32 = if (arch_spec.useSlcForMoe(spec, m_tokens, eb.n_vram_slots, h, inter_loc, bpw)) 1 else 0;

                if (eb.is_mxfp8) {
                    const m1 = abi.Hix2Mxfp8MoeArgs{
                        .a_va = rk.norm_out_va,
                        .a_scale_va = 0,
                        .c_va = rk.gate_buf_va,
                        .b_q_va = eb.w1_q_va,
                        .b_scale_va = eb.w1_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .size_m = m_tokens,
                        .size_n = inter_loc,
                        .size_k = h,
                        .group_size = eb.group_size,
                        .scale_mode = eb.scale_mode,
                        .top_k = tk,
                        .expert_weight_stride = eb.w1_q_stride_bytes,
                        .expert_scales_stride = eb.w1_sc_stride,
                        .a_scale_k_groups = 0,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc1,
                    };
                    var m3 = m1;
                    m3.b_q_va = eb.w3_q_va;
                    m3.b_scale_va = eb.w3_sc_va;
                    m3.c_va = rk.up_buf_va;

                    const can_fp8_128 = (!use_gemv and (h % 32 == 0) and (eb.group_size >= 16 and eb.group_size % 16 == 0) and (rk.k.mxfp8_moe_w8a16_gemm_32x128 != null or rk.k.mxfp8_moe_w8a16_gemm_16x128 != null));
                    const can_fp8_128_w2 = (!use_gemv and (inter_loc % 32 == 0) and (eb.group_size >= 16 and eb.group_size % 16 == 0) and (rk.k.mxfp8_moe_w8a16_gemm_32x128 != null or rk.k.mxfp8_moe_w8a16_gemm_16x128 != null));
                    const fp8_gemm_128 = if (bm == 16) (rk.k.mxfp8_moe_w8a16_gemm_16x128 orelse rk.k.mxfp8_moe_w8a16_gemm_32x128) else (rk.k.mxfp8_moe_w8a16_gemm_32x128 orelse rk.k.mxfp8_moe_w8a16_gemm_16x128);
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemv.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemv.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m3);
                    } else if (can_fp8_128 and fp8_gemm_128 != null) {
                        try self.sub(rk, fp8_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m1);
                        try self.sub(rk, fp8_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m3);
                    } else {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemm.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemm.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m3);
                    }
                    try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = rk.gate_buf_va,
                        .up_va = rk.up_buf_va,
                        .out_va = rk.gate_buf_va,
                        .n_rows = pairs,
                        .inter_dim = inter_loc,
                        .in_stride = inter_loc,
                        .out_stride = inter_loc,
                        .limit = clamp_lim,
                        .pad0 = 0,
                    });
                    const m2 = abi.Hix2Mxfp8MoeArgs{
                        .a_va = rk.gate_buf_va,
                        .a_scale_va = 0,
                        .c_va = rk.routed_out_va,
                        .b_q_va = eb.w2_q_va,
                        .b_scale_va = eb.w2_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .size_m = pairs,
                        .size_n = h,
                        .size_k = inter_loc,
                        .group_size = eb.group_size,
                        .scale_mode = eb.scale_mode,
                        .top_k = 1,
                        .expert_weight_stride = eb.w2_q_stride_bytes,
                        .expert_scales_stride = eb.w2_sc_stride,
                        .a_scale_k_groups = 0,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc2,
                    };
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemv.?, .{ (h + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m2);
                    } else if (can_fp8_128_w2 and fp8_gemm_128 != null) {
                        try self.sub(rk, fp8_gemm_128.?, .{ (h + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m2);
                    } else {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemm.?, .{ (h + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m2);
                    }
                } else {
                    const m1 = abi.Hix2Mxfp4MoeArgs{
                        .a_va = rk.norm_out_va,
                        .a_scale_va = 0,
                        .b_q_va = eb.w1_q_va,
                        .b_scale_va = eb.w1_sc_va,
                        .c_va = rk.gate_buf_va,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .topk_weights_va = 0,
                        .size_m = m_tokens,
                        .size_n = inter_loc,
                        .size_k = h,
                        .top_k = tk,
                        .expert_weight_stride = eb.w1_q_stride_bytes / 4,
                        .expert_scales_stride = eb.w1_sc_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc1,
                    };
                    var m3 = m1;
                    m3.b_q_va = eb.w3_q_va;
                    m3.b_scale_va = eb.w3_sc_va;
                    m3.c_va = rk.up_buf_va;

                    const can_fp4_128 = (!use_gemv and (h % 32 == 0) and (rk.k.mxfp4_moe_gemm_32x128_f16 != null or rk.k.mxfp4_moe_gemm_16x128_f16 != null));
                    const can_fp4_128_w2 = (!use_gemv and (inter_loc % 32 == 0) and (rk.k.mxfp4_moe_gemm_32x128_f16 != null or rk.k.mxfp4_moe_gemm_16x128_f16 != null));
                    const fp4_gemm_128 = if (bm == 16) (rk.k.mxfp4_moe_gemm_16x128_f16 orelse rk.k.mxfp4_moe_gemm_32x128_f16) else (rk.k.mxfp4_moe_gemm_32x128_f16 orelse rk.k.mxfp4_moe_gemm_16x128_f16);
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp4_moe_gemv_f16.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp4_moe_gemv_f16.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m3);
                    } else if (can_fp4_128 and fp4_gemm_128 != null) {
                        try self.sub(rk, fp4_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m1);
                        try self.sub(rk, fp4_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m3);
                    } else {
                        try self.sub(rk, rk.k.mxfp4_moe_gemm_f16.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp4_moe_gemm_f16.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m3);
                    }
                    try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = rk.gate_buf_va,
                        .up_va = rk.up_buf_va,
                        .out_va = rk.gate_buf_va,
                        .n_rows = pairs,
                        .inter_dim = inter_loc,
                        .in_stride = inter_loc,
                        .out_stride = inter_loc,
                        .limit = clamp_lim,
                        .pad0 = 0,
                    });
                    const m2 = abi.Hix2Mxfp4MoeArgs{
                        .a_va = rk.gate_buf_va,
                        .a_scale_va = 0,
                        .b_q_va = eb.w2_q_va,
                        .b_scale_va = eb.w2_sc_va,
                        .c_va = rk.routed_out_va,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .topk_weights_va = 0,
                        .size_m = pairs,
                        .size_n = h,
                        .size_k = inter_loc,
                        .top_k = 1,
                        .expert_weight_stride = eb.w2_q_stride_bytes / 4,
                        .expert_scales_stride = eb.w2_sc_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc2,
                    };
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp4_moe_gemv_f16.?, .{ (h + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m2);
                    } else if (can_fp4_128_w2 and fp4_gemm_128 != null) {
                        try self.sub(rk, fp4_gemm_128.?, .{ (h + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m2);
                    } else {
                        try self.sub(rk, rk.k.mxfp4_moe_gemm_f16.?, .{ (h + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m2);
                    }
                }
            },
        }
    }

    fn runForwardImpl(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        parity_graph: ?*DecodeParityGraph,
        capture_dspark_taps: bool,
        want_all_logits: bool,
        save_verify_comp: bool,
        engram_buf_idx: u1,
        engram_async: ?*const AsyncEngramState,
    ) !void {
        var cur_seg: u8 = 0;
        var seg_splits: [2]usize = .{ 0, 0 };
        const mc = &self.ranks[0].w.mc;
        const m_tokens: u32 = @intCast(tokens.len);
        const h = mc.hidden_size;
        const hc: u32 = @max(mc.hc_count, 4);
        const head_dim = mc.head_dim;
        const q_rank = mc.q_lora_rank;
        const o_rank = mc.o_lora_rank;
        const idx_heads = mc.indexer_n_heads;
        const idx_dim = mc.indexer_head_dim;
        const idx_topk = mc.indexer_budget;
        const tk = mc.num_experts_per_tok;
        const ne = mc.n_routed_experts;
        const eps = mc.rms_norm_eps;
        const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const idx_w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_heads * idx_dim)));
        const null_graph: ?aql_graph.AqlGraph = null;

        const res_f32: u32 = 1;
        const res_elem_bytes: u64 = 4;
        for (self.ranks) |*rk| {
            try self.sub(rk, rk.k.embed_gather, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
                .ids_va = rk.ids_s.va,
                .embed_va = rk.w.embed_va,
                .out_va = rk.res_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .stream_count = hc,
                .embed_is_bf16 = @intFromBool(rk.w.embed_is_bf16),
                .out_is_f32 = res_f32,
                .pad0 = 0,
            });
        }

        var has_prev = false;
        const do_prof = self.prof_phases and (parity_graph == null) and (m_tokens <= 8 or m_tokens >= 256);
        var p_acc: [9]f64 = @splat(0.0);
        const profTick = struct {
            fn tick(r: *const Runner, acc: *[9]f64, idx: usize, t_prev: *std.Io.Timestamp) !void {
                if (r.ranks.len > 1) {
                    try @constCast(r).syncAll();
                } else {
                    const rk0_p = &r.ranks[0];
                    try r.device.submitBarrier(rk0_p.q, &.{}, rk0_p.sig_ptr);
                    try r.device.waitSignal(rk0_p.q, rk0_p.sig_ptr, 60_000_000_000);
                }
                const now = std.Io.Timestamp.now(r.io, .awake);
                acc[idx] += @as(f64, @floatFromInt(t_prev.durationTo(now).nanoseconds)) / 1.0e6;
                t_prev.* = now;
            }
        };
        var t_ph = std.Io.Timestamp.now(self.io, .awake);
        if (do_prof) {
            if (self.ranks.len > 1) {
                try @constCast(self).syncAll();
            } else {
                const rk0_p = &self.ranks[0];
                try self.device.submitBarrier(rk0_p.q, &.{}, rk0_p.sig_ptr);
                try self.device.waitSignal(rk0_p.q, rk0_p.sig_ptr, 60_000_000_000);
            }
            t_ph = std.Io.Timestamp.now(self.io, .awake);
        }
        var cur_gates_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var cur_prev_gates_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (self.ranks, 0..) |*rk, ri| {
            cur_gates_vas[ri] = rk.gates_va;
            cur_prev_gates_vas[ri] = rk.prev_gates_va;
        }
        for (0..mc.num_hidden_layers) |li| {
            const l_u32: u32 = @intCast(li);
            for (self.ranks, 0..) |*rk, ri| {
                const patches_out: ?*std.ArrayList(DecodePatch) = if (parity_graph) |pg| &pg.ranks[ri].patches else null;
                var active_graph: *const ?aql_graph.AqlGraph = if (parity_graph) |pg| &pg.ranks[ri].segs[if (ri == 0) cur_seg else 0] else &null_graph;
                const can_record_patch = (patches_out != null);
                const lay = &rk.w.layers[li];
                const rkv = &kv.ranks[ri];
                const plan = rk.w.tp_plan;
                const n_heads_loc = plan.n_heads_local;
                const o_groups_loc = plan.o_groups_local;
                const cur_gates_va = cur_gates_vas[ri];
                const cur_prev_gates_va = cur_prev_gates_vas[ri];
                if (!self.rcfg.allow_no_engram) {
                    if (lay.engram) |el| {
                        if (parity_graph) |pg| {
                            if (self.ranks.len == 1 and ri == 0 and cur_seg < 2) {
                                const dg0 = &pg.ranks[0];
                                const next_seg: u8 = cur_seg + 1;
                                seg_splits[next_seg - 1] = dg0.patches.items.len;
                                try self.device.endGraphCapture(rk.q);
                                dg0.segs[next_seg] = try aql_graph.AqlGraph.init(self.allocator, self.device, rk.dev_idx, if (next_seg == 2) 512 * 1024 else 256 * 1024);
                                cur_seg = next_seg;
                                active_graph = &dg0.segs[cur_seg];
                                try self.device.beginGraphCapture(rk.q, &(dg0.segs[cur_seg].?));
                            }
                            if (el.slot < 32) {
                                pg.ranks[ri].seg_slot_masks[if (ri == 0) cur_seg else 0] |= (@as(u32, 1) << @intCast(el.slot));
                            }
                        } else if (engram_async) |ea_st| {
                            if (ri == 0) {
                                self.device.flushQueue(rk.q);
                                try ea_st.waitSlot(el.slot);
                            }
                        }
                        const er = &rk.w.engram.?;
                        const n_cols: u32 = @intCast(er.layout.layers[el.slot].n_hash_cols);
                        try self.sub(rk, rk.engram_dequant_k.?, .{ m_tokens * n_cols, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramDequantArgs{
                            .raw_q_va = rk.engram_raw_q_s[engram_buf_idx][el.slot].va,
                            .raw_sc_va = rk.engram_raw_sc_s[engram_buf_idx][el.slot].va,
                            .out_f16_va = rk.engram_emb_va,
                            .token_mask_va = 0,
                            .m_tokens = m_tokens,
                            .n_hash_cols = n_cols,
                            .head_dim = el.embed_head_dim,
                            .pad0 = 0,
                        });
                        try mtp_mod.launchMxfp8Matmul(self.device, rk.q, &rk.mk_opt.?, el.wkv, rk.engram_emb_va, m_tokens, rk.engram_kv_va);
                        try self.sub(rk, rk.engram_gate_k.?, .{ m_tokens, hc, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramGateArgs{
                            .res_va = rk.res_va,
                            .kv_va = rk.engram_kv_va,
                            .qk_weight_va = el.qk_weight_va,
                            .token_mask_va = 0,
                            .m_tokens = m_tokens,
                            .hc_mult = hc,
                            .hidden = h,
                            .res_is_f32 = res_f32,
                            .rms_eps = eps,
                            .clamp_value = 1e-6,
                            .inv_sqrt_dim = 1.0 / @sqrt(@as(f32, @floatFromInt(h))),
                            .pad1 = 0,
                        });
                    }
                }
                if (ri == 0 and capture_dspark_taps and self.dspark_taps_va != 0) {
                    if (ds41_cfg.dsparkTargetSlotForLayer(mc, l_u32)) |tap_idx| {
                        try self.sub(rk, rk.dspark_concat_taps_k.?, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkTapsArgs{
                            .res_va = rk.res_va,
                            .out_va = self.dspark_taps_va,
                            .m_tokens = m_tokens,
                            .hc_mult = hc,
                            .hidden = h,
                            .tap_idx = @intCast(tap_idx),
                            .n_taps = rk.w.mtp.?.n_taps,
                            .io_flags = (if (res_f32 != 0) @as(u32, 1) else 0) | 2,
                        });
                    }
                }
                const ratio = lay.compress_ratio;
                if (do_prof) try profTick.tick(self, &p_acc, 0, &t_ph);
                const compressed: u32 = if (ratio != 0) 1 else 0;
                const rope_theta: f32 = if (ratio != 0) mc.compress_rope_theta else mc.rope_theta;
                const orig_pos: u32 = if (ratio != 0) mc.rope_compress_orig_max_pos else 0;

                // 1. Attention Delayed mHC gates + pre_mix + attn_norm
                const mtl = rk.k.metal;
                const use_p1_r25 = (mtl != null and m_tokens <= 8 and mtl.?.mhc_gates_p1_r25 != null);
                const attn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                    .res_va = rk.res_va,
                    .fn_va = lay.hc_attn.fn_va,
                    .base_va = lay.hc_attn.base_va,
                    .scale_va = lay.hc_attn.scale_va,
                    .part_va = rk.mhc_part_va,
                    .out_gates_va = cur_gates_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .n_chunks = if (use_p1_r25) 8 else 64,
                    .sinkhorn_iters = mc.hc_sinkhorn_iters,
                    .hc_eps = mc.hc_eps,
                    .rms_eps = eps,
                    .res_is_f32 = res_f32,
                    .pad0 = 0,
                };
                if (mtl != null and m_tokens >= 64 and mtl.?.mhc_gates_pf_nax != null and mtl.?.mhc_gates_pf_sq_p2 != null) {
                    try self.sub(rk, mtl.?.mhc_gates_pf_nax.?, .{ 1, (m_tokens + 15) / 16, 1 }, .{ 128, 1, 1 }, attn_mhc_args);
                    try self.sub(rk, mtl.?.mhc_gates_pf_sq_p2.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, attn_mhc_args);
                } else if (use_p1_r25) {
                    try self.sub(rk, mtl.?.mhc_gates_p1_r25.?, .{ m_tokens, 25, 8 }, .{ 128, 1, 1 }, attn_mhc_args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, attn_mhc_args);
                } else {
                    try self.sub(rk, rk.k.mhc_gates_p1, .{ m_tokens, 64, 1 }, .{ 128, 1, 1 }, attn_mhc_args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, attn_mhc_args);
                }

                // 2. Q & KV projections (with optional Metal fused mhc_pre_mix + rmsnorm + fwht_quant)
                const need_norm_i8 = (rk.w.quant_mode == .hi2_v6) and
                    ((lay.wq_a == .hi2v6) or (lay.wkv == .hi2v6) or
                        (lay.is_index_source and lay.indexer.?.weights_proj == .hi2v6) or
                        (lay.is_kv_source and (lay.compressor.?.wkv == .hi2v6 or (lay.compressor.?.wgate != null and lay.compressor.?.wgate.? == .hi2v6))));
                const all_norm_hi2 = (lay.wq_a == .hi2v6) and (lay.wkv == .hi2v6) and
                    (!lay.is_index_source or lay.indexer.?.weights_proj == .hi2v6) and
                    (!lay.is_kv_source or (lay.compressor.?.wkv == .hi2v6 and (lay.compressor.?.wgate == null or lay.compressor.?.wgate.? == .hi2v6)));
                const attn_fused_norm_k: ?hal.KernelDesc = if (mtl) |m_k| m_k.ds41_rmsnorm_fwht_i8 else rk.k.ds41_rmsnorm_fwht_i8;
                if (attn_fused_norm_k != null and need_norm_i8 and res_f32 != 0 and rk.w.mc.hi2_rot_in <= 128 and (h & 127) == 0 and h <= 5120) {
                    try self.sub(rk, attn_fused_norm_k.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                        .x_va = rk.res_va,
                        .w_va = lay.attn_norm_va,
                        .out_f16_va = if (all_norm_hi2) 0 else rk.norm_out_va,
                        .out_i8_va = rk.x_i8_va,
                        .out_sc_va = rk.x_sc_va,
                        .prev_gates_va = if (has_prev) cur_prev_gates_va else 0,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .in_stride = 4 * h,
                        .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                        .in_is_f32 = 2,
                        .rot_in = rk.w.mc.hi2_rot_in,
                        .col_off = 0,
                        .seed = rk.w.mc.hi2_col_seed,
                        .eps = eps,
                        .has_prev = @intFromBool(has_prev),
                    });
                } else {
                    try self.sub(rk, rk.k.mhc_pre_mix, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                        .res_va = rk.res_va,
                        .prev_gates_va = if (has_prev) cur_prev_gates_va else 0,
                        .out_va = rk.layer_in_va,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .has_prev = @intFromBool(has_prev),
                        .io_flags = if (res_f32 != 0) 3 else 0,
                    });
                    try self.sub(rk, rk.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = rk.layer_in_va,
                        .w_va = lay.attn_norm_va,
                        .out_va = rk.norm_out_va,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .in_stride = h,
                        .out_stride = h,
                        .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                        .in_is_f32 = res_f32,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });
                    try self.quantizeAct(rk, rk.norm_out_va, m_tokens, h, rk.x_i8_va, rk.x_sc_va);
                }

                const qkv_p8_ok = (mtl != null and m_tokens == 1 and self.m1_kernel_override != 1 and mtl.?.v6_gemv_qkv_p8_r4 != null and
                    lay.wq_a == .hi2v6 and lay.wkv == .hi2v6 and
                    (lay.wq_a.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                    (lay.wkv.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                    lay.wq_a.hi2v6.desc.uniform_cid == 23 and lay.wkv.hi2v6.desc.uniform_cid == 23 and
                    lay.wq_a.hi2v6.desc.blk_k == 0 and lay.wkv.hi2v6.desc.blk_k == 0 and
                    (lay.wq_a.hi2v6.desc.r_total & 3) == 0 and (lay.wkv.hi2v6.desc.r_total & 3) == 0 and
                    (!lay.is_index_source or (lay.indexer.?.weights_proj == .hi2v6 and
                        (lay.indexer.?.weights_proj.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                        lay.indexer.?.weights_proj.hi2v6.desc.uniform_cid == 23 and
                        lay.indexer.?.weights_proj.hi2v6.desc.blk_k == 0 and
                        (lay.indexer.?.weights_proj.hi2v6.desc.r_total & 3) == 0)));
                if (qkv_p8_ok) {
                    const rq = lay.wq_a.hi2v6.desc.r_total;
                    const rkv_rows = lay.wkv.hi2v6.desc.r_total;
                    const ridx = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2v6.desc.r_total else 0;
                    try self.sub(rk, mtl.?.v6_gemv_qkv_p8_r4.?, .{ (rq + rkv_rows + ridx + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2V6QkvP8Args{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .wq_desc_va = lay.wq_a.hi2v6.desc_va,
                        .wkv_desc_va = lay.wkv.hi2v6.desc_va,
                        .widx_desc_va = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2v6.desc_va else 0,
                        .out_q_va = rk.qr_va,
                        .out_kv_va = rk.kv_va,
                        .out_idx_va = rk.w_idx_va,
                        .r_q = rq,
                        .r_kv = rkv_rows,
                        .r_idx = ridx,
                        .pad0 = 0,
                    });
                } else {
                    try self.submitMat(rk, lay.wq_a, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.qr_va);
                    try self.submitMat(rk, lay.wkv, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.kv_va);
                    if (lay.is_index_source) {
                        try self.submitMat(rk, lay.indexer.?.weights_proj, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.w_idx_va);
                    }
                }

                const need_qr_i8 = (rk.w.quant_mode == .hi2_v6) and ((lay.wq_b == .hi2v6) or (lay.is_index_source and lay.indexer.?.wq_b == .hi2v6));
                const all_qr_hi2 = (lay.wq_b == .hi2v6) and (!lay.is_index_source or lay.indexer.?.wq_b == .hi2v6);
                if (mtl != null and need_qr_i8 and mtl.?.ds41_rmsnorm_fwht_i8 != null and rk.w.mc.hi2_rot_in <= 128 and (q_rank & 127) == 0 and q_rank <= 5120) {
                    try self.sub(rk, mtl.?.ds41_rmsnorm_fwht_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                        .x_va = rk.qr_va,
                        .w_va = lay.q_norm_va,
                        .out_f16_va = if (all_qr_hi2) 0 else rk.qr_va,
                        .out_i8_va = rk.x_i8_alt_va,
                        .out_sc_va = rk.x_sc_alt_va,
                        .prev_gates_va = 0,
                        .m_tokens = m_tokens,
                        .hidden = q_rank,
                        .in_stride = q_rank,
                        .w_is_bf16 = @intFromBool(lay.q_norm_is_bf16),
                        .in_is_f32 = 0,
                        .rot_in = rk.w.mc.hi2_rot_in,
                        .col_off = 0,
                        .seed = rk.w.mc.hi2_col_seed,
                        .eps = eps,
                        .has_prev = 0,
                    });
                } else {
                    try self.sub(rk, rk.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = rk.qr_va,
                        .w_va = lay.q_norm_va,
                        .out_va = rk.qr_va,
                        .m_tokens = m_tokens,
                        .hidden = q_rank,
                        .in_stride = q_rank,
                        .out_stride = q_rank,
                        .w_is_bf16 = @intFromBool(lay.q_norm_is_bf16),
                        .in_is_f32 = 0,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });
                    try self.quantizeAct(rk, rk.qr_va, m_tokens, q_rank, rk.x_i8_alt_va, rk.x_sc_alt_va);
                }
                try self.submitMat(rk, lay.wq_b, rk.qr_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.q_va);
                try self.sub(rk, rk.k.rope_partial, .{ n_heads_loc, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                    .x_va = rk.q_va,
                    .m_tokens = m_tokens,
                    .n_heads = n_heads_loc,
                    .head_dim = head_dim,
                    .rope_dim = mc.qk_rope_head_dim,
                    .start_pos = start_pos,
                    .pos_stride = 1,
                    .inverse = 0,
                    .compressed = compressed,
                    .orig_max_pos = orig_pos,
                    .theta = rope_theta,
                    .factor = mc.rope_compress_factor,
                    .beta_fast = mc.rope_compress_beta_fast,
                    .beta_slow = mc.rope_compress_beta_slow,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                try self.sub(rk, rk.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = rk.kv_va,
                    .w_va = lay.kv_norm_va,
                    .out_va = rk.kv_va,
                    .m_tokens = m_tokens,
                    .hidden = head_dim,
                    .in_stride = head_dim,
                    .out_stride = head_dim,
                    .w_is_bf16 = @intFromBool(lay.kv_norm_is_bf16),
                    .in_is_f32 = 0,
                    .out_is_f32 = 0,
                    .eps = eps,
                });
                try self.sub(rk, rk.k.rope_partial, .{ 1, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                    .x_va = rk.kv_va,
                    .m_tokens = m_tokens,
                    .n_heads = 1,
                    .head_dim = head_dim,
                    .rope_dim = mc.qk_rope_head_dim,
                    .start_pos = start_pos,
                    .pos_stride = 1,
                    .inverse = 0,
                    .compressed = compressed,
                    .orig_max_pos = orig_pos,
                    .theta = rope_theta,
                    .factor = mc.rope_compress_factor,
                    .beta_fast = mc.rope_compress_beta_fast,
                    .beta_slow = mc.rope_compress_beta_slow,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                // 3. Publish compressed main_kv & index_k if kv_source
                if (do_prof) try profTick.tick(self, &p_acc, 1, &t_ph);
                if (lay.is_kv_source) {
                    const owner = lay.kv_source_slot.?;
                    const comp = lay.compressor.?;
                    const idxr = lay.indexer.?;
                    try self.submitMat(rk, comp.wkv, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.comp_kv_tmp_va);
                    if (ratio > 1) {
                        try self.submitMat(rk, comp.wgate.?, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.comp_gate_tmp_va);
                        if (save_verify_comp and ri == 0) {
                            const cp_elems = m_tokens * head_dim;
                            const owner_off = @as(u64, owner) * kv.max_verify_tokens * head_dim * 2;
                            try self.sub(rk, rk.k.copy_rows, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                .src_va = rk.comp_kv_tmp_va,
                                .dst_va = kv.verify_comp_kv_va + owner_off,
                                .n_elems = cp_elems,
                                .pad0 = 0,
                            });
                            try self.sub(rk, rk.k.copy_rows, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                .src_va = rk.comp_gate_tmp_va,
                                .dst_va = kv.verify_comp_gate_va + owner_off,
                                .n_elems = cp_elems,
                                .pad0 = 0,
                            });
                        }
                    }

                    var new_rows: u32 = 0;
                    const row_start: u32 = start_pos / ratio;
                    if (ratio == 1) {
                        new_rows = m_tokens;
                        const cp_elems = m_tokens * head_dim;
                        try self.sub(rk, rk.k.copy_rows, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = rk.comp_kv_tmp_va,
                            .dst_va = rkv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2,
                            .n_elems = cp_elems,
                            .pad0 = 0,
                        });
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_copy_dst, .owner = @intCast(owner), .ratio = ratio });
                    } else {
                        var tok_off: u32 = 0;
                        if ((start_pos & 1) == 1) {
                            try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                .src_va = rk.comp_kv_tmp_va,
                                .dst_va = rkv.partial_kv_vas[owner] + head_dim * 2,
                                .n_elems = head_dim,
                                .pad0 = 0,
                            });
                            try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                .src_va = rk.comp_gate_tmp_va,
                                .dst_va = rkv.partial_gate_vas[owner] + head_dim * 2,
                                .n_elems = head_dim,
                                .pad0 = 0,
                            });
                            try self.sub(rk, rk.k.compress_pool, .{ 1, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                                .kv_pairs_va = rkv.partial_kv_vas[owner],
                                .gate_pairs_va = rkv.partial_gate_vas[owner],
                                .out_va = rkv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2,
                                .n_pairs = 1,
                                .hidden = head_dim,
                            });
                            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_comp_out, .owner = @intCast(owner), .ratio = ratio });
                            new_rows += 1;
                            tok_off = 1;
                        }
                        const rem = m_tokens - tok_off;
                        const rem_pairs = rem / 2;
                        if (rem_pairs > 0) {
                            const row_p_start = row_start + new_rows;
                            const tok_byte = @as(u64, tok_off) * head_dim * 2;
                            try self.sub(rk, rk.k.compress_pool, .{ rem_pairs, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                                .kv_pairs_va = rk.comp_kv_tmp_va + tok_byte,
                                .gate_pairs_va = rk.comp_gate_tmp_va + tok_byte,
                                .out_va = rkv.main_kv_vas[owner] + @as(u64, row_p_start) * head_dim * 2,
                                .n_pairs = rem_pairs,
                                .hidden = head_dim,
                            });
                            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_comp_out, .owner = @intCast(owner), .row_delta = @intCast(new_rows), .ratio = ratio });
                            new_rows += rem_pairs;
                        }
                        if ((rem & 1) == 1) {
                            const tail_byte = @as(u64, m_tokens - 1) * head_dim * 2;
                            try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                .src_va = rk.comp_kv_tmp_va + tail_byte,
                                .dst_va = rkv.partial_kv_vas[owner],
                                .n_elems = head_dim,
                                .pad0 = 0,
                            });
                            try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                .src_va = rk.comp_gate_tmp_va + tail_byte,
                                .dst_va = rkv.partial_gate_vas[owner],
                                .n_elems = head_dim,
                                .pad0 = 0,
                            });
                        }
                    }

                    if (new_rows > 0) {
                        const main_dst_va = rkv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2;
                        const idx_dst_va = rkv.index_k_vas[owner] + @as(u64, row_start) * idx_dim * 2;
                        try self.sub(rk, rk.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                            .x_va = main_dst_va,
                            .w_va = comp.norm_va,
                            .out_va = main_dst_va,
                            .m_tokens = new_rows,
                            .hidden = head_dim,
                            .in_stride = head_dim,
                            .out_stride = head_dim,
                            .w_is_bf16 = @intFromBool(comp.norm_is_bf16),
                            .in_is_f32 = 0,
                            .out_is_f32 = 0,
                            .eps = eps,
                        });
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner), .ratio = ratio });

                        if (rk.w.quant_mode == .hi2_v6) {
                            try self.quantizeAct(rk, main_dst_va, new_rows, head_dim, rk.x_i8_va, rk.x_sc_va);
                            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_quant_x, .owner = @intCast(owner), .ratio = ratio });
                        }
                        try self.submitMat(rk, idxr.wk.?, main_dst_va, rk.x_i8_va, rk.x_sc_va, new_rows, idx_dst_va);
                        if (can_record_patch) {
                            switch (idxr.wk.?) {
                                .hi2v6 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_idx_wk_out, .owner = @intCast(owner), .ratio = ratio }),
                                .mxfp4 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_mxfp4_wk, .owner = @intCast(owner), .ratio = ratio }),
                                .mxfp8 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_mxfp8_wk, .owner = @intCast(owner), .ratio = ratio }),
                                .f16_or_bf16 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_dense_wk, .owner = @intCast(owner), .ratio = ratio }),
                            }
                        }
                        try self.sub(rk, rk.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                            .x_va = idx_dst_va,
                            .w_va = idxr.k_norm_va,
                            .out_va = idx_dst_va,
                            .m_tokens = new_rows,
                            .hidden = idx_dim,
                            .in_stride = idx_dim,
                            .out_stride = idx_dim,
                            .w_is_bf16 = @intFromBool(idxr.k_norm_is_bf16),
                            .in_is_f32 = 0,
                            .out_is_f32 = 0,
                            .eps = eps,
                        });
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner | 0x80), .ratio = ratio });
                        try self.sub(rk, rk.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                            .x_va = idx_dst_va,
                            .m_tokens = new_rows,
                            .n_heads = 1,
                            .head_dim = idx_dim,
                            .rope_dim = mc.qk_rope_head_dim,
                            .start_pos = row_start * ratio,
                            .pos_stride = ratio,
                            .inverse = 0,
                            .compressed = 1,
                            .orig_max_pos = mc.rope_compress_orig_max_pos,
                            .theta = mc.compress_rope_theta,
                            .factor = mc.rope_compress_factor,
                            .beta_fast = mc.rope_compress_beta_fast,
                            .beta_slow = mc.rope_compress_beta_slow,
                            .pad0 = 0,
                        });
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_idx, .owner = @intCast(owner), .ratio = ratio });

                        try self.sub(rk, rk.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                            .x_va = main_dst_va,
                            .m_tokens = new_rows,
                            .n_heads = 1,
                            .head_dim = head_dim,
                            .rope_dim = mc.qk_rope_head_dim,
                            .start_pos = row_start * ratio,
                            .pos_stride = ratio,
                            .inverse = 0,
                            .compressed = 1,
                            .orig_max_pos = mc.rope_compress_orig_max_pos,
                            .theta = mc.compress_rope_theta,
                            .factor = mc.rope_compress_factor,
                            .beta_fast = mc.rope_compress_beta_fast,
                            .beta_slow = mc.rope_compress_beta_slow,
                            .pad0 = 0,
                        });
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_main, .owner = @intCast(owner), .ratio = ratio });
                    }
                }

                // 4. Indexer scoring & topk
                if (lay.is_index_source) {
                    const idxr = lay.indexer.?;
                    const owner = lay.index_source_slot.?;
                    const kv_owner = lay.kv_source_slot.?;
                    const max_c_rows: u32 = (start_pos + m_tokens) / ratio;
                    if (max_c_rows > 0) {
                        try self.submitMat(rk, idxr.wq_b, rk.qr_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.q_idx_va);
                        try self.sub(rk, rk.k.rope_partial, .{ idx_heads, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                            .x_va = rk.q_idx_va,
                            .m_tokens = m_tokens,
                            .n_heads = idx_heads,
                            .head_dim = idx_dim,
                            .rope_dim = mc.qk_rope_head_dim,
                            .start_pos = start_pos,
                            .pos_stride = 1,
                            .inverse = 0,
                            .compressed = 1,
                            .orig_max_pos = mc.rope_compress_orig_max_pos,
                            .theta = mc.compress_rope_theta,
                            .factor = mc.rope_compress_factor,
                            .beta_fast = mc.rope_compress_beta_fast,
                            .beta_slow = mc.rope_compress_beta_slow,
                            .pad0 = 0,
                        });
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                        const use_cand: u32 = if (mc.candidate_source_layer_id >= 0 and li > @as(usize, @intCast(mc.candidate_source_layer_id))) 1 else 0;
                        const is_cand_src: bool = (mc.candidate_source_layer_id >= 0 and li == @as(usize, @intCast(mc.candidate_source_layer_id)));
                        const sub_cap: u32 = indexer_sub_chunk;
                        var idx_m0: u32 = 0;
                        while (idx_m0 < m_tokens) : (idx_m0 += sub_cap) {
                            const sub_m: u32 = @min(sub_cap, m_tokens - idx_m0);
                            const sub_q_va = rk.q_idx_va + @as(u64, idx_m0) * idx_heads * idx_dim * 2;
                            const sub_w_va = rk.w_idx_va + @as(u64, idx_m0) * idx_heads * 2;
                            const sub_cand_va = rk.cand_mask_va + @as(u64, idx_m0) * max_c_rows;
                            const sub_sel_va = rk.selected_slots[owner] + @as(u64, idx_m0) * idx_topk * 4;
                            const sub_start_pos = start_pos + idx_m0;

                            const idx_args = abi.Hix2Ds41IndexerScoreArgs{
                                .q_idx_va = sub_q_va,
                                .weights_va = sub_w_va,
                                .k_idx_va = rkv.index_k_vas[kv_owner],
                                .cand_mask_va = if (use_cand != 0) sub_cand_va else 0,
                                .out_scores_va = rk.scores_va,
                                .m_tokens = sub_m,
                                .kv_len = max_c_rows,
                                .max_kv_stride = max_c_rows,
                                .n_heads = idx_heads,
                                .head_dim = idx_dim,
                                .use_cand_mask = use_cand,
                                .start_pos = sub_start_pos,
                                .ratio = ratio,
                                .weight_scale = idx_w_scale,
                                .pad0 = 0,
                            };
                            if (mtl != null and sub_m >= 2) {
                                try self.sub(rk, mtl.?.indexer_score_nax, .{ (max_c_rows + 31) / 32, (sub_m + 31) / 32, 1 }, .{ 256, 1, 1 }, idx_args);
                            } else if (mtl != null and idx_dim == 128 and idx_heads <= 32 and mtl.?.indexer_score_m1_nax != null) {
                                try self.sub(rk, mtl.?.indexer_score_m1_nax.?, .{ (max_c_rows + 31) / 32, sub_m, 1 }, .{ 256, 1, 1 }, idx_args);
                                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_nax, .ratio = ratio, .m_tokens = sub_m });
                            } else {
                                const use_b8 = (!self.is_metal and idx_heads <= 32 and idx_dim == 128);
                                const use_bm32 = use_b8 and sub_m >= 8 and (rk.k.indexer_score_bm32 != null);
                                const idx_kern = if (use_bm32) rk.k.indexer_score_bm32.? else if (use_b8) rk.k.indexer_score_b8 else rk.k.indexer_score;
                                const idx_gx: u32 = if (use_b8) (max_c_rows + 7) / 8 else max_c_rows;
                                const idx_gy: u32 = if (use_bm32) (sub_m + 31) / 32 else sub_m;
                                const idx_bx: u32 = if (use_b8) 256 else 32;
                                try self.sub(rk, idx_kern, .{ idx_gx, idx_gy, 1 }, .{ idx_bx, 1, 1 }, idx_args);
                                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score, .ratio = ratio, .m_tokens = sub_m });
                            }

                            try self.sub(rk, rk.k.indexer_topk, .{ sub_m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
                                .scores_va = rk.scores_va,
                                .out_indices_va = sub_sel_va,
                                .out_cand_va = if (is_cand_src) sub_cand_va else 0,
                                .m_tokens = sub_m,
                                .score_stride = max_c_rows,
                                .start_pos = sub_start_pos,
                                .ratio = ratio,
                                .fixed_kv_len = max_c_rows,
                                .topk = idx_topk,
                                .candidate_blocks = if (is_cand_src) mc.candidate_topk_blocks else 0,
                                .block_size = mc.candidate_block_size,
                            });
                            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_topk, .ratio = ratio, .m_tokens = sub_m });
                        }
                    }
                }

                // 5. Sparse MLA + SWA window store + inverse RoPE + grouped wo_a -> wo_b
                if (do_prof) try profTick.tick(self, &p_acc, 2, &t_ph);
                const win_layer_va = rkv.window_va + li * kv.window_cap * head_dim * 2;
                const kv_owner_opt = lay.kv_source_slot;
                const idx_owner_opt = lay.index_source_slot;
                if (mtl != null and mtl.?.sparse_mla_mqa_nax != null and head_dim == 512) {
                    const split_k: u32 = if (m_tokens == 1) 16 else if (m_tokens <= 8) 8 else 1;
                    const mqa_args = abi.Hix2Ds41SparseMlaMqaArgs{
                        .q_va = rk.q_va,
                        .window_va = win_layer_va,
                        .recent_kv_va = rk.kv_va,
                        .main_kv_va = if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0,
                        .selected_va = if (idx_owner_opt) |io_slot| rk.selected_slots[io_slot] else 0,
                        .sink_va = lay.attn_sink_va,
                        .out_va = rk.o_va,
                        .partial_o_va = rk.mla_part_o_va,
                        .partial_lse_va = rk.mla_part_lse_va,
                        .m_tokens = m_tokens,
                        .start_pos = start_pos,
                        .n_heads = n_heads_loc,
                        .head_dim = head_dim,
                        .window_cap = kv.window_cap,
                        .ratio = ratio,
                        .selected_k = idx_topk,
                        .selected_stride = idx_topk,
                        .prefill_kv_len = m_tokens,
                        .split_k = split_k,
                        .scale = mla_scale,
                        .pad0 = 0,
                    };
                    try self.sub(rk, mtl.?.sparse_mla_mqa_nax.?, .{ (n_heads_loc + 31) / 32, m_tokens, split_k }, .{ 256, 1, 1 }, mqa_args);
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_mqa_pos });
                    if (split_k > 1) {
                        try self.sub(rk, mtl.?.sparse_mla_splitk_reduce, .{ n_heads_loc, m_tokens, 1 }, .{ 256, 1, 1 }, mqa_args);
                    }
                } else {
                    const use_mqa8 = (!self.is_metal and head_dim <= 512 and (m_tokens >= 4 or n_heads_loc >= 32) and rk.k.sparse_mla_mqa8 != null);
                    const mla_kern = if (use_mqa8) rk.k.sparse_mla_mqa8.? else rk.k.sparse_mla;
                    const mla_gx: u32 = if (use_mqa8) (n_heads_loc + 7) / 8 else n_heads_loc;
                    const mla_bx: u32 = if (use_mqa8) 256 else 128;
                    try self.sub(rk, mla_kern, .{ mla_gx, m_tokens, 1 }, .{ mla_bx, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
                        .q_va = rk.q_va,
                        .window_va = win_layer_va,
                        .recent_kv_va = rk.kv_va,
                        .main_kv_va = if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0,
                        .selected_va = if (idx_owner_opt) |io_slot| rk.selected_slots[io_slot] else 0,
                        .sink_va = lay.attn_sink_va,
                        .out_va = rk.o_va,
                        .m_tokens = m_tokens,
                        .start_pos = start_pos,
                        .n_heads = n_heads_loc,
                        .head_dim = head_dim,
                        .window_cap = kv.window_cap,
                        .ratio = ratio,
                        .selected_k = idx_topk,
                        .selected_stride = idx_topk,
                        .prefill_kv_len = m_tokens,
                        .scale = mla_scale,
                    });
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_pos });
                }

                const win_rows = @min(m_tokens, kv.window_cap);
                const win_skip = m_tokens - win_rows;
                try self.sub(rk, rk.k.kv_window_store, .{ win_rows, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41KvWindowStoreArgs{
                    .kv_va = rk.kv_va + @as(u64, win_skip) * head_dim * 2,
                    .window_va = win_layer_va,
                    .m_tokens = win_rows,
                    .start_pos = start_pos + win_skip,
                    .hidden = head_dim,
                    .window_cap = kv.window_cap,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .win_store_pos });

                try self.sub(rk, rk.k.rope_partial, .{ n_heads_loc, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                    .x_va = rk.o_va,
                    .m_tokens = m_tokens,
                    .n_heads = n_heads_loc,
                    .head_dim = head_dim,
                    .rope_dim = mc.qk_rope_head_dim,
                    .start_pos = start_pos,
                    .pos_stride = 1,
                    .inverse = 1,
                    .compressed = compressed,
                    .orig_max_pos = orig_pos,
                    .theta = rope_theta,
                    .factor = mc.rope_compress_factor,
                    .beta_fast = mc.rope_compress_beta_fast,
                    .beta_slow = mc.rope_compress_beta_slow,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                // Grouped wo_a -> wo_b
                if (do_prof) try profTick.tick(self, &p_acc, 3, &t_ph);
                const o_grp_in = (n_heads_loc * head_dim) / o_groups_loc;
                var wo_a_all_hi2 = (mtl != null and lay.wo_a_descs_va != 0);
                var wo_a_all_2p = wo_a_all_hi2 and
                    (m_tokens >= self.rcfg.prefill_nax_min_m) and
                    (o_groups_loc > 0) and
                    (o_grp_in & 31) == 0 and (o_rank & 15) == 0 and
                    rk.w.mc.hi2_blk_k == 0 and rk.w.mc.hi2_rot_in <= 128 and
                    mtl.?.fwht_quant_i8_grouped != null and mtl.?.v6_wo_a_pf_nax_64x64_2p != null;
                var wo_a_all_p8 = wo_a_all_hi2;
                if (wo_a_all_hi2) {
                    for (0..o_groups_loc) |g| {
                        switch (lay.wo_a_groups[g]) {
                            .hi2v6 => |hm| {
                                if ((hm.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) {
                                    wo_a_all_hi2 = false;
                                    wo_a_all_2p = false;
                                    wo_a_all_p8 = false;
                                } else if ((hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or hm.desc.blk_k != 0 or hm.desc.k_cols != o_grp_in or hm.desc.r_total != o_rank) {
                                    wo_a_all_2p = false;
                                    wo_a_all_p8 = false;
                                } else if (hm.desc.uniform_cid != 23) {
                                    wo_a_all_p8 = false;
                                }
                            },
                            else => {
                                wo_a_all_hi2 = false;
                                wo_a_all_2p = false;
                                wo_a_all_p8 = false;
                            },
                        }
                    }
                }
                if (wo_a_all_2p) {
                    try self.sub(rk, mtl.?.fwht_quant_i8_grouped.?, .{ m_tokens * o_groups_loc, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
                        .x_va = rk.o_va,
                        .inv_col_scale_va = 0,
                        .experts_desc_va = 0,
                        .router_ids_va = 0,
                        .out_i8_va = rk.x_i8_va,
                        .out_sc_va = rk.x_sc_va,
                        .n_rows = m_tokens * o_groups_loc,
                        .x_src_div = 1,
                        .expert_mod = o_groups_loc,
                        .k_cols = o_grp_in,
                        .rot_in = rk.w.mc.hi2_rot_in,
                        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
                        .gate_cap = 0.0,
                        .up_cap = 0.0,
                        .col_off = 0,
                        .seed = rk.w.mc.hi2_col_seed,
                    });
                    const n_kt_wo = o_grp_in / 16;
                    try self.sub(rk, mtl.?.v6_decode_batch_i8_soa_u4, .{ o_rank / 16, (n_kt_wo + 15) / 16, o_groups_loc }, .{ 128, 1, 1 }, abi.Hix2V6DecodeBatchI8Args{
                        .desc_va = lay.wo_a_descs_va,
                        .active_eids_va = 0,
                        .out_i8_va = rk.w_i8_pf_va,
                        .r_total = o_rank,
                        .n_kt = n_kt_wo,
                        .expert_mod = o_groups_loc,
                        .u_off = 0,
                        .u_cnt = o_groups_loc,
                        ._pad0 = 0,
                    });
                    try self.sub(rk, mtl.?.v6_wo_a_pf_nax_64x64_2p.?, .{ (o_rank + 63) / 64, (m_tokens + 63) / 64, o_groups_loc }, .{ 128, 1, 1 }, abi.Hix2V6MoeTwoPassArgs{
                        .x_g_i8_va = rk.x_i8_va,
                        .x_g_sc_va = rk.x_sc_va,
                        .w_batch_i8_va = rk.w_i8_pf_va,
                        .desc_va = lay.wo_a_descs_va,
                        .active_eids_va = 0,
                        .active_offs_va = 0,
                        .sorted_pairs_va = 0,
                        .out_va = rk.grouped_va,
                        .out_stride = o_groups_loc * o_rank,
                        .expert_mod = o_groups_loc,
                        .u_off = m_tokens,
                        .u_cnt = o_groups_loc,
                        .out_f32 = 0,
                        ._pad0 = 0,
                    });
                } else if (wo_a_all_hi2) {
                    try self.quantizeAct(rk, rk.o_va, m_tokens * o_groups_loc, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                    const wo_args = abi.Hix2V5GemvA8Args{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .desc_va = lay.wo_a_descs_va,
                        .router_ids_va = 0,
                        .out_va = rk.grouped_va,
                        .m_tokens = if (m_tokens == 1) o_groups_loc else m_tokens,
                        .out_stride = o_rank,
                        .expert_mod = o_groups_loc,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = 0,
                    };
                    if (m_tokens == 1) {
                        const m1_wo: M1KernelSel = if (wo_a_all_p8 and self.m1_kernel_override != 1)
                            (if (mtl.?.v6_gemv_a8_dsv41_p8_r4) |m|
                                .{ .kd = m, .blk = .{ 128, 1, 1 }, .row_div = 4 }
                            else
                                .{ .kd = mtl.?.v6_gemv_a8_dsv41_soa_u4, .blk = .{ 128, 1, 1 } })
                        else
                            self.selectM1Kernel(rk, true);
                        try self.sub(rk, m1_wo.kd, .{ (o_rank + m1_wo.row_div - 1) / m1_wo.row_div, o_groups_loc, 1 }, m1_wo.blk, wo_args);
                    } else if (m_tokens <= 8) {
                        if (wo_a_all_p8 and self.m1_kernel_override != 1 and (o_grp_in & 63) == 0 and (o_rank & 15) == 0 and mtl.?.v6_p8_nax_16x64 != null) {
                            try self.sub(rk, mtl.?.v6_p8_nax_16x64.?, .{ (o_rank + 63) / 64, 1, @intCast(o_groups_loc) }, .{ 128, 1, 1 }, wo_args);
                        } else {
                            try self.sub(rk, mtl.?.v6_wo_a_dsv41_sk16_m8, .{ (o_rank + 15) / 16, o_groups_loc, 1 }, .{ 512, 1, 1 }, wo_args);
                        }
                    } else {
                        try self.sub(rk, mtl.?.v6_wo_a_tg_nax_64x64, .{ (o_rank + 63) / 64, (m_tokens + 63) / 64, o_groups_loc }, .{ 256, 1, 1 }, wo_args);
                    }
                } else if (m_tokens == 1) {
                    for (0..o_groups_loc) |g| {
                        const grp_in_va = rk.o_va + @as(u64, g) * o_grp_in * 2;
                        try self.quantizeAct(rk, grp_in_va, 1, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                        try self.submitMat(
                            rk,
                            lay.wo_a_groups[g],
                            grp_in_va,
                            rk.x_i8_va,
                            rk.x_sc_va,
                            1,
                            rk.grouped_va + @as(u64, g) * o_rank * 2,
                        );
                    }
                } else {
                    const row_in_stride = n_heads_loc * head_dim;
                    const row_out_stride = o_groups_loc * o_rank;
                    const in_elems = m_tokens * o_grp_in;
                    const out_elems = m_tokens * o_rank;
                    for (0..o_groups_loc) |g| {
                        try self.sub(rk, rk.k.strided_copy_2d, .{ (in_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                            .src_va = rk.o_va + @as(u64, g) * o_grp_in * 2,
                            .dst_va = rk.q_idx_va,
                            .m_tokens = m_tokens,
                            .width = o_grp_in,
                            .src_stride = row_in_stride,
                            .dst_stride = o_grp_in,
                        });
                        try self.quantizeAct(rk, rk.q_idx_va, m_tokens, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                        try self.submitMat(rk, lay.wo_a_groups[g], rk.q_idx_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.norm_out_va);
                        try self.sub(rk, rk.k.strided_copy_2d, .{ (out_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                            .src_va = rk.norm_out_va,
                            .dst_va = rk.grouped_va + @as(u64, g) * o_rank * 2,
                            .m_tokens = m_tokens,
                            .width = o_rank,
                            .src_stride = o_rank,
                            .dst_stride = row_out_stride,
                        });
                    }
                }
                const o_tot = o_groups_loc * o_rank;
                try self.quantizeActWithOff(rk, rk.grouped_va, m_tokens, o_tot, lay.wo_b.colOff(), rk.x_i8_va, rk.x_sc_va);
                try self.submitMat(rk, lay.wo_b, rk.grouped_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.delta_va);
            }

            if (self.ranks.len > 1) {
                try self.allReduceF16(getDeltaVa, @as(usize, m_tokens) * h);
            }

            for (self.ranks, 0..) |*rk, ri| {
                // 6. FFN Delayed mHC + router + shared expert
                if (do_prof) try profTick.tick(self, &p_acc, 4, &t_ph);
                const lay = &rk.w.layers[li];
                const plan = rk.w.tp_plan;
                const sh_inter_loc = plan.shared_inter_local;
                const mtl = rk.k.metal;
                const cur_gates_va = cur_gates_vas[ri];
                const cur_prev_gates_va = cur_prev_gates_vas[ri];

                try self.sub(rk, rk.k.mhc_combine, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                    .res_va = rk.res_va,
                    .delta_va = rk.delta_va,
                    .gates_va = cur_gates_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .res_is_f32 = res_f32,
                    .pad0 = 0,
                });

                const use_ffn_p1_r25 = (mtl != null and m_tokens <= 8 and mtl.?.mhc_gates_p1_r25 != null);
                const ffn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                    .res_va = rk.res_va,
                    .fn_va = lay.hc_ffn.fn_va,
                    .base_va = lay.hc_ffn.base_va,
                    .scale_va = lay.hc_ffn.scale_va,
                    .part_va = rk.mhc_part_va,
                    .out_gates_va = cur_prev_gates_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .n_chunks = if (use_ffn_p1_r25) 8 else 64,
                    .sinkhorn_iters = mc.hc_sinkhorn_iters,
                    .hc_eps = mc.hc_eps,
                    .rms_eps = eps,
                    .res_is_f32 = res_f32,
                    .pad0 = 0,
                };
                if (mtl != null and m_tokens >= 64 and mtl.?.mhc_gates_pf_nax != null and mtl.?.mhc_gates_pf_sq_p2 != null) {
                    try self.sub(rk, mtl.?.mhc_gates_pf_nax.?, .{ 1, (m_tokens + 15) / 16, 1 }, .{ 128, 1, 1 }, ffn_mhc_args);
                    try self.sub(rk, mtl.?.mhc_gates_pf_sq_p2.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, ffn_mhc_args);
                } else if (use_ffn_p1_r25) {
                    try self.sub(rk, mtl.?.mhc_gates_p1_r25.?, .{ m_tokens, 25, 8 }, .{ 128, 1, 1 }, ffn_mhc_args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc_args);
                } else {
                    try self.sub(rk, rk.k.mhc_gates_p1, .{ m_tokens, 64, 1 }, .{ 128, 1, 1 }, ffn_mhc_args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc_args);
                }
                const sh_w1 = lay.shared_w1;
                const sh_w3 = lay.shared_w3;
                const ffn_need_norm_i8 = (rk.w.quant_mode == .hi2_v6);
                const ffn_fused_norm_k: ?hal.KernelDesc = if (mtl) |m_k| m_k.ds41_rmsnorm_fwht_i8 else rk.k.ds41_rmsnorm_fwht_i8;
                const ffn_fused_norm = (ffn_fused_norm_k != null and ffn_need_norm_i8 and res_f32 != 0 and rk.w.mc.hi2_rot_in <= 128 and (h & 127) == 0 and h <= 5120);
                if (ffn_fused_norm) {
                    try self.sub(rk, ffn_fused_norm_k.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                        .x_va = rk.res_va,
                        .w_va = lay.ffn_norm_va,
                        .out_f16_va = rk.norm_out_va,
                        .out_i8_va = rk.x_i8_va,
                        .out_sc_va = rk.x_sc_va,
                        .prev_gates_va = cur_gates_va,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .in_stride = 4 * h,
                        .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                        .in_is_f32 = 2,
                        .rot_in = rk.w.mc.hi2_rot_in,
                        .col_off = 0,
                        .seed = rk.w.mc.hi2_col_seed,
                        .eps = eps,
                        .has_prev = 1,
                    });
                } else {
                    try self.sub(rk, rk.k.mhc_pre_mix, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                        .res_va = rk.res_va,
                        .prev_gates_va = cur_gates_va,
                        .out_va = rk.layer_in_va,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .has_prev = 1,
                        .io_flags = if (res_f32 != 0) 3 else 0,
                    });
                    try self.sub(rk, rk.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = rk.layer_in_va,
                        .w_va = lay.ffn_norm_va,
                        .out_va = rk.norm_out_va,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .in_stride = h,
                        .out_stride = h,
                        .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                        .in_is_f32 = res_f32,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });
                    try self.quantizeAct(rk, rk.norm_out_va, m_tokens, h, rk.x_i8_va, rk.x_sc_va);
                }

                const rt_args = abi.Hix2Ds41RouterSplitArgs{
                    .x_va = rk.norm_out_va,
                    .gate_w_va = lay.gate_w_va,
                    .gate_bias_va = lay.gate_bias_va,
                    .scores_va = rk.router_sc_va,
                    .choices_va = rk.router_ch_va,
                    .out_eids_va = rk.eids_va,
                    .out_weights_va = rk.eweights_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .n_experts = ne,
                    .top_k = tk,
                    .w_is_bf16 = @intFromBool(lay.gate_w_is_bf16),
                    .scoring_sqrtsoftplus = @intFromBool(mc.scoring_func_sqrtsoftplus),
                    .norm_topk_prob = @intFromBool(mc.norm_topk_prob),
                    .routed_scaling_factor = mc.routed_scaling_factor,
                };
                if (mtl != null and m_tokens >= 64 and mtl.?.router_pf_nax != null and mtl.?.router_p2_raw != null) {
                    try self.sub(rk, mtl.?.router_pf_nax.?, .{ (ne + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, rt_args);
                    try self.sub(rk, mtl.?.router_p2_raw.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
                } else {
                    try self.sub(rk, rk.k.router_p1, .{ (ne + 7) / 8, m_tokens, 1 }, .{ 256, 1, 1 }, rt_args);
                    try self.sub(rk, rk.k.router_p2, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
                }

                if (plan.shared_active) {
                    const sw1 = sh_w1.?;
                    const sw3 = sh_w3.?;
                    const sw2 = lay.shared_w2.?;
                    if (mtl != null and rk.w.quant_mode == .hi2_v6 and m_tokens <= 8 and !lay.shared_w13_has_cb3 and lay.shared_w13_descs_va != 0) {
                        const sh_args = abi.Hix2V5GemvA8Args{
                            .x_i8_va = rk.x_i8_va,
                            .x_sc_va = rk.x_sc_va,
                            .desc_va = lay.shared_w13_descs_va,
                            .router_ids_va = 0,
                            .out_va = rk.gate_buf_va,
                            .m_tokens = if (m_tokens == 1) 2 else m_tokens,
                            .out_stride = sh_inter_loc,
                            .expert_mod = 2,
                            .x_src_div = if (m_tokens == 1) 2 else m_tokens,
                            .out_f32 = 0,
                            .use_slc = 0,
                        };
                        if (m_tokens == 1) {
                            const m1_sh = self.selectM1KernelForDesc(rk, sw1.hi2v6.desc, true);
                            try self.sub(rk, m1_sh.kd, .{ (sh_inter_loc + m1_sh.row_div - 1) / m1_sh.row_div, 2, 1 }, m1_sh.blk, sh_args);
                        } else {
                            try self.sub(rk, mtl.?.v6_wo_a_dsv41_sk16_m8, .{ (sh_inter_loc + 15) / 16, 2, 1 }, .{ 512, 1, 1 }, sh_args);
                        }
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (m_tokens * sh_inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.gate_buf_va + @as(u64, m_tokens) * sh_inter_loc * 2,
                            .out_va = rk.gate_buf_va,
                            .n_rows = m_tokens,
                            .inter_dim = sh_inter_loc,
                            .in_stride = sh_inter_loc,
                            .out_stride = sh_inter_loc,
                            .limit = mc.swiglu_limit,
                            .pad0 = 0,
                        });
                        try self.quantizeActWithOff(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, sw2.colOff(), rk.x_i8_alt_va, rk.x_sc_alt_va);
                        try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                    } else if (!self.is_metal and rk.w.quant_mode == .hi2_v6 and rk.k.ds41_clamped_swiglu_fwht_i8 != null and (sh_inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        try self.submitMat(rk, sw1, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.gate_buf_va);
                        try self.submitMat(rk, sw3, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.up_buf_va);
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_alt_va,
                            .out_sc_va = rk.x_sc_alt_va,
                            .n_rows = m_tokens,
                            .inter_dim = sh_inter_loc,
                            .in_stride = sh_inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = sw2.colOff(),
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = mc.swiglu_limit,
                            .pad0 = 0,
                        });
                        try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                    } else {
                        try self.submitMat(rk, sw1, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.gate_buf_va);
                        try self.submitMat(rk, sw3, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.up_buf_va);
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (m_tokens * sh_inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_va = rk.gate_buf_va,
                            .n_rows = m_tokens,
                            .inter_dim = sh_inter_loc,
                            .in_stride = sh_inter_loc,
                            .out_stride = sh_inter_loc,
                            .limit = mc.swiglu_limit,
                            .pad0 = 0,
                        });
                        try self.quantizeActWithOff(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, sw2.colOff(), rk.x_i8_alt_va, rk.x_sc_alt_va);
                        try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                    }
                }
            }

            // 7. Routed MoE
            if (do_prof) try profTick.tick(self, &p_acc, 5, &t_ph);
            const lay0 = &self.ranks[0].w.layers[li];
            const need_wave_host: bool = switch (lay0.experts) {
                .hi2v6 => |eb| eb.offloaded,
                .mxfp => |eb| eb.offloaded,
            };
            const pairs = m_tokens * tk;

            if (self.is_metal) {
                const rk = &self.ranks[0];
                const lay = &rk.w.layers[li];
                switch (lay.experts) {
                    .mxfp => |eb| {
                        const inter_loc = eb.w1_rows_local;
                        const mk = rk.mk_opt.?;
                        if (!eb.moe_resident) try self.resolveOffloadedMoEMap(rk, eb.moe_pool_layer_idx, pairs);
                        const use_moe_gemv = (m_tokens <= 4);
                        const block_m: u32 = if (use_moe_gemv) 8 else 32;
                        try self.sub(rk, mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MxfpMoeSortArgs{
                            .eids_va = rk.eids_va,
                            .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                            .expert_ids_va = rk.moe_act_eids_va,
                            .num_tokens_post_padded_va = rk.moe_n_pad_va,
                            .size_m = m_tokens,
                            .top_k = tk,
                            .n_experts = ne,
                            .block_m = block_m,
                            .identity_routes = 0,
                            .pad0 = 0,
                        });
                        const max_act_blocks: u32 = (pairs + @min(pairs, ne) * (block_m - 1) + block_m - 1) / block_m;
                        if (!eb.moe_resident) {
                            const remap_k = rk.remap_i32_k orelse return error.MissingKernel;
                            try self.sub(rk, remap_k, .{ (max_act_blocks + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RemapI32Args{
                                .map_va = rk.moe_slot_map_s.va,
                                .vals_va = rk.moe_act_eids_va,
                                .n_elems = max_act_blocks,
                                .map_len = ne,
                            });
                        }
                        if (!eb.is_mxfp8) {
                            const k13 = if (use_moe_gemv) mk.mxfp4_moe_gemv else mk.mxfp4_moe_gemm;
                            const gx13: u32 = if (use_moe_gemv) (inter_loc + 1) / 2 else (inter_loc + 63) / 64;
                            const blk13: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp4MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.gate_buf_va,
                                .b_q_va = eb.w1_q_va,
                                .b_scale_va = eb.w1_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes / 4,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .out_f32 = 0,
                            });
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp4MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.up_buf_va,
                                .b_q_va = eb.w3_q_va,
                                .b_scale_va = eb.w3_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes / 4,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .out_f32 = 0,
                            });
                        } else {
                            const k13 = if (use_moe_gemv) mk.mxfp8_moe_gemv else mk.mxfp8_moe_gemm;
                            const gx13: u32 = if (use_moe_gemv) (inter_loc + 1) / 2 else (inter_loc + 63) / 64;
                            const blk13: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp8MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.gate_buf_va,
                                .b_q_va = eb.w1_q_va,
                                .b_scale_va = eb.w1_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .group_size = 32,
                                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .a_scale_k_groups = 0,
                                .out_f32 = 0,
                                .pad = 0,
                            });
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp8MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.up_buf_va,
                                .b_q_va = eb.w3_q_va,
                                .b_scale_va = eb.w3_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .group_size = 32,
                                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .a_scale_k_groups = 0,
                                .out_f32 = 0,
                                .pad = 0,
                            });
                        }
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_va = rk.gate_buf_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .out_stride = inter_loc,
                            .limit = mc.swiglu_limit,
                            .pad0 = 0,
                        });
                        if (!eb.is_mxfp8) {
                            const k2 = if (use_moe_gemv) mk.mxfp4_moe_gemv else mk.mxfp4_moe_gemm;
                            const gx2: u32 = if (use_moe_gemv) (h + 1) / 2 else (h + 63) / 64;
                            const blk2: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k2, .{ gx2, max_act_blocks, 1 }, blk2, abi.Hix2Mxfp4MoeArgs{
                                .a_va = rk.gate_buf_va,
                                .a_scale_va = 0,
                                .c_va = rk.routed_out_va,
                                .b_q_va = eb.w2_q_va,
                                .b_scale_va = eb.w2_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = pairs,
                                .size_n = h,
                                .size_k = inter_loc,
                                .top_k = 1,
                                .expert_weight_stride = eb.w2_q_stride_bytes / 4,
                                .expert_scales_stride = eb.w2_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .out_f32 = 0,
                            });
                        } else {
                            const k2 = if (use_moe_gemv) mk.mxfp8_moe_gemv else mk.mxfp8_moe_gemm;
                            const gx2: u32 = if (use_moe_gemv) (h + 1) / 2 else (h + 63) / 64;
                            const blk2: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k2, .{ gx2, max_act_blocks, 1 }, blk2, abi.Hix2Mxfp8MoeArgs{
                                .a_va = rk.gate_buf_va,
                                .a_scale_va = 0,
                                .c_va = rk.routed_out_va,
                                .b_q_va = eb.w2_q_va,
                                .b_scale_va = eb.w2_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = pairs,
                                .size_n = h,
                                .size_k = inter_loc,
                                .group_size = 32,
                                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                                .top_k = 1,
                                .expert_weight_stride = eb.w2_q_stride_bytes,
                                .expert_scales_stride = eb.w2_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .a_scale_k_groups = 0,
                                .out_f32 = 0,
                                .pad = 0,
                            });
                        }
                    },
                    .hi2v6 => |eb| {
                        const inter_loc = eb.w1_rows_local;
                        const mk = rk.k.metal.?;
                        const use_dsv41_moe = !eb.has_cb3;
                        const use_moe_nax = (m_tokens >= 64 and mc.hi2_blk_k == 0 and !eb.has_blk_scales and !eb.has_cb3 and (inter_loc & 15) == 0 and (h & 63) == 0);
                        const use_chunked_moe = use_moe_nax and m_tokens >= 1024 and mk.moe_make_chunks != null and mk.v6_moe_nax_bucketed_bm64_bk128_chunked != null;
                        const use_fused_m1_w13 = (m_tokens == 1) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_m1_w13_swiglu != null);
                        const use_fused_m8_w13_opt = (m_tokens > 1 and m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_w13_soa_h4_opt != null);
                        const use_fused_m8_w13 = use_fused_m8_w13_opt or ((m_tokens > 1 and m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_w13_soa_h4 != null));
                        if (m_tokens > 1) {
                            const max_act_u = @min(pairs, ne);
                            try self.sub(rk, rk.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                                .eids_va = rk.eids_va,
                                .active_eids_va = rk.moe_act_eids_va,
                                .active_offs_va = rk.moe_act_offs_va,
                                .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                .pairs = pairs,
                                .n_experts = ne,
                            });
                            if (use_chunked_moe) {
                                const max_chunks: u32 = max_act_u + pairs / 64;
                                try self.sub(rk, mk.moe_make_chunks.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                                    .eids_va = 0,
                                    .active_eids_va = rk.moe_chunks_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = 0,
                                    .pairs = max_act_u,
                                    .n_experts = max_chunks,
                                });
                                const chk_k = if (lay.moe_all_soa_shfl and mk.v6_moe_nax_bk128_shfl != null)
                                    mk.v6_moe_nax_bk128_shfl.?
                                else
                                    mk.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
                                try self.sub(rk, chk_k, .{ (inter_loc + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w1_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .chunks_va = rk.moe_chunks_va,
                                    .out_va = rk.gate_buf_va,
                                    .max_chunks = max_chunks,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                                try self.sub(rk, chk_k, .{ (inter_loc + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w3_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .chunks_va = rk.moe_chunks_va,
                                    .out_va = rk.up_buf_va,
                                    .max_chunks = max_chunks,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            } else if (use_fused_m8_w13) {
                                const w13_k = if (use_fused_m8_w13_opt) mk.v6_moe_bucketed_w13_soa_h4_opt.? else mk.v6_moe_bucketed_w13_soa_h4.?;
                                const w13_blk: [3]u32 = if (use_fused_m8_w13_opt) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                                try self.sub(rk, w13_k, .{ (inter_loc + 15) / 16, max_act_u, 1 }, w13_blk, abi.Hix2V6MoeW13Args{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .w1_desc_va = eb.w1_descs_va,
                                    .w3_desc_va = eb.w3_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.gate_buf_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    .grid_z = 1,
                                    .swiglu_limit = mc.swiglu_limit,
                                    ._pad0 = 0,
                                });
                            } else {
                                const use_bk128 = use_moe_nax and m_tokens >= 3072 and mk.v6_moe_nax_bucketed_bm64_bk128 != null;
                                const moe_k13 = if (use_bk128)
                                    mk.v6_moe_nax_bucketed_bm64_bk128.?
                                else if (use_moe_nax)
                                    (if (m_tokens >= 3072) mk.v6_moe_nax_bucketed_bm64 else mk.v6_moe_nax_bucketed)
                                else
                                    (if (use_dsv41_moe) mk.v6_gemv_a8_dsv41_bucketed_lds_u4 else mk.v6_gemv_a8_bucketed);
                                const grid_x13: u32 = if (use_moe_nax) (inter_loc + 63) / 64 else (inter_loc + 15) / 16;
                                const blk13: [3]u32 = if (use_bk128) .{ 256, 1, 1 } else if (use_moe_nax or use_dsv41_moe) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                                try self.sub(rk, moe_k13, .{ grid_x13, max_act_u, 1 }, blk13, abi.Hix2V6BucketGemvArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w1_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.gate_buf_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                                try self.sub(rk, moe_k13, .{ grid_x13, max_act_u, 1 }, blk13, abi.Hix2V6BucketGemvArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w3_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.up_buf_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            }
                        } else if (use_fused_m1_w13) {
                            try self.sub(rk, mk.v6_moe_m1_w13_swiglu.?, .{ (inter_loc + 15) / 16, pairs, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeM1W13Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .w1_desc_va = eb.w1_descs_va,
                                .w3_desc_va = eb.w3_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.gate_buf_va,
                                .m_tokens = pairs,
                                .out_stride = inter_loc,
                                .expert_mod = ne,
                                .x_src_div = tk,
                                .out_f32 = 0,
                                .limit = mc.swiglu_limit,
                            });
                        } else {
                            const moe_sel13 = self.selectM1Kernel(rk, use_dsv41_moe);
                            try self.sub(rk, moe_sel13.kd, .{ (inter_loc + moe_sel13.row_div - 1) / moe_sel13.row_div, pairs, 1 }, moe_sel13.blk, abi.Hix2V5GemvA8Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .desc_va = eb.w1_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.gate_buf_va,
                                .m_tokens = pairs,
                                .out_stride = inter_loc,
                                .expert_mod = ne,
                                .x_src_div = tk,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                            try self.sub(rk, moe_sel13.kd, .{ (inter_loc + moe_sel13.row_div - 1) / moe_sel13.row_div, pairs, 1 }, moe_sel13.blk, abi.Hix2V5GemvA8Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .desc_va = eb.w3_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.up_buf_va,
                                .m_tokens = pairs,
                                .out_stride = inter_loc,
                                .expert_mod = ne,
                                .x_src_div = tk,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                        }
                        if (!use_fused_m1_w13 and !use_fused_m8_w13) {
                            try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                                .gate_va = rk.gate_buf_va,
                                .up_va = rk.up_buf_va,
                                .out_va = rk.gate_buf_va,
                                .n_rows = pairs,
                                .inter_dim = inter_loc,
                                .in_stride = inter_loc,
                                .out_stride = inter_loc,
                                .limit = mc.swiglu_limit,
                                .pad0 = 0,
                            });
                        }
                        try self.quantizeAct(rk, rk.gate_buf_va, pairs, inter_loc, rk.x_i8_va, rk.x_sc_va);
                        if (m_tokens > 1) {
                            const max_act_u = @min(pairs, ne);
                            if (use_chunked_moe) {
                                const max_chunks: u32 = max_act_u + pairs / 64;
                                const chk_k2 = if (lay.moe_all_soa_shfl and mk.v6_moe_nax_bk128_shfl != null)
                                    mk.v6_moe_nax_bk128_shfl.?
                                else
                                    mk.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
                                try self.sub(rk, chk_k2, .{ (h + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w2_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .chunks_va = rk.moe_chunks_va,
                                    .out_va = rk.routed_out_va,
                                    .max_chunks = max_chunks,
                                    .out_stride = h,
                                    .expert_mod = ne,
                                    .x_src_div = 1,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            } else {
                                const use_bkt_soa_w4 = !use_moe_nax and (m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_soa_h4_w4 != null);
                                const use_bkt_soa_w2 = use_bkt_soa_w4 or (!use_moe_nax and (m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_soa_h4 != null));
                                const use_bk128_2 = use_moe_nax and m_tokens >= 3072 and mk.v6_moe_nax_bucketed_bm64_bk128 != null;
                                const moe_k2 = if (use_bk128_2)
                                    mk.v6_moe_nax_bucketed_bm64_bk128.?
                                else if (use_moe_nax)
                                    (if (m_tokens >= 3072) mk.v6_moe_nax_bucketed_bm64 else mk.v6_moe_nax_bucketed)
                                else if (use_bkt_soa_w4)
                                    mk.v6_moe_bucketed_soa_h4_w4.?
                                else if (use_bkt_soa_w2)
                                    mk.v6_moe_bucketed_soa_h4.?
                                else
                                    (if (use_dsv41_moe) mk.v6_gemv_a8_dsv41_bucketed_lds_u4 else mk.v6_gemv_a8_bucketed);
                                const grid_x2: u32 = if (use_moe_nax) (h + 63) / 64 else (h + 15) / 16;
                                const blk2: [3]u32 = if (use_bkt_soa_w4) .{ 128, 1, 1 } else if (use_bk128_2 or use_bkt_soa_w2) .{ 256, 1, 1 } else if (use_moe_nax or use_dsv41_moe) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                                try self.sub(rk, moe_k2, .{ grid_x2, max_act_u, 1 }, blk2, abi.Hix2V6BucketGemvArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w2_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.routed_out_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = h,
                                    .expert_mod = ne,
                                    .x_src_div = 1,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            }
                        } else {
                            const moe_sel2 = self.selectM1Kernel(rk, use_dsv41_moe);
                            try self.sub(rk, moe_sel2.kd, .{ (h + moe_sel2.row_div - 1) / moe_sel2.row_div, pairs, 1 }, moe_sel2.blk, abi.Hix2V5GemvA8Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .desc_va = eb.w2_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.routed_out_va,
                                .m_tokens = pairs,
                                .out_stride = h,
                                .expert_mod = ne,
                                .x_src_div = 1,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                        }
                    },
                }
            } else if (!need_wave_host) {
                for (self.ranks) |*rk| {
                    const lay = &rk.w.layers[li];
                    const n_exp_arg: u32 = switch (lay.experts) {
                        .hi2v6 => |eb| eb.n_experts_local,
                        .mxfp => |eb| eb.n_experts_local,
                    };
                    const is_ep: bool = switch (lay.experts) {
                        .hi2v6 => |eb| eb.is_ep,
                        .mxfp => |eb| eb.is_ep,
                    };
                    var rids_va = rk.eids_va;
                    if (is_ep) {
                        try self.sub(rk, rk.k.ds41_ep_filter_routes.?, .{ (pairs + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EpFilterArgs{
                            .in_eids_va = rk.eids_va,
                            .in_weights_va = rk.eweights_va,
                            .out_eids_va = rk.wave_eids_va,
                            .out_weights_va = rk.wave_eweights_va,
                            .pairs = pairs,
                            .n_experts = ne,
                            .ep_rank = rk.w.tp_plan.tp_rank,
                            .ep_world = rk.w.tp_plan.tp_world,
                        });
                        rids_va = rk.wave_eids_va;
                    }
                    try self.submitRdnaRoutedMoeDispatch(rk, lay, m_tokens, tk, rk.w.tp_plan.moe_inter_local, h, mc.swiglu_limit, rids_va, n_exp_arg, pairs);
                }
            } else {
                // Offloaded or EP wave-partitioned dispatch across ranks.
                try self.syncAll();
                try self.ranks[0].scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(self.host_rids[0..pairs]), self.ranks[0].eids_s);
                try self.ranks[0].scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(self.host_wts[0..pairs]), self.ranks[0].eweights_s);

                if (self.ranks.len <= 1) {
                    try self.runRankMoEOffloadWaves(&self.ranks[0], li, m_tokens, tk, h, mc.swiglu_limit, ne, pairs);
                } else {
                    var worker_errs: [abi.HIX2_TP_MAX_WORLD]?anyerror = @splat(null);
                    var threads: [abi.HIX2_TP_MAX_WORLD]?std.Thread = @splat(null);
                    errdefer {
                        for (1..self.ranks.len) |rj| {
                            if (threads[rj]) |th| {
                                th.join();
                                threads[rj] = null;
                            }
                        }
                    }
                    for (1..self.ranks.len) |ri| {
                        threads[ri] = try std.Thread.spawn(.{}, runRankMoEOffloadWorker, .{
                            self,
                            &self.ranks[ri],
                            li,
                            m_tokens,
                            tk,
                            h,
                            mc.swiglu_limit,
                            ne,
                            pairs,
                            &worker_errs[ri],
                        });
                    }
                    const r0_res = self.runRankMoEOffloadWaves(&self.ranks[0], li, m_tokens, tk, h, mc.swiglu_limit, ne, pairs);
                    for (1..self.ranks.len) |ri| {
                        if (threads[ri]) |th| {
                            th.join();
                            threads[ri] = null;
                        }
                    }
                    try r0_res;
                    for (1..self.ranks.len) |ri| {
                        if (worker_errs[ri]) |e| return e;
                    }
                }
            }

            if (self.ranks.len == 1 and self.ranks[0].k.metal != null and self.ranks[0].k.metal.?.moe_accum_mhc_combine != null) {
                const rk = &self.ranks[0];
                try self.sub(rk, rk.k.metal.?.moe_accum_mhc_combine.?, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumMhcArgs{
                    .routed_va = rk.routed_out_va,
                    .shared_va = rk.shared_out_va,
                    .weights_va = rk.eweights_va,
                    .res_va = rk.res_va,
                    .gates_va = cur_prev_gates_vas[0],
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .top_k = tk,
                    .has_shared = @intFromBool(rk.w.tp_plan.shared_active),
                    .res_is_f32 = res_f32,
                    .pad0 = 0,
                });
            } else {
                const lay0_is_ep: bool = switch (lay0.experts) {
                    .hi2v6 => |eb| eb.is_ep,
                    .mxfp => |eb| eb.is_ep,
                };
                const accum_use_wave_wts = (!self.is_metal and !need_wave_host and lay0_is_ep);
                for (self.ranks) |*rk| {
                    try self.sub(rk, rk.k.moe_accum, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumArgs{
                        .routed_va = rk.routed_out_va,
                        .shared_va = rk.shared_out_va,
                        .weights_va = if (accum_use_wave_wts) rk.wave_eweights_va else rk.eweights_va,
                        .out_va = rk.delta_va,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .top_k = tk,
                        .has_shared = @intFromBool(rk.w.tp_plan.shared_active),
                    });
                }

                if (self.ranks.len > 1) {
                    try self.allReduceF16(getDeltaVa, @as(usize, m_tokens) * h);
                }

                for (self.ranks, 0..) |*rk, ri| {
                    try self.sub(rk, rk.k.mhc_combine, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                        .res_va = rk.res_va,
                        .delta_va = rk.delta_va,
                        .gates_va = cur_prev_gates_vas[ri],
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .res_is_f32 = res_f32,
                        .pad0 = 0,
                    });
                }
            }
            if (do_prof) try profTick.tick(self, &p_acc, 6, &t_ph);
            has_prev = true;
        }

        // Collapse 4 streams (last token or all verify tokens) + final norm + LM head + greedy argmax
        const rk0 = &self.ranks[0];
        const n_out: u32 = if (want_all_logits) m_tokens else 1;
        const head_tp = (self.ranks.len > 1 and rk0.w.tp_plan.head_sharded and !want_all_logits and rk0.k.argmax_pair_f32 != null and self.tp_group != null);
        const lm_batched = self.is_metal and (n_out > 1 and n_out <= 8);
        if (head_tp) {
            var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var id_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            for (self.ranks, 0..) |*rk, ri| {
                const out_res_va = if (want_all_logits) rk.res_va else rk.res_va + @as(u64, m_tokens - 1) * hc * h * res_elem_bytes;
                const out_pg_va = if (want_all_logits) cur_prev_gates_vas[ri] else cur_prev_gates_vas[ri] + @as(u64, m_tokens - 1) * 24 * 4;
                try self.sub(rk, rk.k.mhc_collapse, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                    .res_va = out_res_va,
                    .prev_gates_va = out_pg_va,
                    .norm_w_va = rk.w.norm_va,
                    .out_va = rk.hidden_last_va,
                    .m_tokens = n_out,
                    .hidden = h,
                    .has_prev = @intFromBool(has_prev),
                    .w_is_bf16 = @intFromBool(rk.w.norm_is_bf16),
                    .rms_eps = eps,
                    .res_is_f32 = res_f32,
                });
                const v_loc = rk.w.tp_plan.head_vocab_local;
                try self.sub(rk, rk.k.dense_bf16_gemv, .{ (v_loc + 3) / 4, if (lm_batched) 1 else n_out, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                    .x_va = rk.hidden_last_va,
                    .w_va = rk.w.head_va,
                    .out_va = rk.logits_s.va,
                    .m_tokens = n_out,
                    .n_rows = v_loc,
                    .k_cols = h,
                    .w_is_bf16 = @intFromBool(rk.w.head_is_bf16),
                    .out_f32 = 1,
                    .pad0 = if (lm_batched) 1 else 0,
                });
                try self.sub(rk, rk.k.argmax_pair_f32.?, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                    .logits_va = rk.logits_s.va,
                    .out_vals_va = rk.argmax_val_s.va,
                    .out_ids_va = rk.next_tok_s.va,
                    .m_tokens = n_out,
                    .vocab = v_loc,
                });
                val_vas[ri] = rk.argmax_val_s.va;
                id_vas[ri] = rk.next_tok_s.va;
                vocab_offs[ri] = rk.w.tp_plan.head_vocab_offset;
            }
            const w = self.ranks.len;
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], id_vas[0..w], id_vas[0..w], vocab_offs[0..w], n_out, self.tp_queues[0..w], null);
        } else {
            const out_res_va = if (want_all_logits) rk0.res_va else rk0.res_va + @as(u64, m_tokens - 1) * hc * h * res_elem_bytes;
            const out_pg_va = if (want_all_logits) cur_prev_gates_vas[0] else cur_prev_gates_vas[0] + @as(u64, m_tokens - 1) * 24 * 4;
            try self.sub(rk0, rk0.k.mhc_collapse, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                .res_va = out_res_va,
                .prev_gates_va = out_pg_va,
                .norm_w_va = rk0.w.norm_va,
                .out_va = rk0.hidden_last_va,
                .m_tokens = n_out,
                .hidden = h,
                .has_prev = @intFromBool(has_prev),
                .w_is_bf16 = @intFromBool(rk0.w.norm_is_bf16),
                .rms_eps = eps,
                .res_is_f32 = res_f32,
            });
            try self.sub(rk0, rk0.k.dense_bf16_gemv, .{ (mc.vocab_size + 3) / 4, if (lm_batched) 1 else n_out, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                .x_va = rk0.hidden_last_va,
                .w_va = rk0.w.head_va,
                .out_va = rk0.logits_s.va,
                .m_tokens = n_out,
                .n_rows = mc.vocab_size,
                .k_cols = h,
                .w_is_bf16 = @intFromBool(rk0.w.head_is_bf16),
                .out_f32 = 1,
                .pad0 = if (lm_batched) 1 else 0,
            });
            try self.sub(rk0, rk0.k.argmax_f32, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxArgs{
                .logits_va = rk0.logits_s.va,
                .out_ids_va = rk0.next_tok_s.va,
                .m_tokens = n_out,
                .vocab = mc.vocab_size,
            });
        }
        if (parity_graph) |pg| {
            const dg0 = &pg.ranks[0];
            if (cur_seg >= 1) {
                const s0 = seg_splits[0];
                const s1 = if (cur_seg >= 2) seg_splits[1] else dg0.patches.items.len;
                for (dg0.patches.items[s0..s1]) |*p| p.seg_idx = 1;
                if (cur_seg >= 2) {
                    for (dg0.patches.items[s1..]) |*p| p.seg_idx = 2;
                }
            }
            for (0..self.ranks.len) |ri| {
                pg.ranks[ri].seg_count = if (ri == 0) cur_seg + 1 else 1;
            }
        }
        if (do_prof) {
            try profTick.tick(self, &p_acc, 7, &t_ph);
            std.debug.print(
                "[DSV41-PROF m={d} pos={d}] engram_gpu={d:.2}ms qkv={d:.2}ms comp_idx={d:.2}ms mla={d:.2}ms wo={d:.2}ms ffn_sh={d:.2}ms moe={d:.2}ms lm={d:.2}ms | sum={d:.2}ms\n",
                .{ m_tokens, start_pos, p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7], p_acc[0] + p_acc[1] + p_acc[2] + p_acc[3] + p_acc[4] + p_acc[5] + p_acc[6] + p_acc[7] },
            );
        }
    }

    fn getOrInitKvGraphSet(self: *Runner, kv: *const KvState) *KvDecodeGraphSet {
        for (&self.decode_graphs) |*gs| {
            if (gs.kv_window_va == kv.window_va) return gs;
        }
        for (&self.decode_graphs) |*gs| {
            if (gs.kv_window_va == 0) {
                gs.kv_window_va = kv.window_va;
                return gs;
            }
        }
        const slot = self.next_graph_slot % self.decode_graphs.len;
        self.next_graph_slot += 1;
        self.decode_graphs[slot].deinit(self.allocator);
        self.decode_graphs[slot].kv_window_va = kv.window_va;
        return &self.decode_graphs[slot];
    }

    fn getOrInitKvVerifyGraphSet(self: *Runner, kv: *const KvState) *KvVerifyGraphSet {
        for (&self.verify_graphs) |*gs| {
            if (gs.kv_window_va == kv.window_va) return gs;
        }
        for (&self.verify_graphs) |*gs| {
            if (gs.kv_window_va == 0) {
                gs.kv_window_va = kv.window_va;
                return gs;
            }
        }
        const slot = self.next_verify_graph_slot % self.verify_graphs.len;
        self.next_verify_graph_slot += 1;
        self.verify_graphs[slot].deinit(self.allocator);
        self.verify_graphs[slot].kv_window_va = kv.window_va;
        return &self.verify_graphs[slot];
    }

    pub fn forwardStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
    ) !u32 {
        return self.forwardStepWithPrefetch(kv, tokens, start_pos, ngram_opt, capture_dspark_taps, null);
    }

    pub fn forwardStepWithPrefetch(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
        next_prefetch: ?EngramPrefetchHint,
    ) !u32 {
        if (tokens.len == 0 or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        const rk0 = &self.ranks[0];
        const allow_graph = !self.prof_phases and !rk0.w.has_offloaded_moe and (rk0.w.expert_pager == null) and (!self.is_metal or self.ranks.len == 1);
        const graph_taps = (self.dspark_taps_va != 0);
        const use_graph = (allow_graph and tokens.len == 1 and start_pos >= 2 and capture_dspark_taps == graph_taps);
        const can_async_engram = (!rk0.w.has_offloaded_moe and !self.prof_phases and !self.rcfg.allow_no_engram and rk0.w.engram != null and (tokens.len >= 16 or (use_graph and self.ranks.len == 1)));
        var active_buf: u1 = 0;
        var has_async = false;
        var async_ptr: ?*AsyncEngramState = null;
        defer if (has_async) if (async_ptr) |ap| ap.join();

        const t_eng = std.Io.Timestamp.now(self.io, .awake);
        if (!use_graph and self.prefetch_eng.matches(kv.window_va, start_pos, tokens)) {
            active_buf = self.prefetch_eng.buf_idx;
            self.prefetch_eng.active = false;
            has_async = true;
            async_ptr = &self.engram_async_slots[active_buf];
        } else {
            self.cancelPrefetchEngram();
            if (can_async_engram) {
                has_async = try self.startEngramAsync(tokens, start_pos, ngram_opt, 0, &self.engram_async_slots[0]);
                if (has_async) async_ptr = &self.engram_async_slots[0];
            } else {
                try self.prepareEngram(tokens, start_pos, ngram_opt);
            }
        }
        if (self.prof_phases and (tokens.len == 1 or tokens.len >= 256)) {
            const eng_ms = @as(f64, @floatFromInt(t_eng.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds)) / 1.0e6;
            std.debug.print("[DSV41-PROF m={d} pos={d}] engram_host={d:.2}ms\n", .{ tokens.len, start_pos, eng_ms });
        }
        for (self.ranks) |*rk| {
            try rk.scratch_arena.copyIn(self.device, rk.ids_s, std.mem.sliceAsBytes(tokens));
        }

        if (use_graph) {
            const gs = self.getOrInitKvGraphSet(kv);
            const dg = &gs.parity[start_pos & 1];
            if (dg.n_ranks == 0) {
                var cap_ranks: usize = 0;
                errdefer {
                    for (0..cap_ranks) |ri| {
                        self.device.endGraphCapture(self.ranks[ri].q) catch {};
                    }
                    dg.deinit(self.allocator);
                }
                const seg0_bytes: usize = if (self.ranks.len == 1 and has_async) 256 * 1024 else 512 * 1024;
                for (self.ranks, 0..) |*rk, ri| {
                    dg.ranks[ri].segs[0] = try aql_graph.AqlGraph.init(self.allocator, self.device, rk.dev_idx, seg0_bytes);
                    dg.n_ranks += 1;
                    try self.device.beginGraphCapture(rk.q, &(dg.ranks[ri].segs[0].?));
                    cap_ranks += 1;
                }
                try self.runForwardImpl(kv, tokens, start_pos, dg, graph_taps, false, false, 0, null);
                for (0..cap_ranks) |ri| {
                    try self.device.endGraphCapture(self.ranks[ri].q);
                }
                cap_ranks = 0;
            } else {
                for (0..self.ranks.len) |ri| {
                    patchDecodeGraphRank(&dg.ranks[ri], &kv.ranks[ri], start_pos, &rk0.w.mc);
                }
            }
            if (self.ranks.len == 1) {
                try self.replaySegmentedGraphRank(&self.ranks[0], &dg.ranks[0], async_ptr);
                if (has_async) {
                    if (async_ptr) |ap| ap.join();
                    has_async = false;
                }
            } else {
                for (self.ranks, 0..) |*rk, ri| {
                    try self.device.replayGraph(rk.q, &(dg.ranks[ri].segs[0].?), rk.sig_ptr);
                    self.device.flushQueue(rk.q);
                }
                for (self.ranks) |*rk| {
                    try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
                }
                if (self.tp_group) |*tp| try tp.checkAbort();
            }
        } else {
            try self.runForwardImpl(kv, tokens, start_pos, null, capture_dspark_taps, false, false, active_buf, async_ptr);
            if (has_async) {
                if (async_ptr) |ap| ap.join();
                has_async = false;
            }
            if (self.ranks.len == 1) {
                try self.device.submitBarrier(rk0.q, &.{}, rk0.sig_ptr);
                if (next_prefetch) |np| {
                    try self.startPrefetchEngram(kv, np, active_buf ^ 1);
                }
                try self.device.waitSignal(rk0.q, rk0.sig_ptr, 60_000_000_000);
            } else {
                if (next_prefetch) |np| {
                    try self.startPrefetchEngram(kv, np, active_buf ^ 1);
                }
                try self.syncAll();
            }
        }

        var next_tok: u32 = 0;
        try rk0.scratch_arena.copyOut(self.device, std.mem.asBytes(&next_tok), .{
            .va = rk0.next_tok_s.va,
            .offset = rk0.next_tok_s.offset,
            .size = 4,
        });
        return next_tok;
    }

    pub fn forwardVerifyStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        out_logits_rows: ?[]f32,
        out_argmax: []u32,
    ) !void {
        if (self.ranks.len != 1) return error.UnsupportedTpWorld;
        const rk0 = &self.ranks[0];
        if (tokens.len == 0 or tokens.len > self.verify_logits_cap or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        if (out_argmax.len != tokens.len) return error.LengthMismatch;
        if (out_logits_rows) |lr| {
            if (lr.len != tokens.len * rk0.w.mc.vocab_size) return error.LengthMismatch;
        }
        self.cancelPrefetchEngram();
        const use_graph = (!self.prof_phases and !rk0.w.has_offloaded_moe and (rk0.w.expert_pager == null) and start_pos >= 2 and tokens.len <= mtp_mod.MAX_DRAFT_BLOCK + 1 and tokens.len <= kv.window_cap);
        var has_async = false;
        var async_ptr: ?*AsyncEngramState = null;
        defer if (has_async) if (async_ptr) |ap| ap.join();
        if (use_graph and !self.rcfg.allow_no_engram and rk0.w.engram != null) {
            has_async = try self.startEngramAsync(tokens, start_pos, ngram_opt, 0, &self.engram_async_slots[0]);
            if (has_async) async_ptr = &self.engram_async_slots[0];
        } else {
            try self.prepareEngram(tokens, start_pos, ngram_opt);
        }
        try self.saveVerifyBackup(kv, start_pos, @intCast(tokens.len));
        try rk0.scratch_arena.copyIn(self.device, rk0.ids_s, std.mem.sliceAsBytes(tokens));
        const graph_taps = (self.dspark_taps_va != 0);
        if (use_graph) {
            const vgs = self.getOrInitKvVerifyGraphSet(kv);
            const dg = &vgs.by_m[tokens.len][start_pos & 1];
            if (dg.n_ranks == 0) {
                const seg0_bytes: usize = if (has_async) 256 * 1024 else 512 * 1024;
                dg.ranks[0].segs[0] = try aql_graph.AqlGraph.init(self.allocator, self.device, rk0.dev_idx, seg0_bytes);
                dg.n_ranks = 1;
                errdefer dg.deinit(self.allocator);
                try self.device.beginGraphCapture(rk0.q, &(dg.ranks[0].segs[0].?));
                errdefer _ = self.device.endGraphCapture(rk0.q) catch {};
                try self.runForwardImpl(kv, tokens, start_pos, dg, graph_taps, true, true, 0, null);
                try self.device.endGraphCapture(rk0.q);
            } else {
                patchDecodeGraphRank(&dg.ranks[0], &kv.ranks[0], start_pos, &rk0.w.mc);
            }
            try self.replaySegmentedGraphRank(rk0, &dg.ranks[0], async_ptr);
            if (has_async) {
                if (async_ptr) |ap| ap.join();
                has_async = false;
            }
        } else {
            try self.runForwardImpl(kv, tokens, start_pos, null, graph_taps, true, true, 0, null);
            try self.syncRank(rk0);
        }
        try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_argmax), .{
            .va = rk0.next_tok_s.va,
            .offset = rk0.next_tok_s.offset,
            .size = tokens.len * 4,
        });
        if (out_logits_rows) |lr| {
            try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(lr), .{
                .va = rk0.logits_s.va,
                .offset = rk0.logits_s.offset,
                .size = tokens.len * rk0.w.mc.vocab_size * 4,
            });
        }
    }

    /// Reads the `f32` logits vector from the last single-output `forwardStep` call (length = `mc.vocab_size`).
    pub fn readLastLogits(self: *const Runner, out_logits: []f32) !void {
        const rk0 = &self.ranks[0];
        if (out_logits.len != rk0.w.mc.vocab_size) return error.LengthMismatch;
        if (self.ranks.len > 1 and rk0.w.tp_plan.head_sharded) {
            for (self.ranks) |*rk| {
                const off: usize = rk.w.tp_plan.head_vocab_offset;
                const v_loc: usize = rk.w.tp_plan.head_vocab_local;
                try rk.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_logits[off .. off + v_loc]), .{
                    .va = rk.logits_s.va,
                    .offset = rk.logits_s.offset,
                    .size = v_loc * 4,
                });
            }
        } else {
            try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_logits), rk0.logits_s);
        }
    }
};

test "deepseek41 validateEngramSupport validates Engram geometry cleanly" {
    var mc = model_config.ModelConfig{};
    mc.engram_layer_mask = 0;
    try validateEngramSupport(&mc, false);
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = ds41_cfg.DeepSeek41Defaults.engram_layer_mask;
    mc.engram_max_ngram_size = 4;
    mc.engram_n_heads = 8;
    mc.engram_head_dim = 256;
    try validateEngramSupport(&mc, false);
    try validateEngramSupport(&mc, true);
    mc.engram_head_dim = 17;
    try std.testing.expectError(error.UnsupportedEngramLayers, validateEngramSupport(&mc, false));
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = 0;
    mc.num_hidden_layers = 4;
    mc.quant_format = .mxfp4_mxfp8;
    try validateRunnerConfig(&mc, true);
    try validateRunnerConfigEx(&mc, true, .kfd_aql);
    mc.quant_format = .mxfp4;
    try validateRunnerConfig(&mc, true);
    try validateRunnerConfigEx(&mc, true, .kfd_aql);
    mc.quant_format = .mxfp8;
    try validateRunnerConfig(&mc, true);
    mc.quant_format = .none;
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfig(&mc, true));
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfigEx(&mc, true, .kfd_aql));

    mc.quant_format = .hi2_v6_1;
    mc.n_routed_experts = 513;
    try std.testing.expectError(error.UnsupportedModelDimensions, validateRunnerConfig(&mc, true));

    mc.n_routed_experts = 384;
    mc.kv_source_layer_ids_len = 1;
    mc.kv_source_layer_ids[0] = 2;
    mc.compress_ratios_len = 4;
    mc.compress_ratios = @splat(0);
    mc.compress_ratios[2] = 4;
    try std.testing.expectError(error.UnsupportedModelDimensions, validateRunnerConfig(&mc, true));

    mc.compress_ratios[2] = 2;
    try validateRunnerConfig(&mc, true);
    try validateRunnerConfigEx(&mc, true, .kfd_aql);

    mc.intermediate_size = 1024;
    mc.shared_expert_intermediate_size = 0;
    try std.testing.expectEqual(@as(u32, 1024), Runner.sharedInterDim(&mc));
    const base_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16 });
    mc.shared_expert_intermediate_size = 8192;
    try std.testing.expectEqual(@as(u32, 8192), Runner.sharedInterDim(&mc));
    const sh8_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16 });
    try std.testing.expect(sh8_scratch > base_scratch);
    mc.shared_expert_intermediate_size = 16384;
    const sh16_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16, .nax_row_chunk = 5120 });
    try std.testing.expect(sh16_scratch - sh8_scratch >= 8192 * 5120);

    // Wave A: TP-local / mode-aware scratch & compressed KV cand_s decoupling.
    mc.hidden_size = 5120;
    mc.num_attention_heads = 64;
    mc.head_dim = 512;
    mc.q_lora_rank = 1536;
    mc.o_lora_rank = 512;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    mc.n_routed_experts = 384;
    mc.kv_source_layer_ids_len = 1;
    mc.kv_source_layer_ids[0] = 3;
    mc.vocab_size = 129_280;
    mc.engram_n_heads = 8;
    mc.engram_head_dim = 256;
    mc.engram_max_ngram_size = 4;
    mc.dspark_target_layer_ids_len = 3;
    const rcfg262 = RunnerConfig{ .max_seq_len = 262_144, .max_chunk = 2048 };
    const kv_slot = KvState.estimateBytes(&mc, rcfg262);
    try std.testing.expect(kv_slot < 400 * 1024 * 1024);
    mc.quant_format = .mxfp4_mxfp8;
    const rdna_mxfp_tp8 = Runner.estimateScratchBytesEx(&mc, rcfg262, 8, 1, false, false, false, .mxfp4_mxfp8);
    mc.quant_format = .hi2_v6_1;
    const rdna_hi2_tp8 = Runner.estimateScratchBytesEx(&mc, rcfg262, 8, 0, false, false, false, .hi2_v6);
    const metal_hi2_tp1 = Runner.estimateScratchBytesEx(&mc, rcfg262, 1, 0, true, true, true, .hi2_v6);
    try std.testing.expect(rdna_hi2_tp8 + 450 * 1024 * 1024 < metal_hi2_tp1);
    try std.testing.expect(rdna_mxfp_tp8 + 600 * 1024 * 1024 < metal_hi2_tp1);
}

test "deepseek41 DecodeParityGraph deinit resets graph and patches for slot reuse" {
    const allocator = std.testing.allocator;
    var pg = DecodeParityGraph{};
    try pg.ranks[0].patches.append(allocator, .{ .ka_off = 4, .kind = .rope_pos });
    pg.n_ranks = 1;
    pg.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), pg.n_ranks);
    try std.testing.expect(pg.ranks[0].segs[0] == null);
    try std.testing.expectEqual(@as(u8, 0), pg.ranks[0].seg_count);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, &pg.ranks[0].seg_slot_masks);
    try std.testing.expectEqual(@as(usize, 0), pg.ranks[0].patches.items.len);
    try pg.ranks[0].patches.append(allocator, .{ .ka_off = 8, .kind = .idx_score_nax, .m_tokens = 6, .seg_idx = 2 });
    pg.n_ranks = 1;
    pg.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), pg.ranks[0].patches.items.len);
    const pf = PrefetchEngramState{ .active = true, .kv_window_va = 0x1000, .start_pos = 4096, .m_tokens = 3, .first_tok = 11, .last_tok = 33, .buf_idx = 1 };
    try std.testing.expect(pf.matches(0x1000, 4096, &.{ 11, 22, 33 }));
    try std.testing.expect(!pf.matches(0x2000, 4096, &.{ 11, 22, 33 }));
    try std.testing.expect(!pf.matches(0x1000, 4096, &.{ 11, 22, 99 }));
}

test "deepseek41 recordPatch and patchDecodeGraph update AQL packets without fallback_ops" {
    const alloc = std.testing.allocator;
    var ka_buf: [256]u8 = @splat(0);
    var pkt: aql_graph.RawAqlPacket = @splat(0);
    std.mem.writeInt(u16, pkt[4..6], 64, .little); // workgroup_size_x = 64

    var dg = RankDecodeGraph{
        .segs = .{
            aql_graph.AqlGraph{
                .allocator = alloc,
                .device = undefined,
                .dev_idx = 0,
                .kernarg_buf = .{
                    .va = 0,
                    .size = ka_buf.len,
                    .handle = 0,
                    .host_ptr = &ka_buf,
                    .kind = .host_pinned,
                    .dev_idx = 0,
                },
                .kernarg_cap = ka_buf.len,
                .last_ka_off = 64,
            },
            null,
            null,
        },
        .seg_count = 1,
    };
    defer {
        dg.segs[0].?.packets.deinit(alloc);
        dg.patches.deinit(alloc);
    }
    try dg.segs[0].?.packets.append(alloc, pkt);
    try Runner.recordPatch(&dg.patches, &dg.segs[0], .{ .ka_off = 0, .kind = .idx_score, .ratio = 2 });
    try std.testing.expectEqual(@as(u32, 0), dg.patches.items[0].op_idx);

    var kv: KvState = undefined;
    kv.ranks[0].main_kv_vas = @splat(0);
    kv.ranks[0].index_k_vas = @splat(0);
    const mc = model_config.ModelConfig{};
    Runner.patchDecodeGraphRank(&dg, &kv.ranks[0], 129, &mc);

    const patched_pkt = dg.segs[0].?.packets.items[0];
    try std.testing.expectEqual(@as(u32, 65 * 64), std.mem.readInt(u32, patched_pkt[12..16], .little));
    const kv_len_off = 64 + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len");
    const stride_off = 64 + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride");
    const pos_off = 64 + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos");
    try std.testing.expectEqual(@as(u32, 65), std.mem.readInt(u32, ka_buf[kv_len_off..][0..4], .little));
    try std.testing.expectEqual(@as(u32, 65), std.mem.readInt(u32, ka_buf[stride_off..][0..4], .little));
    try std.testing.expectEqual(@as(u32, 129), std.mem.readInt(u32, ka_buf[pos_off..][0..4], .little));

    // Also verify wg_x == 256 (indexer_score_b8) patches grid_x = ceil(max_c_rows / 8).
    std.mem.writeInt(u16, dg.segs[0].?.packets.items[0][4..6], 256, .little);
    Runner.patchDecodeGraphRank(&dg, &kv.ranks[0], 129, &mc);
    try std.testing.expectEqual(@as(u32, 9 * 256), std.mem.readInt(u32, dg.segs[0].?.packets.items[0][12..16], .little));
}
