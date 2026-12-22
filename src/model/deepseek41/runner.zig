//! DeepSeek-V4.1-Flash Metal forward runner: prefill (two-pass NAX matmul2d) +
//! decode (SIMD32 GEMV + zero-eager `AqlGraph` Metal replay).

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const ds41_cfg = @import("config.zig");
const weights_mod = @import("weights.zig");
const test_ops = @import("test_ops.zig");

const VramArena = arena_mod.VramArena;
const VramSlice = arena_mod.VramSlice;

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

pub const RunnerConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    prefill_nax_min_m: u32 = 16,
    nax_row_chunk: u32 = 5120,
    allow_no_engram: bool = false,
};

pub fn validateEngramSupport(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    if (mc.engram_layer_mask != 0 and !allow_no_engram) {
        return error.UnsupportedEngramLayers;
    }
}

pub fn validateRunnerConfig(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    if (!mc.quant_format.isHi2V6()) {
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

pub const KvState = struct {
    arena: VramArena,
    window_va: u64,       // [n_layers, window_cap, kv_dim] f16
    main_kv_vas: [16]u64,  // [owner][cap, kv_dim] f16
    index_k_vas: [16]u64,  // [owner][cap, idx_dim] f16
    partial_kv_vas: [16]u64,   // [owner][2, kv_dim] f16
    partial_gate_vas: [16]u64, // [owner][2, kv_dim] f16
    cand_mask_va: u64,    // [max_cand_tokens, max_comp_len] u8
    n_owners: usize,
    kv_stride_elems: u32,
    idx_stride_elems: u32,
    max_seq_len: u32,
    window_cap: u32,

    pub fn estimateBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        const kv_dim: usize = mc.head_dim; // 512
        const idx_dim: usize = mc.indexer_head_dim; // 128
        const win_cap: usize = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const win_bytes = @as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2;
        const n_owners: usize = @max(@as(usize, mc.kv_source_layer_ids_len), 1);
        var comp_bytes: usize = 0;
        for (0..n_owners) |oi| {
            const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
            const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
            const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
            comp_bytes += cap * (kv_dim + idx_dim) * 2 + 4 * kv_dim * 2 + 1024;
        }
        const cand_bytes = @as(usize, rcfg.max_chunk) * rcfg.max_seq_len + 4096;
        return win_bytes + comp_bytes + cand_bytes + 1024 * 1024;
    }

    pub fn init(device: hal.DeviceHAL, mem_kind: hal.MemKind, mc: *const model_config.ModelConfig, rcfg: RunnerConfig) !KvState {
        const total = estimateBytes(mc, rcfg);
        var arena = try VramArena.init(device, 0, total, mem_kind);
        errdefer arena.deinit(device);

        const kv_dim: usize = mc.head_dim;
        const idx_dim: usize = mc.indexer_head_dim;
        const win_cap: u32 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const win_s = try arena.alloc(@as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2, 256);

        var main_vas: [16]u64 = @splat(0);
        var idx_vas: [16]u64 = @splat(0);
        var pkv_vas: [16]u64 = @splat(0);
        var pg_vas: [16]u64 = @splat(0);
        const n_owners: usize = @min(@as(usize, @max(mc.kv_source_layer_ids_len, 1)), 16);
        for (0..n_owners) |oi| {
            const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
            const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
            const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
            main_vas[oi] = (try arena.alloc(cap * kv_dim * 2, 256)).va;
            idx_vas[oi] = (try arena.alloc(cap * idx_dim * 2, 256)).va;
            pkv_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
            pg_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
        }
        const cand_s = try arena.alloc(@as(usize, rcfg.max_chunk) * rcfg.max_seq_len, 256);

        return .{
            .arena = arena,
            .window_va = win_s.va,
            .main_kv_vas = main_vas,
            .index_k_vas = idx_vas,
            .partial_kv_vas = pkv_vas,
            .partial_gate_vas = pg_vas,
            .cand_mask_va = cand_s.va,
            .n_owners = n_owners,
            .kv_stride_elems = @intCast(kv_dim),
            .idx_stride_elems = @intCast(idx_dim),
            .max_seq_len = rcfg.max_seq_len,
            .window_cap = win_cap,
        };
    }

    pub fn deinit(self: *KvState, device: hal.DeviceHAL) void {
        self.arena.deinit(device);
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
        kv_rope_idx,
        kv_rope_main,
        idx_score,
        idx_topk,
        sparse_mla_pos,
        win_store_pos,
    },
    owner: u8 = 0,
    ratio: u32 = 1,
};

const DecodeParityGraph = struct {
    graph: ?aql_graph.AqlGraph = null,
    patches: std.ArrayList(DecodePatch) = std.ArrayList(DecodePatch).empty,

    fn deinit(self: *DecodeParityGraph, allocator: std.mem.Allocator) void {
        if (self.graph) |*g| g.deinit();
        self.patches.deinit(allocator);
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

pub const Runner = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    w: *const weights_mod.DeepSeek41Weights,
    rcfg: RunnerConfig,
    k: test_ops.MetalKernels,
    argmax_k: hal.KernelDesc,
    copy_rows_k: hal.KernelDesc,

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
    selected_slots: [16]u64,
    o_va: u64,
    grouped_va: u64,
    delta_va: u64,
    comp_kv_tmp_va: u64,
    comp_gate_tmp_va: u64,
    eids_va: u64,
    eweights_va: u64,
    moe_act_eids_va: u64,
    moe_act_offs_va: u64,
    moe_sorted_pairs_va: u64,
    gate_buf_va: u64,
    up_buf_va: u64,
    routed_out_va: u64,
    shared_out_va: u64,
    hidden_last_va: u64,
    logits_s: VramSlice,
    next_tok_s: VramSlice,

    decode_graphs: [8]KvDecodeGraphSet = @splat(.{}),
    next_graph_slot: usize = 0,

fn sharedInterDim(mc: *const model_config.ModelConfig) u32 {
    return if (mc.shared_expert_intermediate_size > 0) mc.shared_expert_intermediate_size else mc.intermediate_size;
}

    pub fn estimateScratchBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size; // 5120
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const inter: usize = mc.intermediate_size; // 2304
        const sh_inter: usize = sharedInterDim(mc);
        const max_k: usize = @max(h, @max(mc.q_lora_rank, @max(ds41_cfg.oTotalRank(mc), @max(inter, sh_inter))));
        const nax_k: usize = max_k;
        const gate_buf_bytes: usize = @max(m * tk * inter, @max(@as(usize, 2), m) * sh_inter) * 2;
        const up_buf_bytes: usize = @max(m * tk * inter, m * sh_inter) * 2;

        var tot: usize = 0;
        tot += m * 4 + 256; // ids
        tot += m * hc * h * 2 + 256; // res
        tot += m * 24 * 4 * 2 + 512; // gates + prev_gates
        tot += m * 64 * 25 * 4 + 512; // mhc_part
        tot += m * mc.n_routed_experts * 4 * 2 + 512; // router scores + choices
        tot += m * h * 2 * 4 + 1024; // layer_in, norm_out, delta, shared_out
        tot += m * tk * max_k + 256; // x_i8
        tot += m * tk * 4 + 256; // x_sc
        tot += m * @max(mc.q_lora_rank, @max(inter, sh_inter)) + 256; // x_i8_alt
        tot += m * 4 + 256; // x_sc_alt
        tot += @as(usize, rcfg.nax_row_chunk) * nax_k + 256; // w_i8_pf
        tot += m * mc.q_lora_rank * 2 + 256; // qr
        tot += m * mc.num_attention_heads * mc.head_dim * 2 * 2 + 512; // q, o
        tot += m * mc.head_dim * 2 * 3 + 512; // kv, comp_kv_tmp, comp_gate_tmp
        const o_grp_in: usize = (@as(usize, mc.num_attention_heads) * mc.head_dim) / ds41_cfg.oGroups(mc);
        const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
        tot += m * q_idx_elems * 2 + 256; // q_idx (+ wo_a prefill gather)
        tot += m * mc.indexer_n_heads * 2 + 256; // w_idx
        tot += m * rcfg.max_seq_len * 4 + 256; // scores
        tot += 16 * m * mc.indexer_budget * 4 + 4096; // selected_slots
        tot += m * ds41_cfg.oTotalRank(mc) * 2 + 256; // grouped
        tot += m * tk * 4 * 2 + 512; // eids, eweights
        tot += 512 * 4 * 3 + m * tk * 4 + 1024; // moe bucket scratch (active_eids, active_offs, sorted_pairs)
        tot += gate_buf_bytes + up_buf_bytes + 512; // gate_buf, up_buf
        tot += m * tk * h * 2 + 256; // routed_out
        tot += h * 2 + 256; // hidden_last
        tot += mc.vocab_size * 4 + 256; // logits f32
        tot += 64; // next_tok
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
        w: *const weights_mod.DeepSeek41Weights,
        rcfg: RunnerConfig,
    ) !Runner {
        try validateRunnerConfig(&w.mc, rcfg.allow_no_engram);
        const k = try test_ops.MetalKernels.load(allocator, io, device, hsaco_dir);
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
        const mla_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");
        const argmax_k = try device.getKernel(moe_mod, "hix2_ds41_argmax_f32");
        const copy_rows_k = try device.getKernel(mla_mod, "hix2_ds41_copy_rows");

        const mc = &w.mc;
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size;
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const inter: usize = mc.intermediate_size;
        const sh_inter: usize = sharedInterDim(mc);
        const max_k: usize = @max(h, @max(mc.q_lora_rank, @max(ds41_cfg.oTotalRank(mc), @max(inter, sh_inter))));
        const nax_k: usize = max_k;
        const gate_buf_bytes: usize = @max(m * tk * inter, @max(@as(usize, 2), m) * sh_inter) * 2;
        const up_buf_bytes: usize = @max(m * tk * inter, m * sh_inter) * 2;

        var arena = try VramArena.init(device, 0, estimateScratchBytes(mc, rcfg), mem_kind);
        errdefer arena.deinit(device);

        const ids_s = try arena.alloc(m * 4, 256);
        const res_va = (try arena.alloc(m * hc * h * 2, 256)).va;
        const gates_va = (try arena.alloc(m * 24 * 4, 256)).va;
        const prev_gates_va = (try arena.alloc(m * 24 * 4, 256)).va;
        const mhc_part_va = (try arena.alloc(m * 64 * 25 * 4, 256)).va;
        const router_sc_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
        const router_ch_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
        const layer_in_va = (try arena.alloc(m * h * 2, 256)).va;
        const norm_out_va = (try arena.alloc(m * h * 2, 256)).va;
        const x_i8_va = (try arena.alloc(m * tk * max_k, 256)).va;
        const x_sc_va = (try arena.alloc(m * tk * 4, 256)).va;
        const x_i8_alt_va = (try arena.alloc(m * @max(mc.q_lora_rank, @max(inter, sh_inter)), 256)).va;
        const x_sc_alt_va = (try arena.alloc(m * 4, 256)).va;
        const w_i8_pf_va = (try arena.alloc(@as(usize, rcfg.nax_row_chunk) * nax_k, 256)).va;
        const qr_va = (try arena.alloc(m * mc.q_lora_rank * 2, 256)).va;
        const q_va = (try arena.alloc(m * mc.num_attention_heads * mc.head_dim * 2, 256)).va;
        const kv_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
        const o_grp_in: usize = (@as(usize, mc.num_attention_heads) * mc.head_dim) / ds41_cfg.oGroups(mc);
        const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
        const q_idx_va = (try arena.alloc(m * q_idx_elems * 2, 256)).va;
        const w_idx_va = (try arena.alloc(m * mc.indexer_n_heads * 2, 256)).va;
        const scores_va = (try arena.alloc(m * rcfg.max_seq_len * 4, 256)).va;
        var selected_slots: [16]u64 = undefined;
        for (&selected_slots) |*slot| {
            slot.* = (try arena.alloc(m * mc.indexer_budget * 4, 256)).va;
        }
        const o_va = (try arena.alloc(m * mc.num_attention_heads * mc.head_dim * 2, 256)).va;
        const grouped_va = (try arena.alloc(m * ds41_cfg.oTotalRank(mc) * 2, 256)).va;
        const delta_va = (try arena.alloc(m * h * 2, 256)).va;
        const comp_kv_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
        const comp_gate_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
        const eids_va = (try arena.alloc(m * tk * 4, 256)).va;
        const eweights_va = (try arena.alloc(m * tk * 4, 256)).va;
        const moe_act_eids_va = (try arena.alloc(512 * 4, 256)).va;
        const moe_act_offs_va = (try arena.alloc(512 * 8, 256)).va;
        const moe_sorted_pairs_va = (try arena.alloc(m * tk * 4, 256)).va;
        const gate_buf_va = (try arena.alloc(gate_buf_bytes, 256)).va;
        const up_buf_va = (try arena.alloc(up_buf_bytes, 256)).va;
        const routed_out_va = (try arena.alloc(m * tk * h * 2, 256)).va;
        const shared_out_va = (try arena.alloc(m * h * 2, 256)).va;
        const hidden_last_va = (try arena.alloc(h * 2, 256)).va;
        const logits_s = try arena.alloc(mc.vocab_size * 4, 256);
        const next_tok_s = try arena.alloc(64, 64);

        return .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .w = w,
            .rcfg = rcfg,
            .k = k,
            .argmax_k = argmax_k,
            .copy_rows_k = copy_rows_k,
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
            .selected_slots = selected_slots,
            .o_va = o_va,
            .grouped_va = grouped_va,
            .delta_va = delta_va,
            .comp_kv_tmp_va = comp_kv_tmp_va,
            .comp_gate_tmp_va = comp_gate_tmp_va,
            .eids_va = eids_va,
            .eweights_va = eweights_va,
            .moe_act_eids_va = moe_act_eids_va,
            .moe_act_offs_va = moe_act_offs_va,
            .moe_sorted_pairs_va = moe_sorted_pairs_va,
            .gate_buf_va = gate_buf_va,
            .up_buf_va = up_buf_va,
            .routed_out_va = routed_out_va,
            .shared_out_va = shared_out_va,
            .hidden_last_va = hidden_last_va,
            .logits_s = logits_s,
            .next_tok_s = next_tok_s,
        };
    }

    pub fn deinit(self: *Runner) void {
        for (&self.decode_graphs) |*gs| gs.deinit(self.allocator);
        self.scratch_arena.deinit(self.device);
    }

    fn sub(self: *const Runner, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }

    fn quantizeAct(self: *const Runner, src_va: u64, n_rows: u32, k_cols: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        try self.sub(self.k.fwht_quant_i8, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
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
            .rot_in = self.w.mc.hi2_rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .seed = self.w.mc.hi2_col_seed,
        });
    }

    fn projectPreQuantized(
        self: *const Runner,
        mat: weights_mod.Hi2MatrixGpu,
        x_i8_va: u64,
        x_sc_va: u64,
        m_tokens: u32,
        out_va: u64,
    ) !void {
        const r = mat.desc.r_total;
        const k_cols = mat.desc.k_cols;
        if (m_tokens < self.rcfg.prefill_nax_min_m) {
            try self.sub(self.k.v6_gemv_a8_sk16, .{ (r + 15) / 16, m_tokens, 1 }, .{ 512, 1, 1 }, abi.Hix2V5GemvA8Args{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .desc_va = mat.desc_va,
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
        const is_soa = (mat.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
        const apply_rs = (mat.desc.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;
        const dec_k = if (is_soa) self.k.v6_decode_i8_soa else self.k.v6_decode_i8_nosoa;

        var r0: u32 = 0;
        while (r0 < r) {
            const ns = @min(self.rcfg.nax_row_chunk, r - r0);
            try self.sub(dec_k, .{ ((ns / 16) * n_kt + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6DecodeToI8Args{
                .desc_va = mat.desc_va,
                .out_i8_va = self.w_i8_pf_va,
                .r0 = r0,
                .ns = ns,
                .n_kt = n_kt,
                ._pad = 0,
            });
            const n_blk: u32 = if (mat.desc.blk_k > 0) k_cols / mat.desc.blk_k else 0;
            const bs_va: u64 = if (mat.desc.blk_scale_va != 0)
                mat.desc.blk_scale_va + @as(u64, r0) * n_blk * 2
            else
                0;
            const rs_va: u64 = if (apply_rs) mat.desc.row_scale_va + @as(u64, r0) * 4 else 0;
            try self.sub(self.k.v6_pf_nax_64x64, .{ (ns + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2V6PfDot4Args{
                .x_q_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .w_i8_va = self.w_i8_pf_va,
                .blk_scale_va = bs_va,
                .row_scale_va = rs_va,
                .out_va = out_va + @as(u64, r0) * 2,
                .M = m_tokens,
                .ns = ns,
                .K = k_cols,
                .out_stride = r,
                .blk_k = mat.desc.blk_k,
                .n_blk = n_blk,
                .flags = if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0,
                .split_k = 1,
            });
            r0 += ns;
        }
    }

    fn recordPatch(cap: ?*std.ArrayList(DecodePatch), g_opt: *const ?aql_graph.AqlGraph, patch: DecodePatch) !void {
        if (cap) |list| {
            const g = g_opt.*.?;
            var p = patch;
            p.ka_off = g.last_ka_off;
            p.op_idx = @intCast(g.fallback_ops.items.len - 1);
            try list.append(g.allocator, p);
        }
    }

    fn writeScalar(hp: [*]u8, ka_off: u32, comptime T: type, val: T) void {
        const bytes = std.mem.asBytes(&val);
        @memcpy(hp[ka_off..][0..@sizeOf(T)], bytes);
    }

    fn patchDecodeGraph(dg: *DecodeParityGraph, kv: *const KvState, start_pos: u32, mc: *const model_config.ModelConfig) void {
        var g = &(dg.graph.?);
        const hp = g.kernarg_buf.host_ptr orelse return;
        const head_dim = mc.head_dim;
        const idx_dim = mc.indexer_head_dim;

        for (dg.patches.items) |p| {
            switch (p.kind) {
                .rope_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, start_pos),
                .kv_copy_dst => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CopyRowsArgs, "dst_va"), u64, dst_va);
                },
                .kv_comp_out => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CompressPoolArgs, "out_va"), u64, dst_va);
                },
                .kv_rmsnorm => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (p.owner & 0x80 != 0)
                        kv.index_k_vas[p.owner & 0x7F] + @as(u64, row_start) * idx_dim * 2
                    else
                        kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "out_va"), u64, dst_va);
                },
                .kv_quant_x => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2FwhtQuantI8Args, "x_va"), u64, dst_va);
                },
                .kv_idx_wk_out => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2V5GemvA8Args, "out_va"), u64, dst_va);
                },
                .kv_rope_idx => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .kv_rope_main => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .idx_score => {
                    const max_c_rows: u32 = (start_pos + 1) / p.ratio;
                    g.fallback_ops.items[p.op_idx].kernel.grid[0] = max_c_rows;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos"), u32, start_pos);
                },
                .idx_topk => {
                    const max_c_rows: u32 = (start_pos + 1) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "score_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "start_pos"), u32, start_pos);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "fixed_kv_len"), u32, max_c_rows);
                },
                .sparse_mla_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaArgs, "start_pos"), u32, start_pos),
                .win_store_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41KvWindowStoreArgs, "start_pos"), u32, start_pos),
            }
        }
    }

    fn runForwardImpl(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        patches_out: ?*std.ArrayList(DecodePatch),
        active_graph: *const ?aql_graph.AqlGraph,
    ) !void {
        const mc = &self.w.mc;
        const m_tokens: u32 = @intCast(tokens.len);
        const h = mc.hidden_size;
        const hc: u32 = @max(mc.hc_count, 4);
        const n_heads = mc.num_attention_heads;
        const head_dim = mc.head_dim;
        const q_rank = mc.q_lora_rank;
        const o_groups = ds41_cfg.oGroups(mc);
        const o_rank = mc.o_lora_rank;
        const idx_heads = mc.indexer_n_heads;
        const idx_dim = mc.indexer_head_dim;
        const idx_topk = mc.indexer_budget;
        const tk = mc.num_experts_per_tok;
        const inter = mc.intermediate_size;
        const ne = mc.n_routed_experts;
        const eps = mc.rms_norm_eps;
        const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const idx_w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_heads * idx_dim)));

        try self.sub(self.k.embed_gather, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
            .ids_va = self.ids_s.va,
            .embed_va = self.w.embed_va,
            .out_va = self.res_va,
            .m_tokens = m_tokens,
            .hidden = h,
            .stream_count = hc,
            .embed_is_bf16 = @intFromBool(self.w.embed_is_bf16),
        });

        var has_prev = false;
        for (self.w.layers, 0..) |*lay, li| {
            const ratio = lay.compress_ratio;
            const compressed: u32 = if (ratio != 0) 1 else 0;
            const rope_theta: f32 = if (ratio != 0) mc.compress_rope_theta else mc.rope_theta;
            const orig_pos: u32 = if (ratio != 0) mc.rope_compress_orig_max_pos else 0;

            // 1. Attention Delayed mHC gates + pre_mix + attn_norm
            const attn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                .res_va = self.res_va,
                .fn_va = lay.hc_attn.fn_va,
                .base_va = lay.hc_attn.base_va,
                .scale_va = lay.hc_attn.scale_va,
                .part_va = self.mhc_part_va,
                .out_gates_va = self.gates_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .n_chunks = 64,
                .sinkhorn_iters = mc.hc_sinkhorn_iters,
                .hc_eps = mc.hc_eps,
                .rms_eps = eps,
            };
            try self.sub(self.k.mhc_gates_p1, .{ m_tokens, 64, 1 }, .{ 128, 1, 1 }, attn_mhc_args);
            try self.sub(self.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, attn_mhc_args);
            try self.sub(self.k.mhc_pre_mix, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                .res_va = self.res_va,
                .prev_gates_va = if (has_prev) self.prev_gates_va else 0,
                .out_va = self.layer_in_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .has_prev = @intFromBool(has_prev),
                .pad0 = 0,
            });
            try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.layer_in_va,
                .w_va = lay.attn_norm_va,
                .out_va = self.norm_out_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .in_stride = h,
                .out_stride = h,
                .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });

            // 2. Q & KV projections (shared input norm_out quantized once)
            try self.quantizeAct(self.norm_out_va, m_tokens, h, self.x_i8_va, self.x_sc_va);
            try self.projectPreQuantized(lay.wq_a, self.x_i8_va, self.x_sc_va, m_tokens, self.qr_va);
            try self.projectPreQuantized(lay.wkv, self.x_i8_va, self.x_sc_va, m_tokens, self.kv_va);
            if (lay.is_index_source) {
                try self.projectPreQuantized(lay.indexer.?.weights_proj, self.x_i8_va, self.x_sc_va, m_tokens, self.w_idx_va);
            }

            try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.qr_va,
                .w_va = lay.q_norm_va,
                .out_va = self.qr_va,
                .m_tokens = m_tokens,
                .hidden = q_rank,
                .in_stride = q_rank,
                .out_stride = q_rank,
                .w_is_bf16 = @intFromBool(lay.q_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try self.quantizeAct(self.qr_va, m_tokens, q_rank, self.x_i8_alt_va, self.x_sc_alt_va);
            try self.projectPreQuantized(lay.wq_b, self.x_i8_alt_va, self.x_sc_alt_va, m_tokens, self.q_va);
            try self.sub(self.k.rope_partial, .{ n_heads, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = self.q_va,
                .m_tokens = m_tokens,
                .n_heads = n_heads,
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
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

            try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.kv_va,
                .w_va = lay.kv_norm_va,
                .out_va = self.kv_va,
                .m_tokens = m_tokens,
                .hidden = head_dim,
                .in_stride = head_dim,
                .out_stride = head_dim,
                .w_is_bf16 = @intFromBool(lay.kv_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try self.sub(self.k.rope_partial, .{ 1, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = self.kv_va,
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
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

            // 3. Publish compressed main_kv & index_k if kv_source (reuses x_i8_va from norm_out)
            if (lay.is_kv_source) {
                const owner = lay.kv_source_slot.?;
                const comp = lay.compressor.?;
                const idxr = lay.indexer.?;
                try self.projectPreQuantized(comp.wkv, self.x_i8_va, self.x_sc_va, m_tokens, self.comp_kv_tmp_va);
                if (ratio > 1) {
                    try self.projectPreQuantized(comp.wgate.?, self.x_i8_va, self.x_sc_va, m_tokens, self.comp_gate_tmp_va);
                }

                var new_rows: u32 = 0;
                const row_start: u32 = start_pos / ratio;
                if (ratio == 1) {
                    new_rows = m_tokens;
                    const cp_elems = m_tokens * head_dim;
                    try self.sub(self.copy_rows_k, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                        .src_va = self.comp_kv_tmp_va,
                        .dst_va = kv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2,
                        .n_elems = cp_elems,
                        .pad0 = 0,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_copy_dst, .owner = @intCast(owner), .ratio = ratio });
                } else {
                    // ratio == 2
                    var tok_off: u32 = 0;
                    if ((start_pos & 1) == 1) {
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_kv_tmp_va,
                            .dst_va = kv.partial_kv_vas[owner] + head_dim * 2,
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_gate_tmp_va,
                            .dst_va = kv.partial_gate_vas[owner] + head_dim * 2,
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                        try self.sub(self.k.compress_pool, .{ 1, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                            .kv_pairs_va = kv.partial_kv_vas[owner],
                            .gate_pairs_va = kv.partial_gate_vas[owner],
                            .out_va = kv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2,
                            .n_pairs = 1,
                            .hidden = head_dim,
                        });
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_comp_out, .owner = @intCast(owner), .ratio = ratio });
                        new_rows += 1;
                        tok_off = 1;
                    }
                    const rem = m_tokens - tok_off;
                    const rem_pairs = rem / 2;
                    if (rem_pairs > 0) {
                        const row_p_start = row_start + new_rows;
                        const tok_byte = @as(u64, tok_off) * head_dim * 2;
                        try self.sub(self.k.compress_pool, .{ rem_pairs, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                            .kv_pairs_va = self.comp_kv_tmp_va + tok_byte,
                            .gate_pairs_va = self.comp_gate_tmp_va + tok_byte,
                            .out_va = kv.main_kv_vas[owner] + @as(u64, row_p_start) * head_dim * 2,
                            .n_pairs = rem_pairs,
                            .hidden = head_dim,
                        });
                        new_rows += rem_pairs;
                    }
                    if ((rem & 1) == 1) {
                        const tail_byte = @as(u64, m_tokens - 1) * head_dim * 2;
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_kv_tmp_va + tail_byte,
                            .dst_va = kv.partial_kv_vas[owner],
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_gate_tmp_va + tail_byte,
                            .dst_va = kv.partial_gate_vas[owner],
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                    }
                }

                if (new_rows > 0) {
                    const main_dst_va = kv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2;
                    const idx_dst_va = kv.index_k_vas[owner] + @as(u64, row_start) * idx_dim * 2;
                    try self.sub(self.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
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
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner), .ratio = ratio });

                    try self.quantizeAct(main_dst_va, new_rows, head_dim, self.x_i8_va, self.x_sc_va);
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_quant_x, .owner = @intCast(owner), .ratio = ratio });
                    try self.projectPreQuantized(idxr.wk.?, self.x_i8_va, self.x_sc_va, new_rows, idx_dst_va);
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_idx_wk_out, .owner = @intCast(owner), .ratio = ratio });
                    try self.sub(self.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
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
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner | 0x80), .ratio = ratio });
                    try self.sub(self.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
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
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_idx, .owner = @intCast(owner), .ratio = ratio });

                    try self.sub(self.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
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
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_main, .owner = @intCast(owner), .ratio = ratio });
                }
            }

            // 4. Indexer scoring & topk if index_source
            if (lay.is_index_source) {
                const idxr = lay.indexer.?;
                const owner = lay.index_source_slot.?;
                const kv_owner = lay.kv_source_slot.?;
                const max_c_rows: u32 = (start_pos + m_tokens) / ratio;
                if (max_c_rows > 0) {
                    // Reuse x_i8_alt_va/x_sc_alt_va quantized from qr_va above.
                    try self.projectPreQuantized(idxr.wq_b, self.x_i8_alt_va, self.x_sc_alt_va, m_tokens, self.q_idx_va);
                    try self.sub(self.k.rope_partial, .{ idx_heads, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                        .x_va = self.q_idx_va,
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
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                    const use_cand: u32 = if (mc.candidate_source_layer_id >= 0 and li > @as(usize, @intCast(mc.candidate_source_layer_id))) 1 else 0;
                    const is_cand_src: bool = (mc.candidate_source_layer_id >= 0 and li == @as(usize, @intCast(mc.candidate_source_layer_id)));

                    try self.sub(self.k.indexer_score, .{ max_c_rows, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
                        .q_idx_va = self.q_idx_va,
                        .weights_va = self.w_idx_va,
                        .k_idx_va = kv.index_k_vas[kv_owner],
                        .cand_mask_va = if (use_cand != 0) kv.cand_mask_va else 0,
                        .out_scores_va = self.scores_va,
                        .m_tokens = m_tokens,
                        .kv_len = max_c_rows,
                        .max_kv_stride = max_c_rows,
                        .n_heads = idx_heads,
                        .head_dim = idx_dim,
                        .use_cand_mask = use_cand,
                        .start_pos = start_pos,
                        .ratio = ratio,
                        .weight_scale = idx_w_scale,
                        .pad0 = 0,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score, .ratio = ratio });

                    try self.sub(self.k.indexer_topk, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
                        .scores_va = self.scores_va,
                        .out_indices_va = self.selected_slots[owner],
                        .out_cand_va = if (is_cand_src) kv.cand_mask_va else 0,
                        .m_tokens = m_tokens,
                        .score_stride = max_c_rows,
                        .start_pos = start_pos,
                        .ratio = ratio,
                        .fixed_kv_len = max_c_rows,
                        .topk = idx_topk,
                        .candidate_blocks = if (is_cand_src) mc.candidate_topk_blocks else 0,
                        .block_size = mc.candidate_block_size,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_topk, .ratio = ratio });
                }
            }

            // 5. Sparse MLA + SWA window store + inverse RoPE + grouped wo_a -> wo_b
            const win_layer_va = kv.window_va + li * kv.window_cap * head_dim * 2;
            const kv_owner_opt = lay.kv_source_slot;
            const idx_owner_opt = lay.index_source_slot;
            try self.sub(self.k.sparse_mla, .{ n_heads, m_tokens, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
                .q_va = self.q_va,
                .window_va = win_layer_va,
                .recent_kv_va = self.kv_va,
                .main_kv_va = if (kv_owner_opt) |ko| kv.main_kv_vas[ko] else 0,
                .selected_va = if (idx_owner_opt) |io_slot| self.selected_slots[io_slot] else 0,
                .sink_va = lay.attn_sink_va,
                .out_va = self.o_va,
                .m_tokens = m_tokens,
                .start_pos = start_pos,
                .n_heads = n_heads,
                .head_dim = head_dim,
                .window_cap = kv.window_cap,
                .ratio = ratio,
                .selected_k = idx_topk,
                .selected_stride = idx_topk,
                .prefill_kv_len = m_tokens,
                .scale = mla_scale,
            });
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_pos });

            const win_rows = @min(m_tokens, kv.window_cap);
            const win_skip = m_tokens - win_rows;
            try self.sub(self.k.kv_window_store, .{ win_rows, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41KvWindowStoreArgs{
                .kv_va = self.kv_va + @as(u64, win_skip) * head_dim * 2,
                .window_va = win_layer_va,
                .m_tokens = win_rows,
                .start_pos = start_pos + win_skip,
                .hidden = head_dim,
                .window_cap = kv.window_cap,
            });
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .win_store_pos });

            try self.sub(self.k.rope_partial, .{ n_heads, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = self.o_va,
                .m_tokens = m_tokens,
                .n_heads = n_heads,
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
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

            // Grouped wo_a (o_groups=8, each 4096 in -> 1024 out; o_va is [M, 64*512])
            const o_grp_in = (n_heads * head_dim) / o_groups; // 4096
            if (m_tokens == 1) {
                try self.quantizeAct(self.o_va, o_groups, o_grp_in, self.x_i8_va, self.x_sc_va);
                try self.sub(self.k.v6_gemv_a8_sk16, .{ (o_rank + 15) / 16, o_groups, 1 }, .{ 512, 1, 1 }, abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.wo_a_descs_va,
                    .router_ids_va = 0,
                    .out_va = self.grouped_va,
                    .m_tokens = @intCast(o_groups),
                    .out_stride = o_rank,
                    .expert_mod = @intCast(o_groups),
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 0,
                });
            } else {
                const row_in_stride = n_heads * head_dim;
                const row_out_stride = o_groups * o_rank;
                const in_elems = m_tokens * o_grp_in;
                const out_elems = m_tokens * o_rank;
                for (0..o_groups) |g| {
                    try self.sub(self.k.strided_copy_2d, .{ (in_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                        .src_va = self.o_va + @as(u64, g) * o_grp_in * 2,
                        .dst_va = self.q_idx_va,
                        .m_tokens = m_tokens,
                        .width = o_grp_in,
                        .src_stride = row_in_stride,
                        .dst_stride = o_grp_in,
                    });
                    try self.quantizeAct(self.q_idx_va, m_tokens, o_grp_in, self.x_i8_va, self.x_sc_va);
                    try self.projectPreQuantized(lay.wo_a_groups[g], self.x_i8_va, self.x_sc_va, m_tokens, self.norm_out_va);
                    try self.sub(self.k.strided_copy_2d, .{ (out_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                        .src_va = self.norm_out_va,
                        .dst_va = self.grouped_va + @as(u64, g) * o_rank * 2,
                        .m_tokens = m_tokens,
                        .width = o_rank,
                        .src_stride = o_rank,
                        .dst_stride = row_out_stride,
                    });
                }
            }
            const o_tot = o_groups * o_rank;
            try self.quantizeAct(self.grouped_va, m_tokens, o_tot, self.x_i8_va, self.x_sc_va);
            try self.projectPreQuantized(lay.wo_b, self.x_i8_va, self.x_sc_va, m_tokens, self.delta_va);

            try self.sub(self.k.mhc_combine, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                .res_va = self.res_va,
                .delta_va = self.delta_va,
                .gates_va = self.gates_va,
                .m_tokens = m_tokens,
                .hidden = h,
            });
            try self.sub(self.copy_rows_k, .{ (m_tokens * 48 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                .src_va = self.gates_va,
                .dst_va = self.prev_gates_va,
                .n_elems = m_tokens * 48,
                .pad0 = 0,
            });
            has_prev = true;

            // 6. FFN Delayed mHC + MoE (routed top_k + shared; Engram layers gated by validateEngramSupport)
            const ffn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                .res_va = self.res_va,
                .fn_va = lay.hc_ffn.fn_va,
                .base_va = lay.hc_ffn.base_va,
                .scale_va = lay.hc_ffn.scale_va,
                .part_va = self.mhc_part_va,
                .out_gates_va = self.gates_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .n_chunks = 64,
                .sinkhorn_iters = mc.hc_sinkhorn_iters,
                .hc_eps = mc.hc_eps,
                .rms_eps = eps,
            };
            try self.sub(self.k.mhc_gates_p1, .{ m_tokens, 64, 1 }, .{ 128, 1, 1 }, ffn_mhc_args);
            try self.sub(self.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc_args);
            try self.sub(self.k.mhc_pre_mix, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                .res_va = self.res_va,
                .prev_gates_va = self.prev_gates_va,
                .out_va = self.layer_in_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .has_prev = 1,
                .pad0 = 0,
            });
            try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.layer_in_va,
                .w_va = lay.ffn_norm_va,
                .out_va = self.norm_out_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .in_stride = h,
                .out_stride = h,
                .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });

            const rt_args = abi.Hix2Ds41RouterSplitArgs{
                .x_va = self.norm_out_va,
                .gate_w_va = lay.gate_w_va,
                .gate_bias_va = lay.gate_bias_va,
                .scores_va = self.router_sc_va,
                .choices_va = self.router_ch_va,
                .out_eids_va = self.eids_va,
                .out_weights_va = self.eweights_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .n_experts = ne,
                .top_k = tk,
                .w_is_bf16 = @intFromBool(lay.gate_w_is_bf16),
                .scoring_sqrtsoftplus = @intFromBool(mc.scoring_func_sqrtsoftplus),
                .norm_topk_prob = @intFromBool(mc.norm_topk_prob),
                .routed_scaling_factor = mc.routed_scaling_factor,
            };
            try self.sub(self.k.router_p1, .{ (ne + 7) / 8, m_tokens, 1 }, .{ 256, 1, 1 }, rt_args);
            try self.sub(self.k.router_p2, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);

            try self.quantizeAct(self.norm_out_va, m_tokens, h, self.x_i8_va, self.x_sc_va);
            const sh_inter: u32 = sharedInterDim(mc);
            // Shared expert (m_tokens == 1 batches w1+w3 in 1 launch into contiguous [2, sh_inter])
            if (m_tokens == 1) {
                try self.sub(self.k.v6_gemv_a8_sk16, .{ (sh_inter + 15) / 16, 2, 1 }, .{ 512, 1, 1 }, abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.shared_w13_descs_va,
                    .router_ids_va = 0,
                    .out_va = self.gate_buf_va,
                    .m_tokens = 2,
                    .out_stride = sh_inter,
                    .expert_mod = 2,
                    .x_src_div = 2,
                    .out_f32 = 0,
                    .use_slc = 0,
                });
                try self.sub(self.k.clamped_swiglu, .{ (sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                    .gate_va = self.gate_buf_va,
                    .up_va = self.gate_buf_va + @as(u64, sh_inter) * 2,
                    .out_va = self.gate_buf_va,
                    .n_rows = 1,
                    .inter_dim = sh_inter,
                    .in_stride = sh_inter,
                    .out_stride = sh_inter,
                    .limit = mc.swiglu_limit,
                    .pad0 = 0,
                });
            } else {
                try self.projectPreQuantized(lay.shared_w1, self.x_i8_va, self.x_sc_va, m_tokens, self.gate_buf_va);
                try self.projectPreQuantized(lay.shared_w3, self.x_i8_va, self.x_sc_va, m_tokens, self.up_buf_va);
                try self.sub(self.k.clamped_swiglu, .{ (m_tokens * sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                    .gate_va = self.gate_buf_va,
                    .up_va = self.up_buf_va,
                    .out_va = self.gate_buf_va,
                    .n_rows = m_tokens,
                    .inter_dim = sh_inter,
                    .in_stride = sh_inter,
                    .out_stride = sh_inter,
                    .limit = mc.swiglu_limit,
                    .pad0 = 0,
                });
            }
            try self.quantizeAct(self.gate_buf_va, m_tokens, sh_inter, self.x_i8_alt_va, self.x_sc_alt_va);
            try self.projectPreQuantized(lay.shared_w2, self.x_i8_alt_va, self.x_sc_alt_va, m_tokens, self.shared_out_va);

            // Routed experts w1 & w3 reuse x_i8_va quantized from norm_out_va above.
            const pairs = m_tokens * tk;
            const use_moe_nax = (m_tokens >= 64 and mc.hi2_blk_k == 0 and !lay.moe_has_blk_scales and (inter & 15) == 0 and (h & 63) == 0);
            if (m_tokens > 1) {
                const max_act_u = @min(pairs, ne);
                try self.sub(self.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                    .eids_va = self.eids_va,
                    .active_eids_va = self.moe_act_eids_va,
                    .active_offs_va = self.moe_act_offs_va,
                    .sorted_pairs_va = self.moe_sorted_pairs_va,
                    .pairs = pairs,
                    .n_experts = ne,
                });
                const moe_k13 = if (use_moe_nax) self.k.v6_moe_nax_bucketed else self.k.v6_gemv_a8_bucketed;
                const grid_x13: u32 = if (use_moe_nax) (inter + 63) / 64 else (inter + 15) / 16;
                try self.sub(moe_k13, .{ grid_x13, max_act_u, 1 }, .{ 256, 1, 1 }, abi.Hix2V6BucketGemvArgs{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.w1_descs_va,
                    .active_eids_va = self.moe_act_eids_va,
                    .active_offs_va = self.moe_act_offs_va,
                    .sorted_pairs_va = self.moe_sorted_pairs_va,
                    .out_va = self.gate_buf_va,
                    .max_active_u = max_act_u,
                    .out_stride = inter,
                    .expert_mod = ne,
                    .x_src_div = tk,
                    .out_f32 = 0,
                    ._pad0 = 0,
                });
                try self.sub(moe_k13, .{ grid_x13, max_act_u, 1 }, .{ 256, 1, 1 }, abi.Hix2V6BucketGemvArgs{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.w3_descs_va,
                    .active_eids_va = self.moe_act_eids_va,
                    .active_offs_va = self.moe_act_offs_va,
                    .sorted_pairs_va = self.moe_sorted_pairs_va,
                    .out_va = self.up_buf_va,
                    .max_active_u = max_act_u,
                    .out_stride = inter,
                    .expert_mod = ne,
                    .x_src_div = tk,
                    .out_f32 = 0,
                    ._pad0 = 0,
                });
            } else {
                try self.sub(self.k.v6_gemv_a8_sk16, .{ (inter + 15) / 16, pairs, 1 }, .{ 512, 1, 1 }, abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.w1_descs_va,
                    .router_ids_va = self.eids_va,
                    .out_va = self.gate_buf_va,
                    .m_tokens = pairs,
                    .out_stride = inter,
                    .expert_mod = ne,
                    .x_src_div = tk,
                    .out_f32 = 0,
                    .use_slc = 0,
                });
                try self.sub(self.k.v6_gemv_a8_sk16, .{ (inter + 15) / 16, pairs, 1 }, .{ 512, 1, 1 }, abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.w3_descs_va,
                    .router_ids_va = self.eids_va,
                    .out_va = self.up_buf_va,
                    .m_tokens = pairs,
                    .out_stride = inter,
                    .expert_mod = ne,
                    .x_src_div = tk,
                    .out_f32 = 0,
                    .use_slc = 0,
                });
            }
            try self.sub(self.k.clamped_swiglu, .{ (pairs * inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                .gate_va = self.gate_buf_va,
                .up_va = self.up_buf_va,
                .out_va = self.gate_buf_va,
                .n_rows = pairs,
                .inter_dim = inter,
                .in_stride = inter,
                .out_stride = inter,
                .limit = mc.swiglu_limit,
                .pad0 = 0,
            });
            try self.quantizeAct(self.gate_buf_va, pairs, inter, self.x_i8_va, self.x_sc_va);
            if (m_tokens > 1) {
                const max_act_u = @min(pairs, ne);
                const moe_k2 = if (use_moe_nax) self.k.v6_moe_nax_bucketed else self.k.v6_gemv_a8_bucketed;
                const grid_x2: u32 = if (use_moe_nax) (h + 63) / 64 else (h + 15) / 16;
                try self.sub(moe_k2, .{ grid_x2, max_act_u, 1 }, .{ 256, 1, 1 }, abi.Hix2V6BucketGemvArgs{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.w2_descs_va,
                    .active_eids_va = self.moe_act_eids_va,
                    .active_offs_va = self.moe_act_offs_va,
                    .sorted_pairs_va = self.moe_sorted_pairs_va,
                    .out_va = self.routed_out_va,
                    .max_active_u = max_act_u,
                    .out_stride = h,
                    .expert_mod = ne,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    ._pad0 = 0,
                });
            } else {
                try self.sub(self.k.v6_gemv_a8_sk16, .{ (h + 15) / 16, pairs, 1 }, .{ 512, 1, 1 }, abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.w2_descs_va,
                    .router_ids_va = self.eids_va,
                    .out_va = self.routed_out_va,
                    .m_tokens = pairs,
                    .out_stride = h,
                    .expert_mod = ne,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 0,
                });
            }
            try self.sub(self.k.moe_accum, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumArgs{
                .routed_va = self.routed_out_va,
                .shared_va = self.shared_out_va,
                .weights_va = self.eweights_va,
                .out_va = self.delta_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .top_k = tk,
                .has_shared = 1,
            });

            try self.sub(self.k.mhc_combine, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                .res_va = self.res_va,
                .delta_va = self.delta_va,
                .gates_va = self.gates_va,
                .m_tokens = m_tokens,
                .hidden = h,
            });
            try self.sub(self.copy_rows_k, .{ (m_tokens * 48 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                .src_va = self.gates_va,
                .dst_va = self.prev_gates_va,
                .n_elems = m_tokens * 48,
                .pad0 = 0,
            });
        }

        // Collapse last token's 4 streams + final norm + LM head + greedy argmax
        const last_res_va = self.res_va + @as(u64, m_tokens - 1) * hc * h * 2;
        const last_pg_va = self.prev_gates_va + @as(u64, m_tokens - 1) * 24 * 4;
        try self.sub(self.k.mhc_collapse, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
            .res_va = last_res_va,
            .prev_gates_va = last_pg_va,
            .norm_w_va = self.w.norm_va,
            .out_va = self.hidden_last_va,
            .m_tokens = 1,
            .hidden = h,
            .has_prev = 1,
            .w_is_bf16 = @intFromBool(self.w.norm_is_bf16),
            .rms_eps = eps,
            .pad0 = 0,
        });
        try self.sub(self.k.dense_bf16_gemv, .{ (mc.vocab_size + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, Hix2Ds41Bf16GemvArgs{
            .x_va = self.hidden_last_va,
            .w_va = self.w.head_va,
            .out_va = self.logits_s.va,
            .m_tokens = 1,
            .n_rows = mc.vocab_size,
            .k_cols = h,
            .w_is_bf16 = @intFromBool(self.w.head_is_bf16),
            .out_f32 = 1,
        });
        try self.sub(self.argmax_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxArgs{
            .logits_va = self.logits_s.va,
            .out_ids_va = self.next_tok_s.va,
            .m_tokens = 1,
            .vocab = mc.vocab_size,
        });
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

    pub fn forwardStep(self: *Runner, kv: *KvState, tokens: []const u32, start_pos: u32) !u32 {
        if (tokens.len == 0 or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        try self.scratch_arena.copyIn(self.device, self.ids_s, std.mem.sliceAsBytes(tokens));

        if (tokens.len == 1 and start_pos >= 2) {
            const gs = self.getOrInitKvGraphSet(kv);
            const dg = &gs.parity[start_pos & 1];
            if (dg.graph == null) {
                dg.graph = try aql_graph.AqlGraph.init(self.allocator, self.device, 0, 512 * 1024);
                try self.device.beginGraphCapture(self.q, &(dg.graph.?));
                errdefer _ = self.device.endGraphCapture(self.q) catch {};
                try self.runForwardImpl(kv, tokens, start_pos, &dg.patches, &dg.graph);
                try self.device.endGraphCapture(self.q);
            } else {
                patchDecodeGraph(dg, kv, start_pos, &self.w.mc);
            }
            try self.device.replayGraph(self.q, &(dg.graph.?), self.sig);
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        } else {
            try self.runForwardImpl(kv, tokens, start_pos, null, &self.decode_graphs[0].parity[0].graph);
            try self.device.submitBarrier(self.q, &.{}, self.sig);
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        }

        var next_tok: u32 = 0;
        try self.scratch_arena.copyOut(self.device, std.mem.asBytes(&next_tok), .{
            .va = self.next_tok_s.va,
            .offset = self.next_tok_s.offset,
            .size = 4,
        });
        return next_tok;
    }

    /// Reads the `f32` logits vector from the last `forwardStep` call (length = `mc.vocab_size`).
    pub fn readLastLogits(self: *const Runner, out_logits: []f32) !void {
        if (out_logits.len != self.w.mc.vocab_size) return error.LengthMismatch;
        try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_logits), self.logits_s);
    }
};

test "deepseek41 validateEngramSupport rejects nonzero engram_layer_mask unless allow_no_engram" {
    var mc = model_config.ModelConfig{};
    mc.engram_layer_mask = 0;
    try validateEngramSupport(&mc, false);
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = ds41_cfg.DeepSeek41Defaults.engram_layer_mask;
    try std.testing.expectError(error.UnsupportedEngramLayers, validateEngramSupport(&mc, false));
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = 0;
    mc.num_hidden_layers = 4;
    mc.quant_format = .mxfp4_mxfp8;
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfig(&mc, true));
    mc.quant_format = .mxfp4;
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfig(&mc, true));
    mc.quant_format = .mxfp8;
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfig(&mc, true));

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
}
