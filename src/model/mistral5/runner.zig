//! Execution runner for Mistral-5-Nano (`Mistral5ForCausalLM`):
//! Wide Residual (3 streams) + GDP (k=4 conv, 3-step Householder) + DSA (NoPE, top-2048)
//! + Shortcut Latent MoE (HI2 v6.2 + Native MXFP4) + MTP + TP=1/2/4 + AQL decode graphs.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const hi2_cache_hint = @import("../../gpu/hi2_cache_hint.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const kv_o1_mod = @import("../../mem/kv_o1.zig");
const radix_tree = @import("../../mem/radix_tree.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const vocab_head = @import("../../loader/vocab_head.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const fitq2_twopass = @import("../fitq2_twopass.zig");
const tp_group_mod = @import("../../sched/p2p_tp.zig");
const sparse_bypass = @import("../../sched/sparse_bypass.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const p2p_pp = @import("../../hal/p2p_pp.zig");
const dense_gemm = @import("../dense_gemm.zig");
const cfgm = @import("config.zig");
const dsa_kvstream = @import("dsa_kvstream.zig");
const types = @import("types.zig");
const weights = @import("weights.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");

const Arena = arena_mod.VramArena;
const pipe_opts: hal.DispatchOpts = .{ .flush_doorbell = false };
const q_sys: hal.DispatchOpts = .{ .barrier = true, .acquire = .system, .release = .system, .flush_doorbell = false };
const MAX_DSA_SPLITS: u32 = 64;
pub const MAX_LOGIT_ROWS: u32 = 16;
const MAX_DECODE_M: u32 = 16;
/// Query rows per indexer launch. `dsa_idx_topk` runs one block per row, so 32 rows left 40 of 72 CUs idle and made the
/// O(L) selection the dominant long-context prefill cost; 128 rows cost 128*max_seq_len*4 B of scores scratch.
pub const DSA_IDX_BATCH: u32 = 128;
pub const MAX_BATCHED_MOE_WAVES: usize = 8;

pub const VisionEmbedInject = struct {
    vis_emb_f16: []const u16,
    vis_positions: []const u32,
};

pub const Scratch = struct {
    tok_ids: arena_mod.VramSlice,
    vis_emb: arena_mod.VramSlice,
    vis_pos: arena_mod.VramSlice,
    streams: arena_mod.VramSlice,
    x_in: arena_mod.VramSlice,
    shortcut_in: arena_mod.VramSlice,
    ffn_h: arena_mod.VramSlice,
    x_i8: arena_mod.VramSlice,
    x_sc: arena_mod.VramSlice,
    x_sum: arena_mod.VramSlice,

    gdp_q: arena_mod.VramSlice,
    gdp_k: arena_mod.VramSlice,
    gdp_v: arena_mod.VramSlice,
    gdp_z: arena_mod.VramSlice,
    gdp_a: arena_mod.VramSlice,
    gdp_b: arena_mod.VramSlice,
    gdp_out: arena_mod.VramSlice,
    gdp_work: arena_mod.VramSlice,

    dsa_q: arena_mod.VramSlice,
    dsa_k: arena_mod.VramSlice,
    dsa_v: arena_mod.VramSlice,
    dsa_idx_q: arena_mod.VramSlice,
    dsa_idx_k: arena_mod.VramSlice,
    dsa_idx_w: arena_mod.VramSlice,
    dsa_idx_scores: arena_mod.VramSlice,
    dsa_topk_ids: arena_mod.VramSlice,
    dsa_partial: arena_mod.VramSlice,
    dsa_lse: arena_mod.VramSlice,
    dsa_attn_out: arena_mod.VramSlice,

    moe_gate_logits: arena_mod.VramSlice,
    moe_ids: arena_mod.VramSlice,
    moe_wts: arena_mod.VramSlice,
    moe_slot_w1: arena_mod.VramSlice,
    moe_slot_w2: arena_mod.VramSlice,
    moe_latent: arena_mod.VramSlice,
    moe_routed_out: arena_mod.VramSlice,
    moe_shared_out: arena_mod.VramSlice,
    moe_sorted_ids: arena_mod.VramSlice,
    moe_expert_ids: arena_mod.VramSlice,
    moe_n_pad: arena_mod.VramSlice,
    moe_groups: arena_mod.VramSlice,
    moe_num_uniq: arena_mod.VramSlice,
    moe_cta_info: arena_mod.VramSlice,
    moe_n_cta: arena_mod.VramSlice,
    moe_in_i8: arena_mod.VramSlice,
    moe_in_sc: arena_mod.VramSlice,
    moe_in_sum: arena_mod.VramSlice,
    moe_wave_ids: arena_mod.VramSlice,
    steer_sum_f32: arena_mod.VramSlice,

    final_h: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    argmax_part_val: arena_mod.VramSlice,
    argmax_part_idx: arena_mod.VramSlice,
    argmax_tp_val: arena_mod.VramSlice,
    argmax_tp_idx: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,
    mtp_h_scratch: arena_mod.VramSlice,
    mtp_concat: arena_mod.VramSlice,
    gemm_partial: arena_mod.VramSlice,

    pub fn init(arena: *Arena, mc: *const model_config.ModelConfig, max_m: u32, max_seq_len: u32, tp_world: u32) !Scratch {
        const m: usize = max_m;
        const H: usize = mc.hidden_size;
        const S: usize = mc.wide_residual_streams;
        const gdp_h: usize = mc.gdp_n_v_heads / tp_world;
        const dsa_qh: usize = mc.num_attention_heads / tp_world;
        const hd: usize = mc.head_dim;
        const top_k: usize = mc.num_experts_per_tok;
        const e_hid_loc: usize = mc.intermediate_size / tp_world;
        const d_dense_loc: usize = mc.d_rel / tp_world;
        const sh_hid_loc: usize = mc.shared_expert_intermediate_size / tp_world;
        const l_lat: usize = mc.moe_latent_dim;
        const n_exp: usize = mc.n_routed_experts;
        const vocab_loc: usize = mc.vocab_size / tp_world;
        const dense_i8_k: usize = @max(H, @max(d_dense_loc, @max(dsa_qh * hd, @max(sh_hid_loc, @max(gdp_h * 64, l_lat)))));
        const moe_i8_k: usize = @max(l_lat, e_hid_loc);
        const dense_k_blk: usize = @max(@as(usize, 1), (dense_i8_k + 127) / 128);
        const moe_k_blk: usize = @max(@as(usize, 1), (moe_i8_k + 127) / 128);
        const x_sc_elems: usize = @max(m * top_k, @max(m * dense_k_blk, m * top_k * moe_k_blk));
        const moe_in_k_blk: usize = @max(@as(usize, 1), (l_lat + 127) / 128);
        const dsa_dec_m: usize = @min(m, MAX_DECODE_M);

        // Permanent (non-aliased across phases)
        const tok_ids = try arena.alloc(m * 4, 256);
        const vis_emb = try arena.alloc(m * H * 2, 256);
        const vis_pos = try arena.alloc(m * 4, 256);
        const streams = try arena.alloc(m * S * H * 2, 256);
        const x_in = try arena.alloc(m * H * 2, 256);
        const shortcut_in = try arena.alloc(m * H * 2, 256);
        const ffn_h = try arena.alloc(m * @max(d_dense_loc, sh_hid_loc) * 2, 256);
        const x_i8 = try arena.alloc(@max(m * dense_i8_k, m * top_k * moe_i8_k), 256);
        const x_sc = try arena.alloc(x_sc_elems * 4, 256);
        const x_sum = try arena.alloc(x_sc_elems * 4, 256);
        const moe_routed_out = try arena.alloc(m * H * 2, 256);
        const moe_shared_out = try arena.alloc(m * (H + l_lat) * 2, 256);
        const final_h = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * H * 2, 256);
        const logits = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * vocab_loc * 4, 256);
        const argmax_part_val = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 64 * 4, 256);
        const argmax_part_idx = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 64 * 4, 256);
        const argmax_tp_val = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 4, 256);
        const argmax_tp_idx = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 4, 256);
        const out_tok = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 4, 256);
        const mtp_h_scratch = try arena.alloc(@as(usize, max_m + 1) * H * 2, 256);
        const mtp_concat = try arena.alloc(@as(usize, max_m + 1) * 2 * H * 2, 256);
        const gemm_partial = try arena.alloc(4 * 1024 * 1024, 256);

        // Mutually exclusive phase scratch (GDP vs DSA vs MoE) aliased on phase_mark
        const phase_mark = arena.mark();

        const gdp_q = try arena.alloc(m * gdp_h * 128 * 2, 256);
        const gdp_k = try arena.alloc(m * gdp_h * 3 * 128 * 2, 256);
        const gdp_v = try arena.alloc(m * gdp_h * 3 * 64 * 2, 256);
        const gdp_z = try arena.alloc(m * gdp_h * 64 * 2, 256);
        const gdp_a = try arena.alloc(m * gdp_h * 2, 256);
        const gdp_b = try arena.alloc(m * gdp_h * 3 * 2, 256);
        const gdp_out = try arena.alloc(m * gdp_h * 64 * 2, 256);
        const gdp_work_bytes: usize =
            std.mem.alignForward(usize, m * gdp_h * 128 * 2, 256) +
            std.mem.alignForward(usize, m * gdp_h * 3 * 128 * 2, 256) +
            std.mem.alignForward(usize, m * gdp_h * 3 * 64 * 2, 256) +
            std.mem.alignForward(usize, m * gdp_h * 4 * 128 * 4, 256) +
            std.mem.alignForward(usize, m * gdp_h * 16 * 4, 256) +
            std.mem.alignForward(usize, m * gdp_h * 64 * 4, 256);
        const gdp_work = try arena.alloc(gdp_work_bytes, 256);
        const gdp_end = arena.offset;
        arena.reset(phase_mark);

        const dsa_q = try arena.alloc(m * dsa_qh * hd * 2, 256);
        const dsa_k = try arena.alloc(m * hd * 2, 256);
        const dsa_v = try arena.alloc(m * hd * 2, 256);
        const dsa_idx_q = try arena.alloc(m * mc.dsa_n_heads * mc.dsa_head_dim * 2, 256);
        const dsa_idx_k = try arena.alloc(m * mc.dsa_head_dim * 2, 256);
        const dsa_idx_w = try arena.alloc(m * mc.dsa_n_heads * 2, 256);
        const dsa_idx_scores = try arena.alloc(@as(usize, DSA_IDX_BATCH) * max_seq_len * 4, 256);
        const dsa_topk_ids = try arena.alloc(m * mc.dsa_topk * 4, 256);
        const dsa_partial = try arena.alloc(dsa_dec_m * dsa_qh * MAX_DSA_SPLITS * hd * 4, 256);
        const dsa_lse = try arena.alloc(dsa_dec_m * dsa_qh * MAX_DSA_SPLITS * 4, 256);
        const dsa_attn_out = try arena.alloc(m * dsa_qh * hd * 2, 256);
        const dsa_end = arena.offset;
        arena.reset(phase_mark);

        const moe_gate_logits = try arena.alloc(m * n_exp * 2, 256);
        const moe_ids = try arena.alloc(m * top_k * 4, 256);
        const moe_wts = try arena.alloc(m * top_k * 4, 256);
        const moe_slot_w1 = try arena.alloc(m * top_k * e_hid_loc * 2, 256);
        const moe_slot_w2 = try arena.alloc(m * top_k * l_lat * 2, 256);
        const moe_latent = try arena.alloc(m * l_lat * 2, 256);
        const moe_sorted_ids = try arena.alloc((m * top_k + n_exp * 32 + 64) * 4, 256);
        const moe_expert_ids = try arena.alloc((m * top_k + n_exp + 64) * 4, 256);
        const moe_n_pad = try arena.alloc(16, 256);
        const moe_groups = try arena.alloc(128 * @sizeOf(abi.Hix2MoeUniqueGroup), 256);
        const moe_num_uniq = try arena.alloc(16, 256);
        const moe_cta_info = try arena.alloc((m * top_k + n_exp + 64) * @sizeOf(abi.Hix2MoeCtaInfo), 256);
        const moe_n_cta = try arena.alloc(16, 256);
        const moe_in_i8 = try arena.alloc(m * l_lat, 256);
        const moe_in_sc = try arena.alloc(m * moe_in_k_blk * 4, 256);
        const moe_in_sum = try arena.alloc(m * moe_in_k_blk * 4, 256);
        const moe_wave_ids = try arena.alloc(MAX_BATCHED_MOE_WAVES * m * top_k * 4, 256);
        const moe_end = arena.offset;
        arena.reset(phase_mark);

        const steer_sum_f32 = try arena.alloc(m * H * 4, 256);
        const steer_end = arena.offset;

        arena.offset = @max(gdp_end, @max(dsa_end, @max(moe_end, steer_end)));

        return .{
            .tok_ids = tok_ids,
            .vis_emb = vis_emb,
            .vis_pos = vis_pos,
            .streams = streams,
            .x_in = x_in,
            .shortcut_in = shortcut_in,
            .ffn_h = ffn_h,
            .x_i8 = x_i8,
            .x_sc = x_sc,
            .x_sum = x_sum,
            .gdp_q = gdp_q,
            .gdp_k = gdp_k,
            .gdp_v = gdp_v,
            .gdp_z = gdp_z,
            .gdp_a = gdp_a,
            .gdp_b = gdp_b,
            .gdp_out = gdp_out,
            .gdp_work = gdp_work,
            .dsa_q = dsa_q,
            .dsa_k = dsa_k,
            .dsa_v = dsa_v,
            .dsa_idx_q = dsa_idx_q,
            .dsa_idx_k = dsa_idx_k,
            .dsa_idx_w = dsa_idx_w,
            .dsa_idx_scores = dsa_idx_scores,
            .dsa_topk_ids = dsa_topk_ids,
            .dsa_partial = dsa_partial,
            .dsa_lse = dsa_lse,
            .dsa_attn_out = dsa_attn_out,
            .moe_gate_logits = moe_gate_logits,
            .moe_ids = moe_ids,
            .moe_wts = moe_wts,
            .moe_slot_w1 = moe_slot_w1,
            .moe_slot_w2 = moe_slot_w2,
            .moe_latent = moe_latent,
            .moe_routed_out = moe_routed_out,
            .moe_shared_out = moe_shared_out,
            .moe_sorted_ids = moe_sorted_ids,
            .moe_expert_ids = moe_expert_ids,
            .moe_n_pad = moe_n_pad,
            .moe_groups = moe_groups,
            .moe_num_uniq = moe_num_uniq,
            .moe_cta_info = moe_cta_info,
            .moe_n_cta = moe_n_cta,
            .moe_in_i8 = moe_in_i8,
            .moe_in_sc = moe_in_sc,
            .moe_in_sum = moe_in_sum,
            .moe_wave_ids = moe_wave_ids,
            .steer_sum_f32 = steer_sum_f32,
            .final_h = final_h,
            .logits = logits,
            .argmax_part_val = argmax_part_val,
            .argmax_part_idx = argmax_part_idx,
            .argmax_tp_val = argmax_tp_val,
            .argmax_tp_idx = argmax_tp_idx,
            .out_tok = out_tok,
            .mtp_h_scratch = mtp_h_scratch,
            .mtp_concat = mtp_concat,
            .gemm_partial = gemm_partial,
        };
    }
};

pub const RankState = struct {
    rank: u32,
    dev_idx: u32,
    q: hal.QueueHandle,
    q_copy: ?hal.QueueHandle = null,
    k: types.Kernels,
    w: types.Weights,
    arena_weights: Arena,
    arena_scratch: Arena,
    arena_kv: Arena,
    scratch: Scratch,
    kv_pool_k: []u64,
    kv_pool_v: []u64,
    kv_pool_idx_k: []u64,
    dsa_rkv_side_slot: []u64 = &.{},
    dsa_rkv_side_bytes: usize = 0,
    dsa_rkv_n_layers: usize = 0,
    dsa_kv_stream: ?dsa_kvstream.DsaKvStream = null,
    kv_o1: ?kv_o1_mod.KvO1Runtime = null,
    is_rdna2: bool,
    cu_count: u32,
};

const GraphKey = struct {
    seq_key: u64,
    n_seqs: u32,
    m_tokens: u32,
    sparse_idx: u8,
    bank_key: u32,
    banked_gdp: u8,
    num_splits: u8,
    idx_bucket: u32,
    steer_enabled: bool = false,
    kind: u8 = 0, // 0=base, 1=mtp_batch, 2=mtp_draft, 3=mtp_multi
    accept_mask: u16 = 0,
    seg_idx: u16 = 0,
};

fn computeSeqAndBankKey(
    seqs: []const *types.SeqSlot,
    toks_per_seq: []const []const u32,
    dsa_topk: u32,
    max_seq_len: u32,
) struct { seq_key: u64, bank_key: u32 } {
    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    var bk: u32 = 0;
    for (seqs, toks_per_seq, 0..) |sl, ts, i| {
        h.update(std.mem.asBytes(&sl.ranks[0].pos_gpu_va));
        const sm_u32: u32 = @intCast(ts.len);
        const eff_end = sl.pos + sm_u32;
        const seq_sparse: u8 = if (sparse_bypass.dsaUseSparse(eff_end, dsa_topk)) 1 else 0;
        const seq_bucket: u32 = if (seq_sparse != 0) @min(max_seq_len, std.mem.alignForward(u32, eff_end, 4096)) else 0;
        h.update(std.mem.asBytes(&sm_u32));
        h.update(&[_]u8{seq_sparse});
        h.update(std.mem.asBytes(&seq_bucket));
        bk |= (@as(u32, sl.active_bank & 0x7) << @intCast((i * 3) % 27));
    }
    return .{ .seq_key = h.final(), .bank_key = bk };
}

const MAX_CACHED_GRAPHS_MAIN: usize = 64;
const MAX_CACHED_GRAPHS_SPLIT: usize = 2048;
const MAX_CACHED_GRAPHS_MTP: usize = 32;
const KA_BYTES_MAIN: usize = 512 * 1024;
const KA_BYTES_SPLIT: usize = 64 * 1024;
const KA_BYTES_MTP_SINGLE: usize = 32 * 1024;
const KA_BYTES_MTP_MULTI: usize = 64 * 1024;

const GraphEntry = struct {
    key: GraphKey,
    graphs: [abi.HIX2_TP_MAX_WORLD]aql_graph.AqlGraph,
    n_ranks: u32,
    last_used: u64 = 0,
};

fn selectLruGraphEvictIdx(entries: []const GraphEntry, is_mtp: bool, is_split: bool) ?usize {
    var count: usize = 0;
    var victim_idx: ?usize = null;
    var min_used: u64 = std.math.maxInt(u64);
    const cap: usize = if (is_mtp) MAX_CACHED_GRAPHS_MTP else if (is_split) MAX_CACHED_GRAPHS_SPLIT else MAX_CACHED_GRAPHS_MAIN;
    for (entries, 0..) |ge, idx| {
        if ((ge.key.kind != 0) != is_mtp) continue;
        count += 1;
        if (ge.last_used < min_used) {
            min_used = ge.last_used;
            victim_idx = idx;
        }
    }
    return if (count >= cap) victim_idx else null;
}

const Hi2FastCid = enum {
    none,
    cid18,
    cid2,
    cid5,
};

fn resolveFastCid(
    eb: anytype,
    comptime is_w1: bool,
    m5_cid18_gemv: bool,
) Hi2FastCid {
    if (!m5_cid18_gemv) return .none;
    if (@hasField(@TypeOf(eb), if (is_w1) "w1_uniform_soa_cid" else "w2_uniform_soa_cid")) {
        const ucid_opt = @field(eb, if (is_w1) "w1_uniform_soa_cid" else "w2_uniform_soa_cid");
        if (ucid_opt) |ucid| {
            return switch (ucid) {
                18 => .cid18,
                2 => .cid2,
                5 => .cid5,
                else => .none,
            };
        }
    }
    const is_c18 = @field(eb, if (is_w1) "w1_all_cid18_soa_no_cb3" else "w2_all_cid18_soa_no_cb3");
    return if (is_c18) .cid18 else .none;
}

fn selectV6GroupedKernel(k: *const types.Kernels, fc: Hi2FastCid) hal.KernelDesc {
    return switch (fc) {
        .cid18 => k.v6_gemv_a8_cid18_soa_grouped.?,
        .cid2 => k.v6_gemv_a8_cid2_soa_grouped.?,
        .cid5 => k.v6_gemv_a8_cid5_soa_grouped.?,
        .none => k.v6_gemv_a8_grouped.?,
    };
}

fn selectV6Bm64Bn128Kernel(k: *const types.Kernels, fc: Hi2FastCid) ?hal.KernelDesc {
    return switch (fc) {
        .cid18 => k.v6_gemm_a8_bm64_bn128_cid18,
        .cid2 => k.v6_gemm_a8_bm64_bn128_cid2,
        .cid5 => k.v6_gemm_a8_bm64_bn128_cid5,
        .none => null,
    };
}

const Mistral5Bn128Sel = struct {
    kern: hal.KernelDesc,
    bm: u32,
    nt: u32,
};

fn selectV6DenseBn128Kernel(
    k: *const types.Kernels,
    d0: *const abi.Hix2Hi2V6Desc,
    m_tokens: u32,
    is_rdna2: bool,
) ?Mistral5Bn128Sel {
    if (d0.r_total < 128 or (d0.r_total & 127) != 0) return null;
    const bk = d0.blk_k;
    if (!(bk == 0 or (bk >= 128 and (bk & 127) == 0))) return null;
    const is_soa = (d0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
    const no_cb3 = (d0.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
    if (m_tokens >= 32) {
        const kern: ?hal.KernelDesc = if (!is_soa)
            k.v6_gemm_a8_bm64_bn128
        else if (no_cb3) switch (d0.uniform_cid) {
            23 => k.v6_gemm_a8_bm64_bn128_plain8,
            9 => k.v6_gemm_a8_bm64_bn128_cid9,
            2 => k.v6_gemm_a8_bm64_bn128_cid2,
            5 => k.v6_gemm_a8_bm64_bn128_cid5,
            18 => k.v6_gemm_a8_bm64_bn128_cid18,
            else => null,
        } else null;
        if (kern) |kn| return .{ .kern = kn, .bm = 64, .nt = 256 };
    }
    if (m_tokens >= 17 or (is_rdna2 and is_soa and no_cb3 and d0.uniform_cid == 23)) {
        const kern: ?hal.KernelDesc = if (!is_soa)
            k.v6_gemm_a8_bm32_bn128
        else if (no_cb3) switch (d0.uniform_cid) {
            23 => k.v6_gemm_a8_bm32_bn128_plain8,
            9 => k.v6_gemm_a8_bm32_bn128_cid9,
            else => null,
        } else null;
        if (kern) |kn| return .{ .kern = kn, .bm = 32, .nt = 128 };
    }
    return null;
}

const Hi2MoeKernelPlan = struct {
    w1_blk: u32,
    w1_fast_cid: Hi2FastCid,
    w1_bm_cid: Hi2FastCid,
    w1_cid18: bool,
    w2_blk: u32,
    w2_fast_cid: Hi2FastCid,
    w2_bm_cid: Hi2FastCid,
    w2_cid18: bool,
    use_cid18_bn128: bool,
    use_bn128: bool,
};

fn planHi2MoeKernels(
    eb: anytype,
    m5_cid18_gemv: bool,
    is_rdna2: bool,
    has_cid18_grouped: bool,
    has_cid18_bm64: bool,
    m_tokens: u32,
) Hi2MoeKernelPlan {
    return planHi2MoeKernelsEx(eb, m5_cid18_gemv, is_rdna2, .{
        .has_cid18_grouped = has_cid18_grouped,
        .has_cid18_bm64 = has_cid18_bm64,
        .has_cid2_grouped = has_cid18_grouped,
        .has_cid2_bm64 = has_cid18_bm64,
        .has_cid5_grouped = has_cid18_grouped,
        .has_cid5_bm64 = has_cid18_bm64,
    }, m_tokens);
}

const Hi2MoeKernelAvail = struct {
    has_cid18_grouped: bool,
    has_cid18_bm64: bool,
    has_cid2_grouped: bool,
    has_cid2_bm64: bool,
    has_cid5_grouped: bool,
    has_cid5_bm64: bool,

    fn fromKernels(k: *const types.Kernels) Hi2MoeKernelAvail {
        return .{
            .has_cid18_grouped = k.v6_gemv_a8_cid18_soa_grouped != null,
            .has_cid18_bm64 = k.v6_gemm_a8_bm64_bn128_cid18 != null,
            .has_cid2_grouped = k.v6_gemv_a8_cid2_soa_grouped != null,
            .has_cid2_bm64 = k.v6_gemm_a8_bm64_bn128_cid2 != null,
            .has_cid5_grouped = k.v6_gemv_a8_cid5_soa_grouped != null,
            .has_cid5_bm64 = k.v6_gemm_a8_bm64_bn128_cid5 != null,
        };
    }

    fn hasGrouped(self: Hi2MoeKernelAvail, fc: Hi2FastCid) bool {
        return switch (fc) {
            .none => false,
            .cid18 => self.has_cid18_grouped,
            .cid2 => self.has_cid2_grouped,
            .cid5 => self.has_cid5_grouped,
        };
    }

    fn hasBm64(self: Hi2MoeKernelAvail, fc: Hi2FastCid) bool {
        return switch (fc) {
            .none => false,
            .cid18 => self.has_cid18_bm64,
            .cid2 => self.has_cid2_bm64,
            .cid5 => self.has_cid5_bm64,
        };
    }
};

fn planHi2MoeKernelsEx(
    eb: anytype,
    m5_cid18_gemv: bool,
    is_rdna2: bool,
    avail: Hi2MoeKernelAvail,
    m_tokens: u32,
) Hi2MoeKernelPlan {
    _ = is_rdna2;
    const raw_w1 = resolveFastCid(eb, true, m5_cid18_gemv);
    const raw_w2 = resolveFastCid(eb, false, m5_cid18_gemv);
    const raw_w1_bm = resolveFastCid(eb, true, true);
    const raw_w2_bm = resolveFastCid(eb, false, true);
    const w1_fast: Hi2FastCid = if (avail.hasGrouped(raw_w1)) raw_w1 else .none;
    const w2_fast: Hi2FastCid = if (avail.hasGrouped(raw_w2)) raw_w2 else .none;
    const can_bn128 = m_tokens >= 512 and
        avail.hasBm64(raw_w1_bm) and avail.hasBm64(raw_w2_bm) and
        eb.w1_rows_local >= 128 and (eb.w1_rows_local & 127) == 0 and
        eb.w2_rows >= 128 and (eb.w2_rows & 127) == 0;
    return .{
        .w1_blk = if (eb.w1_all_soa) 128 else 256,
        .w1_fast_cid = w1_fast,
        .w1_bm_cid = if (can_bn128) raw_w1_bm else .none,
        .w1_cid18 = w1_fast == .cid18,
        .w2_blk = if (eb.w2_all_soa) 128 else 256,
        .w2_fast_cid = w2_fast,
        .w2_bm_cid = if (can_bn128) raw_w2_bm else .none,
        .w2_cid18 = w2_fast == .cid18,
        .use_cid18_bn128 = can_bn128 and raw_w1_bm == .cid18 and raw_w2_bm == .cid18,
        .use_bn128 = can_bn128,
    };
}

pub fn allocSeqState(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    w: *const types.Weights,
    max_seq_len: u32,
) !types.SeqState {
    return allocSeqStateEx(allocator, device, arena, w, max_seq_len, if (w.mtp != null) types.GDP_BANKS else 1);
}

pub fn allocSeqStateEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    w: *const types.Weights,
    max_seq_len: u32,
    n_gdp_banks_in: u32,
) !types.SeqState {
    const n_gdp: usize = w.n_gdp;
    const n_hl: usize = w.mc.gdp_n_v_heads / w.tp_world;
    const n_banks: usize = std.math.clamp(n_gdp_banks_in, 1, @as(u32, @intCast(types.MAX_GDP_BANKS)));

    const cq = try allocator.alignedAlloc([types.MAX_GDP_BANKS]u64, .fromByteUnits(64), n_gdp);
    errdefer allocator.free(cq);
    const ck = try allocator.alignedAlloc([types.MAX_GDP_BANKS]u64, .fromByteUnits(64), n_gdp);
    errdefer allocator.free(ck);
    const cv = try allocator.alignedAlloc([types.MAX_GDP_BANKS]u64, .fromByteUnits(64), n_gdp);
    errdefer allocator.free(cv);
    const gs = try allocator.alignedAlloc([types.MAX_GDP_BANKS]u64, .fromByteUnits(64), n_gdp);
    errdefer allocator.free(gs);
    for (0..n_gdp) |gi| {
        cq[gi] = @splat(0);
        ck[gi] = @splat(0);
        cv[gi] = @splat(0);
        gs[gi] = @splat(0);
    }

    const cq_stride = std.mem.alignForward(usize, n_hl * 128 * 3 * 2, 256);
    const ck_stride = std.mem.alignForward(usize, n_hl * 3 * 128 * 3 * 2, 256);
    const cv_stride = std.mem.alignForward(usize, n_hl * 3 * 64 * 3 * 2, 256);
    const gs_stride = std.mem.alignForward(usize, n_hl * 64 * 128 * 4, 256);
    const layer_stride = cq_stride + ck_stride + cv_stride + gs_stride;
    const bank_bytes = n_gdp * layer_stride;

    var bank_offs: [types.MAX_GDP_BANKS]u64 = @splat(0);
    for (0..n_banks) |bi| {
        const bank_sl = try arena.alloc(bank_bytes, 256);
        try arena.zeroSlice(allocator, device, bank_sl);
        bank_offs[bi] = bank_sl.offset;
        for (0..n_gdp) |gi| {
            const base_va = bank_sl.va + @as(u64, gi) * @as(u64, layer_stride);
            cq[gi][bi] = base_va;
            ck[gi][bi] = base_va + cq_stride;
            cv[gi][bi] = base_va + cq_stride + ck_stride;
            gs[gi][bi] = base_va + cq_stride + ck_stride + cv_stride;
        }
    }

    const max_blocks: usize = std.math.divCeil(u32, max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    const bt_sl = try arena.alloc(@max(@as(usize, 256), max_blocks * 4), 256);
    try arena.zeroSlice(allocator, device, bt_sl);

    var mtp_ph_va: u64 = 0;
    if (w.mtp != null) {
        mtp_ph_va = (try arena.alloc(@as(usize, w.mc.hidden_size) * 2, 256)).va;
    }

    const pos_sl = try arena.alloc(64, 256);
    try arena.zeroSlice(allocator, device, pos_sl);
    return .{
        .max_seq_len = max_seq_len,
        .n_gdp = w.n_gdp,
        .n_heads_local = @intCast(n_hl),
        .n_gdp_banks = @intCast(n_banks),
        .gdp_conv_q_banks = cq,
        .gdp_conv_k_banks = ck,
        .gdp_conv_v_banks = cv,
        .gdp_state_banks = gs,
        .gdp_bank_offsets = bank_offs,
        .gdp_bank_bytes = bank_bytes,
        .block_table_va = bt_sl.va,
        .block_table_offset = bt_sl.offset,
        .mtp_pending_h_va = mtp_ph_va,
        .pos_gpu_va = pos_sl.va,
    };
}

pub fn allocSeqSlot(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    ranks: []RankState,
    max_seq_len: u32,
) !types.SeqSlot {
    return allocSeqSlotEx(allocator, device, ranks, max_seq_len, if (ranks[0].w.mtp != null) types.GDP_BANKS else 1);
}

pub fn allocSeqSlotEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    ranks: []RankState,
    max_seq_len: u32,
    n_gdp_banks: u32,
) !types.SeqSlot {
    var slot = types.SeqSlot{ .n_ranks = @intCast(ranks.len) };
    var cnt: usize = 0;
    errdefer for (0..cnt) |ri| slot.ranks[ri].deinit(allocator);
    for (ranks, 0..) |*rk, ri| {
        slot.ranks[ri] = try allocSeqStateEx(allocator, device, &rk.arena_kv, &rk.w, max_seq_len, n_gdp_banks);
        cnt += 1;
    }
    return slot;
}

pub fn resetSeqSlot(allocator: std.mem.Allocator, device: hal.DeviceHAL, ranks: []RankState, slot: *types.SeqSlot) !void {
    slot.pos = 0;
    slot.active_bank = 0;
    slot.has_mtp_pending = false;
    slot.uploaded_blocks = 0;
    for (ranks, 0..) |*rk, ri| {
        try resetSeqState(allocator, device, &rk.arena_kv, &slot.ranks[ri]);
        if (rk.dsa_rkv_side_bytes > 0 and slot.slot_idx < rk.dsa_rkv_side_slot.len / @max(@as(usize, 1), rk.dsa_rkv_n_layers)) {
            for (0..rk.dsa_rkv_n_layers) |li| {
                const va = rk.dsa_rkv_side_slot[slot.slot_idx * rk.dsa_rkv_n_layers + li];
                if (va != 0) {
                    try rk.arena_kv.zeroSlice(allocator, device, .{
                        .va = va,
                        .offset = va - rk.arena_kv.buf.va,
                        .size = rk.dsa_rkv_side_bytes,
                    });
                }
            }
        }
    }
}

pub fn resetSeqState(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *const Arena, st: *types.SeqState) !void {
    const n_banks: usize = std.math.clamp(st.n_gdp_banks, 1, @as(u32, @intCast(types.MAX_GDP_BANKS)));
    for (0..n_banks) |bi| {
        try arena.zeroSlice(allocator, device, .{
            .va = arena.buf.va + st.gdp_bank_offsets[bi],
            .offset = st.gdp_bank_offsets[bi],
            .size = st.gdp_bank_bytes,
        });
    }
    const zero: u32 = 0;
    try device.copyH2D(arena.buf, st.pos_gpu_va - arena.buf.va, std.mem.asBytes(&zero));
}

pub const SpotlightDsaArgs = struct {
    rank: usize,
    dsa_idx: u32,
    pool_idx: usize,
    seq_slot_idx: usize,
    q_va: u64,
    q_m: u32,
    q_pos_start: u32,
    n_q_heads: u32,
    k_cache_va: u64,
    host_kv_va: u64,
    res_va: u64,
    res_count: u32,
    block_table_va: u64,
    topk_ids_va: u64 = 0,
    topk: u32 = 0,
    dispatch_opts: hal.DispatchOpts,
};

pub const SpotlightHook = struct {
    ctx: *anyopaque,
    onDsa: *const fn (ctx: *anyopaque, q: hal.QueueHandle, args: SpotlightDsaArgs) anyerror!void,
};

pub const Runner = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    ranks: []RankState,
    tp_group: ?tp_group_mod.TpGroup = null,
    pp_stage: ?pp_plan.StageSlice = null,
    pp_in: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel = @splat(null),
    pp_out: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel = @splat(null),
    pp_seq: u32 = 1,
    tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    router_sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    router_sig_armed: bool = false,
    max_m: u32,
    max_seq_len: u32,
    n_gdp_banks: u32 = types.GDP_BANKS,
    kv_mode: types.KvCacheMode = .fp16,
    kv_pool_blocks: u32 = 0,
    kv_resident_tokens: u32 = 0,
    enforce_min_safe_ring: bool = true,
    free_blocks: std.ArrayList(u32) = .empty,
    ref_counts: []u32,
    enforce_zero_eager_decode: bool = false,
    m5_cid18_gemv: bool = true,
    m5_fused_wr_fwht: bool = true,
    m5_gdp_split: bool = true,
    m5_dsa_4head: bool = true,
    m5_moe_dual_ar: bool = true,
    m5_graph_mtp: bool = true,
    m5_batch_mtp: bool = true,
    m5_plain8_gemv: bool = true,
    m5_smalln_gemv: bool = true,
    dlc_bypass_mode: hi2_cache_hint.DlcBypassMode = .auto,
    graphs: std.ArrayList(GraphEntry) = .empty,
    graph_clock: u64 = 0,
    host_tok_buf: [MAX_LOGIT_ROWS]u32 = @splat(0),
    host_rids: []u32 = &.{},
    host_uniq_eids: []u32 = &.{},
    host_wave_rids: []u32 = &.{},
    host_all_wave_rids: []u32 = &.{},
    last_layer_eids: []u32 = &.{},
    last_layer_eids_len: []u32 = &.{},
    steer: ?types.Mistral5SteerRuntime = null,
    spotlight: ?SpotlightHook = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        topo: hal.TopologyInfo,
        dev_indices: []const u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        max_m: u32,
        max_seq_len: u32,
        kv_mode: types.KvCacheMode,
        kv_pool_blocks_in: u32,
        kv_resident_tokens: u32,
        max_active_seqs: usize,
        enforce_min_safe_ring: bool,
        weights_vram_budget: usize,
        scratch_vram_budget: usize,
        kv_vram_budget: usize,
    ) !Runner {
        return initEx(
            allocator,
            io,
            device,
            topo,
            dev_indices,
            hsaco_dir,
            mem_kind,
            pack_path,
            max_m,
            max_seq_len,
            kv_mode,
            kv_pool_blocks_in,
            kv_resident_tokens,
            max_active_seqs,
            enforce_min_safe_ring,
            weights_vram_budget,
            scratch_vram_budget,
            kv_vram_budget,
            true,
            true,
            null,
        );
    }

    pub fn initEx(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        topo: hal.TopologyInfo,
        dev_indices: []const u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        max_m: u32,
        max_seq_len: u32,
        kv_mode: types.KvCacheMode,
        kv_pool_blocks_in: u32,
        kv_resident_tokens: u32,
        max_active_seqs: usize,
        enforce_min_safe_ring: bool,
        weights_vram_budget: usize,
        scratch_vram_budget: usize,
        kv_vram_budget: usize,
        load_vision: bool,
        load_mtp: bool,
        offload_cfg_opt: ?expert_pager.MoeOffloadConfig,
    ) !Runner {
        return initExStage(allocator, io, device, topo, dev_indices, hsaco_dir, mem_kind, pack_path, max_m, max_seq_len, kv_mode, kv_pool_blocks_in, kv_resident_tokens, max_active_seqs, enforce_min_safe_ring, weights_vram_budget, scratch_vram_budget, kv_vram_budget, load_vision, load_mtp, offload_cfg_opt, null);
    }

    pub fn initExStage(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        topo: hal.TopologyInfo,
        dev_indices: []const u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        max_m: u32,
        max_seq_len: u32,
        kv_mode: types.KvCacheMode,
        kv_pool_blocks_in: u32,
        kv_resident_tokens: u32,
        max_active_seqs: usize,
        enforce_min_safe_ring: bool,
        weights_vram_budget: usize,
        scratch_vram_budget: usize,
        kv_vram_budget: usize,
        load_vision: bool,
        load_mtp: bool,
        offload_cfg_opt: ?expert_pager.MoeOffloadConfig,
        stage_opt: ?pp_plan.StageSlice,
    ) !Runner {
        const tp_world: u32 = @intCast(dev_indices.len);
        if (tp_world == 0 or tp_world > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;

        const is_fitq2 = fitq_loader_common.isFitq2Path(io, pack_path);
        var pack_opt: ?hix2pack.Hix2PackStream = null;
        defer if (pack_opt) |*p| p.deinit();
        var mc: model_config.ModelConfig = undefined;
        if (is_fitq2) {
            if (stage_opt != null) return error.Unsupported;
            var opened = try fitq_loader_common.openFitq2HeaderAndConfig(allocator, io, pack_path, .mistral5);
            mc = opened.mc;
            opened.hdr.deinit();
        } else {
            const pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            pack_opt = pack;
            const cfg_bytes = (try pack_opt.?.readEntryOptAlloc(allocator, "meta.config_json")) orelse return error.MissingConfigJson;
            defer allocator.free(cfg_bytes);
            mc = try model_config.parseConfigJson(allocator, cfg_bytes);
            if (try pack_opt.?.readEntryOptAlloc(allocator, "meta.params_json")) |pb| {
                defer allocator.free(pb);
                model_config.applyParamsJson(&mc, allocator, pb);
            }
        }
        try mc.validateKernelSupport();
        if (kv_mode == .int8_per32 and ((mc.head_dim % 32) != 0 or (mc.dsa_head_dim % 32) != 0)) {
            return error.UnsupportedKvCacheDimensions;
        }
        if (@import("../../mem/kv_pager.zig").isHi2Kv(kv_mode)) {
            if (kv_resident_tokens > 0) return error.UnsupportedHi2KvStreaming;
            if (mc.head_dim != 256 or mc.dsa_head_dim != 128 or mc.dsa_n_heads == 0 or mc.dsa_n_heads > 64) {
                return error.UnsupportedHi2KvGeometry;
            }
        }

        const min_blocks = std.math.divCeil(u32, max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
        const pool_blocks: u32 = if (kv_pool_blocks_in > 0) kv_pool_blocks_in else min_blocks;
        var free_blocks: std.ArrayList(u32) = .empty;
        errdefer free_blocks.deinit(allocator);
        try free_blocks.ensureTotalCapacity(allocator, pool_blocks);
        var bi: u32 = pool_blocks;
        while (bi > 0) {
            bi -= 1;
            free_blocks.appendAssumeCapacity(bi);
        }
        const ref_counts = try allocator.alloc(u32, pool_blocks);
        errdefer allocator.free(ref_counts);
        @memset(ref_counts, 0);

        const max_pairs: usize = @max(@as(usize, 1), @as(usize, max_m) * @max(@as(usize, 1), mc.num_experts_per_tok));
        const max_exp: usize = @max(@as(usize, 1), mc.n_routed_experts);
        const host_rids = try allocator.alloc(u32, max_pairs);
        errdefer allocator.free(host_rids);
        const host_uniq_eids = try allocator.alloc(u32, max_exp);
        errdefer allocator.free(host_uniq_eids);
        const host_wave_rids = try allocator.alloc(u32, max_pairs);
        errdefer allocator.free(host_wave_rids);

        const need_pager: bool = if (offload_cfg_opt) |oc|
            (oc.vram_budget_mb > 0 or oc.vram_slots_per_layer > 0 or oc.vram_slots_total > 0)
        else
            false;
        const max_top_k: usize = @max(@as(usize, 1), mc.num_experts_per_tok);
        const max_moe_layers: usize = @max(@as(usize, 1), mc.num_hidden_layers);
        const host_all_wave_rids: []u32 = if (need_pager)
            try allocator.alloc(u32, MAX_BATCHED_MOE_WAVES * max_pairs)
        else
            &.{};
        errdefer if (host_all_wave_rids.len > 0) allocator.free(host_all_wave_rids);
        const last_layer_eids: []u32 = if (need_pager)
            try allocator.alloc(u32, max_moe_layers * max_top_k)
        else
            &.{};
        errdefer if (last_layer_eids.len > 0) allocator.free(last_layer_eids);
        const last_layer_eids_len: []u32 = if (need_pager)
            try allocator.alloc(u32, max_moe_layers)
        else
            &.{};
        errdefer if (last_layer_eids_len.len > 0) allocator.free(last_layer_eids_len);
        if (last_layer_eids_len.len > 0) @memset(last_layer_eids_len, 0);

        const ranks = try allocator.alloc(RankState, tp_world);
        var init_cnt: usize = 0;
        var sig_cnt: usize = 0;
        var router_sig_cnt: usize = 0;
        var res = Runner{
            .allocator = allocator,
            .device = device,
            .ranks = ranks,
            .pp_stage = stage_opt,
            .max_m = max_m,
            .max_seq_len = max_seq_len,
            .kv_mode = kv_mode,
            .kv_pool_blocks = pool_blocks,
            .kv_resident_tokens = kv_resident_tokens,
            .enforce_min_safe_ring = enforce_min_safe_ring,
            .free_blocks = free_blocks,
            .ref_counts = ref_counts,
            .host_rids = host_rids,
            .host_uniq_eids = host_uniq_eids,
            .host_wave_rids = host_wave_rids,
            .host_all_wave_rids = host_all_wave_rids,
            .last_layer_eids = last_layer_eids,
            .last_layer_eids_len = last_layer_eids_len,
            .m5_cid18_gemv = util.env.isM5Cid18GemvEnabled(),
            .m5_fused_wr_fwht = util.env.isM5FusedWrFwhtEnabled(),
            .m5_gdp_split = util.env.isM5GdpSplitEnabled(),
            .m5_dsa_4head = util.env.isM5Dsa4HeadEnabled(),
            .m5_moe_dual_ar = util.env.isM5MoeDualArEnabled(),
            .m5_graph_mtp = util.env.isM5GraphMtpEnabled(),
            .m5_batch_mtp = util.env.isM5BatchMtpEnabled(),
            .m5_plain8_gemv = util.env.isM5Plain8GemvEnabled(),
            .m5_smalln_gemv = util.env.isM5SmallnGemvEnabled(),
            .dlc_bypass_mode = hi2_cache_hint.parseDlcBypassMode(
                if (std.c.getenv("HIX2_KIR_DLC_BYPASS")) |raw| std.mem.sliceTo(raw, 0) else null,
            ),
        };
        errdefer {
            for (0..router_sig_cnt) |ri| {
                device.freeSignal(@intCast(ri), res.router_sigs[ri]);
            }
            for (0..sig_cnt) |ri| {
                device.freeSignal(@intCast(ri), res.sigs[ri]);
            }
            for (0..init_cnt) |ri| {
                if (ranks[ri].dsa_kv_stream) |*ds| ds.deinit();
                allocator.free(ranks[ri].kv_pool_k);
                allocator.free(ranks[ri].kv_pool_v);
                allocator.free(ranks[ri].kv_pool_idx_k);
                ranks[ri].w.deinit(allocator);
                if (ranks[ri].q_copy) |qc| device.destroyQueue(qc);
                ranks[ri].arena_kv.deinit(device);
                ranks[ri].arena_scratch.deinit(device);
                ranks[ri].arena_weights.deinit(device);
                device.destroyQueue(ranks[ri].q);
            }
            allocator.free(ranks);
        }

        const n_ring_slots: usize = if (kv_resident_tokens > 0) blk_rs: {
            const min_safe = dsa_kvstream.computeMinSafeRingSlots(@max(@as(usize, 1), max_active_seqs), mc.dsa_topk, pool_blocks);
            break :blk_rs dsa_kvstream.computeEffectiveRingSlots(kv_resident_tokens, pool_blocks, min_safe, enforce_min_safe_ring);
        } else 0;

        for (0..tp_world) |ri| {
            const dev_i: u32 = @intCast(ri);
            const q = try device.createQueue(dev_i, .normal);
            errdefer device.destroyQueue(q);
            const qc_opt: ?hal.QueueHandle = if (need_pager) try device.createQueue(dev_i, .normal) else null;
            errdefer if (qc_opt) |qc| device.destroyQueue(qc);
            var aw = try Arena.init(device, dev_i, weights_vram_budget, mem_kind);
            errdefer aw.deinit(device);
            var as = try Arena.init(device, dev_i, scratch_vram_budget, mem_kind);
            errdefer as.deinit(device);
            var akv = try Arena.init(device, dev_i, kv_vram_budget, mem_kind);
            errdefer akv.deinit(device);

            const k = try types.loadKernelsEx(allocator, io, device, dev_i, hsaco_dir, is_fitq2);
            var rank_disk_buf: ?[]u8 = null;
            defer if (rank_disk_buf) |b| allocator.free(b);
            const rank_offload_cfg: ?expert_pager.MoeOffloadConfig = if (offload_cfg_opt) |oc| blk_roc: {
                var r_oc = oc;
                r_oc.dev_idx = dev_i;
                if (tp_world > 1) {
                    if (oc.disk_path) |dp| {
                        const p = try std.fmt.allocPrint(allocator, "{s}.r{d}", .{ dp, ri });
                        rank_disk_buf = p;
                        r_oc.disk_path = p;
                    }
                }
                break :blk_roc r_oc;
            } else null;
            var w = if (is_fitq2)
                try weights.loadWeightsFromFitq2Ex(allocator, io, device, &aw, pack_path, tp_world, @intCast(ri), rank_offload_cfg, qc_opt)
            else
                try weights.loadWeightsExStage(allocator, device, &aw, &pack_opt.?, &mc, tp_world, @intCast(ri), load_vision, load_mtp, rank_offload_cfg, qc_opt, stage_opt);
            errdefer w.deinit(allocator);
            const sc = try Scratch.init(&as, &mc, max_m, max_seq_len, tp_world);

            const n_dsa_all: usize = @as(usize, w.n_dsa) + @as(usize, if (w.mtp != null) 1 else 0);
            const pool_k = try allocator.alloc(u64, n_dsa_all);
            errdefer allocator.free(pool_k);
            const pool_v = try allocator.alloc(u64, n_dsa_all);
            errdefer allocator.free(pool_v);
            const pool_ik = try allocator.alloc(u64, n_dsa_all);
            errdefer allocator.free(pool_ik);
            const rkv_side_b: usize = if (@import("../../mem/kv_pager.zig").isHi2Kv(kv_mode))
                types.dsaRkvSideSlotBytes(mc.head_dim)
            else
                0;
            const rkv_side_arr: []u64 = if (rkv_side_b > 0 and max_active_seqs > 0 and n_dsa_all > 0) blk_rs: {
                const arr = try allocator.alloc(u64, max_active_seqs * n_dsa_all);
                errdefer allocator.free(arr);
                for (arr) |*v| {
                    const slc = try akv.alloc(rkv_side_b, 256);
                    try akv.zeroSlice(allocator, device, slc);
                    v.* = slc.va;
                }
                break :blk_rs arr;
            } else &.{};
            errdefer if (rkv_side_arr.len > 0) allocator.free(rkv_side_arr);
            const kv_blk_k_b = types.kvPoolBlockBytesK(kv_mode, mc.head_dim);
            const kv_blk_v_b = types.kvPoolBlockBytesV(kv_mode, mc.head_dim);
            const idx_blk_b = types.kvPoolBlockBytes(kv_mode, mc.dsa_head_dim);
            for (0..n_dsa_all) |li| {
                if (kv_resident_tokens == 0) {
                    pool_k[li] = (try akv.alloc(@as(usize, pool_blocks) * kv_blk_k_b, 256)).va;
                    pool_v[li] = (try akv.alloc(@as(usize, pool_blocks) * kv_blk_v_b, 256)).va;
                } else {
                    pool_k[li] = 0;
                    pool_v[li] = 0;
                }
                pool_ik[li] = (try akv.alloc(@as(usize, pool_blocks) * idx_blk_b, 256)).va;
            }
            const dsa_stream_opt: ?dsa_kvstream.DsaKvStream = if (kv_resident_tokens > 0)
                try dsa_kvstream.DsaKvStream.init(allocator, device, .{
                    .dev_idx = dev_i,
                    .num_layers = n_dsa_all,
                    .head_dim = mc.head_dim,
                    .kv_mode = kv_mode,
                    .n_host_blocks = pool_blocks,
                    .n_ring_slots = n_ring_slots,
                    .max_items = @max(@as(usize, 16), max_active_seqs),
                    .vram_kind = mem_kind,
                })
            else
                null;

            ranks[ri] = .{
                .rank = @intCast(ri),
                .dev_idx = dev_i,
                .q = q,
                .q_copy = qc_opt,
                .k = k,
                .w = w,
                .arena_weights = aw,
                .arena_scratch = as,
                .arena_kv = akv,
                .scratch = sc,
                .kv_pool_k = pool_k,
                .kv_pool_v = pool_v,
                .kv_pool_idx_k = pool_ik,
                .dsa_rkv_side_slot = rkv_side_arr,
                .dsa_rkv_side_bytes = rkv_side_b,
                .dsa_rkv_n_layers = n_dsa_all,
                .dsa_kv_stream = dsa_stream_opt,
                .is_rdna2 = hal.isRdna2GfxTarget(device.gfxTarget(dev_i)),
                .cu_count = dense_gemm.cuCountForDevice(device, dev_i),
            };
            init_cnt += 1;
            res.tp_queues[ri] = q;
            res.sigs[ri] = try device.allocSignal(dev_i);
            sig_cnt += 1;
            res.router_sigs[ri] = try device.allocSignal(dev_i);
            router_sig_cnt += 1;
        }

        if (tp_world > 1) {
            const tp_bytes = @max(@as(usize, 4 * 1024 * 1024), @as(usize, max_m) * mc.hidden_size * 4);
            // Opt in to init-time all-reduce autotune: prefill-chunk-sized and MTP-verify-sized payloads.
            res.tp_group = try tp_group_mod.TpGroup.initWithOpts(allocator, io, device, hsaco_dir, topo, mem_kind, dev_indices, tp_bytes, .{
                .autotune = .{
                    .prefill_elems = @as(usize, max_m) * mc.hidden_size,
                    .decode_elems = @as(usize, 4) * mc.hidden_size,
                },
            });
        }
        try res.graphs.ensureTotalCapacity(allocator, MAX_CACHED_GRAPHS_MAIN + MAX_CACHED_GRAPHS_MTP);
        return res;
    }

    fn prepareGraphOrReplay(
        self: *Runner,
        gkey: GraphKey,
        ka_bytes: usize,
        capture_sink: *aql_graph.GraphCaptureSink,
        steer_ctxs: ?[]const glp_runtime.GlpStepCtx,
        replayed: *bool,
    ) !?*GraphEntry {
        const w = self.ranks.len;
        for (self.graphs.items) |*ge| {
            if (std.meta.eql(ge.key, gkey)) {
                self.graph_clock += 1;
                ge.last_used = self.graph_clock;
                try capture_sink.validateBeforeReplay(&ge.graphs[0]);
                for (0..w) |ri| {
                    if (steer_ctxs) |ctxs| {
                        ge.graphs[ri].applyPatchContext(.{
                            .glp_alphas_va = ctxs[ri].alphas_va,
                            .glp_masks_va = ctxs[ri].masks_va,
                        });
                    }
                    try self.device.replayGraph(self.ranks[ri].q, &ge.graphs[ri], null);
                }
                _ = try capture_sink.markReplayed(&ge.graphs[0], false);
                replayed.* = true;
                return null;
            }
        }
        const is_mtp = (gkey.kind != 0);
        const is_split = (!is_mtp) and (self.ranks[0].w.expert_pager != null);
        if (selectLruGraphEvictIdx(self.graphs.items, is_mtp, is_split)) |victim_idx| {
            try self.syncAll();
            var victim = self.graphs.swapRemove(victim_idx);
            for (0..victim.n_ranks) |ri| {
                victim.graphs[ri].deinit();
            }
        }
        var graphs_tmp: [abi.HIX2_TP_MAX_WORLD]aql_graph.AqlGraph = undefined;
        var init_ranks: usize = 0;
        errdefer for (0..init_ranks) |ri| graphs_tmp[ri].deinit();
        for (0..w) |ri| {
            graphs_tmp[ri] = try hal.AqlGraph.init(self.allocator, self.device, self.ranks[ri].dev_idx, ka_bytes);
            init_ranks += 1;
        }
        self.graph_clock += 1;
        try self.graphs.append(self.allocator, .{
            .key = gkey,
            .graphs = graphs_tmp,
            .n_ranks = @intCast(w),
            .last_used = self.graph_clock,
        });
        init_ranks = 0;
        const new_ent = &self.graphs.items[self.graphs.items.len - 1];
        var cap_ranks: usize = 0;
        errdefer {
            for (0..cap_ranks) |ri| {
                self.device.endGraphCapture(self.ranks[ri].q) catch {};
            }
            if (self.graphs.pop()) |victim| {
                var mv = victim;
                for (0..mv.n_ranks) |ri| {
                    mv.graphs[ri].deinit();
                }
            }
        }
        for (0..w) |ri| {
            try self.device.beginGraphCapture(self.ranks[ri].q, &new_ent.graphs[ri]);
            cap_ranks += 1;
        }
        cap_ranks = 0;
        capture_sink.markCaptureStart(&new_ent.graphs[0]);
        replayed.* = false;
        return new_ent;
    }

    fn abortActiveGraphCapture(self: *Runner) void {
        const w = self.ranks.len;
        for (0..w) |ri| {
            self.device.endGraphCapture(self.ranks[ri].q) catch {};
        }
        if (self.graphs.pop()) |victim| {
            var mv = victim;
            for (0..mv.n_ranks) |ri| {
                mv.graphs[ri].deinit();
            }
        }
    }

    fn finishAndReplayGraph(
        self: *Runner,
        ent: *GraphEntry,
        capture_sink: *aql_graph.GraphCaptureSink,
        steer_ctxs: ?[]const glp_runtime.GlpStepCtx,
    ) !void {
        const w = self.ranks.len;
        for (0..w) |ri| {
            try self.device.endGraphCapture(self.ranks[ri].q);
            if (steer_ctxs) |ctxs| {
                ent.graphs[ri].applyPatchContext(.{
                    .glp_alphas_va = ctxs[ri].alphas_va,
                    .glp_masks_va = ctxs[ri].masks_va,
                });
            }
        }
        _ = try capture_sink.markReplayed(&ent.graphs[0], true);
        for (0..w) |ri| {
            try self.device.replayGraph(self.ranks[ri].q, &ent.graphs[ri], null);
        }
    }

    pub fn deinit(self: *Runner) void {
        for (self.graphs.items) |*ge| {
            for (0..ge.n_ranks) |ri| {
                ge.graphs[ri].deinit();
            }
        }
        self.graphs.deinit(self.allocator);
        if (self.steer) |*st| {
            st.deinit();
            self.steer = null;
        }
        self.free_blocks.deinit(self.allocator);
        self.allocator.free(self.ref_counts);
        if (self.tp_group) |*tp| tp.deinit();
        for (self.ranks, 0..) |*rk, ri| {
            self.device.freeSignal(rk.dev_idx, self.router_sigs[ri]);
            self.device.freeSignal(rk.dev_idx, self.sigs[ri]);
            if (rk.kv_o1) |*ko| ko.deinit();
            if (rk.dsa_kv_stream) |*ds| ds.deinit();
            self.allocator.free(rk.kv_pool_k);
            self.allocator.free(rk.kv_pool_v);
            self.allocator.free(rk.kv_pool_idx_k);
            if (rk.dsa_rkv_side_slot.len > 0) self.allocator.free(rk.dsa_rkv_side_slot);
            rk.w.deinit(self.allocator);
            if (rk.q_copy) |qc| self.device.destroyQueue(qc);
            rk.arena_kv.deinit(self.device);
            rk.arena_scratch.deinit(self.device);
            rk.arena_weights.deinit(self.device);
            self.device.destroyQueue(rk.q);
        }
        if (self.last_layer_eids_len.len > 0) self.allocator.free(self.last_layer_eids_len);
        if (self.last_layer_eids.len > 0) self.allocator.free(self.last_layer_eids);
        if (self.host_all_wave_rids.len > 0) self.allocator.free(self.host_all_wave_rids);
        self.allocator.free(self.host_rids);
        self.allocator.free(self.host_uniq_eids);
        self.allocator.free(self.host_wave_rids);
        self.allocator.free(self.ranks);
    }

    pub fn attachSteer(
        self: *Runner,
        io: std.Io,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        dev_indices: []const u32,
        mem_kind: hal.MemKind,
    ) !void {
        _ = dev_indices;
        var rank_glp_k: [types.MAX_TP_WORLD]glp_runtime.GlpKernels = undefined;
        var rank_devs: [types.MAX_TP_WORLD]u32 = undefined;
        for (self.ranks, 0..) |rk, ri| {
            rank_glp_k[ri] = rk.k.glp;
            rank_devs[ri] = rk.dev_idx;
        }
        self.steer = try types.Mistral5SteerRuntime.init(
            self.allocator,
            io,
            self.device,
            &self.ranks[0].w.mc,
            steer_file,
            steer_alpha,
            steer_layers,
            steer_allow_hook_mismatch,
            rank_devs[0..self.ranks.len],
            rank_glp_k[0..self.ranks.len],
            mem_kind,
            self.max_m,
            self.pp_stage,
        );
    }

    /// Attaches per-rank `KirKvO1` runtime tracking all DSA (plus optional MTP) layers.
    /// Mistral-5 DSA is MQA (`n_kv_heads = 1`, NoPE), so each TP rank maintains identical
    /// per-KV-head fast-weight state `(S, z)` and fuses locally before `wo`.
    pub fn attachKvO1(
        self: *Runner,
        io: std.Io,
        hsaco_dir: []const u8,
        opts_in: kv_o1_mod.KvO1EngineOptions,
        max_seqs: usize,
        mem_kind: hal.MemKind,
    ) !void {
        if (opts_in.mode == .off) return;
        const mc0 = &self.ranks[0].w.mc;
        const n_dsa_all: usize = @as(usize, self.ranks[0].w.n_dsa) + @as(usize, if (self.ranks[0].w.mtp != null) 1 else 0);
        if (n_dsa_all == 0) return;

        const tracked = try self.allocator.alloc(usize, n_dsa_all);
        defer self.allocator.free(tracked);
        for (tracked, 0..) |*t, i| t.* = i;

        const opts = opts_in.withMinDeltaTokens(self.max_m);
        errdefer for (self.ranks) |*rk| {
            if (rk.kv_o1) |*ko| {
                ko.deinit();
                rk.kv_o1 = null;
            }
        };
        for (self.ranks) |*rk| {
            rk.kv_o1 = try kv_o1_mod.KvO1Runtime.init(
                self.allocator,
                io,
                self.device,
                rk.dev_idx,
                hsaco_dir,
                mem_kind,
                n_dsa_all,
                tracked,
                1, // Mistral-5 DSA is MQA (n_kv_heads = 1)
                mc0.head_dim,
                mc0.head_dim,
                max_seqs,
                opts,
            );
        }
    }

    pub fn isKvO1Tier0Active(self: *const Runner) bool {
        if (self.ranks.len == 0) return false;
        const ko = if (self.ranks[0].kv_o1) |*k| k else return false;
        return ko.opts.mode == .active_fuse;
    }

    pub const ShardSalienceStats = struct {
        m1: f32,
        m2: f32,
        lse: f32,
        global_top1_id: u32,
    };

    pub const AggregatedSalience = struct {
        salience: f32,
        surprisal: f32,
        margin: f32,
        top1_id: u32,
    };

    /// Exactly merges per-shard `(m1, m2, lse, top1_id)` statistics into full-vocab
    /// KirKvO1 salience matching `hix2_kvo1_salience_score_f32` (with `target_ids_va = 0`).
    pub fn aggregateShardSalience(
        shards: []const ShardSalienceStats,
        h_ema: *f32,
        cfg: kv_o1_mod.KvO1Config,
    ) AggregatedSalience {
        if (shards.len == 0) return .{ .salience = 0.0, .surprisal = 0.0, .margin = 0.0, .top1_id = 0 };
        const eps = @max(cfg.eps, 1e-12);
        var g_m1: f32 = -std.math.inf(f32);
        var g_m2: f32 = -std.math.inf(f32);
        var g_top1: u32 = 0;
        var max_lse: f32 = -std.math.inf(f32);
        var valid_count: usize = 0;

        for (shards) |sh| {
            if (!std.math.isFinite(sh.m1) or !std.math.isFinite(sh.lse)) continue;
            valid_count += 1;
            if (sh.m1 > g_m1) {
                g_m2 = @max(g_m1, sh.m2);
                g_m1 = sh.m1;
                g_top1 = sh.global_top1_id;
            } else {
                g_m2 = @max(g_m2, sh.m1);
            }
            max_lse = @max(max_lse, sh.lse);
        }
        if (valid_count == 0) return .{ .salience = 0.0, .surprisal = 0.0, .margin = 0.0, .top1_id = 0 };

        var sum_exp: f32 = 0.0;
        for (shards) |sh| {
            if (!std.math.isFinite(sh.m1) or !std.math.isFinite(sh.lse)) continue;
            sum_exp += @exp(sh.lse - max_lse);
        }
        const log_z = max_lse + @log(@max(sum_exp, eps));
        const surprisal = @max(0.0, log_z - g_m1);
        const h_prev = if (std.math.isFinite(h_ema.*)) h_ema.* else 0.0;
        const excess_surprisal = @max(0.0, surprisal - h_prev);
        const margin: f32 = if (std.math.isFinite(g_m2)) @max(0.0, g_m1 - g_m2) else 0.0;
        const salience = cfg.w_surprisal * excess_surprisal + cfg.w_fork * (1.0 / (1.0 + margin));
        h_ema.* = (1.0 - cfg.ema_alpha) * h_prev + cfg.ema_alpha * surprisal;
        return .{
            .salience = salience,
            .surprisal = surprisal,
            .margin = margin,
            .top1_id = g_top1,
        };
    }

    fn scoreAndSyncSalienceRow(
        self: *Runner,
        slot_idx: usize,
        row_idx: u32,
    ) !f32 {
        const w = self.ranks.len;
        const mc0 = &self.ranks[0].w.mc;
        if (w == 1) {
            const rk0 = &self.ranks[0];
            const ko0 = &rk0.kv_o1.?;
            const vocab_u32 = mc0.vocab_size;
            const row_va = rk0.scratch.logits.va + @as(u64, row_idx) * vocab_u32 * @sizeOf(f32);
            try ko0.submitScoreSalience(rk0.q, slot_idx, row_va, 1, vocab_u32, vocab_u32, 0, 0, .{ .barrier = true });
            try self.device.waitSignal(rk0.q, &self.sigs[0], hal.DEFAULT_WAIT_TIMEOUT_NS);
            return try ko0.syncSalienceOnly(slot_idx, 1);
        }

        // Vocab-sharded TP>1 path: compute exact per-shard (m1, m2, lse, top1_id) on GPU,
        // aggregate to full-vocab salience on host (16 B D2H/rank), and broadcast to all ranks.
        var shards: [abi.HIX2_TP_MAX_WORLD]ShardSalienceStats = undefined;
        var vocab_off: u32 = 0;
        var vocab_locals: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
        for (self.ranks, 0..) |*rk, ri| {
            const ko = &rk.kv_o1.?;
            const v_loc: u32 = if (rk.w.vocab_lm_head) |vh| vh.vocab_local else mc0.vocab_size / @as(u32, @intCast(w));
            vocab_locals[ri] = v_loc;
            const row_va = rk.scratch.logits.va + @as(u64, row_idx) * v_loc * @sizeOf(f32);
            try ko.submitScoreSalience(rk.q, slot_idx, row_va, 1, v_loc, v_loc, 0, 0, .{ .barrier = true });
        }
        try self.syncAll();
        for (self.ranks, 0..) |*rk, ri| {
            const v_loc = vocab_locals[ri];
            const raw = try rk.kv_o1.?.readShardSalienceRaw();
            const local_id = @min(raw.top1_local_id, v_loc -| 1);
            var m1_val: [1]f32 = .{0.0};
            const elem_off = (@as(usize, row_idx) * v_loc + local_id) * @sizeOf(f32);
            try self.device.copyD2H(std.mem.sliceAsBytes(&m1_val), rk.arena_scratch.buf, rk.scratch.logits.offset + elem_off);
            const m1 = m1_val[0];
            shards[ri] = .{
                .m1 = m1,
                .m2 = if (v_loc >= 2 and std.math.isFinite(raw.margin)) m1 - raw.margin else -std.math.inf(f32),
                .lse = m1 + raw.surprisal,
                .global_top1_id = vocab_off + local_id,
            };
            vocab_off += v_loc;
        }
        var h_ema = self.ranks[0].kv_o1.?.slots[slot_idx].h_ema_host;
        const agg = aggregateShardSalience(shards[0..w], &h_ema, self.ranks[0].kv_o1.?.cfg);
        for (self.ranks) |*rk| {
            try rk.kv_o1.?.applyAggregatedSalience(slot_idx, agg.salience, agg.surprisal, agg.margin, agg.top1_id, h_ema);
        }
        return agg.salience;
    }

    pub fn shouldObserveShadowStep(
        configured_mode: kv_o1_mod.KvO1Mode,
        n_seqs: usize,
        m_tokens: u32,
        max_delta_tokens: u64,
    ) bool {
        return configured_mode == .shadow_observe and
            n_seqs >= 1 and
            m_tokens > 0 and
            @as(u64, m_tokens) <= max_delta_tokens;
    }

    pub fn rankLogicalPos(rk: *const RankState, sl: *const types.SeqSlot) u32 {
        if (rk.kv_o1) |*ko| {
            if (ko.opts.mode == .active_fuse) return ko.activeLogicalTokens(sl.slot_idx);
        }
        return sl.pos;
    }

    pub fn resetKvO1Slot(self: *Runner, slot_idx: usize) !void {
        for (self.ranks) |*rk| {
            if (rk.kv_o1) |*ko| try ko.resetSlot(slot_idx);
        }
    }

    fn allRanksKvO1Active(self: *const Runner, slot_idx: usize) bool {
        for (self.ranks) |*rk| {
            const ko = if (rk.kv_o1) |*k| k else return false;
            if (!ko.isSlotActive(slot_idx)) return false;
        }
        return true;
    }

    /// Evicts completed Tier-0 overflow blocks into Tier-1 fast weights `(S, z)` across all
    /// TP ranks and all DSA/MTP layers, supporting both non-streaming (`v_pool_va != 0`) and
    /// streaming (`hostLayerVa`, `v_pool_va == 0`). On escalation on any rank, freezes Tier 1
    /// on all ranks and applies bounded reserve + drop-without-fusion compaction so Tier-0
    /// pool capacity is never exceeded.
    pub fn drainKvO1OverflowBlocks(self: *Runner, sl: *types.SeqSlot) !void {
        if (self.ranks.len == 0) return;
        const ko0 = if (self.ranks[0].kv_o1) |*k| k else return;
        if (ko0.opts.mode != .active_fuse) return;
        const t0_0 = if (ko0.slots[sl.slot_idx].tier0) |*tr| tr else return;
        const n_dsa_all: usize = @as(usize, self.ranks[0].w.n_dsa) + @as(usize, if (self.ranks[0].w.mtp != null) 1 else 0);
        const kv_mode_u32 = types.kvO1BlockMode(self.kv_mode);
        var compacted = false;

        while (self.allRanksKvO1Active(sl.slot_idx)) {
            const plan = t0_0.planEviction(ko0.cfg.salience_pin_threshold) orelse break;
            if (plan.victim_lb >= sl.blocks.items.len) break;
            const phys_blk = sl.blocks.items[plan.victim_lb];

            for (self.ranks) |*rk| {
                const ko = &rk.kv_o1.?;
                const ds_opt: ?*const dsa_kvstream.DsaKvStream = if (rk.dsa_kv_stream) |*ds| ds else null;
                const evict_opts: hal.DispatchOpts = if (ds_opt != null) q_sys else .{ .barrier = true };
                for (0..n_dsa_all) |pool_idx| {
                    const kv_pool_va = if (ds_opt) |ds| ds.hostLayerVa(pool_idx) else rk.kv_pool_k[pool_idx];
                    const v_pool_va: u64 = if (ds_opt != null) 0 else rk.kv_pool_v[pool_idx];
                    try ko.submitDeltaUpdateKvBlockEx(
                        rk.q,
                        sl.slot_idx,
                        pool_idx,
                        kv_pool_va,
                        v_pool_va,
                        phys_blk,
                        kv_o1_mod.KV_BLOCK_SIZE,
                        kv_o1_mod.KV_BLOCK_SIZE,
                        kv_mode_u32,
                        0,
                        evict_opts,
                    );
                }
            }
            try self.syncAll();

            var any_escalated = false;
            for (self.ranks) |*rk| {
                const esc = try rk.kv_o1.?.syncEvictionTelemetry(
                    sl.slot_idx,
                    plan.victim_first_token_pos,
                    kv_o1_mod.KV_BLOCK_SIZE,
                    0,
                );
                if (esc.decision == .spill_to_pager) any_escalated = true;
            }
            if (any_escalated) {
                for (self.ranks) |*rk| {
                    rk.kv_o1.?.escalateSlot(sl.slot_idx, plan.victim_first_token_pos);
                }
                break;
            }

            var post_escalated = false;
            for (self.ranks) |*rk| {
                const ko = &rk.kv_o1.?;
                ko.slots[sl.slot_idx].tier0.?.commitEviction(plan);
                if (plan.salient_evicted) {
                    ko.slots[sl.slot_idx].guard.recordEvictedSalientBlock(
                        plan.victim_first_token_pos,
                        kv_o1_mod.KV_BLOCK_SIZE,
                        ko.cfg,
                    );
                    const post_esc = ko.slots[sl.slot_idx].guard.evaluateEscalation(ko.cfg, plan.victim_first_token_pos);
                    if (post_esc.decision == .spill_to_pager) post_escalated = true;
                }
            }
            if (post_escalated) {
                for (self.ranks) |*rk| {
                    rk.kv_o1.?.escalateSlot(sl.slot_idx, plan.victim_first_token_pos);
                }
            }
            const removed = sl.blocks.orderedRemove(plan.victim_lb);
            self.releaseBlock(removed);
            compacted = true;
        }

        if (!self.allRanksKvO1Active(sl.slot_idx)) {
            while (t0_0.shouldDropEscalated(ko0.opts.tier0_reserve_blocks)) {
                const plan = t0_0.planDropForEscalated(ko0.cfg.salience_pin_threshold) orelse break;
                if (plan.victim_lb >= sl.blocks.items.len) break;
                for (self.ranks) |*rk| {
                    rk.kv_o1.?.slots[sl.slot_idx].tier0.?.commitDrop(plan);
                }
                const removed = sl.blocks.orderedRemove(plan.victim_lb);
                self.releaseBlock(removed);
                compacted = true;
            }
        }

        if (compacted) {
            sl.uploaded_blocks = 0;
            if (sl.blocks.items.len > 0) {
                const slice_bytes = std.mem.sliceAsBytes(sl.blocks.items);
                for (self.ranks, 0..) |*rk, ri| {
                    const st = &sl.ranks[ri];
                    try self.device.copyH2D(rk.arena_kv.buf, st.block_table_offset, slice_bytes);
                }
                sl.uploaded_blocks = @intCast(sl.blocks.items.len);
            }
        }
    }

    fn submitSteerSite(
        self: *Runner,
        steer_active: bool,
        steer_ctxs: []const glp_runtime.GlpStepCtx,
        active_graph_ent: ?*GraphEntry,
        site: glp.HookPoint,
        layer: usize,
        m_tokens: u32,
        is_sub_out: bool,
    ) !void {
        return self.submitSteerSiteAddr(steer_active, steer_ctxs, active_graph_ent, site, layer, m_tokens, is_sub_out, null, .f16);
    }

    fn submitSteerSiteAddr(
        self: *Runner,
        steer_active: bool,
        steer_ctxs: []const glp_runtime.GlpStepCtx,
        active_graph_ent: ?*GraphEntry,
        site: glp.HookPoint,
        layer: usize,
        m_tokens: u32,
        is_sub_out: bool,
        x_va_override: ?[]const u64,
        dtype: glp_runtime.TensorDtype,
    ) !void {
        if (!steer_active) return;
        const st = &(self.steer.?);
        const global_layer: u32 = if (self.pp_stage) |ps| ps.layer_start + @as(u32, @intCast(layer)) else @intCast(layer);
        if (st.plan.hook_point != site or !st.ranks[0].isLayerActive(global_layer)) return;
        const capturing = (active_graph_ent != null);
        for (self.ranks, 0..) |*rk, ri| {
            const x_va = if (x_va_override) |ovs|
                ovs[ri]
            else if (is_sub_out)
                rk.scratch.moe_shared_out.va
            else
                rk.scratch.streams.va;
            const g: ?*aql_graph.AqlGraph = if (active_graph_ent) |ent| &ent.graphs[ri] else null;
            try st.ranks[ri].submitSiteEx(
                rk.q,
                g,
                capturing,
                steer_ctxs[ri],
                site,
                global_layer,
                m_tokens,
                x_va,
                dtype,
                true,
                is_sub_out,
            );
        }
    }

    pub fn layerMinVramSlotsAcrossRanks(self: *const Runner, moe_idx: u32) ?usize {
        if (self.ranks[0].w.expert_pager == null) return null;
        var min_slots: usize = std.math.maxInt(usize);
        for (self.ranks) |*rk| {
            const ep = &(rk.w.expert_pager orelse return null);
            min_slots = @min(min_slots, ep.layerVramSlots(moe_idx));
        }
        return min_slots;
    }

    pub fn minLayerVramSlots(self: *const Runner) ?usize {
        const ep = self.ranks[0].w.expert_pager orelse return null;
        if (ep.core.num_layers == 0) return null;
        var min_slots: usize = std.math.maxInt(usize);
        for (0..ep.core.num_layers) |li| {
            min_slots = @min(min_slots, self.layerMinVramSlotsAcrossRanks(@intCast(li)) orelse return null);
        }
        return min_slots;
    }

    pub fn freeBlocksCount(self: *const Runner) u32 {
        return @intCast(self.free_blocks.items.len);
    }

    pub fn ensureSeqBlocks(self: *Runner, slot: *types.SeqSlot, needed_tokens: u32) !void {
        const capped = @min(self.max_seq_len, needed_tokens);
        const needed_blocks: usize = std.math.divCeil(u32, capped, types.KV_BLOCK_SIZE) catch return error.InvalidSeqLen;
        if (slot.blocks.items.len < needed_blocks) {
            const add_n = needed_blocks - slot.blocks.items.len;
            if (self.free_blocks.items.len < add_n) return error.OutOfKvBlocks;
            try slot.blocks.ensureTotalCapacity(self.allocator, needed_blocks);
            for (0..add_n) |_| {
                const blk = self.free_blocks.pop().?;
                self.ref_counts[blk] = 1;
                slot.blocks.appendAssumeCapacity(blk);
            }
        }
        if (slot.uploaded_blocks < slot.blocks.items.len) {
            const start: usize = slot.uploaded_blocks;
            const slice_bytes = std.mem.sliceAsBytes(slot.blocks.items[start..]);
            for (self.ranks, 0..) |*rk, ri| {
                const st = &slot.ranks[ri];
                try self.device.copyH2D(rk.arena_kv.buf, st.block_table_offset + @as(u64, start) * 4, slice_bytes);
            }
            slot.uploaded_blocks = @intCast(slot.blocks.items.len);
        }
    }

    pub fn releaseBlock(self: *Runner, blk: u32) void {
        if (blk >= self.kv_pool_blocks) return;
        if (self.ref_counts[blk] > 0) self.ref_counts[blk] -= 1;
        if (self.ref_counts[blk] == 0) {
            self.free_blocks.appendAssumeCapacity(blk);
        }
    }

    fn uniformPoolRelease(ctx: *anyopaque, blk: u32) void {
        const self: *Runner = @ptrCast(@alignCast(ctx));
        self.releaseBlock(blk);
    }

    pub fn uniformBlockPool(self: *Runner) radix_tree.UniformBlockPool {
        return .{
            .ctx = self,
            .ref_counts = self.ref_counts,
            .releaseFn = uniformPoolRelease,
        };
    }

    pub fn releaseSeqBlocks(self: *Runner, slot: *types.SeqSlot) !void {
        for (slot.blocks.items) |blk| {
            self.releaseBlock(blk);
        }
        slot.blocks.clearRetainingCapacity();
        slot.uploaded_blocks = 0;
    }

    pub fn rewindSeqBlocks(self: *Runner, slot: *types.SeqSlot, committed_end_pos: u32) void {
        rewindSeqBlocksState(
            self.max_seq_len,
            self.kv_pool_blocks,
            &self.free_blocks,
            self.ref_counts,
            slot,
            committed_end_pos,
        );
    }

    pub fn rewindSeqBlocksState(
        max_seq_len: u32,
        kv_pool_blocks: u32,
        free_blocks: *std.ArrayList(u32),
        ref_counts: []u32,
        slot: *types.SeqSlot,
        committed_end_pos: u32,
    ) void {
        const keep_blks: usize = if (committed_end_pos == 0)
            0
        else
            std.math.divCeil(u32, @min(max_seq_len, committed_end_pos), types.KV_BLOCK_SIZE) catch unreachable;
        while (slot.blocks.items.len > keep_blks) {
            const last_blk = slot.blocks.items[slot.blocks.items.len - 1];
            if (last_blk < ref_counts.len and ref_counts[last_blk] > 1) break;
            _ = slot.blocks.pop();
            if (last_blk < kv_pool_blocks) {
                if (ref_counts[last_blk] > 0) ref_counts[last_blk] -= 1;
                if (ref_counts[last_blk] == 0) {
                    free_blocks.appendAssumeCapacity(last_blk);
                }
            }
        }
        slot.uploaded_blocks = @min(slot.uploaded_blocks, @as(u32, @intCast(slot.blocks.items.len)));
    }

    pub fn syncPosGpu(self: *Runner, slot: *const types.SeqSlot) !void {
        for (self.ranks, 0..) |*rk, ri| {
            const st = &slot.ranks[ri];
            try self.device.copyH2D(rk.arena_kv.buf, st.pos_gpu_va - rk.arena_kv.buf.va, std.mem.asBytes(&slot.pos));
        }
    }

    pub fn captureGdpSnapshot(self: *Runner, slot: *const types.SeqSlot, host_rank_bufs: []const []u8) !void {
        const bank = slot.active_bank;
        for (self.ranks, 0..) |*rk, ri| {
            const st = &slot.ranks[ri];
            if (st.gdp_bank_bytes == 0) continue;
            try self.device.copyD2H(host_rank_bufs[ri][0..st.gdp_bank_bytes], rk.arena_kv.buf, st.gdp_bank_offsets[bank]);
        }
    }

    pub fn restoreGdpSnapshot(self: *Runner, slot: *types.SeqSlot, host_rank_bufs: []const []const u8) !void {
        slot.active_bank = 0;
        slot.has_mtp_pending = false;
        for (self.ranks, 0..) |*rk, ri| {
            const st = &slot.ranks[ri];
            if (st.gdp_bank_bytes > 0) {
                try self.device.copyH2D(rk.arena_kv.buf, st.gdp_bank_offsets[0], host_rank_bufs[ri][0..st.gdp_bank_bytes]);
            }
        }
        try self.syncPosGpu(slot);
    }

    pub fn syncAll(self: *Runner) !void {
        for (self.ranks, 0..) |*rk, ri| {
            try self.device.submitBarrier(rk.q, &.{}, &self.sigs[ri]);
            self.device.flushQueue(rk.q);
        }
        for (self.ranks, 0..) |*rk, ri| {
            try self.device.waitSignal(rk.q, &self.sigs[ri], 65_000_000_000);
        }
        self.router_sig_armed = false;
        if (self.tp_group) |*tp| try tp.checkAbort();
    }

    fn submitKernel(self: *Runner, rk: *RankState, kern: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(rk.q, kern, grid, block, 0, std.mem.asBytes(args), null, pipe_opts);
    }

    fn submitKernelLds(self: *Runner, rk: *RankState, kern: hal.KernelDesc, grid: [3]u32, block: [3]u32, lds_bytes: u32, args: anytype) !void {
        try self.device.submitKernelEx(rk.q, kern, grid, block, lds_bytes, std.mem.asBytes(args), null, pipe_opts);
    }

    fn submitKernelSys(self: *Runner, rk: *RankState, kern: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(rk.q, kern, grid, block, 0, std.mem.asBytes(args), null, q_sys);
    }

    fn writeResolveItemsForRank(
        rk: *RankState,
        seqs: []const *types.SeqSlot,
        toks_per_seq: []const []const u32,
        is_decode: bool,
    ) !void {
        const ds = if (rk.dsa_kv_stream) |*s| s else return;
        const mc0 = &rk.w.mc;
        var items_buf: [16]abi.Hix2Mistral5DsaKvResolveItem = undefined;
        if (seqs.len > items_buf.len) return error.TooManyResolveItems;
        var t_off: u32 = 0;
        for (seqs, toks_per_seq, 0..) |sl, ts, si| {
            const sm: u32 = @intCast(ts.len);
            const eff_pos = rankLogicalPos(rk, sl);
            const eff_end = eff_pos + sm;
            const need_sparse = (eff_end > mc0.dsa_topk);
            const topk_va: u64 = if (need_sparse)
                (rk.scratch.dsa_topk_ids.va + @as(u64, t_off) * mc0.dsa_topk * 4)
            else
                0;
            items_buf[si] = .{
                .block_table_va = sl.ranks[rk.rank].block_table_va,
                .topk_ids_va = topk_va,
                .pos_ptr_va = if (is_decode) sl.ranks[rk.rank].pos_gpu_va else 0,
                .pos_start = eff_pos,
                .m_tokens = sm,
                .topk = mc0.dsa_topk,
                .pad0 = 0,
            };
            t_off += sm;
        }
        try ds.writeResolveItems(items_buf[0..seqs.len]);
    }

    fn submitF16Mat(self: *Runner, rk: *RankState, m: types.F16Mat, x_va: u64, out_va: u64, m_tokens: u32, out_f32: bool) !void {
        if (m_tokens == 0 or m.rows == 0) return;
        const use_tiled_dense = (m_tokens > 8) and (m.rows >= 32) and ((m.cols & 7) == 0);
        if (!use_tiled_dense) {
            try dense_gemm.submitGemv(
                self.device,
                rk.q,
                rk.dev_idx,
                .{
                    .dense_gemv = rk.k.dense_gemv,
                    .dense_gemv_m8 = rk.k.dense_gemv_m8,
                    .dense_gemv_smalln = if (self.m5_smalln_gemv) rk.k.dense_gemv_smalln else null,
                },
                x_va,
                m.va,
                out_va,
                m_tokens,
                m.rows,
                m.cols,
                out_f32,
                pipe_opts,
            );
            return;
        }
        const seg = [_]abi.Hix2DenseGemmSeg{.{
            .x_va = x_va,
            .w_va = m.va,
            .out_va = out_va,
            .g_begin = 0,
            .g_end = 0,
            .n_rows = m.rows,
            .ldx = m.cols,
            .ldo = m.rows,
            .out_f32 = if (out_f32) 1 else 0,
        }};
        const pbuf = dense_gemm.PartialBuf{ .va = rk.scratch.gemm_partial.va, .bytes = rk.scratch.gemm_partial.size };
        _ = try dense_gemm.submitExWithSplitK(self.device, rk.q, rk.dev_idx, rk.k.dense_gemm, m_tokens, m.cols, &seg, false, pbuf, null, pipe_opts);
    }

    fn quantizeInputFwhtInto(self: *Runner, rk: *RankState, x_va: u64, out_i8_va: u64, out_sc_va: u64, m_tokens: u32, k_cols: u32, col_off: u32) !void {
        const qa = abi.Hix2FwhtQuantI8Args{
            .x_va = x_va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = out_i8_va,
            .out_sc_va = out_sc_va,
            .n_rows = m_tokens,
            .x_src_div = 1,
            .expert_mod = 0,
            .k_cols = k_cols,
            .rot_in = 128,
            .swiglu_mode = 0,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = col_off,
            .seed = rk.w.hi2_col_seed,
        };
        const tiles = k_cols >> 7;
        if (m_tokens > 1 and tiles > 0 and tiles <= 4) {
            const rows_per_cta = 8 / tiles;
            const grid_x = (m_tokens + rows_per_cta - 1) / rows_per_cta;
            try self.submitKernel(rk, rk.k.v5_fwht_quant_multirow.?, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, &qa);
        } else {
            try self.submitKernel(rk, rk.k.v5_fwht_quant.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &qa);
        }
    }

    fn quantizeInputFwht(self: *Runner, rk: *RankState, x_va: u64, m_tokens: u32, k_cols: u32, col_off: u32) !void {
        return self.quantizeInputFwhtInto(rk, x_va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tokens, k_cols, col_off);
    }

    fn quantizeInputFitq2Into(
        self: *Runner,
        rk: *RankState,
        x_va: u64,
        out_i8_va: u64,
        out_sc_va: u64,
        out_sum_va: u64,
        m_tokens: u32,
        k_cols: u32,
        rot_in: u32,
        sign_in_va: u64,
    ) !void {
        if (!rk.k.fitq2.loaded) return error.MissingKernelModule;
        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_va,
            .sign_in_va = sign_in_va,
            .out_i8_va = out_i8_va,
            .out_sc_va = out_sc_va,
            .out_sum_va = out_sum_va,
            .n_rows = m_tokens,
            .k_cols = k_cols,
            .rot_in = rot_in,
            .x_stride = 0,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        const lds_bytes = if (self.device.gfxTarget(rk.dev_idx) == hal.METAL_GFX_TARGET) 0 else fitq_loader_common.quantDynLdsBytes(rot_in);
        try self.submitKernelLds(rk, rk.k.fitq2.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, lds_bytes, &qa);
    }

    fn quantizeInputFitq2(self: *Runner, rk: *RankState, x_va: u64, m_tokens: u32, k_cols: u32, rot_in: u32, sign_in_va: u64) !void {
        return self.quantizeInputFitq2Into(rk, x_va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tokens, k_cols, rot_in, sign_in_va);
    }

    fn quantizeClampedRelu2Fitq2(
        self: *Runner,
        rk: *RankState,
        x_va: u64,
        m_tokens: u32,
        k_cols: u32,
        rot_in: u32,
        sign_in_va: u64,
        clamp_scale: f32,
    ) !void {
        if (rk.k.clamped_relu2_fitq2_quant_a8_blk128) |fused_k| {
            const qa = abi.Hix2FitqQuantA8Blk128Args{
                .x_va = x_va,
                .sign_in_va = sign_in_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .out_sum_va = rk.scratch.x_sum.va,
                .n_rows = m_tokens,
                .k_cols = k_cols,
                .rot_in = rot_in,
                .x_stride = 0,
                .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
                ._pad = @bitCast(clamp_scale),
            };
            const lds_bytes = if (self.device.gfxTarget(rk.dev_idx) == hal.METAL_GFX_TARGET) 0 else fitq_loader_common.quantDynLdsBytes(rot_in);
            try self.submitKernelLds(rk, fused_k, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, lds_bytes, &qa);
            return;
        }
        const act = abi.Hix2Mistral5ActArgs{
            .x_va = x_va,
            .out_va = x_va,
            .n_elems = m_tokens * k_cols,
            .clamp_scale = clamp_scale,
        };
        try self.submitKernel(rk, rk.k.clamped_relu2, .{ (act.n_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &act);
        try self.quantizeInputFitq2(rk, x_va, m_tokens, k_cols, rot_in, sign_in_va);
    }

    fn canShareMatQuant(a: types.Mat, b: types.Mat) bool {
        return switch (a) {
            .hi2v6 => b == .hi2v6,
            .fitq2 => |fa| switch (b) {
                .fitq2 => |fb| fa.desc.k_cols == fb.desc.k_cols and fa.desc.rot_in == fb.desc.rot_in and fa.desc.sign_in_va == fb.desc.sign_in_va,
                else => false,
            },
            .f16 => false,
        };
    }

    fn submitFitq2Mat(self: *Runner, rk: *RankState, fm: types.FitqMat, out_va: u64, m_tokens: u32, out_f32: bool) !void {
        if (!rk.k.fitq2.loaded) return error.MissingKernelModule;
        const fd = fm.desc;
        const fk = rk.k.fitq2.forCode(fd.code);
        const multi_fk = rk.k.fitq2.forCodeM4Sk4(fd.code);
        const sk8_fk = rk.k.fitq2.forCodeM4Sk8(fd.code);
        const g_r: u32 = (fd.r_total + 63) / 64;
        const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
        const is_metal = (self.device.gfxTarget(rk.dev_idx) == hal.METAL_GFX_TARGET);
        const is_rdna1 = !is_metal and spec.family == .rdna1;
        const use_v2_m4_sk8 = is_rdna1 and m_tokens >= 2 and m_tokens <= 4 and
            sk8_fk.has_m4_sk8 and fd.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd.k_cols >= 512 and
            (fd.r_total % 32) == 0 and g_r >= 8 and g_r <= 128 and (g_r >= 16 or m_tokens >= 3);
        const use_v2_bm16_small_m = if (use_v2_m4_sk8)
            false
        else if (is_rdna1)
            m_tokens >= 2 and m_tokens <= 4 and
                fd.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd.k_cols >= 512 and g_r >= 32 and g_r <= 64 and
                (g_r < 64 or fd.code == abi.HIX2_FITQ_CODE_FQ5 or fd.code == abi.HIX2_FITQ_CODE_FQ5P5 or (fd.code == abi.HIX2_FITQ_CODE_FQ6 and m_tokens >= 3) or m_tokens == 4)
        else
            !is_metal and (m_tokens == 3 or m_tokens == 4) and
                fd.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd.k_cols >= 512 and g_r >= 32 and g_r < 64;
        const use_v2_m4_sk4 = !is_metal and !use_v2_m4_sk8 and !use_v2_bm16_small_m and m_tokens >= 2 and m_tokens <= 4 and
            multi_fk.has_m4_sk4 and fd.k_cols >= 512 and g_r >= 64;
        const use_v2_multi = use_v2_m4_sk8 or use_v2_m4_sk4 or
            (m_tokens > 1 and m_tokens <= 8 and fk.has_m4_m8 and (g_r >= rk.cu_count * 4));
        var fused_unrot = false;
        if ((!use_v2_bm16_small_m and m_tokens <= 4) or use_v2_multi) {
            const use_sk4 = if (use_v2_multi) (use_v2_m4_sk8 or use_v2_m4_sk4) else (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
            const bpw_x16 = fitq_loader_common.fitqBpwX16(true, fd.code);
            const eff_tile_bm: u32 = if (use_v2_multi and m_tokens > 4) 8 else 4;
            const use_slc: u32 = if (use_v2_m4_sk8 or use_v2_m4_sk4 or spec.l3_infinity_cache_mb == 0)
                0
            else if (arch_spec.useSlcForMatrix(spec, m_tokens, eff_tile_bm, fd.r_total, fd.k_cols, bpw_x16, m_tokens > 1))
                1
            else
                0;
            const dv = abi.Hix2FitqGemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_sum_va = rk.scratch.x_sum.va,
                .desc_va = fm.desc_va,
                .router_ids_va = 0,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .out_stride = fd.r_total,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = @intFromBool(out_f32),
                .use_slc = use_slc,
            };
            const dv_kern = if (use_v2_m4_sk8)
                sk8_fk.gemv_a8_m4_cta_sk8
            else if (use_v2_m4_sk4)
                multi_fk.gemv_a8_m4_cta_sk4
            else if (use_v2_multi)
                (if (m_tokens <= 4) fk.gemv_a8_m4 else fk.gemv_a8_m8)
            else if (use_sk4)
                fk.gemv_a8_cta_sk4
            else
                fk.gemv_a8;
            const dv_gx: u32 = if (use_v2_m4_sk8) (fd.r_total + 31) / 32 else g_r;
            const dv_gy: u32 = if (use_v2_multi) 1 else m_tokens;
            try self.submitKernel(rk, dv_kern, .{ dv_gx, dv_gy, 1 }, .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 }, &dv);
        } else {
            const is_bm16 = (m_tokens <= 16);
            const is_bm64 = (m_tokens > 32);
            const m5_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
            var did_twopass = false;
            if (rk.k.fitq2.has_metal_nax_twopass and m_tokens >= fitq2_twopass.METAL_NAX_MIN_M) {
                if (rk.k.fitq2.forCodeDecodeToI8(fd.code)) |dec_kern| {
                    if (fitq2_twopass.planMetalTwoPass(.{
                        .min_m = fitq2_twopass.METAL_NAX_MIN_M,
                        .min_code = abi.HIX2_FITQ_CODE_FQ0P5,
                        .m_tokens = m_tokens,
                        .r_total = fd.r_total,
                        .k_total = fd.k_cols,
                        .out_stride = fd.r_total,
                        .code = fd.code,
                        .rot_out = fd.rot_out,
                        .apply_unrot = fd.rot_out > 1,
                        .unit_bits = fd.pad[0],
                        .eff_scale_va = fd.eff_scale_va,
                        .out_signs_va = fd.out_signs_va,
                        .scratch_bytes = rk.scratch.gemm_partial.size,
                    })) |tp| {
                        const slot_va = rk.scratch.gemm_partial.va;
                        const da = abi.Hix2Fitq2DecodeToI8Args{
                            .desc_va = fm.desc_va,
                            .out_i8_va = slot_va,
                            .r0 = 0,
                            .ns = tp.r_total,
                            .n_kt = tp.n_kt,
                            ._pad = 0,
                        };
                        try self.submitKernel(rk, dec_kern, .{ fitq2_twopass.metalDecodeGridX(tp.n_kt), fitq2_twopass.metalDecodeGridY(tp.r_total), 1 }, .{ 128, 1, 1 }, &da);
                        const use_bm64 = fitq2_twopass.metalUseBm64(m_tokens);
                        const use_bm64_nounrot = use_bm64 and rk.k.fitq2.pf_nax_i8_bm64_bn128_nounrot != null;
                        const p2_k = if (use_bm64_nounrot)
                            rk.k.fitq2.pf_nax_i8_bm64_bn128_nounrot.?
                        else if (use_bm64)
                            rk.k.fitq2.pf_nax_i8_bm64_bn128
                        else if (tp.fuse_unrot)
                            rk.k.fitq2.pf_nax_i8_bm32_bn128_unrot
                        else
                            rk.k.fitq2.pf_nax_i8_bm32_bn128;
                        const p2_nt: u32 = if (use_bm64) 256 else 128;
                        const fuse_p2_unrot = if (use_bm64_nounrot) false else tp.fuse_unrot;
                        const mm2 = abi.Hix2FitqGemmA8Args{
                            .x_i8_va = rk.scratch.x_i8.va,
                            .x_sc_va = rk.scratch.x_sc.va,
                            .x_sum_va = rk.scratch.x_sum.va,
                            .sorted_ids_va = slot_va,
                            .cta_info_va = 0,
                            .num_ctas_va = 0,
                            .descs_va = fm.desc_va,
                            .out_va = out_va,
                            .pairs = m_tokens,
                            .x_src_div = 1,
                            .out_stride = fd.r_total,
                            .expert_mod = 1,
                            .out_f32 = @intFromBool(out_f32),
                            .split_k = if (fuse_p2_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
                        };
                        try self.submitKernel(rk, p2_k, .{ fitq2_twopass.metalGemmGridX(m_tokens), fitq2_twopass.metalGemmGridY(tp.r_total), 1 }, .{ p2_nt, 1, 1 }, &mm2);
                        fused_unrot = fuse_p2_unrot;
                        did_twopass = true;
                    }
                }
            }
            if (!did_twopass and is_bm64 and rk.k.fitq2.has_twopass) {
                if (rk.k.fitq2.forCodeDecodeToI8(fd.code)) |dec_kern| {
                    if (fitq2_twopass.planTwoPass(.{
                        .min_m = fitq2_twopass.DEFAULT_MIN_M,
                        .min_code = fitq2_twopass.minCodeForArch(m5_spec.has_wmma_i8),
                        .m_tokens = m_tokens,
                        .r_total = fd.r_total,
                        .k_total = fd.k_cols,
                        .out_stride = fd.r_total,
                        .code = fd.code,
                        .rot_out = fd.rot_out,
                        .apply_unrot = fd.rot_out > 1,
                        .unit_bits = fd.pad[0],
                        .eff_scale_va = fd.eff_scale_va,
                        .out_signs_va = fd.out_signs_va,
                        .scratch_bytes = rk.scratch.gemm_partial.size,
                    })) |tp| {
                        const slot_va = rk.scratch.gemm_partial.va;
                        var r0: u32 = 0;
                        while (r0 < tp.r_total) : (r0 += tp.n_chunk) {
                            const ns = fitq2_twopass.chunkRowCount(tp, r0);
                            const da = abi.Hix2Fitq2DecodeToI8Args{
                                .desc_va = fm.desc_va,
                                .out_i8_va = slot_va,
                                .r0 = r0,
                                .ns = ns,
                                .n_kt = tp.n_kt,
                                ._pad = 0,
                            };
                            try self.submitKernel(rk, dec_kern, .{ fitq2_twopass.decodeGridX(ns, tp.n_kt), 1, 1 }, .{ 256, 1, 1 }, &da);
                            const sk = tp.split_k;
                            const fuse_u = tp.canFuseUnrot();
                            const p2_out_va = if (sk > 1) slot_va + tp.partial_off_bytes else fitq2_twopass.outVaOffset(out_va, r0, out_f32);
                            const mm2 = abi.Hix2Fitq2I8GemmA8Args{
                                .x_i8_va = rk.scratch.x_i8.va,
                                .x_sc_va = rk.scratch.x_sc.va,
                                .x_sum_va = rk.scratch.x_sum.va,
                                .w_i8_va = slot_va,
                                .eff_scale_va = fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                .out_signs_va = if (fuse_u) fitq2_twopass.outSignsVa(fd.out_signs_va, r0) else 0,
                                .out_va = p2_out_va,
                                .M = m_tokens,
                                .ns = ns,
                                .K = tp.k_total,
                                .out_stride = if (sk > 1) ns else fd.r_total,
                                .shift_c = tp.shift_c,
                                .unit = tp.unit,
                                .flags = (if (out_f32) abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 else 0) |
                                    (if (fuse_u) abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT else 0),
                                .split_k = sk,
                            };
                            const p2_k = if (sk > 1) rk.k.fitq2.i8_gemm_a8_bm64_bn128_splitk else rk.k.fitq2.i8_gemm_a8_bm64_bn128;
                            try self.submitKernel(rk, p2_k, .{ fitq2_twopass.gemmGridX(m_tokens), fitq2_twopass.gemmGridY(ns), sk }, .{ 256, 1, 1 }, &mm2);
                            if (sk > 1) {
                                if (tp.fuse_unrot) {
                                    const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                                        .partial_va = slot_va + tp.partial_off_bytes,
                                        .eff_scale_va = fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                        .out_signs_va = fitq2_twopass.outSignsVa(fd.out_signs_va, r0),
                                        .out_va = fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                        .m_tokens = m_tokens,
                                        .r_total = ns,
                                        .out_stride = fd.r_total,
                                        .split_k = sk,
                                        .rot_out = fd.rot_out,
                                        .out_f32 = @intFromBool(out_f32),
                                    };
                                    try self.submitKernel(rk, rk.k.fitq2.splitk_reduce_unrot, .{ (ns + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ur_args);
                                } else {
                                    const red_args = abi.Hix2V5SplitKReduceArgs{
                                        .partial_va = slot_va + tp.partial_off_bytes,
                                        .row_scale_va = fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                        .x_sc_va = 0,
                                        .out_va = fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                        .m_tokens = m_tokens,
                                        .r_total = ns,
                                        .out_stride = fd.r_total,
                                        .split_k = sk,
                                        .out_f32 = @intFromBool(out_f32),
                                        .pad = 0,
                                    };
                                    try self.submitKernel(rk, rk.k.fitq2.splitk_reduce, .{ (ns + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, &red_args);
                                }
                            }
                        }
                        fused_unrot = tp.fuse_unrot;
                        did_twopass = true;
                    }
                }
            }
            if (!did_twopass) {
            const bn_fk = if (is_bm64) rk.k.fitq2.forCodeBm64Bn128(fd.code) else fk;
            const max_partial_elems: usize = rk.scratch.gemm_partial.size / @sizeOf(f32);
            const plan = planFitq2DenseDispatchForArch(m_tokens, fd.r_total, fd.k_cols, fd.rot_out, bn_fk.has_bm64_bn128, rk.cu_count, max_partial_elems, is_rdna1);
            const sk = plan.split_k;
            const gx: u32 = (m_tokens + plan.bm - 1) / plan.bm;
            const gy: u32 = if (is_bm16 or plan.use_bn128) (fd.r_total + 127) / 128 else g_r;
            const nt: u32 = if (is_bm64) 256 else 128;
            const mm = abi.Hix2FitqGemmA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_sum_va = rk.scratch.x_sum.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = fm.desc_va,
                .out_va = if (sk > 1) rk.scratch.gemm_partial.va else out_va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = fd.r_total,
                .expert_mod = 1,
                .out_f32 = if (sk > 1) 1 else @intFromBool(out_f32),
                .split_k = if (sk > 1) sk else if (plan.fuse_bm64_bn128_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
            };
            const kern = if (is_bm16)
                (if (sk > 1) fk.gemm_a8_bm16_splitk else fk.gemm_a8_bm16)
            else if (plan.use_bn128)
                (if (sk > 1) bn_fk.gemm_a8_bm64_bn128_splitk else bn_fk.gemm_a8_bm64_bn128)
            else if (is_bm64)
                (if (sk > 1) fk.gemm_a8_bm64_splitk else fk.gemm_a8_bm64)
            else
                (if (sk > 1) fk.gemm_a8_splitk else fk.gemm_a8);
            try self.submitKernel(rk, kern, .{ gx, gy, if (sk > 1) sk else 1 }, .{ nt, 1, 1 }, &mm);
            if (sk > 1) {
                if (plan.can_fuse_unrot) {
                    const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                        .partial_va = rk.scratch.gemm_partial.va,
                        .eff_scale_va = fd.eff_scale_va,
                        .out_signs_va = fd.out_signs_va,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .r_total = fd.r_total,
                        .out_stride = fd.r_total,
                        .split_k = sk,
                        .rot_out = fd.rot_out,
                        .out_f32 = @intFromBool(out_f32),
                    };
                    try self.submitKernel(rk, rk.k.fitq2.splitk_reduce_unrot, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ur_args);
                    fused_unrot = true;
                } else {
                    const red_args = abi.Hix2V5SplitKReduceArgs{
                        .partial_va = rk.scratch.gemm_partial.va,
                        .row_scale_va = fd.eff_scale_va,
                        .x_sc_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .r_total = fd.r_total,
                        .out_stride = fd.r_total,
                        .split_k = sk,
                        .out_f32 = @intFromBool(out_f32),
                        .pad = 0,
                    };
                    try self.submitKernel(rk, rk.k.fitq2.splitk_reduce, .{ (fd.r_total + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, &red_args);
                }
            } else {
                fused_unrot = plan.fuse_bm64_bn128_unrot;
            }
            }
        }
        if (fd.rot_out > 1 and !fused_unrot) {
            const ua = abi.Hix2FitqUnrotOutArgs{
                .y_va = out_va,
                .out_signs_va = fd.out_signs_va,
                .descs_va = fm.desc_va,
                .eids_va = 0,
                .n_rows = m_tokens,
                .n_cols = fd.r_total,
                .rot_out = fd.rot_out,
                .out_stride = fd.r_total,
                .expert_mod = 1,
                .is_f32 = @intFromBool(out_f32),
            };
            try self.submitKernel(rk, rk.k.fitq2.unrot_out, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ua);
        }
    }

    fn submitMat(self: *Runner, rk: *RankState, mat: types.Mat, x_va: u64, out_va: u64, m_tokens: u32, col_off: u32, already_quantized: bool) !void {
        switch (mat) {
            .f16 => |fm| try self.submitF16Mat(rk, fm, x_va, out_va, m_tokens, false),
            .fitq2 => |fm| {
                if (!already_quantized) {
                    try self.quantizeInputFitq2(rk, x_va, m_tokens, fm.desc.k_cols, fm.desc.rot_in, fm.desc.sign_in_va);
                }
                try self.submitFitq2Mat(rk, fm, out_va, m_tokens, false);
            },
            .hi2v6 => |hm| {
                if (!already_quantized) {
                    try self.quantizeInputFwht(rk, x_va, m_tokens, hm.cols, col_off);
                }
                const n_rt: u32 = (hm.rows + 15) / 16;
                const n_kt: u32 = hm.cols / 16;
                if (m_tokens <= 8) {
                    const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                    const bpw_x16: u32 = arch_spec.hi2V6BpwX16(hm.desc0.n_words);
                    const slc_bit: u32 = hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                        spec,
                        m_tokens,
                        arch_spec.useSlcForMatrix(spec, m_tokens, 16, hm.rows, hm.cols, bpw_x16, false),
                        self.dlc_bypass_mode,
                    );
                    const dv = abi.Hix2V5GemvA8Args{
                        .x_i8_va = rk.scratch.x_i8.va,
                        .x_sc_va = rk.scratch.x_sc.va,
                        .desc_va = hm.desc_va,
                        .router_ids_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = hm.rows,
                        .expert_mod = 1,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = arch_spec.v5GemvUseSlcFlags((slc_bit & 1) != 0, !self.m5_cid18_gemv, util.env.isKirPrefetchEnabled()) |
                            (slc_bit & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                    };
                    const v6_soa = (hm.desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                    const no_cb3 = (hm.desc0.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
                    const fast_cid: Hi2FastCid = if (self.m5_cid18_gemv and v6_soa and no_cb3) switch (hm.desc0.uniform_cid) {
                        18 => .cid18,
                        2 => .cid2,
                        5 => .cid5,
                        else => .none,
                    } else .none;
                    const fast_kern: ?hal.KernelDesc = switch (fast_cid) {
                        .cid18 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid18_soa_m4 else rk.k.v6_gemv_a8_cid18_soa_m8,
                        .cid2 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid2_soa_m4 else rk.k.v6_gemv_a8_cid2_soa_m8,
                        .cid5 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid5_soa_m4 else rk.k.v6_gemv_a8_cid5_soa_m8,
                        .none => null,
                    };
                    const can_plain8_soa = self.m5_plain8_gemv and v6_soa and no_cb3 and
                        (hm.desc0.uniform_cid == 23) and
                        rk.k.v6_gemv_a8_plain8_soa_m4 != null and
                        rk.k.v6_gemv_a8_plain8_soa_m8 != null;
                    if (fast_kern) |fk| {
                        try self.submitKernel(rk, fk, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, &dv);
                    } else if (can_plain8_soa) {
                        const kern = if (m_tokens <= 4) rk.k.v6_gemv_a8_plain8_soa_m4.? else rk.k.v6_gemv_a8_plain8_soa_m8.?;
                        try self.submitKernel(rk, kern, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, &dv);
                    } else if (m_tokens >= 2) {
                        const m_blk: u32 = if (v6_soa) 128 else 256;
                        const kern = if (m_tokens <= 4) rk.k.v6_gemv_a8_m4.? else if (m_tokens <= 6) rk.k.v6_gemv_a8_m6.? else rk.k.v6_gemv_a8_m8.?;
                        try self.submitKernel(rk, kern, .{ n_rt, 1, 1 }, .{ m_blk, 1, 1 }, &dv);
                    } else if (hm.cols >= 512 and hm.rows <= 16384) {
                        try self.submitKernel(rk, rk.k.v6_gemv_a8_cta_sk4.?, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, &dv);
                    } else {
                        try self.submitKernel(rk, rk.k.v6_gemv_a8.?, .{ n_rt, 1, 1 }, .{ 64, 1, 1 }, &dv);
                    }
                    _ = n_kt;
                    return;
                }

                const mm = abi.Hix2V5GemmA8Args{
                    .x_i8_va = rk.scratch.x_i8.va,
                    .x_sc_va = rk.scratch.x_sc.va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = hm.desc_va,
                    .out_va = out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = hm.rows,
                    .expert_mod = 0,
                    .out_f32 = arch_spec.v5GemmOutF32Flags(false, util.env.isKirPrefetchEnabled()),
                    .split_k = 0,
                };
                if (selectV6DenseBn128Kernel(&rk.k, &hm.desc0, m_tokens, rk.is_rdna2)) |bn| {
                    try self.submitKernel(
                        rk,
                        bn.kern,
                        .{ (hm.rows + 127) / 128, (m_tokens + bn.bm - 1) / bn.bm, 1 },
                        .{ bn.nt, 1, 1 },
                        &mm,
                    );
                } else if (m_tokens >= 32) {
                    try self.submitKernel(rk, rk.k.v6_gemm_a8_bm64.?, .{ (m_tokens + 63) / 64, n_rt, 1 }, .{ 128, 1, 1 }, &mm);
                } else {
                    try self.submitKernel(rk, rk.k.v6_gemm_a8_bm16.?, .{ (m_tokens + 15) / 16, n_rt, 1 }, .{ if (rk.is_rdna2) 64 else 128, 1, 1 }, &mm);
                }
            },
        }
    }

    fn allReduceF16(self: *Runner, comptime getVa: fn (*RankState) u64, n_elems: usize) !void {
        const w = self.ranks.len;
        if (w <= 1) return;
        var vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (0..w) |ri| vas[ri] = getVa(&self.ranks[ri]);
        try self.tp_group.?.allReduceF16Async(vas[0..w], vas[0..w], n_elems, self.tp_queues[0..w]);
    }

    fn submitDsaAttention(
        self: *Runner,
        rk: *RankState,
        dsa: types.DsaWeights,
        dsa_idx: u32,
        x_in_va: u64,
        seqs: []const *types.SeqSlot,
        toks_per_seq: []const []const u32,
        m_tokens: u32,
        is_decode: bool,
        is_mtp: bool,
        x_prequantized: bool,
        out_va: u64,
    ) !void {
        const mc = &rk.w.mc;
        const hd = mc.head_dim;
        const idx_hd = mc.dsa_head_dim;
        const idx_nh = mc.dsa_n_heads;

        const quant_x_reuse = (rk.w.quant_mode == .hi2_v6);
        try self.submitMat(rk, dsa.wq, x_in_va, rk.scratch.dsa_q.va, m_tokens, 0, x_prequantized and quant_x_reuse);
        try self.submitMat(rk, dsa.wk, x_in_va, rk.scratch.dsa_k.va, m_tokens, 0, quant_x_reuse or canShareMatQuant(dsa.wq, dsa.wk));
        try self.submitMat(rk, dsa.wv, x_in_va, rk.scratch.dsa_v.va, m_tokens, 0, quant_x_reuse or canShareMatQuant(dsa.wk, dsa.wv));
        try self.submitMat(rk, dsa.idx_wk, x_in_va, rk.scratch.dsa_idx_k.va, m_tokens, 0, quant_x_reuse or canShareMatQuant(dsa.wv, dsa.idx_wk));

        const q_ln = abi.Hix2Mistral5LayerNormArgs{
            .x_va = x_in_va,
            .w_va = dsa.idx_q_norm_w_va,
            .b_va = dsa.idx_q_norm_b_va,
            .out_va = rk.scratch.ffn_h.va,
            .m_tokens = m_tokens,
            .hidden_size = mc.hidden_size,
            .eps = mc.dsa_norm_eps,
            .pad = 0,
        };
        try self.submitKernel(rk, rk.k.layernorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &q_ln);
        try self.submitMat(rk, dsa.idx_wq_b, rk.scratch.ffn_h.va, rk.scratch.dsa_idx_q.va, m_tokens, 0, false);

        const k_ln = abi.Hix2Mistral5LayerNormArgs{
            .x_va = rk.scratch.dsa_idx_k.va,
            .w_va = dsa.idx_k_norm_w_va,
            .b_va = dsa.idx_k_norm_b_va,
            .out_va = rk.scratch.dsa_idx_k.va,
            .m_tokens = m_tokens,
            .hidden_size = idx_hd,
            .eps = mc.dsa_norm_eps,
            .pad = 0,
        };
        try self.submitKernel(rk, rk.k.layernorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &k_ln);
        try self.submitF16Mat(rk, dsa.idx_weights_proj, x_in_va, rk.scratch.dsa_idx_w.va, m_tokens, false);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_hd * idx_nh)));
        const pool_idx: usize = if (is_mtp) rk.w.n_dsa else dsa_idx;
        const kv_k_va = rk.kv_pool_k[pool_idx];
        const kv_v_va = rk.kv_pool_v[pool_idx];
        const kv_ik_va = rk.kv_pool_idx_k[pool_idx];
        const is_hi2 = @import("../../mem/kv_pager.zig").isHi2Kv(self.kv_mode);
        const is_i8 = (self.kv_mode == .int8_per32);
        const kv_mode_u32: u32 = if (is_hi2) @backingInt(self.kv_mode) else if (is_i8) abi.HIX2_M5_KV_MODE_INT8_PER32 else abi.HIX2_M5_KV_MODE_FP16;
        const k_commit = if (is_i8) rk.k.dsa_kv_commit_i8 else rk.k.dsa_kv_commit;
        const k_scores = if (is_hi2) (switch (self.kv_mode) {
            .hi2_8b => rk.k.dsa_idx_scores_rkv_8b,
            .hi2_6b => rk.k.dsa_idx_scores_rkv_6b,
            .hi2_5b => rk.k.dsa_idx_scores_rkv_5b,
            .hi2_4b, .hi4_kv => rk.k.dsa_idx_scores_rkv_4b,
            else => null,
        } orelse return error.MissingMistral5RkvKernel) else if (is_i8) rk.k.dsa_idx_scores_i8 else rk.k.dsa_idx_scores;
        const k_mqa_dec = if (is_hi2) (switch (self.kv_mode) {
            .hi2_8b => rk.k.dsa_mqa_decode_rkv_8b,
            .hi2_6b => rk.k.dsa_mqa_decode_rkv_6b,
            .hi2_5b => rk.k.dsa_mqa_decode_rkv_5b,
            .hi2_4b => rk.k.dsa_mqa_decode_rkv_4b,
            .hi4_kv => rk.k.dsa_mqa_decode_rkv_hi4,
            else => null,
        } orelse return error.MissingMistral5RkvKernel) else if (is_i8) rk.k.dsa_mqa_decode_splitk_i8 else rk.k.dsa_mqa_decode_splitk;
        const k_mqa_pf = if (is_hi2) (switch (self.kv_mode) {
            .hi2_8b => rk.k.dsa_mqa_prefill_rkv_8b,
            .hi2_6b => rk.k.dsa_mqa_prefill_rkv_6b,
            .hi2_5b => rk.k.dsa_mqa_prefill_rkv_5b,
            .hi2_4b => rk.k.dsa_mqa_prefill_rkv_4b,
            .hi4_kv => rk.k.dsa_mqa_prefill_rkv_hi4,
            else => null,
        } orelse return error.MissingMistral5RkvKernel) else if (is_i8) rk.k.dsa_mqa_prefill_i8 else rk.k.dsa_mqa_prefill;
        const ds_opt: ?*const dsa_kvstream.DsaKvStream = if (rk.dsa_kv_stream) |*ds| ds else null;

        const commit_opts: hal.DispatchOpts = if (ds_opt != null) q_sys else pipe_opts;
        const commit_k_va = if (ds_opt) |ds| ds.hostLayerVa(pool_idx) else kv_k_va;
        const commit_v_va = if (ds_opt != null) @as(u64, 0) else kv_v_va;
        const commit_ring_va = if (ds_opt) |ds| ds.ringLayerVa(pool_idx) else @as(u64, 0);
        const commit_res_va = if (ds_opt) |ds| ds.resVa(pool_idx) else @as(u64, 0);

        const mqa_k_va = if (ds_opt) |ds| ds.ringLayerVa(pool_idx) else kv_k_va;
        const mqa_v_va = if (ds_opt != null) @as(u64, 0) else kv_v_va;
        const mqa_host_va = if (ds_opt) |ds| ds.hostLayerVa(pool_idx) else @as(u64, 0);
        const mqa_res_va = commit_res_va;

        var tok_offs: [16]u32 = undefined;
        var tok_cursor: u32 = 0;
        for (seqs, toks_per_seq, 0..) |sl, ts, si| {
            const sm: u32 = @intCast(ts.len);
            const eff_pos = rankLogicalPos(rk, sl);
            if (si < tok_offs.len) tok_offs[si] = tok_cursor;
            const st = &sl.ranks[rk.rank];

            const kvc = abi.Hix2Mistral5DsaKvCommitArgs{
                .k_in_va = rk.scratch.dsa_k.va + @as(u64, tok_cursor) * hd * 2,
                .v_in_va = rk.scratch.dsa_v.va + @as(u64, tok_cursor) * hd * 2,
                .idx_k_in_va = rk.scratch.dsa_idx_k.va + @as(u64, tok_cursor) * idx_hd * 2,
                .k_cache_va = commit_k_va,
                .v_cache_va = commit_v_va,
                .idx_k_cache_va = kv_ik_va,
                .pos_ptr_va = st.pos_gpu_va,
                .block_table_va = st.block_table_va,
                .ring_kv_va = commit_ring_va,
                .res_va = commit_res_va,
                .m_tokens = sm,
                .head_dim = hd,
                .idx_dim = idx_hd,
                .max_seq_len = self.max_seq_len,
                .kv_mode = kv_mode_u32,
                .pos_imm = eff_pos,
            };
            if (is_hi2) {
                const k_com_rkv = rk.k.dsa_kv_commit_rkv orelse return error.MissingMistral5RkvKernel;
                const side_va: u64 = if (rk.dsa_rkv_n_layers > pool_idx and sl.slot_idx * rk.dsa_rkv_n_layers + pool_idx < rk.dsa_rkv_side_slot.len)
                    rk.dsa_rkv_side_slot[sl.slot_idx * rk.dsa_rkv_n_layers + pool_idx]
                else
                    0;
                const kvc_rkv = abi.Hix2Mistral5DsaKvCommitRkvArgs{
                    .base = kvc,
                    .side_slot_va = side_va,
                    .side_sink_rows = if (side_va != 0) types.DSA_RKV_SINK_ROWS else 0,
                    .side_win_cap = if (side_va != 0) types.DSA_RKV_WIN_CAP else 0,
                };
                try self.device.submitKernelEx(rk.q, k_com_rkv, .{ sm, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kvc_rkv), null, commit_opts);
            } else {
                try self.device.submitKernelEx(rk.q, k_commit, .{ sm, (hd + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kvc), null, commit_opts);
            }

            const eff_end = eff_pos + sm;
            const need_sparse = sparse_bypass.dsaUseSparse(eff_end, mc.dsa_topk);
            const topk_va: u64 = if (need_sparse) (rk.scratch.dsa_topk_ids.va + @as(u64, tok_cursor) * mc.dsa_topk * 4) else 0;
            if (need_sparse) {
                const stride = if (is_decode) @min(self.max_seq_len, std.mem.alignForward(u32, eff_end, 4096)) else eff_end;
                var off: u32 = 0;
                while (off < sm) {
                    const bm = @min(DSA_IDX_BATCH, sm - off);
                    const idx_q_start_ptr: u64 = if (is_decode and off == 0) st.pos_gpu_va else 0;
                    const sc_a = abi.Hix2Mistral5DsaIdxScoresArgs{
                        .q_idx_va = rk.scratch.dsa_idx_q.va + @as(u64, tok_cursor + off) * idx_nh * idx_hd * 2,
                        .w_proj_va = rk.scratch.dsa_idx_w.va + @as(u64, tok_cursor + off) * idx_nh * 2,
                        .k_idx_cache_va = kv_ik_va,
                        .scores_out_va = rk.scratch.dsa_idx_scores.va,
                        .q_start_ptr_va = idx_q_start_ptr,
                        .block_table_va = st.block_table_va,
                        .m_tokens = bm,
                        .n_heads = idx_nh,
                        .head_dim = idx_hd,
                        .scores_stride = stride,
                        .scale = idx_scale,
                        .q_start_imm = eff_pos + off,
                        .kv_mode = kv_mode_u32,
                    };
                    const sc_gy: u32 = if (is_hi2) bm else (bm + 31) / 32;
                    try self.submitKernel(rk, k_scores, .{ (stride + 63) / 64, sc_gy, 1 }, .{ 256, 1, 1 }, &sc_a);

                    const tk_a = abi.Hix2Mistral5DsaIdxTopkArgs{
                        .scores_va = rk.scratch.dsa_idx_scores.va,
                        .topk_ids_va = topk_va + @as(u64, off) * mc.dsa_topk * 4,
                        .q_start_ptr_va = idx_q_start_ptr,
                        .m_tokens = bm,
                        .scores_stride = stride,
                        .topk = mc.dsa_topk,
                        .q_start_imm = eff_pos + off,
                    };
                    try self.submitKernel(rk, rk.k.dsa_idx_topk, .{ bm, 1, 1 }, .{ 256, 1, 1 }, &tk_a);
                    off += bm;
                }
            }
            tok_cursor += sm;
        }

        if (ds_opt) |ds| {
            const r_a = abi.Hix2Mistral5DsaKvResolveArgs{
                .items_va = ds.resolveItemsVa(),
                .res_va = ds.resVa(pool_idx),
                .slot_block_va = ds.slotBlockVa(pool_idx),
                .slot_state_va = ds.slotStateVa(pool_idx),
                .ctl_va = ds.ctlVa(pool_idx),
                .miss_block_va = ds.missBlockVa(pool_idx),
                .miss_slot_va = ds.missSlotVa(pool_idx),
                .n_items = @intCast(seqs.len),
                .n_blocks = @intCast(ds.cfg.n_host_blocks),
                .n_slots = @intCast(ds.cfg.n_ring_slots),
                .pad0 = 0,
            };
            try self.submitKernelSys(rk, rk.k.dsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, &r_a);

            const copy_ctas: u32 = @min(@as(u32, @intCast(ds.cfg.n_ring_slots)), 64);
            const c_a = abi.Hix2Mistral5DsaKvCopyMissesArgs{
                .ctl_va = ds.ctlVa(pool_idx),
                .miss_block_va = ds.missBlockVa(pool_idx),
                .miss_slot_va = ds.missSlotVa(pool_idx),
                .host_kv_va = ds.hostLayerVa(pool_idx),
                .ring_kv_va = ds.ringLayerVa(pool_idx),
                .kv_block_bytes = ds.kvBlockHalfBytes(),
                .n_blocks = @intCast(ds.cfg.n_host_blocks),
                .n_slots = @intCast(ds.cfg.n_ring_slots),
                .pad0 = 0,
            };
            try self.submitKernelSys(rk, rk.k.dsa_kv_copy_misses, .{ copy_ctas, 1, 1 }, .{ 256, 1, 1 }, &c_a);
        }

        for (seqs, toks_per_seq, 0..) |sl, ts, si| {
            const st = &sl.ranks[rk.rank];
            const sm: u32 = @intCast(ts.len);
            const eff_pos = rankLogicalPos(rk, sl);
            const seq_tok_off: u32 = tok_offs[si];
            const eff_end = eff_pos + sm;
            const topk_va: u64 = if (eff_end > mc.dsa_topk)
                (rk.scratch.dsa_topk_ids.va + @as(u64, seq_tok_off) * mc.dsa_topk * 4)
            else
                0;
            const seq_q_va = rk.scratch.dsa_q.va + @as(u64, seq_tok_off) * dsa.n_q_local * hd * 2;
            const seq_out_va = rk.scratch.dsa_attn_out.va + @as(u64, seq_tok_off) * dsa.n_q_local * hd * 2;

            if (self.spotlight) |sh| {
                if (!is_mtp and !is_decode) {
                    try sh.onDsa(sh.ctx, rk.q, .{
                        .rank = rk.rank,
                        .dsa_idx = dsa_idx,
                        .pool_idx = pool_idx,
                        .seq_slot_idx = sl.slot_idx,
                        .q_va = seq_q_va,
                        .q_m = sm,
                        .q_pos_start = eff_pos,
                        .n_q_heads = dsa.n_q_local,
                        .k_cache_va = mqa_k_va,
                        .host_kv_va = mqa_host_va,
                        .res_va = mqa_res_va,
                        .res_count = if (ds_opt) |ds| @intCast(ds.cfg.n_host_blocks) else 0,
                        .block_table_va = st.block_table_va,
                        .topk_ids_va = topk_va,
                        .topk = mc.dsa_topk,
                        .dispatch_opts = commit_opts,
                    });
                }
            }

            if (is_decode and sm <= MAX_DECODE_M) {
                const can_4h = !is_hi2 and self.m5_dsa_4head and (sm <= 2) and (hd == 256);
                const splits: u32 = if (is_hi2) (if (sm == 1) @as(u32, 32) else 16) else if (can_4h) (if (sm == 1) @as(u32, 64) else 32) else 16;
                const dec_a = abi.Hix2Mistral5DsaMqaDecodeArgs{
                    .q_va = seq_q_va,
                    .k_cache_va = mqa_k_va,
                    .v_cache_va = mqa_v_va,
                    .topk_ids_va = topk_va,
                    .pos_ptr_va = st.pos_gpu_va,
                    .partial_va = rk.scratch.dsa_partial.va,
                    .lse_va = rk.scratch.dsa_lse.va,
                    .block_table_va = st.block_table_va,
                    .host_kv_va = mqa_host_va,
                    .res_va = mqa_res_va,
                    .m_tokens = sm,
                    .n_q_heads = dsa.n_q_local,
                    .head_dim = hd,
                    .num_splits = splits,
                    .topk = mc.dsa_topk,
                    .scale = attn_scale,
                    .pos_imm = eff_pos,
                    .kv_mode = kv_mode_u32,
                };
                if (is_hi2) {
                    const side_va: u64 = if (rk.dsa_rkv_n_layers > pool_idx and sl.slot_idx * rk.dsa_rkv_n_layers + pool_idx < rk.dsa_rkv_side_slot.len)
                        rk.dsa_rkv_side_slot[sl.slot_idx * rk.dsa_rkv_n_layers + pool_idx]
                    else
                        0;
                    const dec_rkv = abi.Hix2Mistral5DsaMqaDecodeRkvArgs{
                        .base = dec_a,
                        .side_slot_va = side_va,
                        .side_sink_rows = if (side_va != 0) types.DSA_RKV_SINK_ROWS else 0,
                        .side_win_cap = if (side_va != 0) types.DSA_RKV_WIN_CAP else 0,
                    };
                    try self.device.submitKernelEx(rk.q, k_mqa_dec, .{ (dsa.n_q_local + 7) / 8, splits, sm }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_rkv), null, commit_opts);
                } else if (can_4h) {
                    const k_4h = if (is_i8) rk.k.dsa_mqa_decode_4h_i8 else rk.k.dsa_mqa_decode_4h;
                    try self.device.submitKernelEx(rk.q, k_4h, .{ (dsa.n_q_local + 3) / 4, splits, sm }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&dec_a), null, commit_opts);
                } else {
                    try self.device.submitKernelEx(rk.q, k_mqa_dec, .{ dsa.n_q_local, splits, sm }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dec_a), null, commit_opts);
                }
                const red_a = abi.Hix2Mistral5DsaMqaReduceArgs{
                    .partial_va = rk.scratch.dsa_partial.va,
                    .lse_va = rk.scratch.dsa_lse.va,
                    .out_va = seq_out_va,
                    .m_tokens = sm,
                    .n_q_heads = dsa.n_q_local,
                    .head_dim = hd,
                    .num_splits = splits,
                };
                try self.submitKernel(rk, rk.k.dsa_mqa_reduce, .{ dsa.n_q_local, sm, 1 }, .{ 256, 1, 1 }, &red_a);
            } else {
                const pf_a = abi.Hix2Mistral5DsaMqaPrefillArgs{
                    .q_va = seq_q_va,
                    .k_cache_va = mqa_k_va,
                    .v_cache_va = mqa_v_va,
                    .topk_ids_va = topk_va,
                    .out_va = seq_out_va,
                    .block_table_va = st.block_table_va,
                    .host_kv_va = mqa_host_va,
                    .res_va = mqa_res_va,
                    .m_tokens = sm,
                    .q_start_pos = eff_pos,
                    .n_q_heads = dsa.n_q_local,
                    .head_dim = hd,
                    .topk = mc.dsa_topk,
                    .scale = attn_scale,
                    .kv_mode = kv_mode_u32,
                };
                if (is_hi2) {
                    const side_va: u64 = if (rk.dsa_rkv_n_layers > pool_idx and sl.slot_idx * rk.dsa_rkv_n_layers + pool_idx < rk.dsa_rkv_side_slot.len)
                        rk.dsa_rkv_side_slot[sl.slot_idx * rk.dsa_rkv_n_layers + pool_idx]
                    else
                        0;
                    const pf_rkv = abi.Hix2Mistral5DsaMqaPrefillRkvArgs{
                        .base = pf_a,
                        .side_slot_va = side_va,
                        .side_sink_rows = if (side_va != 0) types.DSA_RKV_SINK_ROWS else 0,
                        .side_win_cap = if (side_va != 0) types.DSA_RKV_WIN_CAP else 0,
                    };
                    try self.device.submitKernelEx(rk.q, k_mqa_pf, .{ (dsa.n_q_local + 7) / 8, sm, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pf_rkv), null, commit_opts);
                } else {
                    try self.device.submitKernelEx(rk.q, k_mqa_pf, .{ (dsa.n_q_local + 3) / 4, sm, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_a), null, commit_opts);
                }
            }
            if (rk.kv_o1) |*ko| {
                const slot_mode = ko.effectiveModeForSlot(sl.slot_idx);
                const k_seq_va = rk.scratch.dsa_k.va + @as(u64, seq_tok_off) * hd * 2;
                const v_seq_va = rk.scratch.dsa_v.va + @as(u64, seq_tok_off) * hd * 2;
                if (slot_mode == .shadow_observe) {
                    if (seqs.len == 1 and shouldObserveShadowStep(ko.opts.mode, 1, sm, ko.maxDeltaTokensPerStep())) {
                        try ko.submitDeltaUpdateLayer(rk.q, sl.slot_idx, pool_idx, k_seq_va, v_seq_va, sm, pipe_opts);
                    } else if (seqs.len > 1 and shouldObserveShadowStep(ko.opts.mode, seqs.len, seq_tok_off + sm, ko.opts.max_delta_chunk)) {
                        try ko.submitDeltaUpdateLayerSlice(rk.q, sl.slot_idx, pool_idx, k_seq_va, v_seq_va, sm, seq_tok_off, pipe_opts);
                    }
                } else if (slot_mode == .active_fuse) {
                    const has_tier1 = if (ko.slots[sl.slot_idx].tier0) |*tr| tr.evicted_blocks > 0 else false;
                    if (has_tier1) {
                        try ko.submitQueryFuseRows(
                            rk.q,
                            sl.slot_idx,
                            pool_idx,
                            seq_q_va,
                            seq_out_va,
                            seq_out_va,
                            sm,
                            dsa.n_q_local,
                            pipe_opts,
                        );
                    }
                }
            }
        }
        try self.submitMat(rk, dsa.wo, rk.scratch.dsa_attn_out.va, out_va, m_tokens, dsa.wo_col_off, false);
    }

    fn xInVa(rk: *RankState) u64 {
        return rk.scratch.x_in.va;
    }

    fn streamsVa(rk: *RankState) u64 {
        return rk.scratch.streams.va;
    }

    fn finalHVa(rk: *RankState) u64 {
        return rk.scratch.final_h.va;
    }

    fn submitEmbedGather(
        self: *Runner,
        m_tokens: u32,
        num_streams: u32,
        comptime dstFn: fn (*RankState) u64,
    ) !void {
        const w = self.ranks.len;
        const mc0 = &self.ranks[0].w.mc;
        const H = mc0.hidden_size;
        for (self.ranks) |*rk| {
            const dst_va = dstFn(rk);
            if (rk.w.tok_embeddings_i8) |emb| {
                const ea = abi.Hix2Mistral5WideEmbedI8Args{
                    .tokens_va = rk.scratch.tok_ids.va,
                    .row_i8_va = emb.row_i8_va,
                    .row_scale_va = emb.row_scale_va,
                    .streams_va = dst_va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .num_streams = num_streams,
                    .vocab_start = rk.w.vocab_start,
                    .vocab_count = rk.w.vocab_local,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.wide_embed_init_i8, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ea);
            } else if (rk.w.tok_embeddings) |emb| {
                const ea = abi.Hix2Mistral5WideEmbedArgs{
                    .tokens_va = rk.scratch.tok_ids.va,
                    .emb_va = emb.va,
                    .streams_va = dst_va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .num_streams = num_streams,
                    .vocab_start = rk.w.vocab_start,
                    .vocab_count = rk.w.vocab_local,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.wide_embed_init, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ea);
            } else {
                return error.MissingEmbeddingWeights;
            }
        }
        if (w > 1) {
            try self.allReduceF16(dstFn, @as(usize, m_tokens) * H * num_streams);
        }
    }

    fn submitLmHead(self: *Runner, rk: *RankState, x_va: u64, out_va: u64, m_tokens: u32) !void {
        if (rk.w.vocab_lm_head) |vh| {
            if (!rk.k.vocab_head.loaded) return error.MissingVocabHeadKernel;
            const n_kb: u32 = vh.k_cols >> 7;
            const n_rt_total: u32 = vh.total_padded >> 4;
            const gemm_gx: u32 = (n_rt_total + 3) / 4;
            const gather_gx: u32 = (vh.vocab_local + 255) / 256;
            const q_gx: u32 = (n_kb + 3) / 4;
            const quant_flags: u32 = if (vh.rot_in != 0) abi.HIX2_VOCAB_HEAD_FLAG_ROT_IN else 0;
            var tok_off: u32 = 0;
            while (tok_off < m_tokens) {
                const m_pass: u32 = @min(m_tokens - tok_off, vocab_head.PASS_MAX_M);
                const x_chunk_va = x_va + @as(u64, tok_off) * @as(u64, vh.k_cols) * 2;
                const out_chunk_va = out_va + @as(u64, tok_off) * @as(u64, vh.vocab_local) * 4;
                const q_args = abi.Hix2VocabHeadQuantArgs{
                    .x_in_va = x_chunk_va,
                    .x_hi_va = vh.x_hi.va,
                    .x_lo_va = vh.x_lo.va,
                    .x_scale_va = vh.x_scale.va,
                    .m_tokens = m_pass,
                    .k_cols = vh.k_cols,
                    .x_stride = vh.k_cols,
                    .flags = quant_flags,
                    .col_off = vh.col_off,
                    .col_seed = vh.col_seed,
                };
                try self.submitKernel(rk, rk.k.vocab_head.quant_a16, .{ q_gx, m_pass, 1 }, .{ 128, 1, 1 }, &q_args);
                if (m_pass <= vocab_head.STAGE_MAX_M) {
                    const gemm_k = if (m_pass <= 16) rk.k.vocab_head.nt1_stage else rk.k.vocab_head.nt2_stage;
                    const gm_args = abi.Hix2VocabHeadGemmArgs{
                        .x_hi_va = vh.x_hi.va,
                        .x_lo_va = vh.x_lo.va,
                        .x_scale_va = vh.x_scale.va,
                        .classes_va = vh.classes_desc.va,
                        .row_map_va = vh.row_map.va,
                        .out_va = vh.stage.va,
                        .m_tokens = m_pass,
                        .k_cols = vh.k_cols,
                        .n_classes = vh.n_classes,
                        .total_padded = vh.total_padded,
                        .out_stride = vocab_head.STAGE_MAX_M,
                        .out_f32 = 1,
                        .row_gate_valid = vh.vocab_local,
                        ._pad = 0,
                    };
                    try self.submitKernel(rk, gemm_k, .{ gemm_gx, 1, 1 }, .{ 128, 1, 1 }, &gm_args);
                    const ga_args = abi.Hix2VocabHeadGatherArgs{
                        .stage_va = vh.stage.va,
                        .vrow_to_stage_va = vh.vrow_to_stage.va,
                        .out_va = out_chunk_va,
                        .m_tokens = m_pass,
                        .vocab_valid = vh.vocab_local,
                        .stage_stride = vocab_head.STAGE_MAX_M,
                        .out_stride = vh.vocab_local,
                        .out_f32 = 1,
                        .src_row_major = 0,
                    };
                    try self.submitKernel(rk, rk.k.vocab_head.gather, .{ gather_gx, 1, 1 }, .{ 256, 1, 1 }, &ga_args);
                } else {
                    const gemm_k = if (m_pass <= 48) rk.k.vocab_head.nt3_scatter else rk.k.vocab_head.nt4_scatter;
                    const gm_args = abi.Hix2VocabHeadGemmArgs{
                        .x_hi_va = vh.x_hi.va,
                        .x_lo_va = vh.x_lo.va,
                        .x_scale_va = vh.x_scale.va,
                        .classes_va = vh.classes_desc.va,
                        .row_map_va = vh.row_map.va,
                        .out_va = out_chunk_va,
                        .m_tokens = m_pass,
                        .k_cols = vh.k_cols,
                        .n_classes = vh.n_classes,
                        .total_padded = vh.total_padded,
                        .out_stride = vh.vocab_local,
                        .out_f32 = 1,
                        .row_gate_valid = vh.vocab_local,
                        ._pad = 0,
                    };
                    try self.submitKernel(rk, gemm_k, .{ gemm_gx, 1, 1 }, .{ 128, 1, 1 }, &gm_args);
                }
                tok_off += m_pass;
            }
            return;
        }
        if (rk.w.output_fitq2) |fm| {
            try self.quantizeInputFitq2(rk, x_va, m_tokens, fm.desc.k_cols, fm.desc.rot_in, fm.desc.sign_in_va);
            try self.submitFitq2Mat(rk, fm, out_va, m_tokens, true);
            return;
        }
        if (rk.w.output_local) |om| {
            try self.submitF16Mat(rk, om, x_va, out_va, m_tokens, true);
            return;
        }
        return error.MissingLmHeadWeight;
    }

    fn unpinAndRebalancePagedExperts(self: *Runner) !void {
        for (self.ranks) |*rk| {
            if (rk.w.expert_pager) |*ep| {
                ep.unpinAllLayers();
                try ep.maybeRebalance();
            }
        }
    }

    pub fn shouldPrefetchNextLayer(is_decode: bool, is_single_seq: bool, m_tokens: u32) bool {
        return is_decode and is_single_seq and m_tokens >= 1 and m_tokens <= 1 + types.MAX_MTP_K;
    }

    fn preparePagedLayer(self: *Runner, moe_idx: u32, m_tokens: u32, is_decode: bool, is_single_seq: bool) !bool {
        if (self.ranks[0].w.expert_pager == null) return true;
        if (self.router_sig_armed) {
            try self.device.waitSignal(self.ranks[0].q, &self.router_sigs[0], 65_000_000_000);
            self.router_sig_armed = false;
            if (self.tp_group) |*tp| try tp.checkAbort();
        } else {
            try self.syncAll();
        }
        const mc0 = &self.ranks[0].w.mc;
        const top_k: usize = mc0.num_experts_per_tok;
        const pairs: usize = @as(usize, m_tokens) * top_k;
        try self.device.copyD2H(
            std.mem.sliceAsBytes(self.host_rids[0..pairs]),
            self.ranks[0].arena_scratch.buf,
            self.ranks[0].scratch.moe_ids.offset,
        );
        const uniq_n = expert_pager.dedupU32Into(self.host_rids[0..pairs], self.host_uniq_eids);
        if (moe_idx < self.last_layer_eids_len.len and top_k > 0) {
            const save_n = @min(uniq_n, top_k);
            @memcpy(self.last_layer_eids[moe_idx * top_k ..][0..save_n], self.host_uniq_eids[0..save_n]);
            self.last_layer_eids_len[moe_idx] = @intCast(save_n);
        }
        const slot_budget = self.layerMinVramSlotsAcrossRanks(moe_idx).?;
        if (uniq_n <= slot_budget) {
            const is_scan = (!is_decode) and (m_tokens > 4);
            var handles: [abi.HIX2_TP_MAX_WORLD]expert_pager.PrepareHandle = undefined;
            var started: usize = 0;
            errdefer for (0..started) |ri| self.ranks[ri].w.expert_pager.?.unpinLayer(moe_idx);
            for (self.ranks, 0..) |*rk, ri| {
                var ep = &(rk.w.expert_pager.?);
                if (moe_idx > 0) ep.unpinLayer(moe_idx - 1);
                handles[ri] = try ep.beginPrepareLayerExpertsEx(moe_idx, self.host_uniq_eids[0..uniq_n], is_scan);
                started += 1;
            }
            started = 0;
            for (self.ranks, 0..) |*rk, ri| {
                var ep = &(rk.w.expert_pager.?);
                try ep.finishPrepareLayerExperts(handles[ri], rk.q);
            }
            // Match qwen4: prefetch next layer only on single-sequence decode or MTP verify
            // (`m_tokens == 1..1+MAX_MTP_K`), so multi-sequence batches (`c=4`) do not evict
            // warm slots with stale guesses, and after all ranks have queued their current waits.
            if (shouldPrefetchNextLayer(is_decode, is_single_seq, m_tokens)) {
                for (self.ranks) |*rk| {
                    var ep = &(rk.w.expert_pager.?);
                    if (moe_idx + 1 < rk.w.n_moe and moe_idx + 1 < self.last_layer_eids_len.len) {
                        const next_len = self.last_layer_eids_len[moe_idx + 1];
                        if (next_len > 0 and ep.core.layers[moe_idx + 1].pinned_eids.items.len == 0) {
                            const next_off = (moe_idx + 1) * top_k;
                            try ep.prefetchLayerExperts(moe_idx + 1, self.last_layer_eids[next_off .. next_off + next_len]);
                        }
                    }
                }
            }
            return true;
        }
        for (self.ranks) |*rk| {
            if (moe_idx > 0) rk.w.expert_pager.?.unpinLayer(moe_idx - 1);
        }
        return false;
    }

    fn submitShortcutMoePre(
        self: *Runner,
        block_idx: usize,
        is_mtp: bool,
        shortcut_in_va: []const u64,
        ffn_in_va: []const u64,
        m_tokens: u32,
        shared_out_va: []const u64,
        ffn_prequantized: bool,
        emit_router_sig: bool,
    ) !void {
        const mc0 = &self.ranks[0].w.mc;
        const n_exp = mc0.n_routed_experts;
        const top_k = mc0.num_experts_per_tok;
        // 1) Router FIRST across all ranks. `moe.gate` uses F16 GEMM/GEMV and `sigmoid_topk_route`
        // only touches `moe_gate_logits`/`moe_ids`/`moe_wts`, so `x_i8`/`x_sc` stay valid for `shared_w1`
        // and Rank 0 can signal `router_sigs[0]` immediately while `shared` + `routed_down` execute.
        for (self.ranks, 0..) |*rk, ri| {
            const moe = if (is_mtp) rk.w.mtp.?.moe else rk.w.blocks[block_idx].moe.?;
            try self.submitF16Mat(rk, moe.gate, shortcut_in_va[ri], rk.scratch.moe_gate_logits.va, m_tokens, false);
            const ra = abi.Hix2Mistral5RouterArgs{
                .logits_va = rk.scratch.moe_gate_logits.va,
                .biases_va = moe.router_biases_va,
                .ids_va = rk.scratch.moe_ids.va,
                .weights_va = rk.scratch.moe_wts.va,
                .m_tokens = m_tokens,
                .num_experts = n_exp,
                .top_k = top_k,
                .routed_scale = mc0.routed_scaling_factor,
            };
            try self.submitKernel(rk, rk.k.sigmoid_topk_route, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &ra);
            if (emit_router_sig and ri == 0) {
                try self.device.submitBarrier(rk.q, &.{}, &self.router_sigs[0]);
                self.device.flushQueue(rk.q);
                self.router_sig_armed = true;
            }
        }
        // 2) Shared expert + routed_down overlap behind Rank 0 router & host TP=2 SDMA expert staging.
        for (self.ranks, 0..) |*rk, ri| {
            const moe = if (is_mtp) rk.w.mtp.?.moe else rk.w.blocks[block_idx].moe.?;
            try self.submitMat(rk, moe.shared_w1, ffn_in_va[ri], rk.scratch.ffn_h.va, m_tokens, 0, ffn_prequantized and (moe.shared_w1 == .hi2v6));
            const can_fuse_sh = (moe.shared_w2 == .hi2v6) and
                (moe.shared_inter_local >= 128) and (moe.shared_inter_local <= 3072) and ((moe.shared_inter_local & 127) == 0);
            if (can_fuse_sh) {
                const fq_sh = abi.Hix2FwhtQuantI8Args{
                    .x_va = rk.scratch.ffn_h.va,
                    .inv_col_scale_va = 0,
                    .experts_desc_va = 0,
                    .router_ids_va = 0,
                    .out_i8_va = rk.scratch.x_i8.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .n_rows = m_tokens,
                    .x_src_div = 1,
                    .expert_mod = 0,
                    .k_cols = moe.shared_inter_local,
                    .rot_in = 128,
                    .swiglu_mode = 0,
                    .gate_cap = mc0.squared_relu_clamp_scale,
                    .up_cap = 0.0,
                    .col_off = moe.shared_w2_col_off,
                    .seed = rk.w.hi2_col_seed,
                };
                try self.submitKernel(rk, rk.k.clamped_relu2_fwht, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &fq_sh);
                try self.submitMat(rk, moe.shared_w2, rk.scratch.ffn_h.va, shared_out_va[ri], m_tokens, moe.shared_w2_col_off, true);
            } else if (moe.shared_w2 == .fitq2) {
                const fm2 = moe.shared_w2.fitq2;
                try self.quantizeClampedRelu2Fitq2(rk, rk.scratch.ffn_h.va, m_tokens, fm2.desc.k_cols, fm2.desc.rot_in, fm2.desc.sign_in_va, mc0.squared_relu_clamp_scale);
                try self.submitMat(rk, moe.shared_w2, rk.scratch.ffn_h.va, shared_out_va[ri], m_tokens, moe.shared_w2_col_off, true);
            } else {
                const act_sh = abi.Hix2Mistral5ActArgs{
                    .x_va = rk.scratch.ffn_h.va,
                    .out_va = rk.scratch.ffn_h.va,
                    .n_elems = m_tokens * moe.shared_inter_local,
                    .clamp_scale = mc0.squared_relu_clamp_scale,
                };
                try self.submitKernel(rk, rk.k.clamped_relu2, .{ (act_sh.n_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &act_sh);
                try self.submitMat(rk, moe.shared_w2, rk.scratch.ffn_h.va, shared_out_va[ri], m_tokens, moe.shared_w2_col_off, false);
            }
            try self.submitMat(rk, moe.routed_down, shortcut_in_va[ri], rk.scratch.moe_latent.va, m_tokens, 0, false);
        }
    }

    fn submitShortcutMoeRoutedBatch(
        self: *Runner,
        rk: *RankState,
        experts: types.ExpertBank,
        m_tokens: u32,
        t_start: u32,
        sub_m: u32,
        dual_ar: bool,
        shared_out_va: u64,
    ) !void {
        return self.submitShortcutMoeRoutedBatchEx(rk, experts, m_tokens, t_start, sub_m, dual_ar, shared_out_va, true, 0, 0, 0, 0);
    }

    fn submitFitq2MoeExpertMat(
        self: *Runner,
        rk: *RankState,
        code_mask_in: u32,
        desc0: abi.Hix2FitqDesc,
        descs_va: u64,
        x_i8_va: u64,
        x_sc_va: u64,
        x_sum_va: u64,
        out_va: u64,
        n_rows: u32,
        k_cols: u32,
        sub_m: u32,
        sub_pairs: u32,
        n_exp: u32,
        top_k: u32,
        x_is_pid: u32,
        use_grouped: bool,
        use_bn128: bool,
        tile_bm: u32,
    ) !void {
        if (!rk.k.fitq2.loaded) return error.MissingKernelModule;
        const g_r: u32 = (n_rows + 63) / 64;
        const max_ctas: u32 = @min(sub_pairs, n_exp) + (sub_pairs + tile_bm - 1) / tile_bm;
        const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
        var mask: u32 = if (code_mask_in != 0) code_mask_in else (@as(u32, 1) << @intCast(desc0.code));
        const v4_lo_mask: u32 = if (use_grouped and rk.k.fitq2.has_v4_split) (mask & fitq_loader_common.FITQ2_V4_LO_CODE_MASK) else 0;
        const v4_hi_mask: u32 = if (use_grouped and rk.k.fitq2.has_v4_split) (mask & fitq_loader_common.FITQ2_V4_HI_CODE_MASK) else 0;
        var dispatch_v4_lo = (@popCount(v4_lo_mask) > 1);
        var dispatch_v4_hi = (@popCount(v4_hi_mask) > 1);
        if (dispatch_v4_lo) mask &= ~v4_lo_mask;
        if (dispatch_v4_hi) mask &= ~v4_hi_mask;
        const q_par: hal.DispatchOpts = .{ .barrier = false, .flush_doorbell = false };
        var first_launch = true;
        while (dispatch_v4_lo or dispatch_v4_hi or mask != 0) {
            const launch_opts = if (first_launch) pipe_opts else q_par;
            first_launch = false;
            var use_v4_lo = false;
            var use_v4_hi = false;
            const cid: u32 = if (dispatch_v4_lo) blk_lo: {
                dispatch_v4_lo = false;
                use_v4_lo = true;
                break :blk_lo @intCast(31 - @clz(v4_lo_mask));
            } else if (dispatch_v4_hi) blk_hi: {
                dispatch_v4_hi = false;
                use_v4_hi = true;
                break :blk_hi @intCast(31 - @clz(v4_hi_mask));
            } else blk_c: {
                const c: u32 = @ctz(mask);
                mask &= mask - 1;
                break :blk_c c;
            };
            const fk = if (use_v4_lo)
                rk.k.fitq2.v4_lo
            else if (use_v4_hi)
                rk.k.fitq2.v4_hi
            else if (use_bn128 and !use_grouped)
                rk.k.fitq2.forCodeBm64Bn128(cid)
            else
                rk.k.fitq2.forCode(cid);

            if (use_grouped) {
                const use_sk4 = (n_rows <= 32768 and (n_rows % 64) == 0);
                const bpw_x16 = fitq_loader_common.fitqBpwX16(true, cid);
                const slc_on: u32 = if (spec.l3_infinity_cache_mb == 0)
                    0
                else if (arch_spec.useSlcForMoe(spec, sub_m, n_exp, n_rows, k_cols, bpw_x16))
                    1
                else
                    0;
                const ga = abi.Hix2FitqGemvA8GroupedArgs{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .x_sum_va = x_sum_va,
                    .desc_va = descs_va,
                    .groups_va = rk.scratch.moe_groups.va,
                    .num_uniq_va = rk.scratch.moe_num_uniq.va,
                    .out_va = out_va,
                    .out_stride = n_rows,
                    .out_f32 = 0,
                    .use_slc = slc_on,
                    .x_is_pid = x_is_pid,
                };
                const gk = fk.selectGroupedKernel(true, use_sk4, sub_m);
                try self.device.submitKernelEx(rk.q, gk, .{ g_r, sub_pairs, 1 }, .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 }, 0, std.mem.asBytes(&ga), null, launch_opts);
            } else {
                const is_bm16 = (tile_bm == 16);
                const is_bm64 = (tile_bm == 64);
                const use_code_bn128 = is_bm64 and use_bn128 and fk.has_bm64_bn128;
                const mm = abi.Hix2FitqGemmA8Args{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .x_sum_va = x_sum_va,
                    .sorted_ids_va = rk.scratch.moe_sorted_ids.va,
                    .cta_info_va = rk.scratch.moe_cta_info.va,
                    .num_ctas_va = rk.scratch.moe_n_cta.va,
                    .descs_va = descs_va,
                    .out_va = out_va,
                    .pairs = sub_pairs,
                    .x_src_div = if (x_is_pid == 1) 1 else top_k,
                    .out_stride = n_rows,
                    .expert_mod = n_exp,
                    .out_f32 = 0,
                    .split_k = 0,
                };
                const gk = if (is_bm16)
                    fk.gemm_a8_bm16
                else if (use_code_bn128)
                    fk.gemm_a8_bm64_bn128
                else if (is_bm64)
                    fk.gemm_a8_bm64
                else
                    fk.gemm_a8;
                const gy: u32 = if (is_bm16 or use_code_bn128) (n_rows + 127) / 128 else g_r;
                try self.device.submitKernelEx(rk.q, gk, .{ max_ctas, gy, 1 }, .{ if (is_bm64) @as(u32, 256) else 128, 1, 1 }, 0, std.mem.asBytes(&mm), null, launch_opts);
            }
        }
    }

    fn allFitq2CodesSupportBn128(k: *const fitq_loader_common.Fitq2Kernels, code_mask_in: u32, desc0_code: u32) bool {
        var mask: u32 = if (code_mask_in != 0) code_mask_in else (@as(u32, 1) << @intCast(desc0_code));
        while (mask != 0) {
            const cid: u32 = @ctz(mask);
            mask &= mask - 1;
            if (!k.forCodeBm64Bn128(cid).has_bm64_bn128) return false;
        }
        return true;
    }

    fn submitShortcutMoeRoutedBatchEx(
        self: *Runner,
        rk: *RankState,
        experts: types.ExpertBank,
        m_tokens: u32,
        t_start: u32,
        sub_m: u32,
        dual_ar: bool,
        shared_out_va: u64,
        reduce_after: bool,
        prequant_i8_va: u64,
        prequant_sc_va: u64,
        prequant_sum_va: u64,
        ids_override_va: u64,
    ) !void {
        const mc0 = &self.ranks[0].w.mc;
        const n_exp = mc0.n_routed_experts;
        const top_k = mc0.num_experts_per_tok;
        const l_lat = mc0.moe_latent_dim;
        const H = mc0.hidden_size;
        const sub_pairs = sub_m * top_k;
        const lat_sub_va = rk.scratch.moe_latent.va + @as(u64, t_start) * l_lat * 2;
        const ids_sub_va: u64 = if (ids_override_va != 0) ids_override_va else (rk.scratch.moe_ids.va + @as(u64, t_start) * top_k * 4);
        const wts_sub_va = rk.scratch.moe_wts.va + @as(u64, t_start) * top_k * 4;
        const latent_dst_va: u64 = if (dual_ar)
            (shared_out_va + @as(u64, m_tokens) * H * 2 + @as(u64, t_start) * l_lat * 2)
        else
            lat_sub_va;

        switch (experts) {
            .fitq2 => |eb| {
                const w1_i8_va: u64 = if (prequant_i8_va != 0) prequant_i8_va else rk.scratch.x_i8.va;
                const w1_sc_va: u64 = if (prequant_sc_va != 0) prequant_sc_va else rk.scratch.x_sc.va;
                const w1_sum_va: u64 = if (prequant_sum_va != 0) prequant_sum_va else rk.scratch.x_sum.va;
                if (prequant_i8_va == 0) {
                    try self.quantizeInputFitq2(rk, lat_sub_va, sub_m, l_lat, eb.w1_desc0.rot_in, eb.w1_desc0.sign_in_va);
                }
                const use_grouped = (sub_m <= 8 and sub_pairs <= 128);
                const w1_bn128 = !use_grouped and sub_m >= 64 and eb.w1_rows_local >= 128 and (eb.w1_rows_local & 127) == 0 and
                    allFitq2CodesSupportBn128(&rk.k.fitq2, eb.w1_code_mask, eb.w1_desc0.code);
                const w2_bn128 = !use_grouped and sub_m >= 64 and eb.w2_rows >= 128 and (eb.w2_rows & 127) == 0 and
                    allFitq2CodesSupportBn128(&rk.k.fitq2, eb.w2_code_mask, eb.w2_desc0.code);
                const tile_bm: u32 = if (w1_bn128 or w2_bn128 or sub_m >= 64) 64 else 16;
                if (use_grouped) {
                    const ga = abi.Hix2Qwen4MoeGroupSmallMArgs{
                        .router_ids_va = ids_sub_va,
                        .groups_va = rk.scratch.moe_groups.va,
                        .num_uniq_va = rk.scratch.moe_num_uniq.va,
                        .pairs = sub_pairs,
                        .top_k = top_k,
                        .expert_mod = n_exp,
                        .pad = 2,
                    };
                    try self.submitKernel(rk, rk.k.qwen4_moe_group_small_m.?, .{ 1, 1, 1 }, .{ 64, 1, 1 }, &ga);
                } else {
                    const sa = abi.Hix2MoeSortTilesArgs{
                        .router_ids_va = ids_sub_va,
                        .sorted_ids_va = rk.scratch.moe_sorted_ids.va,
                        .cta_info_va = rk.scratch.moe_cta_info.va,
                        .num_ctas_va = rk.scratch.moe_n_cta.va,
                        .m_tokens = sub_m,
                        .top_k = top_k,
                        .expert_mod = n_exp,
                        .tile_bm = tile_bm,
                    };
                    try self.submitKernel(rk, rk.k.qwen4_moe_sort_tiles_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &sa);
                }

                try self.submitFitq2MoeExpertMat(
                    rk,
                    eb.w1_code_mask,
                    eb.w1_desc0,
                    eb.w1_descs_va,
                    w1_i8_va,
                    w1_sc_va,
                    w1_sum_va,
                    rk.scratch.moe_slot_w1.va,
                    eb.w1_rows_local,
                    eb.w1_cols,
                    sub_m,
                    sub_pairs,
                    n_exp,
                    top_k,
                    0,
                    use_grouped,
                    w1_bn128,
                    tile_bm,
                );
                if (eb.w1_has_out_rot) {
                    const ua1 = abi.Hix2FitqUnrotOutArgs{
                        .y_va = rk.scratch.moe_slot_w1.va,
                        .out_signs_va = 0,
                        .descs_va = eb.w1_descs_va,
                        .eids_va = ids_sub_va,
                        .n_rows = sub_pairs,
                        .n_cols = eb.w1_rows_local,
                        .rot_out = eb.w1_desc0.rot_out,
                        .out_stride = eb.w1_rows_local,
                        .expert_mod = n_exp,
                        .is_f32 = 0,
                    };
                    try self.submitKernel(rk, rk.k.fitq2.unrot_out, .{ (eb.w1_rows_local + 511) / 512, sub_pairs, 1 }, .{ 128, 1, 1 }, &ua1);
                }
                try self.quantizeClampedRelu2Fitq2(rk, rk.scratch.moe_slot_w1.va, sub_pairs, eb.w2_cols_local, eb.w2_desc0.rot_in, eb.w2_desc0.sign_in_va, mc0.squared_relu_clamp_scale);

                try self.submitFitq2MoeExpertMat(
                    rk,
                    eb.w2_code_mask,
                    eb.w2_desc0,
                    eb.w2_descs_va,
                    rk.scratch.x_i8.va,
                    rk.scratch.x_sc.va,
                    rk.scratch.x_sum.va,
                    rk.scratch.moe_slot_w2.va,
                    eb.w2_rows,
                    eb.w2_cols_local,
                    sub_m,
                    sub_pairs,
                    n_exp,
                    top_k,
                    1,
                    use_grouped,
                    w2_bn128,
                    tile_bm,
                );
                if (reduce_after) {
                    if (eb.w2_has_out_rot and eb.w2_out_signs_resident and (l_lat & 127) == 0) {
                        const ur = abi.Hix2FitqMoeUnrotReduceArgs{
                            .y_pairs_va = rk.scratch.moe_slot_w2.va,
                            .descs_va = eb.w2_descs_va,
                            .sorted_ids_va = 0,
                            .eids_va = ids_sub_va,
                            .weights_va = wts_sub_va,
                            .out_va = latent_dst_va,
                            .n_tokens = sub_m,
                            .top_k = top_k,
                            .n_cols = l_lat,
                            .y_stride = l_lat,
                            .out_stride = l_lat,
                            .expert_mod = n_exp,
                            .y_f32 = 0,
                            .out_f32 = 0,
                            .accum = 0,
                        };
                        try self.submitKernel(rk, rk.k.fitq2.moe_unrot_reduce, .{ (l_lat + 511) / 512, sub_m, 1 }, .{ 128, 1, 1 }, &ur);
                    } else {
                        if (eb.w2_has_out_rot) {
                            const ua2 = abi.Hix2FitqUnrotOutArgs{
                                .y_va = rk.scratch.moe_slot_w2.va,
                                .out_signs_va = 0,
                                .descs_va = eb.w2_descs_va,
                                .eids_va = ids_sub_va,
                                .n_rows = sub_pairs,
                                .n_cols = eb.w2_rows,
                                .rot_out = eb.w2_desc0.rot_out,
                                .out_stride = eb.w2_rows,
                                .expert_mod = n_exp,
                                .is_f32 = 0,
                            };
                            try self.submitKernel(rk, rk.k.fitq2.unrot_out, .{ (eb.w2_rows + 511) / 512, sub_pairs, 1 }, .{ 128, 1, 1 }, &ua2);
                        }
                        const red = abi.Hix2Mistral5MoeReduceArgs{
                            .slot_out_va = rk.scratch.moe_slot_w2.va,
                            .weights_va = wts_sub_va,
                            .out_va = latent_dst_va,
                            .m_tokens = sub_m,
                            .top_k = top_k,
                            .dim = l_lat,
                            .mul_weights = 1,
                        };
                        try self.submitKernel(rk, rk.k.moe_weighted_reduce, .{ sub_m, (l_lat + 255) / 256, 1 }, .{ 256, 1, 1 }, &red);
                    }
                }
            },
            .hi2v6 => |eb| {
                const w1_i8_va: u64 = if (prequant_i8_va != 0) prequant_i8_va else rk.scratch.x_i8.va;
                const w1_sc_va: u64 = if (prequant_sc_va != 0) prequant_sc_va else rk.scratch.x_sc.va;
                if (prequant_i8_va == 0) {
                    try self.quantizeInputFwht(rk, lat_sub_va, sub_m, l_lat, 0);
                }
                const moe_plan = planHi2MoeKernelsEx(
                    eb,
                    self.m5_cid18_gemv,
                    rk.is_rdna2,
                    Hi2MoeKernelAvail.fromKernels(&rk.k),
                    sub_m,
                );
                if (sub_m <= 8 and sub_pairs <= 128) {
                    const ga = abi.Hix2Qwen4MoeGroupSmallMArgs{
                        .router_ids_va = ids_sub_va,
                        .groups_va = rk.scratch.moe_groups.va,
                        .num_uniq_va = rk.scratch.moe_num_uniq.va,
                        .pairs = sub_pairs,
                        .top_k = top_k,
                        .expert_mod = n_exp,
                        .pad = 2,
                    };
                    try self.submitKernel(rk, rk.k.qwen4_moe_group_small_m.?, .{ 1, 1, 1 }, .{ 64, 1, 1 }, &ga);

                    const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                    const w1_slc: u32 = hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                        spec,
                        sub_m,
                        arch_spec.useSlcForMoe(spec, sub_m, eb.n_experts, eb.w1_rows_local, eb.w1_cols, arch_spec.hi2V6BpwX16(eb.w1_desc0.n_words)),
                        self.dlc_bypass_mode,
                    );
                    const g1 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = w1_i8_va,
                        .x_sc_va = w1_sc_va,
                        .desc_va = eb.w1_descs_va,
                        .groups_va = rk.scratch.moe_groups.va,
                        .num_uniq_va = rk.scratch.moe_num_uniq.va,
                        .out_va = rk.scratch.moe_slot_w1.va,
                        .out_stride = eb.w1_rows_local,
                        .out_f32 = 0,
                        .use_slc = arch_spec.v5GemvUseSlcFlags((w1_slc & 1) != 0, !self.m5_cid18_gemv, util.env.isKirPrefetchEnabled()) |
                            (w1_slc & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                        .x_is_pid = 0,
                    };
                    try self.submitKernel(rk, selectV6GroupedKernel(&rk.k, moe_plan.w1_fast_cid), .{ (eb.w1_rows_local + 15) / 16, sub_pairs, 1 }, .{ moe_plan.w1_blk, 1, 1 }, &g1);

                    if (eb.w2_cols_local >= 128 and eb.w2_cols_local <= 3072 and (eb.w2_cols_local & 127) == 0) {
                        const fq_m = abi.Hix2FwhtQuantI8Args{
                            .x_va = rk.scratch.moe_slot_w1.va,
                            .inv_col_scale_va = 0,
                            .experts_desc_va = 0,
                            .router_ids_va = ids_sub_va,
                            .out_i8_va = rk.scratch.x_i8.va,
                            .out_sc_va = rk.scratch.x_sc.va,
                            .n_rows = sub_pairs,
                            .x_src_div = 1,
                            .expert_mod = n_exp,
                            .k_cols = eb.w2_cols_local,
                            .rot_in = 128,
                            .swiglu_mode = 0,
                            .gate_cap = mc0.squared_relu_clamp_scale,
                            .up_cap = 0.0,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.hi2_col_seed,
                        };
                        try self.submitKernel(rk, rk.k.clamped_relu2_fwht, .{ sub_pairs, 1, 1 }, .{ 256, 1, 1 }, &fq_m);
                    } else {
                        const act_m = abi.Hix2Mistral5ActArgs{
                            .x_va = rk.scratch.moe_slot_w1.va,
                            .out_va = rk.scratch.moe_slot_w1.va,
                            .n_elems = sub_pairs * eb.w1_rows_local,
                            .clamp_scale = mc0.squared_relu_clamp_scale,
                        };
                        try self.submitKernel(rk, rk.k.clamped_relu2, .{ (act_m.n_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &act_m);
                        try self.quantizeInputFwht(rk, rk.scratch.moe_slot_w1.va, sub_pairs, eb.w2_cols_local, eb.w2_col_off);
                    }

                    const w2_slc: u32 = hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                        spec,
                        sub_m,
                        arch_spec.useSlcForMoe(spec, sub_m, eb.n_experts, eb.w2_rows, eb.w2_cols_local, arch_spec.hi2V6BpwX16(eb.w2_desc0.n_words)),
                        self.dlc_bypass_mode,
                    );
                    const g2 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = rk.scratch.x_i8.va,
                        .x_sc_va = rk.scratch.x_sc.va,
                        .desc_va = eb.w2_descs_va,
                        .groups_va = rk.scratch.moe_groups.va,
                        .num_uniq_va = rk.scratch.moe_num_uniq.va,
                        .out_va = rk.scratch.moe_slot_w2.va,
                        .out_stride = eb.w2_rows,
                        .out_f32 = 0,
                        .use_slc = arch_spec.v5GemvUseSlcFlags((w2_slc & 1) != 0, !self.m5_cid18_gemv, util.env.isKirPrefetchEnabled()) |
                            (w2_slc & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                        .x_is_pid = 1,
                    };
                    try self.submitKernel(rk, selectV6GroupedKernel(&rk.k, moe_plan.w2_fast_cid), .{ (eb.w2_rows + 15) / 16, sub_pairs, 1 }, .{ moe_plan.w2_blk, 1, 1 }, &g2);
                } else {
                    const use_bn128 = moe_plan.use_bn128;
                    const tile_bm: u32 = if (use_bn128 or sub_m >= 768) 64 else 16;
                    const sa = abi.Hix2MoeSortTilesArgs{
                        .router_ids_va = ids_sub_va,
                        .sorted_ids_va = rk.scratch.moe_sorted_ids.va,
                        .cta_info_va = rk.scratch.moe_cta_info.va,
                        .num_ctas_va = rk.scratch.moe_n_cta.va,
                        .m_tokens = sub_m,
                        .top_k = top_k,
                        .expert_mod = n_exp,
                        .tile_bm = tile_bm,
                    };
                    try self.submitKernel(rk, rk.k.qwen4_moe_sort_tiles_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &sa);

                    const max_ctas: u32 = @min(sub_pairs, n_exp) + (sub_pairs + tile_bm - 1) / tile_bm;
                    const mm1 = abi.Hix2V5GemmA8Args{
                        .x_i8_va = w1_i8_va,
                        .x_sc_va = w1_sc_va,
                        .sorted_ids_va = rk.scratch.moe_sorted_ids.va,
                        .cta_info_va = rk.scratch.moe_cta_info.va,
                        .num_ctas_va = rk.scratch.moe_n_cta.va,
                        .descs_va = eb.w1_descs_va,
                        .out_va = rk.scratch.moe_slot_w1.va,
                        .pairs = sub_pairs,
                        .x_src_div = top_k,
                        .out_stride = eb.w1_rows_local,
                        .expert_mod = n_exp,
                        .out_f32 = arch_spec.v5GemmOutF32Flags(false, util.env.isKirPrefetchEnabled()),
                        .split_k = 0,
                    };
                    const gk1 = if (use_bn128)
                        selectV6Bm64Bn128Kernel(&rk.k, moe_plan.w1_bm_cid).?
                    else if (tile_bm == 64)
                        rk.k.v6_gemm_a8_bm64.?
                    else
                        rk.k.v6_gemm_a8_bm16.?;
                    const gk2 = if (use_bn128)
                        selectV6Bm64Bn128Kernel(&rk.k, moe_plan.w2_bm_cid).?
                    else if (tile_bm == 64)
                        rk.k.v6_gemm_a8_bm64.?
                    else
                        rk.k.v6_gemm_a8_bm16.?;
                    const nt: u32 = if (use_bn128) 256 else if (tile_bm == 64 or !rk.is_rdna2) 128 else 64;
                    const g1_grid: [3]u32 = if (use_bn128)
                        .{ (eb.w1_rows_local + 127) / 128, max_ctas, 1 }
                    else
                        .{ max_ctas, (eb.w1_rows_local + 15) / 16, 1 };
                    try self.submitKernel(rk, gk1, g1_grid, .{ nt, 1, 1 }, &mm1);

                    if (eb.w2_cols_local >= 128 and eb.w2_cols_local <= 3072 and (eb.w2_cols_local & 127) == 0) {
                        const fq_m = abi.Hix2FwhtQuantI8Args{
                            .x_va = rk.scratch.moe_slot_w1.va,
                            .inv_col_scale_va = 0,
                            .experts_desc_va = 0,
                            .router_ids_va = ids_sub_va,
                            .out_i8_va = rk.scratch.x_i8.va,
                            .out_sc_va = rk.scratch.x_sc.va,
                            .n_rows = sub_pairs,
                            .x_src_div = 1,
                            .expert_mod = n_exp,
                            .k_cols = eb.w2_cols_local,
                            .rot_in = 128,
                            .swiglu_mode = 0,
                            .gate_cap = mc0.squared_relu_clamp_scale,
                            .up_cap = 0.0,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.hi2_col_seed,
                        };
                        try self.submitKernel(rk, rk.k.clamped_relu2_fwht, .{ sub_pairs, 1, 1 }, .{ 256, 1, 1 }, &fq_m);
                    } else {
                        const act_m = abi.Hix2Mistral5ActArgs{
                            .x_va = rk.scratch.moe_slot_w1.va,
                            .out_va = rk.scratch.moe_slot_w1.va,
                            .n_elems = sub_pairs * eb.w1_rows_local,
                            .clamp_scale = mc0.squared_relu_clamp_scale,
                        };
                        try self.submitKernel(rk, rk.k.clamped_relu2, .{ (act_m.n_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &act_m);
                        try self.quantizeInputFwht(rk, rk.scratch.moe_slot_w1.va, sub_pairs, eb.w2_cols_local, eb.w2_col_off);
                    }

                    const mm2 = abi.Hix2V5GemmA8Args{
                        .x_i8_va = rk.scratch.x_i8.va,
                        .x_sc_va = rk.scratch.x_sc.va,
                        .sorted_ids_va = rk.scratch.moe_sorted_ids.va,
                        .cta_info_va = rk.scratch.moe_cta_info.va,
                        .num_ctas_va = rk.scratch.moe_n_cta.va,
                        .descs_va = eb.w2_descs_va,
                        .out_va = rk.scratch.moe_slot_w2.va,
                        .pairs = sub_pairs,
                        .x_src_div = 1,
                        .out_stride = eb.w2_rows,
                        .expert_mod = n_exp,
                        .out_f32 = arch_spec.v5GemmOutF32Flags(false, util.env.isKirPrefetchEnabled()),
                        .split_k = 0,
                    };
                    const g2_grid: [3]u32 = if (use_bn128)
                        .{ (eb.w2_rows + 127) / 128, max_ctas, 1 }
                    else
                        .{ max_ctas, (eb.w2_rows + 15) / 16, 1 };
                    try self.submitKernel(rk, gk2, g2_grid, .{ nt, 1, 1 }, &mm2);
                }
                if (reduce_after) {
                    const red = abi.Hix2Mistral5MoeReduceArgs{
                        .slot_out_va = rk.scratch.moe_slot_w2.va,
                        .weights_va = wts_sub_va,
                        .out_va = latent_dst_va,
                        .m_tokens = sub_m,
                        .top_k = top_k,
                        .dim = l_lat,
                        .mul_weights = 1,
                    };
                    try self.submitKernel(rk, rk.k.moe_weighted_reduce, .{ sub_m, (l_lat + 255) / 256, 1 }, .{ 256, 1, 1 }, &red);
                }
            },
            .mxfp4 => |eb| {
                const use_gemv = (sub_m <= 8);
                const bm: u32 = if (use_gemv) 4 else 32;
                const sa = abi.Hix2Mistral5MoeSortArgs{
                    .router_ids_va = ids_sub_va,
                    .sorted_ids_va = rk.scratch.moe_sorted_ids.va,
                    .expert_ids_va = rk.scratch.moe_expert_ids.va,
                    .num_tokens_post_padded_va = rk.scratch.moe_n_pad.va,
                    .m_tokens = sub_m,
                    .top_k = top_k,
                    .num_experts = n_exp,
                    .tile_bm = bm,
                };
                try self.submitKernel(rk, rk.k.mxfp_moe_sort_1cta, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &sa);

                const max_blks: u32 = @min(sub_pairs, n_exp) + (sub_pairs + bm - 1) / bm;
                const m1_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                const m1 = abi.Hix2Mxfp4MoeArgs{
                    .a_va = lat_sub_va,
                    .a_scale_va = 0,
                    .b_q_va = eb.w1_q4_va,
                    .b_scale_va = eb.w1_sc_va,
                    .c_va = rk.scratch.moe_slot_w1.va,
                    .sorted_token_ids_va = rk.scratch.moe_sorted_ids.va,
                    .expert_ids_va = rk.scratch.moe_expert_ids.va,
                    .num_tokens_post_padded_va = rk.scratch.moe_n_pad.va,
                    .topk_weights_va = 0,
                    .size_m = sub_m,
                    .size_n = eb.w1_rows_local,
                    .size_k = eb.w1_cols,
                    .top_k = top_k,
                    .expert_weight_stride = eb.w1_q_stride_u32,
                    .expert_scales_stride = eb.w1_sc_stride,
                    .mul_topk_weight = 0,
                    .output_topk = 0,
                    .out_f32 = 0,
                    .use_slc = if (arch_spec.useSlcForMoe(m1_spec, sub_m, eb.n_experts, eb.w1_rows_local, eb.w1_cols, 68)) 1 else 0,
                };
                if (use_gemv) {
                    try self.submitKernel(rk, rk.k.mxfp4_moe_gemv_f16, .{ (eb.w1_rows_local + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, &m1);
                } else {
                    try self.submitKernel(rk, rk.k.mxfp4_moe_gemm_f16, .{ (eb.w1_rows_local + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, &m1);
                }

                const act_m = abi.Hix2Mistral5ActArgs{
                    .x_va = rk.scratch.moe_slot_w1.va,
                    .out_va = rk.scratch.moe_slot_w1.va,
                    .n_elems = sub_pairs * eb.w1_rows_local,
                    .clamp_scale = mc0.squared_relu_clamp_scale,
                };
                try self.submitKernel(rk, rk.k.clamped_relu2, .{ (act_m.n_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &act_m);

                const m2_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                const m2 = abi.Hix2Mxfp4MoeArgs{
                    .a_va = rk.scratch.moe_slot_w1.va,
                    .a_scale_va = 0,
                    .b_q_va = eb.w2_q4_va,
                    .b_scale_va = eb.w2_sc_va,
                    .c_va = rk.scratch.moe_slot_w2.va,
                    .sorted_token_ids_va = rk.scratch.moe_sorted_ids.va,
                    .expert_ids_va = rk.scratch.moe_expert_ids.va,
                    .num_tokens_post_padded_va = rk.scratch.moe_n_pad.va,
                    .topk_weights_va = wts_sub_va,
                    .size_m = sub_pairs,
                    .size_n = eb.w2_rows,
                    .size_k = eb.w2_cols_local,
                    .top_k = 1,
                    .expert_weight_stride = eb.w2_q_stride_u32,
                    .expert_scales_stride = eb.w2_sc_stride,
                    .mul_topk_weight = 1,
                    .output_topk = 0,
                    .out_f32 = 0,
                    .use_slc = if (arch_spec.useSlcForMoe(m2_spec, sub_m, eb.n_experts, eb.w2_rows, eb.w2_cols_local, 68)) 1 else 0,
                };
                if (use_gemv) {
                    try self.submitKernel(rk, rk.k.mxfp4_moe_gemv_f16, .{ (eb.w2_rows + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, &m2);
                } else {
                    try self.submitKernel(rk, rk.k.mxfp4_moe_gemm_f16, .{ (eb.w2_rows + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, &m2);
                }

                if (reduce_after) {
                    const red = abi.Hix2Mistral5MoeReduceArgs{
                        .slot_out_va = rk.scratch.moe_slot_w2.va,
                        .weights_va = wts_sub_va,
                        .out_va = latent_dst_va,
                        .m_tokens = sub_m,
                        .top_k = top_k,
                        .dim = l_lat,
                        .mul_weights = 0,
                    };
                    try self.submitKernel(rk, rk.k.moe_weighted_reduce, .{ sub_m, (l_lat + 255) / 256, 1 }, .{ 256, 1, 1 }, &red);
                }
            },
        }
    }

    fn submitShortcutMoePost(
        self: *Runner,
        block_idx: usize,
        moe_idx: u32,
        is_mtp: bool,
        m_tokens: u32,
        shared_out_va: []const u64,
        routed_out_va: []const u64,
        all_resident: bool,
    ) !void {
        const w = self.ranks.len;
        const mc0 = &self.ranks[0].w.mc;
        const top_k = mc0.num_experts_per_tok;
        const l_lat = mc0.moe_latent_dim;
        const H = mc0.hidden_size;
        const dual_ar = self.m5_moe_dual_ar and (w > 1) and blk_da: {
            const tp_bytes: usize = if (self.tp_group) |tp| tp.max_bytes else 0;
            break :blk_da (@as(usize, m_tokens) * (H + l_lat) * 2 <= tp_bytes);
        };

        if (!is_mtp and self.ranks[0].w.expert_pager != null and !all_resident) {
            // Partition unique active experts into frequency-sorted resident-first waves
            // via shared `expert_pager` so each expert is paged in at most once per chunk.
            const slot_budget = self.layerMinVramSlotsAcrossRanks(moe_idx).?;
            const pairs: usize = @as(usize, m_tokens) * top_k;
            const n_exp = mc0.n_routed_experts;
            const plan = expert_pager.planResidentFirstWaves(
                &(self.ranks[0].w.expert_pager.?),
                moe_idx,
                self.host_rids[0..pairs],
                n_exp,
                1,
                0,
                self.host_uniq_eids,
            );
            const uniq_n = plan.uniq_n;
            // Preserve the full `slot_budget` per wave (never halve capacity, which doubles
            // waves and evicts warm slots across waves/chunks on PCIe-bound MoE layers).
            const n_waves: usize = if (slot_budget > 0) (uniq_n + slot_budget - 1) / slot_budget else 0;
            const use_batched_wave_ids = (n_waves >= 2) and (n_waves <= MAX_BATCHED_MOE_WAVES) and (pairs > 0) and
                (n_waves * pairs <= self.host_all_wave_rids.len);
            var batched_active_n: [MAX_BATCHED_MOE_WAVES]usize = @splat(0);
            if (use_batched_wave_ids) {
                var b_start: usize = 0;
                var b_idx: usize = 0;
                while (b_start < uniq_n) : (b_idx += 1) {
                    const b_end = @min(uniq_n, b_start + slot_budget);
                    batched_active_n[b_idx] = expert_pager.buildWaveRids(
                        self.host_rids[0..pairs],
                        self.host_all_wave_rids[b_idx * pairs ..][0..pairs],
                        self.host_uniq_eids[b_start..b_end],
                        n_exp,
                        1,
                        0,
                    );
                    b_start = b_end;
                }
                const total_bytes = n_waves * pairs * 4;
                for (self.ranks) |*rk| {
                    try self.device.copyH2D(
                        rk.arena_scratch.buf,
                        rk.scratch.moe_wave_ids.offset,
                        std.mem.sliceAsBytes(self.host_all_wave_rids[0 .. n_waves * pairs])[0..total_bytes],
                    );
                }
            }
            // Hoist latent FWHT quantization once into non-aliased `moe_in_i8`/`moe_in_sc`
            // so `w2`'s `clamped_relu2_fwht` writing `x_i8`/`x_sc` never clobbers it across waves.
            for (self.ranks) |*rk| {
                const moe = rk.w.blocks[block_idx].moe.?;
                switch (moe.experts) {
                    .hi2v6 => try self.quantizeInputFwhtInto(rk, rk.scratch.moe_latent.va, rk.scratch.moe_in_i8.va, rk.scratch.moe_in_sc.va, m_tokens, l_lat, 0),
                    .fitq2 => |eb| try self.quantizeInputFitq2Into(rk, rk.scratch.moe_latent.va, rk.scratch.moe_in_i8.va, rk.scratch.moe_in_sc.va, rk.scratch.moe_in_sum.va, m_tokens, l_lat, eb.w1_desc0.rot_in, eb.w1_desc0.sign_in_va),
                    .mxfp4 => {},
                }
            }
            var w_start: usize = 0;
            var raw_wave_idx: usize = 0;
            while (w_start < uniq_n) : (raw_wave_idx += 1) {
                const w_end = @min(uniq_n, w_start + slot_budget);
                const active_n = if (use_batched_wave_ids)
                    batched_active_n[raw_wave_idx]
                else
                    expert_pager.buildWaveRids(
                        self.host_rids[0..pairs],
                        self.host_wave_rids[0..pairs],
                        self.host_uniq_eids[w_start..w_end],
                        n_exp,
                        1,
                        0,
                    );
                if (active_n > 0) {
                    const more_waves = (w_end < uniq_n);
                    var handles: [abi.HIX2_TP_MAX_WORLD]expert_pager.PrepareHandle = undefined;
                    var started: usize = 0;
                    errdefer for (0..started) |ri| self.ranks[ri].w.expert_pager.?.unpinLayer(moe_idx);
                    for (self.ranks, 0..) |*rk, ri| {
                        handles[ri] = try rk.w.expert_pager.?.beginPrepareLayerExpertsEx(moe_idx, self.host_uniq_eids[w_start..w_end], true);
                        started += 1;
                    }
                    started = 0;
                    for (self.ranks, 0..) |*rk, ri| {
                        try rk.w.expert_pager.?.finishPrepareLayerExperts(handles[ri], rk.q);
                        const wave_ids_va: u64 = if (use_batched_wave_ids)
                            (rk.scratch.moe_wave_ids.va + @as(u64, raw_wave_idx * pairs * 4))
                        else blk_u: {
                            try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.moe_ids.offset, std.mem.sliceAsBytes(self.host_wave_rids[0..pairs]));
                            break :blk_u rk.scratch.moe_ids.va;
                        };
                        const moe = rk.w.blocks[block_idx].moe.?;
                        const use_pq = (moe.experts == .hi2v6 or moe.experts == .fitq2);
                        const pq_i8: u64 = if (use_pq) rk.scratch.moe_in_i8.va else 0;
                        const pq_sc: u64 = if (use_pq) rk.scratch.moe_in_sc.va else 0;
                        const pq_sum: u64 = if (moe.experts == .fitq2) rk.scratch.moe_in_sum.va else 0;
                        try self.submitShortcutMoeRoutedBatchEx(rk, moe.experts, m_tokens, 0, m_tokens, dual_ar, shared_out_va[ri], false, pq_i8, pq_sc, pq_sum, wave_ids_va);
                        if (more_waves) {
                            try self.device.submitBarrier(rk.q, &.{}, &self.sigs[ri]);
                            self.device.flushQueue(rk.q);
                        }
                    }
                    if (more_waves) {
                        for (self.ranks, 0..) |*rk, ri| {
                            try self.device.waitSignal(rk.q, &self.sigs[ri], 65_000_000_000);
                        }
                        if (self.tp_group) |*tp| try tp.checkAbort();
                    }
                }
                w_start = w_end;
            }
            for (self.ranks, 0..) |*rk, ri| {
                const moe = rk.w.blocks[block_idx].moe.?;
                const latent_dst_va: u64 = if (dual_ar) (shared_out_va[ri] + @as(u64, m_tokens) * H * 2) else rk.scratch.moe_latent.va;
                const fused_fitq_ur = switch (moe.experts) {
                    .fitq2 => |eb| blk_ur: {
                        if (eb.w2_has_out_rot and eb.w2_out_signs_resident and (l_lat & 127) == 0) {
                            const ur = abi.Hix2FitqMoeUnrotReduceArgs{
                                .y_pairs_va = rk.scratch.moe_slot_w2.va,
                                .descs_va = eb.w2_descs_va,
                                .sorted_ids_va = 0,
                                .eids_va = rk.scratch.moe_ids.va,
                                .weights_va = rk.scratch.moe_wts.va,
                                .out_va = latent_dst_va,
                                .n_tokens = m_tokens,
                                .top_k = top_k,
                                .n_cols = l_lat,
                                .y_stride = l_lat,
                                .out_stride = l_lat,
                                .expert_mod = n_exp,
                                .y_f32 = 0,
                                .out_f32 = 0,
                                .accum = 0,
                            };
                            try self.submitKernel(rk, rk.k.fitq2.moe_unrot_reduce, .{ (l_lat + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ur);
                            break :blk_ur true;
                        }
                        if (eb.w2_has_out_rot) {
                            const ua2 = abi.Hix2FitqUnrotOutArgs{
                                .y_va = rk.scratch.moe_slot_w2.va,
                                .out_signs_va = 0,
                                .descs_va = eb.w2_descs_va,
                                .eids_va = rk.scratch.moe_ids.va,
                                .n_rows = m_tokens * top_k,
                                .n_cols = eb.w2_rows,
                                .rot_out = eb.w2_desc0.rot_out,
                                .out_stride = eb.w2_rows,
                                .expert_mod = n_exp,
                                .is_f32 = 0,
                            };
                            try self.submitKernel(rk, rk.k.fitq2.unrot_out, .{ (eb.w2_rows + 511) / 512, m_tokens * top_k, 1 }, .{ 128, 1, 1 }, &ua2);
                        }
                        break :blk_ur false;
                    },
                    else => false,
                };
                if (!fused_fitq_ur) {
                    const red = abi.Hix2Mistral5MoeReduceArgs{
                        .slot_out_va = rk.scratch.moe_slot_w2.va,
                        .weights_va = rk.scratch.moe_wts.va,
                        .out_va = latent_dst_va,
                        .m_tokens = m_tokens,
                        .top_k = top_k,
                        .dim = l_lat,
                        .mul_weights = if (moe.experts == .hi2v6 or moe.experts == .fitq2) @as(u32, 1) else 0,
                    };
                    try self.submitKernel(rk, rk.k.moe_weighted_reduce, .{ m_tokens, (l_lat + 255) / 256, 1 }, .{ 256, 1, 1 }, &red);
                }
            }
        } else {
            for (self.ranks, 0..) |*rk, ri| {
                const moe = if (is_mtp) rk.w.mtp.?.moe else rk.w.blocks[block_idx].moe.?;
                try self.submitShortcutMoeRoutedBatch(rk, moe.experts, m_tokens, 0, m_tokens, dual_ar, shared_out_va[ri]);
            }
        }

        // AllReduce latent [M, 768] + AllReduce shared_out [M, 3072], then norm + routed_up
        if (w > 1) {
            var sh_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            for (0..w) |ri| sh_vas[ri] = shared_out_va[ri];
            if (dual_ar) {
                try self.tp_group.?.allReduceF16Async(sh_vas[0..w], sh_vas[0..w], @as(usize, m_tokens) * (H + l_lat), self.tp_queues[0..w]);
            } else {
                try self.allReduceF16(struct {
                    fn f(rk: *RankState) u64 {
                        return rk.scratch.moe_latent.va;
                    }
                }.f, @as(usize, m_tokens) * l_lat);
                try self.tp_group.?.allReduceF16Async(sh_vas[0..w], sh_vas[0..w], @as(usize, m_tokens) * H, self.tp_queues[0..w]);
            }
        }

        for (self.ranks, 0..) |*rk, ri| {
            const moe = if (is_mtp) rk.w.mtp.?.moe else rk.w.blocks[block_idx].moe.?;
            const latent_src_va: u64 = if (dual_ar) (shared_out_va[ri] + @as(u64, m_tokens) * H * 2) else rk.scratch.moe_latent.va;
            const rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = latent_src_va,
                .add0_va = 0,
                .add1_va = 0,
                .norm_w_va = moe.routed_norm_va,
                .out_res_va = 0,
                .out_norm_va = rk.scratch.moe_latent.va,
                .m_tokens = m_tokens,
                .hidden_size = l_lat,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &rn);
            try self.submitMat(rk, moe.routed_up, rk.scratch.moe_latent.va, routed_out_va[ri], m_tokens, 0, false);
        }
    }

    fn submitShortcutMoe(
        self: *Runner,
        block_idx: usize,
        is_mtp: bool,
        shortcut_in_va: []const u64,
        ffn_in_va: []const u64,
        m_tokens: u32,
        shared_out_va: []const u64,
        routed_out_va: []const u64,
        ffn_prequantized: bool,
    ) !void {
        try self.submitShortcutMoePre(block_idx, is_mtp, shortcut_in_va, ffn_in_va, m_tokens, shared_out_va, ffn_prequantized, false);
        try self.submitShortcutMoePost(block_idx, 0, is_mtp, m_tokens, shared_out_va, routed_out_va, true);
    }

    pub fn forwardTokens(
        self: *Runner,
        seqs: []const *types.SeqSlot,
        toks_per_seq: []const []const u32,
        is_decode: bool,
        want_logits: bool,
        capture_sink: ?*aql_graph.GraphCaptureSink,
    ) !void {
        return self.forwardTokensEx(seqs, toks_per_seq, is_decode, want_logits, capture_sink, null);
    }

    pub fn forwardTokensEx(
        self: *Runner,
        seqs: []const *types.SeqSlot,
        toks_per_seq: []const []const u32,
        is_decode: bool,
        want_logits: bool,
        capture_sink: ?*aql_graph.GraphCaptureSink,
        vis_inject: ?VisionEmbedInject,
    ) !void {
        const w = self.ranks.len;
        const mc0 = &self.ranks[0].w.mc;
        const H = mc0.hidden_size;
        const S = mc0.wide_residual_streams;

        var m_tokens: u32 = 0;
        for (toks_per_seq) |ts| m_tokens += @intCast(ts.len);
        if (m_tokens == 0 or m_tokens > self.max_m) return error.InvalidBatchSize;

        var flat_toks: [2048]u32 = undefined;
        var flat_heap: ?[]u32 = null;
        defer if (flat_heap) |fh| self.allocator.free(fh);
        const flat_slice = if (m_tokens <= flat_toks.len) flat_toks[0..m_tokens] else blk_ft: {
            flat_heap = try self.allocator.alloc(u32, m_tokens);
            break :blk_ft flat_heap.?;
        };
        var cursor: usize = 0;
        for (toks_per_seq) |ts| {
            @memcpy(flat_slice[cursor..][0..ts.len], ts);
            cursor += ts.len;
        }

        const kvo1_tier0_on = self.isKvO1Tier0Active();
        // Ensure paged blocks are allocated & uploaded before graph capture/replay
        for (seqs, toks_per_seq) |sl, ts| {
            const eff_pos = rankLogicalPos(&self.ranks[0], sl);
            try self.ensureSeqBlocks(sl, eff_pos + @as(u32, @intCast(ts.len)));
        }

        // Upload tokens, optional vision overrides, pos_gpu, and streaming resolve items before graph capture/replay
        if (vis_inject) |vi| {
            if (vi.vis_positions.len > m_tokens or vi.vis_emb_f16.len != vi.vis_positions.len * H) {
                return error.InvalidVisionEmbedLen;
            }
        }
        for (self.ranks) |*rk| {
            try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.tok_ids.offset, std.mem.sliceAsBytes(flat_slice));
            if (vis_inject) |vi| {
                if (vi.vis_positions.len > 0) {
                    try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.vis_emb.offset, std.mem.sliceAsBytes(vi.vis_emb_f16));
                    try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.vis_pos.offset, std.mem.sliceAsBytes(vi.vis_positions));
                }
            }
            for (seqs) |sl| {
                const st = &sl.ranks[rk.rank];
                const eff_pos = rankLogicalPos(rk, sl);
                try self.device.copyH2D(rk.arena_kv.buf, st.pos_gpu_va - rk.arena_kv.buf.va, std.mem.asBytes(&eff_pos));
            }
            try writeResolveItemsForRank(rk, seqs, toks_per_seq, is_decode);
        }

        var active_graph_ent: ?*GraphEntry = null;
        errdefer if (active_graph_ent != null) self.abortActiveGraphCapture();
        const steer_active = (self.steer != null);
        var steer_ctxs: [types.MAX_TP_WORLD]glp_runtime.GlpStepCtx = @splat(.{});
        if (self.steer) |*st| {
            if (m_tokens > st.host_tok_alphas.len) {
                st.host_tok_alphas = try st.allocator.realloc(st.host_tok_alphas, m_tokens);
            }
            var tc: usize = 0;
            for (seqs, toks_per_seq) |sl, ts| {
                const a_i = sl.steer_alpha orelse st.default_alpha;
                @memset(st.host_tok_alphas[tc .. tc + ts.len], a_i);
                tc += ts.len;
            }
            try st.prepareStepSlices(st.host_tok_alphas[0..m_tokens], null, &steer_ctxs);
        }

        var any_speculative = false;
        var max_seq_m: u32 = 0;
        for (toks_per_seq) |ts| {
            const sm_u: u32 = @intCast(ts.len);
            if (sm_u > 1) any_speculative = true;
            max_seq_m = @max(max_seq_m, sm_u);
        }
        const use_banked_gdp = is_decode and any_speculative;
        const is_pp_partial = (self.pp_stage != null and self.pp_stage.?.pp_world > 1);
        const pp_stage: pp_plan.StageSlice = self.pp_stage orelse pp_plan.StageSlice.fullModel(@intCast(self.ranks[0].w.blocks.len));
        const pp_seq_cur: u32 = if (self.pp_seq == 0) 1 else self.pp_seq;
        const streams_bytes: u32 = @intCast(@as(usize, m_tokens) * @as(usize, S) * @as(usize, H) * 2);
        if (is_pp_partial) {
            if (!pp_stage.has_embed) {
                for (0..w) |r| {
                    if (self.pp_in[r] == null) return error.InvalidTpWorld;
                }
            }
            if (!pp_stage.has_head) {
                for (0..w) |r| {
                    if (self.pp_out[r] == null) return error.InvalidTpWorld;
                }
            }
        }
        defer if (is_pp_partial) {
            self.pp_seq = if (pp_seq_cur == std.math.maxInt(u32)) 1 else pp_seq_cur + 1;
        };

        const eff_capture_sink: ?*aql_graph.GraphCaptureSink = if (kvo1_tier0_on or is_pp_partial) null else capture_sink;
        const use_split_graph = (eff_capture_sink != null and is_decode and seqs.len >= 1 and self.ranks[0].w.expert_pager != null);
        const opt_steer: ?[]const glp_runtime.GlpStepCtx = if (steer_active) steer_ctxs[0..w] else null;
        var base_gkey: ?GraphKey = null;
        var seg_replayed: bool = false;
        var kvo1_shadow_replayed: bool = false;
        if (eff_capture_sink != null and is_decode and seqs.len >= 1) {
            var max_pos: u32 = 0;
            for (seqs, toks_per_seq) |sl, ts| {
                max_pos = @max(max_pos, sl.pos + @as(u32, @intCast(ts.len)));
            }
            const sparse_flag: u8 = if (max_pos > mc0.dsa_topk) 1 else 0;
            const idx_bucket: u32 = if (sparse_flag != 0) @min(self.max_seq_len, std.mem.alignForward(u32, max_pos, 4096)) else 0;
            const sbk = computeSeqAndBankKey(seqs, toks_per_seq, mc0.dsa_topk, self.max_seq_len);
            base_gkey = GraphKey{
                .seq_key = sbk.seq_key,
                .n_seqs = @intCast(seqs.len),
                .m_tokens = m_tokens,
                .sparse_idx = sparse_flag,
                .bank_key = sbk.bank_key,
                .banked_gdp = if (use_banked_gdp) 1 else 0,
                .num_splits = if (self.m5_dsa_4head) MAX_DSA_SPLITS else 16,
                .idx_bucket = idx_bucket,
                .steer_enabled = steer_active,
                .kind = 0,
                .accept_mask = 0,
                .seg_idx = 0,
            };
            active_graph_ent = try self.prepareGraphOrReplay(
                base_gkey.?,
                if (use_split_graph) KA_BYTES_SPLIT else KA_BYTES_MAIN,
                eff_capture_sink.?,
                opt_steer,
                &seg_replayed,
            );
            kvo1_shadow_replayed = seg_replayed;
            if (seg_replayed and !use_split_graph) {
                if (self.ranks[0].kv_o1) |*ko0| {
                    if (ko0.opts.mode == .shadow_observe) {
                        try self.finishKvO1ShadowStep(seqs, toks_per_seq, want_logits, true);
                    }
                }
                return;
            }
        }

        // 1) Initialize wide residual streams from (optionally vocab-sharded) tok_embeddings,
        //    or receive incoming activations over StageChannel for non-embed PP stages.
        if (!seg_replayed) {
            if (is_pp_partial and !pp_stage.has_embed) {
                const pp_wait_opts = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
                for (self.ranks, 0..) |*rk, r| {
                    const ch_in = self.pp_in[r].?;
                    try ch_in.submitWaitRecvOn(self.device, rk.q, pp_seq_cur, rk.scratch.streams.va, streams_bytes, pp_wait_opts);
                }
            } else {
                if (w > 1) {
                    try self.submitEmbedGather(m_tokens, 1, xInVa);
                    for (self.ranks) |*rk| {
                        const eb = abi.Hix2Mistral5WideEmbedArgs{
                            .tokens_va = 0,
                            .emb_va = rk.scratch.x_in.va,
                            .streams_va = rk.scratch.streams.va,
                            .m_tokens = m_tokens,
                            .hidden_size = H,
                            .num_streams = S,
                            .vocab_start = 0,
                            .vocab_count = 0,
                            .pad = 0,
                        };
                        try self.submitKernel(rk, rk.k.wide_embed_init, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &eb);
                    }
                } else {
                    try self.submitEmbedGather(m_tokens, S, streamsVa);
                }
                if (vis_inject) |vi| {
                    if (vi.vis_positions.len > 0) {
                        const n_vis: u32 = @intCast(vi.vis_positions.len);
                        for (self.ranks) |*rk| {
                            const ia = abi.Hix2Mistral5EmbedInjectArgs{
                                .vis_emb_va = rk.scratch.vis_emb.va,
                                .vis_pos_va = rk.scratch.vis_pos.va,
                                .streams_va = rk.scratch.streams.va,
                                .n_vis = n_vis,
                                .m_tokens = m_tokens,
                                .hidden_size = H,
                                .num_streams = S,
                            };
                            try self.submitKernel(rk, rk.k.embed_inject, .{ n_vis, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ia);
                        }
                    }
                }
            }
        }

        var x_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sc_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sh_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var rt_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (0..w) |ri| {
            x_in_vas[ri] = self.ranks[ri].scratch.x_in.va;
            sc_in_vas[ri] = self.ranks[ri].scratch.shortcut_in.va;
            sh_out_vas[ri] = self.ranks[ri].scratch.moe_shared_out.va;
            rt_out_vas[ri] = self.ranks[ri].scratch.moe_routed_out.va;
        }

        // 2) Execute all populated hybrid blocks
        for (self.ranks[0].w.blocks, 0..) |_, bi| {
            const blk0 = self.ranks[0].w.blocks[bi];

            // Shortcut MoE pre-read MUST execute before attention/GDP mixer mutates streams!
            if (!seg_replayed) {
                if (blk0.moe) |moe0| {
                    for (self.ranks) |*rk| {
                        const b_rk = &rk.w.blocks[bi];
                        const wr_sc = abi.Hix2Mistral5WideReadNormArgs{
                            .streams_va = rk.scratch.streams.va,
                            .read_logit_va = b_rk.moe.?.shortcut_read_va,
                            .norm_w_va = b_rk.moe.?.shortcut_norm_va,
                            .out_va = rk.scratch.shortcut_in.va,
                            .m_tokens = m_tokens,
                            .hidden_size = H,
                            .num_streams = S,
                            .eps = mc0.rms_norm_eps,
                        };
                        try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wr_sc);
                    }
                    _ = moe0;
                }

                switch (blk0.attn_kind) {
                    .gdp => {
                        for (self.ranks) |*rk| {
                            const g = rk.w.blocks[bi].gdp.?;
                            const fuse_gdp_wr = self.m5_fused_wr_fwht and (g.wq == .hi2v6) and
                                (H >= 512) and (H >= 128) and (H <= 3072) and ((H & 127) == 0);
                            if (fuse_gdp_wr) {
                                const wrf = abi.Hix2Mistral5WideReadNormFwhtArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .read_logit_va = g.conn_read_va,
                                    .norm_w_va = g.attn_norm_va,
                                    .out_f16_va = rk.scratch.x_in.va,
                                    .out_i8_va = rk.scratch.x_i8.va,
                                    .out_sc_va = rk.scratch.x_sc.va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .col_off = 0,
                                    .seed = rk.w.hi2_col_seed,
                                    .eps = mc0.rms_norm_eps,
                                };
                                try self.submitKernel(rk, rk.k.wide_read_rmsnorm_fwht, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wrf);
                            } else {
                                const wr = abi.Hix2Mistral5WideReadNormArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .read_logit_va = g.conn_read_va,
                                    .norm_w_va = g.attn_norm_va,
                                    .out_va = rk.scratch.x_in.va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .eps = mc0.rms_norm_eps,
                                };
                                try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wr);
                            }

                            try self.submitMat(rk, g.wq, rk.scratch.x_in.va, rk.scratch.gdp_q.va, m_tokens, 0, fuse_gdp_wr);
                            const q_reused = (rk.w.quant_mode == .hi2_v6);
                            try self.submitMat(rk, g.wk, rk.scratch.x_in.va, rk.scratch.gdp_k.va, m_tokens, 0, q_reused or canShareMatQuant(g.wq, g.wk));
                            try self.submitMat(rk, g.wv, rk.scratch.x_in.va, rk.scratch.gdp_v.va, m_tokens, 0, q_reused or canShareMatQuant(g.wk, g.wv));
                            try self.submitMat(rk, g.wo_gate, rk.scratch.x_in.va, rk.scratch.gdp_z.va, m_tokens, 0, q_reused or canShareMatQuant(g.wv, g.wo_gate));
                            try self.submitF16Mat(rk, g.w_decay, rk.scratch.x_in.va, rk.scratch.gdp_a.va, m_tokens, false);
                            try self.submitF16Mat(rk, g.w_beta, rk.scratch.x_in.va, rk.scratch.gdp_b.va, m_tokens, false);

                            const q_ch = g.n_heads_local * 128;
                            const k_ch = g.n_heads_local * 3 * 128;
                            const v_ch = g.n_heads_local * 3 * 64;

                            const n_banks: u32 = @max(@as(u32, 1), @min(seqs[0].ranks[rk.rank].n_gdp_banks, @as(u32, @intCast(types.MAX_GDP_BANKS))));
                            const can_split_gdp = is_decode and self.m5_gdp_split and (seqs.len >= 1) and (seqs.len <= 8) and
                                ((!use_banked_gdp) or (m_tokens <= MAX_DECODE_M and max_seq_m <= n_banks and max_seq_m <= 4));
                            if (can_split_gdp) {
                                const gi = blk0.gdp_idx;
                                var tok_off: u32 = 0;
                                {
                                    var cb = abi.Hix2Mistral5GdpConvBatchArgs{
                                        .q_io_va = rk.scratch.gdp_q.va,
                                        .k_io_va = rk.scratch.gdp_k.va,
                                        .v_io_va = rk.scratch.gdp_v.va,
                                        .q_w_va = g.q_conv1d_va,
                                        .k_w_va = g.k_conv1d_va,
                                        .v_w_va = g.v_conv1d_va,
                                        .q_state_vas = @splat(0),
                                        .k_state_vas = @splat(0),
                                        .v_state_vas = @splat(0),
                                        .q_state1_vas = @splat(0),
                                        .k_state1_vas = @splat(0),
                                        .v_state1_vas = @splat(0),
                                        .q_state2_vas = @splat(0),
                                        .k_state2_vas = @splat(0),
                                        .v_state2_vas = @splat(0),
                                        .q_state3_vas = @splat(0),
                                        .k_state3_vas = @splat(0),
                                        .v_state3_vas = @splat(0),
                                        .tok_offs = @splat(0),
                                        .seq_ms = @splat(0),
                                        .n_seqs = @intCast(seqs.len),
                                        .q_channels = q_ch,
                                        .k_channels = k_ch,
                                        .v_channels = v_ch,
                                        .update_state = 1,
                                        .banked_mode = if (use_banked_gdp) 1 else 0,
                                    };
                                    for (seqs, toks_per_seq, 0..) |sl, ts, si| {
                                        const st = &sl.ranks[rk.rank];
                                        const sm: u32 = @intCast(ts.len);
                                        const bk = sl.active_bank;
                                        cb.q_state_vas[si] = st.gdp_conv_q_banks[gi][bk];
                                        cb.k_state_vas[si] = st.gdp_conv_k_banks[gi][bk];
                                        cb.v_state_vas[si] = st.gdp_conv_v_banks[gi][bk];
                                        if (use_banked_gdp) {
                                            const bk1 = (bk + 1) % n_banks;
                                            const bk2 = (bk + 2) % n_banks;
                                            const bk3 = (bk + 3) % n_banks;
                                            cb.q_state1_vas[si] = st.gdp_conv_q_banks[gi][bk1];
                                            cb.k_state1_vas[si] = st.gdp_conv_k_banks[gi][bk1];
                                            cb.v_state1_vas[si] = st.gdp_conv_v_banks[gi][bk1];
                                            cb.q_state2_vas[si] = st.gdp_conv_q_banks[gi][bk2];
                                            cb.k_state2_vas[si] = st.gdp_conv_k_banks[gi][bk2];
                                            cb.v_state2_vas[si] = st.gdp_conv_v_banks[gi][bk2];
                                            cb.q_state3_vas[si] = st.gdp_conv_q_banks[gi][bk3];
                                            cb.k_state3_vas[si] = st.gdp_conv_k_banks[gi][bk3];
                                            cb.v_state3_vas[si] = st.gdp_conv_v_banks[gi][bk3];
                                        }
                                        cb.tok_offs[si] = tok_off;
                                        cb.seq_ms[si] = sm;
                                        tok_off += sm;
                                    }
                                    const max_ch: u32 = @max(q_ch, @max(k_ch, v_ch));
                                    try self.submitKernel(rk, rk.k.gdp_conv4_silu_batch, .{ (max_ch + 255) / 256, 3, @intCast(seqs.len) }, .{ 256, 1, 1 }, &cb);
                                }

                                const y_raw_va = rk.scratch.gdp_work.va;
                                var sb = abi.Hix2Mistral5GdpStepSplitArgs{
                                    .q_va = rk.scratch.gdp_q.va,
                                    .k_va = rk.scratch.gdp_k.va,
                                    .v_va = rk.scratch.gdp_v.va,
                                    .a_va = rk.scratch.gdp_a.va,
                                    .b_va = rk.scratch.gdp_b.va,
                                    .a_log_va = g.a_log_va,
                                    .dt_bias_va = g.dt_bias_va,
                                    .state_src_vas = @splat(0),
                                    .state_dst_vas = @splat(0),
                                    .y_raw_va = y_raw_va,
                                    .tok_offs = @splat(0),
                                    .seq_ms = @splat(0),
                                    .n_seqs = @intCast(seqs.len),
                                    .num_heads = g.n_heads_local,
                                    .update_state = 1,
                                    .banked_mode = if (!use_banked_gdp) 0 else if (seqs.len == 1) 1 else 2,
                                    .l2_eps = mc0.dsa_norm_eps,
                                    .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(mc0.gdp_qk_head_dim))),
                                };
                                tok_off = 0;
                                for (seqs, toks_per_seq, 0..) |sl, ts, si| {
                                    const st = &sl.ranks[rk.rank];
                                    const sm: u32 = @intCast(ts.len);
                                    const bk = sl.active_bank;
                                    sb.state_src_vas[si] = st.gdp_state_banks[gi][bk];
                                    sb.tok_offs[si] = tok_off;
                                    sb.seq_ms[si] = sm;
                                    if (!use_banked_gdp) {
                                        sb.state_dst_vas[si * 2] = st.gdp_state_banks[gi][bk];
                                    } else {
                                        for (0..sm) |ti| {
                                            sb.state_dst_vas[tok_off + ti] = st.gdp_state_banks[gi][(bk + @as(u32, @intCast(ti))) % n_banks];
                                        }
                                    }
                                    tok_off += sm;
                                }
                                try self.submitKernel(rk, rk.k.gdp_step_split, .{ g.n_heads_local, 16, @intCast(seqs.len) }, .{ 128, 1, 1 }, &sb);
                                const gng_a = abi.Hix2Mistral5GdpNormGateArgs{
                                    .y_raw_va = y_raw_va,
                                    .z_va = rk.scratch.gdp_z.va,
                                    .norm_w_va = g.o_norm_va,
                                    .out_va = rk.scratch.gdp_out.va,
                                    .m_tokens = m_tokens,
                                    .num_heads = g.n_heads_local,
                                    .norm_eps = mc0.rms_norm_eps,
                                    .pad = 0,
                                };
                                try self.submitKernel(rk, rk.k.gdp_norm_gate, .{ (m_tokens + 3) / 4, g.n_heads_local, 1 }, .{ 128, 1, 1 }, &gng_a);
                            } else {
                                // Fallback per-slot GDP conv & recurrence (prefill or HIX2_M5_GDP_SPLIT=0)
                                var tok_off: u32 = 0;
                                for (seqs, toks_per_seq) |sl, ts| {
                                    const st = &sl.ranks[rk.rank];
                                    const sm: u32 = @intCast(ts.len);
                                    const gi = blk0.gdp_idx;
                                    const bk = sl.active_bank;
                                    const use_banked_legacy = (is_decode and sm > 1);

                                    if (use_banked_legacy) {
                                        var cq_b = abi.Hix2Mistral5GdpConvBankedArgs{
                                            .qkv_io_va = rk.scratch.gdp_q.va + @as(u64, tok_off) * q_ch * 2,
                                            .conv_w_va = g.q_conv1d_va,
                                            .conv_state_bank_vas = @splat(0),
                                            .m_tokens = sm,
                                            .channels = q_ch,
                                            .base_bank = bk,
                                            .num_banks = n_banks,
                                        };
                                        var ck_b = abi.Hix2Mistral5GdpConvBankedArgs{
                                            .qkv_io_va = rk.scratch.gdp_k.va + @as(u64, tok_off) * k_ch * 2,
                                            .conv_w_va = g.k_conv1d_va,
                                            .conv_state_bank_vas = @splat(0),
                                            .m_tokens = sm,
                                            .channels = k_ch,
                                            .base_bank = bk,
                                            .num_banks = n_banks,
                                        };
                                        var cv_b = abi.Hix2Mistral5GdpConvBankedArgs{
                                            .qkv_io_va = rk.scratch.gdp_v.va + @as(u64, tok_off) * v_ch * 2,
                                            .conv_w_va = g.v_conv1d_va,
                                            .conv_state_bank_vas = @splat(0),
                                            .m_tokens = sm,
                                            .channels = v_ch,
                                            .base_bank = bk,
                                            .num_banks = n_banks,
                                        };
                                        var gs_b = abi.Hix2Mistral5GdpStepBankedArgs{
                                            .q_va = rk.scratch.gdp_q.va + @as(u64, tok_off) * q_ch * 2,
                                            .k_va = rk.scratch.gdp_k.va + @as(u64, tok_off) * k_ch * 2,
                                            .v_va = rk.scratch.gdp_v.va + @as(u64, tok_off) * v_ch * 2,
                                            .a_va = rk.scratch.gdp_a.va + @as(u64, tok_off) * g.n_heads_local * 2,
                                            .b_va = rk.scratch.gdp_b.va + @as(u64, tok_off) * g.n_heads_local * 3 * 2,
                                            .a_log_va = g.a_log_va,
                                            .dt_bias_va = g.dt_bias_va,
                                            .z_va = rk.scratch.gdp_z.va + @as(u64, tok_off) * g.n_heads_local * 64 * 2,
                                            .norm_w_va = g.o_norm_va,
                                            .state_bank_vas = @splat(0),
                                            .out_va = rk.scratch.gdp_out.va + @as(u64, tok_off) * g.n_heads_local * 64 * 2,
                                            .m_tokens = sm,
                                            .num_heads = g.n_heads_local,
                                            .l2_eps = mc0.dsa_norm_eps,
                                            .norm_eps = mc0.rms_norm_eps,
                                            .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(mc0.gdp_qk_head_dim))),
                                            .base_bank = bk,
                                            .num_banks = n_banks,
                                            .pad = 0,
                                        };
                                        for (0..n_banks) |bi_b| {
                                            cq_b.conv_state_bank_vas[bi_b] = st.gdp_conv_q_banks[gi][bi_b];
                                            ck_b.conv_state_bank_vas[bi_b] = st.gdp_conv_k_banks[gi][bi_b];
                                            cv_b.conv_state_bank_vas[bi_b] = st.gdp_conv_v_banks[gi][bi_b];
                                            gs_b.state_bank_vas[bi_b] = st.gdp_state_banks[gi][bi_b];
                                        }
                                        try self.submitKernel(rk, rk.k.gdp_conv4_silu_banked, .{ (q_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cq_b);
                                        try self.submitKernel(rk, rk.k.gdp_conv4_silu_banked, .{ (k_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &ck_b);
                                        try self.submitKernel(rk, rk.k.gdp_conv4_silu_banked, .{ (v_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cv_b);
                                        try self.submitKernel(rk, rk.k.gdp_step_banked, .{ g.n_heads_local, 1, 1 }, .{ 128, 1, 1 }, &gs_b);
                                    } else if (!is_decode and sm >= 16) {
                                        const work_qc_bytes = std.mem.alignForward(usize, @as(usize, sm) * q_ch * 2, 256);
                                        const work_kc_bytes = std.mem.alignForward(usize, @as(usize, sm) * k_ch * 2, 256);
                                        const work_vc_bytes = std.mem.alignForward(usize, @as(usize, sm) * v_ch * 2, 256);
                                        const work_qkn_bytes = std.mem.alignForward(usize, @as(usize, sm) * g.n_heads_local * 4 * 128 * 4, 256);
                                        const work_meta_bytes = std.mem.alignForward(usize, @as(usize, sm) * g.n_heads_local * 16 * 4, 256);

                                        const q_conv_va = rk.scratch.gdp_work.va;
                                        const k_conv_va = q_conv_va + work_qc_bytes;
                                        const v_conv_va = k_conv_va + work_kc_bytes;
                                        const qk_norm_va = v_conv_va + work_vc_bytes;
                                        const meta_va = qk_norm_va + work_qkn_bytes;
                                        const y_raw_va = meta_va + work_meta_bytes;

                                        const max_ch: u32 = @max(q_ch, @max(k_ch, v_ch));
                                        const chunk_t: u32 = 32;
                                        const c3 = abi.Hix2Mistral5GdpConv3Args{
                                            .q_in_va = rk.scratch.gdp_q.va + @as(u64, tok_off) * q_ch * 2,
                                            .k_in_va = rk.scratch.gdp_k.va + @as(u64, tok_off) * k_ch * 2,
                                            .v_in_va = rk.scratch.gdp_v.va + @as(u64, tok_off) * v_ch * 2,
                                            .q_out_va = q_conv_va,
                                            .k_out_va = k_conv_va,
                                            .v_out_va = v_conv_va,
                                            .q_w_va = g.q_conv1d_va,
                                            .k_w_va = g.k_conv1d_va,
                                            .v_w_va = g.v_conv1d_va,
                                            .q_state_va = st.gdp_conv_q_banks[gi][bk],
                                            .k_state_va = st.gdp_conv_k_banks[gi][bk],
                                            .v_state_va = st.gdp_conv_v_banks[gi][bk],
                                            .m_tokens = sm,
                                            .q_channels = q_ch,
                                            .k_channels = k_ch,
                                            .v_channels = v_ch,
                                            .chunk_t = chunk_t,
                                            .update_state = 1,
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_conv4_silu_2d, .{ (max_ch + 511) / 512, (sm + chunk_t - 1) / chunk_t, 3 }, .{ 256, 1, 1 }, &c3);
                                        try self.submitKernel(rk, rk.k.gdp_conv_state_commit, .{ (max_ch + 511) / 512, 1, 3 }, .{ 256, 1, 1 }, &c3);

                                        const gp_a = abi.Hix2Mistral5GdpPrepArgs{
                                            .q_conv_va = q_conv_va,
                                            .k_conv_va = k_conv_va,
                                            .a_va = rk.scratch.gdp_a.va + @as(u64, tok_off) * g.n_heads_local * 2,
                                            .b_va = rk.scratch.gdp_b.va + @as(u64, tok_off) * g.n_heads_local * 3 * 2,
                                            .a_log_va = g.a_log_va,
                                            .dt_bias_va = g.dt_bias_va,
                                            .qk_norm_out_va = qk_norm_va,
                                            .meta_out_va = meta_va,
                                            .m_tokens = sm,
                                            .num_heads = g.n_heads_local,
                                            .l2_eps = mc0.dsa_norm_eps,
                                            .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(mc0.gdp_qk_head_dim))),
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_prefill_prep, .{ sm, g.n_heads_local, 1 }, .{ 128, 1, 1 }, &gp_a);

                                        const gsp_a = abi.Hix2Mistral5GdpStepPrefillArgs{
                                            .qk_norm_va = qk_norm_va,
                                            .meta_va = meta_va,
                                            .v_va = v_conv_va,
                                            .state_io_va = st.gdp_state_banks[gi][bk],
                                            .y_raw_va = y_raw_va,
                                            .m_tokens = sm,
                                            .num_heads = g.n_heads_local,
                                            .update_state = 1,
                                            .pad = 0,
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_step_prefill, .{ g.n_heads_local, 64, 1 }, .{ 32, 1, 1 }, &gsp_a);

                                        const gng_a = abi.Hix2Mistral5GdpNormGateArgs{
                                            .y_raw_va = y_raw_va,
                                            .z_va = rk.scratch.gdp_z.va + @as(u64, tok_off) * g.n_heads_local * 64 * 2,
                                            .norm_w_va = g.o_norm_va,
                                            .out_va = rk.scratch.gdp_out.va + @as(u64, tok_off) * g.n_heads_local * 64 * 2,
                                            .m_tokens = sm,
                                            .num_heads = g.n_heads_local,
                                            .norm_eps = mc0.rms_norm_eps,
                                            .pad = 0,
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_norm_gate, .{ (sm + 3) / 4, g.n_heads_local, 1 }, .{ 128, 1, 1 }, &gng_a);
                                    } else {
                                        const cq = abi.Hix2Mistral5GdpConvArgs{
                                            .qkv_io_va = rk.scratch.gdp_q.va + @as(u64, tok_off) * q_ch * 2,
                                            .conv_w_va = g.q_conv1d_va,
                                            .conv_state_io_va = st.gdp_conv_q_banks[gi][bk],
                                            .m_tokens = sm,
                                            .channels = q_ch,
                                            .update_state = 1,
                                            .pad = 0,
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_conv4_silu, .{ (q_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cq);

                                        const ck = abi.Hix2Mistral5GdpConvArgs{
                                            .qkv_io_va = rk.scratch.gdp_k.va + @as(u64, tok_off) * k_ch * 2,
                                            .conv_w_va = g.k_conv1d_va,
                                            .conv_state_io_va = st.gdp_conv_k_banks[gi][bk],
                                            .m_tokens = sm,
                                            .channels = k_ch,
                                            .update_state = 1,
                                            .pad = 0,
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_conv4_silu, .{ (k_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &ck);

                                        const cv = abi.Hix2Mistral5GdpConvArgs{
                                            .qkv_io_va = rk.scratch.gdp_v.va + @as(u64, tok_off) * v_ch * 2,
                                            .conv_w_va = g.v_conv1d_va,
                                            .conv_state_io_va = st.gdp_conv_v_banks[gi][bk],
                                            .m_tokens = sm,
                                            .channels = v_ch,
                                            .update_state = 1,
                                            .pad = 0,
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_conv4_silu, .{ (v_ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cv);

                                        const gs_a = abi.Hix2Mistral5GdpStepArgs{
                                            .q_va = rk.scratch.gdp_q.va + @as(u64, tok_off) * q_ch * 2,
                                            .k_va = rk.scratch.gdp_k.va + @as(u64, tok_off) * k_ch * 2,
                                            .v_va = rk.scratch.gdp_v.va + @as(u64, tok_off) * v_ch * 2,
                                            .a_va = rk.scratch.gdp_a.va + @as(u64, tok_off) * g.n_heads_local * 2,
                                            .b_va = rk.scratch.gdp_b.va + @as(u64, tok_off) * g.n_heads_local * 3 * 2,
                                            .a_log_va = g.a_log_va,
                                            .dt_bias_va = g.dt_bias_va,
                                            .z_va = rk.scratch.gdp_z.va + @as(u64, tok_off) * g.n_heads_local * 64 * 2,
                                            .norm_w_va = g.o_norm_va,
                                            .state_io_va = st.gdp_state_banks[gi][bk],
                                            .out_va = rk.scratch.gdp_out.va + @as(u64, tok_off) * g.n_heads_local * 64 * 2,
                                            .m_tokens = sm,
                                            .num_heads = g.n_heads_local,
                                            .l2_eps = mc0.dsa_norm_eps,
                                            .norm_eps = mc0.rms_norm_eps,
                                            .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(mc0.gdp_qk_head_dim))),
                                            .update_state = 1,
                                        };
                                        try self.submitKernel(rk, rk.k.gdp_step, .{ g.n_heads_local, 1, 1 }, .{ 128, 1, 1 }, &gs_a);
                                    }
                                    tok_off += sm;
                                }
                            }
                            try self.submitMat(rk, g.wo, rk.scratch.gdp_out.va, rk.scratch.moe_shared_out.va, m_tokens, g.wo_col_off, false);
                        }
                        try self.allReduceF16(struct {
                            fn f(rk: *RankState) u64 {
                                return rk.scratch.moe_shared_out.va;
                            }
                        }.f, @as(usize, m_tokens) * H);
                        try self.submitSteerSite(steer_active, steer_ctxs[0..w], active_graph_ent, .attn_out_pre_residual, bi, m_tokens, true);
                        for (self.ranks) |*rk| {
                            const g = rk.w.blocks[bi].gdp.?;
                            const ww = abi.Hix2Mistral5WideWriteArgs{
                                .streams_va = rk.scratch.streams.va,
                                .y0_va = rk.scratch.moe_shared_out.va,
                                .y1_va = 0,
                                .ret_logit_va = g.conn_ret_va,
                                .write_logit_va = g.conn_write_va,
                                .m_tokens = m_tokens,
                                .hidden_size = H,
                                .num_streams = S,
                                .max_forget = mc0.wide_residual_max_forget,
                            };
                            if (self.m5_fused_wr_fwht and (H >= 512) and (H & 7) == 0) {
                                try self.submitKernel(rk, rk.k.wide_write_v4, .{ m_tokens, (H / 8 + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                            } else {
                                try self.submitKernel(rk, rk.k.wide_write, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                            }
                        }
                    },
                    .dsa => {
                        for (self.ranks) |*rk| {
                            const d = rk.w.blocks[bi].dsa.?;
                            const fuse_dsa_wr = self.m5_fused_wr_fwht and (d.wq == .hi2v6) and
                                (H >= 512) and (H >= 128) and (H <= 3072) and ((H & 127) == 0);
                            if (fuse_dsa_wr) {
                                const wrf = abi.Hix2Mistral5WideReadNormFwhtArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .read_logit_va = d.conn_read_va,
                                    .norm_w_va = d.attn_norm_va,
                                    .out_f16_va = rk.scratch.x_in.va,
                                    .out_i8_va = rk.scratch.x_i8.va,
                                    .out_sc_va = rk.scratch.x_sc.va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .col_off = 0,
                                    .seed = rk.w.hi2_col_seed,
                                    .eps = mc0.rms_norm_eps,
                                };
                                try self.submitKernel(rk, rk.k.wide_read_rmsnorm_fwht, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wrf);
                            } else {
                                const wr = abi.Hix2Mistral5WideReadNormArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .read_logit_va = d.conn_read_va,
                                    .norm_w_va = d.attn_norm_va,
                                    .out_va = rk.scratch.x_in.va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .eps = mc0.rms_norm_eps,
                                };
                                try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wr);
                            }
                            try self.submitDsaAttention(rk, d, blk0.dsa_idx, rk.scratch.x_in.va, seqs, toks_per_seq, m_tokens, is_decode, false, fuse_dsa_wr, rk.scratch.moe_shared_out.va);
                        }
                        try self.allReduceF16(struct {
                            fn f(rk: *RankState) u64 {
                                return rk.scratch.moe_shared_out.va;
                            }
                        }.f, @as(usize, m_tokens) * H);
                        try self.submitSteerSite(steer_active, steer_ctxs[0..w], active_graph_ent, .attn_out_pre_residual, bi, m_tokens, true);
                        for (self.ranks) |*rk| {
                            const d = rk.w.blocks[bi].dsa.?;
                            const ww = abi.Hix2Mistral5WideWriteArgs{
                                .streams_va = rk.scratch.streams.va,
                                .y0_va = rk.scratch.moe_shared_out.va,
                                .y1_va = 0,
                                .ret_logit_va = d.conn_ret_va,
                                .write_logit_va = d.conn_write_va,
                                .m_tokens = m_tokens,
                                .hidden_size = H,
                                .num_streams = S,
                                .max_forget = mc0.wide_residual_max_forget,
                            };
                            if (self.m5_fused_wr_fwht and (H >= 512) and (H & 7) == 0) {
                                try self.submitKernel(rk, rk.k.wide_write_v4, .{ m_tokens, (H / 8 + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                            } else {
                                try self.submitKernel(rk, rk.k.wide_write, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                            }
                        }
                    },
                    .none => {},
                }
            } // if (!seg_replayed) before shortcut_moe check
            if (!seg_replayed and blk0.ffn_kind == .dense) {
                {
                    for (self.ranks) |*rk| {
                        const dn = rk.w.blocks[bi].dense.?;
                        const fuse_dn_wr = self.m5_fused_wr_fwht and (dn.w1 == .hi2v6) and
                            (H >= 512) and (H >= 128) and (H <= 3072) and ((H & 127) == 0);
                        if (fuse_dn_wr) {
                            const wrf = abi.Hix2Mistral5WideReadNormFwhtArgs{
                                .streams_va = rk.scratch.streams.va,
                                .read_logit_va = dn.conn_read_va,
                                .norm_w_va = dn.ffn_norm_va,
                                .out_f16_va = 0,
                                .out_i8_va = rk.scratch.x_i8.va,
                                .out_sc_va = rk.scratch.x_sc.va,
                                .m_tokens = m_tokens,
                                .hidden_size = H,
                                .num_streams = S,
                                .col_off = 0,
                                .seed = rk.w.hi2_col_seed,
                                .eps = mc0.rms_norm_eps,
                            };
                            try self.submitKernel(rk, rk.k.wide_read_rmsnorm_fwht, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wrf);
                        } else {
                            const wr = abi.Hix2Mistral5WideReadNormArgs{
                                .streams_va = rk.scratch.streams.va,
                                .read_logit_va = dn.conn_read_va,
                                .norm_w_va = dn.ffn_norm_va,
                                .out_va = rk.scratch.x_in.va,
                                .m_tokens = m_tokens,
                                .hidden_size = H,
                                .num_streams = S,
                                .eps = mc0.rms_norm_eps,
                            };
                            try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wr);
                        }
                        try self.submitMat(rk, dn.w1, rk.scratch.x_in.va, rk.scratch.ffn_h.va, m_tokens, 0, fuse_dn_wr);
                        const can_fuse_dn = (rk.w.quant_mode == .hi2_v6) and
                            (dn.inter_local >= 128) and (dn.inter_local <= 3072) and ((dn.inter_local & 127) == 0);
                        if (can_fuse_dn) {
                            const fq_dn = abi.Hix2FwhtQuantI8Args{
                                .x_va = rk.scratch.ffn_h.va,
                                .inv_col_scale_va = 0,
                                .experts_desc_va = 0,
                                .router_ids_va = 0,
                                .out_i8_va = rk.scratch.x_i8.va,
                                .out_sc_va = rk.scratch.x_sc.va,
                                .n_rows = m_tokens,
                                .x_src_div = 1,
                                .expert_mod = 0,
                                .k_cols = dn.inter_local,
                                .rot_in = 128,
                                .swiglu_mode = 0,
                                .gate_cap = mc0.squared_relu_clamp_scale,
                                .up_cap = 0.0,
                                .col_off = dn.w2_col_off,
                                .seed = rk.w.hi2_col_seed,
                            };
                            try self.submitKernel(rk, rk.k.clamped_relu2_fwht, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &fq_dn);
                            try self.submitMat(rk, dn.w2, rk.scratch.ffn_h.va, rk.scratch.moe_shared_out.va, m_tokens, dn.w2_col_off, true);
                        } else if (dn.w2 == .fitq2) {
                            const fm2 = dn.w2.fitq2;
                            try self.quantizeClampedRelu2Fitq2(rk, rk.scratch.ffn_h.va, m_tokens, fm2.desc.k_cols, fm2.desc.rot_in, fm2.desc.sign_in_va, mc0.squared_relu_clamp_scale);
                            try self.submitMat(rk, dn.w2, rk.scratch.ffn_h.va, rk.scratch.moe_shared_out.va, m_tokens, dn.w2_col_off, true);
                        } else {
                            const act = abi.Hix2Mistral5ActArgs{
                                .x_va = rk.scratch.ffn_h.va,
                                .out_va = rk.scratch.ffn_h.va,
                                .n_elems = m_tokens * dn.inter_local,
                                .clamp_scale = mc0.squared_relu_clamp_scale,
                            };
                            try self.submitKernel(rk, rk.k.clamped_relu2, .{ (act.n_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &act);
                            try self.submitMat(rk, dn.w2, rk.scratch.ffn_h.va, rk.scratch.moe_shared_out.va, m_tokens, dn.w2_col_off, false);
                        }
                    }
                    try self.allReduceF16(struct {
                        fn f(rk: *RankState) u64 {
                            return rk.scratch.moe_shared_out.va;
                        }
                    }.f, @as(usize, m_tokens) * H);
                    try self.submitSteerSite(steer_active, steer_ctxs[0..w], active_graph_ent, .ffn_out_pre_residual, bi, m_tokens, true);
                    for (self.ranks) |*rk| {
                        const dn = rk.w.blocks[bi].dense.?;
                        const ww = abi.Hix2Mistral5WideWriteArgs{
                            .streams_va = rk.scratch.streams.va,
                            .y0_va = rk.scratch.moe_shared_out.va,
                            .y1_va = 0,
                            .ret_logit_va = dn.conn_ret_va,
                            .write_logit_va = dn.conn_write_va,
                            .m_tokens = m_tokens,
                            .hidden_size = H,
                            .num_streams = S,
                            .max_forget = mc0.wide_residual_max_forget,
                        };
                        if (self.m5_fused_wr_fwht and (H >= 512) and (H & 7) == 0) {
                            try self.submitKernel(rk, rk.k.wide_write_v4, .{ m_tokens, (H / 8 + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                        } else {
                            try self.submitKernel(rk, rk.k.wide_write, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                        }
                    }
                }
            }
            if (blk0.ffn_kind == .shortcut_moe) {
                {
                    const sh_w1_v6 = (blk0.moe.?.shared_w1 == .hi2v6);
                    const fuse_sc_wr = self.m5_fused_wr_fwht and sh_w1_v6 and
                        (H >= 512) and (H >= 128) and (H <= 3072) and ((H & 127) == 0);
                    if (!seg_replayed) {
                        for (self.ranks) |*rk| {
                            const moe_r = rk.w.blocks[bi].moe.?;
                            if (fuse_sc_wr) {
                                const wrf = abi.Hix2Mistral5WideReadNormFwhtArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .read_logit_va = moe_r.conn_read_va,
                                    .norm_w_va = moe_r.ffn_norm_va,
                                    .out_f16_va = 0,
                                    .out_i8_va = rk.scratch.x_i8.va,
                                    .out_sc_va = rk.scratch.x_sc.va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .col_off = 0,
                                    .seed = rk.w.hi2_col_seed,
                                    .eps = mc0.rms_norm_eps,
                                };
                                try self.submitKernel(rk, rk.k.wide_read_rmsnorm_fwht, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wrf);
                            } else {
                                const wr = abi.Hix2Mistral5WideReadNormArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .read_logit_va = moe_r.conn_read_va,
                                    .norm_w_va = moe_r.ffn_norm_va,
                                    .out_va = rk.scratch.x_in.va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .eps = mc0.rms_norm_eps,
                                };
                                try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wr);
                            }
                        }
                        const emit_router_sig = (!use_split_graph and self.ranks[0].w.expert_pager != null);
                        try self.submitShortcutMoePre(bi, false, sc_in_vas[0..w], x_in_vas[0..w], m_tokens, sh_out_vas[0..w], fuse_sc_wr, emit_router_sig);
                    }
                    if (use_split_graph) {
                        if (active_graph_ent) |ent| {
                            try self.finishAndReplayGraph(ent, capture_sink.?, opt_steer);
                            active_graph_ent = null;
                        }
                        const paged_ok = try self.preparePagedLayer(blk0.moe_idx, m_tokens, is_decode, seqs.len == 1);
                        if (!paged_ok and self.enforce_zero_eager_decode) return error.EagerDecodeForbidden;
                        if (paged_ok) {
                            var seg_gkey = base_gkey.?;
                            seg_gkey.seg_idx = @intCast(2 * blk0.moe_idx + 1);
                            active_graph_ent = try self.prepareGraphOrReplay(seg_gkey, KA_BYTES_SPLIT, capture_sink.?, opt_steer, &seg_replayed);
                            if (!seg_replayed) {
                                try self.submitShortcutMoePost(bi, blk0.moe_idx, false, m_tokens, sh_out_vas[0..w], rt_out_vas[0..w], true);
                            }
                        } else {
                            try self.submitShortcutMoePost(bi, blk0.moe_idx, false, m_tokens, sh_out_vas[0..w], rt_out_vas[0..w], false);
                            seg_replayed = false;
                        }
                    } else if (self.ranks[0].w.expert_pager != null) {
                        const paged_ok = try self.preparePagedLayer(blk0.moe_idx, m_tokens, is_decode, seqs.len == 1);
                        try self.submitShortcutMoePost(bi, blk0.moe_idx, false, m_tokens, sh_out_vas[0..w], rt_out_vas[0..w], paged_ok);
                    } else {
                        try self.submitShortcutMoePost(bi, blk0.moe_idx, false, m_tokens, sh_out_vas[0..w], rt_out_vas[0..w], true);
                    }
                    if (!seg_replayed) {
                        const global_bi: u32 = pp_stage.layer_start + @as(u32, @intCast(bi));
                        const steer_moe_ffn = steer_active and self.steer.?.plan.enabled and (self.steer.?.plan.hook_point == .ffn_out_pre_residual) and self.steer.?.ranks[0].isLayerActive(global_bi);
                        if (steer_moe_ffn) {
                            const glp_ww_flags: u32 = types.wideWriteGlpFlagsForMode(self.steer.?.plan.mode);
                            var steer_sum_vas: [types.MAX_TP_WORLD]u64 = undefined;
                            for (self.ranks, 0..) |*rk, ri| {
                                steer_sum_vas[ri] = rk.scratch.steer_sum_f32.va;
                                const moe_r = rk.w.blocks[bi].moe.?;
                                const prep_a = abi.Hix2Mistral5WideWriteGlpArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .y0_va = rk.scratch.moe_shared_out.va,
                                    .y1_va = rk.scratch.moe_routed_out.va,
                                    .steer_y_va = rk.scratch.steer_sum_f32.va,
                                    .ret_logit_va = moe_r.conn_ret_va,
                                    .write_logit_va = moe_r.conn_write_va,
                                    .tok_alphas_va = steer_ctxs[ri].alphas_va,
                                    .tok_layer_masks_va = steer_ctxs[ri].masks_va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .layer_idx = global_bi,
                                    .alpha_default = self.steer.?.plan.alpha_default,
                                    .max_forget = mc0.wide_residual_max_forget,
                                    .flags = glp_ww_flags,
                                    .pad = 0,
                                };
                                try self.submitKernel(rk, rk.k.vec_add_f32, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &prep_a);
                            }
                            try self.submitSteerSiteAddr(steer_active, steer_ctxs[0..w], active_graph_ent, .ffn_out_pre_residual, bi, m_tokens, true, steer_sum_vas[0..w], .f32);
                            for (self.ranks, 0..) |*rk, ri| {
                                const moe_r = rk.w.blocks[bi].moe.?;
                                const wws = abi.Hix2Mistral5WideWriteGlpArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .y0_va = rk.scratch.moe_shared_out.va,
                                    .y1_va = rk.scratch.moe_routed_out.va,
                                    .steer_y_va = rk.scratch.steer_sum_f32.va,
                                    .ret_logit_va = moe_r.conn_ret_va,
                                    .write_logit_va = moe_r.conn_write_va,
                                    .tok_alphas_va = steer_ctxs[ri].alphas_va,
                                    .tok_layer_masks_va = steer_ctxs[ri].masks_va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .layer_idx = global_bi,
                                    .alpha_default = self.steer.?.plan.alpha_default,
                                    .max_forget = mc0.wide_residual_max_forget,
                                    .flags = glp_ww_flags,
                                    .pad = 0,
                                };
                                try self.submitKernel(rk, rk.k.wide_write_steered, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &wws);
                                if (active_graph_ent) |ent| {
                                    try ent.graphs[ri].recordPatch(0, @offsetOf(abi.Hix2Mistral5WideWriteGlpArgs, "tok_alphas_va"), .glp_alphas_va_u64);
                                    try ent.graphs[ri].recordPatch(0, @offsetOf(abi.Hix2Mistral5WideWriteGlpArgs, "tok_layer_masks_va"), .glp_masks_va_u64);
                                }
                            }
                        } else {
                            for (self.ranks) |*rk| {
                                const moe_r = rk.w.blocks[bi].moe.?;
                                const ww = abi.Hix2Mistral5WideWriteArgs{
                                    .streams_va = rk.scratch.streams.va,
                                    .y0_va = rk.scratch.moe_shared_out.va,
                                    .y1_va = rk.scratch.moe_routed_out.va,
                                    .ret_logit_va = moe_r.conn_ret_va,
                                    .write_logit_va = moe_r.conn_write_va,
                                    .m_tokens = m_tokens,
                                    .hidden_size = H,
                                    .num_streams = S,
                                    .max_forget = mc0.wide_residual_max_forget,
                                };
                                if (self.m5_fused_wr_fwht and (H >= 512) and (H & 7) == 0) {
                                    try self.submitKernel(rk, rk.k.wide_write_v4, .{ m_tokens, (H / 8 + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                                } else {
                                    try self.submitKernel(rk, rk.k.wide_write, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ww);
                                }
                            }
                        }
                    }
                }
            }
            if (!seg_replayed) {
                try self.submitSteerSite(steer_active, steer_ctxs[0..w], active_graph_ent, .residual_stream_post_layer, bi, m_tokens, false);
            }
        }

        // 2b) Non-head PP stages push [M, S, H] FP16 streams to the next stage and return early.
        if (is_pp_partial and !pp_stage.has_head) {
            const pp_push_opts = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
            var any_host_bounce = false;
            for (self.ranks, 0..) |*rk, r| {
                const ch_out = self.pp_out[r].?;
                if (ch_out.peer_mapped) {
                    try ch_out.submitPushActOn(self.device, rk.q, pp_seq_cur, rk.scratch.streams.va, streams_bytes, pp_push_opts);
                } else {
                    any_host_bounce = true;
                }
            }
            try self.syncAll();
            if (!pp_stage.has_embed) {
                for (0..w) |r| {
                    try self.pp_in[r].?.checkWaitTimeout(pp_seq_cur);
                }
            }
            if (any_host_bounce) {
                for (self.ranks, 0..) |*rk, r| {
                    const ch_out = self.pp_out[r].?;
                    if (!ch_out.peer_mapped) {
                        try ch_out.copyViaHostStagingOn(self.device, pp_seq_cur, rk.arena_scratch.buf, rk.scratch.streams.offset, streams_bytes);
                    }
                }
            }
            if (self.ranks[0].w.expert_pager != null) {
                try self.unpinAndRebalancePagedExperts();
            }
            return;
        }

        // 3) Final wide_readout + final_norm + vocab-sharded output.weight logits for last token(s)
        if (!seg_replayed and want_logits) {
            const n_sample: u32 = if (is_decode) m_tokens else 1;
            const src_row_off: u32 = if (is_decode) 0 else (m_tokens - 1);
            for (self.ranks) |*rk| {
                const wr_fin = abi.Hix2Mistral5WideReadNormArgs{
                    .streams_va = rk.scratch.streams.va + @as(u64, src_row_off) * S * H * 2,
                    .read_logit_va = rk.w.wide_readout_logit_va,
                    .norm_w_va = rk.w.final_norm_va,
                    .out_va = rk.scratch.final_h.va,
                    .m_tokens = n_sample,
                    .hidden_size = H,
                    .num_streams = S,
                    .eps = mc0.rms_norm_eps,
                };
                try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ n_sample, 1, 1 }, .{ 256, 1, 1 }, &wr_fin);
                try self.submitLmHead(rk, rk.scratch.final_h.va, rk.scratch.logits.va, n_sample);
            }
        }

        if (active_graph_ent) |ent| {
            try self.finishAndReplayGraph(ent, eff_capture_sink.?, opt_steer);
            active_graph_ent = null;
        }
        // Final PP stage must verify incoming activation handoff did not time out/abort
        // before any caller reads logits or samples a token from stale buffers.
        if (is_pp_partial and !pp_stage.has_embed) {
            try self.syncAll();
            for (0..w) |r| {
                try self.pp_in[r].?.checkWaitTimeout(pp_seq_cur);
            }
        }
        if (!use_split_graph and !want_logits and self.ranks[0].w.expert_pager != null) {
            try self.syncAll();
            try self.unpinAndRebalancePagedExperts();
        }
        if (kvo1_tier0_on) {
            // Advance Tier-0 trackers after forward step; score salience on full vocab (TP=1)
            // when logits were computed, then drain overflow blocks across all ranks & layers.
            var sal_last: [16]f32 = @splat(0.0);
            if (want_logits) {
                const ko0 = &self.ranks[0].kv_o1.?;
                var row_cursor: u32 = 0;
                for (seqs, toks_per_seq, 0..) |sl, ts, si| {
                    if (si < sal_last.len and ko0.isSlotActive(sl.slot_idx)) {
                        const row_idx: u32 = if (is_decode) row_cursor else 0;
                        if (is_decode or si + 1 == seqs.len) {
                            sal_last[si] = try self.scoreAndSyncSalienceRow(sl.slot_idx, row_idx);
                        }
                    }
                    row_cursor += @intCast(ts.len);
                }
            } else {
                try self.syncAll();
            }
            for (seqs, toks_per_seq, 0..) |sl, ts, si| {
                const sm: u32 = @intCast(ts.len);
                const sal_v: f32 = if (si < sal_last.len) sal_last[si] else 0.0;
                for (self.ranks) |*rk| {
                    const ko = &rk.kv_o1.?;
                    if (ko.slots[sl.slot_idx].tier0) |*t0| {
                        t0.advanceChunkWithPromptSalience(@as(u64, sl.pos), ts, if (want_logits) sal_v else 0.0);
                    }
                    ko.slots[sl.slot_idx].tokens_seen += sm;
                    ko.total_tokens_observed += sm;
                }
                try self.drainKvO1OverflowBlocks(sl);
            }
        } else if (self.ranks[0].kv_o1 != null and self.ranks[0].kv_o1.?.opts.mode == .shadow_observe) {
            try self.finishKvO1ShadowStep(seqs, toks_per_seq, want_logits, kvo1_shadow_replayed);
        }
    }

    fn finishKvO1ShadowStep(
        self: *Runner,
        seqs: []const *types.SeqSlot,
        toks_per_seq: []const []const u32,
        want_logits: bool,
        replayed: bool,
    ) !void {
        const ko0_ref = &self.ranks[0].kv_o1.?;
        if (seqs.len == 1) {
            const sl0 = seqs[0];
            const ts0 = toks_per_seq[0];
            const sm0: u32 = @intCast(ts0.len);
            if (shouldObserveShadowStep(ko0_ref.opts.mode, 1, sm0, ko0_ref.maxDeltaTokensPerStep())) {
                if (want_logits and ko0_ref.isSlotActive(sl0.slot_idx)) {
                    _ = try self.scoreAndSyncSalienceRow(sl0.slot_idx, 0);
                } else {
                    try self.syncAll();
                }
                for (self.ranks) |*rk| {
                    const ko = &rk.kv_o1.?;
                    if (replayed) {
                        ko.recordGraphReplayEx(.shadow_observe, sm0, false, false);
                    }
                    _ = try ko.syncStepTelemetry(sl0.slot_idx, ts0, sm0, 0);
                }
                return;
            }
        } else if (seqs.len > 1) {
            var total_m: u32 = 0;
            for (toks_per_seq) |ts| total_m += @intCast(ts.len);
            if (shouldObserveShadowStep(ko0_ref.opts.mode, seqs.len, total_m, ko0_ref.opts.max_delta_chunk)) {
                if (want_logits) {
                    var row_cursor: u32 = 0;
                    for (seqs, toks_per_seq) |sl, ts| {
                        if (self.ranks[0].kv_o1.?.isSlotActive(sl.slot_idx)) {
                            _ = try self.scoreAndSyncSalienceRow(sl.slot_idx, row_cursor);
                        }
                        row_cursor += @intCast(ts.len);
                    }
                }
                try self.syncAll();
                var tok_off: u32 = 0;
                for (seqs, toks_per_seq) |sl, ts| {
                    const sm: u32 = @intCast(ts.len);
                    for (self.ranks) |*rk| {
                        const ko = &rk.kv_o1.?;
                        if (replayed) {
                            ko.recordGraphReplayEx(.shadow_observe, sm, false, false);
                        }
                        _ = try ko.syncErrRatioSlice(sl.slot_idx, ts, tok_off, sm, want_logits);
                    }
                    tok_off += sm;
                }
                return;
            }
        }
        for (seqs, toks_per_seq) |sl, ts| {
            const sm: u32 = @intCast(ts.len);
            for (self.ranks) |*rk| {
                const ko = &rk.kv_o1.?;
                ko.slots[sl.slot_idx].tokens_seen += sm;
                ko.total_tokens_observed += sm;
            }
        }
    }

    /// Extracts unnormalized wide readout for `m_tokens` from `rk.scratch.streams` into `mtp_h_scratch`
    /// and optionally copies the last row to `st.mtp_pending_h_va`.
    pub fn captureBaseStreamsForMtp(self: *Runner, slot: *types.SeqSlot, m_tokens: u32, row_dst_off: u32, save_last_pending: bool) !void {
        const mc0 = &self.ranks[0].w.mc;
        const H = mc0.hidden_size;
        const S = mc0.wide_residual_streams;
        for (self.ranks) |*rk| {
            const st = &slot.ranks[rk.rank];
            const wr = abi.Hix2Mistral5WideReadNormArgs{
                .streams_va = rk.scratch.streams.va,
                .read_logit_va = rk.w.wide_readout_logit_va,
                .norm_w_va = 0,
                .out_va = rk.scratch.mtp_h_scratch.va + @as(u64, row_dst_off) * H * 2,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .num_streams = S,
                .eps = mc0.rms_norm_eps,
            };
            try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wr);
            if (save_last_pending) {
                try self.device.submitCopyAsync(
                    rk.q,
                    st.mtp_pending_h_va,
                    rk.scratch.mtp_h_scratch.va + @as(u64, row_dst_off + m_tokens - 1) * H * 2,
                    @as(usize, H) * 2,
                    null,
                );
            }
        }
        if (save_last_pending) slot.has_mtp_pending = true;
    }

    pub fn saveMtpPendingFromScratch(self: *Runner, slot: *types.SeqSlot, scratch_row_idx: u32) !void {
        const H = self.ranks[0].w.mc.hidden_size;
        for (self.ranks) |*rk| {
            const st = &slot.ranks[rk.rank];
            try self.device.submitCopyAsync(
                rk.q,
                st.mtp_pending_h_va,
                rk.scratch.mtp_h_scratch.va + @as(u64, scratch_row_idx) * H * 2,
                @as(usize, H) * 2,
                null,
            );
        }
        slot.has_mtp_pending = true;
    }

    /// Runs `mtp_layers.0` over `toks.len` pairs `(hidden_rows[0..m], toks[0..m])` at `mtp_pos`.
    /// When `use_pending_h_at_0` is true, copies `slot.ranks[ri].mtp_pending_h_va` into `mtp_h_scratch[0]` first.
    /// When `want_draft` is true, returns the greedy next-token prediction from the last row.
    pub fn forwardMtpBatch(
        self: *Runner,
        slot: *types.SeqSlot,
        toks: []const u32,
        mtp_pos: u32,
        use_pending_h_at_0: bool,
        want_draft: bool,
    ) !u32 {
        return self.forwardMtpBatchEx(slot, toks, mtp_pos, use_pending_h_at_0, want_draft, false, null, null);
    }

    pub fn forwardMtpBatchEx(
        self: *Runner,
        slot: *types.SeqSlot,
        toks: []const u32,
        mtp_pos: u32,
        use_pending_h_at_0: bool,
        want_draft: bool,
        capture_base_rows: bool,
        capture_sink: ?*aql_graph.GraphCaptureSink,
        vis_inject: ?VisionEmbedInject,
    ) !u32 {
        const m_tokens: u32 = @intCast(toks.len);
        if (m_tokens == 0) return 0;
        const w = self.ranks.len;
        const mc0 = &self.ranks[0].w.mc;
        const H = mc0.hidden_size;
        const S = mc0.wide_residual_streams;
        if (self.ranks[0].w.mtp == null) return error.MissingMtpWeights;

        const t_slice = [_][]const u32{toks};
        var seq_arr = [1]*types.SeqSlot{slot};
        const saved_pos = slot.pos;
        slot.pos = mtp_pos;
        defer slot.pos = saved_pos;

        try self.ensureSeqBlocks(slot, mtp_pos + m_tokens);

        var x_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sc_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sh_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var rt_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;

        if (vis_inject) |vi| {
            if (vi.vis_positions.len > m_tokens or vi.vis_emb_f16.len != vi.vis_positions.len * H) {
                return error.InvalidVisionEmbedLen;
            }
        }
        for (self.ranks, 0..) |*rk, ri| {
            const st = &slot.ranks[ri];
            try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.tok_ids.offset, std.mem.sliceAsBytes(toks));
            if (vis_inject) |vi| {
                if (vi.vis_positions.len > 0) {
                    try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.vis_emb.offset, std.mem.sliceAsBytes(vi.vis_emb_f16));
                    try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.vis_pos.offset, std.mem.sliceAsBytes(vi.vis_positions));
                }
            }
            try self.device.copyH2D(rk.arena_kv.buf, st.pos_gpu_va - rk.arena_kv.buf.va, std.mem.asBytes(&slot.pos));
            try writeResolveItemsForRank(rk, &seq_arr, &t_slice, m_tokens <= 4);
        }

        var active_graph_ent: ?*GraphEntry = null;
        errdefer if (active_graph_ent != null) self.abortActiveGraphCapture();
        if (capture_sink != null and self.m5_graph_mtp and vis_inject == null) {
            const eff_end = mtp_pos + m_tokens;
            const sparse_flag: u8 = if (eff_end > mc0.dsa_topk) 1 else 0;
            const idx_bucket: u32 = if (sparse_flag != 0) @min(self.max_seq_len, std.mem.alignForward(u32, eff_end, 4096)) else 0;
            const sbk = computeSeqAndBankKey(&seq_arr, &t_slice, mc0.dsa_topk, self.max_seq_len);
            const m_bank: u32 = (@as(u32, @intFromBool(want_draft)) << 2) | (@as(u32, @intFromBool(use_pending_h_at_0)) << 1) | @intFromBool(capture_base_rows);
            const gkey = GraphKey{
                .seq_key = sbk.seq_key,
                .n_seqs = 1,
                .m_tokens = m_tokens,
                .sparse_idx = sparse_flag,
                .bank_key = m_bank,
                .banked_gdp = 0,
                .num_splits = if (self.m5_dsa_4head) MAX_DSA_SPLITS else 16,
                .idx_bucket = idx_bucket,
                .kind = 1,
                .accept_mask = 0,
            };
            var graph_replayed = false;
            active_graph_ent = try self.prepareGraphOrReplay(gkey, KA_BYTES_MTP_SINGLE, capture_sink.?, null, &graph_replayed);
            if (graph_replayed) {
                if (!want_draft) {
                    try self.syncAll();
                    return 0;
                }
                var out_rep: [1]u32 = undefined;
                try self.syncAndReadArgmaxTokens(1, &out_rep);
                return out_rep[0];
            }
        }

        for (self.ranks, 0..) |*rk, ri| {
            const st = &slot.ranks[ri];
            if (capture_base_rows) {
                const wr_cap = abi.Hix2Mistral5WideReadNormArgs{
                    .streams_va = rk.scratch.streams.va,
                    .read_logit_va = rk.w.wide_readout_logit_va,
                    .norm_w_va = 0,
                    .out_va = rk.scratch.mtp_h_scratch.va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .num_streams = S,
                    .eps = mc0.rms_norm_eps,
                };
                try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &wr_cap);
            }
            if (use_pending_h_at_0) {
                try self.device.submitCopyAsync(rk.q, rk.scratch.mtp_h_scratch.va, st.mtp_pending_h_va, @as(usize, H) * 2, null);
            }
        }
        // Gather embed(toks) into rk.scratch.x_in[0..m*H]
        try self.submitEmbedGather(m_tokens, 1, xInVa);
        if (vis_inject) |vi| {
            if (vi.vis_positions.len > 0) {
                const n_vis: u32 = @intCast(vi.vis_positions.len);
                for (self.ranks) |*rk| {
                    const ia = abi.Hix2Mistral5EmbedInjectArgs{
                        .vis_emb_va = rk.scratch.vis_emb.va,
                        .vis_pos_va = rk.scratch.vis_pos.va,
                        .streams_va = rk.scratch.x_in.va,
                        .n_vis = n_vis,
                        .m_tokens = m_tokens,
                        .hidden_size = H,
                        .num_streams = 1,
                    };
                    try self.submitKernel(rk, rk.k.embed_inject, .{ n_vis, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ia);
                }
            }
        }

        for (self.ranks, 0..) |*rk, ri| {
            const mw = rk.w.mtp.?;
            const mp = abi.Hix2Mistral5MtpPrepArgs{
                .hidden_va = rk.scratch.mtp_h_scratch.va,
                .embed_va = rk.scratch.x_in.va,
                .norm_h_va = mw.norm_h_va,
                .norm_e_va = mw.norm_e_va,
                .out_va = rk.scratch.mtp_concat.va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .swap_order = if (mw.swap_order) 1 else 0,
            };
            try self.submitKernel(rk, rk.k.mtp_prep, .{ m_tokens, 2, 1 }, .{ 256, 1, 1 }, &mp);
            try self.submitF16Mat(rk, mw.linear, rk.scratch.mtp_concat.va, rk.scratch.streams.va, m_tokens, false);

            if (want_draft) {
                const sc_rn = abi.Hix2Mistral5RmsNormAddArgs{
                    .x_va = rk.scratch.streams.va,
                    .add0_va = 0,
                    .add1_va = 0,
                    .norm_w_va = mw.moe.shortcut_norm_va,
                    .out_res_va = 0,
                    .out_norm_va = rk.scratch.shortcut_in.va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .eps = mc0.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.rmsnorm_add, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &sc_rn);
            }

            const attn_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va,
                .add0_va = 0,
                .add1_va = 0,
                .norm_w_va = mw.dsa.attn_norm_va,
                .out_res_va = 0,
                .out_norm_va = rk.scratch.x_in.va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &attn_rn);
            try self.submitDsaAttention(rk, mw.dsa, 0, rk.scratch.x_in.va, &seq_arr, &t_slice, m_tokens, m_tokens <= 4, true, false, rk.scratch.moe_shared_out.va);

            x_in_vas[ri] = rk.scratch.x_in.va;
            sc_in_vas[ri] = rk.scratch.shortcut_in.va;
            sh_out_vas[ri] = rk.scratch.moe_shared_out.va;
            rt_out_vas[ri] = rk.scratch.moe_routed_out.va;
        }
        if (!want_draft) {
            if (active_graph_ent) |ent| {
                try self.finishAndReplayGraph(ent, capture_sink.?, null);
                active_graph_ent = null;
            }
            // Ensure pending GPU work finishes reading tok_ids/pos_gpu_va before subsequent H2D overwrites.
            try self.syncAll();
            return 0;
        }
        try self.allReduceF16(struct {
            fn f(rk: *RankState) u64 {
                return rk.scratch.moe_shared_out.va;
            }
        }.f, @as(usize, m_tokens) * H);

        for (self.ranks) |*rk| {
            const mw = rk.w.mtp.?;
            const ffn_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va,
                .add0_va = rk.scratch.moe_shared_out.va,
                .add1_va = 0,
                .norm_w_va = mw.moe.ffn_norm_va,
                .out_res_va = rk.scratch.streams.va,
                .out_norm_va = rk.scratch.x_in.va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &ffn_rn);
        }
        try self.submitShortcutMoe(0, true, sc_in_vas[0..w], x_in_vas[0..w], m_tokens, sh_out_vas[0..w], rt_out_vas[0..w], false);

        for (self.ranks) |*rk| {
            const mw = rk.w.mtp.?;
            const last_off = @as(u64, m_tokens - 1) * H * 2;
            const fin_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va + last_off,
                .add0_va = rk.scratch.moe_shared_out.va + last_off,
                .add1_va = rk.scratch.moe_routed_out.va + last_off,
                .norm_w_va = mw.norm_va,
                .out_res_va = rk.scratch.streams.va,
                .out_norm_va = rk.scratch.final_h.va,
                .m_tokens = 1,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &fin_rn);
            try self.submitLmHead(rk, rk.scratch.final_h.va, rk.scratch.logits.va, 1);
        }
        try self.submitArgmaxStepTokens(1);

        if (active_graph_ent) |ent| {
            try self.finishAndReplayGraph(ent, capture_sink.?, null);
            active_graph_ent = null;
        }

        var out: [1]u32 = undefined;
        try self.syncAndReadArgmaxTokens(1, &out);
        return out[0];
    }

    pub fn forwardMtpDraftStep(
        self: *Runner,
        slot: *types.SeqSlot,
        hidden_row_off: u32,
        draft_tok: u32,
        mtp_pos: u32,
        from_pending_h: bool,
        capture_sink: ?*aql_graph.GraphCaptureSink,
    ) !u32 {
        return self.forwardMtpDraftStepEx(
            slot,
            hidden_row_off,
            draft_tok,
            mtp_pos,
            if (from_pending_h) .from_pending_h else .from_wide_streams,
            capture_sink,
            true,
        );
    }

    pub fn forwardMtpDraftStepEx(
        self: *Runner,
        slot: *types.SeqSlot,
        hidden_row_off: u32,
        draft_tok: u32,
        mtp_pos: u32,
        hidden_source: types.MtpHiddenSource,
        capture_sink: ?*aql_graph.GraphCaptureSink,
        want_draft: bool,
    ) !u32 {
        const w = self.ranks.len;
        const mc0 = &self.ranks[0].w.mc;
        const H = mc0.hidden_size;
        const S = mc0.wide_residual_streams;
        if (self.ranks[0].w.mtp == null) return error.MissingMtpWeights;

        var toks = [1]u32{draft_tok};
        const t_slice = [_][]const u32{&toks};
        var seq_arr = [1]*types.SeqSlot{slot};
        const saved_pos = slot.pos;
        slot.pos = mtp_pos;
        defer slot.pos = saved_pos;

        try self.ensureSeqBlocks(slot, mtp_pos + 1);

        for (self.ranks, 0..) |*rk, ri| {
            const st = &slot.ranks[ri];
            try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.tok_ids.offset, std.mem.sliceAsBytes(&toks));
            try self.device.copyH2D(rk.arena_kv.buf, st.pos_gpu_va - rk.arena_kv.buf.va, std.mem.asBytes(&slot.pos));
            try writeResolveItemsForRank(rk, &seq_arr, &t_slice, true);
        }

        var active_graph_ent: ?*GraphEntry = null;
        errdefer if (active_graph_ent != null) self.abortActiveGraphCapture();
        if (capture_sink != null and self.m5_graph_mtp) {
            const eff_end = mtp_pos + 1;
            const sparse_flag: u8 = if (eff_end > mc0.dsa_topk) 1 else 0;
            const idx_bucket: u32 = if (sparse_flag != 0) @min(self.max_seq_len, std.mem.alignForward(u32, eff_end, 4096)) else 0;
            const sbk = computeSeqAndBankKey(&seq_arr, &t_slice, mc0.dsa_topk, self.max_seq_len);
            const d_bank: u32 = (hidden_row_off & 0xFF) | (@as(u32, @backingInt(hidden_source)) << 8) | (@as(u32, @intFromBool(want_draft)) << 16);
            const gkey = GraphKey{
                .seq_key = sbk.seq_key,
                .n_seqs = 1,
                .m_tokens = 1,
                .sparse_idx = sparse_flag,
                .bank_key = d_bank,
                .banked_gdp = 0,
                .num_splits = if (self.m5_dsa_4head) MAX_DSA_SPLITS else 16,
                .idx_bucket = idx_bucket,
                .kind = 2,
                .accept_mask = 0,
            };
            var graph_replayed = false;
            active_graph_ent = try self.prepareGraphOrReplay(gkey, KA_BYTES_MTP_SINGLE, capture_sink.?, null, &graph_replayed);
            if (graph_replayed) {
                if (!want_draft) {
                    try self.syncAll();
                    return 0;
                }
                var out_rep: [1]u32 = undefined;
                try self.syncAndReadArgmaxTokens(1, &out_rep);
                return out_rep[0];
            }
        }

        for (self.ranks, 0..) |*rk, ri| {
            const st = &slot.ranks[ri];
            // 1) Load unnormalized hidden state of previous token into x_in[0]
            switch (hidden_source) {
                .from_pending_h => {
                    try self.device.submitCopyAsync(rk.q, rk.scratch.x_in.va, st.mtp_pending_h_va, @as(usize, H) * 2, null);
                },
                .from_wide_streams => {
                    const wr_raw = abi.Hix2Mistral5WideReadNormArgs{
                        .streams_va = rk.scratch.streams.va + @as(u64, hidden_row_off) * S * H * 2,
                        .read_logit_va = rk.w.wide_readout_logit_va,
                        .norm_w_va = 0,
                        .out_va = rk.scratch.x_in.va,
                        .m_tokens = 1,
                        .hidden_size = H,
                        .num_streams = S,
                        .eps = mc0.rms_norm_eps,
                    };
                    try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &wr_raw);
                },
                .from_mtp_stream => {
                    try self.device.submitCopyAsync(
                        rk.q,
                        rk.scratch.x_in.va,
                        rk.scratch.streams.va + @as(u64, hidden_row_off) * H * 2,
                        @as(usize, H) * 2,
                        null,
                    );
                },
            }
        }
        // 2) Gather embed(draft_tok) into final_h[0]
        try self.submitEmbedGather(1, 1, finalHVa);

        for (self.ranks) |*rk| {
            const mw = rk.w.mtp.?;
            const mp = abi.Hix2Mistral5MtpPrepArgs{
                .hidden_va = rk.scratch.x_in.va,
                .embed_va = rk.scratch.final_h.va,
                .norm_h_va = mw.norm_h_va,
                .norm_e_va = mw.norm_e_va,
                .out_va = rk.scratch.mtp_concat.va,
                .m_tokens = 1,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .swap_order = if (mw.swap_order) 1 else 0,
            };
            try self.submitKernel(rk, rk.k.mtp_prep, .{ 1, 2, 1 }, .{ 256, 1, 1 }, &mp);
            try self.submitF16Mat(rk, mw.linear, rk.scratch.mtp_concat.va, rk.scratch.streams.va, 1, false);

            // Standard residual in streams[0..H]
            // shortcut_in = rmsNorm(h_mtp, shortcut_norm)
            if (want_draft) {
                const sc_rn = abi.Hix2Mistral5RmsNormAddArgs{
                    .x_va = rk.scratch.streams.va,
                    .add0_va = 0,
                    .add1_va = 0,
                    .norm_w_va = mw.moe.shortcut_norm_va,
                    .out_res_va = 0,
                    .out_norm_va = rk.scratch.shortcut_in.va,
                    .m_tokens = 1,
                    .hidden_size = H,
                    .eps = mc0.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.rmsnorm_add, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &sc_rn);
            }

            const attn_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va,
                .add0_va = 0,
                .add1_va = 0,
                .norm_w_va = mw.dsa.attn_norm_va,
                .out_res_va = 0,
                .out_norm_va = rk.scratch.x_in.va,
                .m_tokens = 1,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &attn_rn);
            try self.submitDsaAttention(rk, mw.dsa, 0, rk.scratch.x_in.va, &seq_arr, &t_slice, 1, true, true, false, rk.scratch.moe_shared_out.va);
        }
        if (!want_draft) {
            if (active_graph_ent) |ent| {
                try self.finishAndReplayGraph(ent, capture_sink.?, null);
                active_graph_ent = null;
            }
            try self.syncAll();
            return 0;
        }
        try self.allReduceF16(struct {
            fn f(rk: *RankState) u64 {
                return rk.scratch.moe_shared_out.va;
            }
        }.f, H);

        var x_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sc_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sh_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var rt_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            const mw = rk.w.mtp.?;
            const ffn_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va,
                .add0_va = rk.scratch.moe_shared_out.va,
                .add1_va = 0,
                .norm_w_va = mw.moe.ffn_norm_va,
                .out_res_va = rk.scratch.streams.va,
                .out_norm_va = rk.scratch.x_in.va,
                .m_tokens = 1,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &ffn_rn);
            x_in_vas[ri] = rk.scratch.x_in.va;
            sc_in_vas[ri] = rk.scratch.shortcut_in.va;
            sh_out_vas[ri] = rk.scratch.moe_shared_out.va;
            rt_out_vas[ri] = rk.scratch.moe_routed_out.va;
        }
        try self.submitShortcutMoe(0, true, sc_in_vas[0..w], x_in_vas[0..w], 1, sh_out_vas[0..w], rt_out_vas[0..w], false);

        for (self.ranks) |*rk| {
            const mw = rk.w.mtp.?;
            const fin_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va,
                .add0_va = rk.scratch.moe_shared_out.va,
                .add1_va = rk.scratch.moe_routed_out.va,
                .norm_w_va = mw.norm_va,
                .out_res_va = rk.scratch.streams.va,
                .out_norm_va = rk.scratch.final_h.va,
                .m_tokens = 1,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &fin_rn);
            try self.submitLmHead(rk, rk.scratch.final_h.va, rk.scratch.logits.va, 1);
        }
        try self.submitArgmaxStepTokens(1);

        if (active_graph_ent) |ent| {
            try self.finishAndReplayGraph(ent, capture_sink.?, null);
            active_graph_ent = null;
        }

        var out: [1]u32 = undefined;
        try self.syncAndReadArgmaxTokens(1, &out);
        return out[0];
    }

    /// Batched MTP verify/draft forward for `n = 1..8` concurrent sequences.
    /// Reads unnormalized wide readout from `streams[0..total_base_streams_rows]` (populated
    /// by the preceding verify step) or 1-stream MTP outputs (`from_mtp_stream`), runs one
    /// batched `mtp_layers.0` pass over `m_mtp <= 16` tokens (`1..4` per seq), compacts the
    /// final unnormalized MTP residual per seq into `streams[0..n_active]`, and outputs greedy
    /// draft tokens into `out_drafts`.
    pub fn forwardMtpMultiSeq(
        self: *Runner,
        total_base_streams_rows: u32,
        slots: []const *types.SeqSlot,
        mtp_positions: []const u32,
        src_stream_offs: []const u32,
        toks_per_seq: []const []const u32,
        out_drafts: []u32,
        capture_sink: ?*aql_graph.GraphCaptureSink,
    ) !void {
        return self.forwardMtpMultiSeqEx(
            total_base_streams_rows,
            slots,
            mtp_positions,
            src_stream_offs,
            toks_per_seq,
            .from_wide_streams,
            out_drafts,
            capture_sink,
            true,
        );
    }

    pub fn forwardMtpMultiSeqEx(
        self: *Runner,
        total_base_streams_rows: u32,
        slots: []const *types.SeqSlot,
        mtp_positions: []const u32,
        src_stream_offs: []const u32,
        toks_per_seq: []const []const u32,
        hidden_source: types.MtpHiddenSource,
        out_drafts: []u32,
        capture_sink: ?*aql_graph.GraphCaptureSink,
        want_draft: bool,
    ) !void {
        const n_active: usize = slots.len;
        if (n_active == 0) return;
        if (n_active > 8 or total_base_streams_rows > MAX_LOGIT_ROWS) return error.InvalidBatchSize;
        const w = self.ranks.len;
        const mc0 = &self.ranks[0].w.mc;
        const H = mc0.hidden_size;
        const S = mc0.wide_residual_streams;
        if (self.ranks[0].w.mtp == null) return error.MissingMtpWeights;

        var toks_flat: [MAX_LOGIT_ROWS]u32 = undefined;
        var m_mtp: u32 = 0;
        var last_row_offs: [8]u32 = undefined;
        var accept_mask: u16 = 0;
        var contiguous_streams = true;
        var expected_src: u32 = 0;

        var saved_pos: [8]u32 = undefined;
        for (slots, 0..) |sl, k| saved_pos[k] = sl.pos;
        defer for (slots, 0..) |sl, k| {
            sl.pos = saved_pos[k];
        };

        for (slots, toks_per_seq, 0..) |sl, ts, k| {
            const sm: u32 = @intCast(ts.len);
            if (sm == 0 or sm > 4 or m_mtp + sm > MAX_LOGIT_ROWS) return error.InvalidBatchSize;
            @memcpy(toks_flat[m_mtp..][0..sm], ts);
            last_row_offs[k] = m_mtp + sm - 1;
            accept_mask |= (@as(u16, @intCast((sm - 1) & 0x3)) << @intCast(k * 2));
            if (src_stream_offs[k] != expected_src) contiguous_streams = false;
            expected_src += sm;
            m_mtp += sm;
            sl.pos = mtp_positions[k];
            try self.ensureSeqBlocks(sl, mtp_positions[k] + sm);
        }
        if (m_mtp != total_base_streams_rows) contiguous_streams = false;

        for (self.ranks, 0..) |*rk, ri| {
            try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.tok_ids.offset, std.mem.sliceAsBytes(toks_flat[0..m_mtp]));
            for (slots) |sl| {
                const st = &sl.ranks[ri];
                try self.device.copyH2D(rk.arena_kv.buf, st.pos_gpu_va - rk.arena_kv.buf.va, std.mem.asBytes(&sl.pos));
            }
            try writeResolveItemsForRank(rk, slots, toks_per_seq, true);
        }

        var active_graph_ent: ?*GraphEntry = null;
        errdefer if (active_graph_ent != null) self.abortActiveGraphCapture();
        if (capture_sink != null and self.m5_graph_mtp) {
            var h = std.hash.Wyhash.init(0x517cc1b727220a95);
            var max_pos: u32 = 0;
            var any_sparse: u8 = 0;
            h.update(&[_]u8{@backingInt(hidden_source)});
            for (slots, toks_per_seq, 0..) |sl, ts, k| {
                h.update(std.mem.asBytes(&sl.ranks[0].pos_gpu_va));
                h.update(std.mem.asBytes(&src_stream_offs[k]));
                const eff_end = sl.pos + @as(u32, @intCast(ts.len));
                max_pos = @max(max_pos, eff_end);
                const seq_sparse: u8 = if (sparse_bypass.dsaUseSparse(eff_end, mc0.dsa_topk)) 1 else 0;
                const seq_bucket: u32 = if (seq_sparse != 0) @min(self.max_seq_len, std.mem.alignForward(u32, eff_end, 4096)) else 0;
                if (seq_sparse != 0) any_sparse = 1;
                h.update(&[_]u8{ @intCast(ts.len), seq_sparse });
                h.update(std.mem.asBytes(&seq_bucket));
            }
            const idx_bucket: u32 = if (any_sparse != 0) @min(self.max_seq_len, std.mem.alignForward(u32, max_pos, 4096)) else 0;
            const gkey = GraphKey{
                .seq_key = h.final(),
                .n_seqs = @intCast(n_active),
                .m_tokens = m_mtp,
                .sparse_idx = any_sparse,
                .bank_key = total_base_streams_rows | (@as(u32, @backingInt(hidden_source)) << 8) | (@as(u32, @intFromBool(want_draft)) << 16),
                .banked_gdp = 0,
                .num_splits = if (self.m5_dsa_4head) MAX_DSA_SPLITS else 16,
                .idx_bucket = idx_bucket,
                .kind = 3,
                .accept_mask = accept_mask,
            };
            var graph_replayed = false;
            active_graph_ent = try self.prepareGraphOrReplay(gkey, KA_BYTES_MTP_MULTI, capture_sink.?, null, &graph_replayed);
            if (graph_replayed) {
                if (!want_draft) {
                    try self.syncAll();
                    return;
                }
                try self.syncAndReadArgmaxTokens(@intCast(n_active), out_drafts[0..n_active]);
                return;
            }
        }

        for (self.ranks) |*rk| {
            if (hidden_source == .from_mtp_stream) {
                var dst_row: u32 = 0;
                for (toks_per_seq, 0..) |ts, k| {
                    const sm: u32 = @intCast(ts.len);
                    try self.device.submitCopyAsync(
                        rk.q,
                        rk.scratch.mtp_h_scratch.va + @as(u64, dst_row) * H * 2,
                        rk.scratch.streams.va + @as(u64, src_stream_offs[k]) * H * 2,
                        @as(usize, sm) * H * 2,
                        null,
                    );
                    dst_row += sm;
                }
            } else if (contiguous_streams) {
                const wr_cap = abi.Hix2Mistral5WideReadNormArgs{
                    .streams_va = rk.scratch.streams.va,
                    .read_logit_va = rk.w.wide_readout_logit_va,
                    .norm_w_va = 0,
                    .out_va = rk.scratch.mtp_h_scratch.va,
                    .m_tokens = m_mtp,
                    .hidden_size = H,
                    .num_streams = S,
                    .eps = mc0.rms_norm_eps,
                };
                try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ m_mtp, 1, 1 }, .{ 256, 1, 1 }, &wr_cap);
            } else {
                const wr_cap = abi.Hix2Mistral5WideReadNormArgs{
                    .streams_va = rk.scratch.streams.va,
                    .read_logit_va = rk.w.wide_readout_logit_va,
                    .norm_w_va = 0,
                    .out_va = rk.scratch.final_h.va,
                    .m_tokens = total_base_streams_rows,
                    .hidden_size = H,
                    .num_streams = S,
                    .eps = mc0.rms_norm_eps,
                };
                try self.submitKernel(rk, rk.k.wide_read_rmsnorm, .{ total_base_streams_rows, 1, 1 }, .{ 256, 1, 1 }, &wr_cap);
                var dst_row: u32 = 0;
                for (toks_per_seq, 0..) |ts, k| {
                    const sm: u32 = @intCast(ts.len);
                    try self.device.submitCopyAsync(
                        rk.q,
                        rk.scratch.mtp_h_scratch.va + @as(u64, dst_row) * H * 2,
                        rk.scratch.final_h.va + @as(u64, src_stream_offs[k]) * H * 2,
                        @as(usize, sm) * H * 2,
                        null,
                    );
                    dst_row += sm;
                }
            }
        }
        try self.submitEmbedGather(m_mtp, 1, xInVa);

        var x_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sc_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sh_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var rt_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            const mw = rk.w.mtp.?;
            const mp = abi.Hix2Mistral5MtpPrepArgs{
                .hidden_va = rk.scratch.mtp_h_scratch.va,
                .embed_va = rk.scratch.x_in.va,
                .norm_h_va = mw.norm_h_va,
                .norm_e_va = mw.norm_e_va,
                .out_va = rk.scratch.mtp_concat.va,
                .m_tokens = m_mtp,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .swap_order = if (mw.swap_order) 1 else 0,
            };
            try self.submitKernel(rk, rk.k.mtp_prep, .{ m_mtp, 2, 1 }, .{ 256, 1, 1 }, &mp);
            try self.submitF16Mat(rk, mw.linear, rk.scratch.mtp_concat.va, rk.scratch.streams.va, m_mtp, false);

            if (want_draft) {
                const sc_rn = abi.Hix2Mistral5RmsNormAddArgs{
                    .x_va = rk.scratch.streams.va,
                    .add0_va = 0,
                    .add1_va = 0,
                    .norm_w_va = mw.moe.shortcut_norm_va,
                    .out_res_va = 0,
                    .out_norm_va = rk.scratch.shortcut_in.va,
                    .m_tokens = m_mtp,
                    .hidden_size = H,
                    .eps = mc0.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.rmsnorm_add, .{ m_mtp, 1, 1 }, .{ 256, 1, 1 }, &sc_rn);
            }

            const attn_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va,
                .add0_va = 0,
                .add1_va = 0,
                .norm_w_va = mw.dsa.attn_norm_va,
                .out_res_va = 0,
                .out_norm_va = rk.scratch.x_in.va,
                .m_tokens = m_mtp,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ m_mtp, 1, 1 }, .{ 256, 1, 1 }, &attn_rn);
            try self.submitDsaAttention(rk, mw.dsa, 0, rk.scratch.x_in.va, slots, toks_per_seq, m_mtp, true, true, false, rk.scratch.moe_shared_out.va);

            x_in_vas[ri] = rk.scratch.x_in.va;
            sc_in_vas[ri] = rk.scratch.shortcut_in.va;
            sh_out_vas[ri] = rk.scratch.moe_shared_out.va;
            rt_out_vas[ri] = rk.scratch.moe_routed_out.va;
        }
        if (!want_draft) {
            if (active_graph_ent) |ent| {
                try self.finishAndReplayGraph(ent, capture_sink.?, null);
                active_graph_ent = null;
            }
            try self.syncAll();
            return;
        }
        try self.allReduceF16(struct {
            fn f(rk: *RankState) u64 {
                return rk.scratch.moe_shared_out.va;
            }
        }.f, @as(usize, m_mtp) * H);

        for (self.ranks) |*rk| {
            const mw = rk.w.mtp.?;
            const ffn_rn = abi.Hix2Mistral5RmsNormAddArgs{
                .x_va = rk.scratch.streams.va,
                .add0_va = rk.scratch.moe_shared_out.va,
                .add1_va = 0,
                .norm_w_va = mw.moe.ffn_norm_va,
                .out_res_va = rk.scratch.streams.va,
                .out_norm_va = rk.scratch.x_in.va,
                .m_tokens = m_mtp,
                .hidden_size = H,
                .eps = mc0.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rk, rk.k.rmsnorm_add, .{ m_mtp, 1, 1 }, .{ 256, 1, 1 }, &ffn_rn);
        }
        try self.submitShortcutMoe(0, true, sc_in_vas[0..w], x_in_vas[0..w], m_mtp, sh_out_vas[0..w], rt_out_vas[0..w], false);

        for (self.ranks) |*rk| {
            const mw = rk.w.mtp.?;
            for (0..n_active) |si| {
                const src_off = @as(u64, last_row_offs[si]) * H * 2;
                const dst_off = @as(u64, si) * H * 2;
                const fin_rn = abi.Hix2Mistral5RmsNormAddArgs{
                    .x_va = rk.scratch.streams.va + src_off,
                    .add0_va = rk.scratch.moe_shared_out.va + src_off,
                    .add1_va = rk.scratch.moe_routed_out.va + src_off,
                    .norm_w_va = mw.norm_va,
                    .out_res_va = rk.scratch.streams.va + dst_off,
                    .out_norm_va = rk.scratch.final_h.va + dst_off,
                    .m_tokens = 1,
                    .hidden_size = H,
                    .eps = mc0.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.rmsnorm_add, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &fin_rn);
            }
            try self.submitLmHead(rk, rk.scratch.final_h.va, rk.scratch.logits.va, @intCast(n_active));
        }
        try self.submitArgmaxStepTokens(@intCast(n_active));

        if (active_graph_ent) |ent| {
            try self.finishAndReplayGraph(ent, capture_sink.?, null);
            active_graph_ent = null;
        }

        try self.syncAndReadArgmaxTokens(@intCast(n_active), out_drafts[0..n_active]);
    }

    pub fn submitArgmaxStepTokens(self: *Runner, n_sample: u32) !void {
        const w = self.ranks.len;
        const v_loc = self.ranks[0].w.vocab_local;
        if (w == 1) {
            const rk = &self.ranks[0];
            for (0..n_sample) |si| {
                const n_parts: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                const pa = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = rk.scratch.logits.va + @as(u64, si) * v_loc * 4,
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, si) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, si) * 64 * 4,
                    .vocab_size = v_loc,
                    .softcap = 0.0,
                };
                try self.submitKernel(rk, rk.k.argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, &pa);
                const fa = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, si) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, si) * 64 * 4,
                    .out_tok_va = rk.scratch.out_tok.va + @as(u64, si) * 4,
                    .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, si) * 4,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &fa);
            }
            return;
        }

        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var v_offs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            val_vas[ri] = rk.scratch.argmax_tp_val.va;
            idx_vas[ri] = rk.scratch.argmax_tp_idx.va;
            out_vas[ri] = rk.scratch.out_tok.va;
            v_offs[ri] = rk.w.vocab_start;

            const n_parts: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
            for (0..n_sample) |si| {
                const pa = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = rk.scratch.logits.va + @as(u64, si) * v_loc * 4,
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, si) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, si) * 64 * 4,
                    .vocab_size = v_loc,
                    .softcap = 0.0,
                };
                try self.submitKernel(rk, rk.k.argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, &pa);
                const fa = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, si) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, si) * 64 * 4,
                    .out_tok_va = rk.scratch.argmax_tp_idx.va + @as(u64, si) * 4,
                    .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, si) * 4,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try self.submitKernel(rk, rk.k.argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &fa);
            }
        }
        try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_vas[0..w], v_offs[0..w], n_sample, self.tp_queues[0..w], null);
    }

    pub fn syncAndReadArgmaxTokens(self: *Runner, n_sample: u32, out_toks: []u32) !void {
        try self.syncAll();
        try self.unpinAndRebalancePagedExperts();
        try self.device.copyD2H(std.mem.sliceAsBytes(out_toks[0..n_sample]), self.ranks[0].arena_scratch.buf, self.ranks[0].scratch.out_tok.offset);
    }

    pub fn argmaxStepTokens(self: *Runner, n_sample: u32, out_toks: []u32) !void {
        try self.submitArgmaxStepTokens(n_sample);
        try self.syncAndReadArgmaxTokens(n_sample, out_toks);
    }

    /// Reads TP-sharded logits `[vocab_size]` for row `row_idx` to host and samples stochastically.
    pub fn sampleStepTokenHost(
        self: *Runner,
        row_idx: u32,
        sp: util.sampling.SamplingParams,
        rand_u01: f64,
    ) !u32 {
        if (sp.temperature <= 0.0 and sp.top_k != 1 and sp.top_p >= 1.0) {
            var out: [MAX_LOGIT_ROWS]u32 = undefined;
            if (row_idx >= MAX_LOGIT_ROWS) return error.InvalidBatchSize;
            try self.argmaxStepTokens(row_idx + 1, out[0 .. row_idx + 1]);
            return out[row_idx];
        }
        const mc0 = &self.ranks[0].w.mc;
        const v_tot: usize = mc0.vocab_size;
        const v_loc: usize = self.ranks[0].w.vocab_local;
        const full_logits = try self.allocator.alloc(f32, v_tot);
        defer self.allocator.free(full_logits);
        try self.syncAll();
        try self.unpinAndRebalancePagedExperts();
        for (self.ranks) |*rk| {
            const dst = full_logits[rk.w.vocab_start..][0..v_loc];
            const byte_off = rk.scratch.logits.offset + @as(usize, row_idx) * v_loc * 4;
            try self.device.copyD2H(std.mem.sliceAsBytes(dst), rk.arena_scratch.buf, byte_off);
        }
        return util.sampling.sampleFromLogits(full_logits, sp, 0.0, rand_u01);
    }
};

test "mistral5 graph cache LRU eviction bounds main and MTP pools independently" {
    var entries: std.ArrayList(GraphEntry) = .empty;
    defer entries.deinit(std.testing.allocator);

    const base_key = GraphKey{
        .seq_key = 1,
        .n_seqs = 1,
        .m_tokens = 1,
        .sparse_idx = 0,
        .bank_key = 0,
        .banked_gdp = 0,
        .num_splits = 16,
        .idx_bucket = 0,
        .kind = 0,
        .accept_mask = 0,
    };

    try std.testing.expectEqual(@as(?usize, null), selectLruGraphEvictIdx(entries.items, true, false));
    for (0..MAX_CACHED_GRAPHS_MTP) |i| {
        var k = base_key;
        k.kind = 3;
        k.accept_mask = @intCast(i);
        try entries.append(std.testing.allocator, .{
            .key = k,
            .graphs = undefined,
            .n_ranks = 0,
            .last_used = @as(u64, @intCast(i + 10)),
        });
    }
    try entries.append(std.testing.allocator, .{
        .key = base_key,
        .graphs = undefined,
        .n_ranks = 0,
        .last_used = 1, // main pool entry with oldest timestamp must not be chosen for MTP eviction
    });

    // Updating entry 0's last_used makes entry 1 (last_used = 11) the LRU MTP victim.
    entries.items[0].last_used = 999;
    try std.testing.expectEqual(@as(?usize, 1), selectLruGraphEvictIdx(entries.items, true, false));
    try std.testing.expectEqual(@as(?usize, null), selectLruGraphEvictIdx(entries.items, false, false));
    try std.testing.expectEqual(@as(?usize, null), selectLruGraphEvictIdx(entries.items, false, true));
}

fn slicesDisjoint(a: arena_mod.VramSlice, b: arena_mod.VramSlice) bool {
    return (a.offset + a.size <= b.offset) or (b.offset + b.size <= a.offset);
}

test "mistral5 router-first scratch and hoisted prequant buffers are disjoint" {
    var mc = model_config.ModelConfig{
        .hidden_size = 3072,
        .wide_residual_streams = 3,
        .gdp_n_v_heads = 24,
        .num_attention_heads = 24,
        .head_dim = 128,
        .num_experts_per_tok = 8,
        .intermediate_size = 1024,
        .d_rel = 1024,
        .shared_expert_intermediate_size = 1024,
        .moe_latent_dim = 768,
        .n_routed_experts = 128,
        .dsa_n_heads = 8,
        .dsa_head_dim = 128,
        .dsa_topk = 2048,
        .vocab_size = 32768,
    };
    var arena = Arena.initFromBuf(.{
        .va = 0x1000_0000,
        .size = 512 * 1024 * 1024,
        .handle = 0,
        .host_ptr = null,
        .kind = .device_cached,
        .dev_idx = 0,
    });
    const max_m: u32 = 64;
    const sc = try Scratch.init(&arena, &mc, max_m, 4096, 2);

    // Router outputs must not alias shared_expert / routed_down / hoisted prequant scratch.
    const router_bufs = [_]arena_mod.VramSlice{ sc.moe_gate_logits, sc.moe_ids, sc.moe_wts };
    const pre_bufs = [_]arena_mod.VramSlice{ sc.ffn_h, sc.x_i8, sc.x_sc, sc.moe_latent, sc.moe_in_i8, sc.moe_in_sc, sc.moe_wave_ids };
    for (router_bufs) |rb| {
        for (pre_bufs) |pb| {
            try std.testing.expect(slicesDisjoint(rb, pb));
        }
    }
    // Hoisted w1 prequant buffer must not alias w2's clamped_relu2_fwht scratch (`x_i8`/`x_sc`).
    try std.testing.expect(slicesDisjoint(sc.moe_in_i8, sc.x_i8));
    try std.testing.expect(slicesDisjoint(sc.moe_in_i8, sc.x_sc));
    try std.testing.expect(slicesDisjoint(sc.moe_in_sc, sc.x_i8));
    try std.testing.expect(slicesDisjoint(sc.moe_in_sc, sc.x_sc));
    // Batched wave IDs buffer holds MAX_BATCHED_MOE_WAVES full wave masks.
    try std.testing.expectEqual(@as(usize, MAX_BATCHED_MOE_WAVES) * max_m * mc.num_experts_per_tok * 4, sc.moe_wave_ids.size);
    try std.testing.expect(slicesDisjoint(sc.moe_wave_ids, sc.moe_in_i8));
    try std.testing.expect(slicesDisjoint(sc.moe_wave_ids, sc.moe_in_sc));
}

test "mistral5 cid2 and cid5 uniform and mixed expert bank kernel planning" {
    var d_cid5 = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    d_cid5.flags = abi.HIX2_HI2V6_FLAG_SOA;
    d_cid5.uniform_cid = 5;
    var d_cid2 = d_cid5;
    d_cid2.uniform_cid = 2;
    var d_cid9 = d_cid5;
    d_cid9.uniform_cid = 9;

    try std.testing.expectEqual(@as(?i32, 5), weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid5, d_cid5 }));
    try std.testing.expectEqual(@as(?i32, 2), weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid2, d_cid2 }));
    try std.testing.expectEqual(@as(?i32, null), weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid5, d_cid2 }));

    const MockBankEx = struct {
        w1_rows_local: u32 = 1024,
        w2_rows: u32 = 768,
        w1_all_soa: bool = true,
        w2_all_soa: bool = true,
        w1_all_cid18_soa_no_cb3: bool = false,
        w2_all_cid18_soa_no_cb3: bool = false,
        w1_uniform_soa_cid: ?i32,
        w2_uniform_soa_cid: ?i32,
    };

    const full_avail = Hi2MoeKernelAvail{
        .has_cid18_grouped = true,
        .has_cid18_bm64 = true,
        .has_cid2_grouped = true,
        .has_cid2_bm64 = true,
        .has_cid5_grouped = true,
        .has_cid5_bm64 = true,
    };

    // Mixed fast banks: w1=cid5 (2.75 bpw), w2=cid2 (2.5 bpw) -> both use fast decode & bn128 prefill!
    const p_c5_c2 = planHi2MoeKernelsEx(MockBankEx{
        .w1_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid5, d_cid5 }),
        .w2_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid2, d_cid2 }),
    }, true, true, full_avail, 512);
    try std.testing.expectEqual(Hi2FastCid.cid5, p_c5_c2.w1_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.cid2, p_c5_c2.w2_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.cid5, p_c5_c2.w1_bm_cid);
    try std.testing.expectEqual(Hi2FastCid.cid2, p_c5_c2.w2_bm_cid);
    try std.testing.expect(p_c5_c2.use_bn128);
    try std.testing.expect(!p_c5_c2.use_cid18_bn128);

    // Non-RDNA2 targets (e.g. RDNA3/gfx1100) also enable fast SoA decode and bn128 prefill paths.
    const p_rdna3 = planHi2MoeKernelsEx(MockBankEx{
        .w1_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid5, d_cid5 }),
        .w2_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid2, d_cid2 }),
    }, true, false, full_avail, 512);
    try std.testing.expectEqual(Hi2FastCid.cid5, p_rdna3.w1_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.cid2, p_rdna3.w2_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.cid5, p_rdna3.w1_bm_cid);
    try std.testing.expectEqual(Hi2FastCid.cid2, p_rdna3.w2_bm_cid);
    try std.testing.expect(p_rdna3.use_bn128);

    // GEMV toggle disabled (HIX2_M5_CID18_GEMV=0) still preserves w*_bm_cid when BN128 prefill is enabled.
    const p_nogemv = planHi2MoeKernelsEx(MockBankEx{
        .w1_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid5, d_cid5 }),
        .w2_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid2, d_cid2 }),
    }, false, true, full_avail, 512);
    try std.testing.expectEqual(Hi2FastCid.none, p_nogemv.w1_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.none, p_nogemv.w2_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.cid5, p_nogemv.w1_bm_cid);
    try std.testing.expectEqual(Hi2FastCid.cid2, p_nogemv.w2_bm_cid);
    try std.testing.expect(p_nogemv.use_bn128);

    // Mixed bank inside w1 (cid5 + cid2): falls back to generic grouped & bm64 prefill while w2 keeps cid2!
    const p_mix_w1 = planHi2MoeKernelsEx(MockBankEx{
        .w1_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid5, d_cid2 }),
        .w2_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid2, d_cid2 }),
    }, true, true, full_avail, 512);
    try std.testing.expectEqual(Hi2FastCid.none, p_mix_w1.w1_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.cid2, p_mix_w1.w2_fast_cid);
    try std.testing.expect(!p_mix_w1.use_bn128);

    // cid9 is not a fast-decoded SoA codec yet -> clean fallback to generic.
    const p_cid9 = planHi2MoeKernelsEx(MockBankEx{
        .w1_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid9, d_cid9 }),
        .w2_uniform_soa_cid = weights.hi2V6UniformSoaNoCb3Cid(&.{ d_cid9, d_cid9 }),
    }, true, true, full_avail, 512);
    try std.testing.expectEqual(Hi2FastCid.none, p_cid9.w1_fast_cid);
    try std.testing.expectEqual(Hi2FastCid.none, p_cid9.w2_fast_cid);
    try std.testing.expect(!p_cid9.use_bn128);
}

test "mistral5 mixed expert banks fall back to generic grouped and gemm decoders" {
    var d_cid18 = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    d_cid18.flags = abi.HIX2_HI2V6_FLAG_SOA;
    d_cid18.uniform_cid = 18;
    var d_other_cid = d_cid18;
    d_other_cid.uniform_cid = 2;
    var d_cb3 = d_cid18;
    d_cb3.flags |= abi.HIX2_HI2V6_FLAG_HAS_CB3;
    var d_non_soa = d_cid18;
    d_non_soa.flags &= ~abi.HIX2_HI2V6_FLAG_SOA;

    const uniform_descs = [_]abi.Hix2Hi2V6Desc{ d_cid18, d_cid18 };
    const mixed_cid_descs = [_]abi.Hix2Hi2V6Desc{ d_cid18, d_other_cid };
    const mixed_cb3_descs = [_]abi.Hix2Hi2V6Desc{ d_cid18, d_cb3 };
    const mixed_layout_descs = [_]abi.Hix2Hi2V6Desc{ d_cid18, d_non_soa };

    try std.testing.expect(weights.hi2V6AllDescsSoa(&uniform_descs));
    try std.testing.expect(weights.hi2V6AllDescsCid18SoaNoCb3(&uniform_descs));
    try std.testing.expect(!weights.hi2V6AllDescsCid18SoaNoCb3(&mixed_cid_descs));
    try std.testing.expect(!weights.hi2V6AllDescsCid18SoaNoCb3(&mixed_cb3_descs));
    try std.testing.expect(weights.hi2V6AllDescsSoa(&mixed_cb3_descs));
    try std.testing.expect(!weights.hi2V6AllDescsSoa(&mixed_layout_descs));
    try std.testing.expect(!weights.hi2V6AllDescsCid18SoaNoCb3(&mixed_layout_descs));

    const MockBank = struct {
        w1_rows_local: u32 = 1024,
        w2_rows: u32 = 768,
        w1_all_soa: bool,
        w2_all_soa: bool,
        w1_all_cid18_soa_no_cb3: bool,
        w2_all_cid18_soa_no_cb3: bool,
    };

    const p_uni = planHi2MoeKernels(MockBank{
        .w1_all_soa = weights.hi2V6AllDescsSoa(&uniform_descs),
        .w2_all_soa = weights.hi2V6AllDescsSoa(&uniform_descs),
        .w1_all_cid18_soa_no_cb3 = weights.hi2V6AllDescsCid18SoaNoCb3(&uniform_descs),
        .w2_all_cid18_soa_no_cb3 = weights.hi2V6AllDescsCid18SoaNoCb3(&uniform_descs),
    }, true, true, true, true, 512);
    try std.testing.expect(p_uni.w1_cid18 and p_uni.w2_cid18 and p_uni.use_cid18_bn128);
    try std.testing.expectEqual(@as(u32, 128), p_uni.w1_blk);
    try std.testing.expectEqual(@as(u32, 128), p_uni.w2_blk);

    // W1 uniform CID18 SoA, W2 mixed CB3 (expert 0 clean, expert 1 HAS_CB3): W2 must fall back to generic!
    const p_mix_w2 = planHi2MoeKernels(MockBank{
        .w1_all_soa = weights.hi2V6AllDescsSoa(&uniform_descs),
        .w2_all_soa = weights.hi2V6AllDescsSoa(&mixed_cb3_descs),
        .w1_all_cid18_soa_no_cb3 = weights.hi2V6AllDescsCid18SoaNoCb3(&uniform_descs),
        .w2_all_cid18_soa_no_cb3 = weights.hi2V6AllDescsCid18SoaNoCb3(&mixed_cb3_descs),
    }, true, true, true, true, 512);
    try std.testing.expect(p_mix_w2.w1_cid18);
    try std.testing.expect(!p_mix_w2.w2_cid18);
    try std.testing.expect(!p_mix_w2.use_cid18_bn128);

    // W1 mixed non-SoA (expert 0 SoA CID18, expert 1 non-SoA): must fall back to generic AND blk=256!
    const p_mix_w1 = planHi2MoeKernels(MockBank{
        .w1_all_soa = weights.hi2V6AllDescsSoa(&mixed_layout_descs),
        .w2_all_soa = weights.hi2V6AllDescsSoa(&uniform_descs),
        .w1_all_cid18_soa_no_cb3 = weights.hi2V6AllDescsCid18SoaNoCb3(&mixed_layout_descs),
        .w2_all_cid18_soa_no_cb3 = weights.hi2V6AllDescsCid18SoaNoCb3(&uniform_descs),
    }, true, true, true, true, 512);
    try std.testing.expect(!p_mix_w1.w1_cid18);
    try std.testing.expectEqual(@as(u32, 256), p_mix_w1.w1_blk);
    try std.testing.expect(!p_mix_w1.use_cid18_bn128);
}

test "mistral5 rewindSeqBlocks frees unshared trailing blocks while preserving radix-pinned blocks" {
    const allocator = std.testing.allocator;
    var free_blocks = std.ArrayList(u32).empty;
    defer free_blocks.deinit(allocator);
    try free_blocks.ensureTotalCapacity(allocator, 8);
    const refs = try allocator.alloc(u32, 8);
    defer allocator.free(refs);
    @memset(refs, 0);

    // Block 0 pinned by radix + active slot (ref=2); blocks 1, 2, 3 owned solely by slot (ref=1).
    refs[0] = 2;
    refs[1] = 1;
    refs[2] = 1;
    refs[3] = 1;

    var slot = types.SeqSlot{};
    defer slot.blocks.deinit(allocator);
    try slot.blocks.appendSlice(allocator, &.{ 0, 1, 2, 3 });
    slot.uploaded_blocks = 4;

    // Rewind from 4 blocks (e.g. pos 52 with K=3 verify) down to 2 blocks (committed_end_pos = 31).
    Runner.rewindSeqBlocksState(256, 8, &free_blocks, refs, &slot, 31);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, slot.blocks.items);
    try std.testing.expectEqual(@as(u32, 2), slot.uploaded_blocks);
    try std.testing.expectEqual(@as(u32, 0), refs[2]);
    try std.testing.expectEqual(@as(u32, 0), refs[3]);
    try std.testing.expectEqual(@as(usize, 2), free_blocks.items.len);

    // Rewinding past a shared block stops before releasing shared ref_count > 1.
    Runner.rewindSeqBlocksState(256, 8, &free_blocks, refs, &slot, 0);
    try std.testing.expectEqualSlices(u32, &.{0}, slot.blocks.items);
    try std.testing.expectEqual(@as(u32, 1), slot.uploaded_blocks);
    try std.testing.expectEqual(@as(u32, 2), refs[0]);
    try std.testing.expectEqual(@as(u32, 0), refs[1]);
    try std.testing.expectEqual(@as(usize, 3), free_blocks.items.len);
}

test "mistral5 GraphKey accept_mask and computeSeqAndBankKey distinguish 4-bank multi-step states" {
    var s0 = types.SeqSlot{ .pos = 10, .active_bank = 0 };
    s0.ranks[0].pos_gpu_va = 0x1000;
    var s1 = types.SeqSlot{ .pos = 10, .active_bank = 2 };
    s1.ranks[0].pos_gpu_va = 0x1000;
    var s2 = types.SeqSlot{ .pos = 10, .active_bank = 3 };
    s2.ranks[0].pos_gpu_va = 0x1000;

    const tok4 = [_]u32{ 1, 2, 3, 4 };
    const seqs0 = [_]*types.SeqSlot{&s0};
    const seqs1 = [_]*types.SeqSlot{&s1};
    const seqs2 = [_]*types.SeqSlot{&s2};
    const tps = [_][]const u32{&tok4};

    const k0 = computeSeqAndBankKey(&seqs0, &tps, 2048, 4096);
    const k1 = computeSeqAndBankKey(&seqs1, &tps, 2048, 4096);
    const k2 = computeSeqAndBankKey(&seqs2, &tps, 2048, 4096);
    try std.testing.expect(k0.bank_key != k1.bank_key);
    try std.testing.expect(k1.bank_key != k2.bank_key);
    try std.testing.expect(k0.bank_key != k2.bank_key);

    // Variable per-sequence token counts (e.g. [2, 4] vs [3, 3]) with identical total m=6
    // must produce distinct main GraphKey seq_keys while [2, 4] == [2, 4].
    const tok2 = [_]u32{ 1, 2 };
    const tok3a = [_]u32{ 1, 2, 3 };
    const tok3b = [_]u32{ 4, 5, 6 };
    const seqs_pair = [_]*types.SeqSlot{ &s0, &s1 };
    const tps_24_a = [_][]const u32{ &tok2, &tok4 };
    const tps_24_b = [_][]const u32{ &tok2, &tok4 };
    const tps_33 = [_][]const u32{ &tok3a, &tok3b };
    const km_24_a = computeSeqAndBankKey(&seqs_pair, &tps_24_a, 2048, 4096);
    const km_24_b = computeSeqAndBankKey(&seqs_pair, &tps_24_b, 2048, 4096);
    const km_33 = computeSeqAndBankKey(&seqs_pair, &tps_33, 2048, 4096);
    try std.testing.expectEqual(km_24_a.seq_key, km_24_b.seq_key);
    try std.testing.expect(km_24_a.seq_key != km_33.seq_key);

    // 8 sequences with sm in 1..4 pack into 16 bits of GraphKey.accept_mask without collision.
    var mask: u16 = 0;
    const sms = [_]u32{ 4, 3, 2, 1, 4, 2, 3, 1 };
    for (sms, 0..) |sm, idx| {
        mask |= (@as(u16, @intCast((sm - 1) & 0x3)) << @intCast(idx * 2));
    }
    for (sms, 0..) |sm, idx| {
        const got = ((mask >> @intCast(idx * 2)) & 0x3) + 1;
        try std.testing.expectEqual(sm, got);
    }
}

test "mistral5 selectV6DenseBn128Kernel handles generic non-SoA, cid9, and blk_k bounds" {
    var k: types.Kernels = undefined;
    const mk = struct {
        fn d(id: u64) hal.KernelDesc {
            return .{
                .module_idx = 0,
                .symbol_ptr = id,
                .kernarg_size = 0,
                .group_segment_size = 0,
                .private_segment_size = 0,
                .hidden_offset = null,
            };
        }
    };
    k.v6_gemm_a8_bm64_bn128 = mk.d(1);
    k.v6_gemm_a8_bm64_bn128_plain8 = mk.d(2);
    k.v6_gemm_a8_bm64_bn128_cid9 = mk.d(3);
    k.v6_gemm_a8_bm64_bn128_cid2 = mk.d(4);
    k.v6_gemm_a8_bm64_bn128_cid5 = mk.d(5);
    k.v6_gemm_a8_bm64_bn128_cid18 = mk.d(6);
    k.v6_gemm_a8_bm32_bn128 = mk.d(7);
    k.v6_gemm_a8_bm32_bn128_plain8 = mk.d(8);
    k.v6_gemm_a8_bm32_bn128_cid9 = mk.d(9);

    var d0 = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    d0.r_total = 3072;
    d0.blk_k = 128;
    d0.flags = abi.HIX2_HI2V6_FLAG_SOA;
    d0.uniform_cid = 9;

    const cid9_64 = selectV6DenseBn128Kernel(&k, &d0, 64, false).?;
    try std.testing.expectEqual(@as(u64, 3), cid9_64.kern.symbol_ptr);
    try std.testing.expectEqual(@as(u32, 64), cid9_64.bm);
    try std.testing.expectEqual(@as(u32, 256), cid9_64.nt);

    const cid9_24 = selectV6DenseBn128Kernel(&k, &d0, 24, false).?;
    try std.testing.expectEqual(@as(u64, 9), cid9_24.kern.symbol_ptr);
    try std.testing.expectEqual(@as(u32, 32), cid9_24.bm);
    try std.testing.expectEqual(@as(u32, 128), cid9_24.nt);

    var d_non_soa = d0;
    d_non_soa.flags = abi.HIX2_HI2V6_FLAG_HAS_CB3;
    const gen_64 = selectV6DenseBn128Kernel(&k, &d_non_soa, 48, false).?;
    try std.testing.expectEqual(@as(u64, 1), gen_64.kern.symbol_ptr);
    const gen_20 = selectV6DenseBn128Kernel(&k, &d_non_soa, 20, false).?;
    try std.testing.expectEqual(@as(u64, 7), gen_20.kern.symbol_ptr);

    // Unsupported blk_k (e.g. 64) falls back cleanly to BM64/BM16.
    var d_blk64 = d_non_soa;
    d_blk64.blk_k = 64;
    try std.testing.expectEqual(@as(?Mistral5Bn128Sel, null), selectV6DenseBn128Kernel(&k, &d_blk64, 64, false));

    // Odd SoA cid (e.g. cid=12) falls back on bm32.
    var d_cid12 = d0;
    d_cid12.uniform_cid = 12;
    try std.testing.expectEqual(@as(?Mistral5Bn128Sel, null), selectV6DenseBn128Kernel(&k, &d_cid12, 24, false));
}

test "mistral5 shouldObserveShadowStep gates real shadow telemetry cleanly" {
    try std.testing.expect(Runner.shouldObserveShadowStep(.shadow_observe, 1, 1, 512));
    try std.testing.expect(Runner.shouldObserveShadowStep(.shadow_observe, 1, 512, 512));
    try std.testing.expect(Runner.shouldObserveShadowStep(.shadow_observe, 2, 2, 512));
    try std.testing.expect(Runner.shouldObserveShadowStep(.shadow_observe, 4, 16, 512));
    try std.testing.expect(!Runner.shouldObserveShadowStep(.shadow_observe, 0, 1, 512));
    try std.testing.expect(!Runner.shouldObserveShadowStep(.shadow_observe, 1, 0, 512));
    try std.testing.expect(!Runner.shouldObserveShadowStep(.shadow_observe, 1, 513, 512));
    try std.testing.expect(!Runner.shouldObserveShadowStep(.shadow_observe, 2, 513, 512));
    try std.testing.expect(!Runner.shouldObserveShadowStep(.active_fuse, 1, 1, 512));
    try std.testing.expect(!Runner.shouldObserveShadowStep(.off, 1, 1, 512));
}

test "mistral5 aggregateShardSalience matches full-vocab salience across TP=2 shards" {
    const cfg = kv_o1_mod.KvO1Config{
        .num_layers = 9,
        .num_kv_heads = 1,
        .head_dim_k = 256,
        .head_dim_v = 256,
        .w_surprisal = 1.0,
        .w_fork = 0.7,
        .w_ext = 0.9,
        .ema_alpha = 0.1,
        .eps = 1e-6,
    };
    // Full vocab split across 2 TP shards with a tight top-1/top-2 fork straddling the shard boundary.
    const logits = [_]f32{ -1.2, 6.45, 0.3, -2.5, 6.5, 2.1, -0.8, 0.4 };
    var h_ema_full: f32 = 1.2;
    const ref = kv_o1_mod.salienceScoreCpu(&logits, null, &h_ema_full, 0.0, cfg.w_surprisal, cfg.w_fork, cfg.w_ext, cfg.ema_alpha, cfg.eps, false);

    // Compute per-shard (m1, m2, lse, top1_id) exactly as submitScoreSalience + logits readback do.
    var h_ema_tp: f32 = 1.2;
    var shards: [2]Runner.ShardSalienceStats = undefined;
    for (0..2) |r| {
        const s = logits[r * 4 ..][0..4];
        var dummy_ema: f32 = 0.0;
        const sr = kv_o1_mod.salienceScoreCpu(s, null, &dummy_ema, 0.0, cfg.w_surprisal, cfg.w_fork, cfg.w_ext, cfg.ema_alpha, cfg.eps, true);
        const m1 = s[sr.top1_id];
        shards[r] = .{
            .m1 = m1,
            .m2 = m1 - sr.margin,
            .lse = m1 + sr.surprisal,
            .global_top1_id = @intCast(r * 4 + sr.top1_id),
        };
    }
    const agg = Runner.aggregateShardSalience(&shards, &h_ema_tp, cfg);
    try std.testing.expectEqual(ref.top1_id, agg.top1_id);
    try std.testing.expect(agg.salience > 0.0);
    try std.testing.expectApproxEqAbs(ref.surprisal, agg.surprisal, 1e-5);
    try std.testing.expectApproxEqAbs(ref.margin, agg.margin, 1e-5);
    try std.testing.expectApproxEqAbs(ref.salience, agg.salience, 1e-5);
    try std.testing.expectApproxEqAbs(h_ema_full, h_ema_tp, 1e-5);
}

test "mistral5 KirKvO1 multi-chunk prefill pins rare needle block over repeated filler" {
    const alloc = std.testing.allocator;
    const opts = kv_o1_mod.KvO1EngineOptions.fromBudget(.active_fuse, 256); // 16 blocks: sink=4, pinned=4, window=8
    var t0 = try kv_o1_mod.KvO1Tier0Tracker.init(alloc, opts.tier0BlockSplit(), 4);
    defer t0.deinit();

    const filler_period: u32 = 32;
    const total_chunks: usize = 12; // 768 tokens (48 blocks)
    const chunk_len: usize = 64;
    const needle_chunk: usize = 5;
    const needle_pos: u64 = needle_chunk * chunk_len + 16;
    var chunk_buf: [chunk_len]u32 = undefined;

    for (0..total_chunks) |ci| {
        for (0..chunk_len) |ti| {
            const pos = ci * chunk_len + ti;
            if (ci == needle_chunk and ti >= 16 and ti < 32) {
                chunk_buf[ti] = @intCast(70_000 + ti);
            } else {
                chunk_buf[ti] = @intCast(200 + (pos % filler_period));
            }
        }
        const last_sal: f32 = if (ci + 1 == total_chunks) 0.5 else 0.0;
        t0.advanceChunkWithPromptSalience(@intCast(ci * chunk_len), &chunk_buf, last_sal);
        while (t0.planEviction(1.5)) |plan| {
            try std.testing.expect(!plan.salient_evicted);
            t0.commitEviction(plan);
        }
    }
    try std.testing.expect(t0.containsTokenPos(0));
    try std.testing.expect(t0.containsTokenPos(needle_pos));
    try std.testing.expect(t0.containsTokenPos(total_chunks * chunk_len - 1));
    try std.testing.expect(t0.verifyHeapInvariant());
}

pub const Fitq2DenseSplitKPlan = struct {
    bm: u32,
    bn: u32,
    use_bn128: bool,
    split_k: u32,
    can_fuse_unrot: bool,
    fuse_bm64_bn128_unrot: bool,
};

pub fn chooseFitq2Bm16SmallMSplitK(
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    const blk_k: u32 = abi.HIX2_FITQ_A8_BLOCK_SIZE;
    const n_kb: u32 = k_cols / blk_k;
    if (n_kb < 4 or k_cols < 512) return 1;
    const ctas: u32 = (r_total + 127) / 128;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (ctas == 0 or ctas >= eff_cu) return 1;
    const target_ctas: u32 = eff_cu * 8;
    var max_sk: u32 = 1;
    while (max_sk * 2 <= 16 and ctas * max_sk * 2 <= target_ctas) {
        max_sk *= 2;
    }
    var sk: u32 = max_sk;
    while (sk > 1) : (sk /= 2) {
        if (n_kb >= sk and @as(usize, sk) * @as(usize, m_tokens) * @as(usize, r_total) <= max_partial_elems) {
            return sk;
        }
    }
    return 1;
}

pub fn chooseFitq2DenseSplitK(
    bm: u32,
    bn: u32,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    const blk_k: u32 = abi.HIX2_FITQ_A8_BLOCK_SIZE;
    const n_kb: u32 = k_cols / blk_k;
    if (n_kb < 4 or k_cols < 512) return 1;
    const gx: u32 = (m_tokens + bm - 1) / bm;
    const g_r: u32 = (r_total + bn - 1) / bn;
    const ctas: u32 = gx * g_r;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (ctas == 0 or ctas >= eff_cu) return 1;
    const target_ctas: u32 = eff_cu * 2;
    var max_sk: u32 = 1;
    while (max_sk * 2 <= 8 and ctas * max_sk * 2 <= target_ctas) {
        max_sk *= 2;
    }
    var sk: u32 = max_sk;
    while (sk > 1) : (sk /= 2) {
        if (n_kb >= sk * 2 and @as(usize, sk) * @as(usize, m_tokens) * @as(usize, r_total) <= max_partial_elems) {
            return sk;
        }
    }
    return 1;
}

pub fn planFitq2DenseDispatch(
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    rot_out: u32,
    has_bm64_bn128: bool,
    cu_count: u32,
    max_partial_elems: usize,
) Fitq2DenseSplitKPlan {
    return planFitq2DenseDispatchForArch(m_tokens, r_total, k_cols, rot_out, has_bm64_bn128, cu_count, max_partial_elems, false);
}

pub fn planFitq2DenseDispatchForArch(
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    rot_out: u32,
    has_bm64_bn128: bool,
    cu_count: u32,
    max_partial_elems: usize,
    allow_bm16_sk16: bool,
) Fitq2DenseSplitKPlan {
    const is_bm16 = (m_tokens <= 16);
    const is_bm64 = (m_tokens > 32);
    const use_bn128 = is_bm64 and has_bm64_bn128 and r_total >= 128 and (r_total & 127) == 0;
    const bm: u32 = if (is_bm16) 16 else if (is_bm64) 64 else 32;
    const bn: u32 = if (is_bm16 or use_bn128) 128 else 64;
    const sk = if (allow_bm16_sk16 and is_bm16 and m_tokens <= 4)
        chooseFitq2Bm16SmallMSplitK(m_tokens, r_total, k_cols, cu_count, max_partial_elems)
    else
        chooseFitq2DenseSplitK(bm, bn, m_tokens, r_total, k_cols, cu_count, max_partial_elems);
    const can_fuse_unrot = rot_out == 128 and (r_total & 127) == 0 and (r_total & 3) == 0;
    const fuse_bm64_bn128_unrot = (sk == 1) and !is_bm16 and use_bn128 and can_fuse_unrot;
    return .{
        .bm = bm,
        .bn = bn,
        .use_bn128 = use_bn128,
        .split_k = sk,
        .can_fuse_unrot = can_fuse_unrot,
        .fuse_bm64_bn128_unrot = fuse_bm64_bn128_unrot,
    };
}

test "mistral5 FITQ2 dense split_k and splitk_reduce_unrot dispatch planning" {
    const max_elems: usize = 1024 * 1024; // 4 MiB gemm_partial (f32)

    // Small-M dense projection with few CTAs triggers split_k + fused splitk_reduce_unrot.
    const p_bm16 = planFitq2DenseDispatch(16, 2048, 4096, 128, true, 72, max_elems);
    try std.testing.expectEqual(@as(u32, 16), p_bm16.bm);
    try std.testing.expectEqual(@as(u32, 128), p_bm16.bn);
    try std.testing.expect(!p_bm16.use_bn128);
    try std.testing.expectEqual(@as(u32, 8), p_bm16.split_k);
    try std.testing.expect(p_bm16.can_fuse_unrot);
    try std.testing.expect(!p_bm16.fuse_bm64_bn128_unrot);

    // Medium M=64, r=2048, k=4096 with bm64_bn128 (ctas=16 < 72): 8*64*2048 == 1M elems fits -> split_k=8.
    const p_bm64_sk = planFitq2DenseDispatch(64, 2048, 4096, 128, true, 72, max_elems);
    try std.testing.expectEqual(@as(u32, 64), p_bm64_sk.bm);
    try std.testing.expectEqual(@as(u32, 128), p_bm64_sk.bn);
    try std.testing.expect(p_bm64_sk.use_bn128);
    try std.testing.expectEqual(@as(u32, 8), p_bm64_sk.split_k);
    try std.testing.expect(p_bm64_sk.can_fuse_unrot);
    try std.testing.expect(!p_bm64_sk.fuse_bm64_bn128_unrot);

    // M=128, r=2048, k=4096 (ctas=32 < 72): split_k=8 exceeds 1M elems -> capped at 4.
    const p_bm64_cap = planFitq2DenseDispatch(128, 2048, 4096, 128, true, 72, max_elems);
    try std.testing.expectEqual(@as(u32, 64), p_bm64_cap.bm);
    try std.testing.expectEqual(@as(u32, 128), p_bm64_cap.bn);
    try std.testing.expect(p_bm64_cap.use_bn128);
    try std.testing.expectEqual(@as(u32, 4), p_bm64_cap.split_k);
    try std.testing.expect(p_bm64_cap.can_fuse_unrot);
    try std.testing.expect(!p_bm64_cap.fuse_bm64_bn128_unrot);

    // Saturated grid (ctas >= cu_count): split_k=1, fuses unrot directly into bm64_bn128 epilogue.
    const p_sat = planFitq2DenseDispatch(512, 2048, 4096, 128, true, 72, max_elems);
    try std.testing.expectEqual(@as(u32, 1), p_sat.split_k);
    try std.testing.expect(p_sat.fuse_bm64_bn128_unrot);

    // No rot_out (rot_out=1): uses plain splitk_reduce instead of splitk_reduce_unrot.
    const p_no_rot = planFitq2DenseDispatch(32, 2048, 4096, 1, true, 72, max_elems);
    try std.testing.expectEqual(@as(u32, 32), p_no_rot.bm);
    try std.testing.expectEqual(@as(u32, 64), p_no_rot.bn);
    try std.testing.expectEqual(@as(u32, 4), p_no_rot.split_k);
    try std.testing.expect(!p_no_rot.can_fuse_unrot);

    // Short K (< 512) or tight partial budget falls back to split_k=1.
    try std.testing.expectEqual(@as(u32, 1), chooseFitq2DenseSplitK(16, 128, 16, 2048, 256, 72, max_elems));
    try std.testing.expectEqual(@as(u32, 1), chooseFitq2DenseSplitK(16, 128, 16, 2048, 4096, 72, 16 * 2048));
}

test "Mistral5 shouldPrefetchNextLayer enables single-seq decode and MTP verify only" {
    for (1..1 + types.MAX_MTP_K + 1) |m| {
        const mt: u32 = @intCast(m);
        try std.testing.expect(Runner.shouldPrefetchNextLayer(true, true, mt));
        try std.testing.expect(!Runner.shouldPrefetchNextLayer(true, false, mt));
        try std.testing.expect(!Runner.shouldPrefetchNextLayer(false, true, mt));
    }
    try std.testing.expect(!Runner.shouldPrefetchNextLayer(true, true, 0));
    try std.testing.expect(!Runner.shouldPrefetchNextLayer(true, true, 2 + types.MAX_MTP_K));
}
