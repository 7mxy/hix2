//! Wave K3a — Tier 1 shared core & quant kernels defined once in `tools/kir/ir/`.
//!
//! Each builder lowers deterministically to:
//!   - AMD Wave32 HIP C++ (`emit_hip.zig`, both integrated and standalone copy-ready)
//!   - Apple Metal 4 SIMD32 MSL (`emit_metal.zig`)
//!   - Vulkan SPIR-V 1.6 (`emit_spirv.zig`, zero-ROCm, `spirv-val` clean)
//!
//! Tier 2 boundary (strictly out of scope — never lift here):
//!   - Persistent megakernels (`qwen4_megakernel`, `qwen4_mtp_megakernel`, `dsv41_megakernel`)
//!   - Register-tight 128-VGPR / occupancy-ratchet kernels (`verify_lm_slice`, `verify_mega`,
//!     hand-scheduled `bm64_512t`, `gfx1102` spill-tuned paths)
//!   - Apple `apple10` M5U native FMA / NAX `matmul2d` overrides

const std = @import("std");
const ast = @import("ast.zig");

/// `HIX2_HASH_MUL` from `abi/common/hix2_quant_abi.h` (bit-exact Rademacher sign hash).
pub const hix2_hash_mul: u32 = 2654435761;

/// FP32 `-inf` bit pattern matching `hix2_grammar_mask_f32`.
pub const f32_neg_inf_bits: u32 = 0xFF80_0000;

/// Exact `1 / sqrt(128)` normalization factor matching `hix2_fwht.h:52`.
pub const inv_sqrt128: f32 = 0.08838834764831845;

/// Vectorized 16-byte (`uint4`) device copy with scalar `u32` tail.
/// Matches `hix2_copy_bytes_u32` semantics (requires 16-byte aligned `src`/`dst`).
/// One `uint4` per global thread (zero overlap across CTAs; `ast.loop` requires constant step).
/// Grid: (max(ceil(count_u32 / 4 / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildCopyBytesU32(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "copy_bytes_u32", block_threads);
    errdefer b.deinit();

    const p_src = try b.addParam("src", .ptr_const, .u32);
    const p_dst = try b.addParam("dst", .ptr_mut, .u32);
    const p_count = try b.addParam("count_u32", .scalar, .u32);

    const tid_g_d = try b.declVar(
        "tid_g",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const vec_cnt_d = try b.declVar("vec_cnt", .u32, false, try b.bin(.shr, try b.param(p_count), try b.constU32(2)));
    const tail_base_d = try b.declVar("tail_base", .u32, false, try b.bin(.shl, try b.varRef(vec_cnt_d.var_id), try b.constU32(2)));
    const tail_cnt_d = try b.declVar("tail_cnt", .u32, false, try b.bin(.sub, try b.param(p_count), try b.varRef(tail_base_d.var_id)));

    const v_ld = try b.declVar("v", .vec4_u32, false, try b.loadGlobalVec4(p_src, try b.varRef(tid_g_d.var_id), .nontemporal));
    const v_st = try b.storeGlobalVec4(p_dst, try b.varRef(tid_g_d.var_id), try b.varRef(v_ld.var_id), .nontemporal);
    const if_vec = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_g_d.var_id), try b.varRef(vec_cnt_d.var_id)), &.{ v_ld.stmt_id, v_st }, &.{});

    const t_idx_d = try b.declVar("t_idx", .u32, false, try b.bin(.add, try b.varRef(tail_base_d.var_id), try b.varRef(tid_g_d.var_id)));
    const t_ld = try b.declVar("tv", .u32, false, try b.loadGlobal(p_src, try b.varRef(t_idx_d.var_id), .cached));
    const t_st = try b.storeGlobal(p_dst, try b.varRef(t_idx_d.var_id), try b.varRef(t_ld.var_id), .cached);
    const if_tail = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_g_d.var_id), try b.varRef(tail_cnt_d.var_id)), &.{ t_idx_d.stmt_id, t_ld.stmt_id, t_st }, &.{});

    return try b.finish(&.{ tid_g_d.stmt_id, vec_cnt_d.stmt_id, tail_base_d.stmt_id, tail_cnt_d.stmt_id, if_vec, if_tail });
}

/// In-place vocabulary bitmasking for FP32 logits (bit-exact `0xFF800000u` = `-inf`).
/// 1 Wave32 per 32-token bitmask word with uniform fast-skip on `word == 0xFFFFFFFFu`.
/// Grid: (ceil(ceil(vocab_size / 32) / 8), m_rows, 1), Block: (256, 1, 1).
pub fn buildGrammarMaskF32(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const waves_per_cta: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "grammar_mask_f32", block_threads);
    errdefer b.deinit();

    const p_logits = try b.addParam("logits", .ptr_mut, .u32);
    const p_bitmask = try b.addParam("bitmask", .ptr_const, .u32);
    const p_m_rows = try b.addParam("m_rows", .scalar, .u32);
    const p_vocab_size = try b.addParam("vocab_size", .scalar, .u32);
    const p_logits_stride = try b.addParam("logits_stride", .scalar, .u32);
    const p_mask_stride = try b.addParam("mask_stride_u32", .scalar, .u32);
    const p_enabled = try b.addParam("mask_enabled", .scalar, .u32);

    const row_d = try b.declVar("row", .u32, false, try b.blockId(.y));
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const n_words_d = try b.declVar(
        "n_words",
        .u32,
        false,
        try b.bin(.shr, try b.bin(.add, try b.param(p_vocab_size), try b.constU32(31)), try b.constU32(5)),
    );
    const w_idx_d = try b.declVar(
        "w_idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(waves_per_cta)), try b.varRef(wave_d.var_id)),
    );

    const mask_off = try b.bin(.add, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_mask_stride)), try b.varRef(w_idx_d.var_id));
    const word_d = try b.declVar("word", .u32, false, try b.loadGlobal(p_bitmask, mask_off, .cached));

    const tok_d = try b.declVar(
        "tok",
        .u32,
        false,
        try b.bin(.add, try b.bin(.shl, try b.varRef(w_idx_d.var_id), try b.constU32(5)), try b.varRef(lane_d.var_id)),
    );
    const bit_zero = try b.bin(
        .eq,
        try b.bin(.bit_and, try b.bin(.shr, try b.varRef(word_d.var_id), try b.varRef(lane_d.var_id)), try b.constU32(1)),
        try b.constU32(0),
    );
    const should_mask = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(tok_d.var_id), try b.param(p_vocab_size)),
        try b.bin(.logical_or, try b.bin(.eq, try b.varRef(word_d.var_id), try b.constU32(0)), bit_zero),
    );
    const out_off = try b.bin(.add, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_logits_stride)), try b.varRef(tok_d.var_id));
    const st_mask = try b.storeGlobal(p_logits, out_off, try b.constU32(f32_neg_inf_bits), .cached);
    const if_tok = try b.ifStmt(should_mask, &.{st_mask}, &.{});
    const if_word_active = try b.ifStmt(try b.bin(.ne, try b.varRef(word_d.var_id), try b.constU32(0xFFFF_FFFF)), &.{ tok_d.stmt_id, if_tok }, &.{});
    const if_in_range = try b.ifStmt(
        try b.bin(
            .logical_and,
            try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_m_rows)),
            try b.bin(.lt, try b.varRef(w_idx_d.var_id), try b.varRef(n_words_d.var_id)),
        ),
        &.{ word_d.stmt_id, if_word_active },
        &.{},
    );
    const if_enabled = try b.ifStmt(
        try b.bin(
            .logical_and,
            try b.bin(.ne, try b.param(p_enabled), try b.constU32(0)),
            try b.bin(.gt, try b.param(p_vocab_size), try b.constU32(0)),
        ),
        &.{ n_words_d.stmt_id, w_idx_d.stmt_id, if_in_range },
        &.{},
    );

    return try b.finish(&.{ row_d.stmt_id, wave_d.stmt_id, lane_d.stmt_id, if_enabled });
}

/// In-place vocabulary bitmasking for FP16 logits (stores `-1.0f / 0.0f` rounded to FP16 `-inf`).
/// 1 Wave32 per 32-token bitmask word with uniform fast-skip on `word == 0xFFFFFFFFu`.
/// Grid: (ceil(ceil(vocab_size / 32) / 8), m_rows, 1), Block: (256, 1, 1).
pub fn buildGrammarMaskF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const waves_per_cta: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "grammar_mask_f16", block_threads);
    errdefer b.deinit();

    const p_logits = try b.addParam("logits", .ptr_mut, .f16);
    const p_bitmask = try b.addParam("bitmask", .ptr_const, .u32);
    const p_m_rows = try b.addParam("m_rows", .scalar, .u32);
    const p_vocab_size = try b.addParam("vocab_size", .scalar, .u32);
    const p_logits_stride = try b.addParam("logits_stride", .scalar, .u32);
    const p_mask_stride = try b.addParam("mask_stride_u32", .scalar, .u32);
    const p_enabled = try b.addParam("mask_enabled", .scalar, .u32);

    const row_d = try b.declVar("row", .u32, false, try b.blockId(.y));
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const n_words_d = try b.declVar(
        "n_words",
        .u32,
        false,
        try b.bin(.shr, try b.bin(.add, try b.param(p_vocab_size), try b.constU32(31)), try b.constU32(5)),
    );
    const w_idx_d = try b.declVar(
        "w_idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(waves_per_cta)), try b.varRef(wave_d.var_id)),
    );

    const mask_off = try b.bin(.add, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_mask_stride)), try b.varRef(w_idx_d.var_id));
    const word_d = try b.declVar("word", .u32, false, try b.loadGlobal(p_bitmask, mask_off, .cached));

    const tok_d = try b.declVar(
        "tok",
        .u32,
        false,
        try b.bin(.add, try b.bin(.shl, try b.varRef(w_idx_d.var_id), try b.constU32(5)), try b.varRef(lane_d.var_id)),
    );
    const bit_zero = try b.bin(
        .eq,
        try b.bin(.bit_and, try b.bin(.shr, try b.varRef(word_d.var_id), try b.varRef(lane_d.var_id)), try b.constU32(1)),
        try b.constU32(0),
    );
    const should_mask = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(tok_d.var_id), try b.param(p_vocab_size)),
        try b.bin(.logical_or, try b.bin(.eq, try b.varRef(word_d.var_id), try b.constU32(0)), bit_zero),
    );
    const out_off = try b.bin(.add, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_logits_stride)), try b.varRef(tok_d.var_id));
    const neg_inf_e = try b.bin(.div, try b.constF32(-1.0), try b.constF32(0.0));
    const st_mask = try b.storeGlobal(p_logits, out_off, neg_inf_e, .cached);
    const if_tok = try b.ifStmt(should_mask, &.{st_mask}, &.{});
    const if_word_active = try b.ifStmt(try b.bin(.ne, try b.varRef(word_d.var_id), try b.constU32(0xFFFF_FFFF)), &.{ tok_d.stmt_id, if_tok }, &.{});
    const if_in_range = try b.ifStmt(
        try b.bin(
            .logical_and,
            try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_m_rows)),
            try b.bin(.lt, try b.varRef(w_idx_d.var_id), try b.varRef(n_words_d.var_id)),
        ),
        &.{ word_d.stmt_id, if_word_active },
        &.{},
    );
    const if_enabled = try b.ifStmt(
        try b.bin(
            .logical_and,
            try b.bin(.ne, try b.param(p_enabled), try b.constU32(0)),
            try b.bin(.gt, try b.param(p_vocab_size), try b.constU32(0)),
        ),
        &.{ n_words_d.stmt_id, w_idx_d.stmt_id, if_in_range },
        &.{},
    );

    return try b.finish(&.{ row_d.stmt_id, wave_d.stmt_id, lane_d.stmt_id, if_enabled });
}

/// Single-wave Rademacher-signed normalized FWHT-128 over `[num_tiles, 128]` FP16.
/// Uses exact `HIX2_HASH_MUL = 2654435761u` sign flip + Wave32 `fwht_128` LDS primitive.
/// Grid: (num_tiles, 1, 1), Block: (32, 1, 1).
pub fn buildFwht128SignF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = ast.wave_size;

    var b = ast.Builder.init(allocator, "fwht128_sign_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_y = try b.addParam("y", .ptr_mut, .f16);
    const p_num_tiles = try b.addParam("num_tiles", .scalar, .u32);
    const p_col_off = try b.addParam("col_off", .scalar, .u32);
    const p_seed = try b.addParam("seed", .scalar, .u32);

    const s_tile = try b.addLds("s_tile", .f32, 128);

    const tile_d = try b.declVar("tile", .u32, false, try b.blockId(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const base_col_d = try b.declVar("base_col", .u32, false, try b.bin(.mul, try b.varRef(tile_d.var_id), try b.constU32(128)));
    const lane_off_d = try b.declVar("lane_off", .u32, false, try b.bin(.shl, try b.varRef(lane_d.var_id), try b.constU32(2)));

    // Load 4 FP16 elements per lane, apply Rademacher sign flip, stage into LDS.
    const il = try b.addLoopIterVar("j", .u32);
    const local_idx = try b.bin(.add, try b.varRef(lane_off_d.var_id), try b.varRef(il));
    const col_idx = try b.bin(.add, try b.varRef(base_col_d.var_id), local_idx);
    const g_col = try b.bin(.add, try b.param(p_col_off), col_idx);
    const h = try b.bin(.mul, try b.bin(.bit_xor, try b.param(p_seed), g_col), try b.constU32(hix2_hash_mul));
    const neg_sign = try b.bin(.ne, try b.bin(.bit_and, h, try b.constU32(0x8000_0000)), try b.constU32(0));
    const xv_d = try b.declVar("xv", .f32, true, try b.loadGlobal(p_x, col_idx, .cached));
    const flip = try b.assign(xv_d.var_id, try b.neg(try b.varRef(xv_d.var_id)));
    const if_flip = try b.ifStmt(neg_sign, &.{flip}, &.{});
    const st_lds = try b.storeLds(s_tile, local_idx, try b.varRef(xv_d.var_id));
    const load_loop = try b.loop(il, try b.constU32(0), try b.constU32(4), try b.constU32(1), &.{ xv_d.stmt_id, if_flip, st_lds });

    const bar_in = try b.barrier();
    const fw = try b.fwht128(s_tile, try b.constU32(0));
    const bar_out = try b.barrier();

    // Write back 4 normalized (`1 / sqrt(128)`) transformed FP16 elements per lane.
    const io = try b.addLoopIterVar("jo", .u32);
    const o_local = try b.bin(.add, try b.varRef(lane_off_d.var_id), try b.varRef(io));
    const o_col = try b.bin(.add, try b.varRef(base_col_d.var_id), o_local);
    const norm_val = try b.bin(.mul, try b.loadLds(s_tile, o_local), try b.constF32(inv_sqrt128));
    const st_y = try b.storeGlobal(p_y, o_col, norm_val, .cached);
    const store_loop = try b.loop(io, try b.constU32(0), try b.constU32(4), try b.constU32(1), &.{st_y});

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tile_d.var_id), try b.param(p_num_tiles)),
        &.{ base_col_d.stmt_id, lane_off_d.stmt_id, load_loop, bar_in, fw, bar_out, store_loop },
        &.{},
    );

    return try b.finish(&.{ tile_d.stmt_id, lane_d.stmt_id, guard });
}

/// Single-wave MoE router: numerically stable softmax + masked top-k selection
/// with deterministic lowest-index tie-breaking and `route_scale` normalization.
/// Supports `1 <= num_experts <= 256`, `1 <= top_k <= num_experts`.
/// Grid: (num_tokens, 1, 1), Block: (32, 1, 1).
pub fn buildMoeRouterTopkSoftmax(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = ast.wave_size;

    var b = ast.Builder.init(allocator, "moe_router_topk_softmax", block_threads);
    errdefer b.deinit();

    const p_scores = try b.addParam("scores", .ptr_const, .f32);
    const p_out_ids = try b.addParam("out_ids", .ptr_mut, .u32);
    const p_out_wts = try b.addParam("out_wts", .ptr_mut, .f32);
    const p_ne = try b.addParam("num_experts", .scalar, .u32);
    const p_top_k = try b.addParam("top_k", .scalar, .u32);
    const p_scale = try b.addParam("route_scale", .scalar, .f32);

    const s_probs = try b.addLds("s_probs", .f32, 256);
    const s_sel_wts = try b.addLds("s_sel_wts", .f32, 256);

    const tok_d = try b.declVar("tok", .u32, false, try b.blockId(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const in_base_d = try b.declVar("in_base", .u32, false, try b.bin(.mul, try b.varRef(tok_d.var_id), try b.param(p_ne)));
    const out_base_d = try b.declVar("out_base", .u32, false, try b.bin(.mul, try b.varRef(tok_d.var_id), try b.param(p_top_k)));

    // Pass 1: find row maximum.
    const lmax_d = try b.declVar("lmax", .f32, true, try b.constF32(-1.0e30));
    const it1 = try b.addLoopIterVar("i1", .u32);
    const v1_d = try b.declVar("v1", .f32, false, try b.loadGlobal(p_scores, try b.bin(.add, try b.varRef(in_base_d.var_id), try b.varRef(it1)), .cached));
    const upd_max = try b.assign(lmax_d.var_id, try b.varRef(v1_d.var_id));
    const if_max = try b.ifStmt(try b.bin(.gt, try b.varRef(v1_d.var_id), try b.varRef(lmax_d.var_id)), &.{upd_max}, &.{});
    const loop_max = try b.loop(it1, try b.varRef(lane_d.var_id), try b.param(p_ne), try b.constU32(block_threads), &.{ v1_d.stmt_id, if_max });
    const row_max_d = try b.declVar("row_max", .f32, false, try b.waveMax(try b.varRef(lmax_d.var_id)));

    // Pass 2: compute exp(x - row_max), stage into LDS, sum.
    const lsum_d = try b.declVar("lsum", .f32, true, try b.constF32(0.0));
    const it2 = try b.addLoopIterVar("i2", .u32);
    const ev_d = try b.declVar(
        "ev",
        .f32,
        false,
        try b.exp(try b.bin(.sub, try b.loadGlobal(p_scores, try b.bin(.add, try b.varRef(in_base_d.var_id), try b.varRef(it2)), .cached), try b.varRef(row_max_d.var_id))),
    );
    const st_p = try b.storeLds(s_probs, try b.varRef(it2), try b.varRef(ev_d.var_id));
    const add_sum = try b.assign(lsum_d.var_id, try b.bin(.add, try b.varRef(lsum_d.var_id), try b.varRef(ev_d.var_id)));
    const loop_exp = try b.loop(it2, try b.varRef(lane_d.var_id), try b.param(p_ne), try b.constU32(block_threads), &.{ ev_d.stmt_id, st_p, add_sum });
    const row_sum_d = try b.declVar("row_sum", .f32, false, try b.waveSum(try b.varRef(lsum_d.var_id)));
    const inv_row_sum_d = try b.declVar("inv_row_sum", .f32, true, try b.constF32(0.0));
    const set_inv_row = try b.assign(inv_row_sum_d.var_id, try b.bin(.div, try b.constF32(1.0), try b.varRef(row_sum_d.var_id)));
    const if_pos_sum = try b.ifStmt(try b.bin(.gt, try b.varRef(row_sum_d.var_id), try b.constF32(0.0)), &.{set_inv_row}, &.{});

    // Normalize staged softmax probabilities in LDS.
    const it3 = try b.addLoopIterVar("i3", .u32);
    const np = try b.bin(.mul, try b.loadLds(s_probs, try b.varRef(it3)), try b.varRef(inv_row_sum_d.var_id));
    const st_np = try b.storeLds(s_probs, try b.varRef(it3), np);
    const loop_norm = try b.loop(it3, try b.varRef(lane_d.var_id), try b.param(p_ne), try b.constU32(block_threads), &.{st_np});
    const bar_norm = try b.barrier();

    // Pass 3: select top-k with lowest-index tie-breaking via full-wave XOR min.
    const sel_sum_d = try b.declVar("sel_sum", .f32, true, try b.constF32(0.0));
    const ik = try b.addLoopIterVar("k", .u32);

    const bv_d = try b.declVar("bv", .f32, true, try b.constF32(-1.0e30));
    const bi_d = try b.declVar("bi", .u32, true, try b.constU32(0xFFFF_FFFF));
    const ie = try b.addLoopIterVar("e", .u32);
    const pv_d = try b.declVar("pv", .f32, false, try b.loadLds(s_probs, try b.varRef(ie)));
    const upd_bv = try b.assign(bv_d.var_id, try b.varRef(pv_d.var_id));
    const upd_bi = try b.assign(bi_d.var_id, try b.varRef(ie));
    const if_better = try b.ifStmt(try b.bin(.gt, try b.varRef(pv_d.var_id), try b.varRef(bv_d.var_id)), &.{ upd_bv, upd_bi }, &.{});
    const loop_find = try b.loop(ie, try b.varRef(lane_d.var_id), try b.param(p_ne), try b.constU32(block_threads), &.{ pv_d.stmt_id, if_better });

    const best_v_d = try b.declVar("best_v", .f32, false, try b.waveMax(try b.varRef(bv_d.var_id)));
    const cand_e_d = try b.declVar("cand_e", .u32, true, try b.constU32(0xFFFF_FFFF));
    const set_cand = try b.assign(cand_e_d.var_id, try b.varRef(bi_d.var_id));
    const if_tie = try b.ifStmt(try b.bin(.eq, try b.varRef(bv_d.var_id), try b.varRef(best_v_d.var_id)), &.{set_cand}, &.{});

    const masks = [_]u32{ 16, 8, 4, 2, 1 };
    const peer_names = [_][]const u8{ "peer_16", "peer_8", "peer_4", "peer_2", "peer_1" };
    var min_stmts: [10]ast.StmtId = undefined;
    for (masks, peer_names, 0..) |m, pname, idx| {
        const peer_d = try b.declVar(pname, .u32, false, try b.laneShuffleXor(try b.varRef(cand_e_d.var_id), m));
        const take_peer = try b.assign(cand_e_d.var_id, try b.varRef(peer_d.var_id));
        const if_lt = try b.ifStmt(try b.bin(.lt, try b.varRef(peer_d.var_id), try b.varRef(cand_e_d.var_id)), &.{take_peer}, &.{});
        min_stmts[idx * 2] = peer_d.stmt_id;
        min_stmts[idx * 2 + 1] = if_lt;
    }

    const mask_sel = try b.storeLds(s_probs, try b.varRef(cand_e_d.var_id), try b.constF32(-1.0e30));
    const st_sel_wt = try b.storeLds(s_sel_wts, try b.varRef(ik), try b.varRef(best_v_d.var_id));
    const out_slot = try b.bin(.add, try b.varRef(out_base_d.var_id), try b.varRef(ik));
    const st_id = try b.storeGlobal(p_out_ids, out_slot, try b.varRef(cand_e_d.var_id), .cached);
    const if_lane0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{ mask_sel, st_sel_wt, st_id }, &.{});
    const add_sel = try b.assign(sel_sum_d.var_id, try b.bin(.add, try b.varRef(sel_sum_d.var_id), try b.varRef(best_v_d.var_id)));
    const bar_sel = try b.barrier();

    var k_body: std.ArrayList(ast.StmtId) = .empty;
    defer k_body.deinit(allocator);
    try k_body.appendSlice(allocator, &.{ bv_d.stmt_id, bi_d.stmt_id, loop_find, best_v_d.stmt_id, cand_e_d.stmt_id, if_tie });
    try k_body.appendSlice(allocator, &min_stmts);
    try k_body.appendSlice(allocator, &.{ if_lane0, add_sel, bar_sel });
    const loop_k = try b.loop(ik, try b.constU32(0), try b.param(p_top_k), try b.constU32(1), k_body.items);

    // Finalize selected top-k weights scaled by `route_scale / (sel_sum + 1e-20)`.
    const inv_sel_d = try b.declVar(
        "inv_sel",
        .f32,
        false,
        try b.bin(.div, try b.param(p_scale), try b.bin(.add, try b.varRef(sel_sum_d.var_id), try b.constF32(1.0e-20))),
    );
    const iw = try b.addLoopIterVar("iw", .u32);
    const w_off = try b.bin(.add, try b.varRef(out_base_d.var_id), try b.varRef(iw));
    const w_scaled = try b.bin(.mul, try b.loadLds(s_sel_wts, try b.varRef(iw)), try b.varRef(inv_sel_d.var_id));
    const st_ws = try b.storeGlobal(p_out_wts, w_off, w_scaled, .cached);
    const loop_scale = try b.loop(iw, try b.varRef(lane_d.var_id), try b.param(p_top_k), try b.constU32(block_threads), &.{st_ws});

    const valid_ne = try b.bin(.logical_and, try b.bin(.gt, try b.param(p_ne), try b.constU32(0)), try b.bin(.le, try b.param(p_ne), try b.constU32(256)));
    const valid_k = try b.bin(.logical_and, try b.bin(.gt, try b.param(p_top_k), try b.constU32(0)), try b.bin(.le, try b.param(p_top_k), try b.param(p_ne)));
    const guard = try b.ifStmt(
        try b.bin(.logical_and, valid_ne, valid_k),
        &.{
            in_base_d.stmt_id,
            out_base_d.stmt_id,
            lmax_d.stmt_id,
            loop_max,
            row_max_d.stmt_id,
            lsum_d.stmt_id,
            loop_exp,
            row_sum_d.stmt_id,
            inv_row_sum_d.stmt_id,
            if_pos_sum,
            loop_norm,
            bar_norm,
            sel_sum_d.stmt_id,
            loop_k,
            inv_sel_d.stmt_id,
            loop_scale,
        },
        &.{},
    );

    return try b.finish(&.{ tok_d.stmt_id, lane_d.stmt_id, guard });
}

/// MoE weighted combine with shared-expert residual:
///   out[i] = shared_gate * shared[i] + sum_{k=0..top_k-1} weights[k] * routed[k, i]
/// Accumulates in FP32 and stores FP16.
/// Grid: (ceil(hidden / 256), 1, 1), Block: (256, 1, 1).
pub fn buildMoeCombineF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "moe_combine_f16", block_threads);
    errdefer b.deinit();

    const p_shared = try b.addParam("shared", .ptr_const, .f16);
    const p_routed = try b.addParam("routed", .ptr_const, .f16);
    const p_weights = try b.addParam("weights", .ptr_const, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_hidden = try b.addParam("hidden", .scalar, .u32);
    const p_top_k = try b.addParam("top_k", .scalar, .u32);
    const p_shared_gate = try b.addParam("shared_gate", .scalar, .f32);

    const idx_d = try b.declVar(
        "idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const idx_r = try b.varRef(idx_d.var_id);

    const acc_d = try b.declVar(
        "acc",
        .f32,
        true,
        try b.bin(.mul, try b.param(p_shared_gate), try b.loadGlobal(p_shared, idx_r, .cached)),
    );
    const ik = try b.addLoopIterVar("k", .u32);
    const w_d = try b.declVar("w", .f32, false, try b.loadGlobal(p_weights, try b.varRef(ik), .cached));
    const r_off = try b.bin(.add, try b.bin(.mul, try b.varRef(ik), try b.param(p_hidden)), idx_r);
    const rv = try b.loadGlobal(p_routed, r_off, .nontemporal);
    const acc_upd = try b.assign(acc_d.var_id, try b.fma(try b.varRef(w_d.var_id), rv, try b.varRef(acc_d.var_id)));
    const if_nz = try b.ifStmt(try b.bin(.ne, try b.varRef(w_d.var_id), try b.constF32(0.0)), &.{acc_upd}, &.{});
    const loop_k = try b.loop(ik, try b.constU32(0), try b.param(p_top_k), try b.constU32(1), &.{ w_d.stmt_id, if_nz });
    const st_out = try b.storeGlobal(p_out, idx_r, try b.varRef(acc_d.var_id), .nontemporal);
    const guard = try b.ifStmt(try b.bin(.lt, idx_r, try b.param(p_hidden)), &.{ acc_d.stmt_id, loop_k, st_out }, &.{});

    return try b.finish(&.{ idx_d.stmt_id, guard });
}

/// Portable Tier 1 Wave32 INT8x4 `dot4_i8` GEMV (1 wave per output row).
/// Lowers to `hix2_kir::kir_dot4_i8` (HIP), `kir_dot4_i8` (Metal), and `OpSDotKHR` (SPIR-V 1.6).
/// Grid: (n_out, 1, 1), Block: (32, 1, 1).
pub fn buildHi2V7Dot4GemvF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = ast.wave_size;

    var b = ast.Builder.init(allocator, "hi2_v7_dot4_gemv_f16", block_threads);
    errdefer b.deinit();

    const p_w = try b.addParam("w_i8x4", .ptr_const, .u32);
    const p_x = try b.addParam("x_i8x4", .ptr_const, .u32);
    const p_w_scale = try b.addParam("w_scale", .ptr_const, .f16);
    const p_x_scale = try b.addParam("x_scale", .ptr_const, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_k_words = try b.addParam("k_words", .scalar, .u32);
    const p_n_out = try b.addParam("n_out", .scalar, .u32);

    const row_d = try b.declVar("row", .u32, false, try b.blockId(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const row_base_d = try b.declVar("row_base", .u32, false, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_k_words)));
    const acc_d = try b.declVar("acc", .i32, true, try b.constI32(0));

    const ik = try b.addLoopIterVar("i", .u32);
    const w_val = try b.loadGlobal(p_w, try b.bin(.add, try b.varRef(row_base_d.var_id), try b.varRef(ik)), .nontemporal);
    const x_val = try b.loadGlobal(p_x, try b.varRef(ik), .cached);
    const acc_upd = try b.assign(acc_d.var_id, try b.dot4I8(w_val, x_val, try b.varRef(acc_d.var_id)));
    const loop_k = try b.loop(ik, try b.varRef(lane_d.var_id), try b.param(p_k_words), try b.constU32(block_threads), &.{acc_upd});

    const total_d = try b.declVar("total", .f32, false, try b.waveSum(try b.cast(.f32, try b.varRef(acc_d.var_id))));
    const scale_d = try b.declVar(
        "scale",
        .f32,
        false,
        try b.bin(.mul, try b.loadGlobal(p_w_scale, try b.varRef(row_d.var_id), .cached), try b.loadGlobal(p_x_scale, try b.constU32(0), .cached)),
    );
    const st_out = try b.storeGlobal(p_out, try b.varRef(row_d.var_id), try b.bin(.mul, try b.varRef(total_d.var_id), try b.varRef(scale_d.var_id)), .cached);
    const if_lane0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{ scale_d.stmt_id, st_out }, &.{});

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_n_out)),
        &.{ row_base_d.stmt_id, acc_d.stmt_id, loop_k, total_d.stmt_id, if_lane0 },
        &.{},
    );

    return try b.finish(&.{ row_d.stmt_id, lane_d.stmt_id, guard });
}

pub fn buildAllTier1Ops(allocator: std.mem.Allocator) ![7]ast.Kernel {
    var k0 = try buildCopyBytesU32(allocator);
    errdefer k0.deinit(allocator);
    var k1 = try buildGrammarMaskF32(allocator);
    errdefer k1.deinit(allocator);
    var k2 = try buildGrammarMaskF16(allocator);
    errdefer k2.deinit(allocator);
    var k3 = try buildFwht128SignF16(allocator);
    errdefer k3.deinit(allocator);
    var k4 = try buildMoeRouterTopkSoftmax(allocator);
    errdefer k4.deinit(allocator);
    var k5 = try buildMoeCombineF16(allocator);
    errdefer k5.deinit(allocator);
    var k6 = try buildHi2V7Dot4GemvF16(allocator);
    errdefer k6.deinit(allocator);
    return .{ k0, k1, k2, k3, k4, k5, k6 };
}

// ============================================================================
// Wave K3b — Tier 1 shared core & quant helpers
// ============================================================================

/// Fused residual add + row-wise RMSNorm:
///   res[row, i] = x[row, i] + delta[row, i]
///   out[row, i] = res[row, i] * rsqrt(mean(res[row]^2) + eps) * w[i]
/// Eliminates one full global memory round-trip of the residual tensor per layer.
/// Grid: (num_rows, 1, 1), Block: (256, 1, 1).
pub fn buildRmsNormResidualAddF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "rms_norm_residual_add_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_delta = try b.addParam("delta", .ptr_const, .f16);
    const p_w = try b.addParam("w", .ptr_const, .f16);
    const p_res = try b.addParam("res_out", .ptr_mut, .f16);
    const p_out = try b.addParam("norm_out", .ptr_mut, .f16);
    const p_hidden = try b.addParam("hidden", .scalar, .u32);
    const p_eps = try b.addParam("eps", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);

    const tid_x = try b.tid(.x);
    const lane = try b.laneId();
    const wave = try b.waveId();
    const row = try b.blockId(.x);
    const hidden_e = try b.param(p_hidden);
    const eps_e = try b.param(p_eps);

    const row_off_d = try b.declVar("row_off", .u32, false, try b.bin(.mul, row, hidden_e));
    const sq_d = try b.declVar("sq", .f32, true, try b.constF32(0.0));

    // Pass 1: fuse residual add, persist res_out, and accumulate sum of squares.
    const it1 = try b.addLoopIterVar("i1", .u32);
    const idx1 = try b.bin(.add, try b.varRef(row_off_d.var_id), try b.varRef(it1));
    const rv_d = try b.declVar(
        "rv",
        .f32,
        false,
        try b.bin(.add, try b.loadGlobal(p_x, idx1, .cached), try b.loadGlobal(p_delta, idx1, .nontemporal)),
    );
    const st_res = try b.storeGlobal(p_res, idx1, try b.varRef(rv_d.var_id), .cached);
    const sq_upd = try b.assign(sq_d.var_id, try b.fma(try b.varRef(rv_d.var_id), try b.varRef(rv_d.var_id), try b.varRef(sq_d.var_id)));
    const loop1 = try b.loop(it1, tid_x, hidden_e, try b.constU32(block_threads), &.{ rv_d.stmt_id, st_res, sq_upd });

    // Cross-wave reduction (all 32 lanes active in waveSum).
    const wave_sq_d = try b.declVar("wave_sq", .f32, false, try b.waveSum(try b.varRef(sq_d.var_id)));
    const store_wave = try b.storeLds(s_red, wave, try b.varRef(wave_sq_d.var_id));
    const if_lane0 = try b.ifStmt(try b.bin(.eq, lane, try b.constU32(0)), &.{store_wave}, &.{});
    const bar = try b.barrier();

    const partial_d = try b.declVar("wave_partial", .f32, true, try b.constF32(0.0));
    const load_wave = try b.assign(partial_d.var_id, try b.loadLds(s_red, lane));
    const if_valid_wave = try b.ifStmt(try b.bin(.lt, lane, try b.constU32(num_waves)), &.{load_wave}, &.{});
    const row_sq_d = try b.declVar("row_sq", .f32, false, try b.waveSum(try b.varRef(partial_d.var_id)));

    const inv_hidden = try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, hidden_e));
    const inv_rms_d = try b.declVar("inv_rms", .f32, false, try b.rsqrt(try b.fma(try b.varRef(row_sq_d.var_id), inv_hidden, eps_e)));

    // Pass 2: normalize updated residual and scale by weight.
    const it2 = try b.addLoopIterVar("i2", .u32);
    const idx2 = try b.bin(.add, try b.varRef(row_off_d.var_id), try b.varRef(it2));
    const xv_d = try b.declVar("xv", .f32, false, try b.loadGlobal(p_res, idx2, .cached));
    const wv_d = try b.declVar("wv", .f32, false, try b.loadGlobal(p_w, try b.varRef(it2), .cached));
    const norm_v = try b.bin(.mul, try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(inv_rms_d.var_id)), try b.varRef(wv_d.var_id));
    const st_out = try b.storeGlobal(p_out, idx2, norm_v, .nontemporal);
    const loop2 = try b.loop(it2, tid_x, hidden_e, try b.constU32(block_threads), &.{ xv_d.stmt_id, wv_d.stmt_id, st_out });

    return try b.finish(&.{
        row_off_d.stmt_id,
        sq_d.stmt_id,
        loop1,
        wave_sq_d.stmt_id,
        if_lane0,
        bar,
        partial_d.stmt_id,
        if_valid_wave,
        row_sq_d.stmt_id,
        inv_rms_d.stmt_id,
        loop2,
    });
}

/// Row-wise absmax + symmetric INT8x4 activation quantizer (`preprocess_rows` helper):
///   scale[row] = max(|x[row, :]|) / 127.0
///   out_q[row, w] = pack4_i8(clamp(round_away(x[row, 4w + j] / scale[row]), -127, 127))
/// Requires `k_cols` multiple of 4 (`k_words = k_cols / 4`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
pub fn buildPreprocessAbsmaxI8QuantRowF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "preprocess_absmax_i8_quant_row_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_out_q = try b.addParam("out_q", .ptr_mut, .u32);
    const p_out_sc = try b.addParam("out_scale", .ptr_mut, .f32);
    const p_n_rows = try b.addParam("n_rows", .scalar, .u32);
    const p_k_words = try b.addParam("k_words", .scalar, .u32);

    const s_max = try b.addLds("s_max", .f32, num_waves);

    const tid_x_d = try b.declVar("tid_x", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const row_d = try b.declVar("row", .u32, false, try b.blockId(.x));
    const k_cols_d = try b.declVar("k_cols", .u32, false, try b.bin(.shl, try b.param(p_k_words), try b.constU32(2)));
    const x_base_d = try b.declVar("x_base", .u32, false, try b.bin(.mul, try b.varRef(row_d.var_id), try b.varRef(k_cols_d.var_id)));
    const q_base_d = try b.declVar("q_base", .u32, false, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_k_words)));

    // Pass 1: row absmax across all elements (no divergent waveMax).
    const lmax_d = try b.declVar("lmax", .f32, true, try b.constF32(0.0));
    const it1 = try b.addLoopIterVar("i1", .u32);
    const av_d = try b.declVar("av", .f32, true, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(x_base_d.var_id), try b.varRef(it1)), .cached));
    const flip_av = try b.assign(av_d.var_id, try b.neg(try b.varRef(av_d.var_id)));
    const if_neg = try b.ifStmt(try b.bin(.lt, try b.varRef(av_d.var_id), try b.constF32(0.0)), &.{flip_av}, &.{});
    const upd_max = try b.assign(lmax_d.var_id, try b.varRef(av_d.var_id));
    const if_gt = try b.ifStmt(try b.bin(.gt, try b.varRef(av_d.var_id), try b.varRef(lmax_d.var_id)), &.{upd_max}, &.{});
    const loop1 = try b.loop(it1, try b.varRef(tid_x_d.var_id), try b.varRef(k_cols_d.var_id), try b.constU32(block_threads), &.{ av_d.stmt_id, if_neg, if_gt });

    const wmax_d = try b.declVar("wmax", .f32, false, try b.waveMax(try b.varRef(lmax_d.var_id)));
    const st_wmax = try b.storeLds(s_max, try b.varRef(wave_d.var_id), try b.varRef(wmax_d.var_id));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_wmax}, &.{});
    const bar = try b.barrier();

    const pmax_d = try b.declVar("pmax", .f32, true, try b.constF32(0.0));
    const ld_pmax = try b.assign(pmax_d.var_id, try b.loadLds(s_max, try b.varRef(lane_d.var_id)));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_pmax}, &.{});
    const absmax_d = try b.declVar("absmax", .f32, false, try b.waveMax(try b.varRef(pmax_d.var_id)));

    const scale_d = try b.declVar("scale", .f32, false, try b.bin(.div, try b.varRef(absmax_d.var_id), try b.constF32(127.0)));
    const inv_scale_d = try b.declVar("inv_scale", .f32, true, try b.constF32(0.0));
    const set_inv = try b.assign(inv_scale_d.var_id, try b.bin(.div, try b.constF32(127.0), try b.varRef(absmax_d.var_id)));
    const if_pos = try b.ifStmt(try b.bin(.gt, try b.varRef(absmax_d.var_id), try b.constF32(0.0)), &.{set_inv}, &.{});

    const st_scale = try b.storeGlobal(p_out_sc, try b.varRef(row_d.var_id), try b.varRef(scale_d.var_id), .cached);
    const if_t0_sc = try b.ifStmt(try b.bin(.eq, try b.varRef(tid_x_d.var_id), try b.constU32(0)), &.{st_scale}, &.{});

    // Pass 2: quantize and pack 4 signed INT8 values per u32 word.
    const iw = try b.addLoopIterVar("iw", .u32);
    const packed_d = try b.declVar("packed", .u32, true, try b.constU32(0));
    const elem_base_d = try b.declVar("elem_base", .u32, false, try b.bin(.add, try b.varRef(x_base_d.var_id), try b.bin(.shl, try b.varRef(iw), try b.constU32(2))));
    const ij = try b.addLoopIterVar("j", .u32);
    const qf_d = try b.declVar(
        "qf",
        .f32,
        true,
        try b.bin(.mul, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(elem_base_d.var_id), try b.varRef(ij)), .cached), try b.varRef(inv_scale_d.var_id)),
    );
    const r_pos = try b.assign(qf_d.var_id, try b.bin(.add, try b.varRef(qf_d.var_id), try b.constF32(0.5)));
    const r_neg = try b.assign(qf_d.var_id, try b.bin(.sub, try b.varRef(qf_d.var_id), try b.constF32(0.5)));
    const if_round = try b.ifStmt(try b.bin(.ge, try b.varRef(qf_d.var_id), try b.constF32(0.0)), &.{r_pos}, &.{r_neg});
    const qi_d = try b.declVar("qi", .i32, true, try b.cast(.i32, try b.varRef(qf_d.var_id)));
    const cl_hi = try b.assign(qi_d.var_id, try b.constI32(127));
    const if_hi = try b.ifStmt(try b.bin(.gt, try b.varRef(qi_d.var_id), try b.constI32(127)), &.{cl_hi}, &.{});
    const cl_lo = try b.assign(qi_d.var_id, try b.constI32(-127));
    const if_lo = try b.ifStmt(try b.bin(.lt, try b.varRef(qi_d.var_id), try b.constI32(-127)), &.{cl_lo}, &.{});
    const qbyte = try b.bin(.bit_and, try b.cast(.u32, try b.varRef(qi_d.var_id)), try b.constU32(0xFF));
    const sh_amt = try b.bin(.shl, try b.varRef(ij), try b.constU32(3));
    const pack_upd = try b.assign(packed_d.var_id, try b.bin(.bit_or, try b.varRef(packed_d.var_id), try b.bin(.shl, qbyte, sh_amt)));
    const inner_j = try b.loop(ij, try b.constU32(0), try b.constU32(4), try b.constU32(1), &.{ qf_d.stmt_id, if_round, qi_d.stmt_id, if_hi, if_lo, pack_upd });
    const st_q = try b.storeGlobal(p_out_q, try b.bin(.add, try b.varRef(q_base_d.var_id), try b.varRef(iw)), try b.varRef(packed_d.var_id), .nontemporal);
    const loop2 = try b.loop(iw, try b.varRef(tid_x_d.var_id), try b.param(p_k_words), try b.constU32(block_threads), &.{ packed_d.stmt_id, elem_base_d.stmt_id, inner_j, st_q });

    // `row = blockIdx.x` is uniform across the entire CTA, keeping waveMax uniform.
    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_n_rows)),
        &.{
            k_cols_d.stmt_id,
            x_base_d.stmt_id,
            q_base_d.stmt_id,
            lmax_d.stmt_id,
            loop1,
            wmax_d.stmt_id,
            if_l0,
            bar,
            pmax_d.stmt_id,
            if_vw,
            absmax_d.stmt_id,
            scale_d.stmt_id,
            inv_scale_d.stmt_id,
            if_pos,
            if_t0_sc,
            loop2,
        },
        &.{},
    );

    return try b.finish(&.{ tid_x_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, row_d.stmt_id, guard });
}

/// MoE sort pass 1: histogram counts per expert ID via atomicAdd into zeroed `counts[0..n_experts]`.
/// Grid: (max(ceil(n_pairs / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildMoeSortHistogramU32(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "moe_sort_histogram_u32", block_threads);
    errdefer b.deinit();

    const p_eids = try b.addParam("expert_ids", .ptr_const, .u32);
    const p_counts = try b.addParam("counts", .ptr_mut, .u32);
    const p_n_pairs = try b.addParam("n_pairs", .scalar, .u32);
    const p_n_experts = try b.addParam("n_experts", .scalar, .u32);

    const idx_d = try b.declVar(
        "idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const eid_d = try b.declVar("eid", .u32, false, try b.loadGlobal(p_eids, try b.varRef(idx_d.var_id), .cached));
    const old_d = try b.declVar("old", .u32, false, try b.atomicGlobal(.add, p_counts, try b.varRef(eid_d.var_id), try b.constU32(1)));
    // Consume `old` so generated Metal 4 / HIP stays `-Wall -Werror` clean (dead-eliminated by compiler).
    const if_consume_old = try b.ifStmt(try b.bin(.eq, try b.varRef(old_d.var_id), try b.constU32(0xFFFF_FFFF)), &.{}, &.{});
    const if_valid_eid = try b.ifStmt(try b.bin(.lt, try b.varRef(eid_d.var_id), try b.param(p_n_experts)), &.{ old_d.stmt_id, if_consume_old }, &.{});
    const if_in_bounds = try b.ifStmt(try b.bin(.lt, try b.varRef(idx_d.var_id), try b.param(p_n_pairs)), &.{ eid_d.stmt_id, if_valid_eid }, &.{});

    return try b.finish(&.{ idx_d.stmt_id, if_in_bounds });
}

/// MoE sort pass 2: single-CTA double-buffered Hillis-Steele exclusive prefix sum.
/// Supports `1 <= n_experts <= 256`. Writes `offsets[e]`, initializes `cursors[e] = offsets[e]`,
/// and stores `total_out[0] = sum(counts)`.
/// Grid: (1, 1, 1), Block: (256, 1, 1).
pub fn buildMoeSortPrefixSumU32(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "moe_sort_prefix_sum_u32", block_threads);
    errdefer b.deinit();

    const p_counts = try b.addParam("counts", .ptr_const, .u32);
    const p_offsets = try b.addParam("offsets", .ptr_mut, .u32);
    const p_cursors = try b.addParam("cursors", .ptr_mut, .u32);
    const p_total_out = try b.addParam("total_out", .ptr_mut, .u32);
    const p_n_experts = try b.addParam("n_experts", .scalar, .u32);

    const s_a = try b.addLds("s_a", .u32, block_threads);
    const s_b = try b.addLds("s_b", .u32, block_threads);

    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const init_v_d = try b.declVar("init_v", .u32, true, try b.constU32(0));
    const ld_c = try b.assign(init_v_d.var_id, try b.loadGlobal(p_counts, try b.varRef(tid_d.var_id), .cached));
    const if_in = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_n_experts)), &.{ld_c}, &.{});
    const st_init = try b.storeLds(s_a, try b.varRef(tid_d.var_id), try b.varRef(init_v_d.var_id));
    const bar0 = try b.barrier();

    var body: std.ArrayList(ast.StmtId) = .empty;
    defer body.deinit(allocator);
    try body.appendSlice(allocator, &.{ tid_d.stmt_id, init_v_d.stmt_id, if_in, st_init, bar0 });

    // 8 doubling steps (even count -> final inclusive scan rests in s_a).
    const step_vars = [_][]const u8{ "v_d1", "v_d2", "v_d4", "v_d8", "v_d16", "v_d32", "v_d64", "v_d128" };
    inline for (0..8) |step_i| {
        const d: u32 = @as(u32, 1) << step_i;
        const src_lds = if (step_i % 2 == 0) s_a else s_b;
        const dst_lds = if (step_i % 2 == 0) s_b else s_a;
        const acc_d = try b.declVar(step_vars[step_i], .u32, true, try b.loadLds(src_lds, try b.varRef(tid_d.var_id)));
        const add_prev = try b.assign(
            acc_d.var_id,
            try b.bin(.add, try b.varRef(acc_d.var_id), try b.loadLds(src_lds, try b.bin(.sub, try b.varRef(tid_d.var_id), try b.constU32(d)))),
        );
        const if_ge = try b.ifStmt(try b.bin(.ge, try b.varRef(tid_d.var_id), try b.constU32(d)), &.{add_prev}, &.{});
        const st_dst = try b.storeLds(dst_lds, try b.varRef(tid_d.var_id), try b.varRef(acc_d.var_id));
        const bar_s = try b.barrier();
        try body.appendSlice(allocator, &.{ acc_d.stmt_id, if_ge, st_dst, bar_s });
    }

    const excl_d = try b.declVar("excl", .u32, true, try b.constU32(0));
    const ld_prev = try b.assign(excl_d.var_id, try b.loadLds(s_a, try b.bin(.sub, try b.varRef(tid_d.var_id), try b.constU32(1))));
    const if_nz = try b.ifStmt(try b.bin(.gt, try b.varRef(tid_d.var_id), try b.constU32(0)), &.{ld_prev}, &.{});
    const st_off = try b.storeGlobal(p_offsets, try b.varRef(tid_d.var_id), try b.varRef(excl_d.var_id), .cached);
    const st_cur = try b.storeGlobal(p_cursors, try b.varRef(tid_d.var_id), try b.varRef(excl_d.var_id), .cached);
    const if_write = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_n_experts)), &.{ excl_d.stmt_id, if_nz, st_off, st_cur }, &.{});

    const tot_v = try b.loadLds(s_a, try b.bin(.sub, try b.param(p_n_experts), try b.constU32(1)));
    const st_tot = try b.storeGlobal(p_total_out, try b.constU32(0), tot_v, .cached);
    const if_tot = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.eq, try b.varRef(tid_d.var_id), try b.constU32(0)), try b.bin(.gt, try b.param(p_n_experts), try b.constU32(0))),
        &.{st_tot},
        &.{},
    );

    const valid_ne = try b.bin(.logical_and, try b.bin(.gt, try b.param(p_n_experts), try b.constU32(0)), try b.bin(.le, try b.param(p_n_experts), try b.constU32(block_threads)));
    const guard = try b.ifStmt(valid_ne, &.{ if_write, if_tot }, &.{});
    try body.append(allocator, guard);

    return try b.finish(body.items);
}

/// MoE sort pass 3: scatter pair indices into expert-contiguous `sorted_pair_ids`
/// using per-expert atomic cursors initialized by `moe_sort_prefix_sum_u32`.
/// Grid: (max(ceil(n_pairs / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildMoeSortScatterU32(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "moe_sort_scatter_u32", block_threads);
    errdefer b.deinit();

    const p_eids = try b.addParam("expert_ids", .ptr_const, .u32);
    const p_cursors = try b.addParam("cursors", .ptr_mut, .u32);
    const p_sorted = try b.addParam("sorted_pair_ids", .ptr_mut, .u32);
    const p_n_pairs = try b.addParam("n_pairs", .scalar, .u32);
    const p_n_experts = try b.addParam("n_experts", .scalar, .u32);

    const idx_d = try b.declVar(
        "idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const eid_d = try b.declVar("eid", .u32, false, try b.loadGlobal(p_eids, try b.varRef(idx_d.var_id), .cached));
    const dst_d = try b.declVar("dst", .u32, false, try b.atomicGlobal(.add, p_cursors, try b.varRef(eid_d.var_id), try b.constU32(1)));
    const st_pair = try b.storeGlobal(p_sorted, try b.varRef(dst_d.var_id), try b.varRef(idx_d.var_id), .nontemporal);
    const if_valid_eid = try b.ifStmt(try b.bin(.lt, try b.varRef(eid_d.var_id), try b.param(p_n_experts)), &.{ dst_d.stmt_id, st_pair }, &.{});
    const if_in_bounds = try b.ifStmt(try b.bin(.lt, try b.varRef(idx_d.var_id), try b.param(p_n_pairs)), &.{ eid_d.stmt_id, if_valid_eid }, &.{});

    return try b.finish(&.{ idx_d.stmt_id, if_in_bounds });
}

/// Portable Tier 1 FITQ 2.0 `V2_PLAIN8` Wave32 `dot4_i8` GEMV (1 wave per output row).
/// Matches `fitq2_plain8_wave32.hip`:
///   - weights are XOR-encoded unsigned bytes (`q ^ 0x80808080u` -> signed `i8x4`)
///   - activation block scale `x_scale[b]` covers 128 elements (32 `u32` words = 1 word/lane)
///   - output multiplies accumulated FP32 sum by per-row `w_scale[row]` and stores FP16.
/// Grid: (n_out, 1, 1), Block: (32, 1, 1).
pub fn buildFitq2Dot4GemvF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = ast.wave_size;

    var b = ast.Builder.init(allocator, "fitq2_dot4_gemv_f16", block_threads);
    errdefer b.deinit();

    const p_w = try b.addParam("w_plain8_u32", .ptr_const, .u32);
    const p_x = try b.addParam("x_i8x4", .ptr_const, .u32);
    const p_w_scale = try b.addParam("w_scale", .ptr_const, .f32);
    const p_x_scale = try b.addParam("x_scale", .ptr_const, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_k_blocks = try b.addParam("k_blocks", .scalar, .u32);
    const p_n_out = try b.addParam("n_out", .scalar, .u32);

    const row_d = try b.declVar("row", .u32, false, try b.blockId(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const k_words_d = try b.declVar("k_words", .u32, false, try b.bin(.shl, try b.param(p_k_blocks), try b.constU32(5)));
    const row_base_d = try b.declVar("row_base", .u32, false, try b.bin(.mul, try b.varRef(row_d.var_id), try b.varRef(k_words_d.var_id)));
    const acc_f_d = try b.declVar("acc_f", .f32, true, try b.constF32(0.0));

    // One 128-elem block per iteration: 1 word (4 elements) per lane across Wave32.
    const ib = try b.addLoopIterVar("b", .u32);
    const w_idx = try b.bin(.add, try b.bin(.shl, try b.varRef(ib), try b.constU32(5)), try b.varRef(lane_d.var_id));
    const qw_raw = try b.loadGlobal(p_w, try b.bin(.add, try b.varRef(row_base_d.var_id), w_idx), .nontemporal);
    const qw_s8 = try b.bin(.bit_xor, qw_raw, try b.constU32(0x8080_8080));
    const x_word = try b.loadGlobal(p_x, w_idx, .cached);
    const lane_dot_d = try b.declVar("lane_dot", .i32, false, try b.dot4I8(qw_s8, x_word, try b.constI32(0)));
    const blk_sum_d = try b.declVar("blk_sum", .f32, false, try b.waveSum(try b.cast(.f32, try b.varRef(lane_dot_d.var_id))));
    const x_sc = try b.loadGlobal(p_x_scale, try b.varRef(ib), .cached);
    const acc_upd = try b.assign(acc_f_d.var_id, try b.fma(try b.varRef(blk_sum_d.var_id), x_sc, try b.varRef(acc_f_d.var_id)));
    const loop_b = try b.loop(ib, try b.constU32(0), try b.param(p_k_blocks), try b.constU32(1), &.{ lane_dot_d.stmt_id, blk_sum_d.stmt_id, acc_upd });

    const out_val = try b.bin(.mul, try b.varRef(acc_f_d.var_id), try b.loadGlobal(p_w_scale, try b.varRef(row_d.var_id), .cached));
    const st_out = try b.storeGlobal(p_out, try b.varRef(row_d.var_id), out_val, .cached);
    const if_lane0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_out}, &.{});

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_n_out)),
        &.{ k_words_d.stmt_id, row_base_d.stmt_id, acc_f_d.stmt_id, loop_b, if_lane0 },
        &.{},
    );

    return try b.finish(&.{ row_d.stmt_id, lane_d.stmt_id, guard });
}

/// Paged / ring KV cache writer helper (`kv_o1` / standard attention):
/// copies `[kv_dim]` K and V slices per token into `k_cache[slot, :]` and `v_cache[slot, :]`.
/// Skips sentinel/invalid slots where `slot >= max_slots`.
/// Grid: (num_tokens, 1, 1), Block: (256, 1, 1).
pub fn buildKvO1WriteF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "kv_o1_write_f16", block_threads);
    errdefer b.deinit();

    const p_k_in = try b.addParam("k_in", .ptr_const, .f16);
    const p_v_in = try b.addParam("v_in", .ptr_const, .f16);
    const p_slot_map = try b.addParam("slot_map", .ptr_const, .u32);
    const p_k_cache = try b.addParam("k_cache", .ptr_mut, .f16);
    const p_v_cache = try b.addParam("v_cache", .ptr_mut, .f16);
    const p_num_tokens = try b.addParam("num_tokens", .scalar, .u32);
    const p_kv_dim = try b.addParam("kv_dim", .scalar, .u32);
    const p_max_slots = try b.addParam("max_slots", .scalar, .u32);

    const tok_d = try b.declVar("tok", .u32, false, try b.blockId(.x));
    const slot_d = try b.declVar("slot", .u32, false, try b.loadGlobal(p_slot_map, try b.varRef(tok_d.var_id), .cached));
    const src_base_d = try b.declVar("src_base", .u32, false, try b.bin(.mul, try b.varRef(tok_d.var_id), try b.param(p_kv_dim)));
    const dst_base_d = try b.declVar("dst_base", .u32, false, try b.bin(.mul, try b.varRef(slot_d.var_id), try b.param(p_kv_dim)));

    const id = try b.addLoopIterVar("d", .u32);
    const src_i = try b.bin(.add, try b.varRef(src_base_d.var_id), try b.varRef(id));
    const dst_i = try b.bin(.add, try b.varRef(dst_base_d.var_id), try b.varRef(id));
    const st_k = try b.storeGlobal(p_k_cache, dst_i, try b.loadGlobal(p_k_in, src_i, .nontemporal), .nontemporal);
    const st_v = try b.storeGlobal(p_v_cache, dst_i, try b.loadGlobal(p_v_in, src_i, .nontemporal), .nontemporal);
    const copy_loop = try b.loop(id, try b.tid(.x), try b.param(p_kv_dim), try b.constU32(block_threads), &.{ st_k, st_v });

    const if_slot = try b.ifStmt(try b.bin(.lt, try b.varRef(slot_d.var_id), try b.param(p_max_slots)), &.{ src_base_d.stmt_id, dst_base_d.stmt_id, copy_loop }, &.{});
    const if_tok = try b.ifStmt(try b.bin(.lt, try b.varRef(tok_d.var_id), try b.param(p_num_tokens)), &.{ slot_d.stmt_id, if_slot }, &.{});

    return try b.finish(&.{ tok_d.stmt_id, if_tok });
}

/// Numerically stable row-wise scaled softmax helper (`attn` / `kv_o1`):
///   out[row, i] = exp(x[row, i] * scale - max_row) / sum_j exp(x[row, j] * scale - max_row)
/// Grid: (num_rows, 1, 1), Block: (256, 1, 1).
pub fn buildAttnScaleSoftmaxRowF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "attn_scale_softmax_row_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_rows = try b.addParam("num_rows", .scalar, .u32);
    const p_cols = try b.addParam("cols", .scalar, .u32);
    const p_scale = try b.addParam("scale", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);

    const tid_x = try b.tid(.x);
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const row_d = try b.declVar("row", .u32, false, try b.blockId(.x));
    const row_base_d = try b.declVar("row_base", .u32, false, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_cols)));

    // Pass 1: row max of scaled inputs.
    const lmax_d = try b.declVar("lmax", .f32, true, try b.constF32(-1.0e30));
    const it1 = try b.addLoopIterVar("i1", .u32);
    const sv1_d = try b.declVar("sv1", .f32, false, try b.bin(.mul, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(row_base_d.var_id), try b.varRef(it1)), .cached), try b.param(p_scale)));
    const upd_max = try b.assign(lmax_d.var_id, try b.varRef(sv1_d.var_id));
    const if_gt = try b.ifStmt(try b.bin(.gt, try b.varRef(sv1_d.var_id), try b.varRef(lmax_d.var_id)), &.{upd_max}, &.{});
    const loop1 = try b.loop(it1, tid_x, try b.param(p_cols), try b.constU32(block_threads), &.{ sv1_d.stmt_id, if_gt });

    const wmax_d = try b.declVar("wmax", .f32, false, try b.waveMax(try b.varRef(lmax_d.var_id)));
    const st_wmax = try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wmax_d.var_id));
    const if_l0a = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_wmax}, &.{});
    const bar1 = try b.barrier();
    const pmax_d = try b.declVar("pmax", .f32, true, try b.constF32(-1.0e30));
    const ld_pmax = try b.assign(pmax_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)));
    const if_vw1 = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_pmax}, &.{});
    const row_max_d = try b.declVar("row_max", .f32, false, try b.waveMax(try b.varRef(pmax_d.var_id)));

    // Pass 2: sum exp(x * scale - row_max).
    const lsum_d = try b.declVar("lsum", .f32, true, try b.constF32(0.0));
    const it2 = try b.addLoopIterVar("i2", .u32);
    const sv2 = try b.bin(.mul, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(row_base_d.var_id), try b.varRef(it2)), .cached), try b.param(p_scale));
    const ev2 = try b.exp(try b.bin(.sub, sv2, try b.varRef(row_max_d.var_id)));
    const add_sum = try b.assign(lsum_d.var_id, try b.bin(.add, try b.varRef(lsum_d.var_id), ev2));
    const loop2 = try b.loop(it2, tid_x, try b.param(p_cols), try b.constU32(block_threads), &.{add_sum});

    const bar_reuse = try b.barrier();
    const wsum_d = try b.declVar("wsum", .f32, false, try b.waveSum(try b.varRef(lsum_d.var_id)));
    const st_wsum = try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wsum_d.var_id));
    const if_l0b = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_wsum}, &.{});
    const bar2 = try b.barrier();
    const psum_d = try b.declVar("psum", .f32, true, try b.constF32(0.0));
    const ld_psum = try b.assign(psum_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)));
    const if_vw2 = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_psum}, &.{});
    const row_sum_d = try b.declVar("row_sum", .f32, false, try b.waveSum(try b.varRef(psum_d.var_id)));

    const inv_sum_d = try b.declVar("inv_sum", .f32, true, try b.constF32(0.0));
    const set_inv = try b.assign(inv_sum_d.var_id, try b.bin(.div, try b.constF32(1.0), try b.varRef(row_sum_d.var_id)));
    const if_pos = try b.ifStmt(try b.bin(.gt, try b.varRef(row_sum_d.var_id), try b.constF32(0.0)), &.{set_inv}, &.{});

    // Pass 3: write normalized probabilities.
    const it3 = try b.addLoopIterVar("i3", .u32);
    const idx3 = try b.bin(.add, try b.varRef(row_base_d.var_id), try b.varRef(it3));
    const sv3 = try b.bin(.mul, try b.loadGlobal(p_x, idx3, .cached), try b.param(p_scale));
    const p3 = try b.bin(.mul, try b.exp(try b.bin(.sub, sv3, try b.varRef(row_max_d.var_id))), try b.varRef(inv_sum_d.var_id));
    const st_out = try b.storeGlobal(p_out, idx3, p3, .nontemporal);
    const loop3 = try b.loop(it3, tid_x, try b.param(p_cols), try b.constU32(block_threads), &.{st_out});

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_num_rows)),
        &.{
            row_base_d.stmt_id,
            lmax_d.stmt_id,
            loop1,
            wmax_d.stmt_id,
            if_l0a,
            bar1,
            pmax_d.stmt_id,
            if_vw1,
            row_max_d.stmt_id,
            lsum_d.stmt_id,
            loop2,
            bar_reuse,
            wsum_d.stmt_id,
            if_l0b,
            bar2,
            psum_d.stmt_id,
            if_vw2,
            row_sum_d.stmt_id,
            inv_sum_d.stmt_id,
            if_pos,
            loop3,
        },
        &.{},
    );

    return try b.finish(&.{ lane_d.stmt_id, wave_d.stmt_id, row_d.stmt_id, guard });
}

pub fn buildAllTier1K3bOps(allocator: std.mem.Allocator) ![8]ast.Kernel {
    var k0 = try buildRmsNormResidualAddF16(allocator);
    errdefer k0.deinit(allocator);
    var k1 = try buildPreprocessAbsmaxI8QuantRowF16(allocator);
    errdefer k1.deinit(allocator);
    var k2 = try buildMoeSortHistogramU32(allocator);
    errdefer k2.deinit(allocator);
    var k3 = try buildMoeSortPrefixSumU32(allocator);
    errdefer k3.deinit(allocator);
    var k4 = try buildMoeSortScatterU32(allocator);
    errdefer k4.deinit(allocator);
    var k5 = try buildFitq2Dot4GemvF16(allocator);
    errdefer k5.deinit(allocator);
    var k6 = try buildKvO1WriteF16(allocator);
    errdefer k6.deinit(allocator);
    var k7 = try buildAttnScaleSoftmaxRowF16(allocator);
    errdefer k7.deinit(allocator);
    return .{ k0, k1, k2, k3, k4, k5, k6, k7 };
}

// ============================================================================
// Wave K3c — Portable tiled GEMMs, KV-O1 online-softmax read & elementwise ops
// ============================================================================

/// `sqrt(2 / pi)` constant for tanh-approximated GeLU (`gelu_mul_f16`).
pub const sqrt_2_over_pi: f32 = 0.7978845608028654;

/// Portable single-wave 16x16 tiled FP16 dense GEMM with FP32 accumulation:
///   C[M, N] = A[M, K] * B[K, N]
/// Uses the `wmma_16x16_f16` IR primitive (RDNA3 WMMA, RDNA1/2 FMA fallback,
/// Metal 4 `simdgroup_multiply_accumulate`, Vulkan SPIR-V 1.6 cooperative matrix).
/// Zero-pads edge tiles cleanly inside LDS for arbitrary M, N, K.
/// Grid: (ceil(N / 16), ceil(M / 16), 1), Block: (32, 1, 1).
pub fn buildDenseGemmWmma16x16F16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = ast.wave_size;

    var b = ast.Builder.init(allocator, "dense_gemm_wmma_16x16_f16", block_threads);
    errdefer b.deinit();

    const p_a = try b.addParam("a", .ptr_const, .f16);
    const p_b = try b.addParam("b", .ptr_const, .f16);
    const p_c = try b.addParam("c", .ptr_mut, .f16);
    const p_m = try b.addParam("m_dim", .scalar, .u32);
    const p_n = try b.addParam("n_dim", .scalar, .u32);
    const p_k = try b.addParam("k_dim", .scalar, .u32);

    const s_a = try b.addLds("s_a", .f16, 256);
    const s_b = try b.addLds("s_b", .f16, 256);
    const s_c = try b.addLds("s_c", .f32, 256);
    const s_d = try b.addLds("s_d", .f32, 256);

    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const tile_m_d = try b.declVar("tile_m", .u32, false, try b.bin(.shl, try b.blockId(.y), try b.constU32(4)));
    const tile_n_d = try b.declVar("tile_n", .u32, false, try b.bin(.shl, try b.blockId(.x), try b.constU32(4)));

    // Zero accumulator tile in LDS (256 elements / 32 lanes = 8 elements/lane).
    const iz = try b.addLoopIterVar("iz", .u32);
    const z_c = try b.storeLds(s_c, try b.varRef(iz), try b.constF32(0.0));
    const loop_zero = try b.loop(iz, try b.varRef(lane_d.var_id), try b.constU32(256), try b.constU32(block_threads), &.{z_c});
    const bar_zero = try b.barrier();

    // K-tile loop (step = 16).
    const k0 = try b.addLoopIterVar("k0", .u32);

    // Cooperative load of A[tile_m..+16, k0..+16] and B[k0..+16, tile_n..+16].
    const il = try b.addLoopIterVar("il", .u32);
    const r_d = try b.declVar("r", .u32, false, try b.bin(.shr, try b.varRef(il), try b.constU32(4)));
    const col_d = try b.declVar("col", .u32, false, try b.bin(.bit_and, try b.varRef(il), try b.constU32(15)));

    const gm_d = try b.declVar("gm", .u32, false, try b.bin(.add, try b.varRef(tile_m_d.var_id), try b.varRef(r_d.var_id)));
    const gka_d = try b.declVar("gka", .u32, false, try b.bin(.add, try b.varRef(k0), try b.varRef(col_d.var_id)));
    const av_d = try b.declVar("av", .f32, true, try b.constF32(0.0));
    const ld_a = try b.assign(av_d.var_id, try b.loadGlobal(p_a, try b.bin(.add, try b.bin(.mul, try b.varRef(gm_d.var_id), try b.param(p_k)), try b.varRef(gka_d.var_id)), .cached));
    const if_a = try b.ifStmt(try b.bin(.logical_and, try b.bin(.lt, try b.varRef(gm_d.var_id), try b.param(p_m)), try b.bin(.lt, try b.varRef(gka_d.var_id), try b.param(p_k))), &.{ld_a}, &.{});
    const st_a = try b.storeLds(s_a, try b.varRef(il), try b.varRef(av_d.var_id));

    const gkb_d = try b.declVar("gkb", .u32, false, try b.bin(.add, try b.varRef(k0), try b.varRef(r_d.var_id)));
    const gn_d = try b.declVar("gn", .u32, false, try b.bin(.add, try b.varRef(tile_n_d.var_id), try b.varRef(col_d.var_id)));
    const bv_d = try b.declVar("bv", .f32, true, try b.constF32(0.0));
    const ld_b = try b.assign(bv_d.var_id, try b.loadGlobal(p_b, try b.bin(.add, try b.bin(.mul, try b.varRef(gkb_d.var_id), try b.param(p_n)), try b.varRef(gn_d.var_id)), .nontemporal));
    const if_b = try b.ifStmt(try b.bin(.logical_and, try b.bin(.lt, try b.varRef(gkb_d.var_id), try b.param(p_k)), try b.bin(.lt, try b.varRef(gn_d.var_id), try b.param(p_n))), &.{ld_b}, &.{});
    const st_b = try b.storeLds(s_b, try b.varRef(il), try b.varRef(bv_d.var_id));

    const loop_load = try b.loop(il, try b.varRef(lane_d.var_id), try b.constU32(256), try b.constU32(block_threads), &.{
        r_d.stmt_id,
        col_d.stmt_id,
        gm_d.stmt_id,
        gka_d.stmt_id,
        av_d.stmt_id,
        if_a,
        st_a,
        gkb_d.stmt_id,
        gn_d.stmt_id,
        bv_d.stmt_id,
        if_b,
        st_b,
    });
    const bar_ld = try b.barrier();

    const wm = try b.wmma16x16F16(
        s_a,
        try b.constU32(0),
        try b.constU32(16),
        s_b,
        try b.constU32(0),
        try b.constU32(16),
        s_c,
        try b.constU32(0),
        try b.constU32(16),
        s_d,
        try b.constU32(0),
        try b.constU32(16),
    );
    const bar_wm = try b.barrier();

    const ic = try b.addLoopIterVar("ic", .u32);
    const st_cd = try b.storeLds(s_c, try b.varRef(ic), try b.loadLds(s_d, try b.varRef(ic)));
    const loop_copy = try b.loop(ic, try b.varRef(lane_d.var_id), try b.constU32(256), try b.constU32(block_threads), &.{st_cd});
    const bar_cp = try b.barrier();

    const loop_k = try b.loop(k0, try b.constU32(0), try b.param(p_k), try b.constU32(16), &.{
        loop_load,
        bar_ld,
        wm,
        bar_wm,
        loop_copy,
        bar_cp,
    });

    // Store accumulated 16x16 tile to C[M, N] with exact edge bounds guards.
    const io = try b.addLoopIterVar("io", .u32);
    const om_d = try b.declVar("om", .u32, false, try b.bin(.add, try b.varRef(tile_m_d.var_id), try b.bin(.shr, try b.varRef(io), try b.constU32(4))));
    const on_d = try b.declVar("on", .u32, false, try b.bin(.add, try b.varRef(tile_n_d.var_id), try b.bin(.bit_and, try b.varRef(io), try b.constU32(15))));
    const c_off = try b.bin(.add, try b.bin(.mul, try b.varRef(om_d.var_id), try b.param(p_n)), try b.varRef(on_d.var_id));
    const st_c = try b.storeGlobal(p_c, c_off, try b.loadLds(s_c, try b.varRef(io)), .nontemporal);
    const if_c = try b.ifStmt(try b.bin(.logical_and, try b.bin(.lt, try b.varRef(om_d.var_id), try b.param(p_m)), try b.bin(.lt, try b.varRef(on_d.var_id), try b.param(p_n))), &.{st_c}, &.{});
    const loop_store = try b.loop(io, try b.varRef(lane_d.var_id), try b.constU32(256), try b.constU32(block_threads), &.{ om_d.stmt_id, on_d.stmt_id, if_c });

    const guard = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.lt, try b.varRef(tile_m_d.var_id), try b.param(p_m)), try b.bin(.lt, try b.varRef(tile_n_d.var_id), try b.param(p_n))),
        &.{ loop_zero, bar_zero, loop_k, loop_store },
        &.{},
    );

    return try b.finish(&.{ lane_d.stmt_id, tile_m_d.stmt_id, tile_n_d.stmt_id, guard });
}

/// Portable 4-wave INT8x4 `dot4_i8` dense GEMM with LDS weight-tile reuse across 4 rows:
///   out[m, n] = w_scale[n] * sum_{b=0..k_blocks-1} x_scale[m, b] * dot(x_i8x4[m, b], w_i8x4[n, b])
/// Each CTA stages one 128-elem (32-word) weight tile into LDS once and reuses it across 4 rows.
/// Grid: (n_out, ceil(m_rows / 4), 1), Block: (128, 1, 1).
pub fn buildDenseGemmDot4I8F16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 128;

    var b = ast.Builder.init(allocator, "dense_gemm_dot4_i8_f16", block_threads);
    errdefer b.deinit();

    const p_w = try b.addParam("w_i8x4", .ptr_const, .u32);
    const p_x = try b.addParam("x_i8x4", .ptr_const, .u32);
    const p_w_scale = try b.addParam("w_scale", .ptr_const, .f32);
    const p_x_scale = try b.addParam("x_scale", .ptr_const, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_rows = try b.addParam("m_rows", .scalar, .u32);
    const p_n_out = try b.addParam("n_out", .scalar, .u32);
    const p_k_blocks = try b.addParam("k_blocks", .scalar, .u32);

    const s_w = try b.addLds("s_w", .u32, ast.wave_size);

    const col_d = try b.declVar("col", .u32, false, try b.blockId(.x));
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const m_row_d = try b.declVar("m_row", .u32, false, try b.bin(.add, try b.bin(.shl, try b.blockId(.y), try b.constU32(2)), try b.varRef(wave_d.var_id)));
    const k_words_d = try b.declVar("k_words", .u32, false, try b.bin(.shl, try b.param(p_k_blocks), try b.constU32(5)));
    const w_base_d = try b.declVar("w_base", .u32, false, try b.bin(.mul, try b.varRef(col_d.var_id), try b.varRef(k_words_d.var_id)));
    const x_base_d = try b.declVar("x_base", .u32, false, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.varRef(k_words_d.var_id)));
    const xs_base_d = try b.declVar("xs_base", .u32, false, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.param(p_k_blocks)));
    const acc_d = try b.declVar("acc_f", .f32, true, try b.constF32(0.0));

    const ib = try b.addLoopIterVar("b", .u32);
    const w_idx = try b.bin(.add, try b.bin(.shl, try b.varRef(ib), try b.constU32(5)), try b.varRef(lane_d.var_id));
    const st_sw = try b.storeLds(s_w, try b.varRef(lane_d.var_id), try b.loadGlobal(p_w, try b.bin(.add, try b.varRef(w_base_d.var_id), w_idx), .nontemporal));
    const if_w0_ld = try b.ifStmt(try b.bin(.eq, try b.varRef(wave_d.var_id), try b.constU32(0)), &.{st_sw}, &.{});
    const bar_ld = try b.barrier();

    const xv_d = try b.declVar("xv", .u32, true, try b.constU32(0));
    const ld_x = try b.assign(xv_d.var_id, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(x_base_d.var_id), w_idx), .cached));
    const if_xm = try b.ifStmt(try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows)), &.{ld_x}, &.{});
    const dot_d = try b.declVar("lane_dot", .i32, false, try b.dot4I8(try b.loadLds(s_w, try b.varRef(lane_d.var_id)), try b.varRef(xv_d.var_id), try b.constI32(0)));
    const blk_sum_d = try b.declVar("blk_sum", .f32, false, try b.waveSum(try b.cast(.f32, try b.varRef(dot_d.var_id))));
    const xsc_d = try b.declVar("xsc", .f32, true, try b.constF32(0.0));
    const ld_xs = try b.assign(xsc_d.var_id, try b.loadGlobal(p_x_scale, try b.bin(.add, try b.varRef(xs_base_d.var_id), try b.varRef(ib)), .cached));
    const if_xsm = try b.ifStmt(try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows)), &.{ld_xs}, &.{});
    const acc_upd = try b.assign(acc_d.var_id, try b.fma(try b.varRef(blk_sum_d.var_id), try b.varRef(xsc_d.var_id), try b.varRef(acc_d.var_id)));
    const bar_end = try b.barrier();
    const loop_b = try b.loop(ib, try b.constU32(0), try b.param(p_k_blocks), try b.constU32(1), &.{
        if_w0_ld,
        bar_ld,
        xv_d.stmt_id,
        if_xm,
        dot_d.stmt_id,
        blk_sum_d.stmt_id,
        xsc_d.stmt_id,
        if_xsm,
        acc_upd,
        bar_end,
    });

    const out_off = try b.bin(.add, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.param(p_n_out)), try b.varRef(col_d.var_id));
    const out_val = try b.bin(.mul, try b.varRef(acc_d.var_id), try b.loadGlobal(p_w_scale, try b.varRef(col_d.var_id), .cached));
    const st_out = try b.storeGlobal(p_out, out_off, out_val, .nontemporal);
    const if_store = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows))),
        &.{st_out},
        &.{},
    );

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(col_d.var_id), try b.param(p_n_out)),
        &.{ k_words_d.stmt_id, w_base_d.stmt_id, x_base_d.stmt_id, xs_base_d.stmt_id, acc_d.stmt_id, loop_b, if_store },
        &.{},
    );

    return try b.finish(&.{ col_d.stmt_id, wave_d.stmt_id, lane_d.stmt_id, m_row_d.stmt_id, guard });
}

/// Portable multi-row (`M > 1`) HI2 v7 `dot4_i8` GEMM companion to `hi2_v7_dot4_gemv_f16`.
/// Stages one 32-word weight tile into LDS once per CTA and reuses it across 4 output rows
/// (`w_scale[n]` FP16, `x_scale[m]` FP32).
/// Grid: (n_out, ceil(m_rows / 4), 1), Block: (128, 1, 1).
pub fn buildHi2V7Dot4GemmF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 128;

    var b = ast.Builder.init(allocator, "hi2_v7_dot4_gemm_f16", block_threads);
    errdefer b.deinit();

    const p_w = try b.addParam("w_i8x4", .ptr_const, .u32);
    const p_x = try b.addParam("x_i8x4", .ptr_const, .u32);
    const p_w_scale = try b.addParam("w_scale", .ptr_const, .f16);
    const p_x_scale = try b.addParam("x_scale", .ptr_const, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_rows = try b.addParam("m_rows", .scalar, .u32);
    const p_n_out = try b.addParam("n_out", .scalar, .u32);
    const p_k_words = try b.addParam("k_words", .scalar, .u32);

    const s_w = try b.addLds("s_w", .u32, ast.wave_size);

    const col_d = try b.declVar("col", .u32, false, try b.blockId(.x));
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const m_row_d = try b.declVar("m_row", .u32, false, try b.bin(.add, try b.bin(.shl, try b.blockId(.y), try b.constU32(2)), try b.varRef(wave_d.var_id)));
    const w_base_d = try b.declVar("w_base", .u32, false, try b.bin(.mul, try b.varRef(col_d.var_id), try b.param(p_k_words)));
    const x_base_d = try b.declVar("x_base", .u32, false, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.param(p_k_words)));
    const acc_d = try b.declVar("acc", .i32, true, try b.constI32(0));

    // Stream weights in 32-word tiles through LDS so all 4 waves reuse each loaded word.
    const t0 = try b.addLoopIterVar("t0", .u32);
    const ki_d = try b.declVar("ki", .u32, false, try b.bin(.add, try b.varRef(t0), try b.varRef(lane_d.var_id)));
    const wv_d = try b.declVar("wv", .u32, true, try b.constU32(0));
    const ld_w = try b.assign(wv_d.var_id, try b.loadGlobal(p_w, try b.bin(.add, try b.varRef(w_base_d.var_id), try b.varRef(ki_d.var_id)), .nontemporal));
    const if_wk = try b.ifStmt(try b.bin(.lt, try b.varRef(ki_d.var_id), try b.param(p_k_words)), &.{ld_w}, &.{});
    const st_sw = try b.storeLds(s_w, try b.varRef(lane_d.var_id), try b.varRef(wv_d.var_id));
    const if_w0 = try b.ifStmt(try b.bin(.eq, try b.varRef(wave_d.var_id), try b.constU32(0)), &.{ wv_d.stmt_id, if_wk, st_sw }, &.{});
    const bar_ld = try b.barrier();

    const xv_d = try b.declVar("xv", .u32, true, try b.constU32(0));
    const ld_x = try b.assign(xv_d.var_id, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(x_base_d.var_id), try b.varRef(ki_d.var_id)), .cached));
    const if_xk = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows)), try b.bin(.lt, try b.varRef(ki_d.var_id), try b.param(p_k_words))),
        &.{ld_x},
        &.{},
    );
    const acc_upd = try b.assign(acc_d.var_id, try b.dot4I8(try b.loadLds(s_w, try b.varRef(lane_d.var_id)), try b.varRef(xv_d.var_id), try b.varRef(acc_d.var_id)));
    const bar_end = try b.barrier();
    const loop_t = try b.loop(t0, try b.constU32(0), try b.param(p_k_words), try b.constU32(ast.wave_size), &.{
        ki_d.stmt_id,
        if_w0,
        bar_ld,
        xv_d.stmt_id,
        if_xk,
        acc_upd,
        bar_end,
    });

    const total_d = try b.declVar("total", .f32, false, try b.waveSum(try b.cast(.f32, try b.varRef(acc_d.var_id))));
    const sc_d = try b.declVar(
        "scale",
        .f32,
        false,
        try b.bin(.mul, try b.loadGlobal(p_w_scale, try b.varRef(col_d.var_id), .cached), try b.loadGlobal(p_x_scale, try b.varRef(m_row_d.var_id), .cached)),
    );
    const out_off = try b.bin(.add, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.param(p_n_out)), try b.varRef(col_d.var_id));
    const st_out = try b.storeGlobal(p_out, out_off, try b.bin(.mul, try b.varRef(total_d.var_id), try b.varRef(sc_d.var_id)), .nontemporal);
    const if_store = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows))),
        &.{ sc_d.stmt_id, st_out },
        &.{},
    );

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(col_d.var_id), try b.param(p_n_out)),
        &.{ w_base_d.stmt_id, x_base_d.stmt_id, acc_d.stmt_id, loop_t, total_d.stmt_id, if_store },
        &.{},
    );

    return try b.finish(&.{ col_d.stmt_id, wave_d.stmt_id, lane_d.stmt_id, m_row_d.stmt_id, guard });
}

/// Portable multi-row (`M > 1`) FITQ 2.0 `V2_PLAIN8` `dot4_i8` GEMM companion to
/// `fitq2_dot4_gemv_f16`. Decodes `q ^ 0x80808080u` once per 128-elem weight block
/// into LDS and reuses it across 4 output rows with per-row `w_scale` and per-(m, block) `x_scale`.
/// Grid: (n_out, ceil(m_rows / 4), 1), Block: (128, 1, 1).
pub fn buildFitq2Dot4GemmF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 128;

    var b = ast.Builder.init(allocator, "fitq2_dot4_gemm_f16", block_threads);
    errdefer b.deinit();

    const p_w = try b.addParam("w_plain8_u32", .ptr_const, .u32);
    const p_x = try b.addParam("x_i8x4", .ptr_const, .u32);
    const p_w_scale = try b.addParam("w_scale", .ptr_const, .f32);
    const p_x_scale = try b.addParam("x_scale", .ptr_const, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_rows = try b.addParam("m_rows", .scalar, .u32);
    const p_n_out = try b.addParam("n_out", .scalar, .u32);
    const p_k_blocks = try b.addParam("k_blocks", .scalar, .u32);

    const s_w = try b.addLds("s_w", .u32, ast.wave_size);

    const col_d = try b.declVar("col", .u32, false, try b.blockId(.x));
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const m_row_d = try b.declVar("m_row", .u32, false, try b.bin(.add, try b.bin(.shl, try b.blockId(.y), try b.constU32(2)), try b.varRef(wave_d.var_id)));
    const k_words_d = try b.declVar("k_words", .u32, false, try b.bin(.shl, try b.param(p_k_blocks), try b.constU32(5)));
    const w_base_d = try b.declVar("w_base", .u32, false, try b.bin(.mul, try b.varRef(col_d.var_id), try b.varRef(k_words_d.var_id)));
    const x_base_d = try b.declVar("x_base", .u32, false, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.varRef(k_words_d.var_id)));
    const xs_base_d = try b.declVar("xs_base", .u32, false, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.param(p_k_blocks)));
    const acc_f_d = try b.declVar("acc_f", .f32, true, try b.constF32(0.0));

    const ib = try b.addLoopIterVar("b", .u32);
    const w_idx = try b.bin(.add, try b.bin(.shl, try b.varRef(ib), try b.constU32(5)), try b.varRef(lane_d.var_id));
    const qw_s8 = try b.bin(.bit_xor, try b.loadGlobal(p_w, try b.bin(.add, try b.varRef(w_base_d.var_id), w_idx), .nontemporal), try b.constU32(0x8080_8080));
    const st_sw = try b.storeLds(s_w, try b.varRef(lane_d.var_id), qw_s8);
    const if_w0 = try b.ifStmt(try b.bin(.eq, try b.varRef(wave_d.var_id), try b.constU32(0)), &.{st_sw}, &.{});
    const bar_ld = try b.barrier();

    const xv_d = try b.declVar("xv", .u32, true, try b.constU32(0));
    const ld_x = try b.assign(xv_d.var_id, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(x_base_d.var_id), w_idx), .cached));
    const if_xm = try b.ifStmt(try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows)), &.{ld_x}, &.{});
    const dot_d = try b.declVar("lane_dot", .i32, false, try b.dot4I8(try b.loadLds(s_w, try b.varRef(lane_d.var_id)), try b.varRef(xv_d.var_id), try b.constI32(0)));
    const blk_sum_d = try b.declVar("blk_sum", .f32, false, try b.waveSum(try b.cast(.f32, try b.varRef(dot_d.var_id))));
    const xsc_d = try b.declVar("xsc", .f32, true, try b.constF32(0.0));
    const ld_xs = try b.assign(xsc_d.var_id, try b.loadGlobal(p_x_scale, try b.bin(.add, try b.varRef(xs_base_d.var_id), try b.varRef(ib)), .cached));
    const if_xsm = try b.ifStmt(try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows)), &.{ld_xs}, &.{});
    const acc_upd = try b.assign(acc_f_d.var_id, try b.fma(try b.varRef(blk_sum_d.var_id), try b.varRef(xsc_d.var_id), try b.varRef(acc_f_d.var_id)));
    const bar_end = try b.barrier();
    const loop_b = try b.loop(ib, try b.constU32(0), try b.param(p_k_blocks), try b.constU32(1), &.{
        if_w0,
        bar_ld,
        xv_d.stmt_id,
        if_xm,
        dot_d.stmt_id,
        blk_sum_d.stmt_id,
        xsc_d.stmt_id,
        if_xsm,
        acc_upd,
        bar_end,
    });

    const out_off = try b.bin(.add, try b.bin(.mul, try b.varRef(m_row_d.var_id), try b.param(p_n_out)), try b.varRef(col_d.var_id));
    const out_val = try b.bin(.mul, try b.varRef(acc_f_d.var_id), try b.loadGlobal(p_w_scale, try b.varRef(col_d.var_id), .cached));
    const st_out = try b.storeGlobal(p_out, out_off, out_val, .nontemporal);
    const if_store = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), try b.bin(.lt, try b.varRef(m_row_d.var_id), try b.param(p_m_rows))),
        &.{st_out},
        &.{},
    );

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(col_d.var_id), try b.param(p_n_out)),
        &.{ k_words_d.stmt_id, w_base_d.stmt_id, x_base_d.stmt_id, xs_base_d.stmt_id, acc_f_d.stmt_id, loop_b, if_store },
        &.{},
    );

    return try b.finish(&.{ col_d.stmt_id, wave_d.stmt_id, lane_d.stmt_id, m_row_d.stmt_id, guard });
}

/// O(1)-LDS online-softmax paged/ring GQA decode attention reader (`kv_o1`):
///   out[q_head, d] = sum_t softmax(scale * dot(q[q_head], k[slot_map[t], kv_head])) * v[slot_map[t], kv_head, d]
/// Uses only 32 B of LDS (`s_red[8]`) regardless of `seq_len` (262K+ safe), supports
/// `head_dim <= 256`, and safely skips sentinel entries where `slot >= max_slots`.
/// Grid: (num_q_heads, 1, 1), Block: (256, 1, 1).
pub fn buildKvO1DecodeAttnRowF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "kv_o1_decode_attn_row_f16", block_threads);
    errdefer b.deinit();

    const p_q = try b.addParam("q", .ptr_const, .f16);
    const p_k = try b.addParam("k_cache", .ptr_const, .f16);
    const p_v = try b.addParam("v_cache", .ptr_const, .f16);
    const p_slot_map = try b.addParam("slot_map", .ptr_const, .u32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_q_heads = try b.addParam("num_q_heads", .scalar, .u32);
    const p_gqa_ratio = try b.addParam("gqa_ratio", .scalar, .u32);
    const p_head_dim = try b.addParam("head_dim", .scalar, .u32);
    const p_kv_dim = try b.addParam("kv_dim", .scalar, .u32);
    const p_seq_len = try b.addParam("seq_len", .scalar, .u32);
    const p_max_slots = try b.addParam("max_slots", .scalar, .u32);
    const p_scale = try b.addParam("scale", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);

    const qh_d = try b.declVar("qh", .u32, false, try b.blockId(.x));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());

    const kv_head_d = try b.declVar("kv_head", .u32, false, try b.bin(.div, try b.varRef(qh_d.var_id), try b.param(p_gqa_ratio)));
    const q_base_d = try b.declVar("q_base", .u32, false, try b.bin(.mul, try b.varRef(qh_d.var_id), try b.param(p_head_dim)));
    const kv_h_off_d = try b.declVar("kv_h_off", .u32, false, try b.bin(.mul, try b.varRef(kv_head_d.var_id), try b.param(p_head_dim)));

    const q_val_d = try b.declVar("q_val", .f32, true, try b.constF32(0.0));
    const ld_q = try b.assign(q_val_d.var_id, try b.loadGlobal(p_q, try b.bin(.add, try b.varRef(q_base_d.var_id), try b.varRef(tid_d.var_id)), .cached));
    const if_qd = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)), &.{ld_q}, &.{});

    const m_cur_d = try b.declVar("m_cur", .f32, true, try b.constF32(-1.0e30));
    const l_cur_d = try b.declVar("l_cur", .f32, true, try b.constF32(0.0));
    const acc_d = try b.declVar("acc_v", .f32, true, try b.constF32(0.0));

    const it = try b.addLoopIterVar("t", .u32);
    const slot_d = try b.declVar("slot", .u32, false, try b.loadGlobal(p_slot_map, try b.varRef(it), .cached));
    const slot_ok_d = try b.declVar("slot_ok", .bool, false, try b.bin(.lt, try b.varRef(slot_d.var_id), try b.param(p_max_slots)));
    const kv_idx_d = try b.declVar(
        "kv_idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.add, try b.bin(.mul, try b.varRef(slot_d.var_id), try b.param(p_kv_dim)), try b.varRef(kv_h_off_d.var_id)), try b.varRef(tid_d.var_id)),
    );
    const prod_d = try b.declVar("prod", .f32, true, try b.constF32(0.0));
    const vv_d = try b.declVar("vv", .f32, true, try b.constF32(0.0));
    const ld_p = try b.assign(prod_d.var_id, try b.bin(.mul, try b.varRef(q_val_d.var_id), try b.loadGlobal(p_k, try b.varRef(kv_idx_d.var_id), .nontemporal)));
    const ld_v = try b.assign(vv_d.var_id, try b.loadGlobal(p_v, try b.varRef(kv_idx_d.var_id), .nontemporal));
    const if_dim = try b.ifStmt(
        try b.bin(.logical_and, try b.varRef(slot_ok_d.var_id), try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim))),
        &.{ kv_idx_d.stmt_id, ld_p, ld_v },
        &.{},
    );

    // Keep waveSum and barriers unconditionally outside `if (slot_ok)` for provable convergence.
    const wdot_d = try b.declVar("wdot", .f32, false, try b.waveSum(try b.varRef(prod_d.var_id)));
    const st_w = try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wdot_d.var_id));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_w}, &.{});
    const bar1 = try b.barrier();
    const pdot_d = try b.declVar("pdot", .f32, true, try b.constF32(0.0));
    const ld_pw = try b.assign(pdot_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_pw}, &.{});
    const score_d = try b.declVar("score", .f32, false, try b.bin(.mul, try b.waveSum(try b.varRef(pdot_d.var_id)), try b.param(p_scale)));

    // Online softmax update (handles sentinel slots cleanly via slot_ok and l_cur == 0 check).
    const set_first = try b.ifStmt(
        try b.bin(.eq, try b.varRef(l_cur_d.var_id), try b.constF32(0.0)),
        &.{
            try b.assign(m_cur_d.var_id, try b.varRef(score_d.var_id)),
            try b.assign(l_cur_d.var_id, try b.constF32(1.0)),
            try b.assign(acc_d.var_id, try b.varRef(vv_d.var_id)),
        },
        &.{
            try b.ifStmt(
                try b.bin(.gt, try b.varRef(score_d.var_id), try b.varRef(m_cur_d.var_id)),
                &.{
                    (blk: {
                        const a_d = try b.declVar("alpha", .f32, false, try b.exp(try b.bin(.sub, try b.varRef(m_cur_d.var_id), try b.varRef(score_d.var_id))));
                        break :blk try b.ifStmt(try b.constBool(true), &.{
                            a_d.stmt_id,
                            try b.assign(l_cur_d.var_id, try b.fma(try b.varRef(l_cur_d.var_id), try b.varRef(a_d.var_id), try b.constF32(1.0))),
                            try b.assign(acc_d.var_id, try b.fma(try b.varRef(acc_d.var_id), try b.varRef(a_d.var_id), try b.varRef(vv_d.var_id))),
                            try b.assign(m_cur_d.var_id, try b.varRef(score_d.var_id)),
                        }, &.{});
                    }),
                },
                &.{
                    (blk: {
                        const bt_d = try b.declVar("beta", .f32, false, try b.exp(try b.bin(.sub, try b.varRef(score_d.var_id), try b.varRef(m_cur_d.var_id))));
                        break :blk try b.ifStmt(try b.constBool(true), &.{
                            bt_d.stmt_id,
                            try b.assign(l_cur_d.var_id, try b.bin(.add, try b.varRef(l_cur_d.var_id), try b.varRef(bt_d.var_id))),
                            try b.assign(acc_d.var_id, try b.fma(try b.varRef(bt_d.var_id), try b.varRef(vv_d.var_id), try b.varRef(acc_d.var_id))),
                        }, &.{});
                    }),
                },
            ),
        },
    );
    const if_update = try b.ifStmt(try b.varRef(slot_ok_d.var_id), &.{set_first}, &.{});
    const bar_end = try b.barrier();
    const loop_t = try b.loop(it, try b.constU32(0), try b.param(p_seq_len), try b.constU32(1), &.{
        slot_d.stmt_id,
        slot_ok_d.stmt_id,
        prod_d.stmt_id,
        vv_d.stmt_id,
        if_dim,
        wdot_d.stmt_id,
        if_l0,
        bar1,
        pdot_d.stmt_id,
        if_vw,
        score_d.stmt_id,
        if_update,
        bar_end,
    });

    const out_v_d = try b.declVar("out_v", .f32, true, try b.constF32(0.0));
    const norm_out = try b.assign(out_v_d.var_id, try b.bin(.div, try b.varRef(acc_d.var_id), try b.varRef(l_cur_d.var_id)));
    const if_nz_l = try b.ifStmt(try b.bin(.gt, try b.varRef(l_cur_d.var_id), try b.constF32(0.0)), &.{norm_out}, &.{});
    const st_out = try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(q_base_d.var_id), try b.varRef(tid_d.var_id)), try b.varRef(out_v_d.var_id), .nontemporal);
    const if_store = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)), &.{ out_v_d.stmt_id, if_nz_l, st_out }, &.{});

    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(qh_d.var_id), try b.param(p_num_q_heads)),
        try b.bin(
            .logical_and,
            try b.bin(.gt, try b.param(p_gqa_ratio), try b.constU32(0)),
            try b.bin(.le, try b.param(p_head_dim), try b.constU32(block_threads)),
        ),
    );
    const guard = try b.ifStmt(valid, &.{ kv_head_d.stmt_id, q_base_d.stmt_id, kv_h_off_d.stmt_id, q_val_d.stmt_id, if_qd, m_cur_d.stmt_id, l_cur_d.stmt_id, acc_d.stmt_id, loop_t, if_store }, &.{});

    return try b.finish(&.{ qh_d.stmt_id, tid_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

/// Fused tanh-approximated GeGLU activation:
///   out[i] = 0.5 * gate[i] * (1.0 + tanh(sqrt(2/pi) * (gate[i] + 0.044715 * gate[i]^3))) * up[i]
/// Grid: (max(ceil(n / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildGeluMulF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "gelu_mul_f16", block_threads);
    errdefer b.deinit();

    const p_gate = try b.addParam("gate", .ptr_const, .f16);
    const p_up = try b.addParam("up", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_n = try b.addParam("n", .scalar, .u32);

    const idx_d = try b.declVar(
        "idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const idx_r = try b.varRef(idx_d.var_id);

    const g_d = try b.declVar("g", .f32, false, try b.loadGlobal(p_gate, idx_r, .nontemporal));
    const u_d = try b.declVar("u", .f32, false, try b.loadGlobal(p_up, idx_r, .cached));
    const g2 = try b.bin(.mul, try b.varRef(g_d.var_id), try b.varRef(g_d.var_id));
    const g3 = try b.bin(.mul, g2, try b.varRef(g_d.var_id));
    const inner = try b.bin(.mul, try b.constF32(sqrt_2_over_pi), try b.fma(try b.constF32(0.044715), g3, try b.varRef(g_d.var_id)));
    const gelu = try b.bin(
        .mul,
        try b.bin(.mul, try b.constF32(0.5), try b.varRef(g_d.var_id)),
        try b.bin(.add, try b.constF32(1.0), try b.tanh(inner)),
    );
    const st_out = try b.storeGlobal(p_out, idx_r, try b.bin(.mul, gelu, try b.varRef(u_d.var_id)), .nontemporal);
    const guard = try b.ifStmt(try b.bin(.lt, idx_r, try b.param(p_n)), &.{ g_d.stmt_id, u_d.stmt_id, st_out }, &.{});

    return try b.finish(&.{ idx_d.stmt_id, guard });
}

/// Row-broadcast bias add (in-place safe when `out == x`):
///   out[row, col] = x[row, col] + bias[col]
/// Grid: (max(ceil(n_rows * cols / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildAddBiasF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "add_bias_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_bias = try b.addParam("bias", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_n_rows = try b.addParam("n_rows", .scalar, .u32);
    const p_cols = try b.addParam("cols", .scalar, .u32);

    const idx_d = try b.declVar(
        "idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const total_d = try b.declVar("total", .u32, false, try b.bin(.mul, try b.param(p_n_rows), try b.param(p_cols)));
    const col_d = try b.declVar("col", .u32, false, try b.bin(.mod, try b.varRef(idx_d.var_id), try b.param(p_cols)));
    const sum_v = try b.bin(.add, try b.loadGlobal(p_x, try b.varRef(idx_d.var_id), .cached), try b.loadGlobal(p_bias, try b.varRef(col_d.var_id), .cached));
    const st_out = try b.storeGlobal(p_out, try b.varRef(idx_d.var_id), sum_v, .nontemporal);
    const guard = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.gt, try b.param(p_cols), try b.constU32(0)), try b.bin(.lt, try b.varRef(idx_d.var_id), try b.varRef(total_d.var_id))),
        &.{ col_d.stmt_id, st_out },
        &.{},
    );

    return try b.finish(&.{ idx_d.stmt_id, total_d.stmt_id, guard });
}

pub fn buildAllTier1K3cOps(allocator: std.mem.Allocator) ![7]ast.Kernel {
    var k0 = try buildDenseGemmWmma16x16F16(allocator);
    errdefer k0.deinit(allocator);
    var k1 = try buildDenseGemmDot4I8F16(allocator);
    errdefer k1.deinit(allocator);
    var k2 = try buildHi2V7Dot4GemmF16(allocator);
    errdefer k2.deinit(allocator);
    var k3 = try buildFitq2Dot4GemmF16(allocator);
    errdefer k3.deinit(allocator);
    var k4 = try buildKvO1DecodeAttnRowF16(allocator);
    errdefer k4.deinit(allocator);
    var k5 = try buildGeluMulF16(allocator);
    errdefer k5.deinit(allocator);
    var k6 = try buildAddBiasF16(allocator);
    errdefer k6.deinit(allocator);
    return .{ k0, k1, k2, k3, k4, k5, k6 };
}
