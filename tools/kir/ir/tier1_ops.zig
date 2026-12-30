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
