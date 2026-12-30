//! Shared DFlash-2 speculative drafter core reused across Qwen4 (`src/model/qwen4/dflash2.zig`)
//! and Muse-Glimmer-1.5 (`src/model/glimmer/dflash2.zig`).
//!
//! Pure-Zig module (depends only on `std`, `abi`, `util`, `spec.zig`, and `driver.zig`).
//! All HAL, arena, and model-weight hooks are passed via compile-time structural typing
//! so dispatch stays zero-overhead and standalone host tests run with zero GPU dependencies.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const spec = @import("spec.zig");

pub const MAX_TOPK: usize = 16;
pub const MAX_DRAFT_TOKENS: usize = 15;
pub const MAX_VERIFY_TOKENS: usize = MAX_DRAFT_TOKENS + 1;
pub const MAX_TOPK_PARTS: u32 = 256;

/// Returns the aligned arena byte requirement for a single scratch allocation.
pub inline fn alignedScratchBytes(raw_bytes: usize) usize {
    return std.mem.alignForward(usize, @max(raw_bytes, 64), 256) + 256;
}

/// Computes the partial-reduction tile count for `topk16_part` / `topk16_final`.
pub inline fn calcNumTopkParts(vocab_size: u32) u32 {
    return @min(MAX_TOPK_PARTS, @max(@as(u32, 1), (vocab_size + 1023) / 1024));
}

/// Computes `1 / sqrt(head_dim)` in f32 via f64 intermediate.
pub inline fn attnScale(head_dim: u32) f32 {
    return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));
}

/// Checks whether a DFlash-2 config qualifies for fused conv+GEMM and conv+add+RMSNorm kernels.
pub fn canUseFusedConv(cfg: anytype) bool {
    return util.env.getDFlash2FusedConvEnabled() and
        cfg.conv_kernel_size == 2 and
        cfg.conv_group_size > 0 and
        cfg.block_size > 0 and
        (cfg.hidden_size % cfg.conv_group_size) == 0;
}

/// Fills `[anchor_tok, mask_token_id, ..., mask_token_id]` for a draft block of size `m_tokens`.
pub fn fillQueryTokens(out: []u32, anchor_tok: u32, m_tokens: u32, mask_token_id: u32) void {
    const m: usize = @intCast(m_tokens);
    std.debug.assert(m >= 1 and out.len >= m);
    out[0] = anchor_tok;
    for (1..m) |qi| out[qi] = mask_token_id;
}

/// Per-rank draft logit and top-16 candidate scratch buffers.
pub fn DraftLogitsScratch(comptime Slice: type) type {
    return struct {
        const Self = @This();
        const empty: Slice = .{ .va = 0, .offset = 0, .size = 0 };

        draft_logits_f32: Slice = empty,
        topk_part_val: Slice = empty,
        topk_part_idx: Slice = empty,
        cand_ids: Slice = empty,
        unary_logits: Slice = empty,

        pub fn requiredBytes(k_draft: usize, vocab_local: usize) usize {
            const sz_dlogits = k_draft * vocab_local * 4;
            const sz_tpart = k_draft * @as(usize, MAX_TOPK_PARTS) * MAX_TOPK * 4;
            const sz_cand = k_draft * MAX_TOPK * 4;
            return alignedScratchBytes(sz_dlogits) +
                2 * alignedScratchBytes(sz_tpart) +
                2 * alignedScratchBytes(sz_cand);
        }

        pub fn alloc(arena: anytype, k_draft: usize, vocab_local: usize) !Self {
            const sz_dlogits = @max(k_draft * vocab_local * 4, 64);
            const sz_tpart = @max(k_draft * @as(usize, MAX_TOPK_PARTS) * MAX_TOPK * 4, 64);
            const sz_cand = @max(k_draft * MAX_TOPK * 4, 64);
            return .{
                .draft_logits_f32 = try arena.alloc(sz_dlogits, 256),
                .topk_part_val = try arena.alloc(sz_tpart, 256),
                .topk_part_idx = try arena.alloc(sz_tpart, 256),
                .cand_ids = try arena.alloc(sz_cand, 256),
                .unary_logits = try arena.alloc(sz_cand, 256),
            };
        }
    };
}

/// Rank-0 DFlash-2 context-KV, backbone, and selector scratch buffers.
pub fn BackboneScratch(comptime Slice: type) type {
    return struct {
        const Self = @This();
        const empty: Slice = .{ .va = 0, .offset = 0, .size = 0 };

        ctx_states: Slice = empty,
        ctx_normed: Slice = empty,
        ctx_k: Slice = empty,
        ctx_v: Slice = empty,
        q_tok_ids: Slice = empty,
        q_embed: Slice = empty,
        q_resid_f32: Slice = empty,
        q_h: Slice = empty,
        q_conv_delta: Slice = empty,
        q_conv_in: Slice = empty,
        q_conv_out_f32: Slice = empty,
        q_q: Slice = empty,
        q_k: Slice = empty,
        q_v: Slice = empty,
        q_q_prep: Slice = empty,
        q_attn_out: Slice = empty,
        q_proj_out: Slice = empty,
        q_gate: Slice = empty,
        q_up: Slice = empty,
        q_swiglu: Slice = empty,
        sel_hidden: Slice = empty,
        edge_scores: Slice = empty,
        draft_tokens_dev: Slice = empty,

        pub const Dims = struct {
            max_chunk: usize,
            block_size: usize,
            k_draft: usize,
            hidden_size: usize,
            intermediate_size: usize,
            q_rows: usize,
            kv_rows: usize,
            conv_proj_dim: usize,
            selector_top_k: usize,
            selector_rank: usize,
        };

        pub fn requiredBytes(d: Dims) usize {
            const sz_ctx_h = d.max_chunk * d.hidden_size * 2;
            const sz_ctx_kv = d.max_chunk * d.kv_rows * 2;
            const sz_q_tok = d.block_size * 4;
            const sz_q_h = d.block_size * d.hidden_size * 2;
            const sz_q_f32 = d.block_size * d.hidden_size * 4;
            const sz_q_delta = d.block_size * d.conv_proj_dim * 2;
            const sz_q_q = d.block_size * d.q_rows * 2;
            const sz_q_kv = d.block_size * d.kv_rows * 2;
            const sz_q_mlp = d.block_size * d.intermediate_size * 2;
            const sz_sel_h = d.k_draft * d.selector_rank * 2;
            const sz_edge = d.k_draft * d.selector_top_k * d.selector_top_k * 4;
            const sz_dtok = d.k_draft * 4;
            const sizes = [_]usize{
                sz_ctx_h,   sz_ctx_h, sz_ctx_kv, sz_ctx_kv,
                sz_q_tok,   sz_q_h,   sz_q_f32,  sz_q_h,
                sz_q_delta, sz_q_h,   sz_q_f32,  sz_q_q,
                sz_q_kv,    sz_q_kv,  sz_q_q,    sz_q_q,
                sz_q_h,     sz_q_mlp, sz_q_mlp,  sz_q_mlp,
                sz_sel_h,   sz_edge,  sz_dtok,
            };
            var total: usize = 0;
            for (sizes) |sz| total += alignedScratchBytes(sz);
            return total;
        }

        pub fn alloc(arena: anytype, d: Dims) !Self {
            const sz_ctx_h = @max(d.max_chunk * d.hidden_size * 2, 64);
            const sz_ctx_kv = @max(d.max_chunk * d.kv_rows * 2, 64);
            const sz_q_tok = @max(d.block_size * 4, 64);
            const sz_q_h = @max(d.block_size * d.hidden_size * 2, 64);
            const sz_q_f32 = @max(d.block_size * d.hidden_size * 4, 64);
            const sz_q_delta = @max(d.block_size * d.conv_proj_dim * 2, 64);
            const sz_q_q = @max(d.block_size * d.q_rows * 2, 64);
            const sz_q_kv = @max(d.block_size * d.kv_rows * 2, 64);
            const sz_q_mlp = @max(d.block_size * d.intermediate_size * 2, 64);
            const sz_sel_h = @max(d.k_draft * d.selector_rank * 2, 64);
            const sz_edge = @max(d.k_draft * d.selector_top_k * d.selector_top_k * 4, 64);
            const sz_dtok = @max(d.k_draft * 4, 64);
            return .{
                .ctx_states = try arena.alloc(sz_ctx_h, 256),
                .ctx_normed = try arena.alloc(sz_ctx_h, 256),
                .ctx_k = try arena.alloc(sz_ctx_kv, 256),
                .ctx_v = try arena.alloc(sz_ctx_kv, 256),
                .q_tok_ids = try arena.alloc(sz_q_tok, 256),
                .q_embed = try arena.alloc(sz_q_h, 256),
                .q_resid_f32 = try arena.alloc(sz_q_f32, 256),
                .q_h = try arena.alloc(sz_q_h, 256),
                .q_conv_delta = try arena.alloc(sz_q_delta, 256),
                .q_conv_in = try arena.alloc(sz_q_h, 256),
                .q_conv_out_f32 = try arena.alloc(sz_q_f32, 256),
                .q_q = try arena.alloc(sz_q_q, 256),
                .q_k = try arena.alloc(sz_q_kv, 256),
                .q_v = try arena.alloc(sz_q_kv, 256),
                .q_q_prep = try arena.alloc(sz_q_q, 256),
                .q_attn_out = try arena.alloc(sz_q_q, 256),
                .q_proj_out = try arena.alloc(sz_q_h, 256),
                .q_gate = try arena.alloc(sz_q_mlp, 256),
                .q_up = try arena.alloc(sz_q_mlp, 256),
                .q_swiglu = try arena.alloc(sz_q_mlp, 256),
                .sel_hidden = try arena.alloc(sz_sel_h, 256),
                .edge_scores = try arena.alloc(sz_edge, 256),
                .draft_tokens_dev = try arena.alloc(sz_dtok, 256),
            };
        }
    };
}

/// Dispatches `hix2_dflash2_w8_gemm` or `hix2_dflash2_f16_gemm` with shared tile geometry.
pub fn submitDenseMatrix(
    hooks: anytype,
    mat: anytype,
    x_va: u64,
    out_va: u64,
    m_tokens: u32,
    out_is_f32: bool,
    opts: anytype,
) !bool {
    const gx = (mat.rows + 3) / 4;
    const gy = (m_tokens + 7) / 8;
    switch (mat.data) {
        .w8 => |w8| {
            const args = abi.Hix2Dflash2W8GemmArgs{
                .x_va = x_va,
                .w_u8_va = w8.q_u8.va,
                .w_scale_va = w8.row_scale.va,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .n_rows = mat.rows,
                .k_cols = mat.cols,
                .ldx = mat.cols,
                .ldo = mat.rows,
                .out_is_f32 = if (out_is_f32) 1 else 0,
            };
            try hooks.submitKernel("w8_gemm", .{ gx, gy, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args), opts, m_tokens);
            return true;
        },
        .f16 => |w16| {
            const args = abi.Hix2Dflash2F16GemmArgs{
                .x_va = x_va,
                .w_va = w16.va,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .n_rows = mat.rows,
                .k_cols = mat.cols,
                .ldx = mat.cols,
                .ldo = mat.rows,
                .out_is_f32 = if (out_is_f32) 1 else 0,
                .pad = 0,
            };
            try hooks.submitKernel("f16_gemm", .{ gx, gy, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args), opts, m_tokens);
            return true;
        },
        .fq4, .fitq, .ggml => return false,
    }
}

/// Dispatches `hix2_dflash2_conv_w8_gemm` or `hix2_dflash2_conv_f16_gemm` with shared tile geometry.
pub fn submitConvDenseMatrix(
    hooks: anytype,
    mat: anytype,
    x_va: u64,
    delta_va: u64,
    base_va: u64,
    out_va: u64,
    m_tokens: u32,
    block_size: u32,
    group_size: u32,
    delta_stride: u32,
    delta_side_off: u32,
    out_is_f32: bool,
    opts: anytype,
) !bool {
    const gx = (mat.rows + 3) / 4;
    const gy = (m_tokens + 7) / 8;
    switch (mat.data) {
        .w8 => |w8| {
            const args = abi.Hix2Dflash2ConvW8GemmArgs{
                .x_va = x_va,
                .delta_va = delta_va,
                .base_va = base_va,
                .w_u8_va = w8.q_u8.va,
                .w_scale_va = w8.row_scale.va,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .n_rows = mat.rows,
                .k_cols = mat.cols,
                .ldx = mat.cols,
                .ldo = mat.rows,
                .block_size = block_size,
                .group_size = group_size,
                .delta_stride = delta_stride,
                .delta_side_off = delta_side_off,
                .out_is_f32 = if (out_is_f32) 1 else 0,
            };
            try hooks.submitKernelNoChain("conv_w8_gemm", .{ gx, gy, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args), opts);
            return true;
        },
        .f16 => |w16| {
            const args = abi.Hix2Dflash2ConvF16GemmArgs{
                .x_va = x_va,
                .delta_va = delta_va,
                .base_va = base_va,
                .w_va = w16.va,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .n_rows = mat.rows,
                .k_cols = mat.cols,
                .ldx = mat.cols,
                .ldo = mat.rows,
                .block_size = block_size,
                .group_size = group_size,
                .delta_stride = delta_stride,
                .delta_side_off = delta_side_off,
                .out_is_f32 = if (out_is_f32) 1 else 0,
                .pad0 = 0,
                .pad1 = 0,
            };
            try hooks.submitKernelNoChain("conv_f16_gemm", .{ gx, gy, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args), opts);
            return true;
        },
        .fq4, .fitq, .ggml => return false,
    }
}

/// Dispatches `rmsnorm` + per-layer `(k_proj, v_proj, ctx_kv_prep)` for DFlash-2 context KV.
pub fn submitContextKvProjection(
    hooks: anytype,
    cfg: anytype,
    hidden_norm_va: u64,
    layers: anytype,
    kp: anytype,
    bb: anytype,
    sl_idx: usize,
    pos_start: u32,
    m: u32,
    block_size: u32,
) !void {
    const rn_args = abi.Hix2Dflash2RmsNormArgs{
        .x_va = bb.ctx_states.va,
        .norm_w_va = hidden_norm_va,
        .out_f16_va = bb.ctx_normed.va,
        .m_tokens = m,
        .hidden_size = cfg.hidden_size,
        .x_is_f32 = 0,
        .eps = cfg.rms_norm_eps,
    };
    try hooks.submitKernelNoChain("rmsnorm", .{ m, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&rn_args), hooks.pipeOpts());

    for (layers, 0..) |lw, l| {
        try hooks.submitCtxKv(l, bb.ctx_normed.va, bb.ctx_k.va, bb.ctx_v.va, m);
        const kv_prep = abi.Hix2Dflash2CtxKvPrepArgs{
            .k_in_va = bb.ctx_k.va,
            .v_in_va = bb.ctx_v.va,
            .k_norm_w_va = lw.k_norm.va,
            .kv_pool_va = kp.kv_pool_slices[l].va,
            .block_table_va = kp.blockTableVaForSeq(l, sl_idx),
            .m_tokens = m,
            .pos_start = pos_start,
            .num_kv_heads = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .block_size = block_size,
            .window_size = cfg.sliding_window,
            .rope_theta = cfg.rope_theta,
            .eps = cfg.rms_norm_eps,
        };
        try hooks.submitKernelNoChain(
            "ctx_kv_prep",
            .{ m, cfg.num_key_value_heads, 1 },
            .{ 64, 1, 1 },
            std.mem.asBytes(&kv_prep),
            hooks.pipeOpts(),
        );
    }
}

/// Dispatches `embed_rmsnorm` followed by all DFlash-2 draft backbone layers.
/// Supports both unfused (`grouped_conv` + `add_rmsnorm`) and fused
/// (`conv_*_gemm` + `conv_add_rmsnorm`) execution paths with identical patch points.
pub fn submitDraftBackbone(
    hooks: anytype,
    cfg: anytype,
    layers: anytype,
    final_norm_va: u64,
    kp: anytype,
    bb: anytype,
    sl_idx: usize,
    pos_start: u32,
    block_size: u32,
    use_fused_conv: bool,
) !void {
    const H: u32 = cfg.hidden_size;
    const I: u32 = cfg.intermediate_size;
    const M: u32 = cfg.block_size;
    const L: usize = cfg.num_hidden_layers;
    const conv_proj_dim: u32 = cfg.convProjOutDim();
    const scale = attnScale(cfg.head_dim);

    const er_args = abi.Hix2Dflash2EmbedRmsNormArgs{
        .embed_va = bb.q_embed.va,
        .norm_w_va = layers[0].input_layernorm.va,
        .resid_f32_va = bb.q_resid_f32.va,
        .out_f16_va = bb.q_h.va,
        .m_tokens = M,
        .hidden_size = H,
        .eps = cfg.rms_norm_eps,
        .scale = cfg.input_embedding_scale,
    };
    try hooks.submitKernel("embed_rmsnorm", .{ M, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&er_args), hooks.pipeOpts(), M);

    for (layers, 0..) |lw, l| {
        const attn_fin_base = lw.attn_conv_base.va + @as(u64, cfg.conv_kernel_size) * @as(u64, H) * 2;
        const mlp_fin_base = lw.mlp_conv_base.va + @as(u64, cfg.conv_kernel_size) * @as(u64, H) * 2;
        const next_nw_va: u64 = if (l + 1 < L) layers[l + 1].input_layernorm.va else final_norm_va;

        // Attention conv prepare + QKV projections
        try hooks.submitConvProj(l, false, bb.q_h.va, bb.q_conv_delta.va, M);
        if (use_fused_conv) {
            try hooks.submitFusedQkv(l, bb.q_h.va, bb.q_conv_delta.va, lw.attn_conv_base.va, bb.q_q.va, bb.q_k.va, bb.q_v.va, M, conv_proj_dim);
        } else {
            const ac_prep = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = bb.q_h.va,
                .delta_va = bb.q_conv_delta.va,
                .base_va = lw.attn_conv_base.va,
                .out_va = bb.q_conv_in.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = 0,
                .out_is_f32 = 0,
                .pad = 0,
            };
            try hooks.submitKernel("grouped_conv", .{ M, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&ac_prep), hooks.pipeOpts(), M);
            try hooks.submitQkv(l, bb.q_conv_in.va, bb.q_q.va, bb.q_k.va, bb.q_v.va, M);
        }

        // QK norm + RoPE + KV write
        const qkp = abi.Hix2Dflash2QkPrepArgs{
            .q_in_va = bb.q_q.va,
            .k_in_va = bb.q_k.va,
            .v_in_va = bb.q_v.va,
            .q_norm_w_va = lw.q_norm.va,
            .k_norm_w_va = lw.k_norm.va,
            .q_out_va = bb.q_q_prep.va,
            .kv_pool_va = kp.kv_pool_slices[l].va,
            .block_table_va = kp.blockTableVaForSeq(l, sl_idx),
            .m_tokens = M,
            .pos_start = pos_start,
            .num_q_heads = cfg.num_attention_heads,
            .num_kv_heads = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .block_size = block_size,
            .window_size = cfg.sliding_window,
            .rope_theta = cfg.rope_theta,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try hooks.submitKernel(
            "qk_prep",
            .{ M, cfg.num_attention_heads + cfg.num_key_value_heads, 1 },
            .{ 64, 1, 1 },
            std.mem.asBytes(&qkp),
            hooks.pipeOpts(),
            M,
        );
        try hooks.recordPatch(@offsetOf(abi.Hix2Dflash2QkPrepArgs, "pos_start"), .pos_u32);

        // GQA attention
        const attn_args = abi.Hix2Dflash2AttnArgs{
            .q_va = bb.q_q_prep.va,
            .kv_pool_va = kp.kv_pool_slices[l].va,
            .block_table_va = kp.blockTableVaForSeq(l, sl_idx),
            .out_va = bb.q_attn_out.va,
            .m_tokens = M,
            .pos_start = pos_start,
            .num_q_heads = cfg.num_attention_heads,
            .num_kv_heads = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .block_size = block_size,
            .window_size = cfg.sliding_window,
            .is_causal = @intFromBool(cfg.is_causal),
            .attn_scale = scale,
            .pad = 0,
        };
        try hooks.submitKernel("attn", .{ M, cfg.num_attention_heads, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&attn_args), hooks.pipeOpts(), M);
        try hooks.recordPatch(@offsetOf(abi.Hix2Dflash2AttnArgs, "pos_start"), .pos_u32);

        // O proj + attention conv finish + FP32 residual add & post_attention_layernorm
        try hooks.submitOProj(l, bb.q_attn_out.va, bb.q_proj_out.va, M);
        try submitConvFinishAddRmsNorm(
            hooks,
            bb,
            attn_fin_base,
            lw.post_attention_layernorm.va,
            M,
            H,
            cfg.conv_group_size,
            conv_proj_dim,
            cfg.rms_norm_eps,
            use_fused_conv,
        );

        // MLP conv prepare + Gate/Up projections
        try hooks.submitConvProj(l, true, bb.q_h.va, bb.q_conv_delta.va, M);
        if (use_fused_conv) {
            try hooks.submitFusedGateUp(l, bb.q_h.va, bb.q_conv_delta.va, lw.mlp_conv_base.va, bb.q_gate.va, bb.q_up.va, M, conv_proj_dim);
        } else {
            const mc_prep = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = bb.q_h.va,
                .delta_va = bb.q_conv_delta.va,
                .base_va = lw.mlp_conv_base.va,
                .out_va = bb.q_conv_in.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = 0,
                .out_is_f32 = 0,
                .pad = 0,
            };
            try hooks.submitKernel("grouped_conv", .{ M, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&mc_prep), hooks.pipeOpts(), M);
            try hooks.submitGateUp(l, bb.q_conv_in.va, bb.q_gate.va, bb.q_up.va, M);
        }

        // SwiGLU + Down proj + MLP conv finish + FP32 residual add & next layer norm
        const sw_args = abi.Hix2Dflash2SwigluArgs{
            .gate_va = bb.q_gate.va,
            .up_va = bb.q_up.va,
            .out_va = bb.q_swiglu.va,
            .n_elems = M * I,
            .pad = 0,
        };
        try hooks.submitKernel("swiglu", .{ (M * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sw_args), hooks.pipeOpts(), M);
        try hooks.submitDownProj(l, bb.q_swiglu.va, bb.q_proj_out.va, M);
        try submitConvFinishAddRmsNorm(
            hooks,
            bb,
            mlp_fin_base,
            next_nw_va,
            M,
            H,
            cfg.conv_group_size,
            conv_proj_dim,
            cfg.rms_norm_eps,
            use_fused_conv,
        );
    }
}

fn submitConvFinishAddRmsNorm(
    hooks: anytype,
    bb: anytype,
    base_va: u64,
    norm_w_va: u64,
    m: u32,
    h: u32,
    group_size: u32,
    conv_proj_dim: u32,
    eps: f32,
    use_fused_conv: bool,
) !void {
    if (use_fused_conv) {
        const fused = abi.Hix2Dflash2ConvAddRmsNormArgs{
            .x_va = bb.q_proj_out.va,
            .delta_va = bb.q_conv_delta.va,
            .base_va = base_va,
            .resid_f32_va = bb.q_resid_f32.va,
            .norm_w_va = norm_w_va,
            .out_f16_va = bb.q_h.va,
            .m_tokens = m,
            .hidden_size = h,
            .block_size = m,
            .group_size = group_size,
            .delta_stride = conv_proj_dim,
            .delta_side_off = conv_proj_dim / 2,
            .eps = eps,
            .pad = 0,
        };
        try hooks.submitKernelNoChain("conv_add_rmsnorm", .{ m, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&fused), hooks.pipeOpts());
    } else {
        const fin = abi.Hix2Dflash2GroupedConvArgs{
            .x_va = bb.q_proj_out.va,
            .delta_va = bb.q_conv_delta.va,
            .base_va = base_va,
            .out_va = bb.q_conv_out_f32.va,
            .m_tokens = m,
            .hidden_size = h,
            .block_size = m,
            .group_size = group_size,
            .delta_stride = conv_proj_dim,
            .delta_side_off = conv_proj_dim / 2,
            .out_is_f32 = 1,
            .pad = 0,
        };
        try hooks.submitKernel("grouped_conv", .{ m, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&fin), hooks.pipeOpts(), m);

        const arn = abi.Hix2Dflash2AddRmsNormArgs{
            .delta_f32_va = bb.q_conv_out_f32.va,
            .resid_f32_va = bb.q_resid_f32.va,
            .norm_w_va = norm_w_va,
            .out_f16_va = bb.q_h.va,
            .m_tokens = m,
            .hidden_size = h,
            .eps = eps,
            .pad = 0,
        };
        try hooks.submitKernel("add_rmsnorm", .{ m, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&arn), hooks.pipeOpts(), m);
    }
}

/// Dispatches `topk16_part` + `topk16_final` on `logits_buf`.
pub fn submitTopk16(
    hooks: anytype,
    logits_buf: anytype,
    vocab_size: u32,
    k_draft: u32,
    top_k: u32,
    output_multiplier: f32,
    softcap: f32,
) !void {
    const num_parts = calcNumTopkParts(vocab_size);
    const tk_args = abi.Hix2Dflash2TopkArgs{
        .logits_va = logits_buf.draft_logits_f32.va,
        .part_val_va = logits_buf.topk_part_val.va,
        .part_idx_va = logits_buf.topk_part_idx.va,
        .out_ids_va = logits_buf.cand_ids.va,
        .out_vals_va = logits_buf.unary_logits.va,
        .vocab_size = vocab_size,
        .num_steps = k_draft,
        .num_parts = num_parts,
        .top_k = top_k,
        .output_multiplier = output_multiplier,
        .softcap = softcap,
    };
    try hooks.submitKernel("topk16_part", .{ num_parts, k_draft, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&tk_args), hooks.pipeOpts(), k_draft);
    try hooks.submitKernel("topk16_final", .{ 1, k_draft, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&tk_args), hooks.pipeOpts(), k_draft);
}

/// Dispatches `score_edges` (recording `anchor_tok` graph patch) and, when greedy, `selector_walk`.
pub fn submitSelectorEdgesAndWalk(
    hooks: anytype,
    pred_data_va: u64,
    pred_scale_va: u64,
    succ_data_va: u64,
    succ_scale_va: u64,
    cand_ids_va: u64,
    unary_va: u64,
    sel_hidden_va: u64,
    edge_scores_va: u64,
    walk_out_va: u64,
    vocab_size: u32,
    k_draft: u32,
    top_k: u32,
    rank: u32,
    anchor_tok: u32,
    is_stoch: bool,
) !void {
    const se_args = abi.Hix2Dflash2ScoreEdgesArgs{
        .pred_cb_va = pred_data_va,
        .pred_scale_va = pred_scale_va,
        .succ_cb_va = succ_data_va,
        .succ_scale_va = succ_scale_va,
        .cand_ids_va = cand_ids_va,
        .unary_va = unary_va,
        .hidden_va = sel_hidden_va,
        .out_scores_va = edge_scores_va,
        .vocab_size = vocab_size,
        .num_steps = k_draft,
        .top_k = top_k,
        .rank = rank,
        .anchor_tok = anchor_tok,
        .pad = 0,
    };
    try hooks.submitKernel("score_edges", .{ k_draft, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&se_args), hooks.pipeOpts(), k_draft);
    try hooks.recordPatch(@offsetOf(abi.Hix2Dflash2ScoreEdgesArgs, "anchor_tok"), .tok_u32);

    if (!is_stoch) {
        const sw_args = abi.Hix2Dflash2SelectorWalkArgs{
            .scores_va = edge_scores_va,
            .cand_ids_va = cand_ids_va,
            .out_tokens_va = walk_out_va,
            .out_realized_va = 0,
            .num_steps = k_draft,
            .top_k = top_k,
            .pad0 = 0,
            .pad1 = 0,
        };
        try hooks.submitKernel("selector_walk", .{ 1, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&sw_args), hooks.pipeOpts(), k_draft);
    }
}

/// Samples a draft token chain from host-copied pairwise edge scores and candidate IDs.
/// When `out_realized_scores` is non-null, writes the realized conditional score row for each step
/// so sparse stochastic verification can reconstruct the proposal distribution.
pub fn sampleDraftFromHostScores(
    host_scores: []const f32,
    host_cands: []const u32,
    k_draft: usize,
    top_k: usize,
    temperature: f32,
    top_k_filter: u32,
    top_p: f32,
    prng_state: *u64,
    out_draft_toks: []u32,
    out_realized_scores: ?[]f32,
) void {
    std.debug.assert(top_k > 0 and top_k <= MAX_TOPK);
    std.debug.assert(host_cands.len >= k_draft * top_k);
    std.debug.assert(host_scores.len >= k_draft * top_k * top_k);
    std.debug.assert(out_draft_toks.len >= k_draft);

    var probs: [MAX_TOPK]f64 = undefined;
    var tmp_idx: [MAX_TOPK]usize = undefined;
    var prev_idx: usize = 0;
    for (0..k_draft) |s| {
        const s_row = host_scores[(s * top_k + prev_idx) * top_k ..][0..top_k];
        if (out_realized_scores) |rs| {
            @memcpy(rs[s * top_k ..][0..top_k], s_row);
        }
        spec.softmaxTempF64(s_row, @floatCast(temperature), probs[0..top_k]);
        spec.applyTopKTopP(probs[0..top_k], top_k_filter, @floatCast(top_p), tmp_idx[0..top_k]);
        const picked = spec.sampleCategorical(probs[0..top_k], prng_state);
        out_draft_toks[s] = host_cands[s * top_k + picked];
        prev_idx = picked;
    }
}

test "dflash2_core helpers: query tokens, topk parts, attn scale, fused conv, and scratch budgets" {
    var q_toks: [8]u32 = @splat(0);
    fillQueryTokens(&q_toks, 42, 8, 248077);
    try std.testing.expectEqual(@as(u32, 42), q_toks[0]);
    for (1..8) |i| try std.testing.expectEqual(@as(u32, 248077), q_toks[i]);

    try std.testing.expectEqual(@as(u32, 1), calcNumTopkParts(1));
    try std.testing.expectEqual(@as(u32, 1), calcNumTopkParts(1024));
    try std.testing.expectEqual(@as(u32, 2), calcNumTopkParts(1025));
    try std.testing.expectEqual(@as(u32, 256), calcNumTopkParts(300000));

    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / @sqrt(128.0)), attnScale(128), 1e-6);

    const Cfg = struct {
        conv_kernel_size: u32 = 2,
        conv_group_size: u32 = 16,
        block_size: u32 = 8,
        hidden_size: u32 = 2048,
    };
    try std.testing.expect(canUseFusedConv(&Cfg{}));
    try std.testing.expect(!canUseFusedConv(&Cfg{ .conv_kernel_size = 3 }));
    try std.testing.expect(!canUseFusedConv(&Cfg{ .hidden_size = 2049 }));

    const Slice = struct { va: u64 = 0, offset: usize = 0, size: usize = 0 };
    const FakeArena = struct {
        used: usize = 0,
        pub fn alloc(self: *@This(), size: usize, alignment: usize) !Slice {
            const off = std.mem.alignForward(usize, self.used, alignment);
            self.used = off + size;
            return .{ .va = off + 0x1000, .offset = off, .size = size };
        }
    };
    var ar_l = FakeArena{};
    _ = try DraftLogitsScratch(Slice).alloc(&ar_l, 7, 248320);
    try std.testing.expect(ar_l.used <= DraftLogitsScratch(Slice).requiredBytes(7, 248320));

    const dims: BackboneScratch(Slice).Dims = .{
        .max_chunk = 16,
        .block_size = 16,
        .k_draft = 15,
        .hidden_size = 2048,
        .intermediate_size = 6144,
        .q_rows = 2048,
        .kv_rows = 256,
        .conv_proj_dim = 512,
        .selector_top_k = 16,
        .selector_rank = 256,
    };
    var ar_b = FakeArena{};
    _ = try BackboneScratch(Slice).alloc(&ar_b, dims);
    try std.testing.expect(ar_b.used <= BackboneScratch(Slice).requiredBytes(dims));
}

test "dflash2_core submitDraftBackbone unfused vs fused launch sequence and patches" {
    const Slice = struct { va: u64 = 0, offset: usize = 0, size: usize = 0 };
    const Layer = struct {
        input_layernorm: Slice = .{ .va = 100 },
        post_attention_layernorm: Slice = .{ .va = 200 },
        attn_conv_base: Slice = .{ .va = 300 },
        mlp_conv_base: Slice = .{ .va = 400 },
        q_norm: Slice = .{ .va = 500 },
        k_norm: Slice = .{ .va = 600 },
    };
    const Kp = struct {
        kv_pool_slices: [2]Slice = .{ .{ .va = 700 }, .{ .va = 701 } },
        pub fn blockTableVaForSeq(_: *const @This(), l: usize, sl: usize) u64 {
            return 800 + l * 16 + sl;
        }
    };
    const Cfg = struct {
        hidden_size: u32 = 256,
        intermediate_size: u32 = 512,
        block_size: u32 = 8,
        num_hidden_layers: u32 = 2,
        conv_kernel_size: u32 = 2,
        conv_group_size: u32 = 16,
        num_attention_heads: u32 = 4,
        num_key_value_heads: u32 = 2,
        head_dim: u32 = 128,
        sliding_window: u32 = 2048,
        rope_theta: f32 = 10000.0,
        rms_norm_eps: f32 = 1e-6,
        input_embedding_scale: f32 = 1.0,
        is_causal: bool = false,
        pub fn convProjOutDim(_: *const @This()) u32 {
            return 64;
        }
    };
    const Recorder = struct {
        kernels: std.ArrayList([]const u8) = .empty,
        patches: std.ArrayList(usize) = .empty,
        allocator: std.mem.Allocator,
        pub fn pipeOpts(_: *const @This()) u8 {
            return 1;
        }
        pub fn submitKernel(self: *@This(), name: []const u8, _: [3]u32, _: [3]u32, _: []const u8, _: u8, _: u32) !void {
            try self.kernels.append(self.allocator, name);
        }
        pub fn submitKernelNoChain(self: *@This(), name: []const u8, _: [3]u32, _: [3]u32, _: []const u8, _: u8) !void {
            try self.kernels.append(self.allocator, name);
        }
        pub fn recordPatch(self: *@This(), off: usize, _: anytype) !void {
            try self.patches.append(self.allocator, off);
        }
        pub fn submitConvProj(self: *@This(), _: usize, _: bool, _: u64, _: u64, _: u32) !void {
            try self.kernels.append(self.allocator, "conv_proj");
        }
        pub fn submitQkv(self: *@This(), _: usize, _: u64, _: u64, _: u64, _: u64, _: u32) !void {
            try self.kernels.append(self.allocator, "qkv");
        }
        pub fn submitFusedQkv(self: *@This(), _: usize, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u32, _: u32) !void {
            try self.kernels.append(self.allocator, "fused_qkv");
        }
        pub fn submitOProj(self: *@This(), _: usize, _: u64, _: u64, _: u32) !void {
            try self.kernels.append(self.allocator, "o_proj");
        }
        pub fn submitGateUp(self: *@This(), _: usize, _: u64, _: u64, _: u64, _: u32) !void {
            try self.kernels.append(self.allocator, "gate_up");
        }
        pub fn submitFusedGateUp(self: *@This(), _: usize, _: u64, _: u64, _: u64, _: u64, _: u64, _: u32, _: u32) !void {
            try self.kernels.append(self.allocator, "fused_gate_up");
        }
        pub fn submitDownProj(self: *@This(), _: usize, _: u64, _: u64, _: u32) !void {
            try self.kernels.append(self.allocator, "down_proj");
        }
    };

    const cfg = Cfg{};
    const layers = [_]Layer{ .{}, .{} };
    const kp = Kp{};
    const bb = BackboneScratch(Slice){};

    var unfused = Recorder{ .allocator = std.testing.allocator };
    defer unfused.kernels.deinit(std.testing.allocator);
    defer unfused.patches.deinit(std.testing.allocator);
    try submitDraftBackbone(&unfused, &cfg, &layers, 999, &kp, &bb, 0, 10, 64, false);
    // 1 embed_rmsnorm + 2 layers * 15 calls (unfused)
    try std.testing.expectEqual(@as(usize, 31), unfused.kernels.items.len);
    try std.testing.expectEqual(@as(usize, 4), unfused.patches.items.len);
    try std.testing.expectEqual(@as(usize, @offsetOf(abi.Hix2Dflash2QkPrepArgs, "pos_start")), unfused.patches.items[0]);
    try std.testing.expectEqual(@as(usize, @offsetOf(abi.Hix2Dflash2AttnArgs, "pos_start")), unfused.patches.items[1]);

    var fused = Recorder{ .allocator = std.testing.allocator };
    defer fused.kernels.deinit(std.testing.allocator);
    defer fused.patches.deinit(std.testing.allocator);
    try submitDraftBackbone(&fused, &cfg, &layers, 999, &kp, &bb, 0, 10, 64, true);
    // Fused drops 4 launches per layer (2 grouped_conv prep + 2 grouped_conv fin folded into conv_*_gemm / conv_add_rmsnorm).
    try std.testing.expectEqual(@as(usize, 23), fused.kernels.items.len);
    try std.testing.expectEqual(@as(usize, 4), fused.patches.items.len);
}

test "dflash2_core submitSelectorEdgesAndWalk and sampleDraftFromHostScores" {
    const Recorder = struct {
        kernels: std.ArrayList([]const u8) = .empty,
        patches: std.ArrayList(usize) = .empty,
        allocator: std.mem.Allocator,
        pub fn pipeOpts(_: *const @This()) u8 {
            return 1;
        }
        pub fn submitKernel(self: *@This(), name: []const u8, _: [3]u32, _: [3]u32, _: []const u8, _: u8, _: u32) !void {
            try self.kernels.append(self.allocator, name);
        }
        pub fn recordPatch(self: *@This(), off: usize, _: anytype) !void {
            try self.patches.append(self.allocator, off);
        }
    };
    var g_rec = Recorder{ .allocator = std.testing.allocator };
    defer g_rec.kernels.deinit(std.testing.allocator);
    defer g_rec.patches.deinit(std.testing.allocator);
    try submitSelectorEdgesAndWalk(&g_rec, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1000, 4, 16, 256, 77, false);
    try std.testing.expectEqual(@as(usize, 2), g_rec.kernels.items.len);
    try std.testing.expectEqualStrings("score_edges", g_rec.kernels.items[0]);
    try std.testing.expectEqualStrings("selector_walk", g_rec.kernels.items[1]);
    try std.testing.expectEqual(@as(usize, @offsetOf(abi.Hix2Dflash2ScoreEdgesArgs, "anchor_tok")), g_rec.patches.items[0]);

    var s_rec = Recorder{ .allocator = std.testing.allocator };
    defer s_rec.kernels.deinit(std.testing.allocator);
    defer s_rec.patches.deinit(std.testing.allocator);
    try submitSelectorEdgesAndWalk(&s_rec, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1000, 4, 16, 256, 77, true);
    try std.testing.expectEqual(@as(usize, 1), s_rec.kernels.items.len);

    // 2 steps, top_k=2; strongly prefer idx 1 at step 0, then row prev_idx=1 strongly prefers idx 0 at step 1.
    const scores = [_]f32{
        -100.0, 100.0, -100.0, -100.0, // step 0 (prev=0 selects idx 1)
        -100.0, -100.0, 100.0, -100.0, // step 1 (prev=1 selects idx 0)
    };
    const cands = [_]u32{ 10, 20, 30, 40 };
    var out_toks: [2]u32 = undefined;
    var realized: [4]f32 = undefined;
    var rng: u64 = 0x1234_5678_9abc_def0;
    sampleDraftFromHostScores(&scores, &cands, 2, 2, 1.0, 0, 1.0, &rng, &out_toks, &realized);
    try std.testing.expectEqualSlices(u32, &.{ 20, 30 }, &out_toks);
    try std.testing.expectEqualSlices(f32, &.{ -100.0, 100.0, 100.0, -100.0 }, &realized);
}
