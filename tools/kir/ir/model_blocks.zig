//! Wave K4a — Tier 1 `Qwen4` model-block kernels defined once in `tools/kir/ir/`.
//!
//! Each builder lowers deterministically to:
//!   - AMD Wave32 HIP C++ (`emit_hip.zig`, both integrated and standalone copy-ready)
//!   - Apple Metal 4 SIMD32 MSL (`emit_metal.zig`)
//!   - Vulkan SPIR-V 1.6 (`emit_spirv.zig`, zero-ROCm, `spirv-val` clean)
//!
//! Tier 2 boundary (strictly out of scope — never lift here):
//!   - Persistent megakernels (`qwen4_megakernel`, `qwen4_mtp_megakernel`, `dsv41_megakernel`)
//!   - Register-tight / occupancy-ratchet paths (`verify_lm_slice`, `verify_mega`,
//!     hand-scheduled `bm64_512t`, `gfx1102` spill-tuned paths)
//!   - Apple `apple10` M5U native FMA / NAX `matmul2d` overrides

const std = @import("std");
const ast = @import("ast.zig");

/// Hyper-connection weighted combine across streams (matches `hix2_qwen4_hc_gate_mix_f16`):
///   out[t, i] = inv_hc * sum_{c=0..hc_count-1} sigmoid(g_logits[t, c, i]) * s_hat[t, c, i]
/// Grid: (m_tokens, max(ceil(hidden_size / 256), 1), 1), Block: (256, 1, 1).
pub fn buildQwen4HcCombineF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "qwen4_hc_combine_f16", block_threads);
    errdefer b.deinit();

    const p_s_hat = try b.addParam("s_hat", .ptr_const, .f16);
    const p_g_logits = try b.addParam("g_logits", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_hidden = try b.addParam("hidden_size", .scalar, .u32);
    const p_hc = try b.addParam("hc_count", .scalar, .u32);
    const p_inv_hc = try b.addParam("inv_hc", .scalar, .f32);

    const t_d = try b.declVar("t", .u32, false, try b.blockId(.x));
    const i_d = try b.declVar(
        "i",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.y), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const base_d = try b.declVar(
        "base",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.bin(.mul, try b.varRef(t_d.var_id), try b.param(p_hc)), try b.param(p_hidden)), try b.varRef(i_d.var_id)),
    );
    const acc_d = try b.declVar("acc", .f32, true, try b.constF32(0.0));

    const ic = try b.addLoopIterVar("c", .u32);
    const off = try b.bin(.add, try b.varRef(base_d.var_id), try b.bin(.mul, try b.varRef(ic), try b.param(p_hidden)));
    const sig = try b.sigmoid(try b.loadGlobal(p_g_logits, off, .cached));
    const sv = try b.loadGlobal(p_s_hat, off, .nontemporal);
    const acc_upd = try b.assign(acc_d.var_id, try b.fma(sig, sv, try b.varRef(acc_d.var_id)));
    const loop_c = try b.loop(ic, try b.constU32(0), try b.param(p_hc), try b.constU32(1), &.{acc_upd});

    const out_off = try b.bin(.add, try b.bin(.mul, try b.varRef(t_d.var_id), try b.param(p_hidden)), try b.varRef(i_d.var_id));
    const st_out = try b.storeGlobal(p_out, out_off, try b.bin(.mul, try b.varRef(acc_d.var_id), try b.param(p_inv_hc)), .nontemporal);

    const guard = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.lt, try b.varRef(t_d.var_id), try b.param(p_m_tokens)), try b.bin(.lt, try b.varRef(i_d.var_id), try b.param(p_hidden))),
        &.{ base_d.stmt_id, acc_d.stmt_id, loop_c, st_out },
        &.{},
    );

    return try b.finish(&.{ t_d.stmt_id, i_d.stmt_id, guard });
}

/// Hyper-connection Gemma-style pre-norm `(1 + w)` fused with stream sigmoid gating mix:
///   out[t, c, i] = (x[t, c, i] * rsqrt(mean(x[t, c]^2) + eps)) * (1 + w[c, i]) * sigmoid(g[t, c, i]) * inv_hc
/// Matches `hix2_qwen4_hc_norm_f16` RMSNorm semantics fused with per-stream gate scaling.
/// Grid: (m_tokens, hc_count, 1), Block: (256, 1, 1).
pub fn buildQwen4HcNormMixF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "qwen4_hc_norm_mix_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_w = try b.addParam("weight", .ptr_const, .f16);
    const p_g = try b.addParam("g_logits", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_hc = try b.addParam("hc_count", .scalar, .u32);
    const p_hidden = try b.addParam("hidden_size", .scalar, .u32);
    const p_eps = try b.addParam("eps", .scalar, .f32);
    const p_inv_hc = try b.addParam("inv_hc", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);

    const t_d = try b.declVar("t", .u32, false, try b.blockId(.x));
    const c_d = try b.declVar("c", .u32, false, try b.blockId(.y));
    const tid_x = try b.tid(.x);
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());

    const stream_off_d = try b.declVar(
        "stream_off",
        .u32,
        false,
        try b.bin(.mul, try b.bin(.add, try b.bin(.mul, try b.varRef(t_d.var_id), try b.param(p_hc)), try b.varRef(c_d.var_id)), try b.param(p_hidden)),
    );
    const w_off_d = try b.declVar("w_off", .u32, false, try b.bin(.mul, try b.varRef(c_d.var_id), try b.param(p_hidden)));

    const sq_d = try b.declVar("sq", .f32, true, try b.constF32(0.0));
    const it1 = try b.addLoopIterVar("i1", .u32);
    const v1_d = try b.declVar("v1", .f32, false, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(stream_off_d.var_id), try b.varRef(it1)), .cached));
    const sq_upd = try b.assign(sq_d.var_id, try b.fma(try b.varRef(v1_d.var_id), try b.varRef(v1_d.var_id), try b.varRef(sq_d.var_id)));
    const loop1 = try b.loop(it1, tid_x, try b.param(p_hidden), try b.constU32(block_threads), &.{ v1_d.stmt_id, sq_upd });

    const wave_sq_d = try b.declVar("wave_sq", .f32, false, try b.waveSum(try b.varRef(sq_d.var_id)));
    const st_w = try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wave_sq_d.var_id));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_w}, &.{});
    const bar = try b.barrier();

    const partial_d = try b.declVar("wave_partial", .f32, true, try b.constF32(0.0));
    const ld_pw = try b.assign(partial_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_pw}, &.{});
    const row_sq_d = try b.declVar("row_sq", .f32, false, try b.waveSum(try b.varRef(partial_d.var_id)));

    const inv_hidden = try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, try b.param(p_hidden)));
    const inv_rms_d = try b.declVar("inv_rms", .f32, false, try b.rsqrt(try b.fma(try b.varRef(row_sq_d.var_id), inv_hidden, try b.param(p_eps))));

    const it2 = try b.addLoopIterVar("i2", .u32);
    const idx2 = try b.bin(.add, try b.varRef(stream_off_d.var_id), try b.varRef(it2));
    const xv = try b.loadGlobal(p_x, idx2, .cached);
    const wv = try b.bin(.add, try b.constF32(1.0), try b.loadGlobal(p_w, try b.bin(.add, try b.varRef(w_off_d.var_id), try b.varRef(it2)), .cached));
    const gv = try b.sigmoid(try b.loadGlobal(p_g, idx2, .cached));
    const out_v = try b.bin(.mul, try b.bin(.mul, try b.bin(.mul, xv, try b.varRef(inv_rms_d.var_id)), wv), try b.bin(.mul, gv, try b.param(p_inv_hc)));
    const st_out = try b.storeGlobal(p_out, idx2, out_v, .nontemporal);
    const loop2 = try b.loop(it2, tid_x, try b.param(p_hidden), try b.constU32(block_threads), &.{st_out});

    const guard = try b.ifStmt(
        try b.bin(
            .logical_and,
            try b.bin(.lt, try b.varRef(t_d.var_id), try b.param(p_m_tokens)),
            try b.bin(.logical_and, try b.bin(.lt, try b.varRef(c_d.var_id), try b.param(p_hc)), try b.bin(.gt, try b.param(p_hidden), try b.constU32(0))),
        ),
        &.{
            stream_off_d.stmt_id,
            w_off_d.stmt_id,
            sq_d.stmt_id,
            loop1,
            wave_sq_d.stmt_id,
            if_l0,
            bar,
            partial_d.stmt_id,
            if_vw,
            row_sq_d.stmt_id,
            inv_rms_d.stmt_id,
            loop2,
        },
        &.{},
    );

    return try b.finish(&.{ t_d.stmt_id, c_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

/// Causal depthwise Conv1d (kernel_size=4) + SiLU step (matches `hix2_qwen4_gdn_conv_silu_f16`):
///   y = w0*h0 + w1*h1 + w2*h2 + w3*x_t; qkv[t, c] = silu(y); shift (h0, h1, h2)
/// Grid: (max(ceil(channels / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildQwen4GdnConv1dSiluF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "qwen4_gdn_conv1d_silu_f16", block_threads);
    errdefer b.deinit();

    const p_qkv = try b.addParam("qkv_io", .ptr_mut, .f16);
    const p_cw = try b.addParam("conv_w", .ptr_const, .f16);
    const p_st = try b.addParam("conv_state_io", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_channels = try b.addParam("channels", .scalar, .u32);
    const p_update = try b.addParam("update_state", .scalar, .u32);

    const c_d = try b.declVar(
        "c",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const cw_base_d = try b.declVar("cw_base", .u32, false, try b.bin(.shl, try b.varRef(c_d.var_id), try b.constU32(2)));
    const st_base_d = try b.declVar("st_base", .u32, false, try b.bin(.mul, try b.varRef(c_d.var_id), try b.constU32(3)));

    const w0_d = try b.declVar("w0", .f32, false, try b.loadGlobal(p_cw, try b.varRef(cw_base_d.var_id), .cached));
    const w1_d = try b.declVar("w1", .f32, false, try b.loadGlobal(p_cw, try b.bin(.add, try b.varRef(cw_base_d.var_id), try b.constU32(1)), .cached));
    const w2_d = try b.declVar("w2", .f32, false, try b.loadGlobal(p_cw, try b.bin(.add, try b.varRef(cw_base_d.var_id), try b.constU32(2)), .cached));
    const w3_d = try b.declVar("w3", .f32, false, try b.loadGlobal(p_cw, try b.bin(.add, try b.varRef(cw_base_d.var_id), try b.constU32(3)), .cached));

    const h0_d = try b.declVar("h0", .f32, true, try b.loadGlobal(p_st, try b.varRef(st_base_d.var_id), .cached));
    const h1_d = try b.declVar("h1", .f32, true, try b.loadGlobal(p_st, try b.bin(.add, try b.varRef(st_base_d.var_id), try b.constU32(1)), .cached));
    const h2_d = try b.declVar("h2", .f32, true, try b.loadGlobal(p_st, try b.bin(.add, try b.varRef(st_base_d.var_id), try b.constU32(2)), .cached));

    const it = try b.addLoopIterVar("t", .u32);
    const idx = try b.bin(.add, try b.bin(.mul, try b.varRef(it), try b.param(p_channels)), try b.varRef(c_d.var_id));
    const x_d = try b.declVar("xv", .f32, false, try b.loadGlobal(p_qkv, idx, .cached));
    const y0 = try b.fma(try b.varRef(w0_d.var_id), try b.varRef(h0_d.var_id), try b.bin(.mul, try b.varRef(w1_d.var_id), try b.varRef(h1_d.var_id)));
    const y1 = try b.fma(try b.varRef(w2_d.var_id), try b.varRef(h2_d.var_id), y0);
    const y = try b.fma(try b.varRef(w3_d.var_id), try b.varRef(x_d.var_id), y1);
    const st_qkv = try b.storeGlobal(p_qkv, idx, try b.silu(y), .cached);
    const sh0 = try b.assign(h0_d.var_id, try b.varRef(h1_d.var_id));
    const sh1 = try b.assign(h1_d.var_id, try b.varRef(h2_d.var_id));
    const sh2 = try b.assign(h2_d.var_id, try b.varRef(x_d.var_id));
    const loop_t = try b.loop(it, try b.constU32(0), try b.param(p_m_tokens), try b.constU32(1), &.{ x_d.stmt_id, st_qkv, sh0, sh1, sh2 });

    const if_upd = try b.ifStmt(
        try b.bin(.ne, try b.param(p_update), try b.constU32(0)),
        &.{
            try b.storeGlobal(p_st, try b.varRef(st_base_d.var_id), try b.varRef(h0_d.var_id), .cached),
            try b.storeGlobal(p_st, try b.bin(.add, try b.varRef(st_base_d.var_id), try b.constU32(1)), try b.varRef(h1_d.var_id), .cached),
            try b.storeGlobal(p_st, try b.bin(.add, try b.varRef(st_base_d.var_id), try b.constU32(2)), try b.varRef(h2_d.var_id), .cached),
        },
        &.{},
    );

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(c_d.var_id), try b.param(p_channels)),
        &.{ cw_base_d.stmt_id, st_base_d.stmt_id, w0_d.stmt_id, w1_d.stmt_id, w2_d.stmt_id, w3_d.stmt_id, h0_d.stmt_id, h1_d.stmt_id, h2_d.stmt_id, loop_t, if_upd },
        &.{},
    );

    return try b.finish(&.{ c_d.stmt_id, guard });
}

/// Single-step Gated Delta-Rule recurrence update (matches `hix2_qwen4_gdn_step_f32` core):
///   q_n = q * rsqrt(sum(q^2) + eps) * q_scale,  k_n = k * rsqrt(sum(k^2) + eps)
///   for each row j in [0..127]:
///     s_j *= decay[hv]
///     delta = beta[hv] * (v[hv, j] - dot(s_j, k_n))
///     s_j += delta * k_n
///     out[hv, j] = dot(s_j, q_n)
/// Precomputed `decay[hv]` / `beta[hv]` keep this backend-exact without `log1p`.
/// Grid: (num_v_heads, 1, 1), Block: (128, 1, 1) (4 waves x 32 lanes, head_dim = 128).
pub fn buildQwen4GdnDeltaRuleStepF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 128;

    var b = ast.Builder.init(allocator, "qwen4_gdn_delta_rule_step_f16", block_threads);
    errdefer b.deinit();

    const p_q = try b.addParam("q", .ptr_const, .f16);
    const p_k = try b.addParam("k", .ptr_const, .f16);
    const p_v = try b.addParam("v", .ptr_const, .f16);
    const p_decay = try b.addParam("decay", .ptr_const, .f32);
    const p_beta = try b.addParam("beta", .ptr_const, .f32);
    const p_state = try b.addParam("state_io", .ptr_mut, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_v_heads = try b.addParam("num_v_heads", .scalar, .u32);
    const p_gqa_ratio = try b.addParam("gqa_ratio", .scalar, .u32);
    const p_q_scale = try b.addParam("q_scale", .scalar, .f32);
    const p_eps = try b.addParam("eps", .scalar, .f32);
    const p_update = try b.addParam("update_state", .scalar, .u32);

    const s_q = try b.addLds("s_q", .f32, 128);
    const s_k = try b.addLds("s_k", .f32, 128);
    const s_red = try b.addLds("s_red", .f32, 8);

    const hv_d = try b.declVar("hv", .u32, false, try b.blockId(.x));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());

    const hk_d = try b.declVar("hk", .u32, false, try b.bin(.div, try b.varRef(hv_d.var_id), try b.param(p_gqa_ratio)));
    const qk_idx = try b.bin(.add, try b.bin(.shl, try b.varRef(hk_d.var_id), try b.constU32(7)), try b.varRef(tid_d.var_id));
    const v_base_d = try b.declVar("v_base", .u32, false, try b.bin(.shl, try b.varRef(hv_d.var_id), try b.constU32(7)));
    const s_base_d = try b.declVar("s_base", .u32, false, try b.bin(.shl, try b.varRef(hv_d.var_id), try b.constU32(14)));

    const qf_d = try b.declVar("qf", .f32, false, try b.loadGlobal(p_q, qk_idx, .cached));
    const kf_d = try b.declVar("kf", .f32, false, try b.loadGlobal(p_k, qk_idx, .cached));
    const qw_d = try b.declVar("qw", .f32, false, try b.waveSum(try b.bin(.mul, try b.varRef(qf_d.var_id), try b.varRef(qf_d.var_id))));
    const kw_d = try b.declVar("kw", .f32, false, try b.waveSum(try b.bin(.mul, try b.varRef(kf_d.var_id), try b.varRef(kf_d.var_id))));
    const if_l0 = try b.ifStmt(
        try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)),
        &.{
            try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(qw_d.var_id)),
            try b.storeLds(s_red, try b.bin(.add, try b.varRef(wave_d.var_id), try b.constU32(4)), try b.varRef(kw_d.var_id)),
        },
        &.{},
    );
    const bar0 = try b.barrier();

    const q_sum = try b.bin(
        .add,
        try b.bin(.add, try b.loadLds(s_red, try b.constU32(0)), try b.loadLds(s_red, try b.constU32(1))),
        try b.bin(.add, try b.loadLds(s_red, try b.constU32(2)), try b.loadLds(s_red, try b.constU32(3))),
    );
    const k_sum = try b.bin(
        .add,
        try b.bin(.add, try b.loadLds(s_red, try b.constU32(4)), try b.loadLds(s_red, try b.constU32(5))),
        try b.bin(.add, try b.loadLds(s_red, try b.constU32(6)), try b.loadLds(s_red, try b.constU32(7))),
    );
    const inv_q_d = try b.declVar("inv_q", .f32, false, try b.bin(.mul, try b.rsqrt(try b.bin(.add, q_sum, try b.param(p_eps))), try b.param(p_q_scale)));
    const inv_k_d = try b.declVar("inv_k", .f32, false, try b.rsqrt(try b.bin(.add, k_sum, try b.param(p_eps))));
    const st_sq = try b.storeLds(s_q, try b.varRef(tid_d.var_id), try b.bin(.mul, try b.varRef(qf_d.var_id), try b.varRef(inv_q_d.var_id)));
    const st_sk = try b.storeLds(s_k, try b.varRef(tid_d.var_id), try b.bin(.mul, try b.varRef(kf_d.var_id), try b.varRef(inv_k_d.var_id)));
    const bar1 = try b.barrier();

    const decay_d = try b.declVar("decay_v", .f32, false, try b.loadGlobal(p_decay, try b.varRef(hv_d.var_id), .cached));
    const beta_d = try b.declVar("beta_v", .f32, false, try b.loadGlobal(p_beta, try b.varRef(hv_d.var_id), .cached));

    // Preload each lane's 4 K and Q elements (lane * 4 + 0..3).
    const c_off_d = try b.declVar("c_off", .u32, false, try b.bin(.shl, try b.varRef(lane_d.var_id), try b.constU32(2)));
    const k0_d = try b.declVar("k0", .f32, false, try b.loadLds(s_k, try b.varRef(c_off_d.var_id)));
    const k1_d = try b.declVar("k1", .f32, false, try b.loadLds(s_k, try b.bin(.add, try b.varRef(c_off_d.var_id), try b.constU32(1))));
    const k2_d = try b.declVar("k2", .f32, false, try b.loadLds(s_k, try b.bin(.add, try b.varRef(c_off_d.var_id), try b.constU32(2))));
    const k3_d = try b.declVar("k3", .f32, false, try b.loadLds(s_k, try b.bin(.add, try b.varRef(c_off_d.var_id), try b.constU32(3))));
    const q0_d = try b.declVar("q0", .f32, false, try b.loadLds(s_q, try b.varRef(c_off_d.var_id)));
    const q1_d = try b.declVar("q1", .f32, false, try b.loadLds(s_q, try b.bin(.add, try b.varRef(c_off_d.var_id), try b.constU32(1))));
    const q2_d = try b.declVar("q2", .f32, false, try b.loadLds(s_q, try b.bin(.add, try b.varRef(c_off_d.var_id), try b.constU32(2))));
    const q3_d = try b.declVar("q3", .f32, false, try b.loadLds(s_q, try b.bin(.add, try b.varRef(c_off_d.var_id), try b.constU32(3))));

    // Uniform loop `jb` over 32 groups x 4 waves = 128 rows (keeps waveSum wave-uniform).
    const jb = try b.addLoopIterVar("jb", .u32);
    const j_d = try b.declVar("j", .u32, false, try b.bin(.add, try b.bin(.shl, try b.varRef(jb), try b.constU32(2)), try b.varRef(wave_d.var_id)));
    const row_s_d = try b.declVar("row_s", .u32, false, try b.bin(.add, try b.bin(.add, try b.varRef(s_base_d.var_id), try b.bin(.shl, try b.varRef(j_d.var_id), try b.constU32(7))), try b.varRef(c_off_d.var_id)));

    const s0_d = try b.declVar("s0", .f32, true, try b.bin(.mul, try b.loadGlobal(p_state, try b.varRef(row_s_d.var_id), .cached), try b.varRef(decay_d.var_id)));
    const s1_d = try b.declVar("s1", .f32, true, try b.bin(.mul, try b.loadGlobal(p_state, try b.bin(.add, try b.varRef(row_s_d.var_id), try b.constU32(1)), .cached), try b.varRef(decay_d.var_id)));
    const s2_d = try b.declVar("s2", .f32, true, try b.bin(.mul, try b.loadGlobal(p_state, try b.bin(.add, try b.varRef(row_s_d.var_id), try b.constU32(2)), .cached), try b.varRef(decay_d.var_id)));
    const s3_d = try b.declVar("s3", .f32, true, try b.bin(.mul, try b.loadGlobal(p_state, try b.bin(.add, try b.varRef(row_s_d.var_id), try b.constU32(3)), .cached), try b.varRef(decay_d.var_id)));

    const dot_k = try b.fma(
        try b.varRef(s3_d.var_id),
        try b.varRef(k3_d.var_id),
        try b.fma(
            try b.varRef(s2_d.var_id),
            try b.varRef(k2_d.var_id),
            try b.fma(try b.varRef(s1_d.var_id), try b.varRef(k1_d.var_id), try b.bin(.mul, try b.varRef(s0_d.var_id), try b.varRef(k0_d.var_id))),
        ),
    );
    const v_pred_d = try b.declVar("v_pred", .f32, false, try b.waveSum(dot_k));
    const vj = try b.loadGlobal(p_v, try b.bin(.add, try b.varRef(v_base_d.var_id), try b.varRef(j_d.var_id)), .cached);
    const delta_d = try b.declVar("delta", .f32, false, try b.bin(.mul, try b.varRef(beta_d.var_id), try b.bin(.sub, vj, try b.varRef(v_pred_d.var_id))));

    const up0 = try b.assign(s0_d.var_id, try b.fma(try b.varRef(delta_d.var_id), try b.varRef(k0_d.var_id), try b.varRef(s0_d.var_id)));
    const up1 = try b.assign(s1_d.var_id, try b.fma(try b.varRef(delta_d.var_id), try b.varRef(k1_d.var_id), try b.varRef(s1_d.var_id)));
    const up2 = try b.assign(s2_d.var_id, try b.fma(try b.varRef(delta_d.var_id), try b.varRef(k2_d.var_id), try b.varRef(s2_d.var_id)));
    const up3 = try b.assign(s3_d.var_id, try b.fma(try b.varRef(delta_d.var_id), try b.varRef(k3_d.var_id), try b.varRef(s3_d.var_id)));

    const if_st = try b.ifStmt(
        try b.bin(.ne, try b.param(p_update), try b.constU32(0)),
        &.{
            try b.storeGlobal(p_state, try b.varRef(row_s_d.var_id), try b.varRef(s0_d.var_id), .cached),
            try b.storeGlobal(p_state, try b.bin(.add, try b.varRef(row_s_d.var_id), try b.constU32(1)), try b.varRef(s1_d.var_id), .cached),
            try b.storeGlobal(p_state, try b.bin(.add, try b.varRef(row_s_d.var_id), try b.constU32(2)), try b.varRef(s2_d.var_id), .cached),
            try b.storeGlobal(p_state, try b.bin(.add, try b.varRef(row_s_d.var_id), try b.constU32(3)), try b.varRef(s3_d.var_id), .cached),
        },
        &.{},
    );

    const dot_q = try b.fma(
        try b.varRef(s3_d.var_id),
        try b.varRef(q3_d.var_id),
        try b.fma(
            try b.varRef(s2_d.var_id),
            try b.varRef(q2_d.var_id),
            try b.fma(try b.varRef(s1_d.var_id), try b.varRef(q1_d.var_id), try b.bin(.mul, try b.varRef(s0_d.var_id), try b.varRef(q0_d.var_id))),
        ),
    );
    const yj_d = try b.declVar("yj", .f32, false, try b.waveSum(dot_q));
    const st_y = try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(v_base_d.var_id), try b.varRef(j_d.var_id)), try b.varRef(yj_d.var_id), .nontemporal);
    const if_lane0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_y}, &.{});

    const loop_j = try b.loop(jb, try b.constU32(0), try b.constU32(32), try b.constU32(1), &.{
        j_d.stmt_id,
        row_s_d.stmt_id,
        s0_d.stmt_id,
        s1_d.stmt_id,
        s2_d.stmt_id,
        s3_d.stmt_id,
        v_pred_d.stmt_id,
        delta_d.stmt_id,
        up0,
        up1,
        up2,
        up3,
        if_st,
        yj_d.stmt_id,
        if_lane0,
    });

    const valid = try b.bin(.logical_and, try b.bin(.lt, try b.varRef(hv_d.var_id), try b.param(p_num_v_heads)), try b.bin(.gt, try b.param(p_gqa_ratio), try b.constU32(0)));
    const guard = try b.ifStmt(
        valid,
        &.{
            hk_d.stmt_id,
            v_base_d.stmt_id,
            s_base_d.stmt_id,
            qf_d.stmt_id,
            kf_d.stmt_id,
            qw_d.stmt_id,
            kw_d.stmt_id,
            if_l0,
            bar0,
            inv_q_d.stmt_id,
            inv_k_d.stmt_id,
            st_sq,
            st_sk,
            bar1,
            decay_d.stmt_id,
            beta_d.stmt_id,
            c_off_d.stmt_id,
            k0_d.stmt_id,
            k1_d.stmt_id,
            k2_d.stmt_id,
            k3_d.stmt_id,
            q0_d.stmt_id,
            q1_d.stmt_id,
            q2_d.stmt_id,
            q3_d.stmt_id,
            loop_j,
        },
        &.{},
    );

    return try b.finish(&.{ hv_d.stmt_id, tid_d.stmt_id, wave_d.stmt_id, lane_d.stmt_id, guard });
}

/// Fused Q/K Gemma-style RMSNorm `(1 + w)` + partial NeoX RoPE (matches `hix2_qwen4_qsa_prep_f16`):
///   - Normalizes head vector over `head_dim <= 256` with `(1 + norm_w[i])`
///   - Applies NeoX half-split RoPE to `[0..rotary_dim)` and passes `[rotary_dim..head_dim)` through.
/// Grid: (num_heads, 1, 1), Block: (256, 1, 1).
pub fn buildQwen4QsaQkNormRopeF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "qwen4_qsa_qk_norm_rope_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_norm_w = try b.addParam("norm_w", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_heads = try b.addParam("num_heads", .scalar, .u32);
    const p_head_dim = try b.addParam("head_dim", .scalar, .u32);
    const p_rotary_dim = try b.addParam("rotary_dim", .scalar, .u32);
    const p_pos = try b.addParam("pos", .scalar, .u32);
    const p_log_theta = try b.addParam("log_theta", .scalar, .f32);
    const p_eps = try b.addParam("eps", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);
    const s_norm = try b.addLds("s_norm", .f32, block_threads);

    const h_d = try b.declVar("h", .u32, false, try b.blockId(.x));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const base_d = try b.declVar("base", .u32, false, try b.bin(.mul, try b.varRef(h_d.var_id), try b.param(p_head_dim)));
    const half_d = try b.declVar("half_rot", .u32, false, try b.bin(.shr, try b.param(p_rotary_dim), try b.constU32(1)));

    const xv_d = try b.declVar("xv", .f32, true, try b.constF32(0.0));
    const ld_x = try b.assign(xv_d.var_id, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), .cached));
    const if_ldx = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)), &.{ld_x}, &.{});

    const wsq_d = try b.declVar("wsq", .f32, false, try b.waveSum(try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(xv_d.var_id))));
    const st_w = try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wsq_d.var_id));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_w}, &.{});
    const bar0 = try b.barrier();

    const psq_d = try b.declVar("psq", .f32, true, try b.constF32(0.0));
    const ld_psq = try b.assign(psq_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_psq}, &.{});
    const hsq_d = try b.declVar("hsq", .f32, false, try b.waveSum(try b.varRef(psq_d.var_id)));

    const inv_rms_d = try b.declVar(
        "inv_rms",
        .f32,
        false,
        try b.rsqrt(try b.fma(try b.varRef(hsq_d.var_id), try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, try b.param(p_head_dim))), try b.param(p_eps))),
    );

    const nv_d = try b.declVar("nv", .f32, true, try b.constF32(0.0));
    const calc_nv = try b.assign(
        nv_d.var_id,
        try b.bin(.mul, try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(inv_rms_d.var_id)), try b.bin(.add, try b.constF32(1.0), try b.loadGlobal(p_norm_w, try b.varRef(tid_d.var_id), .cached))),
    );
    const if_nv = try b.ifStmt(try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)), &.{calc_nv}, &.{});
    const st_sn = try b.storeLds(s_norm, try b.varRef(tid_d.var_id), try b.varRef(nv_d.var_id));
    const bar1 = try b.barrier();

    // Rotate pairs [0..half_rot) <-> [half_rot..rotary_dim).
    const frac = try b.bin(.div, try b.cast(.f32, try b.bin(.shl, try b.varRef(tid_d.var_id), try b.constU32(1))), try b.cast(.f32, try b.param(p_rotary_dim)));
    const ang_d = try b.declVar("angle", .f32, false, try b.bin(.mul, try b.cast(.f32, try b.param(p_pos)), try b.exp(try b.neg(try b.bin(.mul, try b.param(p_log_theta), frac)))));
    const cs_d = try b.declVar("cs", .f32, false, try b.cos(try b.varRef(ang_d.var_id)));
    const sn_d = try b.declVar("sn", .f32, false, try b.sin(try b.varRef(ang_d.var_id)));
    const x0_d = try b.declVar("x0", .f32, false, try b.loadLds(s_norm, try b.varRef(tid_d.var_id)));
    const x1_d = try b.declVar("x1", .f32, false, try b.loadLds(s_norm, try b.bin(.add, try b.varRef(tid_d.var_id), try b.varRef(half_d.var_id))));
    const y0 = try b.fma(try b.varRef(x0_d.var_id), try b.varRef(cs_d.var_id), try b.neg(try b.bin(.mul, try b.varRef(x1_d.var_id), try b.varRef(sn_d.var_id))));
    const y1 = try b.fma(try b.varRef(x0_d.var_id), try b.varRef(sn_d.var_id), try b.bin(.mul, try b.varRef(x1_d.var_id), try b.varRef(cs_d.var_id)));
    const if_rot = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.varRef(half_d.var_id)),
        &.{
            ang_d.stmt_id,
            cs_d.stmt_id,
            sn_d.stmt_id,
            x0_d.stmt_id,
            x1_d.stmt_id,
            try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), y0, .nontemporal),
            try b.storeGlobal(p_out, try b.bin(.add, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), try b.varRef(half_d.var_id)), y1, .nontemporal),
        },
        &.{},
    );

    // Pass-through tail [rotary_dim..head_dim).
    const if_tail = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.ge, try b.varRef(tid_d.var_id), try b.param(p_rotary_dim)), try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim))),
        &.{try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), try b.varRef(nv_d.var_id), .nontemporal)},
        &.{},
    );

    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(h_d.var_id), try b.param(p_num_heads)),
        try b.bin(
            .logical_and,
            try b.bin(.gt, try b.param(p_head_dim), try b.constU32(0)),
            try b.bin(
                .logical_and,
                try b.bin(.le, try b.param(p_head_dim), try b.constU32(block_threads)),
                try b.bin(.le, try b.param(p_rotary_dim), try b.param(p_head_dim)),
            ),
        ),
    );
    const guard = try b.ifStmt(
        valid,
        &.{ base_d.stmt_id, half_d.stmt_id, xv_d.stmt_id, if_ldx, wsq_d.stmt_id, if_l0, bar0, psq_d.stmt_id, if_vw, hsq_d.stmt_id, inv_rms_d.stmt_id, nv_d.stmt_id, if_nv, st_sn, bar1, if_rot, if_tail },
        &.{},
    );

    return try b.finish(&.{ h_d.stmt_id, tid_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

/// Per-Layer Embedding (PLE) gather + sigmoid-gated residual add:
///   emb = (tok_id < vocab_size) ? ple_table[tok_id, i] : 0
///   out[t, i] = h_in[t, i] + sigmoid(gate_logits[t, i]) * emb
/// Grid: (m_tokens, max(ceil(hidden_size / 256), 1), 1), Block: (256, 1, 1).
pub fn buildQwen4PleLookupGateF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "qwen4_ple_lookup_gate_f16", block_threads);
    errdefer b.deinit();

    const p_tok_ids = try b.addParam("token_ids", .ptr_const, .u32);
    const p_table = try b.addParam("ple_table", .ptr_const, .f16);
    const p_h_in = try b.addParam("h_in", .ptr_const, .f16);
    const p_gate = try b.addParam("gate_logits", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_hidden = try b.addParam("hidden_size", .scalar, .u32);
    const p_vocab = try b.addParam("vocab_size", .scalar, .u32);

    const t_d = try b.declVar("t", .u32, false, try b.blockId(.x));
    const i_d = try b.declVar(
        "i",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.y), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const tok_d = try b.declVar("tok_id", .u32, false, try b.loadGlobal(p_tok_ids, try b.varRef(t_d.var_id), .cached));
    const emb_d = try b.declVar("emb", .f32, true, try b.constF32(0.0));
    const ld_emb = try b.assign(
        emb_d.var_id,
        try b.loadGlobal(p_table, try b.bin(.add, try b.bin(.mul, try b.varRef(tok_d.var_id), try b.param(p_hidden)), try b.varRef(i_d.var_id)), .nontemporal),
    );
    const if_v = try b.ifStmt(try b.bin(.lt, try b.varRef(tok_d.var_id), try b.param(p_vocab)), &.{ld_emb}, &.{});

    const ioff = try b.bin(.add, try b.bin(.mul, try b.varRef(t_d.var_id), try b.param(p_hidden)), try b.varRef(i_d.var_id));
    const hv = try b.loadGlobal(p_h_in, ioff, .cached);
    const gv = try b.sigmoid(try b.loadGlobal(p_gate, ioff, .cached));
    const st_out = try b.storeGlobal(p_out, ioff, try b.fma(gv, try b.varRef(emb_d.var_id), hv), .nontemporal);

    const guard = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.lt, try b.varRef(t_d.var_id), try b.param(p_m_tokens)), try b.bin(.lt, try b.varRef(i_d.var_id), try b.param(p_hidden))),
        &.{ tok_d.stmt_id, emb_d.stmt_id, if_v, st_out },
        &.{},
    );

    return try b.finish(&.{ t_d.stmt_id, i_d.stmt_id, guard });
}

pub fn buildAllQwen4Tier1Blocks(allocator: std.mem.Allocator) ![6]ast.Kernel {
    var k0 = try buildQwen4HcCombineF16(allocator);
    errdefer k0.deinit(allocator);
    var k1 = try buildQwen4HcNormMixF16(allocator);
    errdefer k1.deinit(allocator);
    var k2 = try buildQwen4GdnConv1dSiluF16(allocator);
    errdefer k2.deinit(allocator);
    var k3 = try buildQwen4GdnDeltaRuleStepF16(allocator);
    errdefer k3.deinit(allocator);
    var k4 = try buildQwen4QsaQkNormRopeF16(allocator);
    errdefer k4.deinit(allocator);
    var k5 = try buildQwen4PleLookupGateF16(allocator);
    errdefer k5.deinit(allocator);
    return .{ k0, k1, k2, k3, k4, k5 };
}
