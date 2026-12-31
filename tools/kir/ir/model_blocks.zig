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
///   - Requires even `rotary_dim <= head_dim` (`(rotary_dim & 1) == 0`); applies NeoX half-split
///     RoPE to `[0..rotary_dim)` and passes `[rotary_dim..head_dim)` through.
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

    // Pass-through tail [half_rot * 2..head_dim).
    const rot_even = try b.bin(.shl, try b.varRef(half_d.var_id), try b.constU32(1));
    const if_tail = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.ge, try b.varRef(tid_d.var_id), rot_even), try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim))),
        &.{try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), try b.varRef(nv_d.var_id), .nontemporal)},
        &.{},
    );

    const even_rot = try b.bin(.eq, try b.bin(.bit_and, try b.param(p_rotary_dim), try b.constU32(1)), try b.constU32(0));
    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(h_d.var_id), try b.param(p_num_heads)),
        try b.bin(
            .logical_and,
            try b.bin(.gt, try b.param(p_head_dim), try b.constU32(0)),
            try b.bin(
                .logical_and,
                try b.bin(.le, try b.param(p_head_dim), try b.constU32(block_threads)),
                try b.bin(.logical_and, try b.bin(.le, try b.param(p_rotary_dim), try b.param(p_head_dim)), even_rot),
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

// ============================================================================
// Wave K4b — Tier 1 `DeepSeek-V4.1` (mHC/MLA/Engram) & `Mistral-5` (DSA/GDP/ReLU2)
// ============================================================================

/// DeepSeek-V4.1 delayed mHC 4-stream pre-mix projection:
///   out[m, i] = sum_{s=0..3} gates[m, s] * res[m, s, i]
/// Matches `hix2_ds41_mhc_pre_mix` (FP16 stream storage, FP32 accumulate).
/// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
pub fn buildDsv41MhcPreMixF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "dsv41_mhc_pre_mix_f16", block_threads);
    errdefer b.deinit();

    const p_res = try b.addParam("res", .ptr_const, .f16);
    const p_gates = try b.addParam("gates", .ptr_const, .f32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_hidden = try b.addParam("hidden", .scalar, .u32);

    const m_d = try b.declVar("m", .u32, false, try b.blockId(.x));
    const g_base_d = try b.declVar("g_base", .u32, false, try b.bin(.shl, try b.varRef(m_d.var_id), try b.constU32(2)));
    const g0_d = try b.declVar("g0", .f32, false, try b.loadGlobal(p_gates, try b.varRef(g_base_d.var_id), .cached));
    const g1_d = try b.declVar("g1", .f32, false, try b.loadGlobal(p_gates, try b.bin(.add, try b.varRef(g_base_d.var_id), try b.constU32(1)), .cached));
    const g2_d = try b.declVar("g2", .f32, false, try b.loadGlobal(p_gates, try b.bin(.add, try b.varRef(g_base_d.var_id), try b.constU32(2)), .cached));
    const g3_d = try b.declVar("g3", .f32, false, try b.loadGlobal(p_gates, try b.bin(.add, try b.varRef(g_base_d.var_id), try b.constU32(3)), .cached));

    const r_base_d = try b.declVar("r_base", .u32, false, try b.bin(.mul, try b.bin(.shl, try b.varRef(m_d.var_id), try b.constU32(2)), try b.param(p_hidden)));
    const o_base_d = try b.declVar("o_base", .u32, false, try b.bin(.mul, try b.varRef(m_d.var_id), try b.param(p_hidden)));

    const it = try b.addLoopIterVar("i", .u32);
    const s0 = try b.loadGlobal(p_res, try b.bin(.add, try b.varRef(r_base_d.var_id), try b.varRef(it)), .cached);
    const s1 = try b.loadGlobal(p_res, try b.bin(.add, try b.bin(.add, try b.varRef(r_base_d.var_id), try b.param(p_hidden)), try b.varRef(it)), .cached);
    const s2 = try b.loadGlobal(p_res, try b.bin(.add, try b.bin(.add, try b.varRef(r_base_d.var_id), try b.bin(.shl, try b.param(p_hidden), try b.constU32(1))), try b.varRef(it)), .cached);
    const s3 = try b.loadGlobal(p_res, try b.bin(.add, try b.bin(.add, try b.varRef(r_base_d.var_id), try b.bin(.mul, try b.param(p_hidden), try b.constU32(3))), try b.varRef(it)), .cached);
    const acc0 = try b.fma(try b.varRef(g0_d.var_id), s0, try b.bin(.mul, try b.varRef(g1_d.var_id), s1));
    const acc1 = try b.fma(try b.varRef(g2_d.var_id), s2, acc0);
    const acc = try b.fma(try b.varRef(g3_d.var_id), s3, acc1);
    const st_out = try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(o_base_d.var_id), try b.varRef(it)), acc, .nontemporal);
    const loop_i = try b.loop(it, try b.tid(.x), try b.param(p_hidden), try b.constU32(block_threads), &.{st_out});

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(m_d.var_id), try b.param(p_m_tokens)),
        &.{ g_base_d.stmt_id, g0_d.stmt_id, g1_d.stmt_id, g2_d.stmt_id, g3_d.stmt_id, r_base_d.stmt_id, o_base_d.stmt_id, loop_i },
        &.{},
    );

    return try b.finish(&.{ m_d.stmt_id, guard });
}

/// DeepSeek-V4.1 MLA decoupled latent RMSNorm + decoupled RoPE key pack:
///   - Normalizes `kv_lora[m, 0..lora_dim)` with `norm_w[0..lora_dim)` into `out[m, 0..lora_dim)`
///   - Applies half-split NeoX RoPE to `k_pe[m, 0..rope_dim)` (even `rope_dim <= 256`) into
///     `out[m, lora_dim..lora_dim + rope_dim)`.
/// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
pub fn buildDsv41MlaRopeAbsorbF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "dsv41_mla_rope_absorb_f16", block_threads);
    errdefer b.deinit();

    const p_lora = try b.addParam("kv_lora", .ptr_const, .f16);
    const p_kpe = try b.addParam("k_pe", .ptr_const, .f16);
    const p_norm_w = try b.addParam("norm_w", .ptr_const, .f16);
    const p_positions = try b.addParam("positions", .ptr_const, .u32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_lora_dim = try b.addParam("lora_dim", .scalar, .u32);
    const p_rope_dim = try b.addParam("rope_dim", .scalar, .u32);
    const p_log_theta = try b.addParam("log_theta", .scalar, .f32);
    const p_eps = try b.addParam("eps", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);

    const m_d = try b.declVar("m", .u32, false, try b.blockId(.x));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());

    const out_stride_d = try b.declVar("out_stride", .u32, false, try b.bin(.add, try b.param(p_lora_dim), try b.param(p_rope_dim)));
    const lora_base_d = try b.declVar("lora_base", .u32, false, try b.bin(.mul, try b.varRef(m_d.var_id), try b.param(p_lora_dim)));
    const kpe_base_d = try b.declVar("kpe_base", .u32, false, try b.bin(.mul, try b.varRef(m_d.var_id), try b.param(p_rope_dim)));
    const out_base_d = try b.declVar("out_base", .u32, false, try b.bin(.mul, try b.varRef(m_d.var_id), try b.varRef(out_stride_d.var_id)));

    // Part 1: RMSNorm compressed latent.
    const sq_d = try b.declVar("sq", .f32, true, try b.constF32(0.0));
    const it1 = try b.addLoopIterVar("i1", .u32);
    const v1_d = try b.declVar("v1", .f32, false, try b.loadGlobal(p_lora, try b.bin(.add, try b.varRef(lora_base_d.var_id), try b.varRef(it1)), .cached));
    const sq_upd = try b.assign(sq_d.var_id, try b.fma(try b.varRef(v1_d.var_id), try b.varRef(v1_d.var_id), try b.varRef(sq_d.var_id)));
    const loop1 = try b.loop(it1, try b.varRef(tid_d.var_id), try b.param(p_lora_dim), try b.constU32(block_threads), &.{ v1_d.stmt_id, sq_upd });

    const wsq_d = try b.declVar("wsq", .f32, false, try b.waveSum(try b.varRef(sq_d.var_id)));
    const st_w = try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wsq_d.var_id));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_w}, &.{});
    const bar0 = try b.barrier();
    const psq_d = try b.declVar("psq", .f32, true, try b.constF32(0.0));
    const ld_p = try b.assign(psq_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_p}, &.{});
    const rsq_d = try b.declVar("rsq", .f32, false, try b.waveSum(try b.varRef(psq_d.var_id)));
    const inv_rms_d = try b.declVar(
        "inv_rms",
        .f32,
        false,
        try b.rsqrt(try b.fma(try b.varRef(rsq_d.var_id), try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, try b.param(p_lora_dim))), try b.param(p_eps))),
    );

    const it2 = try b.addLoopIterVar("i2", .u32);
    const xv = try b.loadGlobal(p_lora, try b.bin(.add, try b.varRef(lora_base_d.var_id), try b.varRef(it2)), .cached);
    const wv = try b.loadGlobal(p_norm_w, try b.varRef(it2), .cached);
    const st_l = try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(out_base_d.var_id), try b.varRef(it2)), try b.bin(.mul, try b.bin(.mul, xv, try b.varRef(inv_rms_d.var_id)), wv), .nontemporal);
    const loop2 = try b.loop(it2, try b.varRef(tid_d.var_id), try b.param(p_lora_dim), try b.constU32(block_threads), &.{st_l});

    // Part 2: decoupled half-split NeoX RoPE on k_pe.
    const half_d = try b.declVar("half_rot", .u32, false, try b.bin(.shr, try b.param(p_rope_dim), try b.constU32(1)));
    const pos_d = try b.declVar("pos", .f32, false, try b.cast(.f32, try b.loadGlobal(p_positions, try b.varRef(m_d.var_id), .cached)));
    const frac = try b.bin(.div, try b.cast(.f32, try b.bin(.shl, try b.varRef(tid_d.var_id), try b.constU32(1))), try b.cast(.f32, try b.param(p_rope_dim)));
    const ang_d = try b.declVar("angle", .f32, false, try b.bin(.mul, try b.varRef(pos_d.var_id), try b.exp(try b.neg(try b.bin(.mul, try b.param(p_log_theta), frac)))));
    const cs_d = try b.declVar("cs", .f32, false, try b.cos(try b.varRef(ang_d.var_id)));
    const sn_d = try b.declVar("sn", .f32, false, try b.sin(try b.varRef(ang_d.var_id)));
    const x0_d = try b.declVar("x0", .f32, false, try b.loadGlobal(p_kpe, try b.bin(.add, try b.varRef(kpe_base_d.var_id), try b.varRef(tid_d.var_id)), .cached));
    const x1_d = try b.declVar("x1", .f32, false, try b.loadGlobal(p_kpe, try b.bin(.add, try b.bin(.add, try b.varRef(kpe_base_d.var_id), try b.varRef(tid_d.var_id)), try b.varRef(half_d.var_id)), .cached));
    const y0 = try b.fma(try b.varRef(x0_d.var_id), try b.varRef(cs_d.var_id), try b.neg(try b.bin(.mul, try b.varRef(x1_d.var_id), try b.varRef(sn_d.var_id))));
    const y1 = try b.fma(try b.varRef(x0_d.var_id), try b.varRef(sn_d.var_id), try b.bin(.mul, try b.varRef(x1_d.var_id), try b.varRef(cs_d.var_id)));
    const out_pe = try b.bin(.add, try b.varRef(out_base_d.var_id), try b.param(p_lora_dim));
    const if_rot = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.varRef(half_d.var_id)),
        &.{
            ang_d.stmt_id,
            cs_d.stmt_id,
            sn_d.stmt_id,
            x0_d.stmt_id,
            x1_d.stmt_id,
            try b.storeGlobal(p_out, try b.bin(.add, out_pe, try b.varRef(tid_d.var_id)), y0, .nontemporal),
            try b.storeGlobal(p_out, try b.bin(.add, try b.bin(.add, out_pe, try b.varRef(tid_d.var_id)), try b.varRef(half_d.var_id)), y1, .nontemporal),
        },
        &.{},
    );

    const even_rope = try b.bin(.eq, try b.bin(.bit_and, try b.param(p_rope_dim), try b.constU32(1)), try b.constU32(0));
    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(m_d.var_id), try b.param(p_m_tokens)),
        try b.bin(
            .logical_and,
            try b.bin(.gt, try b.param(p_lora_dim), try b.constU32(0)),
            try b.bin(.logical_and, try b.bin(.le, try b.param(p_rope_dim), try b.constU32(block_threads)), even_rope),
        ),
    );
    const guard = try b.ifStmt(
        valid,
        &.{ out_stride_d.stmt_id, lora_base_d.stmt_id, kpe_base_d.stmt_id, out_base_d.stmt_id, sq_d.stmt_id, loop1, wsq_d.stmt_id, if_l0, bar0, psq_d.stmt_id, if_vw, rsq_d.stmt_id, inv_rms_d.stmt_id, loop2, half_d.stmt_id, pos_d.stmt_id, if_rot },
        &.{},
    );

    return try b.finish(&.{ m_d.stmt_id, tid_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

/// DeepSeek-V4.1 Engram gated residual add (matches `hix2_ds41_engram_gate_add`):
///   rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(k^2) + eps)
///   dnorm = dot(h * k, qkw) * rstd * inv_sqrt_dim
///   mag = sqrt(max(|dnorm|, clamp_value)), gate = sigmoid(sign(dnorm) * mag)
///   res[m, c, d] = fma(gate, val[m, d], res[m, c, d])
/// Uses exact `x * rsqrt(x)` for `sqrt(x)` when `x > 0`.
/// Grid: (m_tokens, hc_mult, 1), Block: (256, 1, 1).
pub fn buildDsv41EngramGateAddF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "dsv41_engram_gate_add_f16", block_threads);
    errdefer b.deinit();

    const p_res = try b.addParam("res_io", .ptr_mut, .f16);
    const p_kv = try b.addParam("kv", .ptr_const, .f16);
    const p_qkw = try b.addParam("qk_weight", .ptr_const, .f32);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_hc = try b.addParam("hc_mult", .scalar, .u32);
    const p_hidden = try b.addParam("hidden", .scalar, .u32);
    const p_rms_eps = try b.addParam("rms_eps", .scalar, .f32);
    const p_inv_sqrt_dim = try b.addParam("inv_sqrt_dim", .scalar, .f32);
    const p_clamp = try b.addParam("clamp_value", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves * 3);

    const m_d = try b.declVar("m", .u32, false, try b.blockId(.x));
    const c_d = try b.declVar("c", .u32, false, try b.blockId(.y));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());

    const kv_stride_d = try b.declVar("kv_stride", .u32, false, try b.bin(.mul, try b.bin(.add, try b.param(p_hc), try b.constU32(1)), try b.param(p_hidden)));
    const res_base_d = try b.declVar("res_base", .u32, false, try b.bin(.mul, try b.bin(.add, try b.bin(.mul, try b.varRef(m_d.var_id), try b.param(p_hc)), try b.varRef(c_d.var_id)), try b.param(p_hidden)));
    const key_base_d = try b.declVar("key_base", .u32, false, try b.bin(.add, try b.bin(.mul, try b.varRef(m_d.var_id), try b.varRef(kv_stride_d.var_id)), try b.bin(.mul, try b.varRef(c_d.var_id), try b.param(p_hidden))));
    const val_base_d = try b.declVar("val_base", .u32, false, try b.bin(.add, try b.bin(.mul, try b.varRef(m_d.var_id), try b.varRef(kv_stride_d.var_id)), try b.bin(.mul, try b.param(p_hc), try b.param(p_hidden))));
    const qkw_base_d = try b.declVar("qkw_base", .u32, false, try b.bin(.mul, try b.varRef(c_d.var_id), try b.param(p_hidden)));

    const hsq_d = try b.declVar("h_sq", .f32, true, try b.constF32(0.0));
    const ksq_d = try b.declVar("k_sq", .f32, true, try b.constF32(0.0));
    const dot_d = try b.declVar("dot", .f32, true, try b.constF32(0.0));

    const it1 = try b.addLoopIterVar("d1", .u32);
    const hv_d = try b.declVar("hv", .f32, false, try b.loadGlobal(p_res, try b.bin(.add, try b.varRef(res_base_d.var_id), try b.varRef(it1)), .cached));
    const kv_d = try b.declVar("kv_v", .f32, false, try b.loadGlobal(p_kv, try b.bin(.add, try b.varRef(key_base_d.var_id), try b.varRef(it1)), .cached));
    const wv_d = try b.declVar("wv", .f32, false, try b.loadGlobal(p_qkw, try b.bin(.add, try b.varRef(qkw_base_d.var_id), try b.varRef(it1)), .cached));
    const u_h = try b.assign(hsq_d.var_id, try b.fma(try b.varRef(hv_d.var_id), try b.varRef(hv_d.var_id), try b.varRef(hsq_d.var_id)));
    const u_k = try b.assign(ksq_d.var_id, try b.fma(try b.varRef(kv_d.var_id), try b.varRef(kv_d.var_id), try b.varRef(ksq_d.var_id)));
    const u_d = try b.assign(dot_d.var_id, try b.fma(try b.bin(.mul, try b.varRef(hv_d.var_id), try b.varRef(kv_d.var_id)), try b.varRef(wv_d.var_id), try b.varRef(dot_d.var_id)));
    const loop1 = try b.loop(it1, try b.varRef(tid_d.var_id), try b.param(p_hidden), try b.constU32(block_threads), &.{ hv_d.stmt_id, kv_d.stmt_id, wv_d.stmt_id, u_h, u_k, u_d });

    const wh_d = try b.declVar("wh", .f32, false, try b.waveSum(try b.varRef(hsq_d.var_id)));
    const wk_d = try b.declVar("wk", .f32, false, try b.waveSum(try b.varRef(ksq_d.var_id)));
    const wd_d = try b.declVar("wd", .f32, false, try b.waveSum(try b.varRef(dot_d.var_id)));
    const if_l0 = try b.ifStmt(
        try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)),
        &.{
            try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wh_d.var_id)),
            try b.storeLds(s_red, try b.bin(.add, try b.varRef(wave_d.var_id), try b.constU32(num_waves)), try b.varRef(wk_d.var_id)),
            try b.storeLds(s_red, try b.bin(.add, try b.varRef(wave_d.var_id), try b.constU32(num_waves * 2)), try b.varRef(wd_d.var_id)),
        },
        &.{},
    );
    const bar0 = try b.barrier();

    const ph_d = try b.declVar("ph", .f32, true, try b.constF32(0.0));
    const pk_d = try b.declVar("pk", .f32, true, try b.constF32(0.0));
    const pd_d = try b.declVar("pd", .f32, true, try b.constF32(0.0));
    const if_vw = try b.ifStmt(
        try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)),
        &.{
            try b.assign(ph_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id))),
            try b.assign(pk_d.var_id, try b.loadLds(s_red, try b.bin(.add, try b.varRef(lane_d.var_id), try b.constU32(num_waves)))),
            try b.assign(pd_d.var_id, try b.loadLds(s_red, try b.bin(.add, try b.varRef(lane_d.var_id), try b.constU32(num_waves * 2)))),
        },
        &.{},
    );
    const th_d = try b.declVar("th", .f32, false, try b.waveSum(try b.varRef(ph_d.var_id)));
    const tk_d = try b.declVar("tk", .f32, false, try b.waveSum(try b.varRef(pk_d.var_id)));
    const td_d = try b.declVar("td", .f32, false, try b.waveSum(try b.varRef(pd_d.var_id)));

    const inv_d = try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, try b.param(p_hidden)));
    const rstd = try b.bin(
        .mul,
        try b.rsqrt(try b.fma(try b.varRef(th_d.var_id), inv_d, try b.param(p_rms_eps))),
        try b.rsqrt(try b.fma(try b.varRef(tk_d.var_id), inv_d, try b.param(p_rms_eps))),
    );
    const dnorm_d = try b.declVar("dnorm", .f32, false, try b.bin(.mul, try b.bin(.mul, try b.varRef(td_d.var_id), rstd), try b.param(p_inv_sqrt_dim)));
    const ad_d = try b.declVar("abs_d", .f32, true, try b.varRef(dnorm_d.var_id));
    const if_neg_d = try b.ifStmt(try b.bin(.lt, try b.varRef(dnorm_d.var_id), try b.constF32(0.0)), &.{try b.assign(ad_d.var_id, try b.neg(try b.varRef(dnorm_d.var_id)))}, &.{});
    const clamped_d = try b.declVar("clamped", .f32, true, try b.varRef(ad_d.var_id));
    const if_cl = try b.ifStmt(try b.bin(.lt, try b.varRef(clamped_d.var_id), try b.param(p_clamp)), &.{try b.assign(clamped_d.var_id, try b.param(p_clamp))}, &.{});
    const mag_d = try b.declVar("mag", .f32, true, try b.constF32(0.0));
    const if_mp = try b.ifStmt(try b.bin(.gt, try b.varRef(clamped_d.var_id), try b.constF32(0.0)), &.{try b.assign(mag_d.var_id, try b.bin(.mul, try b.varRef(clamped_d.var_id), try b.rsqrt(try b.varRef(clamped_d.var_id))))}, &.{});
    const ssq_d = try b.declVar("ssq", .f32, true, try b.varRef(mag_d.var_id));
    const if_sn = try b.ifStmt(try b.bin(.lt, try b.varRef(dnorm_d.var_id), try b.constF32(0.0)), &.{try b.assign(ssq_d.var_id, try b.neg(try b.varRef(mag_d.var_id)))}, &.{});
    const gate_d = try b.declVar("gate", .f32, false, try b.sigmoid(try b.varRef(ssq_d.var_id)));

    const it2 = try b.addLoopIterVar("d2", .u32);
    const ri = try b.bin(.add, try b.varRef(res_base_d.var_id), try b.varRef(it2));
    const rv = try b.loadGlobal(p_res, ri, .cached);
    const vv = try b.loadGlobal(p_kv, try b.bin(.add, try b.varRef(val_base_d.var_id), try b.varRef(it2)), .nontemporal);
    const st_r = try b.storeGlobal(p_res, ri, try b.fma(try b.varRef(gate_d.var_id), vv, rv), .cached);
    const loop2 = try b.loop(it2, try b.varRef(tid_d.var_id), try b.param(p_hidden), try b.constU32(block_threads), &.{st_r});

    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(m_d.var_id), try b.param(p_m_tokens)),
        try b.bin(.logical_and, try b.bin(.lt, try b.varRef(c_d.var_id), try b.param(p_hc)), try b.bin(.gt, try b.param(p_hidden), try b.constU32(0))),
    );
    const guard = try b.ifStmt(
        valid,
        &.{
            kv_stride_d.stmt_id,
            res_base_d.stmt_id,
            key_base_d.stmt_id,
            val_base_d.stmt_id,
            qkw_base_d.stmt_id,
            hsq_d.stmt_id,
            ksq_d.stmt_id,
            dot_d.stmt_id,
            loop1,
            wh_d.stmt_id,
            wk_d.stmt_id,
            wd_d.stmt_id,
            if_l0,
            bar0,
            ph_d.stmt_id,
            pk_d.stmt_id,
            pd_d.stmt_id,
            if_vw,
            th_d.stmt_id,
            tk_d.stmt_id,
            td_d.stmt_id,
            dnorm_d.stmt_id,
            ad_d.stmt_id,
            if_neg_d,
            clamped_d.stmt_id,
            if_cl,
            mag_d.stmt_id,
            if_mp,
            ssq_d.stmt_id,
            if_sn,
            gate_d.stmt_id,
            loop2,
        },
        &.{},
    );

    return try b.finish(&.{ m_d.stmt_id, c_d.stmt_id, tid_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

/// Mistral-5 DSA sparse indexer score row (ReLU-activated Q/K dot score):
///   score[q, k] = max(0, scale * dot(q_idx[q, :], k_idx[k, :]))
/// Grid: (n_q, n_k, 1), Block: (256, 1, 1).
pub fn buildMistral5DsaIndexScoreF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "mistral5_dsa_index_score_f16", block_threads);
    errdefer b.deinit();

    const p_q = try b.addParam("q_idx", .ptr_const, .f16);
    const p_k = try b.addParam("k_idx", .ptr_const, .f16);
    const p_out = try b.addParam("scores", .ptr_mut, .f32);
    const p_n_q = try b.addParam("n_q", .scalar, .u32);
    const p_n_k = try b.addParam("n_k", .scalar, .u32);
    const p_dim = try b.addParam("index_dim", .scalar, .u32);
    const p_scale = try b.addParam("scale", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);

    const q_d = try b.declVar("q_row", .u32, false, try b.blockId(.x));
    const k_d = try b.declVar("k_row", .u32, false, try b.blockId(.y));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());

    const qb_d = try b.declVar("qb", .u32, false, try b.bin(.mul, try b.varRef(q_d.var_id), try b.param(p_dim)));
    const kb_d = try b.declVar("kb", .u32, false, try b.bin(.mul, try b.varRef(k_d.var_id), try b.param(p_dim)));
    const acc_d = try b.declVar("acc", .f32, true, try b.constF32(0.0));

    const it = try b.addLoopIterVar("i", .u32);
    const qv = try b.loadGlobal(p_q, try b.bin(.add, try b.varRef(qb_d.var_id), try b.varRef(it)), .cached);
    const kv = try b.loadGlobal(p_k, try b.bin(.add, try b.varRef(kb_d.var_id), try b.varRef(it)), .nontemporal);
    const acc_upd = try b.assign(acc_d.var_id, try b.fma(qv, kv, try b.varRef(acc_d.var_id)));
    const loop_i = try b.loop(it, try b.varRef(tid_d.var_id), try b.param(p_dim), try b.constU32(block_threads), &.{acc_upd});

    const wd_d = try b.declVar("wd", .f32, false, try b.waveSum(try b.varRef(acc_d.var_id)));
    const st_w = try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wd_d.var_id));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{st_w}, &.{});
    const bar0 = try b.barrier();
    const pd_d = try b.declVar("pd", .f32, true, try b.constF32(0.0));
    const ld_p = try b.assign(pd_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{ld_p}, &.{});
    const sc_d = try b.declVar("sc", .f32, true, try b.bin(.mul, try b.waveSum(try b.varRef(pd_d.var_id)), try b.param(p_scale)));
    const if_relu = try b.ifStmt(try b.bin(.lt, try b.varRef(sc_d.var_id), try b.constF32(0.0)), &.{try b.assign(sc_d.var_id, try b.constF32(0.0))}, &.{});

    const out_off = try b.bin(.add, try b.bin(.mul, try b.varRef(q_d.var_id), try b.param(p_n_k)), try b.varRef(k_d.var_id));
    const if_t0 = try b.ifStmt(try b.bin(.eq, try b.varRef(tid_d.var_id), try b.constU32(0)), &.{try b.storeGlobal(p_out, out_off, try b.varRef(sc_d.var_id), .nontemporal)}, &.{});

    const guard = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.lt, try b.varRef(q_d.var_id), try b.param(p_n_q)), try b.bin(.lt, try b.varRef(k_d.var_id), try b.param(p_n_k))),
        &.{ qb_d.stmt_id, kb_d.stmt_id, acc_d.stmt_id, loop_i, wd_d.stmt_id, if_l0, bar0, pd_d.stmt_id, if_vw, sc_d.stmt_id, if_relu, if_t0 },
        &.{},
    );

    return try b.finish(&.{ q_d.stmt_id, k_d.stmt_id, tid_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

/// Mistral-5 GDP gated RMSNorm (`norm_before_gate = False`, head_dim = 64, 2 elems/lane):
///   yg = y_raw * silu(z); out = rms_norm(yg) * norm_w
/// Matches `hix2_mistral5_gdp_norm_gate_f16` (`mistral5_ops.hip:934-958`).
/// Grid: (max(ceil(m_tokens / 4), 1), num_heads, 1), Block: (128, 1, 1).
pub fn buildMistral5GdpRmsnormGatedF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 128;

    var b = ast.Builder.init(allocator, "mistral5_gdp_rmsnorm_gated_f16", block_threads);
    errdefer b.deinit();

    const p_y = try b.addParam("y_raw", .ptr_const, .f32);
    const p_z = try b.addParam("z", .ptr_const, .f16);
    const p_nw = try b.addParam("norm_w", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_num_heads = try b.addParam("num_heads", .scalar, .u32);
    const p_eps = try b.addParam("norm_eps", .scalar, .f32);

    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const t_d = try b.declVar("t", .u32, false, try b.bin(.add, try b.bin(.shl, try b.blockId(.x), try b.constU32(2)), try b.varRef(wave_d.var_id)));
    const hv_d = try b.declVar("hv", .u32, false, try b.blockId(.y));

    const row_off_d = try b.declVar("row_off", .u32, false, try b.bin(.shl, try b.bin(.add, try b.bin(.mul, try b.varRef(t_d.var_id), try b.param(p_num_heads)), try b.varRef(hv_d.var_id)), try b.constU32(6)));
    const w_base_d = try b.declVar("w_base", .u32, false, try b.bin(.shl, try b.varRef(hv_d.var_id), try b.constU32(6)));
    const e0_d = try b.declVar("e0", .u32, false, try b.bin(.shl, try b.varRef(lane_d.var_id), try b.constU32(1)));
    const e1_d = try b.declVar("e1", .u32, false, try b.bin(.add, try b.varRef(e0_d.var_id), try b.constU32(1)));

    const r0 = try b.bin(.add, try b.varRef(row_off_d.var_id), try b.varRef(e0_d.var_id));
    const r1 = try b.bin(.add, try b.varRef(row_off_d.var_id), try b.varRef(e1_d.var_id));
    const yg0_d = try b.declVar("yg0", .f32, true, try b.constF32(0.0));
    const yg1_d = try b.declVar("yg1", .f32, true, try b.constF32(0.0));
    const if_ld = try b.ifStmt(
        try b.bin(.lt, try b.varRef(t_d.var_id), try b.param(p_m_tokens)),
        &.{
            try b.assign(yg0_d.var_id, try b.bin(.mul, try b.loadGlobal(p_y, r0, .cached), try b.silu(try b.loadGlobal(p_z, r0, .cached)))),
            try b.assign(yg1_d.var_id, try b.bin(.mul, try b.loadGlobal(p_y, r1, .cached), try b.silu(try b.loadGlobal(p_z, r1, .cached)))),
        },
        &.{},
    );

    const sq_d = try b.declVar(
        "sq",
        .f32,
        false,
        try b.waveSum(try b.fma(try b.varRef(yg1_d.var_id), try b.varRef(yg1_d.var_id), try b.bin(.mul, try b.varRef(yg0_d.var_id), try b.varRef(yg0_d.var_id)))),
    );
    const inv_rms_d = try b.declVar("inv_rms", .f32, false, try b.rsqrt(try b.fma(try b.varRef(sq_d.var_id), try b.constF32(1.0 / 64.0), try b.param(p_eps))));

    const n0 = try b.loadGlobal(p_nw, try b.bin(.add, try b.varRef(w_base_d.var_id), try b.varRef(e0_d.var_id)), .cached);
    const n1 = try b.loadGlobal(p_nw, try b.bin(.add, try b.varRef(w_base_d.var_id), try b.varRef(e1_d.var_id)), .cached);
    const if_st = try b.ifStmt(
        try b.bin(.lt, try b.varRef(t_d.var_id), try b.param(p_m_tokens)),
        &.{
            try b.storeGlobal(p_out, r0, try b.bin(.mul, try b.bin(.mul, try b.varRef(yg0_d.var_id), try b.varRef(inv_rms_d.var_id)), n0), .nontemporal),
            try b.storeGlobal(p_out, r1, try b.bin(.mul, try b.bin(.mul, try b.varRef(yg1_d.var_id), try b.varRef(inv_rms_d.var_id)), n1), .nontemporal),
        },
        &.{},
    );

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(hv_d.var_id), try b.param(p_num_heads)),
        &.{ row_off_d.stmt_id, w_base_d.stmt_id, e0_d.stmt_id, e1_d.stmt_id, yg0_d.stmt_id, yg1_d.stmt_id, if_ld, sq_d.stmt_id, inv_rms_d.stmt_id, if_st },
        &.{},
    );

    return try b.finish(&.{ wave_d.stmt_id, lane_d.stmt_id, t_d.stmt_id, hv_d.stmt_id, guard });
}

/// Mistral-5 Shortcut MoE clamped ReLU^2 activation (matches `hix2_mistral5_clamped_relu2_f16`):
///   if v <= 0 -> 0; else z = (clamp_scale > 0) ? clamp_scale * tanh(v / clamp_scale) : v; out = z * z
/// Grid: (max(ceil(n_elems / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildMistral5ClampedRelu2F16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "mistral5_clamped_relu2_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_n = try b.addParam("n_elems", .scalar, .u32);
    const p_clamp = try b.addParam("clamp_scale", .scalar, .f32);

    const idx_d = try b.declVar(
        "idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const v_d = try b.declVar("v", .f32, true, try b.loadGlobal(p_x, try b.varRef(idx_d.var_id), .nontemporal));
    const z_d = try b.declVar("z", .f32, true, try b.varRef(v_d.var_id));
    const apply_clamp = try b.assign(z_d.var_id, try b.bin(.mul, try b.param(p_clamp), try b.tanh(try b.bin(.div, try b.varRef(v_d.var_id), try b.param(p_clamp)))));
    const if_cl = try b.ifStmt(try b.bin(.gt, try b.param(p_clamp), try b.constF32(0.0)), &.{apply_clamp}, &.{});
    const set_sq = try b.assign(v_d.var_id, try b.bin(.mul, try b.varRef(z_d.var_id), try b.varRef(z_d.var_id)));
    const if_pos = try b.ifStmt(
        try b.bin(.le, try b.varRef(v_d.var_id), try b.constF32(0.0)),
        &.{try b.assign(v_d.var_id, try b.constF32(0.0))},
        &.{ z_d.stmt_id, if_cl, set_sq },
    );
    const st_out = try b.storeGlobal(p_out, try b.varRef(idx_d.var_id), try b.varRef(v_d.var_id), .nontemporal);
    const guard = try b.ifStmt(try b.bin(.lt, try b.varRef(idx_d.var_id), try b.param(p_n)), &.{ v_d.stmt_id, if_pos, st_out }, &.{});

    return try b.finish(&.{ idx_d.stmt_id, guard });
}

pub fn buildAllDsv41Mistral5Tier1Blocks(allocator: std.mem.Allocator) ![6]ast.Kernel {
    var k0 = try buildDsv41MhcPreMixF16(allocator);
    errdefer k0.deinit(allocator);
    var k1 = try buildDsv41MlaRopeAbsorbF16(allocator);
    errdefer k1.deinit(allocator);
    var k2 = try buildDsv41EngramGateAddF16(allocator);
    errdefer k2.deinit(allocator);
    var k3 = try buildMistral5DsaIndexScoreF16(allocator);
    errdefer k3.deinit(allocator);
    var k4 = try buildMistral5GdpRmsnormGatedF16(allocator);
    errdefer k4.deinit(allocator);
    var k5 = try buildMistral5ClampedRelu2F16(allocator);
    errdefer k5.deinit(allocator);
    return .{ k0, k1, k2, k3, k4, k5 };
}

// ============================================================================
// Wave K4c — Tier 1 `LFM3`, `Glimmer`, `Inkling-2`, & `Hy4.1` model blocks
// ============================================================================

/// LFM3 gated short-conv1d (kernel_size=3) step (matches `lfm3_block.hip` conv/gate path):
///   y = b_gate * x_t; out[t, c] = c_gate * (w0*h0 + w1*h1 + w2*y); shift (h0, h1)
/// Grid: (max(ceil(channels / 256), 1), 1, 1), Block: (256, 1, 1).
pub fn buildLfm3GatedConvStepF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "lfm3_gated_conv_step_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_b_gate = try b.addParam("b_gate", .ptr_const, .f16);
    const p_c_gate = try b.addParam("c_gate", .ptr_const, .f16);
    const p_cw = try b.addParam("conv_w", .ptr_const, .f16);
    const p_st = try b.addParam("conv_state_io", .ptr_mut, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_m_tokens = try b.addParam("m_tokens", .scalar, .u32);
    const p_channels = try b.addParam("channels", .scalar, .u32);
    const p_update = try b.addParam("update_state", .scalar, .u32);

    const c_d = try b.declVar(
        "c",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );
    const cw_base_d = try b.declVar("cw_base", .u32, false, try b.bin(.mul, try b.varRef(c_d.var_id), try b.constU32(3)));
    const st_base_d = try b.declVar("st_base", .u32, false, try b.bin(.shl, try b.varRef(c_d.var_id), try b.constU32(1)));

    const w0_d = try b.declVar("w0", .f32, false, try b.loadGlobal(p_cw, try b.varRef(cw_base_d.var_id), .cached));
    const w1_d = try b.declVar("w1", .f32, false, try b.loadGlobal(p_cw, try b.bin(.add, try b.varRef(cw_base_d.var_id), try b.constU32(1)), .cached));
    const w2_d = try b.declVar("w2", .f32, false, try b.loadGlobal(p_cw, try b.bin(.add, try b.varRef(cw_base_d.var_id), try b.constU32(2)), .cached));

    const h0_d = try b.declVar("h0", .f32, true, try b.loadGlobal(p_st, try b.varRef(st_base_d.var_id), .cached));
    const h1_d = try b.declVar("h1", .f32, true, try b.loadGlobal(p_st, try b.bin(.add, try b.varRef(st_base_d.var_id), try b.constU32(1)), .cached));

    const it = try b.addLoopIterVar("t", .u32);
    const idx = try b.bin(.add, try b.bin(.mul, try b.varRef(it), try b.param(p_channels)), try b.varRef(c_d.var_id));
    const bx_d = try b.declVar("bx", .f32, false, try b.bin(.mul, try b.loadGlobal(p_b_gate, idx, .cached), try b.loadGlobal(p_x, idx, .cached)));
    const cv = try b.fma(
        try b.varRef(w2_d.var_id),
        try b.varRef(bx_d.var_id),
        try b.fma(try b.varRef(w1_d.var_id), try b.varRef(h1_d.var_id), try b.bin(.mul, try b.varRef(w0_d.var_id), try b.varRef(h0_d.var_id))),
    );
    const out_v = try b.bin(.mul, try b.loadGlobal(p_c_gate, idx, .cached), cv);
    const st_out = try b.storeGlobal(p_out, idx, out_v, .nontemporal);
    const sh0 = try b.assign(h0_d.var_id, try b.varRef(h1_d.var_id));
    const sh1 = try b.assign(h1_d.var_id, try b.varRef(bx_d.var_id));
    const loop_t = try b.loop(it, try b.constU32(0), try b.param(p_m_tokens), try b.constU32(1), &.{ bx_d.stmt_id, st_out, sh0, sh1 });

    const if_upd = try b.ifStmt(
        try b.bin(.ne, try b.param(p_update), try b.constU32(0)),
        &.{
            try b.storeGlobal(p_st, try b.varRef(st_base_d.var_id), try b.varRef(h0_d.var_id), .cached),
            try b.storeGlobal(p_st, try b.bin(.add, try b.varRef(st_base_d.var_id), try b.constU32(1)), try b.varRef(h1_d.var_id), .cached),
        },
        &.{},
    );

    const guard = try b.ifStmt(
        try b.bin(.lt, try b.varRef(c_d.var_id), try b.param(p_channels)),
        &.{ cw_base_d.stmt_id, st_base_d.stmt_id, w0_d.stmt_id, w1_d.stmt_id, w2_d.stmt_id, h0_d.stmt_id, h1_d.stmt_id, loop_t, if_upd },
        &.{},
    );

    return try b.finish(&.{ c_d.stmt_id, guard });
}

/// Muse-Glimmer-1.5 SWA per-head weighted/scaled QK RMSNorm + optional NeoX RoPE
/// (matches `glimmer_ops.hip` QK RMSNorm + `q_scale` + `glimmer_apply_neox_rope_*`).
/// Supports `head_dim <= 256` and even `rotary_dim <= head_dim` (`0` = NoPE).
/// Grid: (num_heads, 1, 1), Block: (256, 1, 1).
pub fn buildGlimmerSwaQkNormF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "glimmer_swa_qk_norm_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_w = try b.addParam("norm_w", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_heads = try b.addParam("num_heads", .scalar, .u32);
    const p_head_dim = try b.addParam("head_dim", .scalar, .u32);
    const p_rotary_dim = try b.addParam("rotary_dim", .scalar, .u32);
    const p_pos = try b.addParam("pos", .scalar, .u32);
    const p_log_theta = try b.addParam("log_theta", .scalar, .f32);
    const p_eps = try b.addParam("eps", .scalar, .f32);
    const p_qk_scale = try b.addParam("qk_scale", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);
    const s_norm = try b.addLds("s_norm", .f32, block_threads);

    const h_d = try b.declVar("h", .u32, false, try b.blockId(.x));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const base_d = try b.declVar("base", .u32, false, try b.bin(.mul, try b.varRef(h_d.var_id), try b.param(p_head_dim)));
    const half_d = try b.declVar("half_rot", .u32, false, try b.bin(.shr, try b.param(p_rotary_dim), try b.constU32(1)));

    const xv_d = try b.declVar("xv", .f32, true, try b.constF32(0.0));
    const if_ldx = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)),
        &.{try b.assign(xv_d.var_id, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), .cached))},
        &.{},
    );

    const wsq_d = try b.declVar("wsq", .f32, false, try b.waveSum(try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(xv_d.var_id))));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wsq_d.var_id))}, &.{});
    const bar0 = try b.barrier();
    const psq_d = try b.declVar("psq", .f32, true, try b.constF32(0.0));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{try b.assign(psq_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)))}, &.{});
    const hsq_d = try b.declVar("hsq", .f32, false, try b.waveSum(try b.varRef(psq_d.var_id)));
    const inv_rms_d = try b.declVar(
        "inv_rms",
        .f32,
        false,
        try b.bin(.mul, try b.rsqrt(try b.fma(try b.varRef(hsq_d.var_id), try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, try b.param(p_head_dim))), try b.param(p_eps))), try b.param(p_qk_scale)),
    );

    const nv_d = try b.declVar("nv", .f32, true, try b.constF32(0.0));
    const if_nv = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)),
        &.{try b.assign(nv_d.var_id, try b.bin(.mul, try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(inv_rms_d.var_id)), try b.loadGlobal(p_w, try b.varRef(tid_d.var_id), .cached)))},
        &.{},
    );
    const st_sn = try b.storeLds(s_norm, try b.varRef(tid_d.var_id), try b.varRef(nv_d.var_id));
    const bar1 = try b.barrier();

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
    const rot_even = try b.bin(.shl, try b.varRef(half_d.var_id), try b.constU32(1));
    const if_tail = try b.ifStmt(
        try b.bin(.logical_and, try b.bin(.ge, try b.varRef(tid_d.var_id), rot_even), try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim))),
        &.{try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), try b.varRef(nv_d.var_id), .nontemporal)},
        &.{},
    );

    const even_rot = try b.bin(.eq, try b.bin(.bit_and, try b.param(p_rotary_dim), try b.constU32(1)), try b.constU32(0));
    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(h_d.var_id), try b.param(p_num_heads)),
        try b.bin(
            .logical_and,
            try b.bin(.gt, try b.param(p_head_dim), try b.constU32(0)),
            try b.bin(
                .logical_and,
                try b.bin(.le, try b.param(p_head_dim), try b.constU32(block_threads)),
                try b.bin(.logical_and, try b.bin(.le, try b.param(p_rotary_dim), try b.param(p_head_dim)), even_rot),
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

/// Inkling-2 per-head RMSNorm + full half-split NeoX RoPE (even `head_dim <= 256`).
/// Grid: (num_rows, 1, 1), Block: (256, 1, 1).
pub fn buildInkling2NormRopeF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "inkling2_norm_rope_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_w = try b.addParam("norm_w", .ptr_const, .f16);
    const p_positions = try b.addParam("positions", .ptr_const, .u32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_rows = try b.addParam("num_rows", .scalar, .u32);
    const p_num_heads = try b.addParam("num_heads", .scalar, .u32);
    const p_head_dim = try b.addParam("head_dim", .scalar, .u32);
    const p_log_theta = try b.addParam("log_theta", .scalar, .f32);
    const p_eps = try b.addParam("eps", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);
    const s_norm = try b.addLds("s_norm", .f32, block_threads);

    const row_d = try b.declVar("row", .u32, false, try b.blockId(.x));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const base_d = try b.declVar("base", .u32, false, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_head_dim)));
    const half_d = try b.declVar("half_d", .u32, false, try b.bin(.shr, try b.param(p_head_dim), try b.constU32(1)));
    const tok_d = try b.declVar("tok", .u32, false, try b.bin(.div, try b.varRef(row_d.var_id), try b.param(p_num_heads)));

    const xv_d = try b.declVar("xv", .f32, true, try b.constF32(0.0));
    const if_ldx = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)),
        &.{try b.assign(xv_d.var_id, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), .cached))},
        &.{},
    );

    const wsq_d = try b.declVar("wsq", .f32, false, try b.waveSum(try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(xv_d.var_id))));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wsq_d.var_id))}, &.{});
    const bar0 = try b.barrier();
    const psq_d = try b.declVar("psq", .f32, true, try b.constF32(0.0));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{try b.assign(psq_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)))}, &.{});
    const hsq_d = try b.declVar("hsq", .f32, false, try b.waveSum(try b.varRef(psq_d.var_id)));
    const inv_rms_d = try b.declVar(
        "inv_rms",
        .f32,
        false,
        try b.rsqrt(try b.fma(try b.varRef(hsq_d.var_id), try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, try b.param(p_head_dim))), try b.param(p_eps))),
    );

    const nv_d = try b.declVar("nv", .f32, true, try b.constF32(0.0));
    const if_nv = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)),
        &.{try b.assign(nv_d.var_id, try b.bin(.mul, try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(inv_rms_d.var_id)), try b.loadGlobal(p_w, try b.varRef(tid_d.var_id), .cached)))},
        &.{},
    );
    const st_sn = try b.storeLds(s_norm, try b.varRef(tid_d.var_id), try b.varRef(nv_d.var_id));
    const bar1 = try b.barrier();

    const pos_d = try b.declVar("pos", .f32, false, try b.cast(.f32, try b.loadGlobal(p_positions, try b.varRef(tok_d.var_id), .cached)));
    const frac = try b.bin(.div, try b.cast(.f32, try b.bin(.shl, try b.varRef(tid_d.var_id), try b.constU32(1))), try b.cast(.f32, try b.param(p_head_dim)));
    const ang_d = try b.declVar("angle", .f32, false, try b.bin(.mul, try b.varRef(pos_d.var_id), try b.exp(try b.neg(try b.bin(.mul, try b.param(p_log_theta), frac)))));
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

    const even_hd = try b.bin(.eq, try b.bin(.bit_and, try b.param(p_head_dim), try b.constU32(1)), try b.constU32(0));
    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_num_rows)),
        try b.bin(
            .logical_and,
            try b.bin(.gt, try b.param(p_num_heads), try b.constU32(0)),
            try b.bin(
                .logical_and,
                try b.bin(.gt, try b.param(p_head_dim), try b.constU32(0)),
                try b.bin(.logical_and, try b.bin(.le, try b.param(p_head_dim), try b.constU32(block_threads)), even_hd),
            ),
        ),
    );
    const guard = try b.ifStmt(
        valid,
        &.{ base_d.stmt_id, half_d.stmt_id, tok_d.stmt_id, xv_d.stmt_id, if_ldx, wsq_d.stmt_id, if_l0, bar0, psq_d.stmt_id, if_vw, hsq_d.stmt_id, inv_rms_d.stmt_id, nv_d.stmt_id, if_nv, st_sn, bar1, pos_d.stmt_id, if_rot },
        &.{},
    );

    return try b.finish(&.{ row_d.stmt_id, tid_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

/// Hy4.1-Flash scaled head RMSNorm + interleaved adjacent-pair trailing RoPE
/// (matches `hix2_hy41_mrope_interleaved_tail64`, `hy41_mla.hip:36-41`).
/// Normalizes `[0..head_dim)` (`<= 256`) and rotates adjacent pairs `(2p, 2p+1)`
/// in the trailing `[head_dim - rope_dim .. head_dim)` slice.
/// Grid: (num_rows, 1, 1), Block: (256, 1, 1).
pub fn buildHy41MlaScaleNormF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "hy41_mla_scale_norm_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_w = try b.addParam("norm_w", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_rows = try b.addParam("num_rows", .scalar, .u32);
    const p_head_dim = try b.addParam("head_dim", .scalar, .u32);
    const p_rope_dim = try b.addParam("rope_dim", .scalar, .u32);
    const p_pos = try b.addParam("pos", .scalar, .u32);
    const p_log_theta = try b.addParam("log_theta", .scalar, .f32);
    const p_eps = try b.addParam("eps", .scalar, .f32);
    const p_scale = try b.addParam("scale", .scalar, .f32);

    const s_red = try b.addLds("s_red", .f32, num_waves);
    const s_norm = try b.addLds("s_norm", .f32, block_threads);

    const row_d = try b.declVar("row", .u32, false, try b.blockId(.x));
    const tid_d = try b.declVar("tid", .u32, false, try b.tid(.x));
    const lane_d = try b.declVar("lane", .u32, false, try b.laneId());
    const wave_d = try b.declVar("wave", .u32, false, try b.waveId());
    const base_d = try b.declVar("base", .u32, false, try b.bin(.mul, try b.varRef(row_d.var_id), try b.param(p_head_dim)));
    const nope_d = try b.declVar("nope_dim", .u32, false, try b.bin(.sub, try b.param(p_head_dim), try b.param(p_rope_dim)));
    const half_r_d = try b.declVar("half_r", .u32, false, try b.bin(.shr, try b.param(p_rope_dim), try b.constU32(1)));

    const xv_d = try b.declVar("xv", .f32, true, try b.constF32(0.0));
    const if_ldx = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)),
        &.{try b.assign(xv_d.var_id, try b.loadGlobal(p_x, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), .cached))},
        &.{},
    );

    const wsq_d = try b.declVar("wsq", .f32, false, try b.waveSum(try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(xv_d.var_id))));
    const if_l0 = try b.ifStmt(try b.bin(.eq, try b.varRef(lane_d.var_id), try b.constU32(0)), &.{try b.storeLds(s_red, try b.varRef(wave_d.var_id), try b.varRef(wsq_d.var_id))}, &.{});
    const bar0 = try b.barrier();
    const psq_d = try b.declVar("psq", .f32, true, try b.constF32(0.0));
    const if_vw = try b.ifStmt(try b.bin(.lt, try b.varRef(lane_d.var_id), try b.constU32(num_waves)), &.{try b.assign(psq_d.var_id, try b.loadLds(s_red, try b.varRef(lane_d.var_id)))}, &.{});
    const hsq_d = try b.declVar("hsq", .f32, false, try b.waveSum(try b.varRef(psq_d.var_id)));
    const inv_rms_d = try b.declVar(
        "inv_rms",
        .f32,
        false,
        try b.bin(.mul, try b.rsqrt(try b.fma(try b.varRef(hsq_d.var_id), try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, try b.param(p_head_dim))), try b.param(p_eps))), try b.param(p_scale)),
    );

    const nv_d = try b.declVar("nv", .f32, true, try b.constF32(0.0));
    const if_nv = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.param(p_head_dim)),
        &.{try b.assign(nv_d.var_id, try b.bin(.mul, try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(inv_rms_d.var_id)), try b.loadGlobal(p_w, try b.varRef(tid_d.var_id), .cached)))},
        &.{},
    );
    const st_sn = try b.storeLds(s_norm, try b.varRef(tid_d.var_id), try b.varRef(nv_d.var_id));
    const bar1 = try b.barrier();

    // NoPE prefix [0..nope_dim).
    const if_nope = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.varRef(nope_d.var_id)),
        &.{try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(tid_d.var_id)), try b.varRef(nv_d.var_id), .nontemporal)},
        &.{},
    );

    // Interleaved adjacent-pair RoPE on trailing [nope_dim..head_dim).
    const p2 = try b.bin(.shl, try b.varRef(tid_d.var_id), try b.constU32(1));
    const frac = try b.bin(.div, try b.cast(.f32, p2), try b.cast(.f32, try b.param(p_rope_dim)));
    const ang_d = try b.declVar("angle", .f32, false, try b.bin(.mul, try b.cast(.f32, try b.param(p_pos)), try b.exp(try b.neg(try b.bin(.mul, try b.param(p_log_theta), frac)))));
    const cs_d = try b.declVar("cs", .f32, false, try b.cos(try b.varRef(ang_d.var_id)));
    const sn_d = try b.declVar("sn", .f32, false, try b.sin(try b.varRef(ang_d.var_id)));
    const idx0_d = try b.declVar("idx0", .u32, false, try b.bin(.add, try b.varRef(nope_d.var_id), p2));
    const idx1_d = try b.declVar("idx1", .u32, false, try b.bin(.add, try b.varRef(idx0_d.var_id), try b.constU32(1)));
    const x0_d = try b.declVar("x0", .f32, false, try b.loadLds(s_norm, try b.varRef(idx0_d.var_id)));
    const x1_d = try b.declVar("x1", .f32, false, try b.loadLds(s_norm, try b.varRef(idx1_d.var_id)));
    const y0 = try b.fma(try b.varRef(x0_d.var_id), try b.varRef(cs_d.var_id), try b.neg(try b.bin(.mul, try b.varRef(x1_d.var_id), try b.varRef(sn_d.var_id))));
    const y1 = try b.fma(try b.varRef(x1_d.var_id), try b.varRef(cs_d.var_id), try b.bin(.mul, try b.varRef(x0_d.var_id), try b.varRef(sn_d.var_id)));
    const if_rot = try b.ifStmt(
        try b.bin(.lt, try b.varRef(tid_d.var_id), try b.varRef(half_r_d.var_id)),
        &.{
            ang_d.stmt_id,
            cs_d.stmt_id,
            sn_d.stmt_id,
            idx0_d.stmt_id,
            idx1_d.stmt_id,
            x0_d.stmt_id,
            x1_d.stmt_id,
            try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(idx0_d.var_id)), y0, .nontemporal),
            try b.storeGlobal(p_out, try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(idx1_d.var_id)), y1, .nontemporal),
        },
        &.{},
    );

    const even_r = try b.bin(.eq, try b.bin(.bit_and, try b.param(p_rope_dim), try b.constU32(1)), try b.constU32(0));
    const valid = try b.bin(
        .logical_and,
        try b.bin(.lt, try b.varRef(row_d.var_id), try b.param(p_num_rows)),
        try b.bin(
            .logical_and,
            try b.bin(.gt, try b.param(p_head_dim), try b.constU32(0)),
            try b.bin(
                .logical_and,
                try b.bin(.le, try b.param(p_head_dim), try b.constU32(block_threads)),
                try b.bin(.logical_and, try b.bin(.le, try b.param(p_rope_dim), try b.param(p_head_dim)), even_r),
            ),
        ),
    );
    const guard = try b.ifStmt(
        valid,
        &.{ base_d.stmt_id, nope_d.stmt_id, half_r_d.stmt_id, xv_d.stmt_id, if_ldx, wsq_d.stmt_id, if_l0, bar0, psq_d.stmt_id, if_vw, hsq_d.stmt_id, inv_rms_d.stmt_id, nv_d.stmt_id, if_nv, st_sn, bar1, if_nope, if_rot },
        &.{},
    );

    return try b.finish(&.{ row_d.stmt_id, tid_d.stmt_id, lane_d.stmt_id, wave_d.stmt_id, guard });
}

pub fn buildAllRemainingTier1Blocks(allocator: std.mem.Allocator) ![4]ast.Kernel {
    var k0 = try buildLfm3GatedConvStepF16(allocator);
    errdefer k0.deinit(allocator);
    var k1 = try buildGlimmerSwaQkNormF16(allocator);
    errdefer k1.deinit(allocator);
    var k2 = try buildInkling2NormRopeF16(allocator);
    errdefer k2.deinit(allocator);
    var k3 = try buildHy41MlaScaleNormF16(allocator);
    errdefer k3.deinit(allocator);
    return .{ k0, k1, k2, k3 };
}
