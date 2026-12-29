//! Shared Wave32 / SIMD32 kernels defined once in the micro-IR:
//!   - `rms_norm_f16`: row-wise RMSNorm (256 threads / 8 waves, 1 CTA per row)
//!   - `silu_mul_f16`: fused SiLU(gate) * up elementwise activation
//!   - `rope_f16`: half-split NeoX/Llama Rotary Positional Embedding
//!   - `gated_residual_inject_f16`: fused `x + gate * inj` (DSpine adjacent causal injection)
//!   - `softcapped_swiglu_f16`: fused softcapped SwiGLU matching `hix2_softcapped_swiglu_f16`

const std = @import("std");
const ast = @import("ast.zig");

/// Row-wise RMSNorm: out[row, i] = (x[row, i] * rsqrt(mean(x^2) + eps)) * w[i].
/// Grid: (num_rows, 1, 1), Block: (256, 1, 1).
pub fn buildRmsNormF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;
    const num_waves: u32 = block_threads / ast.wave_size;

    var b = ast.Builder.init(allocator, "rms_norm_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_w = try b.addParam("w", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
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

    // Pass 1: accumulate partial sum of squares per thread.
    const iter1 = try b.addLoopIterVar("i1", .u32);
    const idx1 = try b.bin(.add, try b.varRef(row_off_d.var_id), try b.varRef(iter1));
    const v1_d = try b.declVar("v1", .f32, false, try b.loadGlobal(p_x, idx1, .cached));
    const sq_upd = try b.assign(sq_d.var_id, try b.fma(try b.varRef(v1_d.var_id), try b.varRef(v1_d.var_id), try b.varRef(sq_d.var_id)));
    const loop1 = try b.loop(iter1, tid_x, hidden_e, try b.constU32(block_threads), &.{ v1_d.stmt_id, sq_upd });

    // Intra-wave reduction followed by LDS exchange across the 8 waves.
    const wave_sq_d = try b.declVar("wave_sq", .f32, false, try b.waveSum(try b.varRef(sq_d.var_id)));
    const store_wave = try b.storeLds(s_red, wave, try b.varRef(wave_sq_d.var_id));
    const if_lane0 = try b.ifStmt(try b.bin(.eq, lane, try b.constU32(0)), &.{store_wave}, &.{});
    const bar = try b.barrier();

    // Full-wave uniform cross-wave reduction (all 32 lanes active in waveSum).
    const partial_d = try b.declVar("wave_partial", .f32, true, try b.constF32(0.0));
    const load_wave = try b.assign(partial_d.var_id, try b.loadLds(s_red, lane));
    const if_valid_wave = try b.ifStmt(try b.bin(.lt, lane, try b.constU32(num_waves)), &.{load_wave}, &.{});
    const row_sq_d = try b.declVar("row_sq", .f32, false, try b.waveSum(try b.varRef(partial_d.var_id)));

    const inv_hidden = try b.bin(.div, try b.constF32(1.0), try b.cast(.f32, hidden_e));
    const inv_rms_d = try b.declVar("inv_rms", .f32, false, try b.rsqrt(try b.fma(try b.varRef(row_sq_d.var_id), inv_hidden, eps_e)));

    // Pass 2: normalize and scale by weight.
    const iter2 = try b.addLoopIterVar("i2", .u32);
    const idx2 = try b.bin(.add, try b.varRef(row_off_d.var_id), try b.varRef(iter2));
    const xv_d = try b.declVar("xv", .f32, false, try b.loadGlobal(p_x, idx2, .cached));
    const wv_d = try b.declVar("wv", .f32, false, try b.loadGlobal(p_w, try b.varRef(iter2), .cached));
    const norm_v = try b.bin(.mul, try b.bin(.mul, try b.varRef(xv_d.var_id), try b.varRef(inv_rms_d.var_id)), try b.varRef(wv_d.var_id));
    const store_out = try b.storeGlobal(p_out, idx2, norm_v, .cached);
    const loop2 = try b.loop(iter2, tid_x, hidden_e, try b.constU32(block_threads), &.{ xv_d.stmt_id, wv_d.stmt_id, store_out });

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

/// Fused SiLU(gate[i]) * up[i] -> out[i].
/// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
pub fn buildSiluMulF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "silu_mul_f16", block_threads);
    errdefer b.deinit();

    const p_gate = try b.addParam("gate", .ptr_const, .f16);
    const p_up = try b.addParam("up", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_n = try b.addParam("n", .scalar, .u32);

    const gid_e = try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x));
    const idx_d = try b.declVar("idx", .u32, false, gid_e);
    const idx_r = try b.varRef(idx_d.var_id);

    const g_d = try b.declVar("g", .f32, false, try b.loadGlobal(p_gate, idx_r, .nontemporal));
    const u_d = try b.declVar("u", .f32, false, try b.loadGlobal(p_up, idx_r, .cached));
    const res = try b.bin(.mul, try b.silu(try b.varRef(g_d.var_id)), try b.varRef(u_d.var_id));
    const st_out = try b.storeGlobal(p_out, idx_r, res, .nontemporal);
    const guard = try b.ifStmt(try b.bin(.lt, idx_r, try b.param(p_n)), &.{ g_d.stmt_id, u_d.stmt_id, st_out }, &.{});

    return try b.finish(&.{ idx_d.stmt_id, guard });
}

/// Half-split (NeoX/Llama) Rotary Positional Embedding.
/// Layout: x, out are [num_tokens, num_heads, head_dim] row-major FP16.
/// `log_theta` = ln(rope_theta), e.g. ln(10000.0) or ln(500000.0).
/// Grid: (ceil(num_tokens * num_heads * (head_dim / 2) / 256), 1, 1), Block: (256, 1, 1).
pub fn buildRopeF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "rope_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_pos = try b.addParam("positions", .ptr_const, .u32);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_num_tokens = try b.addParam("num_tokens", .scalar, .u32);
    const p_num_heads = try b.addParam("num_heads", .scalar, .u32);
    const p_head_dim = try b.addParam("head_dim", .scalar, .u32);
    const p_log_theta = try b.addParam("log_theta", .scalar, .f32);

    const half_dim_d = try b.declVar("half_dim", .u32, false, try b.bin(.shr, try b.param(p_head_dim), try b.constU32(1)));
    const total_pairs_d = try b.declVar(
        "total_pairs",
        .u32,
        false,
        try b.bin(.mul, try b.bin(.mul, try b.param(p_num_tokens), try b.param(p_num_heads)), try b.varRef(half_dim_d.var_id)),
    );
    const pair_idx_d = try b.declVar(
        "pair_idx",
        .u32,
        false,
        try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x)),
    );

    const half_r = try b.varRef(half_dim_d.var_id);
    const pair_r = try b.varRef(pair_idx_d.var_id);

    const d_d = try b.declVar("d", .u32, false, try b.bin(.mod, pair_r, half_r));
    const th_d = try b.declVar("th", .u32, false, try b.bin(.div, pair_r, half_r));
    const tok_d = try b.declVar("tok", .u32, false, try b.bin(.div, try b.varRef(th_d.var_id), try b.param(p_num_heads)));
    const pos_d = try b.declVar("pos", .f32, false, try b.cast(.f32, try b.loadGlobal(p_pos, try b.varRef(tok_d.var_id), .cached)));

    const two_d_f = try b.cast(.f32, try b.bin(.shl, try b.varRef(d_d.var_id), try b.constU32(1)));
    const frac = try b.bin(.div, two_d_f, try b.cast(.f32, try b.param(p_head_dim)));
    const inv_freq_d = try b.declVar("inv_freq", .f32, false, try b.exp(try b.neg(try b.bin(.mul, try b.param(p_log_theta), frac))));
    const angle_d = try b.declVar("angle", .f32, false, try b.bin(.mul, try b.varRef(pos_d.var_id), try b.varRef(inv_freq_d.var_id)));
    const c_d = try b.declVar("c", .f32, false, try b.cos(try b.varRef(angle_d.var_id)));
    const s_d = try b.declVar("s", .f32, false, try b.sin(try b.varRef(angle_d.var_id)));

    const base_d = try b.declVar("base", .u32, false, try b.bin(.mul, try b.varRef(th_d.var_id), try b.param(p_head_dim)));
    const off0 = try b.bin(.add, try b.varRef(base_d.var_id), try b.varRef(d_d.var_id));
    const off1 = try b.bin(.add, off0, half_r);
    const x0_d = try b.declVar("x0", .f32, false, try b.loadGlobal(p_x, off0, .cached));
    const x1_d = try b.declVar("x1", .f32, false, try b.loadGlobal(p_x, off1, .cached));

    const y0 = try b.fma(try b.varRef(x0_d.var_id), try b.varRef(c_d.var_id), try b.neg(try b.bin(.mul, try b.varRef(x1_d.var_id), try b.varRef(s_d.var_id))));
    const y1 = try b.fma(try b.varRef(x0_d.var_id), try b.varRef(s_d.var_id), try b.bin(.mul, try b.varRef(x1_d.var_id), try b.varRef(c_d.var_id)));

    const st0 = try b.storeGlobal(p_out, off0, y0, .cached);
    const st1 = try b.storeGlobal(p_out, off1, y1, .cached);

    const guard = try b.ifStmt(
        try b.bin(.lt, pair_r, try b.varRef(total_pairs_d.var_id)),
        &.{
            d_d.stmt_id,
            th_d.stmt_id,
            tok_d.stmt_id,
            pos_d.stmt_id,
            inv_freq_d.stmt_id,
            angle_d.stmt_id,
            c_d.stmt_id,
            s_d.stmt_id,
            base_d.stmt_id,
            x0_d.stmt_id,
            x1_d.stmt_id,
            st0,
            st1,
        },
        &.{},
    );

    return try b.finish(&.{
        half_dim_d.stmt_id,
        total_pairs_d.stmt_id,
        pair_idx_d.stmt_id,
        guard,
    });
}

/// Fused gated residual injection: out[i] = fma(gate[i], inj[i], x[i]).
/// Maps directly to DSpine adjacent causal injection and gated residual adapters.
/// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
pub fn buildGatedResidualInjectF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "gated_residual_inject_f16", block_threads);
    errdefer b.deinit();

    const p_x = try b.addParam("x", .ptr_const, .f16);
    const p_inj = try b.addParam("inj", .ptr_const, .f16);
    const p_gate = try b.addParam("gate", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_n = try b.addParam("n", .scalar, .u32);

    const gid_e = try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x));
    const idx_d = try b.declVar("idx", .u32, false, gid_e);
    const idx_r = try b.varRef(idx_d.var_id);

    const x_d = try b.declVar("xv", .f32, false, try b.loadGlobal(p_x, idx_r, .cached));
    const inj_d = try b.declVar("iv", .f32, false, try b.loadGlobal(p_inj, idx_r, .nontemporal));
    const g_d = try b.declVar("gv", .f32, false, try b.loadGlobal(p_gate, idx_r, .cached));
    const y = try b.fma(try b.varRef(g_d.var_id), try b.varRef(inj_d.var_id), try b.varRef(x_d.var_id));
    const st_out = try b.storeGlobal(p_out, idx_r, y, .nontemporal);
    const guard = try b.ifStmt(
        try b.bin(.lt, idx_r, try b.param(p_n)),
        &.{ x_d.stmt_id, inj_d.stmt_id, g_d.stmt_id, st_out },
        &.{},
    );

    return try b.finish(&.{ idx_d.stmt_id, guard });
}

/// Fused softcapped SwiGLU matching `hix2_softcapped_swiglu_f16`:
///   g_eff = (gate_cap > 0) ? tanh(g / gate_cap) * gate_cap : g
///   u_eff = (up_cap > 0)   ? tanh(u / up_cap) * up_cap     : u
///   out[i] = g_eff * sigmoid(g) * u_eff
/// Shared across Inkling-2, DFlash/DSpine, and Qwen4 softcapped FFN/MoE paths.
/// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
pub fn buildSoftcappedSwigluF16(allocator: std.mem.Allocator) !ast.Kernel {
    const block_threads: u32 = 256;

    var b = ast.Builder.init(allocator, "softcapped_swiglu_f16", block_threads);
    errdefer b.deinit();

    const p_gate = try b.addParam("gate", .ptr_const, .f16);
    const p_up = try b.addParam("up", .ptr_const, .f16);
    const p_out = try b.addParam("out", .ptr_mut, .f16);
    const p_n = try b.addParam("n", .scalar, .u32);
    const p_gate_cap = try b.addParam("gate_cap", .scalar, .f32);
    const p_up_cap = try b.addParam("up_cap", .scalar, .f32);

    const gid_e = try b.bin(.add, try b.bin(.mul, try b.blockId(.x), try b.constU32(block_threads)), try b.tid(.x));
    const idx_d = try b.declVar("idx", .u32, false, gid_e);
    const idx_r = try b.varRef(idx_d.var_id);

    const g_d = try b.declVar("g", .f32, false, try b.loadGlobal(p_gate, idx_r, .nontemporal));
    const u_d = try b.declVar("u", .f32, false, try b.loadGlobal(p_up, idx_r, .cached));

    const g_eff_d = try b.declVar("g_eff", .f32, true, try b.varRef(g_d.var_id));
    const g_cap_r = try b.param(p_gate_cap);
    const g_sc = try b.assign(
        g_eff_d.var_id,
        try b.bin(.mul, try b.tanh(try b.bin(.div, try b.varRef(g_d.var_id), g_cap_r)), g_cap_r),
    );
    const if_g_cap = try b.ifStmt(try b.bin(.gt, g_cap_r, try b.constF32(0.0)), &.{g_sc}, &.{});

    const u_eff_d = try b.declVar("u_eff", .f32, true, try b.varRef(u_d.var_id));
    const u_cap_r = try b.param(p_up_cap);
    const u_sc = try b.assign(
        u_eff_d.var_id,
        try b.bin(.mul, try b.tanh(try b.bin(.div, try b.varRef(u_d.var_id), u_cap_r)), u_cap_r),
    );
    const if_u_cap = try b.ifStmt(try b.bin(.gt, u_cap_r, try b.constF32(0.0)), &.{u_sc}, &.{});

    const sig_d = try b.declVar("sig", .f32, false, try b.sigmoid(try b.varRef(g_d.var_id)));
    const y = try b.bin(
        .mul,
        try b.bin(.mul, try b.varRef(g_eff_d.var_id), try b.varRef(sig_d.var_id)),
        try b.varRef(u_eff_d.var_id),
    );
    const st_out = try b.storeGlobal(p_out, idx_r, y, .nontemporal);

    const guard = try b.ifStmt(
        try b.bin(.lt, idx_r, try b.param(p_n)),
        &.{ g_d.stmt_id, u_d.stmt_id, g_eff_d.stmt_id, if_g_cap, u_eff_d.stmt_id, if_u_cap, sig_d.stmt_id, st_out },
        &.{},
    );

    return try b.finish(&.{ idx_d.stmt_id, guard });
}

pub fn buildAllSharedOps(allocator: std.mem.Allocator) ![5]ast.Kernel {
    var k0 = try buildRmsNormF16(allocator);
    errdefer k0.deinit(allocator);
    var k1 = try buildSiluMulF16(allocator);
    errdefer k1.deinit(allocator);
    var k2 = try buildRopeF16(allocator);
    errdefer k2.deinit(allocator);
    var k3 = try buildGatedResidualInjectF16(allocator);
    errdefer k3.deinit(allocator);
    var k4 = try buildSoftcappedSwigluF16(allocator);
    errdefer k4.deinit(allocator);
    return .{ k0, k1, k2, k3, k4 };
}
