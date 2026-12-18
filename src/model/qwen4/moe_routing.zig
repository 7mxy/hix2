//! Qwen4 MoE router flag packing and host reference implementation for
//! test-time MoE Top-k Scaling + Token-Alpha Norm Rescaling
//! (Ebing & Glavas, "Watch Your Norms: On Test-Time Expert Reduction in
//! Multilingual MoEs", EMNLP 2026, Eq. 4, arXiv:2612.13386).
const std = @import("std");
const abi = @import("abi");

pub const MoeTokenAlphaMode = enum {
    auto,
    on,
    off,
};

pub fn resolveAlphaTrainedTopk(mode: MoeTokenAlphaMode, active_topk: u32, k_trained: u32) ?u32 {
    const active = switch (mode) {
        .auto => active_topk != k_trained,
        .on => true,
        .off => false,
    };
    if (!active or active_topk == k_trained) return null;
    return k_trained;
}

/// Packs `norm_topk_prob` (bit 0) and optional `k_trained` for token-alpha
/// norm rescaling (bits 8..23) into the `norm_topk_prob` ABI u32 field.
/// Returns `0` or `1` identically to baseline when `alpha_trained_topk == null`.
pub fn packRouterNormFlags(norm_topk_prob: bool, alpha_trained_topk: ?u32) u32 {
    var flags: u32 = if (norm_topk_prob) abi.HIX2_QWEN4_ROUTER_NORM_BIT else 0;
    if (alpha_trained_topk) |k| {
        flags |= (k << abi.HIX2_QWEN4_ROUTER_ALPHA_K_SHIFT) & abi.HIX2_QWEN4_ROUTER_ALPHA_K_MASK;
    }
    return flags;
}

pub fn unpackRouterNormBit(norm_flags: u32) bool {
    return (norm_flags & abi.HIX2_QWEN4_ROUTER_NORM_BIT) != 0;
}

pub fn unpackRouterAlphaTrainedTopk(norm_flags: u32) u32 {
    return (norm_flags & abi.HIX2_QWEN4_ROUTER_ALPHA_K_MASK) >> abi.HIX2_QWEN4_ROUTER_ALPHA_K_SHIFT;
}

/// Host reference matching `hix2_qwen4_router_select_reg_w32` and
/// `hix2_qwen4_router_select_wave0_ptrs` for a single token's router logits.
pub fn evalQwen4RouterRef(
    allocator: std.mem.Allocator,
    logits: []const f32,
    top_k: u32,
    norm_flags: u32,
    out_ids: []u32,
    out_wts: []f32,
) !void {
    const ne: u32 = @intCast(logits.len);
    std.debug.assert(ne > 0);
    std.debug.assert(top_k > 0 and top_k <= ne);
    std.debug.assert(out_ids.len >= top_k and out_wts.len >= top_k);

    const probs = try allocator.alloc(f32, ne);
    defer allocator.free(probs);
    const used = try allocator.alloc(bool, ne);
    defer allocator.free(used);
    @memset(used, false);

    var max_v: f32 = -1.0e30;
    for (logits) |v| max_v = @max(max_v, v);

    var sum_exp: f32 = 0.0;
    for (logits, 0..) |v, i| {
        const ex = @exp(v - max_v);
        probs[i] = ex;
        sum_exp += ex;
    }
    const inv_exp: f32 = if (sum_exp > 0.0) (1.0 / sum_exp) else 0.0;
    for (probs) |*p| p.* *= inv_exp;

    const norm_topk = unpackRouterNormBit(norm_flags);
    const alpha_k_raw = unpackRouterAlphaTrainedTopk(norm_flags);
    const alpha_k: u32 = @min(alpha_k_raw, ne);
    const sel_k: u32 = @max(alpha_k, top_k);

    var sum_r: f32 = 0.0;
    var sum_k: f32 = 0.0;
    var k: u32 = 0;
    while (k < sel_k) : (k += 1) {
        var bv: f32 = -1.0e30;
        var be: u32 = std.math.maxInt(u32);
        for (probs, 0..) |p, e_idx| {
            const e: u32 = @intCast(e_idx);
            if (!used[e_idx] and (p > bv or (p == bv and e < be))) {
                bv = p;
                be = e;
            }
        }
        used[be] = true;
        if (k < top_k) {
            out_ids[k] = be;
            out_wts[k] = bv;
            sum_r += bv;
        }
        if (k < alpha_k) {
            sum_k += bv;
        }
    }

    if (norm_topk) {
        const denom: f32 = if (alpha_k > 0) sum_k else sum_r;
        const inv: f32 = if (denom > 0.0) (1.0 / denom) else 0.0;
        for (out_wts[0..top_k]) |*w| w.* *= inv;
    } else if (alpha_k > 0) {
        const alpha: f32 = if (sum_k > 0.0) (sum_r / sum_k) else 1.0;
        for (out_wts[0..top_k]) |*w| w.* *= alpha;
    }
}

/// Host reference for Qwen4 MoE combine (routed experts + gated shared expert).
pub fn evalQwen4MoeCombineRef(
    x: []const f32,
    shared_gate_w: []const f32,
    shared_out: []const f32,
    routed_outs: []const []const f32,
    router_wts: []const f32,
    out: []f32,
) void {
    std.debug.assert(x.len == shared_gate_w.len);
    std.debug.assert(x.len == shared_out.len);
    std.debug.assert(x.len == out.len);
    std.debug.assert(routed_outs.len == router_wts.len);

    var sg_dot: f32 = 0.0;
    for (x, shared_gate_w) |xv, wv| sg_dot += xv * wv;
    const sg: f32 = 1.0 / (1.0 + @exp(-sg_dot));

    for (out, 0..) |*o, h| {
        var acc: f32 = sg * shared_out[h];
        for (routed_outs, router_wts) |ro, w| {
            acc += w * ro[h];
        }
        o.* = acc;
    }
}

fn computeFullSoftmaxProbs(allocator: std.mem.Allocator, logits: []const f32) ![]f32 {
    const probs = try allocator.alloc(f32, logits.len);
    var max_v: f64 = -1.0e300;
    for (logits) |v| max_v = @max(max_v, @as(f64, v));
    var sum_exp: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const ex = @exp(@as(f64, v) - max_v);
        probs[i] = @floatCast(ex);
        sum_exp += ex;
    }
    for (probs) |*p| p.* = @floatCast(@as(f64, p.*) / sum_exp);
    return probs;
}

test "packRouterNormFlags preserves 0/1 baseline and packs alpha_k cleanly" {
    try std.testing.expectEqual(@as(u32, 0), packRouterNormFlags(false, null));
    try std.testing.expectEqual(@as(u32, 1), packRouterNormFlags(true, null));
    const packed_8 = packRouterNormFlags(true, 8);
    try std.testing.expect(unpackRouterNormBit(packed_8));
    try std.testing.expectEqual(@as(u32, 8), unpackRouterAlphaTrainedTopk(packed_8));
    const packed_10_off = packRouterNormFlags(false, 10);
    try std.testing.expect(!unpackRouterNormBit(packed_10_off));
    try std.testing.expectEqual(@as(u32, 10), unpackRouterAlphaTrainedTopk(packed_10_off));
}

test "token-alpha mathematical identity w_i * alpha == p_i / sum(top-k_trained p) across r < k, r == k, r > k" {
    const alloc = std.testing.allocator;
    const ne: usize = 256;
    var logits: [ne]f32 = undefined;
    for (0..ne) |i| {
        const f: f32 = @floatFromInt(i);
        logits[i] = @sin(f * 0.37) * 2.4 + @cos(f * 0.11) * 1.1;
    }

    const full_probs = try computeFullSoftmaxProbs(alloc, &logits);
    defer alloc.free(full_probs);

    // Sort indices by descending probability to verify exact top-r and top-k_trained sums.
    var sorted_idx: [ne]u32 = undefined;
    for (0..ne) |i| sorted_idx[i] = @intCast(i);
    std.mem.sort(u32, &sorted_idx, full_probs, struct {
        fn lessThan(p: []const f32, a: u32, b: u32) bool {
            if (p[a] != p[b]) return p[a] > p[b];
            return a < b;
        }
    }.lessThan);

    const Case = struct { k_trained: u32, r: u32 };
    const cases = [_]Case{
        .{ .k_trained = 8, .r = 4 }, // reduction 8 -> 4
        .{ .k_trained = 8, .r = 8 }, // baseline 8 -> 8
        .{ .k_trained = 8, .r = 16 }, // expansion 8 -> 16
        .{ .k_trained = 10, .r = 4 }, // reduction 10 -> 4
        .{ .k_trained = 10, .r = 10 }, // baseline 10 -> 10
        .{ .k_trained = 10, .r = 16 }, // expansion 10 -> 16
        .{ .k_trained = 8, .r = 1 }, // extreme reduction 8 -> 1
    };

    for (cases) |tc| {
        var sum_top_k_trained: f64 = 0.0;
        for (0..tc.k_trained) |j| sum_top_k_trained += full_probs[sorted_idx[j]];
        var sum_top_r: f64 = 0.0;
        for (0..tc.r) |j| sum_top_r += full_probs[sorted_idx[j]];
        const expected_alpha: f64 = sum_top_r / sum_top_k_trained;

        const norm_flags_alpha = packRouterNormFlags(true, resolveAlphaTrainedTopk(.auto, tc.r, tc.k_trained));
        const ids = try alloc.alloc(u32, tc.r);
        defer alloc.free(ids);
        const wts_alpha = try alloc.alloc(f32, tc.r);
        defer alloc.free(wts_alpha);
        try evalQwen4RouterRef(alloc, &logits, tc.r, norm_flags_alpha, ids, wts_alpha);

        // Also run with token_alpha = .off (pure top-r renormalization) and check w_i * alpha.
        const norm_flags_off = packRouterNormFlags(true, resolveAlphaTrainedTopk(.off, tc.r, tc.k_trained));
        const ids_off = try alloc.alloc(u32, tc.r);
        defer alloc.free(ids_off);
        const wts_off = try alloc.alloc(f32, tc.r);
        defer alloc.free(wts_off);
        try evalQwen4RouterRef(alloc, &logits, tc.r, norm_flags_off, ids_off, wts_off);

        var sum_wts_alpha: f64 = 0.0;
        var sum_wts_off: f64 = 0.0;
        for (0..tc.r) |i| {
            try std.testing.expectEqual(sorted_idx[i], ids[i]);
            try std.testing.expectEqual(sorted_idx[i], ids_off[i]);

            const p_i: f64 = full_probs[ids[i]];
            const expected_w_scaled: f64 = p_i / sum_top_k_trained;
            const expected_w_renorm_mul_alpha: f64 = @as(f64, wts_off[i]) * expected_alpha;

            try std.testing.expectApproxEqAbs(expected_w_scaled, @as(f64, wts_alpha[i]), 1e-6);
            try std.testing.expectApproxEqAbs(expected_w_renorm_mul_alpha, @as(f64, wts_alpha[i]), 1e-6);

            sum_wts_alpha += wts_alpha[i];
            sum_wts_off += wts_off[i];
        }
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), sum_wts_off, 1e-5);
        try std.testing.expectApproxEqAbs(expected_alpha, sum_wts_alpha, 1e-5);
        if (tc.r < tc.k_trained) {
            try std.testing.expect(sum_wts_alpha < 1.0);
        } else if (tc.r > tc.k_trained) {
            try std.testing.expect(sum_wts_alpha > 1.0);
        } else {
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), sum_wts_alpha, 1e-6);
        }

        // Verify explicit `.on` with norm_topk_prob=false also applies alpha = sum_r / sum_k_trained.
        const flags_unnorm_alpha = packRouterNormFlags(false, tc.k_trained);
        const wts_unnorm = try alloc.alloc(f32, tc.r);
        defer alloc.free(wts_unnorm);
        try evalQwen4RouterRef(alloc, &logits, tc.r, flags_unnorm_alpha, ids, wts_unnorm);
        for (0..tc.r) |i| {
            const expected_unnorm = @as(f64, full_probs[ids[i]]) * expected_alpha;
            try std.testing.expectApproxEqAbs(expected_unnorm, @as(f64, wts_unnorm[i]), 1e-6);
        }
    }
}

test "shared expert contribution is invariant under top-k scaling and token-alpha rescaling" {
    const alloc = std.testing.allocator;
    const H: usize = 8;
    const ne: usize = 32;

    var logits: [ne]f32 = undefined;
    for (0..ne) |i| logits[i] = @sin(@as(f32, @floatFromInt(i)) * 0.5) * 1.8;

    const x = [_]f32{ 0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.6, -0.8 };
    const sh_gate_w = [_]f32{ 0.2, 0.5, -0.1, 0.3, 0.4, -0.6, 0.2, 0.1 };
    const sh_out = [_]f32{ 1.2, -0.8, 0.5, 2.0, -1.5, 0.7, -0.3, 0.9 };

    // Set all routed expert outputs to zero to isolate the shared expert residual/gate contribution.
    var zero_routed_buf: [H]f32 = @splat(0.0);
    var zero_ptrs_16: [16][]const f32 = @splat(&zero_routed_buf);

    var out_base: [H]f32 = undefined;
    {
        var ids_b: [8]u32 = undefined;
        var wts_b: [8]f32 = undefined;
        try evalQwen4RouterRef(alloc, &logits, 8, packRouterNormFlags(true, null), &ids_b, &wts_b);
        evalQwen4MoeCombineRef(&x, &sh_gate_w, &sh_out, zero_ptrs_16[0..8], &wts_b, &out_base);
    }

    for ([_]struct { r: u32, alpha_k: ?u32 }{
        .{ .r = 4, .alpha_k = 8 },
        .{ .r = 4, .alpha_k = null },
        .{ .r = 16, .alpha_k = 8 },
        .{ .r = 16, .alpha_k = null },
    }) |cfg| {
        const ids = try alloc.alloc(u32, cfg.r);
        defer alloc.free(ids);
        const wts = try alloc.alloc(f32, cfg.r);
        defer alloc.free(wts);
        try evalQwen4RouterRef(alloc, &logits, cfg.r, packRouterNormFlags(true, cfg.alpha_k), ids, wts);

        var out_var: [H]f32 = undefined;
        evalQwen4MoeCombineRef(&x, &sh_gate_w, &sh_out, zero_ptrs_16[0..cfg.r], wts, &out_var);
        for (0..H) |h| {
            try std.testing.expectEqual(out_base[h], out_var[h]);
        }
    }
}
