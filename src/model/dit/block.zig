//! Reference CPU forward step for a shared Diffusion Transformer (DiT) block:
//! AdaLN-Zero -> Multi-Head Self-Attention (optional ND RoPE & QK RMSNorm) -> Gated Residual
//!            -> AdaLN-Zero -> SwiGLU / GELU-tanh MLP -> Gated Residual.

const std = @import("std");
const adaln = @import("adaln.zig");
const rope_nd = @import("rope_nd.zig");
const timestep = @import("timestep.zig");

pub const Error = error{
    InvalidConfig,
    BufferSizeMismatch,
    NonFiniteValue,
};

pub const MlpKind = enum {
    gelu_tanh,
    swiglu,
};

pub const DitBlockConfig = struct {
    hidden_size: usize,
    cond_dim: usize,
    num_heads: usize,
    mlp_dim: usize,
    norm_eps: f32 = 1e-6,
    qk_norm: bool = false,
    mlp_kind: MlpKind = .swiglu,

    pub fn headDim(self: DitBlockConfig) Error!usize {
        if (self.hidden_size == 0 or self.cond_dim == 0 or self.num_heads == 0 or self.mlp_dim == 0) {
            return Error.InvalidConfig;
        }
        if (self.hidden_size % self.num_heads != 0) return Error.InvalidConfig;
        if (!(self.norm_eps > 0.0) or !std.math.isFinite(self.norm_eps)) return Error.InvalidConfig;
        return self.hidden_size / self.num_heads;
    }
};

pub const DitBlockWeights = struct {
    adaln_w: []const f32, // [6 * hidden, cond_dim]
    adaln_b: ?[]const f32 = null, // [6 * hidden]
    wqkv: []const f32, // [3 * hidden, hidden]
    bqkv: ?[]const f32 = null, // [3 * hidden]
    q_norm_w: ?[]const f32 = null, // [head_dim]
    k_norm_w: ?[]const f32 = null, // [head_dim]
    wo: []const f32, // [hidden, hidden]
    bo: ?[]const f32 = null, // [hidden]
    /// For `.swiglu`: `[2 * mlp_dim, hidden]` (gate then up). For `.gelu_tanh`: `[mlp_dim, hidden]`.
    w_mlp_in: []const f32,
    b_mlp_in: ?[]const f32 = null,
    w_mlp_out: []const f32, // [hidden, mlp_dim]
    b_mlp_out: ?[]const f32 = null,

    pub fn validate(self: *const DitBlockWeights, cfg: DitBlockConfig) Error!void {
        const hd = try cfg.headDim();
        const h = cfg.hidden_size;
        const m_in = if (cfg.mlp_kind == .swiglu) 2 * cfg.mlp_dim else cfg.mlp_dim;
        if (self.adaln_w.len != 6 * h * cfg.cond_dim) return Error.BufferSizeMismatch;
        if (self.adaln_b) |b| if (b.len != 6 * h) return Error.BufferSizeMismatch;
        if (self.wqkv.len != 3 * h * h) return Error.BufferSizeMismatch;
        if (self.bqkv) |b| if (b.len != 3 * h) return Error.BufferSizeMismatch;
        if (cfg.qk_norm) {
            const qnw = self.q_norm_w orelse return Error.BufferSizeMismatch;
            const knw = self.k_norm_w orelse return Error.BufferSizeMismatch;
            if (qnw.len != hd or knw.len != hd) return Error.BufferSizeMismatch;
        }
        if (self.wo.len != h * h) return Error.BufferSizeMismatch;
        if (self.bo) |b| if (b.len != h) return Error.BufferSizeMismatch;
        if (self.w_mlp_in.len != m_in * h) return Error.BufferSizeMismatch;
        if (self.b_mlp_in) |b| if (b.len != m_in) return Error.BufferSizeMismatch;
        if (self.w_mlp_out.len != h * cfg.mlp_dim) return Error.BufferSizeMismatch;
        if (self.b_mlp_out) |b| if (b.len != h) return Error.BufferSizeMismatch;
    }
};

/// Returns the minimum `f32` scratch length required for `forward` with sequence length `seq_len`.
pub fn scratchLen(cfg: DitBlockConfig, seq_len: usize) Error!usize {
    _ = try cfg.headDim();
    const h = cfg.hidden_size;
    // mod_buf (6*h) + cond_silu (cond_dim) + x_norm (S*h) + x_mod (S*h) +
    // qkv (3*S*h) + q (S*h) + k (S*h) + v (S*h) + attn_ctx (S*h) +
    // scores (S) + mlp_in (2*S*mlp_dim) + mlp_act (S*mlp_dim) + sub (S*h)
    const sh = std.math.mul(usize, seq_len, h) catch return Error.InvalidConfig;
    const sm = std.math.mul(usize, seq_len, cfg.mlp_dim) catch return Error.InvalidConfig;
    const t0 = std.math.mul(usize, 6, h) catch return Error.InvalidConfig;
    const t1 = std.math.add(usize, t0, cfg.cond_dim) catch return Error.InvalidConfig;
    const t2 = std.math.mul(usize, 10, sh) catch return Error.InvalidConfig;
    const t3 = std.math.add(usize, t1, t2) catch return Error.InvalidConfig;
    const t4 = std.math.add(usize, t3, seq_len) catch return Error.InvalidConfig;
    const t5 = std.math.mul(usize, 3, sm) catch return Error.InvalidConfig;
    return std.math.add(usize, t4, t5) catch Error.InvalidConfig;
}

inline fn geluTanh(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2/pi)
    const inner = k * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

fn linearSeq(
    x: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    out: []f32,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) Error!void {
    const proj = timestep.Linear{ .in_dim = in_dim, .out_dim = out_dim, .weight = weight, .bias = bias };
    for (0..seq_len) |t| {
        proj.forward(x[t * in_dim .. (t + 1) * in_dim], out[t * out_dim .. (t + 1) * out_dim]) catch {
            return Error.BufferSizeMismatch;
        };
    }
}

/// Executes one full DiT block forward pass from `x` (`[seq_len, hidden_size]`) to `out`
/// (`[seq_len, hidden_size]`) using caller-provided `scratch` (zero heap allocations).
pub fn forward(
    cfg: DitBlockConfig,
    weights: *const DitBlockWeights,
    x: []const f32,
    cond: []const f32,
    rope: ?*const rope_nd.FactorizedRopeNd,
    coords: ?[]const f32,
    seq_len: usize,
    scratch: []f32,
    out: []f32,
) Error!void {
    const hd = try cfg.headDim();
    try weights.validate(cfg);
    if (seq_len == 0) return Error.InvalidConfig;
    const h = cfg.hidden_size;
    const sh = seq_len * h;
    if (x.len != sh or out.len != sh or cond.len != cfg.cond_dim) return Error.BufferSizeMismatch;
    if (scratch.len < try scratchLen(cfg, seq_len)) return Error.BufferSizeMismatch;
    if (rope) |r| {
        r.validate(hd) catch return Error.InvalidConfig;
        if (coords == null or coords.?.len != seq_len * r.num_axes) return Error.BufferSizeMismatch;
    }

    var cursor: usize = 0;
    const take = struct {
        fn slice(buf: []f32, cur: *usize, n: usize) []f32 {
            const s = buf[cur.* .. cur.* + n];
            cur.* += n;
            return s;
        }
    }.slice;

    const mod_buf = take(scratch, &cursor, 6 * h);
    const cond_silu = take(scratch, &cursor, cfg.cond_dim);
    const x_norm = take(scratch, &cursor, sh);
    const x_mod = take(scratch, &cursor, sh);
    const qkv = take(scratch, &cursor, 3 * sh);
    const q = take(scratch, &cursor, sh);
    const k = take(scratch, &cursor, sh);
    const v = take(scratch, &cursor, sh);
    const attn_ctx = take(scratch, &cursor, sh);
    const scores = take(scratch, &cursor, seq_len);
    const mlp_in = take(scratch, &cursor, 2 * seq_len * cfg.mlp_dim);
    const mlp_act = take(scratch, &cursor, seq_len * cfg.mlp_dim);
    const sub = take(scratch, &cursor, sh);

    const m = adaln.computeModulation6(cond, weights.adaln_w, weights.adaln_b, h, cond_silu, mod_buf) catch {
        return Error.BufferSizeMismatch;
    };

    // 1. Self-attention branch with AdaLN-Zero.
    adaln.layerNormNoAffine(x, x_norm, h, cfg.norm_eps) catch return Error.InvalidConfig;
    adaln.applyModulate(x_norm, m.shift_msa, m.scale_msa, x_mod) catch return Error.BufferSizeMismatch;

    try linearSeq(x_mod, weights.wqkv, weights.bqkv, qkv, seq_len, h, 3 * h);
    for (0..seq_len) |t| {
        const src = qkv[t * 3 * h .. (t + 1) * 3 * h];
        @memcpy(q[t * h .. (t + 1) * h], src[0..h]);
        @memcpy(k[t * h .. (t + 1) * h], src[h .. 2 * h]);
        @memcpy(v[t * h .. (t + 1) * h], src[2 * h .. 3 * h]);
    }

    if (cfg.qk_norm) {
        adaln.rmsNorm(q, weights.q_norm_w, q, hd, cfg.norm_eps) catch return Error.InvalidConfig;
        adaln.rmsNorm(k, weights.k_norm_w, k, hd, cfg.norm_eps) catch return Error.InvalidConfig;
    }

    if (rope) |r| {
        r.applyBatch(q, seq_len, cfg.num_heads, hd, coords.?) catch return Error.BufferSizeMismatch;
        r.applyBatch(k, seq_len, cfg.num_heads, hd, coords.?) catch return Error.BufferSizeMismatch;
    }

    const inv_sqrt_hd = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    @memset(attn_ctx, 0.0);
    for (0..cfg.num_heads) |head| {
        for (0..seq_len) |tq| {
            const q_vec = q[(tq * cfg.num_heads + head) * hd .. (tq * cfg.num_heads + head + 1) * hd];
            var max_s: f32 = -std.math.inf(f32);
            for (0..seq_len) |tk| {
                const k_vec = k[(tk * cfg.num_heads + head) * hd .. (tk * cfg.num_heads + head + 1) * hd];
                var dot: f32 = 0.0;
                for (q_vec, k_vec) |qv, kv| dot += qv * kv;
                const s = dot * inv_sqrt_hd;
                scores[tk] = s;
                if (s > max_s) max_s = s;
            }
            var sum_exp: f32 = 0.0;
            for (0..seq_len) |tk| {
                const e = @exp(scores[tk] - max_s);
                scores[tk] = e;
                sum_exp += e;
            }
            const inv_sum = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
            const o_vec = attn_ctx[(tq * cfg.num_heads + head) * hd .. (tq * cfg.num_heads + head + 1) * hd];
            for (0..seq_len) |tk| {
                const w = scores[tk] * inv_sum;
                const v_vec = v[(tk * cfg.num_heads + head) * hd .. (tk * cfg.num_heads + head + 1) * hd];
                for (0..hd) |d| o_vec[d] += w * v_vec[d];
            }
        }
    }

    try linearSeq(attn_ctx, weights.wo, weights.bo, sub, seq_len, h, h);
    adaln.applyGatedResidual(x, sub, m.gate_msa, out) catch return Error.BufferSizeMismatch;

    // 2. MLP branch with AdaLN-Zero.
    adaln.layerNormNoAffine(out, x_norm, h, cfg.norm_eps) catch return Error.InvalidConfig;
    adaln.applyModulate(x_norm, m.shift_mlp, m.scale_mlp, x_mod) catch return Error.BufferSizeMismatch;

    switch (cfg.mlp_kind) {
        .swiglu => {
            try linearSeq(x_mod, weights.w_mlp_in, weights.b_mlp_in, mlp_in, seq_len, h, 2 * cfg.mlp_dim);
            for (0..seq_len) |t| {
                const row = mlp_in[t * 2 * cfg.mlp_dim .. (t + 1) * 2 * cfg.mlp_dim];
                const act = mlp_act[t * cfg.mlp_dim .. (t + 1) * cfg.mlp_dim];
                for (0..cfg.mlp_dim) |i| {
                    act[i] = timestep.silu(row[i]) * row[cfg.mlp_dim + i];
                }
            }
        },
        .gelu_tanh => {
            const single_in = mlp_in[0 .. seq_len * cfg.mlp_dim];
            try linearSeq(x_mod, weights.w_mlp_in, weights.b_mlp_in, single_in, seq_len, h, cfg.mlp_dim);
            for (0..seq_len * cfg.mlp_dim) |i| {
                mlp_act[i] = geluTanh(single_in[i]);
            }
        },
    }

    try linearSeq(mlp_act, weights.w_mlp_out, weights.b_mlp_out, sub, seq_len, cfg.mlp_dim, h);
    adaln.applyGatedResidual(out, sub, m.gate_mlp, out) catch return Error.BufferSizeMismatch;

    for (out) |val| {
        if (!std.math.isFinite(val)) return Error.NonFiniteValue;
    }
}

fn fillPrng(rng: *std.Random.DefaultPrng, slice: []f32, scale: f32) void {
    const r = rng.random();
    for (slice) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
}

test "DitBlock forward zero-gate identity" {
    const cfg = DitBlockConfig{ .hidden_size = 8, .cond_dim = 4, .num_heads = 2, .mlp_dim = 12, .mlp_kind = .swiglu };
    const zero_adaln: [6 * 8 * 4]f32 = @splat(0.0);
    var rng = std.Random.DefaultPrng.init(42);
    var wqkv: [3 * 8 * 8]f32 = undefined;
    var wo: [8 * 8]f32 = undefined;
    var w_in: [2 * 12 * 8]f32 = undefined;
    var w_out: [8 * 12]f32 = undefined;
    fillPrng(&rng, &wqkv, 0.2);
    fillPrng(&rng, &wo, 0.2);
    fillPrng(&rng, &w_in, 0.2);
    fillPrng(&rng, &w_out, 0.2);

    const w = DitBlockWeights{
        .adaln_w = &zero_adaln,
        .wqkv = &wqkv,
        .wo = &wo,
        .w_mlp_in = &w_in,
        .w_mlp_out = &w_out,
    };

    const seq_len = 3;
    var x: [seq_len * 8]f32 = undefined;
    var cond: [4]f32 = undefined;
    var out: [seq_len * 8]f32 = undefined;
    fillPrng(&rng, &x, 1.0);
    fillPrng(&rng, &cond, 1.0);

    const scratch = try std.testing.allocator.alloc(f32, try scratchLen(cfg, seq_len));
    defer std.testing.allocator.free(scratch);

    try forward(cfg, &w, &x, &cond, null, null, seq_len, scratch, &out);
    for (x, out) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
}

test "DitBlock forward with QK norm, 2D RoPE, SwiGLU and GELU stays finite and changes output" {
    const allocator = std.testing.allocator;
    const cfg_swi = DitBlockConfig{
        .hidden_size = 8,
        .cond_dim = 4,
        .num_heads = 2,
        .mlp_dim = 8,
        .qk_norm = true,
        .mlp_kind = .swiglu,
    };
    const cfg_gelu = DitBlockConfig{
        .hidden_size = 8,
        .cond_dim = 4,
        .num_heads = 2,
        .mlp_dim = 8,
        .qk_norm = true,
        .mlp_kind = .gelu_tanh,
    };
    const rope = try rope_nd.FactorizedRopeNd.init2d(2, 2, 10_000.0);

    var rng = std.Random.DefaultPrng.init(1337);
    var adaln_w: [6 * 8 * 4]f32 = undefined;
    var wqkv: [3 * 8 * 8]f32 = undefined;
    var qn: [4]f32 = @splat(1.0);
    var kn: [4]f32 = @splat(1.0);
    var wo: [8 * 8]f32 = undefined;
    var w_in_swi: [2 * 8 * 8]f32 = undefined;
    var w_out: [8 * 8]f32 = undefined;
    fillPrng(&rng, &adaln_w, 0.3);
    fillPrng(&rng, &wqkv, 0.25);
    fillPrng(&rng, &wo, 0.25);
    fillPrng(&rng, &w_in_swi, 0.25);
    fillPrng(&rng, &w_out, 0.25);

    const w_swi = DitBlockWeights{
        .adaln_w = &adaln_w,
        .wqkv = &wqkv,
        .q_norm_w = &qn,
        .k_norm_w = &kn,
        .wo = &wo,
        .w_mlp_in = &w_in_swi,
        .w_mlp_out = &w_out,
    };
    const w_gelu = DitBlockWeights{
        .adaln_w = &adaln_w,
        .wqkv = &wqkv,
        .q_norm_w = &qn,
        .k_norm_w = &kn,
        .wo = &wo,
        .w_mlp_in = w_in_swi[0 .. 8 * 8],
        .w_mlp_out = &w_out,
    };

    const seq_len = 4;
    var x: [seq_len * 8]f32 = undefined;
    var cond: [4]f32 = .{ 0.4, -0.8, 0.2, 1.1 };
    const coords = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    fillPrng(&rng, &x, 1.0);

    const scratch = try allocator.alloc(f32, try scratchLen(cfg_swi, seq_len));
    defer allocator.free(scratch);
    var out_swi: [seq_len * 8]f32 = undefined;
    var out_gelu: [seq_len * 8]f32 = undefined;

    try forward(cfg_swi, &w_swi, &x, &cond, &rope, &coords, seq_len, scratch, &out_swi);
    try forward(cfg_gelu, &w_gelu, &x, &cond, &rope, &coords, seq_len, scratch, &out_gelu);

    var diff_swi: f32 = 0.0;
    var diff_mode: f32 = 0.0;
    for (0..x.len) |i| {
        try std.testing.expect(std.math.isFinite(out_swi[i]));
        try std.testing.expect(std.math.isFinite(out_gelu[i]));
        diff_swi += @abs(out_swi[i] - x[i]);
        diff_mode += @abs(out_swi[i] - out_gelu[i]);
    }
    try std.testing.expect(diff_swi > 1e-3);
    try std.testing.expect(diff_mode > 1e-3);
}
