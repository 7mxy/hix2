//! AdaLN-Zero modulation, parameter-free LayerNorm, and gated residual helpers for DiT blocks.
//! Reference: Peebles & Xie, "Scalable Diffusion Models with Transformers" (DiT).

const std = @import("std");
const timestep = @import("timestep.zig");

pub const Error = error{
    InvalidDimension,
    BufferSizeMismatch,
};

/// 6-way modulation vectors produced per DiT block from conditioning embedding `c`:
/// `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`.
pub const Modulation6 = struct {
    shift_msa: []const f32,
    scale_msa: []const f32,
    gate_msa: []const f32,
    shift_mlp: []const f32,
    scale_mlp: []const f32,
    gate_mlp: []const f32,

    pub fn fromFlat(buf: []const f32, hidden_size: usize) Error!Modulation6 {
        if (hidden_size == 0) return Error.InvalidDimension;
        const total = std.math.mul(usize, 6, hidden_size) catch return Error.InvalidDimension;
        if (buf.len != total) return Error.BufferSizeMismatch;
        return .{
            .shift_msa = buf[0..hidden_size],
            .scale_msa = buf[hidden_size .. 2 * hidden_size],
            .gate_msa = buf[2 * hidden_size .. 3 * hidden_size],
            .shift_mlp = buf[3 * hidden_size .. 4 * hidden_size],
            .scale_mlp = buf[4 * hidden_size .. 5 * hidden_size],
            .gate_mlp = buf[5 * hidden_size .. 6 * hidden_size],
        };
    }
};

/// Computes the 6 AdaLN-Zero modulation chunks via `Linear(SiLU(cond))`.
/// `weight` is row-major `[6 * hidden_size, cond_dim]`, `out_flat` is `[6 * hidden_size]`,
/// and `silu_scratch` is `[cond_dim]`.
pub fn computeModulation6(
    cond: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    hidden_size: usize,
    silu_scratch: []f32,
    out_flat: []f32,
) Error!Modulation6 {
    if (cond.len == 0 or hidden_size == 0) return Error.InvalidDimension;
    const out_dim = std.math.mul(usize, 6, hidden_size) catch return Error.InvalidDimension;
    const expected_w = std.math.mul(usize, out_dim, cond.len) catch return Error.InvalidDimension;
    if (weight.len != expected_w or silu_scratch.len < cond.len or out_flat.len != out_dim) {
        return Error.BufferSizeMismatch;
    }
    if (bias) |b| {
        if (b.len != out_dim) return Error.BufferSizeMismatch;
    }

    const activated = silu_scratch[0..cond.len];
    for (cond, 0..) |v, i| activated[i] = timestep.silu(v);

    const proj = timestep.Linear{
        .in_dim = cond.len,
        .out_dim = out_dim,
        .weight = weight,
        .bias = bias,
    };
    proj.forward(activated, out_flat) catch return Error.BufferSizeMismatch;
    return Modulation6.fromFlat(out_flat, hidden_size);
}

/// Computes parameter-free LayerNorm over each row of length `hidden_size`.
pub fn layerNormNoAffine(x: []const f32, out: []f32, hidden_size: usize, eps: f32) Error!void {
    if (hidden_size == 0 or eps <= 0.0) return Error.InvalidDimension;
    if (x.len != out.len or x.len % hidden_size != 0) return Error.BufferSizeMismatch;

    const inv_d = 1.0 / @as(f32, @floatFromInt(hidden_size));
    const rows = x.len / hidden_size;
    for (0..rows) |r| {
        const base = r * hidden_size;
        const src = x[base .. base + hidden_size];
        const dst = out[base .. base + hidden_size];

        // Use f64 accumulation for numerical stability on extreme-magnitude inputs.
        var sum: f64 = 0.0;
        for (src) |v| sum += @as(f64, v);
        const mean = sum * @as(f64, inv_d);

        var var_sum: f64 = 0.0;
        for (src) |v| {
            const d = @as(f64, v) - mean;
            var_sum += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(var_sum * @as(f64, inv_d) + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mean);

        for (src, 0..) |v, i| {
            dst[i] = (v - mean_f) * inv_std;
        }
    }
}

/// Applies AdaLN modulation over `[seq_len, hidden_size]`:
/// `out[t, i] = norm_x[t, i] * (1 + scale[i]) + shift[i]`.
pub fn applyModulate(
    norm_x: []const f32,
    shift: []const f32,
    scale: []const f32,
    out: []f32,
) Error!void {
    const h = shift.len;
    if (h == 0) return Error.InvalidDimension;
    if (scale.len != h or norm_x.len != out.len or norm_x.len % h != 0) {
        return Error.BufferSizeMismatch;
    }

    const rows = norm_x.len / h;
    for (0..rows) |r| {
        const base = r * h;
        for (0..h) |i| {
            out[base + i] = norm_x[base + i] * (1.0 + scale[i]) + shift[i];
        }
    }
}

/// Applies RMSNorm across each row of length `dim` with optional affine weight.
pub fn rmsNorm(x: []const f32, weight: ?[]const f32, out: []f32, dim: usize, eps: f32) Error!void {
    if (dim == 0 or eps <= 0.0) return Error.InvalidDimension;
    if (x.len != out.len or x.len % dim != 0) return Error.BufferSizeMismatch;
    if (weight) |w| {
        if (w.len != dim) return Error.BufferSizeMismatch;
    }

    const inv_d = 1.0 / @as(f64, @floatFromInt(dim));
    const rows = x.len / dim;
    for (0..rows) |r| {
        const base = r * dim;
        const src = x[base .. base + dim];
        const dst = out[base .. base + dim];

        var sq_sum: f64 = 0.0;
        for (src) |v| {
            const vf = @as(f64, v);
            sq_sum += vf * vf;
        }
        const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq_sum * inv_d + @as(f64, eps)));
        if (weight) |w| {
            for (src, 0..) |v, i| dst[i] = v * inv_rms * w[i];
        } else {
            for (src, 0..) |v, i| dst[i] = v * inv_rms;
        }
    }
}

/// Applies AdaLN-Zero gated residual over `[seq_len, hidden_size]`:
/// `out[t, i] = residual[t, i] + gate[i] * sub[t, i]`.
pub fn applyGatedResidual(
    residual: []const f32,
    sub: []const f32,
    gate: []const f32,
    out: []f32,
) Error!void {
    const h = gate.len;
    if (h == 0) return Error.InvalidDimension;
    if (residual.len != sub.len or residual.len != out.len or residual.len % h != 0) {
        return Error.BufferSizeMismatch;
    }

    const rows = residual.len / h;
    for (0..rows) |r| {
        const base = r * h;
        for (0..h) |i| {
            out[base + i] = residual[base + i] + gate[i] * sub[base + i];
        }
    }
}

test "AdaLN-Zero identity at zero initialization" {
    const hidden = 4;
    const cond_dim = 2;
    const cond = [_]f32{ 0.75, -1.25 };
    const zero_w: [6 * hidden * cond_dim]f32 = @splat(0.0);
    var scratch: [cond_dim]f32 = undefined;
    var mod_buf: [6 * hidden]f32 = undefined;

    const m = try computeModulation6(&cond, &zero_w, null, hidden, &scratch, &mod_buf);

    const x = [_]f32{ 1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 4.0 };
    const sub = [_]f32{ 10.0, -20.0, 30.0, -40.0, 5.0, 6.0, 7.0, 8.0 };
    var x_norm: [8]f32 = undefined;
    var x_mod: [8]f32 = undefined;
    var out: [8]f32 = undefined;

    try layerNormNoAffine(&x, &x_norm, hidden, 1e-6);
    try applyModulate(&x_norm, m.shift_msa, m.scale_msa, &x_mod);
    try std.testing.expectEqualSlices(f32, &x_norm, &x_mod);

    try applyGatedResidual(&x, &sub, m.gate_msa, &out);
    try std.testing.expectEqualSlices(f32, &x, &out);
}

test "AdaLN modulate and gated residual arithmetic" {
    const norm_x = [_]f32{ -1.0, 0.5, 2.0 };
    const shift = [_]f32{ 0.2, -0.3, 0.5 };
    const scale = [_]f32{ 0.5, -0.5, 1.0 };
    var mod_out: [3]f32 = undefined;
    try applyModulate(&norm_x, &shift, &scale, &mod_out);
    try std.testing.expectApproxEqAbs(@as(f32, -1.3), mod_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.05), mod_out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), mod_out[2], 1e-6);

    const res = [_]f32{ 1.0, 2.0, 3.0 };
    const gate = [_]f32{ 0.5, 0.0, -1.0 };
    var gated: [3]f32 = undefined;
    try applyGatedResidual(&res, &mod_out, &gate, &gated);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), gated[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), gated[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), gated[2], 1e-6);
}

test "layerNormNoAffine stability on large offset and constant row" {
    const shifted = [_]f32{ 1_000_000.0, 1_000_001.0, 1_000_002.0, 1_000_003.0 };
    var out: [4]f32 = undefined;
    try layerNormNoAffine(&shifted, &out, 4, 1e-5);
    var sum: f32 = 0.0;
    var sq: f32 = 0.0;
    for (out) |v| {
        try std.testing.expect(std.math.isFinite(v));
        sum += v;
        sq += v * v;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sum / 4.0, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sq / 4.0, 1e-4);

    // Zero-variance input stays finite and exact zero.
    const constant = [_]f32{ 42.0, 42.0, 42.0, 42.0 };
    try layerNormNoAffine(&constant, &out, 4, 1e-6);
    for (out) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);
    }
}
