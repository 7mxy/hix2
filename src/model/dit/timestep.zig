//! Sinusoidal timestep embedding and 2-layer SiLU MLP for Diffusion Transformers (DiT).
//! Shared CPU reference building block for v0.7.0 audio (`ACE-Music`) and video (`MiniMax-H3`).

const std = @import("std");

pub const Error = error{
    InvalidDimension,
    BufferSizeMismatch,
    NonFiniteValue,
};

pub const SinusoidalConfig = struct {
    max_period: f32 = 10_000.0,
    flip_sin_to_cos: bool = true,
    downscale_freq_shift: f32 = 0.0,
    scale: f32 = 1.0,
};

/// Elementwise SiLU / Swish activation: `x / (1 + exp(-x))`.
pub inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

/// Computes sinusoidal timestep embedding of `timestep` into `out` (`out.len` must be > 0).
/// When `out.len` is odd, the trailing element is zero-padded.
/// With `flip_sin_to_cos = true` (Diffusers / DiT convention), the first half holds `cos`
/// and the second half holds `sin`; otherwise `sin` then `cos`.
pub fn sinusoidalEmbed(timestep: f32, out: []f32, cfg: SinusoidalConfig) Error!void {
    if (out.len == 0 or cfg.max_period <= 1.0) return Error.InvalidDimension;
    if (!std.math.isFinite(timestep) or !std.math.isFinite(cfg.max_period) or !std.math.isFinite(cfg.scale)) {
        return Error.NonFiniteValue;
    }

    const half = out.len / 2;
    const log_max_period = @log(cfg.max_period);
    const denom_f: f32 = @as(f32, @floatFromInt(half)) - cfg.downscale_freq_shift;
    const denom: f32 = if (denom_f > 0.0) denom_f else 1.0;
    const t_scaled = timestep * cfg.scale;

    for (0..half) |i| {
        const exponent = -log_max_period * (@as(f32, @floatFromInt(i)) / denom);
        const freq = @exp(exponent);
        const arg = t_scaled * freq;
        const s = @sin(arg);
        const c = @cos(arg);
        if (cfg.flip_sin_to_cos) {
            out[i] = c;
            out[half + i] = s;
        } else {
            out[i] = s;
            out[half + i] = c;
        }
    }
    if (out.len % 2 == 1) {
        out[out.len - 1] = 0.0;
    }
}

/// Row-major affine projection `y = W * x + b` with borrowed weight/bias slices.
pub const Linear = struct {
    in_dim: usize,
    out_dim: usize,
    weight: []const f32, // [out_dim, in_dim]
    bias: ?[]const f32 = null, // [out_dim]

    pub fn validate(self: *const Linear) Error!void {
        if (self.in_dim == 0 or self.out_dim == 0) return Error.InvalidDimension;
        const expected_w = std.math.mul(usize, self.out_dim, self.in_dim) catch return Error.InvalidDimension;
        if (self.weight.len != expected_w) return Error.BufferSizeMismatch;
        if (self.bias) |b| {
            if (b.len != self.out_dim) return Error.BufferSizeMismatch;
        }
    }

    pub fn forward(self: *const Linear, x: []const f32, out: []f32) Error!void {
        try self.validate();
        if (x.len != self.in_dim or out.len != self.out_dim) return Error.BufferSizeMismatch;
        for (0..self.out_dim) |o| {
            const row = self.weight[o * self.in_dim .. (o + 1) * self.in_dim];
            var acc: f32 = if (self.bias) |b| b[o] else 0.0;
            for (0..self.in_dim) |i| {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }
};

/// Standard DiT timestep conditioner: `sinusoidalEmbed -> fc1 -> SiLU -> fc2`.
pub const TimestepMlp = struct {
    fc1: Linear,
    fc2: Linear,
    sin_cfg: SinusoidalConfig = .{},

    pub fn validate(self: *const TimestepMlp) Error!void {
        try self.fc1.validate();
        try self.fc2.validate();
        if (self.fc1.out_dim != self.fc2.in_dim) return Error.BufferSizeMismatch;
    }

    pub fn forward(self: *const TimestepMlp, timestep: f32, scratch: []f32, out: []f32) Error!void {
        try self.validate();
        const need_scratch = std.math.add(usize, self.fc1.in_dim, self.fc1.out_dim) catch return Error.InvalidDimension;
        if (scratch.len < need_scratch or out.len != self.fc2.out_dim) return Error.BufferSizeMismatch;

        const sin_buf = scratch[0..self.fc1.in_dim];
        const mid_buf = scratch[self.fc1.in_dim .. self.fc1.in_dim + self.fc1.out_dim];

        try sinusoidalEmbed(timestep, sin_buf, self.sin_cfg);
        try self.fc1.forward(sin_buf, mid_buf);
        for (mid_buf) |*v| v.* = silu(v.*);
        try self.fc2.forward(mid_buf, out);
    }
};

test "sinusoidalEmbed boundary values and odd dim padding" {
    var buf: [8]f32 = undefined;
    try sinusoidalEmbed(0.0, &buf, .{ .flip_sin_to_cos = true });
    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), buf[i], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[4 + i], 1e-6);
    }

    try sinusoidalEmbed(0.0, &buf, .{ .flip_sin_to_cos = false });
    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[i], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), buf[4 + i], 1e-6);
    }

    var odd_buf: [5]f32 = @splat(99.0);
    try sinusoidalEmbed(12.5, &odd_buf, .{});
    try std.testing.expectEqual(@as(f32, 0.0), odd_buf[4]);
    for (odd_buf) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(@abs(v) <= 1.0 + 1e-6);
    }

    // Frequency ordering: lower index oscillates faster than higher index.
    var t_buf: [8]f32 = undefined;
    try sinusoidalEmbed(1.0, &t_buf, .{ .flip_sin_to_cos = false });
    try std.testing.expect(@abs(t_buf[0]) > @abs(t_buf[3]));
}

test "sinusoidalEmbed validation errors" {
    var empty: [0]f32 = .{};
    try std.testing.expectError(Error.InvalidDimension, sinusoidalEmbed(0.5, &empty, .{}));
    var buf: [4]f32 = undefined;
    try std.testing.expectError(Error.InvalidDimension, sinusoidalEmbed(0.5, &buf, .{ .max_period = 1.0 }));
    try std.testing.expectError(Error.NonFiniteValue, sinusoidalEmbed(std.math.nan(f32), &buf, .{}));
    try std.testing.expectError(Error.NonFiniteValue, sinusoidalEmbed(std.math.inf(f32), &buf, .{}));
}

test "TimestepMlp forward produces exact deterministic output" {
    // 4-dim sinusoidal -> 2-dim hidden -> 3-dim output
    const w1 = [_]f32{
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    };
    const b1 = [_]f32{ 0.0, 0.0 };
    const w2 = [_]f32{
        2.0, -1.0,
        0.5, 0.5,
        -1.0, 3.0,
    };
    const b2 = [_]f32{ 0.1, -0.2, 0.3 };
    const mlp = TimestepMlp{
        .fc1 = .{ .in_dim = 4, .out_dim = 2, .weight = &w1, .bias = &b1 },
        .fc2 = .{ .in_dim = 2, .out_dim = 3, .weight = &w2, .bias = &b2 },
        .sin_cfg = .{ .flip_sin_to_cos = true },
    };

    var scratch: [6]f32 = undefined;
    var out: [3]f32 = undefined;
    try mlp.forward(0.0, &scratch, &out);

    // At t=0 with flip_sin_to_cos=true: sin_buf = [1, 1, 0, 0]
    // fc1 -> [1, 0] -> silu -> [silu(1), 0]
    const s1 = silu(1.0);
    try std.testing.expectApproxEqAbs(2.0 * s1 + 0.1, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(0.5 * s1 - 0.2, out[1], 1e-6);
    try std.testing.expectApproxEqAbs(-1.0 * s1 + 0.3, out[2], 1e-6);

    var tiny_scratch: [5]f32 = undefined;
    try std.testing.expectError(Error.BufferSizeMismatch, mlp.forward(0.0, &tiny_scratch, &out));
}
