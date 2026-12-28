//! Rectified-flow Euler & Heun (RK2) ODE schedulers and CFG combine for DiT sampling.
//!
//! Sign convention: denoising integrates from `t = 1.0` (noise) down to `t = 0.0` (data),
//! so `dt = t_next - t_curr < 0` and each step computes `x_{i+1} = x_i + dt * v(x_i, t_i)`.

const std = @import("std");

pub const Error = error{
    InvalidConfig,
    BufferSizeMismatch,
    OutOfMemory,
};

pub const SchedulerKind = enum {
    euler,
    heun,
};

pub const FlowMatchConfig = struct {
    num_steps: usize = 8,
    /// Flow time-shift parameter (SD3 / FLUX / ACE-Music / video DiT): `t' = s*t / (1 + (s-1)*t)`.
    shift: f32 = 1.0,
    /// Optional terminal minimum sigma (typically 0.0 for rectified flow).
    sigma_min: f32 = 0.0,

    pub fn validate(self: FlowMatchConfig) Error!void {
        if (self.num_steps == 0) return Error.InvalidConfig;
        if (!(self.shift > 0.0) or !std.math.isFinite(self.shift)) return Error.InvalidConfig;
        if (self.sigma_min < 0.0 or self.sigma_min >= 1.0 or !std.math.isFinite(self.sigma_min)) {
            return Error.InvalidConfig;
        }
    }
};

/// Generates a descending timestep schedule of length `cfg.num_steps + 1`,
/// starting at `1.0` and ending at `cfg.sigma_min`.
pub fn buildTimestepSchedule(allocator: std.mem.Allocator, cfg: FlowMatchConfig) Error![]f32 {
    try cfg.validate();
    const len = cfg.num_steps + 1;
    const ts = allocator.alloc(f32, len) catch return Error.OutOfMemory;

    const steps_f: f32 = @floatFromInt(cfg.num_steps);
    for (0..len) |i| {
        const linear_t = 1.0 - (@as(f32, @floatFromInt(i)) / steps_f);
        const shifted = (cfg.shift * linear_t) / (1.0 + (cfg.shift - 1.0) * linear_t);
        ts[i] = cfg.sigma_min + (1.0 - cfg.sigma_min) * shifted;
    }
    ts[0] = 1.0;
    ts[len - 1] = cfg.sigma_min;
    return ts;
}

/// Classifier-free guidance combine: `out = uncond + guidance_scale * (cond - uncond)`.
pub fn cfgCombine(out: []f32, uncond: []const f32, cond: []const f32, guidance_scale: f32) Error!void {
    if (out.len != uncond.len or out.len != cond.len) return Error.BufferSizeMismatch;
    if (!std.math.isFinite(guidance_scale)) return Error.InvalidConfig;

    if (guidance_scale == 1.0) {
        @memcpy(out, cond);
        return;
    }
    if (guidance_scale == 0.0) {
        @memcpy(out, uncond);
        return;
    }
    for (0..out.len) |i| {
        out[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]);
    }
}

/// First-order Euler step: `out = x + dt * v`.
pub fn eulerStep(out: []f32, x: []const f32, v: []const f32, dt: f32) Error!void {
    if (out.len != x.len or out.len != v.len) return Error.BufferSizeMismatch;
    if (!std.math.isFinite(dt)) return Error.InvalidConfig;
    for (0..out.len) |i| {
        out[i] = x[i] + dt * v[i];
    }
}

/// Predictor state for Heun (RK2): `x_pred = x + dt * v1`.
pub fn heunPredict(x_pred: []f32, x: []const f32, v1: []const f32, dt: f32) Error!void {
    return eulerStep(x_pred, x, v1, dt);
}

/// Second-order Heun (trapezoidal) corrector step: `out = x + 0.5 * dt * (v1 + v2)`.
pub fn heunStep(out: []f32, x: []const f32, v1: []const f32, v2: []const f32, dt: f32) Error!void {
    if (out.len != x.len or out.len != v1.len or out.len != v2.len) return Error.BufferSizeMismatch;
    if (!std.math.isFinite(dt)) return Error.InvalidConfig;
    const half_dt = 0.5 * dt;
    for (0..out.len) |i| {
        out[i] = x[i] + half_dt * (v1[i] + v2[i]);
    }
}

test "buildTimestepSchedule endpoints, monotonicity, and flow shift" {
    const allocator = std.testing.allocator;
    const ts_lin = try buildTimestepSchedule(allocator, .{ .num_steps = 4, .shift = 1.0 });
    defer allocator.free(ts_lin);
    try std.testing.expectEqual(@as(usize, 5), ts_lin.len);
    try std.testing.expectEqual(@as(f32, 1.0), ts_lin[0]);
    try std.testing.expectEqual(@as(f32, 0.0), ts_lin[4]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), ts_lin[2], 1e-6);

    const ts_shift = try buildTimestepSchedule(allocator, .{ .num_steps = 8, .shift = 3.0 });
    defer allocator.free(ts_shift);
    try std.testing.expectEqual(@as(f32, 1.0), ts_shift[0]);
    try std.testing.expectEqual(@as(f32, 0.0), ts_shift[8]);
    for (0..8) |i| try std.testing.expect(ts_shift[i] > ts_shift[i + 1]);
    // Shift > 1 concentrates steps closer to t=1.0 (midpoint > 0.5).
    try std.testing.expect(ts_shift[4] > 0.7);

    try std.testing.expectError(Error.InvalidConfig, buildTimestepSchedule(allocator, .{ .num_steps = 0 }));
    try std.testing.expectError(Error.InvalidConfig, buildTimestepSchedule(allocator, .{ .num_steps = 4, .shift = 0.0 }));
}

test "cfgCombine fast paths and guidance scaling" {
    const uncond = [_]f32{ 1.0, -2.0, 0.5 };
    const cond = [_]f32{ 3.0, 0.0, -1.5 };
    var out: [3]f32 = undefined;

    try cfgCombine(&out, &uncond, &cond, 1.0);
    try std.testing.expectEqualSlices(f32, &cond, &out);

    try cfgCombine(&out, &uncond, &cond, 0.0);
    try std.testing.expectEqualSlices(f32, &uncond, &out);

    try cfgCombine(&out, &uncond, &cond, 2.5);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -4.5), out[2], 1e-6);

    var short: [2]f32 = undefined;
    try std.testing.expectError(Error.BufferSizeMismatch, cfgCombine(&short, &uncond, &cond, 2.0));
}

test "Euler vs Heun convergence rate on analytic linear ODE" {
    // Integrate dx/dt = lambda * x from t=1 -> t=0 (exact: x(0) = x(1) * exp(-lambda)).
    const lambda: f32 = 2.0;
    const x_start: f32 = 1.5;
    const exact: f32 = x_start * @exp(-lambda);

    const runEuler = struct {
        fn solve(steps: usize, lam: f32, x0: f32) f32 {
            var x = [_]f32{x0};
            var v = [_]f32{0.0};
            const dt = -1.0 / @as(f32, @floatFromInt(steps));
            for (0..steps) |_| {
                v[0] = lam * x[0];
                eulerStep(&x, &x, &v, dt) catch unreachable;
            }
            return x[0];
        }
    }.solve;

    const runHeun = struct {
        fn solve(steps: usize, lam: f32, x0: f32) f32 {
            var x = [_]f32{x0};
            var x_pred = [_]f32{0.0};
            var v1 = [_]f32{0.0};
            var v2 = [_]f32{0.0};
            const dt = -1.0 / @as(f32, @floatFromInt(steps));
            for (0..steps) |_| {
                v1[0] = lam * x[0];
                heunPredict(&x_pred, &x, &v1, dt) catch unreachable;
                v2[0] = lam * x_pred[0];
                heunStep(&x, &x, &v1, &v2, dt) catch unreachable;
            }
            return x[0];
        }
    }.solve;

    const e_err_16 = @abs(runEuler(16, lambda, x_start) - exact);
    const e_err_32 = @abs(runEuler(32, lambda, x_start) - exact);
    const h_err_16 = @abs(runHeun(16, lambda, x_start) - exact);
    const h_err_32 = @abs(runHeun(32, lambda, x_start) - exact);

    // Heun must be strictly more accurate than Euler at equal step count.
    try std.testing.expect(h_err_16 < e_err_16 * 0.1);
    // Euler convergence ratio ~0.5 (O(dt)).
    const e_ratio = e_err_32 / e_err_16;
    try std.testing.expect(e_ratio > 0.42 and e_ratio < 0.58);
    // Heun convergence ratio ~0.25 (O(dt^2)).
    const h_ratio = h_err_32 / h_err_16;
    try std.testing.expect(h_ratio > 0.20 and h_ratio < 0.30);
}
