//! Factorized 2D / 3D Rotary Position Embedding (RoPE-ND) for audio/video DiTs.
//! Splits each head vector into contiguous axis slices (e.g. `[d_h, d_w]` for 2D mel/image
//! or `[d_t, d_h, d_w]` for 3D video), rotating interleaved `(even, odd)` pairs per axis.

const std = @import("std");

pub const MAX_AXES: usize = 3;

pub const Error = error{
    InvalidAxisCount,
    InvalidAxisDim,
    DimensionMismatch,
    InvalidTheta,
    BufferSizeMismatch,
};

pub const FactorizedRopeNd = struct {
    num_axes: usize,
    axes_dim: [MAX_AXES]usize = @splat(0),
    theta: f32 = 10_000.0,

    pub fn init2d(d_h: usize, d_w: usize, theta: f32) Error!FactorizedRopeNd {
        const self = FactorizedRopeNd{
            .num_axes = 2,
            .axes_dim = .{ d_h, d_w, 0 },
            .theta = theta,
        };
        try self.validate(d_h + d_w);
        return self;
    }

    pub fn init3d(d_t: usize, d_h: usize, d_w: usize, theta: f32) Error!FactorizedRopeNd {
        const self = FactorizedRopeNd{
            .num_axes = 3,
            .axes_dim = .{ d_t, d_h, d_w },
            .theta = theta,
        };
        try self.validate(d_t + d_h + d_w);
        return self;
    }

    pub fn headDim(self: *const FactorizedRopeNd) usize {
        var total: usize = 0;
        for (0..self.num_axes) |a| total += self.axes_dim[a];
        return total;
    }

    pub fn validate(self: *const FactorizedRopeNd, head_dim: usize) Error!void {
        if (self.num_axes == 0 or self.num_axes > MAX_AXES) return Error.InvalidAxisCount;
        if (!(self.theta > 1.0) or !std.math.isFinite(self.theta)) return Error.InvalidTheta;
        var sum: usize = 0;
        for (0..self.num_axes) |a| {
            const d = self.axes_dim[a];
            if (d == 0 or (d % 2) != 0) return Error.InvalidAxisDim;
            sum += d;
        }
        if (sum != head_dim) return Error.DimensionMismatch;
    }

    /// Applies factorized ND RoPE in place to a single head vector `[head_dim]`.
    pub fn applyInPlace(self: *const FactorizedRopeNd, vec: []f32, coords: []const f32) Error!void {
        try self.validate(vec.len);
        if (coords.len != self.num_axes) return Error.DimensionMismatch;

        var offset: usize = 0;
        for (0..self.num_axes) |a| {
            const d = self.axes_dim[a];
            const pos = coords[a];
            const half = d / 2;
            const d_f: f32 = @floatFromInt(d);
            for (0..half) |i| {
                const exp_val = -@as(f32, @floatFromInt(2 * i)) / d_f;
                const inv_freq = std.math.pow(f32, self.theta, exp_val);
                const angle = pos * inv_freq;
                const c = @cos(angle);
                const s = @sin(angle);
                const idx = offset + 2 * i;
                const x0 = vec[idx];
                const x1 = vec[idx + 1];
                vec[idx] = x0 * c - x1 * s;
                vec[idx + 1] = x0 * s + x1 * c;
            }
            offset += d;
        }
    }

    /// Applies factorized ND RoPE in place to `tensor` shaped `[seq_len, num_heads, head_dim]`.
    /// `coords` holds flattened `[seq_len, num_axes]`.
    pub fn applyBatch(
        self: *const FactorizedRopeNd,
        tensor: []f32,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        coords: []const f32,
    ) Error!void {
        try self.validate(head_dim);
        const expected_t = std.math.mul(usize, seq_len, std.math.mul(usize, num_heads, head_dim) catch return Error.DimensionMismatch) catch return Error.DimensionMismatch;
        const expected_c = std.math.mul(usize, seq_len, self.num_axes) catch return Error.DimensionMismatch;
        if (tensor.len != expected_t or coords.len != expected_c) return Error.BufferSizeMismatch;

        for (0..seq_len) |tok| {
            const c = coords[tok * self.num_axes .. (tok + 1) * self.num_axes];
            for (0..num_heads) |h| {
                const base = (tok * num_heads + h) * head_dim;
                try self.applyInPlace(tensor[base .. base + head_dim], c);
            }
        }
    }
};

fn dotProduct(a: []const f32, b: []const f32) f32 {
    var s: f32 = 0.0;
    for (a, b) |av, bv| s += av * bv;
    return s;
}

test "FactorizedRopeNd orthogonality and zero-coord identity" {
    const rope = try FactorizedRopeNd.init3d(4, 6, 6, 10_000.0);
    const orig = [_]f32{ 0.5, -1.2, 0.3, 0.8, -0.7, 1.1, 0.2, -0.4, 0.9, -0.1, 1.5, -0.6, 0.4, 0.7, -0.9, 0.2 };

    // Identity at origin (0, 0, 0).
    var v_zero = orig;
    try rope.applyInPlace(&v_zero, &.{ 0.0, 0.0, 0.0 });
    for (orig, v_zero) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);

    // Norm preservation (orthogonal rotation).
    var v_rot = orig;
    try rope.applyInPlace(&v_rot, &.{ 3.0, 7.0, 11.0 });
    try std.testing.expectApproxEqRel(dotProduct(&orig, &orig), dotProduct(&v_rot, &v_rot), 1e-5);
}

test "FactorizedRopeNd composition and relative dot-product invariance" {
    const rope = try FactorizedRopeNd.init3d(4, 4, 4, 10_000.0);
    const q0 = [_]f32{ 0.3, -0.5, 0.8, 0.2, -0.4, 1.0, 0.6, -0.7, 0.9, 0.1, -0.2, 0.5 };
    const k0 = [_]f32{ -0.6, 0.4, 0.2, -0.9, 0.7, -0.3, 0.5, 0.8, -0.1, 0.6, 0.3, -0.4 };

    // Composition: R(a) * R(b) == R(a + b).
    var v_ab = q0;
    try rope.applyInPlace(&v_ab, &.{ 2.0, -3.0, 4.0 });
    try rope.applyInPlace(&v_ab, &.{ 5.0, 1.0, -2.0 });
    var v_sum = q0;
    try rope.applyInPlace(&v_sum, &.{ 7.0, -2.0, 2.0 });
    for (v_ab, v_sum) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    // Relative position invariance: <R(p)q, R(p+d)k> == <R(0)q, R(d)k>.
    var qp = q0;
    var kpd = k0;
    try rope.applyInPlace(&qp, &.{ 4.0, 9.0, 13.0 });
    try rope.applyInPlace(&kpd, &.{ 6.0, 5.0, 16.0 }); // delta = (2, -4, 3)

    var kd = k0;
    try rope.applyInPlace(&kd, &.{ 2.0, -4.0, 3.0 });
    try std.testing.expectApproxEqAbs(dotProduct(&qp, &kpd), dotProduct(&q0, &kd), 1e-5);
}

test "FactorizedRopeNd 2D axis independence and validation errors" {
    const rope2d = try FactorizedRopeNd.init2d(4, 4, 1000.0);
    var v = [_]f32{ 1.0, 0.0, 0.0, 1.0, 2.0, -1.0, 0.5, 0.5 };
    const orig = v;
    // Rotate only axis 0 (h); axis 1 (w) must remain untouched.
    try rope2d.applyInPlace(&v, &.{ 3.0, 0.0 });
    try std.testing.expect(@abs(v[0] - orig[0]) > 1e-3);
    for (4..8) |i| try std.testing.expectApproxEqAbs(orig[i], v[i], 1e-6);

    try std.testing.expectError(Error.InvalidAxisDim, FactorizedRopeNd.init2d(3, 5, 10_000.0));
    try std.testing.expectError(Error.InvalidTheta, FactorizedRopeNd.init2d(4, 4, 0.5));
    try std.testing.expectError(Error.DimensionMismatch, rope2d.applyInPlace(&v, &.{1.0}));
}
