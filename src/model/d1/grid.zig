//! Equally spaced grid distributions (`grid.py` parity).
const std = @import("std");
const calibration = @import("calibration.zig");

pub const Grid = struct {
    low: f64,
    high: f64,
    size: usize = 128,

    pub fn validate(self: Grid) !void {
        if (self.size < 2 or !(self.low < self.high)) return error.InvalidGrid;
    }

    pub fn step(self: Grid) f64 {
        return (self.high - self.low) / @as(f64, @floatFromInt(self.size - 1));
    }

    pub fn valueAt(self: Grid, idx: usize) f64 {
        if (idx + 1 >= self.size) return self.high;
        return self.low + @as(f64, @floatFromInt(idx)) * self.step();
    }

    pub const ReadResult = struct {
        mean: f64,
        p10: f64,
        median: f64,
        p90: f64,
    };

    pub fn read(self: Grid, probabilities: []const f64, cal: ?*const calibration.Calibration) ReadResult {
        var total: f64 = 0.0;
        for (probabilities) |p| total += p;
        if (total <= 0.0) total = 1.0;

        var mean: f64 = 0.0;
        const q10 = if (cal) |c| c.level("estimate", 0.1) else 0.1;
        const q50 = if (cal) |c| c.level("estimate", 0.5) else 0.5;
        const q90 = if (cal) |c| c.level("estimate", 0.9) else 0.9;

        var p10_val: ?f64 = null;
        var med_val: ?f64 = null;
        var p90_val: ?f64 = null;
        var mass: f64 = 0.0;

        for (probabilities, 0..) |p, i| {
            const val = self.valueAt(i);
            const share = p / total;
            mean += val * share;
            mass += share;
            if (p10_val == null and mass >= q10) p10_val = val;
            if (med_val == null and mass >= q50) med_val = val;
            if (p90_val == null and mass >= q90) p90_val = val;
        }
        return .{
            .mean = mean,
            .p10 = p10_val orelse self.high,
            .median = med_val orelse self.high,
            .p90 = p90_val orelse self.high,
        };
    }
};

test "Grid.read computes exact mean, p10, median, p90" {
    const g = Grid{ .low = 0.0, .high = 10.0, .size = 11 };
    var probs: [11]f64 = @splat(0.0);
    probs[2] = 0.15;
    probs[5] = 0.45;
    probs[8] = 0.40;
    const r = g.read(&probs, null);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), r.p10, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), r.median, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), r.p90, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.75), r.mean, 1e-12);
}
