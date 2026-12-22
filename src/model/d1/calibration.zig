//! Temperature scaling of option scores and piecewise-linear isotonic tables
//! for System One (`calibration.json`). Mirrors HF `LiquidAI/d1-2B` `calibration.py`.
const std = @import("std");

pub const Knot = struct {
    x: f64,
    y: f64,
};

pub const Calibration = struct {
    allocator: std.mem.Allocator,
    default: f64 = 1.0,
    temperatures: std.StringHashMapUnmanaged(f64) = .empty,
    counts: std.StringHashMapUnmanaged(u64) = .empty,
    tables: std.StringHashMapUnmanaged([]Knot) = .empty,

    pub fn initEmpty(allocator: std.mem.Allocator) Calibration {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Calibration) void {
        var t_it = self.temperatures.keyIterator();
        while (t_it.next()) |k| self.allocator.free(k.*);
        self.temperatures.deinit(self.allocator);

        var c_it = self.counts.keyIterator();
        while (c_it.next()) |k| self.allocator.free(k.*);
        self.counts.deinit(self.allocator);

        var tb_it = self.tables.iterator();
        while (tb_it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            self.allocator.free(e.value_ptr.*);
        }
        self.tables.deinit(self.allocator);
    }

    pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Calibration {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidCalibrationJson;
        const root = parsed.value.object;

        var cal = Calibration.initEmpty(allocator);
        errdefer cal.deinit();

        if (root.get("default")) |dv| {
            cal.default = jsonF64(dv) orelse return error.InvalidCalibrationJson;
        }
        if (root.get("temperatures")) |tv| {
            if (tv != .object) return error.InvalidCalibrationJson;
            var it = tv.object.iterator();
            while (it.next()) |entry| {
                const v = jsonF64(entry.value_ptr.*) orelse return error.InvalidCalibrationJson;
                const key = try allocator.dupe(u8, entry.key_ptr.*);
                errdefer allocator.free(key);
                try cal.temperatures.put(allocator, key, v);
            }
        }
        if (root.get("counts")) |cv| {
            if (cv == .object) {
                var it = cv.object.iterator();
                while (it.next()) |entry| {
                    if (entry.value_ptr.* != .integer or entry.value_ptr.integer < 0) continue;
                    const key = try allocator.dupe(u8, entry.key_ptr.*);
                    errdefer allocator.free(key);
                    try cal.counts.put(allocator, key, @intCast(entry.value_ptr.integer));
                }
            }
        }
        if (root.get("tables")) |tbv| {
            if (tbv == .object) {
                var it = tbv.object.iterator();
                while (it.next()) |entry| {
                    if (entry.value_ptr.* != .array) return error.InvalidCalibrationJson;
                    const arr = entry.value_ptr.array.items;
                    const knots = try allocator.alloc(Knot, arr.len);
                    errdefer allocator.free(knots);
                    for (arr, 0..) |kv, i| {
                        if (kv != .array or kv.array.items.len < 2) return error.InvalidCalibrationJson;
                        knots[i] = .{
                            .x = jsonF64(kv.array.items[0]) orelse return error.InvalidCalibrationJson,
                            .y = jsonF64(kv.array.items[1]) orelse return error.InvalidCalibrationJson,
                        };
                    }
                    const key = try allocator.dupe(u8, entry.key_ptr.*);
                    errdefer allocator.free(key);
                    try cal.tables.put(allocator, key, knots);
                }
            }
        }
        return cal;
    }

    pub fn temperatureFor(self: *const Calibration, bucket_name: []const u8) f64 {
        return self.temperatures.get(bucket_name) orelse self.default;
    }

    pub fn through(self: *const Calibration, name: []const u8, value: f64) f64 {
        const knots = self.tables.get(name) orelse return value;
        return interpThrough(value, knots, false);
    }

    pub fn level(self: *const Calibration, name: []const u8, share: f64) f64 {
        const knots = self.tables.get(name) orelse return share;
        return interpThrough(share, knots, true);
    }
};

pub fn bucketName(buf: *[64]u8, kind: []const u8, k: usize) []const u8 {
    if (std.mem.eql(u8, kind, "noul")) return "noul";
    if (std.mem.eql(u8, kind, "score")) {
        return std.fmt.bufPrint(buf, "score:{d}", .{k}) catch "score";
    }
    if (k <= 3) return "choice:small";
    if (k <= 8) return "choice:mid";
    if (k <= 26) return "choice:large";
    return "choice:inventory";
}

/// Piecewise-linear interpolation mirroring Python `bisect_left` + flat clamping past ends.
/// When `reverse` is true, swaps (x, y) -> (y, x) to invert monotone calibration tables.
pub fn interpThrough(value: f64, knots: []const Knot, reverse: bool) f64 {
    if (knots.len == 0) return value;
    const x0 = if (reverse) knots[0].y else knots[0].x;
    const y0 = if (reverse) knots[0].x else knots[0].y;
    const xn = if (reverse) knots[knots.len - 1].y else knots[knots.len - 1].x;
    const yn = if (reverse) knots[knots.len - 1].x else knots[knots.len - 1].y;
    if (value <= x0) return y0;
    if (value > xn) return yn;

    var lo: usize = 0;
    var hi: usize = knots.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const xm = if (reverse) knots[mid].y else knots[mid].x;
        if (xm < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return y0;
    if (lo == knots.len) return yn;
    const a = if (reverse) knots[lo - 1].y else knots[lo - 1].x;
    const pa = if (reverse) knots[lo - 1].x else knots[lo - 1].y;
    const b = if (reverse) knots[lo].y else knots[lo].x;
    const pb = if (reverse) knots[lo].x else knots[lo].y;
    if (b == a) return pb;
    return pa + (value - a) * (pb - pa) / (b - a);
}

fn jsonF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

test "Calibration temperature, through, and reverse level match Python bisect_left semantics" {
    const sample =
        \\{
        \\  "default": 1.25,
        \\  "temperatures": {"noul": 0.9, "score:5": 1.4, "choice:mid": 1.1},
        \\  "tables": {
        \\    "found:text": [[0.0, 0.05], [0.5, 0.65], [1.0, 0.98]],
        \\    "estimate": [[0.0, 0.02], [0.1, 0.15], [0.5, 0.48], [0.9, 0.88], [1.0, 0.99]]
        \\  }
        \\}
    ;
    var cal = try Calibration.loadFromBytes(std.testing.allocator, sample);
    defer cal.deinit();

    var buf: [64]u8 = undefined;
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), cal.temperatureFor(bucketName(&buf, "noul", 2)), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.4), cal.temperatureFor(bucketName(&buf, "score", 5)), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.1), cal.temperatureFor(bucketName(&buf, "choice", 6)), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), cal.temperatureFor(bucketName(&buf, "choice", 12)), 1e-12);

    try std.testing.expectApproxEqAbs(@as(f64, 0.05), cal.through("found:text", -0.2), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.35), cal.through("found:text", 0.25), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.98), cal.through("found:text", 1.2), 1e-12);

    try std.testing.expectApproxEqAbs(@as(f64, 0.5), cal.level("estimate", 0.48), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), cal.level("estimate", 0.15), 1e-12);
}
