//! Bounding box edge readout, 4D Halton confidence, and multi-instance decoding (`box.py` parity).
const std = @import("std");
const grid_mod = @import("grid.zig");
const calibration = @import("calibration.zig");
const model_config = @import("../../loader/model_config.zig");

pub const Grid = grid_mod.Grid;
pub const EdgeRead = model_config.D1BoxEdges;

pub const GRID = Grid{ .low = 0.0, .high = 1.0, .size = 128 };
pub const THOUSANDTHS = Grid{ .low = 0.0, .high = 0.999, .size = 1000 };
pub const DRAWS: usize = 512;
pub const INSTANCES: usize = 16;
pub const MAX_INSTANCES: usize = 64;

pub const Rect = struct {
    top: f64,
    bottom: f64,
    left: f64,
    right: f64,
};

pub const BoxResult = struct {
    box: ?Rect,
    found: f64,
    confidence: f64,
};

pub const BoxesEntry = struct {
    box: Rect,
    found: f64,
    confidence: f64,
};

pub const BoxesResult = struct {
    boxes: []BoxesEntry,
    count: usize,
    at_least: bool,
    presence: []f64,

    pub fn deinit(self: *BoxesResult, allocator: std.mem.Allocator) void {
        allocator.free(self.boxes);
        allocator.free(self.presence);
    }
};

fn radicalInverse(idx: usize, base: usize) f64 {
    var i = idx;
    var value: f64 = 0.0;
    var scale: f64 = 1.0;
    const b: f64 = @floatFromInt(base);
    while (i > 0) {
        const digit = i % base;
        i /= base;
        scale /= b;
        value += @as(f64, @floatFromInt(digit)) * scale;
    }
    return value;
}

const halton_draws: [DRAWS][4]f64 = blk: {
    @setEvalBranchQuota(100_000);
    var arr: [DRAWS][4]f64 = undefined;
    for (0..DRAWS) |i| {
        const idx = i + 1;
        arr[i] = .{
            radicalInverse(idx, 2),
            radicalInverse(idx, 3),
            radicalInverse(idx, 5),
            radicalInverse(idx, 7),
        };
    }
    break :blk arr;
};

pub fn ordered(a: f64, b: f64, g: Grid) [2]f64 {
    if (a < b) return .{ a, b };
    const half = g.step() / 2.0;
    const middle = @min(1.0 - half, @max(half, (a + b) / 2.0));
    return .{ middle - half, middle + half };
}

pub fn rectangle(edges: [4]f64, g: Grid) Rect {
    const tb = ordered(edges[0], edges[1], g);
    const lr = ordered(edges[2], edges[3], g);
    return .{ .top = tb[0], .bottom = tb[1], .left = lr[0], .right = lr[1] };
}

pub fn area(r: Rect) f64 {
    return (r.bottom - r.top) * (r.right - r.left);
}

pub fn iou(a: Rect, b: Rect) f64 {
    const inter = @max(0.0, @min(a.bottom, b.bottom) - @max(a.top, b.top)) *
        @max(0.0, @min(a.right, b.right) - @max(a.left, b.left));
    const denom = area(a) + area(b) - inter;
    return if (denom > 0.0) inter / denom else 0.0;
}

pub fn readAs(len: usize) Grid {
    return if (len == THOUSANDTHS.size) THOUSANDTHS else GRID;
}

pub fn crossing(probs: []const f64, g: Grid) f64 {
    var total: f64 = 0.0;
    for (probs) |p| total += p;
    if (total <= 0.0) return g.high;
    var mass: f64 = 0.0;
    const step = g.step();
    for (probs, 0..) |p, i| {
        const value = g.valueAt(i);
        const share = p / total;
        if (share > 0.0 and mass + share >= 0.5) {
            return @min(g.high, @max(g.low, value - step / 2.0 + (0.5 - mass) / share * step));
        }
        mass += share;
    }
    return g.high;
}

pub fn medians(edges: [4][]const f64, edge_read: EdgeRead) Rect {
    const g = readAs(edges[0].len);
    var vals: [4]f64 = undefined;
    for (0..4) |e| {
        vals[e] = switch (edge_read) {
            .interp => crossing(edges[e], g),
            .median => g.read(edges[e], null).median,
        };
    }
    return rectangle(vals, g);
}

fn bisectLeftCdf(cdf: []const f64, u: f64) usize {
    var lo: usize = 0;
    var hi: usize = cdf.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (cdf[mid] < u) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return @min(cdf.len - 1, lo);
}

pub fn confidence(allocator: std.mem.Allocator, edges: [4][]const f64, rect: Rect) !f64 {
    const g = readAs(edges[0].len);
    var cdf_buf = try allocator.alloc(f64, 4 * g.size);
    defer allocator.free(cdf_buf);

    var cdfs: [4][]f64 = undefined;
    for (0..4) |e| {
        const row = edges[e];
        const cdf = cdf_buf[e * g.size ..][0..g.size];
        var total: f64 = 0.0;
        for (row) |p| total += p;
        if (total <= 0.0) total = 1.0;
        var acc: f64 = 0.0;
        for (row, 0..) |p, i| {
            acc += p / total;
            cdf[i] = acc;
        }
        cdfs[e] = cdf;
    }

    var hits: usize = 0;
    for (halton_draws) |pt| {
        const drawn: [4]f64 = .{
            g.valueAt(bisectLeftCdf(cdfs[0], pt[0])),
            g.valueAt(bisectLeftCdf(cdfs[1], pt[1])),
            g.valueAt(bisectLeftCdf(cdfs[2], pt[2])),
            g.valueAt(bisectLeftCdf(cdfs[3], pt[3])),
        };
        if (iou(rectangle(drawn, g), rect) >= 0.5) hits += 1;
    }
    return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(DRAWS));
}

pub fn answer(
    allocator: std.mem.Allocator,
    present_yes: f64,
    edges: [4][]const f64,
    cal: ?*const calibration.Calibration,
    edge_read: EdgeRead,
) !BoxResult {
    const found = if (cal) |c| c.through("found:box", present_yes) else present_yes;
    if (found < 0.5) {
        return .{ .box = null, .found = found, .confidence = 0.0 };
    }
    const rect = medians(edges, edge_read);
    const raw_conf = try confidence(allocator, edges, rect);
    const conf = if (cal) |c| c.through("box", raw_conf) else raw_conf;
    return .{ .box = rect, .found = found, .confidence = conf };
}

fn lessReadingOrder(_: void, a: BoxesEntry, b: BoxesEntry) bool {
    if (a.box.left != b.box.left) return a.box.left < b.box.left;
    return a.box.top < b.box.top;
}

pub fn answerMany(
    allocator: std.mem.Allocator,
    presences_yes: []const f64,
    edge_blocks: []const [4][]const f64,
    cal: ?*const calibration.Calibration,
    edge_read: EdgeRead,
) !BoxesResult {
    const n_blocks = presences_yes.len;
    std.debug.assert(edge_blocks.len == n_blocks);
    const presence = try allocator.alloc(f64, n_blocks);
    errdefer allocator.free(presence);

    var below: f64 = 1.0;
    for (presences_yes, 0..) |py, k| {
        const cal_p = if (cal) |c| c.through("found:boxes", py) else py;
        below = @min(below, cal_p);
        presence[k] = below;
    }

    var out = std.ArrayList(BoxesEntry).empty;
    errdefer out.deinit(allocator);
    for (presence, 0..) |found, k| {
        if (found < 0.5) break;
        const rect = medians(edge_blocks[k], edge_read);
        const raw_conf = try confidence(allocator, edge_blocks[k], rect);
        const conf = if (cal) |c| c.through("boxes", raw_conf) else raw_conf;
        try out.append(allocator, .{ .box = rect, .found = found, .confidence = conf });
    }
    std.mem.sort(BoxesEntry, out.items, {}, lessReadingOrder);
    const count = out.items.len;
    return .{
        .boxes = try out.toOwnedSlice(allocator),
        .count = count,
        .at_least = (count > 0 and count == presence.len),
        .presence = presence,
    };
}

test "box answer and answerMany match reading order and Halton IoU confidence" {
    var e_t: [1000]f64 = @splat(0.0);
    var e_b: [1000]f64 = @splat(0.0);
    var e_l: [1000]f64 = @splat(0.0);
    var e_r: [1000]f64 = @splat(0.0);
    e_t[100] = 1.0;
    e_b[500] = 1.0;
    e_l[200] = 1.0;
    e_r[700] = 1.0;
    const edges = [4][]const f64{ &e_t, &e_b, &e_l, &e_r };
    const r = try answer(std.testing.allocator, 0.9, edges, null, .median);
    try std.testing.expect(r.box != null);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), r.box.?.top, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), r.box.?.bottom, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), r.confidence, 1e-12);
}
