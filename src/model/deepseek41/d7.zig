//! Native KFD DSpine2 b8 speculative drafting (dynamic prompt & generation length).
//! The target model alone commits tokens; DSpine2 proposes up to 7 draft tokens.
const std = @import("std");

pub const WINDOW_ROWS: usize = 128;
pub const CAPTURED_SLOTS: usize = 648;
pub const MAX_DRAFT_TOKENS: usize = 7;

pub fn supported(prompt: usize, max_seq_len: usize) bool {
    return prompt >= WINDOW_ROWS and prompt < max_seq_len;
}

pub const Probe = struct {
    prompt_len: usize,
    emitted: usize = 0,
    anchor: u32 = 0,

    pub fn reset(self: *Probe, prompt_len: usize) void {
        self.* = .{ .prompt_len = prompt_len };
    }

    pub fn check(self: *Probe, offset: usize, id: u32) !void {
        if (self.emitted != offset) return error.InvalidD7;
        self.anchor = id;
        self.emitted += 1;
    }

    pub fn validateAnchor(self: Probe, offset: usize, id: u32) !void {
        if (self.emitted != offset + 1 or self.anchor != id) return error.InvalidD7;
    }
};

test "D7 rejects missing, stale and reordered anchors across unbounded generation" {
    var probe: Probe = .{ .prompt_len = 8192 };
    try std.testing.expectError(error.InvalidD7, probe.validateAnchor(0, 0));
    try probe.check(0, 42);
    try probe.validateAnchor(0, 42);
    try std.testing.expectError(error.InvalidD7, probe.check(0, 42));
    try std.testing.expectError(error.InvalidD7, probe.check(2, 44));
    try std.testing.expectError(error.InvalidD7, probe.validateAnchor(0, 43));
    try probe.check(1, 43);
    try std.testing.expectError(error.InvalidD7, probe.validateAnchor(0, 42));
    // Supports generation past the old 512-token cap and resets cleanly between requests.
    probe.reset(257);
    try probe.check(0, 99);
    try probe.validateAnchor(0, 99);
    for (1..1024) |i| {
        try probe.check(i, @intCast(i));
        try probe.validateAnchor(i, @intCast(i));
    }
}

test "D7 supports dynamic even and odd prompt lengths >= 128" {
    try std.testing.expect(!supported(127, 262144));
    try std.testing.expect(supported(128, 262144));
    try std.testing.expect(supported(257, 262144));
    try std.testing.expect(supported(54174, 262144));
    try std.testing.expect(supported(54175, 262144));
    try std.testing.expect(supported(200000, 262144));
    try std.testing.expect(!supported(262144, 262144));
}

test "D7 expert ranges have a unique owner and fit the kernel flag" {
    var next: u32 = 0;
    for (0..4) |rank| {
        const slice = @import("dspine_body.zig").ExpertSlice.forRank(rank);
        const flag = slice.packedRange();
        try std.testing.expectEqual(next, flag & 255);
        try std.testing.expectEqual(slice.count, flag >> 8);
        try std.testing.expect(slice.count > 0);
        next += slice.count;
    }
    try std.testing.expectEqual(@as(u32, 128), next);
}

pub const Draft = struct {
    ids: [MAX_DRAFT_TOKENS]u32,
    len: usize,
};

/// Preserve fixed drafting for old modules, non-ordered verification and
/// requests that did not explicitly choose a positive probability floor.
pub fn scoreDraft(ordered: bool, available: bool, floor: u8) bool {
    return ordered and available and floor > 0 and floor <= 100;
}

/// Strictly lossless continuation length cap: only ever shortens verification
/// within `[1..MAX_DRAFT_TOKENS]`, leaving all drafted token IDs untouched.
/// Pairs with `src/spec/adaptive_cost.zig`'s `selectColdCostCap`.
pub fn capDraftLen(len: usize, cost_cap: usize) usize {
    if (cost_cap == 0) return 1;
    const bounded = @min(len, @min(cost_cap, MAX_DRAFT_TOKENS));
    return @max(@as(usize, 1), bounded);
}

pub const Packet = extern struct {
    ids: [MAX_DRAFT_TOKENS]u32,
    probabilities: [MAX_DRAFT_TOKENS - 1]u32,

    pub fn draft(self: *const Packet, scored: bool, floor: u8) Draft {
        return .{ .ids = self.ids, .len = if (scored) confidentPrefix(self.probabilities, floor) else MAX_DRAFT_TOKENS };
    }

    pub fn draftWithCostCap(self: *const Packet, scored: bool, floor: u8, cost_cap: usize) Draft {
        const base = self.draft(scored, floor);
        return .{ .ids = base.ids, .len = capDraftLen(base.len, cost_cap) };
    }
};

test "D7 cost cap only shortens drafts and preserves all token IDs" {
    const expect = std.testing.expect;
    var packet = Packet{
        .ids = .{ 11, 22, 33, 44, 55, 66, 77 },
        .probabilities = .{ 65535, 65535, 65535, 9000, 50000, 40000 },
    };
    try expect(capDraftLen(7, 0) == 1);
    try expect(capDraftLen(7, 4) == 4);
    try expect(capDraftLen(3, 7) == 3);
    try expect(capDraftLen(7, 99) == MAX_DRAFT_TOKENS);
    // Floor cuts at 4; cost_cap=2 tightens to 2; IDs remain identical.
    const tighter = packet.draftWithCostCap(true, 20, 2);
    try expect(tighter.len == 2);
    try std.testing.expectEqualSlices(u32, &packet.ids, &tighter.ids);
    // Cost cap looser than floor never extends past the floor.
    const floor_bound = packet.draftWithCostCap(true, 20, 7);
    try expect(floor_bound.len == 4);
    try std.testing.expectEqualSlices(u32, &packet.ids, &floor_bound.ids);
    // Unscored draft keeps full 7 when cost_cap >= 7.
    try expect(packet.draftWithCostCap(false, 0, 7).len == 7);
}

test "D7 optional scored pick preserves fixed drafts and the first seven words" {
    const expect = std.testing.expect;
    try expect(@offsetOf(Packet, "probabilities") == 7 * @sizeOf(u32));
    try expect(@sizeOf(Packet) == 13 * @sizeOf(u32));
    try expect(!scoreDraft(false, true, 20));
    try expect(!scoreDraft(true, false, 20));
    try expect(!scoreDraft(true, true, 0));
    try expect(scoreDraft(true, true, 20));
    var packet = Packet{ .ids = .{ 1, 2, 3, 4, 5, 6, 7 }, .probabilities = undefined };
    try expect(packet.draft(false, 20).len == 7);
    packet.probabilities = .{ 65535, 65535, 9000, 50000, 40000, 10000 };
    const capped = packet.draft(true, 20);
    try expect(capped.len == 3);
    try std.testing.expectEqualSlices(u32, &packet.ids, &capped.ids);
}

/// Proposal zero always survives. The six corrected slots report their
/// conditional mass over the 1024 candidates on the shortlist.
/// A cutoff can only shorten verification. The target still decides every ID.
fn confidentPrefix(probabilities: [6]u32, floor: u8) usize {
    if (floor == 0) return 7;
    var pct: f64 = 100;
    for (probabilities, 1..) |q, k| {
        if (q > 65535) return k;
        pct *= @as(f64, @floatFromInt(q)) / 65535.0;
        if (pct < @as(f64, @floatFromInt(floor))) return k;
    }
    return 7;
}

test "D7 confidence cap always keeps the first draft and stops at the first weak suffix" {
    const expect = std.testing.expect;
    try expect(confidentPrefix(@splat(0), 0) == 7);
    try expect(confidentPrefix(@splat(65535), 100) == 7);
    try expect(confidentPrefix(@splat(0), 1) == 1);
    try expect(confidentPrefix(@splat(32768), 25) == 3);
    for (0..6) |i| {
        var q: [6]u32 = @splat(65535);
        q[i] = 65536;
        try expect(confidentPrefix(q, 1) == i + 1);
        q[i] = 6553;
        try expect(confidentPrefix(q, 10) == i + 1);
    }
}
