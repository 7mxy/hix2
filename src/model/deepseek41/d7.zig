//! Native KFD DSpine2 b8 speculative drafting (dynamic prompt & generation length).
//! The target model alone commits tokens; DSpine2 proposes up to 7 draft tokens.
const std = @import("std");

pub const WINDOW_ROWS: usize = 128;
pub const CAPTURED_SLOTS: usize = 648;
pub const MAX_DRAFT_TOKENS: usize = 7;

pub fn supported(prompt: usize, max_seq_len: usize) bool {
    return prompt >= WINDOW_ROWS and prompt < max_seq_len;
}

pub const Batch = struct {
    slots: usize,
    drafts: usize,
    ordered: bool,
};

/// The ordered verifier handles eight rows in total, including both anchors.
/// Mixed requests fall back to individual turns so one request cannot change
/// the verification order of another. The caller rotates after the last slot.
pub fn batchPlan(ready: usize, requested: usize, supported_pairs: bool, capacity: usize) ?Batch {
    if (ready < 2 or ready > 4) return null;
    if (requested != 0) {
        if (requested != ready or !supported_pairs or capacity < 8) return null;
        return .{ .slots = 2, .drafts = 3, .ordered = true };
    }
    const rows = @min(@as(usize, 6), capacity / ready);
    if (rows < 2) return null;
    return .{ .slots = ready, .drafts = rows - 1, .ordered = false };
}

test "D7 ordered pairs keep the eight-row bound and preserve default joint budgets" {
    const expect = std.testing.expect;
    try expect(batchPlan(1, 1, true, 24) == null);
    for (2..5) |n| {
        try expect(batchPlan(n, 1, true, 24) == null);
        try expect(batchPlan(n, n, false, 24) == null);
        try expect(batchPlan(n, n, true, 7) == null);
        const pair = batchPlan(n, n, true, 24).?;
        try expect(pair.ordered and pair.slots == 2 and pair.drafts == 3);
        for (12..25) |cap| {
            const normal = batchPlan(n, 0, false, cap).?;
            try expect(!normal.ordered and normal.slots == n and normal.drafts + 1 == @min(6, cap / n));
        }
    }
}

/// Only a decode immediately following a prefill can grant a second turn.
/// A second ordered pair covers every remaining slot in a four-slot service.
pub fn followUpPair(after_prefill: bool, ready: usize, plan: Batch) bool {
    return after_prefill and plan.ordered and ready > plan.slots;
}

test "D7 ordered pairs service the skipped slot before prefill without starving prompts" {
    const expect = std.testing.expect;
    for (2..5) |n| {
        const pair = batchPlan(n, n, true, 24).?;
        const normal = batchPlan(n, 0, true, 24).?;
        try expect(!followUpPair(true, n, normal));
        try expect(!followUpPair(false, n, pair));
        try expect(followUpPair(true, n, pair) == (n > 2));
        const turns: usize = if (followUpPair(true, n, pair)) 2 else 1;
        for (0..n) |start| {
            var covered: [4]bool = @splat(false);
            for (0..turns * pair.slots) |i| covered[(start + i) % n] = true;
            for (covered[0..n]) |seen| try expect(seen);
        }
    }
}

pub fn lastTargetRow(remaining_generation: usize, remaining_context: usize) bool {
    return @min(remaining_generation, remaining_context) <= 1;
}

test "D7 final target row cannot borrow another slot for a plain decode batch" {
    const expect = std.testing.expect;
    for (0..9) |rem| {
        try expect(lastTargetRow(rem, 65536) == (rem <= 1));
        try expect(lastTargetRow(std.math.maxInt(usize), rem) == (rem <= 1));
    }
    try expect(!lastTargetRow(2, 2));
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

pub const Packet = extern struct {
    ids: [MAX_DRAFT_TOKENS]u32,
    probabilities: [MAX_DRAFT_TOKENS - 1]u32,

    pub fn draft(self: *const Packet, scored: bool, floor: u8) Draft {
        return .{ .ids = self.ids, .len = if (scored) confidentPrefix(self.probabilities, floor) else MAX_DRAFT_TOKENS };
    }
};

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
