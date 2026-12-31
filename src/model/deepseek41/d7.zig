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
