//! Experimental single-request DSpine2 b8 drafting. The target alone commits tokens.
const std = @import("std");

pub fn supported(prompt: usize, limit: usize) bool {
    return prompt >= 4096 and prompt <= 131072 and prompt % 2 == 0 and limit > 0 and limit <= 512;
}

pub const Probe = struct {
    prompt_len: usize,
    emitted: usize = 0,
    anchor: u32 = 0,

    pub fn check(self: *Probe, offset: usize, id: u32) !void {
        if (offset >= 512 or self.emitted != offset) return error.InvalidD7;
        self.anchor = id;
        self.emitted += 1;
    }

    pub fn validateAnchor(self: Probe, offset: usize, id: u32) !void {
        if (offset >= 512 or self.emitted != offset + 1 or self.anchor != id) return error.InvalidD7;
    }
};

test "D7 rejects missing, stale and reordered anchors" {
    var probe: Probe = .{ .prompt_len = 8192 };
    try std.testing.expectError(error.InvalidD7, probe.validateAnchor(0, 0));
    try probe.check(0, 42);
    try probe.validateAnchor(0, 42);
    try std.testing.expectError(error.InvalidD7, probe.check(0, 42));
    try std.testing.expectError(error.InvalidD7, probe.check(2, 44));
    try std.testing.expectError(error.InvalidD7, probe.validateAnchor(0, 43));
    try probe.check(1, 43);
    try std.testing.expectError(error.InvalidD7, probe.validateAnchor(0, 42));
}

test "D7 window bounds" {
    try std.testing.expect(supported(54174, 512));
    try std.testing.expect(!supported(54175, 512));
    try std.testing.expect(!supported(4094, 10));
    try std.testing.expect(!supported(65536, 513));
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
