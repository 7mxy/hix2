const std = @import("std");

pub const think_open = "[THINK]";
pub const think_close = "[/THINK]";
pub const tool_call_marker = "[TOOL_CALLS]";

pub const SegmentKind = enum {
    content,
    reasoning,
};

pub const Segment = struct {
    kind: SegmentKind,
    /// Owned by `Output`.
    text: []u8,
};

pub const Output = struct {
    segments: []Segment = &.{},

    pub fn deinit(self: *Output, allocator: std.mem.Allocator) void {
        for (self.segments) |segment| allocator.free(segment.text);
        if (self.segments.len > 0) allocator.free(self.segments);
        self.segments = &.{};
    }
};

const MarkerKind = enum {
    think_open,
    think_close,
    tool_calls,
};

const Marker = struct {
    index: usize,
    len: usize,
    kind: MarkerKind,
};

/// Incremental parser for Mistral's native output envelope.
///
/// The model opens reasoning itself, so the initial state is content. Think
/// markers are consumed rather than exposed to clients. `[TOOL_CALLS]` also
/// ends reasoning and is forwarded as content so the native tool parser can
/// consume it. Incomplete markers are retained until the next decoded piece;
/// `finish` releases a trailing partial marker as literal text.
pub const Parser = struct {
    allocator: std.mem.Allocator,
    enabled: bool,
    think_open_marker: []const u8 = think_open,
    think_close_marker: []const u8 = think_close,
    tool_open_marker: []const u8 = tool_call_marker,
    extra_tool_markers: []const []const u8 = &.{},
    in_reasoning: bool = false,
    saw_reasoning: bool = false,
    tool_calls_started: bool = false,
    tools_enabled: bool = true,
    pending: std.ArrayList(u8) = .empty,

    pub fn init(allocator: std.mem.Allocator, enabled: bool) Parser {
        return .{ .allocator = allocator, .enabled = enabled };
    }

    pub fn initWithMarkers(
        allocator: std.mem.Allocator,
        enabled: bool,
        think_open_marker: []const u8,
        think_close_marker: []const u8,
        tool_open_marker: []const u8,
        extra_tool_markers: []const []const u8,
    ) Parser {
        return .{
            .allocator = allocator,
            .enabled = enabled,
            .think_open_marker = think_open_marker,
            .think_close_marker = think_close_marker,
            .tool_open_marker = tool_open_marker,
            .extra_tool_markers = extra_tool_markers,
        };
    }

    pub fn deinit(self: *Parser) void {
        self.pending.deinit(self.allocator);
        self.pending = .empty;
    }

    pub fn reset(self: *Parser) void {
        self.pending.clearRetainingCapacity();
        self.in_reasoning = false;
        self.saw_reasoning = false;
        self.tool_calls_started = false;
    }

    pub fn hasReasoning(self: *const Parser) bool {
        return self.saw_reasoning;
    }

    pub fn startInReasoning(self: *Parser) void {
        self.in_reasoning = true;
        self.saw_reasoning = true;
    }

    fn appendSegment(
        segments: *std.ArrayList(Segment),
        allocator: std.mem.Allocator,
        kind: SegmentKind,
        text: []const u8,
    ) !void {
        if (text.len == 0) return;
        const owned = try allocator.dupe(u8, text);
        errdefer allocator.free(owned);
        try segments.append(allocator, .{ .kind = kind, .text = owned });
    }

    fn markerAt(self: *const Parser, text: []const u8) ?Marker {
        var found: ?Marker = null;
        if (std.mem.indexOf(u8, text, self.think_open_marker)) |index| {
            found = .{ .index = index, .len = self.think_open_marker.len, .kind = .think_open };
        }
        if (std.mem.indexOf(u8, text, self.think_close_marker)) |index| {
            if (found == null or index < found.?.index) found = .{ .index = index, .len = self.think_close_marker.len, .kind = .think_close };
        }
        if (self.tools_enabled) {
            if (std.mem.indexOf(u8, text, self.tool_open_marker)) |index| {
                if (found == null or index < found.?.index) found = .{ .index = index, .len = self.tool_open_marker.len, .kind = .tool_calls };
            }
            for (self.extra_tool_markers) |extra| {
                if (std.mem.indexOf(u8, text, extra)) |index| {
                    if (found == null or index < found.?.index) found = .{ .index = index, .len = extra.len, .kind = .tool_calls };
                }
            }
        }
        return found;
    }

    /// Length of the longest suffix which could become a marker when more
    /// input arrives. Full markers are handled by `markerAt` before this call.
    fn partialMarkerSuffixLen(self: *const Parser, text: []const u8) usize {
        var best: usize = 0;
        const base = [_][]const u8{ self.think_open_marker, self.think_close_marker, self.tool_open_marker };
        const count: usize = if (self.tools_enabled) base.len else 2;
        for (base[0..count]) |marker| {
            if (marker.len <= 1) continue;
            const max_len = @min(marker.len - 1, text.len);
            var len = max_len;
            while (len > 0) : (len -= 1) {
                if (std.mem.eql(u8, text[text.len - len ..], marker[0..len])) {
                    best = @max(best, len);
                    break;
                }
                if (len == 1) break;
            }
        }
        if (self.tools_enabled) {
            for (self.extra_tool_markers) |marker| {
                if (marker.len <= 1) continue;
                const max_len = @min(marker.len - 1, text.len);
                var len = max_len;
                while (len > 0) : (len -= 1) {
                    if (std.mem.eql(u8, text[text.len - len ..], marker[0..len])) {
                        best = @max(best, len);
                        break;
                    }
                    if (len == 1) break;
                }
            }
        }
        return best;
    }

    fn compactPending(self: *Parser, consumed: usize) void {
        if (consumed == 0) return;
        const remaining = self.pending.items.len - consumed;
        if (remaining > 0) {
            std.mem.copyForwards(u8, self.pending.items[0..remaining], self.pending.items[consumed..]);
        }
        self.pending.shrinkRetainingCapacity(remaining);
    }

    fn pushInternal(self: *Parser, text: []const u8, final: bool) !Output {
        var segments: std.ArrayList(Segment) = .empty;
        errdefer {
            for (segments.items) |segment| self.allocator.free(segment.text);
            segments.deinit(self.allocator);
        }

        if (!self.enabled) {
            try appendSegment(&segments, self.allocator, .content, text);
            return .{ .segments = try segments.toOwnedSlice(self.allocator) };
        }

        try self.pending.appendSlice(self.allocator, text);

        // Once a tool call starts, all remaining bytes belong to the native
        // tool parser. In particular, marker-like text inside JSON arguments
        // must not be interpreted as reasoning markup.
        if (self.tool_calls_started) {
            try appendSegment(&segments, self.allocator, .content, self.pending.items);
            self.pending.clearRetainingCapacity();
            return .{ .segments = try segments.toOwnedSlice(self.allocator) };
        }

        var consumed: usize = 0;
        while (consumed < self.pending.items.len) {
            const remaining = self.pending.items[consumed..];
            if (self.markerAt(remaining)) |marker| {
                try appendSegment(&segments, self.allocator, if (self.in_reasoning) .reasoning else .content, remaining[0..marker.index]);
                const len = marker.len;
                if (marker.kind == .tool_calls) {
                    // Close any open reasoning block and forward the complete
                    // tool envelope, including its arguments, unchanged.
                    self.in_reasoning = false;
                    self.tool_calls_started = true;
                    try appendSegment(&segments, self.allocator, .content, remaining[marker.index .. marker.index + len]);
                    const after_marker = marker.index + len;
                    if (after_marker < remaining.len) {
                        try appendSegment(&segments, self.allocator, .content, remaining[after_marker..]);
                    }
                    consumed = self.pending.items.len;
                    break;
                }

                consumed += marker.index + len;
                if (marker.kind == .think_open) {
                    // A repeated opener is absorbed while already reasoning.
                    self.in_reasoning = true;
                    self.saw_reasoning = true;
                } else if (self.in_reasoning) {
                    self.in_reasoning = false;
                }
                // A stray closing marker in content is absorbed as well.
                continue;
            }

            const keep = if (final) 0 else self.partialMarkerSuffixLen(remaining);
            const safe_len = remaining.len - keep;
            if (safe_len > 0) {
                try appendSegment(&segments, self.allocator, if (self.in_reasoning) .reasoning else .content, remaining[0..safe_len]);
                consumed += safe_len;
            }
            break;
        }
        self.compactPending(consumed);
        return .{ .segments = try segments.toOwnedSlice(self.allocator) };
    }

    pub fn push(self: *Parser, text: []const u8) !Output {
        return self.pushInternal(text, false);
    }

    pub fn finish(self: *Parser) !Output {
        return self.pushInternal("", true);
    }
};

test "Mistral reasoning parser splits markers and preserves content" {
    const allocator = std.testing.allocator;
    var parser = Parser.init(allocator, true);
    defer parser.deinit();

    var out = try parser.push("before[THINK]why[/THINK]after");
    defer out.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), out.segments.len);
    try std.testing.expectEqual(SegmentKind.content, out.segments[0].kind);
    try std.testing.expectEqualStrings("before", out.segments[0].text);
    try std.testing.expectEqual(SegmentKind.reasoning, out.segments[1].kind);
    try std.testing.expectEqualStrings("why", out.segments[1].text);
    try std.testing.expectEqual(SegmentKind.content, out.segments[2].kind);
    try std.testing.expectEqualStrings("after", out.segments[2].text);
    try std.testing.expect(parser.hasReasoning());
}

test "Mistral reasoning parser handles split and incomplete markers" {
    const allocator = std.testing.allocator;
    var parser = Parser.init(allocator, true);
    defer parser.deinit();

    var first = try parser.push("[THI");
    defer first.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), first.segments.len);

    var second = try parser.push("NK]think");
    defer second.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), second.segments.len);
    try std.testing.expectEqual(SegmentKind.reasoning, second.segments[0].kind);
    try std.testing.expectEqualStrings("think", second.segments[0].text);

    var third = try parser.push("[/THI");
    defer third.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), third.segments.len);

    var fourth = try parser.push("NK]42");
    defer fourth.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), fourth.segments.len);
    try std.testing.expectEqual(SegmentKind.content, fourth.segments[0].kind);
    try std.testing.expectEqualStrings("42", fourth.segments[0].text);

    var fifth = try parser.push("[THINK]unfinished");
    defer fifth.deinit(allocator);
    try std.testing.expectEqual(SegmentKind.reasoning, fifth.segments[0].kind);
    try std.testing.expectEqualStrings("unfinished", fifth.segments[0].text);
    var final = try parser.finish();
    defer final.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), final.segments.len);
}

test "Mistral reasoning parser absorbs duplicate and stray markers" {
    const allocator = std.testing.allocator;
    var parser = Parser.init(allocator, true);
    defer parser.deinit();

    var out = try parser.push("a[/THINK]b[THINK]c[THINK]d[/THINK]e");
    defer out.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 5), out.segments.len);
    try std.testing.expectEqualStrings("a", out.segments[0].text);
    try std.testing.expectEqualStrings("b", out.segments[1].text);
    try std.testing.expectEqualStrings("c", out.segments[2].text);
    try std.testing.expectEqualStrings("d", out.segments[3].text);
    try std.testing.expectEqualStrings("e", out.segments[4].text);
}

test "Mistral reasoning parser final flush keeps partial marker text" {
    const allocator = std.testing.allocator;
    var parser = Parser.init(allocator, true);
    defer parser.deinit();

    var out = try parser.push("abc[THI");
    defer out.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), out.segments.len);
    try std.testing.expectEqualStrings("abc", out.segments[0].text);
    var final = try parser.finish();
    defer final.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), final.segments.len);
    try std.testing.expectEqual(SegmentKind.content, final.segments[0].kind);
    try std.testing.expectEqualStrings("[THI", final.segments[0].text);
}

test "Mistral reasoning parser forwards tool calls without parsing marker-like arguments" {
    const allocator = std.testing.allocator;
    var parser = Parser.init(allocator, true);
    defer parser.deinit();

    var out = try parser.push("[THINK]check[TOOL_CALLS]get_weather[ARGS]{\"text\":\"[THINK]\"}");
    defer out.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), out.segments.len);
    try std.testing.expectEqual(SegmentKind.reasoning, out.segments[0].kind);
    try std.testing.expectEqualStrings("check", out.segments[0].text);
    try std.testing.expectEqual(SegmentKind.content, out.segments[1].kind);
    try std.testing.expectEqualStrings(tool_call_marker, out.segments[1].text);
    try std.testing.expectEqualStrings("get_weather[ARGS]{\"text\":\"[THINK]\"}", out.segments[2].text);

    var next = try parser.push("[THINK]still arguments");
    defer next.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), next.segments.len);
    try std.testing.expectEqualStrings("[THINK]still arguments", next.segments[0].text);
}
