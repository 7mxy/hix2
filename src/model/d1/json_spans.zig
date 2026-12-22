//! Rendered-JSON string spans and RFC6901 pointer paths (`json_spans.py` parity).
const std = @import("std");

pub const StringPath = struct {
    start: usize,
    end: usize,
    path: []u8,
};

fn skipWs(text: []const u8, pos: usize) usize {
    var i = pos;
    while (i < text.len) : (i += 1) {
        switch (text[i]) {
            ' ', '\t', '\r', '\n' => {},
            else => break,
        }
    }
    return i;
}

fn scanStringRaw(text: []const u8, start: usize) !usize {
    if (start >= text.len or text[start] != '"') return error.InvalidJson;
    var i = start + 1;
    while (i < text.len) : (i += 1) {
        if (text[i] == '\\') {
            i += 1;
            if (i >= text.len) return error.InvalidJson;
            if (text[i] == 'u') {
                if (i + 4 >= text.len) return error.InvalidJson;
                i += 4;
            }
            continue;
        }
        if (text[i] == '"') return i + 1;
    }
    return error.InvalidJson;
}

fn scanScalarRaw(text: []const u8, start: usize) !usize {
    var i = start;
    while (i < text.len) : (i += 1) {
        switch (text[i]) {
            ' ', '\t', '\r', '\n', ',', '}', ']' => break,
            else => {},
        }
    }
    if (i == start) return error.InvalidJson;
    // Validate JSON primitive/number literal
    var parsed = try std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, text[start..i], .{});
    parsed.deinit();
    return i;
}

fn decodeStringSlice(allocator: std.mem.Allocator, quoted: []const u8) ![]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, quoted, .{});
    defer parsed.deinit();
    if (parsed.value != .string) return error.InvalidJson;
    return allocator.dupe(u8, parsed.value.string);
}

fn escapeJsonPointerSegment(allocator: std.mem.Allocator, seg: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (seg) |c| {
        if (c == '~') {
            try out.appendSlice(allocator, "~0");
        } else if (c == '/') {
            try out.appendSlice(allocator, "~1");
        } else {
            try out.append(allocator, c);
        }
    }
    return out.toOwnedSlice(allocator);
}

fn parseValue(
    allocator: std.mem.Allocator,
    text: []const u8,
    pos: usize,
    path: []const u8,
    out: *std.ArrayList(StringPath),
) anyerror!usize {
    const at = skipWs(text, pos);
    if (at >= text.len) return error.InvalidJson;

    if (text[at] == '{') {
        var cur = skipWs(text, at + 1);
        while (cur < text.len and text[cur] != '}') {
            const key_end = try scanStringRaw(text, cur);
            const key_dec = try decodeStringSlice(allocator, text[cur..key_end]);
            defer allocator.free(key_dec);
            const esc = try escapeJsonPointerSegment(allocator, key_dec);
            defer allocator.free(esc);

            cur = skipWs(text, key_end);
            if (cur >= text.len or text[cur] != ':') return error.InvalidJson;
            const child_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ path, esc });
            defer allocator.free(child_path);

            cur = skipWs(text, try parseValue(allocator, text, cur + 1, child_path, out));
            if (cur < text.len and text[cur] == ',') {
                cur = skipWs(text, cur + 1);
            } else if (cur >= text.len or text[cur] != '}') {
                return error.InvalidJson;
            }
        }
        if (cur >= text.len or text[cur] != '}') return error.InvalidJson;
        return cur + 1;
    }

    if (text[at] == '[') {
        var cur = skipWs(text, at + 1);
        var idx: usize = 0;
        while (cur < text.len and text[cur] != ']') {
            const child_path = try std.fmt.allocPrint(allocator, "{s}/{d}", .{ path, idx });
            defer allocator.free(child_path);
            cur = skipWs(text, try parseValue(allocator, text, cur, child_path, out));
            idx += 1;
            if (cur < text.len and text[cur] == ',') {
                cur = skipWs(text, cur + 1);
            } else if (cur >= text.len or text[cur] != ']') {
                return error.InvalidJson;
            }
        }
        if (cur >= text.len or text[cur] != ']') return error.InvalidJson;
        return cur + 1;
    }

    if (text[at] == '"') {
        const end = try scanStringRaw(text, at);
        const p_copy = try allocator.dupe(u8, path);
        errdefer allocator.free(p_copy);
        try out.append(allocator, .{ .start = at + 1, .end = end - 1, .path = p_copy });
        return end;
    }

    return try scanScalarRaw(text, at);
}

pub fn deinitStringPaths(allocator: std.mem.Allocator, paths: []StringPath) void {
    for (paths) |sp| allocator.free(sp.path);
    allocator.free(paths);
}

/// String-value byte spans in rendered JSON, excluding quotes; paths use RFC6901 escaping.
pub fn stringPaths(allocator: std.mem.Allocator, text: []const u8) ![]StringPath {
    var list = std.ArrayList(StringPath).empty;
    errdefer {
        for (list.items) |sp| allocator.free(sp.path);
        list.deinit(allocator);
    }
    const end = try parseValue(allocator, text, 0, "", &list);
    if (skipWs(text, end) != text.len) return error.InvalidJson;
    return list.toOwnedSlice(allocator);
}

/// A slice of a rendered JSON string as the characters it encodes (unchanged when it cuts an escape).
pub fn jsonText(allocator: std.mem.Allocator, escaped: []const u8) ![]u8 {
    const quoted = try std.fmt.allocPrint(allocator, "\"{s}\"", .{escaped});
    defer allocator.free(quoted);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, quoted, .{}) catch {
        return allocator.dupe(u8, escaped);
    };
    defer parsed.deinit();
    if (parsed.value == .string) {
        return allocator.dupe(u8, parsed.value.string);
    }
    return allocator.dupe(u8, escaped);
}

test "stringPaths captures RFC6901 keys and array indices" {
    const doc =
        \\{
        \\  "a/b~c": "hello \"world\"",
        \\  "items": [{"name": "alpha"}, {"count": 3}]
        \\}
    ;
    const paths = try stringPaths(std.testing.allocator, doc);
    defer deinitStringPaths(std.testing.allocator, paths);

    try std.testing.expectEqual(@as(usize, 2), paths.len);
    try std.testing.expectEqualStrings("/a~1b~0c", paths[0].path);
    const s0 = try jsonText(std.testing.allocator, doc[paths[0].start..paths[0].end]);
    defer std.testing.allocator.free(s0);
    try std.testing.expectEqualStrings("hello \"world\"", s0);

    try std.testing.expectEqualStrings("/items/0/name", paths[1].path);
    try std.testing.expectEqualStrings("alpha", doc[paths[1].start..paths[1].end]);

    // Cut escape falls back verbatim
    const cut = try jsonText(std.testing.allocator, "abc\\");
    defer std.testing.allocator.free(cut);
    try std.testing.expectEqualStrings("abc\\", cut);
}
