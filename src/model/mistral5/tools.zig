//! Native Mistral 5 (Tekken v15) tool-calling protocol helpers.
//!
//! Mistral 5 renders tool definitions as `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`
//! and emits calls as `[TOOL_CALLS]name[ARGS]{...}`.  The parser in this file
//! deliberately works on the decoded output, rather than on token IDs: Tekken
//! can emit a control token or the same bytes as ordinary text tokens.

const std = @import("std");

pub const available_tools_marker = "[AVAILABLE_TOOLS]";
pub const available_tools_end_marker = "[/AVAILABLE_TOOLS]";
pub const tool_call_marker = "[TOOL_CALLS]";
pub const args_marker = "[ARGS]";

fn appendJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
            // Added-token matching is byte-based, even inside JSON strings.
            // Escape the two possible control-token introducers while keeping
            // the JSON value semantically identical.
            '[' => try out.appendSlice(allocator, "\\u005B"),
            '<' => try out.appendSlice(allocator, "\\u003C"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c});
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

/// Append a `std.json.Value` without depending on a particular Zig std.json
/// serialization API version. Object iteration order is retained.
pub fn appendJsonValue(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: std.json.Value) !void {
    switch (value) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{i}));
        },
        .float => |f| {
            var buf: [128]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{f}));
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try appendJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i != 0) try out.append(allocator, ',');
                try appendJsonValue(allocator, out, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var i: usize = 0;
            while (it.next()) |entry| : (i += 1) {
                if (i != 0) try out.append(allocator, ',');
                try appendJsonString(allocator, out, entry.key_ptr.*);
                try out.append(allocator, ':');
                try appendJsonValue(allocator, out, entry.value_ptr.*);
            }
            try out.append(allocator, '}');
        },
    }
}

fn isJsonWhitespace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn isValidFunctionName(name: []const u8) bool {
    if (name.len == 0) return false;
    for (name) |c| {
        const alpha_numeric = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9');
        if (!alpha_numeric and c != '_' and c != '-') return false;
    }
    return true;
}

/// Return the end of one JSON object/array, respecting nested values and
/// strings. The returned index is relative to `bytes` and includes the closing
/// bracket. Tool arguments are objects in the OpenAI API, but accepting arrays
/// here also makes the parser tolerant of custom function schemas.
fn jsonValueEnd(bytes: []const u8) ?usize {
    var start: usize = 0;
    while (start < bytes.len and isJsonWhitespace(bytes[start])) start += 1;
    if (start >= bytes.len) return null;
    if (bytes[start] != '{' and bytes[start] != '[') return null;

    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    var i = start;
    while (i < bytes.len) : (i += 1) {
        const c = bytes[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '{', '[' => depth += 1,
            '}', ']' => {
                if (depth == 0) return null;
                depth -= 1;
                if (depth == 0) return i + 1;
            },
            else => {},
        }
    }
    return null;
}

fn makeToolCallId(allocator: std.mem.Allocator, req_id: u64, index: usize) ![]u8 {
    // Mistral tool-call IDs are nine alphanumeric characters. Keep them
    // deterministic for reproducible responses and tests.
    const hex = "0123456789abcdef";
    var value = req_id *% 16 +% @as(u64, @intCast(index));
    var buf: [9]u8 = undefined;
    buf[0] = 'm';
    buf[1] = '5';
    var i: usize = buf.len;
    while (i > 2) {
        i -= 1;
        buf[i] = hex[@intCast(value & 0xf)];
        value >>= 4;
    }
    return allocator.dupe(u8, &buf);
}

pub const ToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

    pub fn deinit(self: *ToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments);
    }
};

pub const ParsedOutput = struct {
    content: []u8,
    calls: []ToolCall,

    pub fn deinit(self: *ParsedOutput, allocator: std.mem.Allocator) void {
        for (self.calls) |*call| call.deinit(allocator);
        allocator.free(self.calls);
        allocator.free(self.content);
    }
};

fn parseOutputFallible(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    const first_marker = std.mem.indexOf(u8, raw, tool_call_marker) orelse {
        const content = try allocator.dupe(u8, raw);
        errdefer allocator.free(content);
        var no_calls = std.ArrayList(ToolCall).empty;
        errdefer no_calls.deinit(allocator);
        return .{ .content = content, .calls = try no_calls.toOwnedSlice(allocator) };
    };

    const content = try allocator.dupe(u8, raw[0..first_marker]);
    errdefer allocator.free(content);
    var calls = std.ArrayList(ToolCall).empty;
    errdefer {
        for (calls.items) |*call| call.deinit(allocator);
        calls.deinit(allocator);
    }

    var cursor = first_marker;
    while (true) {
        if (!std.mem.startsWith(u8, raw[cursor..], tool_call_marker)) return error.InvalidToolCall;
        cursor += tool_call_marker.len;

        const next_call = std.mem.indexOfPos(u8, raw, cursor, tool_call_marker);
        const args_pos = std.mem.indexOfPos(u8, raw, cursor, args_marker) orelse return error.InvalidToolCall;
        if (next_call != null and next_call.? < args_pos) return error.InvalidToolCall;
        if (args_pos == cursor) return error.InvalidToolCall;
        const name = raw[cursor..args_pos];
        if (!isValidFunctionName(name)) return error.InvalidToolCall;
        cursor = args_pos + args_marker.len;
        while (cursor < raw.len and isJsonWhitespace(raw[cursor])) cursor += 1;

        const args_len = jsonValueEnd(raw[cursor..]) orelse return error.InvalidToolCall;
        const arguments = raw[cursor .. cursor + args_len];
        var parse_arena = std.heap.ArenaAllocator.init(allocator);
        defer parse_arena.deinit();
        const parsed_args = std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), arguments, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidToolCall,
        };
        parsed_args.deinit();

        {
            const id = try makeToolCallId(allocator, req_id, calls.items.len);
            errdefer allocator.free(id);
            const owned_name = try allocator.dupe(u8, name);
            errdefer allocator.free(owned_name);
            const owned_arguments = try allocator.dupe(u8, arguments);
            errdefer allocator.free(owned_arguments);
            try calls.append(allocator, .{
                .id = id,
                .name = owned_name,
                .arguments = owned_arguments,
            });
        }

        cursor += args_len;
        while (cursor < raw.len and isJsonWhitespace(raw[cursor])) cursor += 1;
        if (cursor == raw.len) break;
        if (!std.mem.startsWith(u8, raw[cursor..], tool_call_marker)) return error.InvalidToolCall;
    }

    return .{ .content = content, .calls = try calls.toOwnedSlice(allocator) };
}

/// Parse a complete Mistral 5 response. Malformed tool payloads are treated as
/// ordinary text instead of failing the HTTP request; valid calls are returned
/// as OpenAI-compatible function calls with deterministic IDs.
pub fn parseOutput(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    return parseOutputFallible(allocator, req_id, raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => blk: {
            const content = try allocator.dupe(u8, raw);
            errdefer allocator.free(content);
            const calls = try allocator.alloc(ToolCall, 0);
            break :blk ParsedOutput{ .content = content, .calls = calls };
        },
    };
}

/// Incremental content filter used by streaming HTTP responses. It holds back
/// only a possible marker prefix, so ordinary Mistral 5 text still streams
/// incrementally. Once a tool-call marker is seen, payload bytes are withheld
/// until the complete response can be parsed into structured calls.
pub const StreamParser = struct {
    raw: std.ArrayList(u8) = .empty,
    emitted: usize = 0,
    scan_pos: usize = 0,
    in_tool_calls: bool = false,
    /// Non-streaming responses need the complete input for final formatting.
    /// Streaming responses can discard emitted prefixes instead.
    preserve_raw: bool = true,
    tools_enabled: bool = true,
    last_content: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *StreamParser, allocator: std.mem.Allocator) void {
        self.raw.deinit(allocator);
        self.last_content.deinit(allocator);
    }

    fn discardPrefix(self: *StreamParser, consumed: usize) void {
        if (consumed == 0) return;
        const remaining = self.raw.items.len - consumed;
        if (remaining > 0) {
            std.mem.copyForwards(u8, self.raw.items[0..remaining], self.raw.items[consumed..]);
        }
        self.raw.shrinkRetainingCapacity(remaining);
        self.emitted = 0;
    }

    fn pushCompact(self: *StreamParser, allocator: std.mem.Allocator, piece: []const u8) ![]const u8 {
        try self.raw.appendSlice(allocator, piece);
        self.last_content.clearRetainingCapacity();
        if (self.in_tool_calls) return self.raw.items[self.raw.items.len..];

        if (std.mem.indexOf(u8, self.raw.items, tool_call_marker)) |marker_pos| {
            try self.last_content.appendSlice(allocator, self.raw.items[0..marker_pos]);
            self.discardPrefix(marker_pos);
            self.in_tool_calls = true;
            return self.last_content.items;
        }

        // Keep only a possible marker prefix and the current tool payload.
        // `last_content` owns the returned slice independently of raw compaction.
        const max_hold = @min(tool_call_marker.len - 1, self.raw.items.len);
        var hold = max_hold;
        var content_end = self.raw.items.len;
        while (hold > 0) : (hold -= 1) {
            if (std.mem.eql(u8, self.raw.items[self.raw.items.len - hold ..], tool_call_marker[0..hold])) {
                content_end = self.raw.items.len - hold;
                break;
            }
        }
        if (content_end > 0) try self.last_content.appendSlice(allocator, self.raw.items[0..content_end]);
        self.discardPrefix(content_end);
        return self.last_content.items;
    }

    pub fn push(self: *StreamParser, allocator: std.mem.Allocator, piece: []const u8) ![]const u8 {
        if (!self.tools_enabled) {
            if (self.preserve_raw) {
                try self.raw.appendSlice(allocator, piece);
                self.emitted = self.raw.items.len;
                return piece;
            }
            self.last_content.clearRetainingCapacity();
            try self.last_content.appendSlice(allocator, piece);
            return self.last_content.items;
        }
        if (!self.preserve_raw) return self.pushCompact(allocator, piece);

        try self.raw.appendSlice(allocator, piece);
        if (self.in_tool_calls) return self.raw.items[self.raw.items.len..];

        if (std.mem.indexOfPos(u8, self.raw.items, self.scan_pos, tool_call_marker)) |marker_pos| {
            self.in_tool_calls = true;
            const content_end = marker_pos;
            const content = self.raw.items[self.emitted..content_end];
            self.emitted = content_end;
            return content;
        }

        // Do not emit a suffix which could become `[TOOL_CALLS]` when the next
        // token arrives. This also handles markers split across token pieces.
        const max_hold = @min(tool_call_marker.len - 1, self.raw.items.len);
        var hold = max_hold;
        var content_end = self.raw.items.len;
        while (hold > 0) : (hold -= 1) {
            if (std.mem.eql(u8, self.raw.items[self.raw.items.len - hold ..], tool_call_marker[0..hold])) {
                content_end = self.raw.items.len - hold;
                break;
            }
        }
        const content = self.raw.items[self.emitted..content_end];
        self.emitted = content_end;
        // Only a suffix shorter than a full marker can participate in a future
        // match. Earlier bytes have already been searched.
        self.scan_pos = self.raw.items.len -| (tool_call_marker.len - 1);
        return content;
    }

    pub fn finishContent(self: *const StreamParser) []const u8 {
        return self.raw.items[self.emitted..];
    }
};

/// Render the tool definitions expected by the Mistral 5 chat template. The
/// template keeps only type/function/name/description/parameters and supplies
/// empty defaults for omitted description/parameters.
pub fn appendAvailableTools(allocator: std.mem.Allocator, out: *std.ArrayList(u8), tools: std.json.Value) !void {
    if (tools == .null) return;
    if (tools != .array) return error.InvalidJsonBody;
    if (tools.array.items.len == 0) return;
    try out.appendSlice(allocator, available_tools_marker);
    try out.append(allocator, '[');
    for (tools.array.items, 0..) |tool, i| {
        if (i != 0) try out.append(allocator, ',');
        if (tool != .object) return error.InvalidJsonBody;
        const function_value = tool.object.get("function") orelse return error.InvalidJsonBody;
        if (function_value != .object) return error.InvalidJsonBody;
        const name_value = function_value.object.get("name") orelse return error.InvalidJsonBody;
        if (name_value != .string or !isValidFunctionName(name_value.string)) return error.InvalidJsonBody;
        const type_value = tool.object.get("type");
        if (type_value != null and type_value.? != .string) return error.InvalidJsonBody;

        try out.appendSlice(allocator, "{\"type\":");
        if (type_value) |tv| {
            try appendJsonString(allocator, out, tv.string);
        } else {
            try appendJsonString(allocator, out, "function");
        }
        try out.appendSlice(allocator, ",\"function\":{\"name\":");
        try appendJsonString(allocator, out, name_value.string);
        try out.appendSlice(allocator, ",\"description\":");
        if (function_value.object.get("description")) |description| {
            if (description != .string) return error.InvalidJsonBody;
            try appendJsonString(allocator, out, description.string);
        } else {
            try appendJsonString(allocator, out, "");
        }
        try out.appendSlice(allocator, ",\"parameters\":");
        if (function_value.object.get("parameters")) |parameters| {
            try appendJsonValue(allocator, out, parameters);
        } else {
            try out.appendSlice(allocator, "{}");
        }
        try out.appendSlice(allocator, "}}");
    }
    try out.appendSlice(allocator, "]");
    try out.appendSlice(allocator, available_tools_end_marker);
}

/// Render assistant `tool_calls` history in the native Mistral 5 format.
pub fn appendToolCallHistory(allocator: std.mem.Allocator, out: *std.ArrayList(u8), tool_calls: std.json.Value) !void {
    if (tool_calls == .null) return;
    if (tool_calls != .array) return error.InvalidJsonBody;
    for (tool_calls.array.items) |call| {
        if (call != .object) return error.InvalidJsonBody;
        const function_value = call.object.get("function") orelse return error.InvalidJsonBody;
        if (function_value != .object) return error.InvalidJsonBody;
        const name_value = function_value.object.get("name") orelse return error.InvalidJsonBody;
        if (name_value != .string or !isValidFunctionName(name_value.string)) return error.InvalidJsonBody;
        try out.appendSlice(allocator, tool_call_marker);
        try out.appendSlice(allocator, name_value.string);
        try out.appendSlice(allocator, args_marker);
        if (function_value.object.get("arguments")) |arguments| {
            if (arguments == .string) {
                if (arguments.string.len == 0) {
                    try out.appendSlice(allocator, "{}");
                } else {
                    var parsed = std.json.parseFromSlice(std.json.Value, allocator, arguments.string, .{ .parse_numbers = false }) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidJsonBody,
                    };
                    defer parsed.deinit();
                    if (parsed.value != .object and parsed.value != .array) return error.InvalidJsonBody;
                    try appendJsonValue(allocator, out, parsed.value);
                }
            } else {
                if (arguments != .object and arguments != .array) return error.InvalidJsonBody;
                try appendJsonValue(allocator, out, arguments);
            }
        } else {
            try out.appendSlice(allocator, "{}");
        }
    }
}

test "Mistral5 native tool output parses multiple calls and nested arguments" {
    const allocator = std.testing.allocator;
    const raw = "I will check.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"nested\":{\"text\":\"[TOOL_CALLS]\"}}[TOOL_CALLS]get_time[ARGS]{\"zone\":\"UTC\"}";
    var parsed = try parseOutput(allocator, 42, raw);
    defer parsed.deinit(allocator);
    try std.testing.expectEqualStrings("I will check.", parsed.content);
    try std.testing.expectEqual(@as(usize, 2), parsed.calls.len);
    try std.testing.expectEqualStrings("get_weather", parsed.calls[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\",\"nested\":{\"text\":\"[TOOL_CALLS]\"}}", parsed.calls[0].arguments);
    try std.testing.expectEqualStrings("get_time", parsed.calls[1].name);
    try std.testing.expectEqual(@as(usize, 9), parsed.calls[0].id.len);
}

test "Mistral5 stream parser holds split control markers and preserves text" {
    const allocator = std.testing.allocator;
    var stream = StreamParser{};
    defer stream.deinit(allocator);
    var content = std.ArrayList(u8).empty;
    defer content.deinit(allocator);
    const pieces = [_][]const u8{ "Hello ", "[TOOL", "_CALLS]get_weather[ARGS]{\"city\":", "\"Paris\"}" };
    for (pieces) |piece| {
        const out = try stream.push(allocator, piece);
        try content.appendSlice(allocator, out);
    }
    try std.testing.expectEqualStrings("Hello ", content.items);
    try std.testing.expect(stream.in_tool_calls);
    var parsed = try parseOutput(allocator, 7, stream.raw.items);
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), parsed.calls.len);
    try std.testing.expectEqualStrings("get_weather", parsed.calls[0].name);
}

test "Mistral5 malformed tool payload falls back to text" {
    const allocator = std.testing.allocator;
    const raw = "hello[TOOL_CALLS]not-json";
    var parsed = try parseOutput(allocator, 1, raw);
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), parsed.calls.len);
    try std.testing.expectEqualStrings(raw, parsed.content);

    // Regression: trailing junk after an already-parsed call must not double-free via per-call errdefers.
    const trailing_junk = "[TOOL_CALLS]foo[ARGS]{}junk";
    var parsed_junk = try parseOutput(allocator, 2, trailing_junk);
    defer parsed_junk.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), parsed_junk.calls.len);
    try std.testing.expectEqualStrings(trailing_junk, parsed_junk.content);
}

test "Mistral5 request rendering uses native available tools and history markers" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\{"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object"}}}],"tool_calls":[{"function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}
    , .{});
    defer parsed.deinit();
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try appendAvailableTools(allocator, &out, parsed.value.object.get("tools").?);
    try out.appendSlice(allocator, "[INST]Hi[/INST]");
    try appendToolCallHistory(allocator, &out, parsed.value.object.get("tool_calls").?);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\",\"parameters\":{\"type\":\"object\"}}}]") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}") != null);
}

test "Mistral5 rejects embedded call markers and malformed history arguments" {
    const allocator = std.testing.allocator;
    const raw = "[TOOL_CALLS]foo[TOOL_CALLS]bar[ARGS]{}";
    var parsed = try parseOutput(allocator, 1, raw);
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), parsed.calls.len);
    try std.testing.expectEqualStrings(raw, parsed.content);

    var bad_name = try std.json.parseFromSlice(std.json.Value, allocator,
        \\{"tool_calls":[{"function":{"name":"bad[TOOL_CALLS]name","arguments":"{}"}}]}
    , .{});
    defer bad_name.deinit();
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try std.testing.expectError(error.InvalidJsonBody, appendToolCallHistory(allocator, &out, bad_name.value.object.get("tool_calls").?));

    var bad_args = try std.json.parseFromSlice(std.json.Value, allocator,
        \\{"tool_calls":[{"function":{"name":"get_weather","arguments":"not-json"}}]}
    , .{});
    defer bad_args.deinit();
    try std.testing.expectError(error.InvalidJsonBody, appendToolCallHistory(allocator, &out, bad_args.value.object.get("tool_calls").?));
}

test "Mistral5 JSON rendering escapes control introducers without changing values" {
    const allocator = std.testing.allocator;
    var document = try std.json.parseFromSlice(std.json.Value, allocator,
        \\{"tools":[{"type":"function","function":{"name":"get_weather","description":"Use [TOOL_CALLS] <s>","parameters":{"type":"object","properties":{"text":{"type":"string","description":"literal [TOOL_CALLS]"}}}}}],"tool_calls":[{"function":{"name":"get_weather","arguments":"{\"text\":\"literal [TOOL_CALLS] <s>\"}"}}]}
    , .{});
    defer document.deinit();
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try appendAvailableTools(allocator, &out, document.value.object.get("tools").?);
    try appendToolCallHistory(allocator, &out, document.value.object.get("tool_calls").?);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\\u005B") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\\u003C") != null);

    const args_marker_pos = std.mem.indexOf(u8, out.items, args_marker) orelse return error.TestUnexpectedResult;
    const args_json = out.items[args_marker_pos + args_marker.len ..];
    try std.testing.expect(std.mem.indexOf(u8, args_json, tool_call_marker) == null);
    try std.testing.expect(std.mem.indexOf(u8, args_json, "<s>") == null);
    var roundtrip = try std.json.parseFromSlice(std.json.Value, allocator, args_json, .{});
    defer roundtrip.deinit();
    try std.testing.expectEqualStrings("literal [TOOL_CALLS] <s>", roundtrip.value.object.get("text").?.string);
}

test "Mistral5 compact stream discards emitted prefixes and retains tool payloads" {
    const allocator = std.testing.allocator;
    var stream = StreamParser{ .preserve_raw = false };
    defer stream.deinit(allocator);
    var content = std.ArrayList(u8).empty;
    defer content.deinit(allocator);
    for (0..64) |_| {
        const out = try stream.push(allocator, "ordinary ");
        try content.appendSlice(allocator, out);
        try std.testing.expect(stream.raw.items.len <= tool_call_marker.len - 1);
    }
    try std.testing.expectEqual(@as(usize, 64 * "ordinary ".len), content.items.len);

    const pieces = [_][]const u8{ "hello [TOOL", "_CALLS]get_weather[ARGS]{\"city\":", "\"Paris\"}" };
    for (pieces) |piece| {
        const out = try stream.push(allocator, piece);
        try content.appendSlice(allocator, out);
    }
    try std.testing.expect(stream.in_tool_calls);
    var parsed = try parseOutput(allocator, 7, stream.raw.items);
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), parsed.calls.len);
    try std.testing.expectEqual(@as(usize, 0), parsed.content.len);
    try std.testing.expectEqualStrings("get_weather", parsed.calls[0].name);
}

test "Mistral5 history preserves high precision numeric lexemes" {
    const allocator = std.testing.allocator;
    var document = try std.json.parseFromSlice(std.json.Value, allocator,
        \\{"tool_calls":[{"function":{"name":"get_weather","arguments":"{\"value\":0.123456789012345678901}"}}]}
    , .{});
    defer document.deinit();
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try appendToolCallHistory(allocator, &out, document.value.object.get("tool_calls").?);
    const args_pos = std.mem.indexOf(u8, out.items, args_marker) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("{\"value\":0.123456789012345678901}", out.items[args_pos + args_marker.len ..]);
}

test "Mistral5 retained stream finds markers after long incremental output" {
    const allocator = std.testing.allocator;
    var stream = StreamParser{};
    defer stream.deinit(allocator);
    var content = std.ArrayList(u8).empty;
    defer content.deinit(allocator);
    for (0..128) |_| {
        const out = try stream.push(allocator, "x");
        try content.appendSlice(allocator, out);
    }
    const pieces = [_][]const u8{ "[TOOL", "_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}" };
    for (pieces) |piece| {
        const out = try stream.push(allocator, piece);
        try content.appendSlice(allocator, out);
    }
    try std.testing.expectEqual(@as(usize, 128), content.items.len);
    try std.testing.expect(stream.in_tool_calls);
    var parsed = try parseOutput(allocator, 7, stream.raw.items);
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), parsed.calls.len);
    try std.testing.expectEqual(@as(usize, 128), parsed.content.len);
}

test "Mistral5 disabled tools preserve marker-like text" {
    const allocator = std.testing.allocator;
    const raw = "plain [TOOL_CALLS]not_a_call[ARGS]{}";
    var stream = StreamParser{ .preserve_raw = false, .tools_enabled = false };
    defer stream.deinit(allocator);
    var content = std.ArrayList(u8).empty;
    defer content.deinit(allocator);
    const pieces = [_][]const u8{ "plain [TOOL", "_CALLS]not_a_call[ARGS]{}" };
    for (pieces) |piece| {
        const out = try stream.push(allocator, piece);
        try content.appendSlice(allocator, out);
    }
    try std.testing.expectEqualStrings(raw, content.items);
    try std.testing.expect(!stream.in_tool_calls);
    try std.testing.expectEqual(@as(usize, 0), stream.finishContent().len);
}
