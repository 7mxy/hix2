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
pub const call_id_marker = "[CALL_ID]";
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

const MAX_RECOVERED_CALL_ID_LEN: usize = 40;

fn recoverValidJson(allocator: std.mem.Allocator, s: []const u8) !bool {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), s, .{ .parse_numbers = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    return parsed.value == .object or parsed.value == .array;
}

fn isBareKeyStart(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_' or c == '$';
}

fn isBareKeyChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '$';
}

/// Returns the index immediately after `ident":` if `s[pos..]` starts with a
/// half-quoted bare JSON key (missing opening quote, e.g. `limit":`), else null.
fn matchHalfQuotedKeyEnd(s: []const u8, pos: usize) ?usize {
    if (pos >= s.len or !isBareKeyStart(s[pos])) return null;
    var j = pos + 1;
    while (j < s.len and isBareKeyChar(s[j])) : (j += 1) {}
    if (j + 1 < s.len and s[j] == '"' and s[j + 1] == ':') return j + 2;
    return null;
}

fn recoverQuoteBareKeys(allocator: std.mem.Allocator, s: []const u8) !?[]u8 {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    var changed = false;
    var in_str = false;
    var esc = false;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_str) {
            try out.append(allocator, ch);
            if (esc) esc = false else if (ch == '\\') esc = true else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            in_str = true;
            try out.append(allocator, ch);
            continue;
        }
        if (matchHalfQuotedKeyEnd(s, i)) |key_end| {
            try out.append(allocator, '"');
            try out.appendSlice(allocator, s[i .. key_end - 2]);
            try out.appendSlice(allocator, "\":");
            changed = true;
            i = key_end - 1;
            continue;
        }
        if (isBareKeyStart(ch)) {
            var j = i + 1;
            while (j < s.len and isBareKeyChar(s[j])) : (j += 1) {}
            try out.appendSlice(allocator, s[i..j]);
            i = j - 1;
            continue;
        }
        try out.append(allocator, ch);
    }
    if (!changed or in_str or esc) return null;
    return try out.toOwnedSlice(allocator);
}

/// Conservatively removes trailing commas immediately before `}` or `]` outside
/// JSON strings. Unlike permissive repair, this NEVER closes unterminated
/// strings or unclosed `{`/`[` containers, and rejects mismatched or excess
/// closing delimiters so truncated `max_tokens` payloads fall back to raw text.
fn recoverStripTrailingCommas(allocator: std.mem.Allocator, s: []const u8) !?[]u8 {
    var stack: [64]u8 = undefined;
    var n: usize = 0;
    var in_str = false;
    var esc = false;
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_str) {
            try out.append(allocator, ch);
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        switch (ch) {
            '"' => {
                in_str = true;
                try out.append(allocator, ch);
            },
            '{', '[' => {
                if (n >= stack.len) return null;
                stack[n] = ch;
                n += 1;
                try out.append(allocator, ch);
            },
            '}', ']' => {
                if (n == 0) return null;
                const top = stack[n - 1];
                if ((top == '{') != (ch == '}')) return null;
                n -= 1;
                try out.append(allocator, ch);
            },
            ',' => {
                var j = i + 1;
                while (j < s.len and isJsonWhitespace(s[j])) : (j += 1) {}
                if (j < s.len and (s[j] == '}' or s[j] == ']')) continue;
                try out.append(allocator, ch);
            },
            else => try out.append(allocator, ch),
        }
    }
    if (esc or in_str or n != 0) return null;
    const candidate = try out.toOwnedSlice(allocator);
    errdefer allocator.free(candidate);
    if (try recoverValidJson(allocator, candidate)) return candidate;
    allocator.free(candidate);
    return null;
}

fn recoverArgs(allocator: std.mem.Allocator, args: []const u8) !?[]u8 {
    const trimmed = std.mem.trim(u8, args, " \n\r\t");
    if (trimmed.len == 0) return null;
    if (trimmed[0] == '{' or trimmed[0] == '[') {
        if (try recoverValidJson(allocator, trimmed)) return try allocator.dupe(u8, trimmed);
        if (try recoverStripTrailingCommas(allocator, trimmed)) |fixed| return fixed;
        if (trimmed[0] == '{') {
            if (try recoverQuoteBareKeys(allocator, trimmed)) |quoted| {
                defer allocator.free(quoted);
                if (try recoverValidJson(allocator, quoted)) return try allocator.dupe(u8, quoted);
                if (try recoverStripTrailingCommas(allocator, quoted)) |fixed| return fixed;
            }
        }
        return null;
    }

    // Missing opening `{` only (must still end with `}`; never fabricate a
    // missing closing brace on truncated output and never strip arbitrary
    // prose before `{`).
    if (trimmed[trimmed.len - 1] != '}') return null;

    const prefixes = [_][]const u8{ "{", "{\"" };
    for (prefixes) |prefix| {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        try out.appendSlice(allocator, prefix);
        try out.appendSlice(allocator, trimmed);
        const candidate = try out.toOwnedSlice(allocator);
        errdefer allocator.free(candidate);
        if (try recoverValidJson(allocator, candidate)) return candidate;
        if (try recoverStripTrailingCommas(allocator, candidate)) |fixed| {
            allocator.free(candidate);
            return fixed;
        }
        allocator.free(candidate);
    }
    if (try recoverQuoteBareKeys(allocator, trimmed)) |quoted| {
        defer allocator.free(quoted);
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        try out.append(allocator, '{');
        try out.appendSlice(allocator, quoted);
        const candidate = try out.toOwnedSlice(allocator);
        errdefer allocator.free(candidate);
        if (try recoverValidJson(allocator, candidate)) return candidate;
        if (try recoverStripTrailingCommas(allocator, candidate)) |fixed| {
            allocator.free(candidate);
            return fixed;
        }
        allocator.free(candidate);
    }
    return null;
}

fn isCallIdChars(id: []const u8) bool {
    if (id.len == 0) return false;
    for (id) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '-') return false;
    }
    return true;
}

fn recoverValidCallId(id: []const u8) bool {
    return id.len <= MAX_RECOVERED_CALL_ID_LEN and isCallIdChars(id);
}

const GluedCallId = struct {
    id: []const u8,
    args: []const u8,
};

fn splitGluedCallIdPrefix(text: []const u8) ?GluedCallId {
    const open = std.mem.indexOfAny(u8, text, "{[") orelse return null;
    if (open == 0) return null;
    const prefix = std.mem.trim(u8, text[0..open], " \n\r\t");
    if (!isCallIdChars(prefix)) return null;
    return .{ .id = prefix, .args = text[open..] };
}

const RecoveredParts = struct {
    name: []const u8,
    args: []const u8,
    id: ?[]const u8 = null,
};

/// Finds the start of the JSON payload (`{` or `[`) in a tool-call segment,
/// skipping leading `[CALL_ID]` / `[ARGS]` header markers.
fn findJsonPayloadStart(text: []const u8) ?usize {
    var i: usize = 0;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], args_marker)) {
            i += args_marker.len;
            continue;
        }
        if (std.mem.startsWith(u8, text[i..], call_id_marker)) {
            i += call_id_marker.len;
            continue;
        }
        if (text[i] == '{' or text[i] == '[') return i;
        i += 1;
    }
    return null;
}

fn recoverParts(segment: []const u8) !RecoveredParts {
    const text = std.mem.trim(u8, segment, " \n\r\t");
    if (text.len == 0) return error.InvalidToolCall;

    // Restrict header-marker searches (`[CALL_ID]`, `[ARGS]`) to bytes before
    // the JSON payload opener so literal markers inside string arguments
    // (e.g. `bash{"command":"echo [ARGS]"}`) are never misread as separators.
    const header_end = findJsonPayloadStart(text) orelse text.len;
    const header = text[0..header_end];

    // 1. Documented `[CALL_ID]id[ARGS]{...}` grammar.
    if (std.mem.indexOf(u8, header, call_id_marker)) |cid_pos| {
        const name = std.mem.trim(u8, header[0..cid_pos], " \n\r\t");
        if (isValidFunctionName(name)) {
            const after_cid_off = cid_pos + call_id_marker.len;
            const after_cid_hdr = header[after_cid_off..];
            if (std.mem.indexOf(u8, after_cid_hdr, args_marker)) |args_pos| {
                const possible_id = std.mem.trim(u8, after_cid_hdr[0..args_pos], " \n\r\t");
                if (isCallIdChars(possible_id)) {
                    return .{
                        .name = name,
                        .args = text[after_cid_off + args_pos + args_marker.len ..],
                        .id = possible_id,
                    };
                }
            }
        }
    }

    // 2. `[ARGS]` marker forms: `[ARGS]id[ARGS]{...}`, `[ARGS]id{...}`, `[ARGS]{...}`.
    if (std.mem.indexOf(u8, header, args_marker)) |args_pos| {
        const name = std.mem.trim(u8, header[0..args_pos], " \n\r\t");
        if (!isValidFunctionName(name)) return error.InvalidToolCall;
        const rest_off = args_pos + args_marker.len;
        const rest_hdr = header[rest_off..];
        const rest = text[rest_off..];
        if (std.mem.indexOf(u8, rest_hdr, args_marker)) |second| {
            const possible_id = std.mem.trim(u8, rest_hdr[0..second], " \n\r\t");
            if (isCallIdChars(possible_id)) {
                return .{
                    .name = name,
                    .args = text[rest_off + second + args_marker.len ..],
                    .id = possible_id,
                };
            }
        }
        if (splitGluedCallIdPrefix(rest)) |glued| {
            return .{ .name = name, .args = glued.args, .id = glued.id };
        }
        return .{ .name = name, .args = rest, .id = null };
    }

    // 3. Direct `name{...}` or `name[...]` (missing `[ARGS]`), checked BEFORE
    //    colon or bare-key splitting so names like `run_command` / `get_path`
    //    are never split mid-identifier.
    if (std.mem.indexOfAny(u8, text, "{[")) |open| {
        const name = std.mem.trim(u8, text[0..open], " \n\r\t");
        if (isValidFunctionName(name)) return .{ .name = name, .args = text[open..] };
    }

    // 4. Colon-glued bare-key fragment: `read:limit":80,...}` or `bash:command":"ls"}`.
    //    `recoverArgs` no longer strips arbitrary prose before `{`, so prose
    //    such as `Note: example {"x":1}` fails cleanly.
    if (std.mem.indexOfScalar(u8, text, ':')) |colon| {
        const name = std.mem.trim(u8, text[0..colon], " \n\r\t");
        if (isValidFunctionName(name)) return .{ .name = name, .args = text[colon + 1 ..] };
    }

    // 5. Missing `{` + glued name/key fragment: `readlimit":60,offset":1,path":"/tmp/a"}`.
    //    Only matches when the leading identifier itself ends with a known key
    //    immediately followed by `":` (never matches inside values or valid `{` calls).
    if (text[text.len - 1] == '}') {
        if (matchHalfQuotedKeyEnd(text, 0)) |key_end| {
            const ident = text[0 .. key_end - 2];
            const glued_keys = [_][]const u8{ "command", "limit", "offset", "path", "workdir", "query" };
            for (glued_keys) |key| {
                if (ident.len > key.len and std.mem.endsWith(u8, ident, key)) {
                    const split_pos = ident.len - key.len;
                    const name = ident[0..split_pos];
                    if (isValidFunctionName(name)) return .{ .name = name, .args = text[split_pos..] };
                }
            }
        }
    }

    return error.InvalidToolCall;
}

fn hasCallId(calls: []const ToolCall, id: []const u8) bool {
    for (calls) |call| {
        if (std.mem.eql(u8, call.id, id)) return true;
    }
    return false;
}

fn recoverAppendCall(
    allocator: std.mem.Allocator,
    calls: *std.ArrayList(ToolCall),
    req_id: u64,
    name: []const u8,
    args_text: []const u8,
    id: ?[]const u8,
) !void {
    const trimmed_name = std.mem.trim(u8, name, " \n\r\t");
    if (!isValidFunctionName(trimmed_name)) return error.InvalidToolCall;
    const repaired = (try recoverArgs(allocator, args_text)) orelse return error.InvalidToolCall;
    defer allocator.free(repaired);
    if (!(try recoverValidJson(allocator, repaired))) return error.InvalidToolCall;
    const owned_name = try allocator.dupe(u8, trimmed_name);
    errdefer allocator.free(owned_name);
    const owned_args = try allocator.dupe(u8, repaired);
    errdefer allocator.free(owned_args);
    const owned_id = blk: {
        if (id) |value| {
            const trimmed_id = std.mem.trim(u8, value, " \n\r\t");
            if (recoverValidCallId(trimmed_id) and !hasCallId(calls.items, trimmed_id)) {
                break :blk try allocator.dupe(u8, trimmed_id);
            }
        }
        var idx = calls.items.len;
        while (true) : (idx += 1) {
            const gen = try makeToolCallId(allocator, req_id, idx);
            if (!hasCallId(calls.items, gen)) break :blk gen;
            allocator.free(gen);
        }
    };
    errdefer allocator.free(owned_id);
    try calls.append(allocator, .{ .id = owned_id, .name = owned_name, .arguments = owned_args });
}

fn recoverLegacyArray(
    allocator: std.mem.Allocator,
    calls: *std.ArrayList(ToolCall),
    req_id: u64,
    text: []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), text, .{ .parse_numbers = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidToolCall,
    };
    if (parsed.value != .array or parsed.value.array.items.len == 0) return error.InvalidToolCall;
    for (parsed.value.array.items) |element| {
        if (element != .object) return error.InvalidToolCall;
        const name_value = element.object.get("name") orelse element.object.get("tool") orelse return error.InvalidToolCall;
        if (name_value != .string) return error.InvalidToolCall;
        const args_value = element.object.get("arguments") orelse element.object.get("parameters");
        var args = std.ArrayList(u8).empty;
        defer args.deinit(allocator);
        if (args_value) |value| {
            if (value == .string) {
                try args.appendSlice(allocator, value.string);
            } else if (value == .object or value == .array) {
                try appendJsonValue(allocator, &args, value);
            } else {
                return error.InvalidToolCall;
            }
        } else {
            try args.appendSlice(allocator, "{}");
        }
        const id_value = element.object.get("id");
        if (id_value != null and id_value.? != .null and id_value.? != .string) return error.InvalidToolCall;
        const id: ?[]const u8 = if (id_value != null and id_value.? == .string) id_value.?.string else null;
        try recoverAppendCall(allocator, calls, req_id, name_value.string, args.items, id);
    }
}

/// Scans a missing-brace / half-quoted-key segment forward to the next
/// `[TOOL_CALLS]` marker outside JSON string values. Returns `InvalidToolCall`
/// if a string literal is unterminated.
fn scanBareSegmentEnd(raw: []const u8, start: usize) !usize {
    var in_str = false;
    var esc = false;
    var i = start;
    while (i < raw.len) : (i += 1) {
        const ch = raw[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (std.mem.startsWith(u8, raw[i..], tool_call_marker)) return i;
        if (matchHalfQuotedKeyEnd(raw, i)) |key_end| {
            i = key_end - 1;
            continue;
        }
        if (ch == '"') in_str = true;
    }
    if (in_str or esc) return error.InvalidToolCall;
    return raw.len;
}

/// Like `jsonValueEnd`, but recognizes half-quoted bare object keys (`ident":`)
/// anywhere inside a `{...}` payload so recovery can locate the true closing
/// brace before `recoverQuoteBareKeys` repairs the keys. Still rejects
/// unterminated strings and unbalanced containers (truncated payloads).
fn jsonValueEndWithHalfQuotedKeys(bytes: []const u8) ?usize {
    var start: usize = 0;
    while (start < bytes.len and isJsonWhitespace(bytes[start])) start += 1;
    if (start >= bytes.len or bytes[start] != '{') return null;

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
        if (matchHalfQuotedKeyEnd(bytes, i)) |key_end| {
            i = key_end - 1;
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

/// Finds the end of one call segment starting at `start` (right after
/// `[TOOL_CALLS]`), respecting JSON string literals so `[TOOL_CALLS]` inside a
/// quoted argument never splits a call or injects a second call.
fn recoverSegmentEnd(raw: []const u8, start: usize) !usize {
    var scan = start;
    // Skip any leading `[CALL_ID]` / `[ARGS]` header markers (without crossing
    // into a JSON container or string) to locate the start of the JSON payload.
    while (scan < raw.len) {
        if (std.mem.startsWith(u8, raw[scan..], tool_call_marker)) return error.InvalidToolCall;
        if (std.mem.startsWith(u8, raw[scan..], args_marker)) {
            scan += args_marker.len;
            continue;
        }
        if (std.mem.startsWith(u8, raw[scan..], call_id_marker)) {
            scan += call_id_marker.len;
            continue;
        }
        if (raw[scan] == '{' or raw[scan] == '[') {
            if (jsonValueEnd(raw[scan..])) |len| return scan + len;
            if (raw[scan] == '{') {
                if (jsonValueEndWithHalfQuotedKeys(raw[scan..])) |len| return scan + len;
            }
            return error.InvalidToolCall;
        }
        if (raw[scan] == '"') {
            return scanBareSegmentEnd(raw, start);
        }
        scan += 1;
    }
    return error.InvalidToolCall;
}

fn recoverParseOutput(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    const first_marker = std.mem.indexOf(u8, raw, tool_call_marker) orelse return error.InvalidToolCall;
    const content = try allocator.dupe(u8, raw[0..first_marker]);
    errdefer allocator.free(content);
    var calls = std.ArrayList(ToolCall).empty;
    errdefer {
        for (calls.items) |*call| call.deinit(allocator);
        calls.deinit(allocator);
    }
    var cursor = first_marker + tool_call_marker.len;
    while (true) {
        while (cursor < raw.len and isJsonWhitespace(raw[cursor])) cursor += 1;
        if (cursor == raw.len) break;
        if (raw[cursor] == '[') {
            const len = jsonValueEnd(raw[cursor..]) orelse return error.InvalidToolCall;
            try recoverLegacyArray(allocator, &calls, req_id, raw[cursor .. cursor + len]);
            cursor += len;
        } else {
            const end = try recoverSegmentEnd(raw, cursor);
            const parts = try recoverParts(raw[cursor..end]);
            try recoverAppendCall(allocator, &calls, req_id, parts.name, parts.args, parts.id);
            cursor = end;
        }
        while (cursor < raw.len and isJsonWhitespace(raw[cursor])) cursor += 1;
        if (cursor == raw.len) break;
        if (!std.mem.startsWith(u8, raw[cursor..], tool_call_marker)) return error.InvalidToolCall;
        cursor += tool_call_marker.len;
    }
    if (calls.items.len == 0) return error.InvalidToolCall;
    return .{ .content = content, .calls = try calls.toOwnedSlice(allocator) };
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

fn rawOutput(allocator: std.mem.Allocator, raw: []const u8) !ParsedOutput {
    const content = try allocator.dupe(u8, raw);
    errdefer allocator.free(content);
    const calls = try allocator.alloc(ToolCall, 0);
    return .{ .content = content, .calls = calls };
}

/// Parse a complete Mistral 5 response. Malformed tool payloads are treated as
/// ordinary text instead of failing the HTTP request; valid calls are returned
/// as OpenAI-compatible function calls with deterministic IDs.
pub fn parseOutput(allocator: std.mem.Allocator, req_id: u64, raw: []const u8) !ParsedOutput {
    return parseOutputFallible(allocator, req_id, raw) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return recoverParseOutput(allocator, req_id, raw) catch |recover_err| {
            if (recover_err == error.OutOfMemory) return error.OutOfMemory;
            return rawOutput(allocator, raw);
        };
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

fn expectRecoveredCall(
    allocator: std.mem.Allocator,
    raw: []const u8,
    expected_name: []const u8,
    expected_id: ?[]const u8,
    expected_args: []const u8,
) !void {
    var parsed = try parseOutput(allocator, 99, raw);
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), parsed.calls.len);
    try std.testing.expectEqualStrings(expected_name, parsed.calls[0].name);
    if (expected_id) |id| try std.testing.expectEqualStrings(id, parsed.calls[0].id);
    try std.testing.expectEqualStrings(expected_args, parsed.calls[0].arguments);
    try std.testing.expect(try recoverValidJson(allocator, parsed.calls[0].arguments));
}

test "Mistral5 recovers issue 263 separator, CALL_ID, and glued call IDs" {
    const allocator = std.testing.allocator;
    const wrong_separator = try std.mem.concat(allocator, u8, &.{
        tool_call_marker, "bash", args_marker, "call_0", args_marker, "{\"command\":\"ls\"}",
    });
    defer allocator.free(wrong_separator);
    try expectRecoveredCall(allocator, wrong_separator, "bash", "call_0", "{\"command\":\"ls\"}");

    const call_id_form = try std.mem.concat(allocator, u8, &.{
        tool_call_marker, "bash", call_id_marker, "call_7", args_marker, "{\"command\":\"pwd\"}",
    });
    defer allocator.free(call_id_form);
    try expectRecoveredCall(allocator, call_id_form, "bash", "call_7", "{\"command\":\"pwd\"}");

    const glued_id = try std.mem.concat(allocator, u8, &.{
        tool_call_marker, "bash", args_marker, "call_2{\"command\":\"ls\"}",
    });
    defer allocator.free(glued_id);
    try expectRecoveredCall(allocator, glued_id, "bash", "call_2", "{\"command\":\"ls\"}");
}

test "Mistral5 recovers issue 263 malformed JSON and legacy arrays" {
    const allocator = std.testing.allocator;
    const glued_name = try std.mem.concat(allocator, u8, &.{
        tool_call_marker, "read:limit\":80,offset\":1,path\":\"/tmp/x\"}",
    });
    defer allocator.free(glued_name);
    try expectRecoveredCall(allocator, glued_name, "read", null, "{\"limit\":80,\"offset\":1,\"path\":\"/tmp/x\"}");

    const missing_brace = try std.mem.concat(allocator, u8, &.{
        tool_call_marker, "readlimit\":60,offset\": 1,path\": \"/tmp/a\"}",
    });
    defer allocator.free(missing_brace);
    try expectRecoveredCall(allocator, missing_brace, "read", null, "{\"limit\":60,\"offset\": 1,\"path\": \"/tmp/a\"}");

    const trailing_comma = try std.mem.concat(allocator, u8, &.{
        tool_call_marker, "bash", args_marker, "{\"command\":\"ls\",}",
    });
    defer allocator.free(trailing_comma);
    try expectRecoveredCall(allocator, trailing_comma, "bash", null, "{\"command\":\"ls\"}");

    const legacy_array = try std.mem.concat(allocator, u8, &.{
        tool_call_marker, " [{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}]",
    });
    defer allocator.free(legacy_array);
    try expectRecoveredCall(allocator, legacy_array, "bash", null, "{\"command\":\"ls\"}");
}

test "Mistral5 recovery preserves quoted markers, tool names, array args, and rejects unsafe inputs" {
    const allocator = std.testing.allocator;

    // 1. [TOOL_CALLS] inside a quoted string must not split or inject a second call.
    const quoted_marker = "[TOOL_CALLS]bash[ARGS]call_0[ARGS]{\"command\":\"echo [TOOL_CALLS]rm:{\\\"p\\\":\\\"/\\\"}\"}[TOOL_CALLS]bash[ARGS]call_1[ARGS]{\"command\":\"ls\",}";
    {
        var parsed = try parseOutput(allocator, 10, quoted_marker);
        defer parsed.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 2), parsed.calls.len);
        try std.testing.expectEqualStrings("bash", parsed.calls[0].name);
        try std.testing.expectEqualStrings("call_0", parsed.calls[0].id);
        try std.testing.expectEqualStrings("{\"command\":\"echo [TOOL_CALLS]rm:{\\\"p\\\":\\\"/\\\"}\"}", parsed.calls[0].arguments);
        try std.testing.expectEqualStrings("bash", parsed.calls[1].name);
        try std.testing.expectEqualStrings("call_1", parsed.calls[1].id);
        try std.testing.expectEqualStrings("{\"command\":\"ls\"}", parsed.calls[1].arguments);
    }

    // 2. Truncated JSON payloads (e.g. max_tokens cutoff) must fall back to text, never execute.
    const truncated_cases = [_][]const u8{
        "[TOOL_CALLS]bash[ARGS]{\"command\":\"rm -rf /tmp/foo",
        "[TOOL_CALLS]bash[ARGS]{\"limit\":12",
        "[TOOL_CALLS]bash[ARGS]{\"command\":\"ls\"]",
        "[TOOL_CALLS]bash[ARGS]{\"command\":\"ls\"}}",
        "[TOOL_CALLS]readlimit\":60,path\":\"/tmp/a",
    };
    for (truncated_cases) |raw| {
        var parsed = try parseOutput(allocator, 11, raw);
        defer parsed.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), parsed.calls.len);
        try std.testing.expectEqualStrings(raw, parsed.content);
    }

    // 3. Tool names containing key substrings without [ARGS] must not be split mid-name.
    try expectRecoveredCall(allocator, "[TOOL_CALLS]run_command{\"cmd\":\"ls\"}", "run_command", null, "{\"cmd\":\"ls\"}");
    try expectRecoveredCall(allocator, "[TOOL_CALLS]get_path{\"id\":1}", "get_path", null, "{\"id\":1}");
    try expectRecoveredCall(allocator, "[TOOL_CALLS]search_query{\"q\":\"x\"}", "search_query", null, "{\"q\":\"x\"}");

    // 4. Prose with ':' and '{...}' must fall back to raw text (no false positive).
    const prose = "[TOOL_CALLS]Note: example {\"x\":1}";
    {
        var parsed = try parseOutput(allocator, 12, prose);
        defer parsed.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), parsed.calls.len);
        try std.testing.expectEqualStrings(prose, parsed.content);
    }

    // 5. JSON array arguments with trailing comma preserve outer array.
    try expectRecoveredCall(allocator, "[TOOL_CALLS]batch[ARGS][{\"a\":2},]", "batch", null, "[{\"a\":2}]");

    // 6. Duplicate or overlong (>40 char) model-supplied IDs fall back to unique deterministic IDs.
    const dup_and_long = "[TOOL_CALLS]bash[ARGS]call_0[ARGS]{\"command\":\"a\"}[TOOL_CALLS]bash[ARGS]call_0[ARGS]{\"command\":\"b\"}[TOOL_CALLS]bash[ARGS]aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa[ARGS]{\"command\":\"c\"}";
    {
        var parsed = try parseOutput(allocator, 13, dup_and_long);
        defer parsed.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 3), parsed.calls.len);
        try std.testing.expectEqualStrings("call_0", parsed.calls[0].id);
        try std.testing.expect(!std.mem.eql(u8, parsed.calls[0].id, parsed.calls[1].id));
        try std.testing.expect(parsed.calls[2].id.len <= MAX_RECOVERED_CALL_ID_LEN);
        try std.testing.expect(!std.mem.eql(u8, parsed.calls[1].id, parsed.calls[2].id));
    }

    // 7. Malformed element in a legacy JSON array rejects the array instead of silently dropping it.
    const bad_legacy = "[TOOL_CALLS][{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}},{\"bad\":1}]";
    {
        var parsed = try parseOutput(allocator, 14, bad_legacy);
        defer parsed.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), parsed.calls.len);
        try std.testing.expectEqualStrings(bad_legacy, parsed.content);
    }

    // 8. Literal [ARGS] / [CALL_ID] inside JSON strings of glued `name{...}` calls must not hijack header parsing.
    try expectRecoveredCall(allocator, "[TOOL_CALLS]bash{\"command\":\"echo [ARGS]\"}", "bash", null, "{\"command\":\"echo [ARGS]\"}");
    try expectRecoveredCall(allocator, "[TOOL_CALLS]bash{\"command\":\"echo [CALL_ID]foo[ARGS]bar\"}", "bash", null, "{\"command\":\"echo [CALL_ID]foo[ARGS]bar\"}");

    // 9. Half-quoted keys after the first properly-quoted object member are recovered safely,
    //    while truncated objects with half-quoted keys still fall back to raw text.
    try expectRecoveredCall(allocator, "[TOOL_CALLS]read[ARGS]{\"limit\":60,path\":\"/tmp/a\"}", "read", null, "{\"limit\":60,\"path\":\"/tmp/a\"}");
    const trunc_half_quoted = "[TOOL_CALLS]read[ARGS]{\"limit\":60,path\":\"/tmp/a";
    {
        var parsed = try parseOutput(allocator, 15, trunc_half_quoted);
        defer parsed.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), parsed.calls.len);
        try std.testing.expectEqualStrings(trunc_half_quoted, parsed.content);
    }
}
