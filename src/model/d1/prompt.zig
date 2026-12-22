//! System One prompt rendering, verbalizer aliases/numbers, `set` packing,
//! and calibrated answer decoding (`prompt.py`, `api.py`, `attention.pack_set` parity).
const std = @import("std");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const model_config = @import("../../loader/model_config.zig");
const calibration_mod = @import("calibration.zig");
const grid_mod = @import("grid.zig");
const box_mod = @import("box.zig");
const json_spans = @import("json_spans.zig");
const pointer_mod = @import("pointer.zig");
const parsing_mod = @import("parsing.zig");

pub const BpeTokenizer = tokenizer_mod.BpeTokenizer;
pub const Calibration = calibration_mod.Calibration;
pub const Grid = grid_mod.Grid;

pub const IM_START = "<|im_start|>";
pub const IM_END = "<|im_end|>";
pub const BOS_LFM3 = "<|startoftext|>";
pub const LFM3_LEAD = "<think></think>";
pub const SPOKEN_MARKER = "\u{e000}"; // U+E000 matching media.SPOKEN
pub const BREAK_ZWS = "\u{200b}";
pub const D1_SYSTEM_PROMPT = "You are d1, a decision model trained by Liquid AI.";

pub const SystemMode = enum { none, d1 };
pub const StateStyle = enum { json_only, json, sections };
pub const OptionStyle = enum { desc, name_desc };
pub const ScoreReadout = enum { median, mean, argmax };

pub const MediaKind = enum { image, audio, video };

pub const SpokenMedia = struct {
    kind: MediaKind,
    data: []const u8, // base64/data-URI or path
};

pub const QuestionType = enum { noul, choice, score, text, number, date, box, boxes };

pub const KVText = struct {
    key: []const u8,
    val: ?[]const u8,
};

pub const QuestionSpec = struct {
    name: []const u8,
    qtype: QuestionType,
    instructions_text: ?[]const u8 = null,
    instructions_media: ?SpokenMedia = null,
    criteria_kv: []const KVText = &.{},
    criteria_list: []const []const u8 = &.{},
    noul_true: ?[]const u8 = null,
    noul_false: ?[]const u8 = null,
    has_noul_criteria: bool = false,
    multiple: bool = false,
    has_range: bool = false,
    low: f64 = 0.0,
    high: f64 = 1.0,
    step: ?f64 = null,
    unit: ?[]const u8 = null,
    max_boxes: ?usize = null,

    pub fn isRead(self: *const QuestionSpec) bool {
        return !self.has_range and (self.qtype == .text or self.qtype == .number or self.qtype == .date);
    }

    pub fn isEstimate(self: *const QuestionSpec) bool {
        return self.qtype == .number and self.has_range;
    }

    pub fn isTyped(self: *const QuestionSpec) bool {
        return self.qtype == .text or self.qtype == .number or self.qtype == .date or
            self.qtype == .box or self.qtype == .boxes or (self.qtype == .choice and self.multiple);
    }

    pub fn estimateGrid(self: *const QuestionSpec) !Grid {
        const size: usize = if (self.step) |st| blk: {
            const count_f = @round((self.high - self.low) / st) + 1.0;
            const c: usize = @intFromFloat(@max(2.0, count_f));
            break :blk @min(@as(usize, 128), c);
        } else 128;
        const g = Grid{ .low = self.low, .high = self.high, .size = size };
        try g.validate();
        return g;
    }

    pub fn boxesBlocks(self: *const QuestionSpec) usize {
        return self.max_boxes orelse box_mod.INSTANCES;
    }
};

pub fn mostBlocks(d1_prompt: u32) usize {
    return if (d1_prompt <= 1) box_mod.INSTANCES else box_mod.MAX_INSTANCES;
}

pub fn formatPythonG(buf: []u8, val: f64) []const u8 {
    if (@abs(val) < 1e-12) return "0";
    if (val == @trunc(val) and @abs(val) < 1e6) {
        const iv: i64 = @intFromFloat(val);
        return std.fmt.bufPrint(buf, "{d}", .{iv}) catch "0";
    }
    const s = std.fmt.bufPrint(buf, "{d:.6}", .{val}) catch return "0";
    var end = s.len;
    if (std.mem.indexOfScalar(u8, s, '.') != null) {
        while (end > 0 and s[end - 1] == '0') end -= 1;
        if (end > 0 and s[end - 1] == '.') end -= 1;
    }
    return s[0..end];
}

pub const PlainResult = struct {
    text: []u8,
    boundaries: ?[]usize,

    pub fn deinit(self: *PlainResult, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        if (self.boundaries) |b| allocator.free(b);
    }
};

fn collectSpecialTokens(allocator: std.mem.Allocator, tok: *const BpeTokenizer) ![][]const u8 {
    var list = std.ArrayList([]const u8).empty;
    errdefer list.deinit(allocator);
    for (tok.id_to_token, 0..) |s, tid| {
        if (!tok.id_is_special[tid]) continue;
        if (s.len <= 1) continue;
        if (std.mem.indexOf(u8, s, BREAK_ZWS) != null) continue;
        try list.append(allocator, s);
    }
    std.mem.sort([]const u8, list.items, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return a.len > b.len;
        }
    }.less);
    return list.toOwnedSlice(allocator);
}

pub fn escapePlain(allocator: std.mem.Allocator, tok: *const BpeTokenizer, input: []const u8, with_offsets: bool) !PlainResult {
    const specials = try collectSpecialTokens(allocator, tok);
    defer allocator.free(specials);

    var cur = try allocator.dupe(u8, input);
    errdefer allocator.free(cur);

    var bounds = std.ArrayList(usize).empty;
    errdefer bounds.deinit(allocator);
    if (with_offsets) {
        try bounds.ensureTotalCapacity(allocator, input.len + 1);
        for (0..input.len + 1) |i| try bounds.append(allocator, i);
    }

    if (specials.len == 0) {
        return .{ .text = cur, .boundaries = if (with_offsets) try bounds.toOwnedSlice(allocator) else null };
    }

    while (true) {
        var insert_pts = std.ArrayList(usize).empty;
        defer insert_pts.deinit(allocator);

        var pos: usize = 0;
        while (pos < cur.len) {
            var matched_len: usize = 0;
            for (specials) |sp| {
                if (pos + sp.len <= cur.len and std.mem.eql(u8, cur[pos..][0..sp.len], sp)) {
                    matched_len = sp.len;
                    break;
                }
            }
            if (matched_len > 0) {
                const cp_len = std.unicode.utf8ByteSequenceLength(cur[pos]) catch 1;
                try insert_pts.append(allocator, @min(cur.len, pos + cp_len));
                pos += matched_len;
            } else {
                pos += 1;
            }
        }
        if (insert_pts.items.len == 0) break;

        var next = std.ArrayList(u8).empty;
        errdefer next.deinit(allocator);
        try next.ensureTotalCapacity(allocator, cur.len + insert_pts.items.len * BREAK_ZWS.len);

        var next_bounds = std.ArrayList(usize).empty;
        errdefer next_bounds.deinit(allocator);

        var prev: usize = 0;
        for (insert_pts.items) |at| {
            try next.appendSlice(allocator, cur[prev..at]);
            try next.appendSlice(allocator, BREAK_ZWS);
            if (with_offsets) {
                for (prev..at) |bi| try next_bounds.append(allocator, bounds.items[bi]);
                for (0..BREAK_ZWS.len) |_| try next_bounds.append(allocator, bounds.items[at]);
            }
            prev = at;
        }
        try next.appendSlice(allocator, cur[prev..]);
        if (with_offsets) {
            for (prev..cur.len + 1) |bi| try next_bounds.append(allocator, bounds.items[bi]);
            bounds.clearRetainingCapacity();
            try bounds.appendSlice(allocator, next_bounds.items);
            next_bounds.deinit(allocator);
        }
        allocator.free(cur);
        cur = try next.toOwnedSlice(allocator);
    }

    return .{
        .text = cur,
        .boundaries = if (with_offsets) try bounds.toOwnedSlice(allocator) else null,
    };
}

/// Format JSON value identically to Python `json.dumps(val, ensure_ascii=False, indent=2)`.
pub fn formatPythonJsonIndent2(allocator: std.mem.Allocator, val: std.json.Value) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try writePyJson(allocator, &out, val, 0);
    return out.toOwnedSlice(allocator);
}

fn writeIndent(allocator: std.mem.Allocator, out: *std.ArrayList(u8), depth: usize) !void {
    for (0..depth * 2) |_| try out.append(allocator, ' ');
}

fn writeJsonStringUtf8(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\x08' => try out.appendSlice(allocator, "\\b"),
            '\x0c' => try out.appendSlice(allocator, "\\f"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                var ub: [6]u8 = undefined;
                const esc = try std.fmt.bufPrint(&ub, "\\u{x:0>4}", .{c});
                try out.appendSlice(allocator, esc);
            },
            else => try out.append(allocator, c),
        }
    }
    try out.append(allocator, '"');
}

fn writePyJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), val: std.json.Value, depth: usize) anyerror!void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var ib: [32]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&ib, "{d}", .{i}));
        },
        .float => |f| {
            var fb: [64]u8 = undefined;
            if (f == @trunc(f) and @abs(f) < 1e15) {
                try out.appendSlice(allocator, try std.fmt.bufPrint(&fb, "{d:.1}", .{f}));
            } else {
                try out.appendSlice(allocator, try std.fmt.bufPrint(&fb, "{d}", .{f}));
            }
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try writeJsonStringUtf8(allocator, out, s),
        .array => |arr| {
            if (arr.items.len == 0) {
                try out.appendSlice(allocator, "[]");
                return;
            }
            try out.appendSlice(allocator, "[\n");
            for (arr.items, 0..) |item, idx| {
                try writeIndent(allocator, out, depth + 1);
                try writePyJson(allocator, out, item, depth + 1);
                if (idx + 1 < arr.items.len) try out.append(allocator, ',');
                try out.append(allocator, '\n');
            }
            try writeIndent(allocator, out, depth);
            try out.append(allocator, ']');
        },
        .object => |obj| {
            if (obj.count() == 0) {
                try out.appendSlice(allocator, "{}");
                return;
            }
            try out.appendSlice(allocator, "{\n");
            var it = obj.iterator();
            var idx: usize = 0;
            const n = obj.count();
            while (it.next()) |e| : (idx += 1) {
                try writeIndent(allocator, out, depth + 1);
                try writeJsonStringUtf8(allocator, out, e.key_ptr.*);
                try out.appendSlice(allocator, ": ");
                try writePyJson(allocator, out, e.value_ptr.*, depth + 1);
                if (idx + 1 < n) try out.append(allocator, ',');
                try out.append(allocator, '\n');
            }
            try writeIndent(allocator, out, depth);
            try out.append(allocator, '}');
        },
    }
}

pub fn renderStateBlock(allocator: std.mem.Allocator, state: ?std.json.Value, style: StateStyle) !?[]u8 {
    const sv = state orelse return null;
    if (sv == .null) return null;
    if (sv == .object and style != .json_only and style != .sections) {
        const obj = sv.object;
        if (obj.count() == 1) {
            if (obj.get("text")) |tv| {
                if (tv == .string) return try std.fmt.allocPrint(allocator, "Message: {s}\n\n", .{tv.string});
            }
            if (obj.get("question")) |qv| {
                if (qv == .string) return try std.fmt.allocPrint(allocator, "{s}\n\n", .{qv.string});
            }
        } else if (obj.count() == 2) {
            if (obj.get("passage")) |pv| if (obj.get("question")) |qv| {
                if (pv == .string and qv == .string) {
                    return try std.fmt.allocPrint(allocator, "Passage: {s}\n\nAsked: {s}\n\n", .{ pv.string, qv.string });
                }
            };
        }
    }
    if (style != .sections) {
        if (sv == .string) return try std.fmt.allocPrint(allocator, "{s}\n\n", .{sv.string});
        const j = try formatPythonJsonIndent2(allocator, sv);
        defer allocator.free(j);
        return try std.fmt.allocPrint(allocator, "{s}\n\n", .{j});
    }
    // sections style
    if (sv == .string) return try std.fmt.allocPrint(allocator, "{s}\n\n", .{sv.string});
    var blocks = std.ArrayList(u8).empty;
    errdefer blocks.deinit(allocator);
    try appendSections(allocator, &blocks, sv, "");
    try blocks.appendSlice(allocator, "\n\n");
    return try blocks.toOwnedSlice(allocator);
}

fn isSectionScalar(v: std.json.Value) bool {
    return switch (v) {
        .null, .bool, .integer, .float, .number_string => true,
        .string => |s| std.mem.indexOfScalar(u8, s, '\n') == null,
        else => false,
    };
}

fn appendSectionScalarStr(allocator: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) !void {
    switch (v) {
        .null => {},
        .string => |s| try out.appendSlice(allocator, s),
        .bool => |b| try out.appendSlice(allocator, if (b) "True" else "False"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{i}));
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(allocator, formatPythonG(&buf, f));
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        else => {},
    }
}

fn appendSections(allocator: std.mem.Allocator, out: *std.ArrayList(u8), val: std.json.Value, path: []const u8) anyerror!void {
    switch (val) {
        .object => |obj| {
            var wrote_scalars = false;
            var it = obj.iterator();
            while (it.next()) |e| {
                if (isSectionScalar(e.value_ptr.*)) {
                    if (!wrote_scalars) {
                        if (out.items.len > 0) try out.appendSlice(allocator, "\n\n");
                        if (path.len > 0) try out.print(allocator, "[{s}]\n", .{path});
                        wrote_scalars = true;
                    } else {
                        try out.append(allocator, '\n');
                    }
                    try out.appendSlice(allocator, e.key_ptr.*);
                    try out.appendSlice(allocator, ": ");
                    try appendSectionScalarStr(allocator, out, e.value_ptr.*);
                }
            }
            var it2 = obj.iterator();
            while (it2.next()) |e| {
                if (!isSectionScalar(e.value_ptr.*)) {
                    const child = if (path.len > 0) try std.fmt.allocPrint(allocator, "{s}.{s}", .{ path, e.key_ptr.* }) else try allocator.dupe(u8, e.key_ptr.*);
                    defer allocator.free(child);
                    try appendSections(allocator, out, e.value_ptr.*, child);
                }
            }
        },
        .array => |arr| {
            var all_scalar = arr.items.len > 0;
            for (arr.items) |it| {
                if (!isSectionScalar(it)) {
                    all_scalar = false;
                    break;
                }
            }
            if (all_scalar) {
                if (out.items.len > 0) try out.appendSlice(allocator, "\n\n");
                if (path.len > 0) try out.print(allocator, "[{s}]\n", .{path});
                for (arr.items, 0..) |it, i| {
                    if (i > 0) try out.append(allocator, '\n');
                    try out.appendSlice(allocator, "- ");
                    try appendSectionScalarStr(allocator, out, it);
                }
                return;
            }
            for (arr.items, 0..) |it, i| {
                const child = if (path.len > 0)
                    try std.fmt.allocPrint(allocator, "{s} {d}/{d}", .{ path, i + 1, arr.items.len })
                else
                    try std.fmt.allocPrint(allocator, "{d}/{d}", .{ i + 1, arr.items.len });
                defer allocator.free(child);
                try appendSections(allocator, out, it, child);
            }
        },
        else => {
            if (out.items.len > 0) try out.appendSlice(allocator, "\n\n");
            if (path.len > 0) try out.print(allocator, "[{s}]\n", .{path});
            try appendSectionScalarStr(allocator, out, val);
        },
    }
}

pub const Alias = struct {
    code: []u8,
    token_id: u32,
};

pub fn deinitAliases(allocator: std.mem.Allocator, list: []Alias) void {
    for (list) |a| allocator.free(a.code);
    allocator.free(list);
}

fn isAllSingleAsciiAlpha(labels: []const []const u8) bool {
    if (labels.len == 0) return false;
    for (labels) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len != 1 or !std.ascii.isAlphabetic(s[0])) return false;
    }
    return true;
}

pub fn optionCodes(allocator: std.mem.Allocator, labels: []const []const u8, scheme: u32) ![][]u8 {
    const out = try allocator.alloc([]u8, labels.len);
    errdefer allocator.free(out);
    var filled: usize = 0;
    errdefer for (out[0..filled]) |s| allocator.free(s);

    if (isAllSingleAsciiAlpha(labels)) {
        for (labels, 0..) |raw, i| {
            out[i] = try allocator.dupe(u8, std.mem.trim(u8, raw, " \t\r\n"));
            filled += 1;
        }
        return out;
    }
    if (labels.len <= 26) {
        for (0..labels.len) |i| {
            out[i] = try allocator.dupe(u8, &.{@as(u8, 'A') + @as(u8, @intCast(i))});
            filled += 1;
        }
        return out;
    }
    if (scheme == 2) {
        for (0..labels.len) |i| {
            if (i < 26) {
                out[i] = try allocator.dupe(u8, &.{@as(u8, 'A') + @as(u8, @intCast(i))});
            } else {
                const j = i - 26;
                out[i] = try allocator.dupe(u8, &.{ @as(u8, 'A') + @as(u8, @intCast(j / 26)), @as(u8, 'A') + @as(u8, @intCast(j % 26)) });
            }
            filled += 1;
        }
        return out;
    }
    for (0..labels.len) |i| {
        out[i] = try std.fmt.allocPrint(allocator, "{d:0>2}", .{i});
        filled += 1;
    }
    return out;
}

fn tryTakeSingleToken(allocator: std.mem.Allocator, tok: *const BpeTokenizer, raw: []const u8, used: *std.AutoHashMapUnmanaged(u32, void)) !?u32 {
    const enc = try tok.encode(allocator, raw, false);
    defer allocator.free(enc);
    if (enc.len != 1) return null;
    if (used.contains(enc[0])) return null;
    try used.put(allocator, enc[0], {});
    return enc[0];
}

pub fn aliases(allocator: std.mem.Allocator, tok: *const BpeTokenizer, labels: []const []const u8, scheme: u32) ![]Alias {
    const codes = try optionCodes(allocator, labels, scheme);
    defer {
        for (codes) |c| allocator.free(c);
        allocator.free(codes);
    }
    var used = std.AutoHashMapUnmanaged(u32, void).empty;
    defer used.deinit(allocator);

    const out = try allocator.alloc(Alias, codes.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |a| allocator.free(a.code);
        allocator.free(out);
    }

    for (codes, 0..) |c, i| {
        if (try tryTakeSingleToken(allocator, tok, c, &used)) |tid| {
            out[i] = .{ .code = try allocator.dupe(u8, c), .token_id = tid };
            filled += 1;
            continue;
        }
        var found: ?Alias = null;
        // _FALLBACK_POOL: A..Z, 00..99, a..z, #0..#199, AA..ZZ
        for (0..26) |k| {
            const s = [_]u8{@as(u8, 'A') + @as(u8, @intCast(k))};
            if (try tryTakeSingleToken(allocator, tok, &s, &used)) |tid| {
                found = .{ .code = try allocator.dupe(u8, &s), .token_id = tid };
                break;
            }
        }
        if (found == null) {
            for (0..100) |k| {
                var fb: [4]u8 = undefined;
                const s = try std.fmt.bufPrint(&fb, "{d:0>2}", .{k});
                if (try tryTakeSingleToken(allocator, tok, s, &used)) |tid| {
                    found = .{ .code = try allocator.dupe(u8, s), .token_id = tid };
                    break;
                }
            }
        }
        if (found == null) {
            for (0..26) |k| {
                const s = [_]u8{@as(u8, 'a') + @as(u8, @intCast(k))};
                if (try tryTakeSingleToken(allocator, tok, &s, &used)) |tid| {
                    found = .{ .code = try allocator.dupe(u8, &s), .token_id = tid };
                    break;
                }
            }
        }
        if (found == null) {
            for (0..200) |k| {
                var fb: [8]u8 = undefined;
                const s = try std.fmt.bufPrint(&fb, "#{d}", .{k});
                if (try tryTakeSingleToken(allocator, tok, s, &used)) |tid| {
                    found = .{ .code = try allocator.dupe(u8, s), .token_id = tid };
                    break;
                }
            }
        }
        if (found == null) {
            outer: for (0..26) |a_i| {
                for (0..26) |b_i| {
                    const s = [_]u8{ @as(u8, 'A') + @as(u8, @intCast(a_i)), @as(u8, 'A') + @as(u8, @intCast(b_i)) };
                    if (try tryTakeSingleToken(allocator, tok, &s, &used)) |tid| {
                        found = .{ .code = try allocator.dupe(u8, &s), .token_id = tid };
                        break :outer;
                    }
                }
            }
        }
        out[i] = found orelse return error.NoSingleTokenAlias;
        filled += 1;
    }
    return out;
}

pub const TokenGroup = struct {
    ids: [3]u32 = .{ 0, 0, 0 },
    len: u8 = 0,
};

pub fn numberIds(allocator: std.mem.Allocator, tok: *const BpeTokenizer, grid: Grid, scale: i64) !?[]TokenGroup {
    const groups = try allocator.alloc(TokenGroup, grid.size);
    errdefer allocator.free(groups);

    const sc_f: f64 = @floatFromInt(scale);
    for (0..grid.size) |i| {
        const val = grid.valueAt(i) * sc_f;
        const n_f = @round(val);
        if (!std.math.approxEqAbs(f64, n_f, val, 1e-6)) {
            allocator.free(groups);
            return null;
        }
        const n_i: i64 = @intFromFloat(n_f);
        var buf1: [32]u8 = undefined;
        var buf2: [34]u8 = undefined;
        const s1 = try std.fmt.bufPrint(&buf1, "{d}", .{n_i});
        const s2 = try std.fmt.bufPrint(&buf2, " {d}", .{n_i});
        const enc1 = try tok.encode(allocator, s1, false);
        defer allocator.free(enc1);
        if (enc1.len != 1) {
            allocator.free(groups);
            return null;
        }
        var tg = TokenGroup{};
        tg.ids[0] = enc1[0];
        tg.len = 1;
        const enc2 = try tok.encode(allocator, s2, false);
        defer allocator.free(enc2);
        if (enc2.len == 1 and enc2[0] != enc1[0]) {
            tg.ids[1] = enc2[0];
            tg.len = 2;
        }
        groups[i] = tg;
    }
    return groups;
}

pub const YesNoIds = struct { yes: [3]u32, yes_len: u8, no: [3]u32, no_len: u8 };

pub fn yesNoIds(allocator: std.mem.Allocator, tok: *const BpeTokenizer) !YesNoIds {
    var out: YesNoIds = .{
        .yes = .{ 0, 0, 0 },
        .yes_len = 0,
        .no = .{ 0, 0, 0 },
        .no_len = 0,
    };
    for ([_][]const u8{ "yes", "Yes", "YES" }) |form| {
        const enc = try tok.encode(allocator, form, false);
        defer allocator.free(enc);
        if (enc.len == 1) {
            var dup = false;
            for (out.yes[0..out.yes_len]) |t| if (t == enc[0]) {
                dup = true;
                break;
            };
            if (!dup) {
                out.yes[out.yes_len] = enc[0];
                out.yes_len += 1;
            }
        }
    }
    for ([_][]const u8{ "no", "No", "NO" }) |form| {
        const enc = try tok.encode(allocator, form, false);
        defer allocator.free(enc);
        if (enc.len == 1) {
            var dup = false;
            for (out.no[0..out.no_len]) |t| if (t == enc[0]) {
                dup = true;
                break;
            };
            if (!dup) {
                out.no[out.no_len] = enc[0];
                out.no_len += 1;
            }
        }
    }
    if (out.yes_len == 0 or out.no_len == 0) return error.MissingYesNoTokens;
    return out;
}

pub fn singleChoiceIds(
    allocator: std.mem.Allocator,
    tok: *const BpeTokenizer,
    labels: []const []const u8,
    scheme: u32,
) ![]TokenGroup {
    const al = try aliases(allocator, tok, labels, scheme);
    defer deinitAliases(allocator, al);
    const out = try allocator.alloc(TokenGroup, al.len);
    errdefer allocator.free(out);
    for (al, 0..) |item, i| {
        var tg = TokenGroup{};
        tg.ids[0] = item.token_id;
        tg.len = 1;
        const sp_code = try std.fmt.allocPrint(allocator, " {s}", .{item.code});
        defer allocator.free(sp_code);
        const enc = try tok.encode(allocator, sp_code, false);
        defer allocator.free(enc);
        if (enc.len == 1 and enc[0] != item.token_id) {
            tg.ids[1] = enc[0];
            tg.len = 2;
        }
        out[i] = tg;
    }
    return out;
}

pub fn scoreIds(allocator: std.mem.Allocator, tok: *const BpeTokenizer, k: usize) ![]TokenGroup {
    const out = try allocator.alloc(TokenGroup, k);
    errdefer allocator.free(out);
    for (0..k) |i| {
        var db: [16]u8 = undefined;
        const s = try std.fmt.bufPrint(&db, "{d}", .{i});
        const enc = try tok.encode(allocator, s, false);
        defer allocator.free(enc);
        if (enc.len != 1) return error.ScoreDigitNotSingleToken;
        out[i] = .{ .ids = .{ enc[0], 0, 0 }, .len = 1 };
    }
    return out;
}

pub fn gridUsesNumbers(allocator: std.mem.Allocator, tok: *const BpeTokenizer, d1_numbers: bool, grid: Grid, scale: i64) !bool {
    if (!d1_numbers) return false;
    const ids = (try numberIds(allocator, tok, grid, scale)) orelse return false;
    allocator.free(ids);
    return true;
}

fn edgeLegend(allocator: std.mem.Allocator, tok: *const BpeTokenizer, d1_numbers: bool, d1_codes: u32) ![]u8 {
    if (try gridUsesNumbers(allocator, tok, d1_numbers, box_mod.THOUSANDTHS, 1000)) {
        return allocator.dupe(u8, "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge.");
    }
    var labels = try allocator.alloc([]u8, box_mod.GRID.size);
    defer {
        for (labels) |l| allocator.free(l);
        allocator.free(labels);
    }
    for (0..box_mod.GRID.size) |i| {
        labels[i] = try std.fmt.allocPrint(allocator, "{d}", .{i});
    }
    const al = try aliases(allocator, tok, labels, d1_codes);
    defer deinitAliases(allocator, al);
    return std.fmt.allocPrint(
        allocator,
        "Each edge is a code on a {d}-value scale: {s} is 0 (top or left), {s} is 1 (bottom or right). Values are equally spaced.",
        .{ box_mod.GRID.size, al[0].code, al[al.len - 1].code },
    );
}

pub fn questionBlock(
    allocator: std.mem.Allocator,
    tok: *const BpeTokenizer,
    q: *const QuestionSpec,
    d1_numbers: bool,
    d1_codes: u32,
    d1_prompt: u32,
    option_style: OptionStyle,
) ![]u8 {
    const said = if (q.instructions_media != null) SPOKEN_MARKER else (q.instructions_text orelse return error.MissingInstructions);
    switch (q.qtype) {
        .box => {
            const legend = try edgeLegend(allocator, tok, d1_numbers, d1_codes);
            defer allocator.free(legend);
            const is_num = try gridUsesNumbers(allocator, tok, d1_numbers, box_mod.THOUSANDTHS, 1000);
            const one = if (is_num) "one number" else "one code";
            return std.fmt.allocPrint(
                allocator,
                "{s}\n\nPresence is yes or no. {s} Reply with yes or no at present, then {s} at top, bottom, left and right.",
                .{ said, legend, one },
            );
        },
        .boxes => {
            const legend = try edgeLegend(allocator, tok, d1_numbers, d1_codes);
            defer allocator.free(legend);
            const most = if (d1_prompt <= 1) "16 at most, " else "";
            return std.fmt.allocPrint(
                allocator,
                "{s}\n\nEvery one of them, {s}in reading order (left edge, then top). Present k is yes when there are at least k. {s} Reply with yes or no at each present, then its top, bottom, left and right.",
                .{ said, most, legend },
            );
        },
        .number => {
            if (q.isEstimate()) {
                const g = try q.estimateGrid();
                var lo_b: [64]u8 = undefined;
                var hi_b: [64]u8 = undefined;
                var st_b: [64]u8 = undefined;
                const lo_s = formatPythonG(&lo_b, g.low);
                const hi_s = formatPythonG(&hi_b, g.high);
                const st_s = formatPythonG(&st_b, g.step());
                const unit_s = if (q.unit) |u| try std.fmt.allocPrint(allocator, " {s}", .{u}) else try allocator.dupe(u8, "");
                defer allocator.free(unit_s);

                if (try gridUsesNumbers(allocator, tok, d1_numbers, g, 1)) {
                    return std.fmt.allocPrint(
                        allocator,
                        "{s}\n\nEstimate from {s} to {s}{s}, in steps of {s}. Reply with the number only.",
                        .{ said, lo_s, hi_s, unit_s, st_s },
                    );
                }
                var first_code: []u8 = undefined;
                var last_code: []u8 = undefined;
                if (g.size <= 10) {
                    first_code = try allocator.dupe(u8, "0");
                    last_code = try std.fmt.allocPrint(allocator, "{d}", .{g.size - 1});
                } else {
                    var labels = try allocator.alloc([]u8, g.size);
                    defer {
                        for (labels) |l| allocator.free(l);
                        allocator.free(labels);
                    }
                    for (0..g.size) |i| labels[i] = try std.fmt.allocPrint(allocator, "{d}", .{i});
                    const al = try aliases(allocator, tok, labels, d1_codes);
                    defer deinitAliases(allocator, al);
                    first_code = try allocator.dupe(u8, al[0].code);
                    last_code = try allocator.dupe(u8, al[al.len - 1].code);
                }
                defer allocator.free(first_code);
                defer allocator.free(last_code);
                return std.fmt.allocPrint(
                    allocator,
                    "{s}\n\nEstimate from {s} to {s}{s} on {d} equally spaced values, step {s}: {s} is {s}, {s} is {s}. Reply with the code only.",
                    .{ said, lo_s, hi_s, unit_s, g.size, st_s, first_code, lo_s, last_code, hi_s },
                );
            }
            const unit_s = if (q.unit) |u| try std.fmt.allocPrint(allocator, " (unit: {s})", .{u}) else try allocator.dupe(u8, "");
            defer allocator.free(unit_s);
            return std.fmt.allocPrint(allocator, "{s}\n\nRead the number{s} from the state, or nothing if it is absent.", .{ said, unit_s });
        },
        .text, .date => {
            return std.fmt.allocPrint(allocator, "{s}\n\nRead the {s} from the state, or nothing if it is absent.", .{ said, @tagName(q.qtype) });
        },
        .choice => {
            var buf = std.ArrayList(u8).empty;
            errdefer buf.deinit(allocator);
            try buf.print(allocator, "{s}\n\nOptions:\n", .{said});
            if (q.multiple) {
                for (q.criteria_kv, 0..) |kv, i| {
                    if (i > 0) try buf.append(allocator, '\n');
                    try writeJsonStringUtf8(allocator, &buf, kv.key);
                    try buf.appendSlice(allocator, ": ");
                    try buf.appendSlice(allocator, if (kv.val != null and kv.val.?.len > 0) kv.val.? else kv.key);
                }
                try buf.appendSlice(allocator, "\n\nReply with yes or no for each option.");
            } else {
                const labels = try allocator.alloc([]const u8, q.criteria_kv.len);
                defer allocator.free(labels);
                for (q.criteria_kv, 0..) |kv, i| labels[i] = kv.key;
                const al = try aliases(allocator, tok, labels, d1_codes);
                defer deinitAliases(allocator, al);
                for (q.criteria_kv, 0..) |kv, i| {
                    if (i > 0) try buf.append(allocator, '\n');
                    const text_v = if (kv.val) |v| try allocator.dupe(u8, v) else try replaceUnderscore(allocator, kv.key);
                    defer allocator.free(text_v);
                    if (option_style == .name_desc and !isPlaceholderOpt(kv.key) and !std.mem.eql(u8, kv.key, text_v)) {
                        try buf.print(allocator, "{s} {s}: {s}", .{ al[i].code, kv.key, text_v });
                    } else {
                        try buf.print(allocator, "{s} {s}", .{ al[i].code, text_v });
                    }
                }
                try buf.appendSlice(allocator, "\n\nReply with the option code only.");
            }
            return buf.toOwnedSlice(allocator);
        },
        .noul => {
            if (q.has_noul_criteria) {
                return std.fmt.allocPrint(
                    allocator,
                    "{s}\nYes: {s}\nNo: {s}\n\nReply with yes or no only.",
                    .{ said, q.noul_true orelse "None", q.noul_false orelse "None" },
                );
            }
            return std.fmt.allocPrint(allocator, "{s}\n\nReply with yes or no only.", .{said});
        },
        .score => {
            var buf = std.ArrayList(u8).empty;
            errdefer buf.deinit(allocator);
            try buf.print(allocator, "{s}\n\n", .{said});
            for (q.criteria_list, 0..) |lvl, i| {
                try buf.print(allocator, "{d} {s}\n", .{ i, lvl });
            }
            try buf.print(allocator, "\nReply with a single digit 0-{d} only.", .{q.criteria_list.len - 1});
            return buf.toOwnedSlice(allocator);
        },
    }
}

fn replaceUnderscore(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    const out = try allocator.dupe(u8, s);
    for (out) |*c| if (c.* == '_') {
        c.* = ' ';
    };
    return out;
}

fn isPlaceholderOpt(s: []const u8) bool {
    if (!std.mem.startsWith(u8, s, "opt") or s.len <= 3) return false;
    for (s[3..]) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

pub const TokenSpan = struct {
    start: usize,
    end: usize,
};

pub fn encodeWithByteOffsets(
    allocator: std.mem.Allocator,
    tok: *const BpeTokenizer,
    text: []const u8,
) !struct { ids: []u32, spans: []TokenSpan } {
    const ids = try tok.encode(allocator, text, false);
    errdefer allocator.free(ids);
    const spans = try allocator.alloc(TokenSpan, ids.len);
    errdefer allocator.free(spans);

    var cur: usize = 0;
    for (ids, 0..) |id, i| {
        const b = tok.decodedTokenBytes(id, false);
        const start = cur;
        const next = @min(text.len, cur + b.len);
        spans[i] = .{ .start = start, .end = next };
        cur = next;
    }
    return .{ .ids = ids, .spans = spans };
}

pub fn markedSuffix(
    allocator: std.mem.Allocator,
    tok: *const BpeTokenizer,
    body: []const u8,
    names: []const []const u8,
    lead: []const u8,
    after: []const u8,
) !struct { text: []u8, offsets: []i32 } {
    var plain_body = try escapePlain(allocator, tok, body, false);
    defer plain_body.deinit(allocator);

    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    try buf.print(allocator, "{s}{s}\n{s}assistant\n{s}", .{ plain_body.text, IM_END, IM_START, lead });

    var ends = try allocator.alloc(usize, names.len);
    defer allocator.free(ends);

    for (names, 0..) |name, i| {
        if (i > 0) try buf.append(allocator, '\n');
        var pn = try escapePlain(allocator, tok, name, false);
        defer pn.deinit(allocator);
        try buf.appendSlice(allocator, pn.text);
        try buf.append(allocator, ':');
        ends[i] = buf.items.len;
    }

    if (after.len > 0) {
        const probe = try std.fmt.allocPrint(allocator, "{s}{s}", .{ buf.items, after });
        defer allocator.free(probe);
        const probe_ids = try tok.encode(allocator, probe, false);
        defer allocator.free(probe_ids);
        if (probe_ids.len > 0) {
            const last_bytes = std.mem.trimEnd(u8, tok.decodedTokenBytes(probe_ids[probe_ids.len - 1], false), " \t\r\n");
            if (std.mem.endsWith(u8, last_bytes, ":")) {
                try buf.appendSlice(allocator, after);
            }
        }
    }

    const enc = try encodeWithByteOffsets(allocator, tok, buf.items);
    defer allocator.free(enc.ids);
    defer allocator.free(enc.spans);
    if (enc.ids.len == 0) return error.EmptySuffixTokens;

    const offsets = try allocator.alloc(i32, names.len);
    errdefer allocator.free(offsets);

    for (ends, 0..) |chars, ni| {
        const target_byte = chars - 1;
        var found_idx: ?usize = null;
        var stop_byte: usize = 0;
        for (enc.spans, 0..) |sp, ti| {
            if (sp.start <= target_byte and target_byte < sp.end) {
                if (found_idx != null) return error.SlotMarkerAmbiguous;
                found_idx = ti;
                stop_byte = sp.end;
            }
        }
        const idx = found_idx orelse return error.SlotMarkerNotFound;
        if (stop_byte > chars and std.mem.trim(u8, buf.items[chars..stop_byte], " \t\r\n").len > 0) {
            return error.SlotMarkerTrailingText;
        }
        const dec_tok = std.mem.trimEnd(u8, tok.decodedTokenBytes(enc.ids[idx], false), " \t\r\n");
        if (!std.mem.endsWith(u8, dec_tok, ":")) return error.SlotMarkerNotColon;
        offsets[ni] = @as(i32, @intCast(idx)) - @as(i32, @intCast(enc.ids.len - 1));
    }

    return .{ .text = try buf.toOwnedSlice(allocator), .offsets = offsets };
}

pub const SuffixLayout = struct {
    text: []u8,
    offsets: []i32,

    pub fn deinit(self: *SuffixLayout, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.offsets);
    }
};

pub fn suffixLayout(
    allocator: std.mem.Allocator,
    tok: *const BpeTokenizer,
    q: *const QuestionSpec,
    lead: []const u8,
    d1_numbers: bool,
    d1_codes: u32,
    d1_prompt: u32,
    option_style: OptionStyle,
) !SuffixLayout {
    const body = try questionBlock(allocator, tok, q, d1_numbers, d1_codes, d1_prompt, option_style);
    defer allocator.free(body);

    if (q.isRead()) {
        const res = try markedSuffix(allocator, tok, body, &.{ "start", "end" }, lead, "");
        return .{ .text = res.text, .offsets = res.offsets };
    }
    if (q.qtype == .box) {
        const res = try markedSuffix(allocator, tok, body, &.{ "present", "top", "bottom", "left", "right" }, lead, "");
        return .{ .text = res.text, .offsets = res.offsets };
    }
    if (q.qtype == .boxes) {
        const blocks = q.boxesBlocks();
        var names = try allocator.alloc([]u8, blocks * 5);
        defer {
            for (names) |n| allocator.free(n);
            allocator.free(names);
        }
        const edge_names = [5][]const u8{ "present", "top", "bottom", "left", "right" };
        for (0..blocks) |bi| {
            for (edge_names, 0..) |en, ei| {
                names[bi * 5 + ei] = try std.fmt.allocPrint(allocator, "{s} {d}", .{ en, bi + 1 });
            }
        }
        const after: []const u8 = if (blocks < box_mod.INSTANCES or d1_prompt > 1) "\n" else "";
        const res = try markedSuffix(allocator, tok, body, names, lead, after);
        return .{ .text = res.text, .offsets = res.offsets };
    }
    if (q.qtype == .choice and q.multiple) {
        var names = try allocator.alloc([]u8, q.criteria_kv.len);
        defer {
            for (names) |n| allocator.free(n);
            allocator.free(names);
        }
        for (q.criteria_kv, 0..) |kv, i| {
            var tmp = std.ArrayList(u8).empty;
            errdefer tmp.deinit(allocator);
            try writeJsonStringUtf8(allocator, &tmp, kv.key);
            names[i] = try tmp.toOwnedSlice(allocator);
        }
        const res = try markedSuffix(allocator, tok, body, names, lead, "");
        return .{ .text = res.text, .offsets = res.offsets };
    }
    var plain_body = try escapePlain(allocator, tok, body, false);
    defer plain_body.deinit(allocator);
    const text = try std.fmt.allocPrint(allocator, "{s}{s}\n{s}assistant\n{s}", .{ plain_body.text, IM_END, IM_START, lead });
    const offsets = try allocator.alloc(i32, 1);
    offsets[0] = 0;
    return .{ .text = text, .offsets = offsets };
}

pub fn buildPrefixText(
    allocator: std.mem.Allocator,
    tok: *const BpeTokenizer,
    bos: []const u8,
    state: ?std.json.Value,
    style: StateStyle,
    system: SystemMode,
    media_markup: []const u8,
) !struct { prefix: []u8, state_block_raw: ?[]u8, state_text_raw: []u8, tail_escaped: []u8, boundaries: []usize } {
    const turn = if (system == .d1)
        try std.fmt.allocPrint(allocator, "{s}system\n{s}{s}\n", .{ IM_START, D1_SYSTEM_PROMPT, IM_END })
    else
        try allocator.dupe(u8, "");
    defer allocator.free(turn);

    const blk_opt = try renderStateBlock(allocator, state, style);
    if (blk_opt) |blk_raw| {
        errdefer allocator.free(blk_raw);
        var pl = try escapePlain(allocator, tok, blk_raw, true);
        errdefer pl.deinit(allocator);
        const state_txt_len = if (blk_raw.len >= 2) blk_raw.len - 2 else 0;
        const state_text_raw = try allocator.dupe(u8, blk_raw[0..state_txt_len]);
        errdefer allocator.free(state_text_raw);
        const tail = try std.fmt.allocPrint(allocator, "{s}\nQUESTION:\n", .{pl.text});
        errdefer allocator.free(tail);
        const prefix = try std.fmt.allocPrint(allocator, "{s}{s}{s}user\n{s}{s}", .{ bos, turn, IM_START, media_markup, tail });
        const bounds = pl.boundaries.?;
        allocator.free(pl.text);
        return .{
            .prefix = prefix,
            .state_block_raw = blk_raw,
            .state_text_raw = state_text_raw,
            .tail_escaped = tail,
            .boundaries = bounds,
        };
    }

    const prefix = try std.fmt.allocPrint(allocator, "{s}{s}{s}user\n{s}", .{ bos, turn, IM_START, media_markup });
    errdefer allocator.free(prefix);
    const bounds = try allocator.alloc(usize, 1);
    bounds[0] = 0;
    return .{
        .prefix = prefix,
        .state_block_raw = null,
        .state_text_raw = try allocator.dupe(u8, ""),
        .tail_escaped = try allocator.dupe(u8, ""),
        .boundaries = bounds,
    };
}

pub fn buildStatePositions(
    allocator: std.mem.Allocator,
    tok: *const BpeTokenizer,
    prefix: []const u8,
    full_text: []const u8,
    state: ?std.json.Value,
    style: StateStyle,
    state_text_raw: []const u8,
    tail_escaped: []const u8,
    boundaries: []const usize,
) !pointer_mod.StatePositions {
    if (!std.mem.startsWith(u8, full_text, prefix)) return error.InvalidPromptPrefix;
    const start: usize = if (state == null or state.? == .null)
        prefix.len
    else blk: {
        if (!std.mem.endsWith(u8, prefix, tail_escaped)) return error.StateRenderingMismatch;
        break :blk prefix.len - tail_escaped.len;
    };

    const enc = try encodeWithByteOffsets(allocator, tok, full_text);
    defer allocator.free(enc.ids);
    defer allocator.free(enc.spans);

    // bisect_right(boundaries, state_text_raw.len) - 1
    var lo_b: usize = 0;
    var hi_b: usize = boundaries.len;
    while (lo_b < hi_b) {
        const mid = lo_b + (hi_b - lo_b) / 2;
        if (boundaries[mid] <= state_text_raw.len) lo_b = mid + 1 else hi_b = mid;
    }
    const stop = start + (lo_b - 1);

    const offsets = try allocator.alloc(?[2]usize, enc.spans.len);
    errdefer allocator.free(offsets);
    const valid = try allocator.alloc(bool, enc.spans.len);
    errdefer allocator.free(valid);

    var last_valid: usize = 0;
    for (enc.spans, 0..) |sp, i| {
        const a = sp.start;
        const b = sp.end;
        var span: ?[2]usize = null;
        const lo = @max(a, start);
        const hi = @min(b, stop);
        if (lo < hi and
            std.mem.trim(u8, full_text[a..lo], " \t\r\n").len == 0 and
            std.mem.trim(u8, full_text[hi..b], " \t\r\n").len == 0)
        {
            const left = boundaries[lo - start];
            const right = boundaries[hi - start];
            if (left < right and right <= state_text_raw.len and std.mem.trim(u8, state_text_raw[left..right], " \t\r\n").len > 0) {
                span = .{ left, right };
            }
        }
        offsets[i] = span;
        valid[i] = (i == 0 or span != null);
        if (valid[i]) last_valid = i;
    }
    if (offsets.len == 0 or offsets[0] != null) return error.TemplateBosExpectedAtZero;

    const is_json_only_obj = state != null and state.? != .null and state.? != .string and style != .sections;
    const paths = if (is_json_only_obj)
        try json_spans.stringPaths(allocator, state_text_raw)
    else
        try allocator.alloc(json_spans.StringPath, 0);

    return .{
        .allocator = allocator,
        .text = try allocator.dupe(u8, state_text_raw),
        .offsets = offsets,
        .paths = paths,
        .valid = valid,
        .pointer_len = last_valid + 1,
    };
}

pub fn probabilitiesSoftmax(
    allocator: std.mem.Allocator,
    scores: []const f64,
    temp: f64,
) ![]f64 {
    const out = try allocator.alloc(f64, scores.len);
    var mx: f64 = -std.math.inf(f64);
    for (scores, 0..) |s, i| {
        const v = if (temp == 1.0) s else s / temp;
        out[i] = v;
        mx = @max(mx, v);
    }
    var sum: f64 = 0.0;
    for (out) |*v| {
        v.* = @exp(v.* - mx);
        sum += v.*;
    }
    for (out) |*v| v.* /= sum;
    return out;
}

pub fn isIdkText(allocator: std.mem.Allocator, raw: []const u8) !bool {
    var trimmed = std.mem.trim(u8, raw, " \t\r\n");
    while (trimmed.len > 0 and (trimmed[trimmed.len - 1] == '.' or trimmed[trimmed.len - 1] == '!')) {
        trimmed = trimmed[0 .. trimmed.len - 1];
    }
    const lower = try allocator.alloc(u8, trimmed.len);
    defer allocator.free(lower);
    for (trimmed, 0..) |c, i| lower[i] = std.ascii.toLower(c);
    // Replace U+2019 right single quotation mark with ASCII '
    var norm = std.ArrayList(u8).empty;
    defer norm.deinit(allocator);
    var i: usize = 0;
    while (i < lower.len) {
        if (i + 3 <= lower.len and std.mem.eql(u8, lower[i..][0..3], "\u{2019}")) {
            try norm.append(allocator, '\'');
            i += 3;
        } else {
            try norm.append(allocator, lower[i]);
            i += 1;
        }
    }
    return std.mem.eql(u8, norm.items, "i don't know") or
        std.mem.eql(u8, norm.items, "i do not know") or
        std.mem.eql(u8, norm.items, "i don't know the answer") or
        std.mem.eql(u8, norm.items, "i do not know the answer");
}

pub fn choicePickIndex(probs: []const f64, abstain_idx: ?usize, abstain_below: ?f64) usize {
    var best: usize = 0;
    for (probs, 0..) |p, i| {
        if (p > probs[best]) best = i;
    }
    const ab_idx = abstain_idx orelse return best;
    const thresh = abstain_below orelse return best;
    var other_total: f64 = 0.0;
    var other_max: f64 = 0.0;
    for (probs, 0..) |p, i| {
        if (i == ab_idx) continue;
        other_total += p;
        if (p > other_max) other_max = p;
    }
    if (other_total <= 0.0 or other_max < thresh * other_total) return ab_idx;
    return best;
}

pub fn scoreLevel(probs: []const f64, readout: ScoreReadout) f64 {
    var total: f64 = 0.0;
    for (probs) |p| total += p;
    if (total <= 0.0) total = 1.0;
    switch (readout) {
        .mean => {
            var s: f64 = 0.0;
            for (probs, 0..) |p, i| s += @as(f64, @floatFromInt(i)) * (p / total);
            return s;
        },
        .median => {
            var mass: f64 = 0.0;
            for (probs, 0..) |p, i| {
                mass += p / total;
                if (mass >= 0.5) return @floatFromInt(i);
            }
            return @floatFromInt(probs.len - 1);
        },
        .argmax => {
            var best: usize = 0;
            for (probs, 0..) |p, i| {
                if (p > probs[best]) best = i;
            }
            return @floatFromInt(best);
        },
    }
}

test "d1 prompt helpers format numbers, optionCodes, and abstain/score logic" {
    var b: [64]u8 = undefined;
    try std.testing.expectEqualStrings("0", formatPythonG(&b, 0.0));
    try std.testing.expectEqualStrings("10", formatPythonG(&b, 10.0));
    try std.testing.expectEqualStrings("0.25", formatPythonG(&b, 0.25));

    const labs = [_][]const u8{ "billing", "shipping", "other" };
    const codes = try optionCodes(std.testing.allocator, &labs, 2);
    defer {
        for (codes) |c| std.testing.allocator.free(c);
        std.testing.allocator.free(codes);
    }
    try std.testing.expectEqualStrings("A", codes[0]);
    try std.testing.expectEqualStrings("B", codes[1]);
    try std.testing.expectEqualStrings("C", codes[2]);

    try std.testing.expect(try isIdkText(std.testing.allocator, "I don\u{2019}t know."));
    try std.testing.expect(!(try isIdkText(std.testing.allocator, "Insufficient evidence")));

    const p = [_]f64{ 0.1, 0.3, 0.6 };
    try std.testing.expectEqual(@as(f64, 2.0), scoreLevel(&p, .median));
    try std.testing.expectEqual(@as(f64, 2.0), scoreLevel(&p, .argmax));
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), scoreLevel(&p, .mean), 1e-12);
}
