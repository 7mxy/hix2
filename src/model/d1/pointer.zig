//! Parameter-free pointer span extraction over normalized state hidden states (`pointer.py` parity).
const std = @import("std");
const json_spans = @import("json_spans.zig");

pub const SPAN_CAP_TEXT: usize = 512;
pub const SPAN_CAP_NUMBER: usize = 32;
pub const SPAN_CAP_DATE: usize = 32;

pub fn spanCap(kind: []const u8) usize {
    if (std.mem.eql(u8, kind, "number") or std.mem.eql(u8, kind, "date")) return SPAN_CAP_NUMBER;
    return SPAN_CAP_TEXT;
}

pub const StatePositions = struct {
    allocator: std.mem.Allocator,
    text: []u8,
    /// Map token index -> UTF-8 byte span `[start, end)` in `text` (or null for template/media tokens + BOS 0).
    offsets: []?[2]usize,
    paths: []json_spans.StringPath,
    valid: []bool,
    pointer_len: usize,

    pub fn deinit(self: *StatePositions) void {
        self.allocator.free(self.text);
        self.allocator.free(self.offsets);
        json_spans.deinitStringPaths(self.allocator, self.paths);
        self.allocator.free(self.valid);
    }

    pub const ReadSpan = struct {
        text: ?[]u8,
        span: ?[2]usize,
        path: ?[]u8,

        pub fn deinit(self: *ReadSpan, allocator: std.mem.Allocator) void {
            if (self.text) |t| allocator.free(t);
            if (self.path) |p| allocator.free(p);
        }
    };

    fn utf8CodepointIndex(s: []const u8, byte_pos: usize) usize {
        const clamped = @min(byte_pos, s.len);
        return std.unicode.utf8CountCodepoints(s[0..clamped]) catch clamped;
    }

    pub fn read(self: *const StatePositions, allocator: std.mem.Allocator, first: usize, last: usize, max_tokens: usize) !ReadSpan {
        if (first == 0 and last == 0) {
            return .{ .text = null, .span = null, .path = null };
        }
        if (first == 0 or first > last or last >= self.offsets.len or (last - first) >= max_tokens) {
            return error.InvalidPointerEndpoints;
        }
        const a = self.offsets[first] orelse return error.PointerLeavesStateText;
        const b = self.offsets[last] orelse return error.PointerLeavesStateText;

        var s0 = a[0];
        var s1 = b[1];
        if (s0 > s1 or s1 > self.text.len) return error.InvalidPointerEndpoints;
        while (s0 < s1 and std.ascii.isWhitespace(self.text[s0])) s0 += 1;
        while (s1 > s0 and std.ascii.isWhitespace(self.text[s1 - 1])) s1 -= 1;

        var held_count: usize = 0;
        var held_idx: usize = 0;
        for (self.paths, 0..) |p, i| {
            if (p.start < s1 and s0 < p.end) {
                held_count += 1;
                held_idx = i;
            }
        }
        if (held_count == 1) {
            const hp = self.paths[held_idx];
            const cs0 = @max(s0, hp.start);
            const cs1 = @min(s1, hp.end);
            const dec_text = try json_spans.jsonText(allocator, self.text[cs0..cs1]);
            errdefer allocator.free(dec_text);
            const p_dup = try allocator.dupe(u8, hp.path);
            return .{
                .text = dec_text,
                .span = .{ utf8CodepointIndex(self.text, cs0), utf8CodepointIndex(self.text, cs1) },
                .path = p_dup,
            };
        }
        return .{
            .text = try allocator.dupe(u8, self.text[s0..s1]),
            .span = .{ utf8CodepointIndex(self.text, s0), utf8CodepointIndex(self.text, s1) },
            .path = null,
        };
    }
};

/// Given `start_query` [hidden] and `end_query` [hidden] f32/f16 and `states` [T, hidden],
/// scores dot product / sqrt(D) masked by `valid[0..T]`, applies log_softmax over [0..T),
/// returns best `(first, last, found_raw)` inside `max_tokens`.
pub fn evalPointerSpan(
    allocator: std.mem.Allocator,
    start_q: []const f32,
    end_q: []const f32,
    states: []const f32, // [T * hidden]
    hidden: usize,
    valid: []const bool,
    max_tokens: usize,
) !struct { first: usize, last: usize, found_raw: f64 } {
    const t_len = valid.len;
    std.debug.assert(start_q.len == hidden and end_q.len == hidden and states.len == t_len * hidden);
    const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(hidden)));

    const s_logits = try allocator.alloc(f64, t_len);
    defer allocator.free(s_logits);
    const e_logits = try allocator.alloc(f64, t_len);
    defer allocator.free(e_logits);

    var s_max: f64 = -std.math.inf(f64);
    var e_max: f64 = -std.math.inf(f64);
    for (0..t_len) |t| {
        if (!valid[t]) {
            s_logits[t] = -std.math.inf(f64);
            e_logits[t] = -std.math.inf(f64);
            continue;
        }
        var ds: f64 = 0.0;
        var de: f64 = 0.0;
        const row = states[t * hidden ..][0..hidden];
        for (0..hidden) |d| {
            const st = @as(f64, row[d]);
            ds += @as(f64, start_q[d]) * st;
            de += @as(f64, end_q[d]) * st;
        }
        s_logits[t] = ds * inv_sqrt;
        e_logits[t] = de * inv_sqrt;
        s_max = @max(s_max, s_logits[t]);
        e_max = @max(e_max, e_logits[t]);
    }

    var s_sum: f64 = 0.0;
    var e_sum: f64 = 0.0;
    for (0..t_len) |t| {
        if (s_logits[t] != -std.math.inf(f64)) s_sum += @exp(s_logits[t] - s_max);
        if (e_logits[t] != -std.math.inf(f64)) e_sum += @exp(e_logits[t] - e_max);
    }
    const s_lse = s_max + @log(s_sum);
    const e_lse = e_max + @log(e_sum);
    for (0..t_len) |t| {
        if (s_logits[t] != -std.math.inf(f64)) s_logits[t] -= s_lse;
        if (e_logits[t] != -std.math.inf(f64)) e_logits[t] -= e_lse;
    }

    const found_raw = 1.0 - @exp(s_logits[0]);
    if (t_len <= 1) {
        return .{ .first = 0, .last = 0, .found_raw = found_raw };
    }
    const cap = @min(max_tokens, t_len - 1);
    var best_score: f64 = -std.math.inf(f64);
    var best_first: usize = 1;
    var best_last: usize = 1;

    for (1..t_len) |first| {
        if (s_logits[first] == -std.math.inf(f64)) continue;
        const hi = @min(t_len, first + cap);
        for (first..hi) |last| {
            if (e_logits[last] == -std.math.inf(f64)) continue;
            const sc = s_logits[first] + e_logits[last];
            if (sc > best_score) {
                best_score = sc;
                best_first = first;
                best_last = last;
            }
        }
    }
    if (best_score == -std.math.inf(f64)) {
        return .{ .first = 0, .last = 0, .found_raw = found_raw };
    }
    return .{ .first = best_first, .last = best_last, .found_raw = found_raw };
}

test "evalPointerSpan picks optimal valid span within max_tokens" {
    const valid = [_]bool{ true, false, true, true, true };
    // T=5, hidden=2
    const states = [_]f32{
        0.0, 0.0, // 0: nothing
        9.0, 9.0, // 1: invalid template token
        1.0, 0.0, // 2: good start
        0.2, 0.2, // 3: mid
        0.0, 2.0, // 4: good end
    };
    const sq = [_]f32{ 5.0, 0.0 };
    const eq = [_]f32{ 0.0, 5.0 };
    const r = try evalPointerSpan(std.testing.allocator, &sq, &eq, &states, 2, &valid, 10);
    try std.testing.expectEqual(@as(usize, 2), r.first);
    try std.testing.expectEqual(@as(usize, 4), r.last);
    try std.testing.expect(r.found_raw > 0.5);
}
