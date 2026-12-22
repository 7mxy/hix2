//! Strict number, unit, and date parsers for System One `Read` spans (`parsing.py` parity).
const std = @import("std");

pub const CurrencyMark = enum { dot, comma, none, both };

const CurrencyEntry = struct {
    canonical: []const u8,
    lower: []const u8,
    mark: CurrencyMark,
    is_alpha: bool,
};

const currencies = [_]CurrencyEntry{
    .{ .canonical = "USD", .lower = "usd", .mark = .dot, .is_alpha = true },
    .{ .canonical = "GBP", .lower = "gbp", .mark = .dot, .is_alpha = true },
    .{ .canonical = "CAD", .lower = "cad", .mark = .dot, .is_alpha = true },
    .{ .canonical = "AUD", .lower = "aud", .mark = .dot, .is_alpha = true },
    .{ .canonical = "NZD", .lower = "nzd", .mark = .dot, .is_alpha = true },
    .{ .canonical = "INR", .lower = "inr", .mark = .dot, .is_alpha = true },
    .{ .canonical = "MXN", .lower = "mxn", .mark = .dot, .is_alpha = true },
    .{ .canonical = "CNY", .lower = "cny", .mark = .dot, .is_alpha = true },
    .{ .canonical = "RMB", .lower = "rmb", .mark = .dot, .is_alpha = true },
    .{ .canonical = "HKD", .lower = "hkd", .mark = .dot, .is_alpha = true },
    .{ .canonical = "SGD", .lower = "sgd", .mark = .dot, .is_alpha = true },
    .{ .canonical = "Rs.", .lower = "rs.", .mark = .dot, .is_alpha = true },
    .{ .canonical = "Rs", .lower = "rs", .mark = .dot, .is_alpha = true },
    .{ .canonical = "BRL", .lower = "brl", .mark = .comma, .is_alpha = true },
    .{ .canonical = "RUB", .lower = "rub", .mark = .comma, .is_alpha = true },
    .{ .canonical = "PLN", .lower = "pln", .mark = .comma, .is_alpha = true },
    .{ .canonical = "SEK", .lower = "sek", .mark = .comma, .is_alpha = true },
    .{ .canonical = "NOK", .lower = "nok", .mark = .comma, .is_alpha = true },
    .{ .canonical = "DKK", .lower = "dkk", .mark = .comma, .is_alpha = true },
    .{ .canonical = "TRY", .lower = "try", .mark = .comma, .is_alpha = true },
    .{ .canonical = "IDR", .lower = "idr", .mark = .none, .is_alpha = true },
    .{ .canonical = "JPY", .lower = "jpy", .mark = .none, .is_alpha = true },
    .{ .canonical = "KRW", .lower = "krw", .mark = .none, .is_alpha = true },
    .{ .canonical = "VND", .lower = "vnd", .mark = .none, .is_alpha = true },
    .{ .canonical = "CLP", .lower = "clp", .mark = .none, .is_alpha = true },
    .{ .canonical = "EUR", .lower = "eur", .mark = .both, .is_alpha = true },
    .{ .canonical = "CHF", .lower = "chf", .mark = .both, .is_alpha = true },
    .{ .canonical = "Rp.", .lower = "rp.", .mark = .none, .is_alpha = true },
    .{ .canonical = "Rp", .lower = "rp", .mark = .none, .is_alpha = true },
    .{ .canonical = "R$", .lower = "r$", .mark = .comma, .is_alpha = true },
    .{ .canonical = "kr", .lower = "kr", .mark = .comma, .is_alpha = true },
    .{ .canonical = "zł", .lower = "zł", .mark = .comma, .is_alpha = false },
    .{ .canonical = "$", .lower = "$", .mark = .dot, .is_alpha = false },
    .{ .canonical = "£", .lower = "£", .mark = .dot, .is_alpha = false },
    .{ .canonical = "₹", .lower = "₹", .mark = .dot, .is_alpha = false },
    .{ .canonical = "元", .lower = "元", .mark = .dot, .is_alpha = false },
    .{ .canonical = "₽", .lower = "₽", .mark = .comma, .is_alpha = false },
    .{ .canonical = "₺", .lower = "₺", .mark = .comma, .is_alpha = false },
    .{ .canonical = "¥", .lower = "¥", .mark = .none, .is_alpha = false },
    .{ .canonical = "￥", .lower = "￥", .mark = .none, .is_alpha = false },
    .{ .canonical = "円", .lower = "円", .mark = .none, .is_alpha = false },
    .{ .canonical = "₩", .lower = "₩", .mark = .none, .is_alpha = false },
    .{ .canonical = "₫", .lower = "₫", .mark = .none, .is_alpha = false },
    .{ .canonical = "€", .lower = "€", .mark = .both, .is_alpha = false },
};

fn isWordBoundaryBefore(s: []const u8, pos: usize) bool {
    if (pos == 0) return true;
    const c = s[pos - 1];
    return !std.ascii.isAlphanumeric(c) and c != '_';
}

fn isAlphaAfter(s: []const u8, pos: usize) bool {
    if (pos >= s.len) return false;
    return std.ascii.isAlphabetic(s[pos]);
}

fn matchCurrencyAt(lower_text: []const u8, pos: usize) ?*const CurrencyEntry {
    for (&currencies) |*c| {
        if (pos + c.lower.len > lower_text.len) continue;
        if (!std.mem.eql(u8, lower_text[pos..][0..c.lower.len], c.lower)) continue;
        if (c.is_alpha and !isWordBoundaryBefore(lower_text, pos)) continue;
        if (isAlphaAfter(lower_text, pos + c.lower.len)) continue;
        return c;
    }
    return null;
}

fn asciiLowerDup(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, s.len);
    for (s, 0..) |b, i| out[i] = std.ascii.toLower(b);
    return out;
}

pub fn writtenUnit(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    const trimmed = std.mem.trimEnd(u8, text, " \t\r\n");
    if (trimmed.len > 0 and trimmed[trimmed.len - 1] == '%') {
        return try allocator.dupe(u8, "%");
    }
    const lower = try asciiLowerDup(allocator, text);
    defer allocator.free(lower);

    var found: ?*const CurrencyEntry = null;
    var count: usize = 0;
    var i: usize = 0;
    while (i < lower.len) {
        if (matchCurrencyAt(lower, i)) |c| {
            found = c;
            count += 1;
            if (count > 1) return null;
            i += c.lower.len;
        } else {
            i += 1;
        }
    }
    if (count == 1) {
        return try allocator.dupe(u8, found.?.canonical);
    }
    return null;
}

const ScaleEntry = struct { word: []const u8, mul: f64 };
const scale_words = [_]ScaleEntry{
    .{ .word = "trillion", .mul = 1e12 },
    .{ .word = "milliarden", .mul = 1e9 },
    .{ .word = "milliarde", .mul = 1e9 },
    .{ .word = "milliards", .mul = 1e9 },
    .{ .word = "milliard", .mul = 1e9 },
    .{ .word = "millones", .mul = 1e6 },
    .{ .word = "millions", .mul = 1e6 },
    .{ .word = "milhões", .mul = 1e6 },
    .{ .word = "miliardi", .mul = 1e9 },
    .{ .word = "miliardo", .mul = 1e9 },
    .{ .word = "thousand", .mul = 1e3 },
    .{ .word = "tausend", .mul = 1e3 },
    .{ .word = "billions", .mul = 1e9 },
    .{ .word = "billion", .mul = 1e9 },
    .{ .word = "million", .mul = 1e6 },
    .{ .word = "milhão", .mul = 1e6 },
    .{ .word = "millón", .mul = 1e6 },
    .{ .word = "milione", .mul = 1e6 },
    .{ .word = "milioni", .mul = 1e6 },
    .{ .word = "crores", .mul = 1e7 },
    .{ .word = "crore", .mul = 1e7 },
    .{ .word = "lakhs", .mul = 1e5 },
    .{ .word = "lakh", .mul = 1e5 },
    .{ .word = "mio", .mul = 1e6 },
    .{ .word = "mln", .mul = 1e6 },
    .{ .word = "mrd", .mul = 1e9 },
    .{ .word = "mil", .mul = 1e3 },
    .{ .word = "млрд", .mul = 1e9 },
    .{ .word = "млн", .mul = 1e6 },
    .{ .word = "тыс", .mul = 1e3 },
    .{ .word = "千", .mul = 1e3 },
    .{ .word = "万", .mul = 1e4 },
    .{ .word = "萬", .mul = 1e4 },
    .{ .word = "亿", .mul = 1e8 },
    .{ .word = "億", .mul = 1e8 },
};

const CurrencyMarks = struct { dot: bool, comma: bool, none: bool, any: bool };

fn findCurrencyMarks(allocator: std.mem.Allocator, text: []const u8) !CurrencyMarks {
    const lower = try asciiLowerDup(allocator, text);
    defer allocator.free(lower);
    var res: CurrencyMarks = .{ .dot = false, .comma = false, .none = false, .any = false };
    var i: usize = 0;
    while (i < lower.len) {
        if (matchCurrencyAt(lower, i)) |c| {
            res.any = true;
            switch (c.mark) {
                .dot => res.dot = true,
                .comma => res.comma = true,
                .none => res.none = true,
                .both => {},
            }
            i += c.lower.len;
        } else {
            i += 1;
        }
    }
    return res;
}

fn inferDecimalMarkFromContext(allocator: std.mem.Allocator, written: []const u8, context: []const u8) !?u8 {
    // 1. Span's own currency mark
    const wm = try findCurrencyMarks(allocator, written);
    const w_cnt = @intFromBool(wm.dot) + @intFromBool(wm.comma) + @intFromBool(wm.none);
    if (w_cnt == 1) {
        if (wm.dot) return '.';
        if (wm.comma) return ',';
        return 0; // whole-unit currency
    }

    // 2. Context numbers heuristic (strip <?...?>)
    var has_dot = false;
    var has_comma = false;
    var i: usize = 0;
    while (i < context.len) {
        if (i + 1 < context.len and context[i] == '<' and context[i + 1] == '?') {
            if (std.mem.indexOfPos(u8, context, i + 2, "?>")) |end_pi| {
                i = end_pi + 2;
                continue;
            }
        }
        if (std.ascii.isDigit(context[i]) and (i == 0 or (!std.ascii.isDigit(context[i - 1]) and context[i - 1] != '.' and context[i - 1] != ','))) {
            var j = i;
            var dots: usize = 0;
            var commas: usize = 0;
            var last_sep: u8 = 0;
            var last_sep_idx: usize = 0;
            while (j < context.len and (std.ascii.isDigit(context[j]) or context[j] == '.' or context[j] == ',')) : (j += 1) {
                if (context[j] == '.') {
                    dots += 1;
                    last_sep = '.';
                    last_sep_idx = j;
                } else if (context[j] == ',') {
                    commas += 1;
                    last_sep = ',';
                    last_sep_idx = j;
                }
            }
            const frac_len = if (last_sep != 0) j - 1 - last_sep_idx else 0;
            if (dots > 0 and commas > 0) {
                if (last_sep == '.') has_dot = true else has_comma = true;
            } else if (dots == 0 and commas == 1 and (frac_len == 1 or frac_len == 2)) {
                has_comma = true;
            } else if (commas == 0 and dots == 1 and (frac_len == 1 or frac_len == 2)) {
                has_dot = true;
            } else if (commas >= 2 and dots == 0) {
                has_dot = true; // 1,234,567 -> comma groups
            } else if (dots >= 2 and commas == 0) {
                has_comma = true; // 1.234.567 -> dot groups
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if (has_dot != has_comma) return if (has_dot) '.' else ',';

    // 3. Context currency marks
    const cm = try findCurrencyMarks(allocator, context);
    const c_cnt = @intFromBool(cm.dot) + @intFromBool(cm.comma) + @intFromBool(cm.none);
    if (c_cnt == 1) {
        if (cm.dot) return '.';
        if (cm.comma) return ',';
        return 0;
    }
    return null;
}

fn containsCountedWord(lower_ctx: []const u8) bool {
    const words = [_][]const u8{ "money", "price", "invoice", "revenue", "cost", "count", "quantity", "population", "people", "items", "units", "users", "downloads" };
    for (words) |w| {
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, lower_ctx, pos, w)) |idx| {
            const left_ok = isWordBoundaryBefore(lower_ctx, idx);
            const end = idx + w.len;
            const right_ok = end >= lower_ctx.len or !std.ascii.isAlphanumeric(lower_ctx[end]);
            if (left_ok and right_ok) return true;
            pos = idx + 1;
        }
    }
    return false;
}

fn parseDigitsNormalized(allocator: std.mem.Allocator, raw_in: []const u8, written: []const u8, context: []const u8) !?[]u8 {
    // Strip space / apostrophe group separators if valid 3-digit grouping
    var has_space_grp = false;
    for (raw_in) |c| {
        if (c == ' ' or c == '\'') has_space_grp = true;
    }
    if (std.mem.indexOf(u8, raw_in, "’") != null) has_space_grp = true;

    var cleaned = std.ArrayList(u8).empty;
    defer cleaned.deinit(allocator);
    if (has_space_grp) {
        var idx: usize = 0;
        var grp_digits: usize = 0;
        var started = false;
        var dec_seen = false;
        while (idx < raw_in.len) {
            if (raw_in[idx] == ' ' or raw_in[idx] == '\'') {
                if (!started or dec_seen) return null;
                grp_digits = 0;
                idx += 1;
                var cnt: usize = 0;
                while (idx < raw_in.len and std.ascii.isDigit(raw_in[idx])) : (idx += 1) {
                    try cleaned.append(allocator, raw_in[idx]);
                    cnt += 1;
                }
                if (cnt != 3) return null;
            } else if (idx + 3 <= raw_in.len and std.mem.eql(u8, raw_in[idx..][0..3], "’")) {
                if (!started or dec_seen) return null;
                idx += 3;
                var cnt: usize = 0;
                while (idx < raw_in.len and std.ascii.isDigit(raw_in[idx])) : (idx += 1) {
                    try cleaned.append(allocator, raw_in[idx]);
                    cnt += 1;
                }
                if (cnt != 3) return null;
            } else if (std.ascii.isDigit(raw_in[idx])) {
                started = true;
                grp_digits += 1;
                if (!dec_seen and grp_digits > 3 and idx > 0 and (raw_in[idx - 1] == ' ')) return null;
                try cleaned.append(allocator, raw_in[idx]);
                idx += 1;
            } else if (raw_in[idx] == '.' or raw_in[idx] == ',') {
                dec_seen = true;
                try cleaned.append(allocator, raw_in[idx]);
                idx += 1;
            } else {
                return null;
            }
        }
        return try parseDigitsNormalized(allocator, cleaned.items, written, context);
    }

    if (raw_in.len == 0 or !std.ascii.isDigit(raw_in[0])) return null;
    var n_dots: usize = 0;
    var n_commas: usize = 0;
    var last_dot: usize = 0;
    var last_comma: usize = 0;
    for (raw_in, 0..) |c, i| {
        if (std.ascii.isDigit(c)) continue;
        if (c == '.') {
            n_dots += 1;
            last_dot = i;
        } else if (c == ',') {
            n_commas += 1;
            last_comma = i;
        } else return null;
    }

    if (n_dots == 0 and n_commas == 0) {
        return try allocator.dupe(u8, raw_in);
    }
    if (n_dots > 0 and n_commas > 0) {
        const point: u8 = if (last_dot > last_comma) '.' else ',';
        const group: u8 = if (point == '.') ',' else '.';
        const p_idx = if (point == '.') last_dot else last_comma;
        const int_part = raw_in[0..p_idx];
        const frac_part = raw_in[p_idx + 1 ..];
        if (frac_part.len == 0) return null;
        for (frac_part) |c| if (!std.ascii.isDigit(c)) return null;
        if (!validGrouped(int_part, group)) return null;
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        for (int_part) |c| if (c != group) try out.append(allocator, c);
        try out.append(allocator, '.');
        try out.appendSlice(allocator, frac_part);
        return try out.toOwnedSlice(allocator);
    }

    const mark: u8 = if (n_dots > 0) '.' else ',';
    const n_marks = if (mark == '.') n_dots else n_commas;
    const dec_mark = try inferDecimalMarkFromContext(allocator, written, context);
    if (n_marks > 1 or (dec_mark != null and dec_mark.? != mark)) {
        if (!validGrouped(raw_in, mark)) return null;
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        for (raw_in) |c| if (c != mark) try out.append(allocator, c);
        return try out.toOwnedSlice(allocator);
    }
    const m_idx = std.mem.indexOfScalar(u8, raw_in, mark).?;
    if (m_idx == 0 or m_idx + 1 >= raw_in.len) return null;
    if (dec_mark == null and raw_in.len - 1 - m_idx == 3 and m_idx <= 3) {
        return null; // ambiguous 1,250 vs 1.250
    }
    const out = try allocator.dupe(u8, raw_in);
    out[m_idx] = '.';
    return out;
}

fn validGrouped(s: []const u8, sep: u8) bool {
    var it = std.mem.splitScalar(u8, s, sep);
    const first = it.next() orelse return false;
    if (first.len < 1 or first.len > 3) return false;
    for (first) |c| if (!std.ascii.isDigit(c)) return false;
    var parts: usize = 1;
    while (it.next()) |seg| {
        parts += 1;
        if (seg.len != 3) return false;
        for (seg) |c| if (!std.ascii.isDigit(c)) return false;
    }
    return parts >= 2;
}

fn replaceUtf8TokenAlloc(allocator: std.mem.Allocator, s: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < s.len) {
        if (i + needle.len <= s.len and std.mem.eql(u8, s[i..][0..needle.len], needle)) {
            try out.appendSlice(allocator, repl);
            i += needle.len;
        } else {
            try out.append(allocator, s[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn parseNumber(allocator: std.mem.Allocator, raw_text: []const u8, context_in: []const u8, unit_opt: ?[]const u8) !?f64 {
    const context = if (unit_opt) |u| blk: {
        const lu = try asciiLowerDup(allocator, std.mem.trim(u8, u, " \t\r\n"));
        defer allocator.free(lu);
        if (matchCurrencyAt(lu, 0)) |ce| {
            if (ce.lower.len == lu.len) break :blk try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ context_in, u });
        }
        break :blk try allocator.dupe(u8, context_in);
    } else try allocator.dupe(u8, context_in);
    defer allocator.free(context);

    const r1 = try replaceUtf8TokenAlloc(allocator, raw_text, "\u{2212}", "-");
    defer allocator.free(r1);
    const r2 = try replaceUtf8TokenAlloc(allocator, r1, "\u{00a0}", " ");
    defer allocator.free(r2);
    const r3 = try replaceUtf8TokenAlloc(allocator, r2, "\u{202f}", " ");
    defer allocator.free(r3);

    var text = std.mem.trim(u8, r3, " \t\r\n");
    if (text.len > 0 and text[text.len - 1] == '%') {
        text = std.mem.trimEnd(u8, text[0 .. text.len - 1], " \t\r\n");
    }
    const negative = text.len >= 2 and text[0] == '(' and text[text.len - 1] == ')';
    if (negative) text = std.mem.trim(u8, text[1 .. text.len - 1], " \t\r\n");

    var has_sign = false;
    var sign_char: u8 = '+';
    var has_currency = false;
    for (0..2) |_| {
        if (!has_currency) {
            const lt = try asciiLowerDup(allocator, text);
            defer allocator.free(lt);
            if (matchCurrencyAt(lt, 0)) |ce| {
                has_currency = true;
                text = std.mem.trimStart(u8, text[ce.lower.len..], " \t\r\n");
                continue;
            }
            // Also check trailing currency
            for (&currencies) |c| {
                if (lt.len >= c.lower.len and std.mem.endsWith(u8, lt, c.lower)) {
                    const pos = lt.len - c.lower.len;
                    if (!c.is_alpha or isWordBoundaryBefore(lt, pos)) {
                        has_currency = true;
                        text = std.mem.trimEnd(u8, text[0..pos], " \t\r\n");
                        break;
                    }
                }
            }
        }
        if (!has_sign and text.len > 0 and (text[0] == '-' or text[0] == '+')) {
            has_sign = true;
            sign_char = text[0];
            text = std.mem.trimStart(u8, text[1..], " \t\r\n");
        }
    }
    if (negative and has_sign) return null;
    if (negative) sign_char = '-';

    var scale: f64 = 1.0;
    {
        const lt = try asciiLowerDup(allocator, std.mem.trimEnd(u8, text, "."));
        defer allocator.free(lt);
        var matched_word = false;
        for (scale_words) |sw| {
            if (std.mem.endsWith(u8, lt, sw.word)) {
                const start = lt.len - sw.word.len;
                if (start == 0 or !std.ascii.isAlphanumeric(lt[start - 1])) {
                    scale = sw.mul;
                    text = std.mem.trimEnd(u8, text[0..start], " \t\r\n");
                    matched_word = true;
                    break;
                }
            }
        }
        if (!matched_word and lt.len >= 2) {
            const sfx: ?struct { len: usize, mul: f64 } = if (std.mem.endsWith(u8, lt, "bn") and std.ascii.isDigit(lt[lt.len - 3]))
                .{ .len = 2, .mul = 1e9 }
            else if (std.ascii.isDigit(lt[lt.len - 2]) and lt[lt.len - 1] == 'k')
                .{ .len = 1, .mul = 1e3 }
            else if (std.ascii.isDigit(lt[lt.len - 2]) and lt[lt.len - 1] == 'm')
                .{ .len = 1, .mul = 1e6 }
            else if (std.ascii.isDigit(lt[lt.len - 2]) and lt[lt.len - 1] == 'b')
                .{ .len = 1, .mul = 1e9 }
            else
                null;
            if (sfx) |sx| {
                const written_or_ctx = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ raw_text, context });
                defer allocator.free(written_or_ctx);
                const cm = try findCurrencyMarks(allocator, written_or_ctx);
                const lctx = try asciiLowerDup(allocator, context);
                defer allocator.free(lctx);
                if (!cm.any and !containsCountedWord(lctx)) return null;
                scale = sx.mul;
                text = text[0 .. text.len - sx.len];
            }
        }
    }

    const digits = (try parseDigitsNormalized(allocator, text, raw_text, context)) orelse return null;
    defer allocator.free(digits);
    const mag = std.fmt.parseFloat(f64, digits) catch return null;
    const val = (if (sign_char == '-') -mag else mag) * scale;
    if (!std.math.isFinite(val)) return null;
    return val;
}

const MonthEntry = struct { name: []const u8, month: u8 };
const month_entries = [_]MonthEntry{
    .{ .name = "january", .month = 1 },   .{ .name = "janvier", .month = 1 },  .{ .name = "januar", .month = 1 },
    .{ .name = "enero", .month = 1 },     .{ .name = "gennaio", .month = 1 },  .{ .name = "janeiro", .month = 1 },
    .{ .name = "styczen", .month = 1 },   .{ .name = "janv", .month = 1 },     .{ .name = "jan", .month = 1 },
    .{ .name = "february", .month = 2 },  .{ .name = "fevrier", .month = 2 },  .{ .name = "februar", .month = 2 },
    .{ .name = "febrero", .month = 2 },   .{ .name = "febbraio", .month = 2 }, .{ .name = "fevereiro", .month = 2 },
    .{ .name = "februari", .month = 2 },  .{ .name = "luty", .month = 2 },     .{ .name = "fevr", .month = 2 },
    .{ .name = "feb", .month = 2 },       .{ .name = "march", .month = 3 },    .{ .name = "mars", .month = 3 },
    .{ .name = "marz", .month = 3 },      .{ .name = "marzo", .month = 3 },    .{ .name = "marco", .month = 3 },
    .{ .name = "maart", .month = 3 },     .{ .name = "mar", .month = 3 },      .{ .name = "april", .month = 4 },
    .{ .name = "avril", .month = 4 },     .{ .name = "abril", .month = 4 },    .{ .name = "aprile", .month = 4 },
    .{ .name = "kwiecien", .month = 4 },  .{ .name = "apr", .month = 4 },      .{ .name = "may", .month = 5 },
    .{ .name = "mai", .month = 5 },       .{ .name = "mayo", .month = 5 },     .{ .name = "maggio", .month = 5 },
    .{ .name = "maio", .month = 5 },      .{ .name = "mei", .month = 5 },      .{ .name = "maj", .month = 5 },
    .{ .name = "maja", .month = 5 },      .{ .name = "june", .month = 6 },     .{ .name = "juin", .month = 6 },
    .{ .name = "juni", .month = 6 },      .{ .name = "junio", .month = 6 },    .{ .name = "giugno", .month = 6 },
    .{ .name = "junho", .month = 6 },     .{ .name = "czerwiec", .month = 6 }, .{ .name = "jun", .month = 6 },
    .{ .name = "july", .month = 7 },      .{ .name = "juillet", .month = 7 },  .{ .name = "juli", .month = 7 },
    .{ .name = "julio", .month = 7 },     .{ .name = "luglio", .month = 7 },   .{ .name = "julho", .month = 7 },
    .{ .name = "lipiec", .month = 7 },    .{ .name = "juil", .month = 7 },     .{ .name = "jul", .month = 7 },
    .{ .name = "august", .month = 8 },    .{ .name = "aout", .month = 8 },     .{ .name = "agosto", .month = 8 },
    .{ .name = "augustus", .month = 8 },  .{ .name = "augusti", .month = 8 },  .{ .name = "sierpien", .month = 8 },
    .{ .name = "aug", .month = 8 },       .{ .name = "september", .month = 9 }, .{ .name = "septembre", .month = 9 },
    .{ .name = "septiembre", .month = 9 },.{ .name = "settembre", .month = 9 }, .{ .name = "setembro", .month = 9 },
    .{ .name = "wrzesien", .month = 9 },  .{ .name = "wrzesnia", .month = 9 }, .{ .name = "sept", .month = 9 },
    .{ .name = "sep", .month = 9 },       .{ .name = "october", .month = 10 }, .{ .name = "octobre", .month = 10 },
    .{ .name = "oktober", .month = 10 },  .{ .name = "octubre", .month = 10 }, .{ .name = "ottobre", .month = 10 },
    .{ .name = "outubro", .month = 10 },  .{ .name = "pazdziernik", .month = 10 }, .{ .name = "oct", .month = 10 },
    .{ .name = "november", .month = 11 }, .{ .name = "novembre", .month = 11 },.{ .name = "noviembre", .month = 11 },
    .{ .name = "novembro", .month = 11 }, .{ .name = "listopad", .month = 11 }, .{ .name = "nov", .month = 11 },
    .{ .name = "december", .month = 12 }, .{ .name = "decembre", .month = 12 },.{ .name = "dezember", .month = 12 },
    .{ .name = "diciembre", .month = 12 },.{ .name = "dicembre", .month = 12 },.{ .name = "dezembro", .month = 12 },
    .{ .name = "grudzien", .month = 12 }, .{ .name = "dec", .month = 12 },
};

fn lookupMonth(word: []const u8) ?u8 {
    for (month_entries) |m| {
        if (std.mem.eql(u8, word, m.name)) return m.month;
    }
    return null;
}

fn isValidYmd(year: u32, month: u32, day: u32) bool {
    if (year < 1 or year > 9999 or month < 1 or month > 12 or day < 1) return false;
    const is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0));
    const dim: u32 = switch (month) {
        1, 3, 5, 7, 8, 10, 12 => 31,
        4, 6, 9, 11 => 30,
        2 => if (is_leap) 29 else 28,
        else => 0,
    };
    return day <= dim;
}

const DateOrder = enum { dmy, mdy };

fn inferDateOrder(context: []const u8) ?DateOrder {
    var dmy_cnt: usize = 0;
    var mdy_cnt: usize = 0;
    var i: usize = 0;
    while (i < context.len) {
        if (std.ascii.isDigit(context[i]) and (i == 0 or !std.ascii.isDigit(context[i - 1]))) {
            var j = i;
            while (j < context.len and std.ascii.isDigit(context[j])) : (j += 1) {}
            const a_len = j - i;
            if (j < context.len and (context[j] == '/' or context[j] == '.' or context[j] == '-')) {
                const sep = context[j];
                const k0 = j + 1;
                var k1 = k0;
                while (k1 < context.len and std.ascii.isDigit(context[k1])) : (k1 += 1) {}
                if (k1 > k0 and k1 < context.len and context[k1] == sep) {
                    const y0 = k1 + 1;
                    var y1 = y0;
                    while (y1 < context.len and std.ascii.isDigit(context[y1])) : (y1 += 1) {}
                    if (y1 - y0 == 4 and a_len <= 2 and k1 - k0 <= 2 and (y1 == context.len or !std.ascii.isDigit(context[y1]))) {
                        const a = std.fmt.parseInt(u32, context[i..j], 10) catch 0;
                        const b = std.fmt.parseInt(u32, context[k0..k1], 10) catch 0;
                        const y = std.fmt.parseInt(u32, context[y0..y1], 10) catch 0;
                        if (a >= 1 and b >= 1 and ((a > 12) != (b > 12))) {
                            if (isValidYmd(y, b, a)) dmy_cnt += 1;
                            if (isValidYmd(y, a, b)) mdy_cnt += 1;
                        }
                    }
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    if (dmy_cnt > 0 and mdy_cnt == 0) return .dmy;
    if (mdy_cnt > 0 and dmy_cnt == 0) return .mdy;
    return null;
}

pub const ParsedDate = struct {
    iso: ?[]u8,
    ambiguous: bool,
};

pub fn parseDate(allocator: std.mem.Allocator, raw_text: []const u8, context: []const u8) !ParsedDate {
    const text = std.mem.trim(u8, raw_text, " \t\r\n");
    if (text.len == 0) return .{ .iso = null, .ambiguous = false };

    // Optional trailing time HH:MM[:SS][Z|+-HH:MM]
    if (std.mem.lastIndexOfAny(u8, text, "T ")) |sep_idx| {
        const tail = text[sep_idx + 1 ..];
        if (tail.len >= 4 and std.ascii.isDigit(tail[0]) and std.mem.indexOfScalar(u8, tail, ':') != null) {
            const head_res = try parseDate(allocator, text[0..sep_idx], context);
            if (head_res.iso) |d_iso| {
                defer allocator.free(d_iso);
                const clock = if (tail[1] == ':') try std.fmt.allocPrint(allocator, "0{s}", .{tail}) else try allocator.dupe(u8, tail);
                defer allocator.free(clock);
                return .{ .iso = try std.fmt.allocPrint(allocator, "{s}T{s}", .{ d_iso, clock }), .ambiguous = false };
            }
        }
    }

    // Numeric YYYY-MM-DD / DD/MM/YYYY / MM/DD/YYYY
    if (std.mem.indexOfAny(u8, text, "/.-")) |s1| {
        const sep = text[s1];
        if (std.mem.indexOfScalarPos(u8, text, s1 + 1, sep)) |s2| {
            const p1 = text[0..s1];
            const p2 = text[s1 + 1 .. s2];
            const p3 = text[s2 + 1 ..];
            const d1 = std.fmt.parseInt(u32, p1, 10) catch null;
            const d2 = std.fmt.parseInt(u32, p2, 10) catch null;
            const d3 = std.fmt.parseInt(u32, p3, 10) catch null;
            if (d1 != null and d2 != null and d3 != null) {
                if (p1.len == 4) {
                    if (isValidYmd(d1.?, d2.?, d3.?)) {
                        return .{ .iso = try std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d1.?, d2.?, d3.? }), .ambiguous = false };
                    }
                    return .{ .iso = null, .ambiguous = false };
                }
                if (p3.len == 4) {
                    const order = inferDateOrder(context);
                    const ok_dmy = isValidYmd(d3.?, d2.?, d1.?);
                    const ok_mdy = isValidYmd(d3.?, d1.?, d2.?);
                    if (order == .dmy) {
                        return .{ .iso = if (ok_dmy) try std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d3.?, d2.?, d1.? }) else null, .ambiguous = false };
                    } else if (order == .mdy) {
                        return .{ .iso = if (ok_mdy) try std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d3.?, d1.?, d2.? }) else null, .ambiguous = false };
                    } else {
                        if (ok_dmy and ok_mdy and d1.? != d2.?) return .{ .iso = null, .ambiguous = true };
                        if (ok_dmy) return .{ .iso = try std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d3.?, d2.?, d1.? }), .ambiguous = false };
                        if (ok_mdy) return .{ .iso = try std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d3.?, d1.?, d2.? }), .ambiguous = false };
                        return .{ .iso = null, .ambiguous = false };
                    }
                }
            }
        }
    }

    // Word date e.g. "20 Oct 2026" or "October 20, 2026"
    var tokens = std.ArrayList([]const u8).empty;
    defer {
        for (tokens.items) |tk| allocator.free(tk);
        tokens.deinit(allocator);
    }
    var it = std.mem.tokenizeAny(u8, text, " ,.\t");
    while (it.next()) |raw_w| {
        const lw = try asciiLowerDup(allocator, raw_w);
        if (std.mem.eql(u8, lw, "de") or std.mem.eql(u8, lw, "of") or std.mem.eql(u8, lw, "the") or std.mem.eql(u8, lw, "le") or std.mem.eql(u8, lw, "el") or std.mem.eql(u8, lw, "il") or std.mem.eql(u8, lw, "den")) {
            allocator.free(lw);
            continue;
        }
        try tokens.append(allocator, lw);
    }
    // Strip leading weekday if >= 4 tokens
    if (tokens.items.len == 4) {
        const w0 = tokens.items[0];
        if (std.mem.eql(u8, w0, "mon") or std.mem.eql(u8, w0, "monday") or std.mem.eql(u8, w0, "tue") or std.mem.eql(u8, w0, "tuesday") or std.mem.eql(u8, w0, "wed") or std.mem.eql(u8, w0, "wednesday") or std.mem.eql(u8, w0, "thu") or std.mem.eql(u8, w0, "thursday") or std.mem.eql(u8, w0, "fri") or std.mem.eql(u8, w0, "friday") or std.mem.eql(u8, w0, "sat") or std.mem.eql(u8, w0, "saturday") or std.mem.eql(u8, w0, "sun") or std.mem.eql(u8, w0, "sunday")) {
            allocator.free(tokens.orderedRemove(0));
        }
    }
    if (tokens.items.len == 3) {
        var day_str: []const u8 = "";
        var m_opt: ?u8 = null;
        if (lookupMonth(tokens.items[0])) |mm| {
            m_opt = mm;
            day_str = tokens.items[1];
        } else if (lookupMonth(tokens.items[1])) |mm| {
            m_opt = mm;
            day_str = tokens.items[0];
        }
        const y_str = tokens.items[2];
        if (m_opt != null and y_str.len == 4) {
            for ([_][]const u8{ "st", "nd", "rd", "th", "er" }) |ord| {
                if (day_str.len > ord.len and std.mem.endsWith(u8, day_str, ord)) {
                    day_str = day_str[0 .. day_str.len - ord.len];
                    break;
                }
            }
            const day = std.fmt.parseInt(u32, day_str, 10) catch 0;
            const year = std.fmt.parseInt(u32, y_str, 10) catch 0;
            if (isValidYmd(year, m_opt.?, day)) {
                return .{ .iso = try std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}", .{ year, m_opt.?, day }), .ambiguous = false };
            }
        }
    }
    return .{ .iso = null, .ambiguous = false };
}

test "parseNumber and writtenUnit handle currencies, percents, scales, and decimals" {
    const unit_1 = (try writtenUnit(std.testing.allocator, "12.5%")).?;
    defer std.testing.allocator.free(unit_1);
    try std.testing.expectEqualStrings("%", unit_1);

    const unit_2 = (try writtenUnit(std.testing.allocator, "$1,234.50")).?;
    defer std.testing.allocator.free(unit_2);
    try std.testing.expectEqualStrings("$", unit_2);

    try std.testing.expectApproxEqAbs(@as(f64, 1234.50), (try parseNumber(std.testing.allocator, "$1,234.50", "", null)).?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, -500.0), (try parseNumber(std.testing.allocator, "($500)", "", null)).?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2_500_000.0), (try parseNumber(std.testing.allocator, "2.5 million", "", null)).?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1234.50), (try parseNumber(std.testing.allocator, "1.234,50 €", "", null)).?, 1e-9);
}

test "parseDate resolves ISO, word dates, and ambiguous numeric dates" {
    const d1 = try parseDate(std.testing.allocator, "2026-10-20", "");
    defer if (d1.iso) |s| std.testing.allocator.free(s);
    try std.testing.expectEqualStrings("2026-10-20", d1.iso.?);

    const d2 = try parseDate(std.testing.allocator, "October 20th, 2026", "");
    defer if (d2.iso) |s| std.testing.allocator.free(s);
    try std.testing.expectEqualStrings("2026-10-20", d2.iso.?);

    const d3 = try parseDate(std.testing.allocator, "01/02/2026", "");
    try std.testing.expect(d3.iso == null and d3.ambiguous);

    const d4 = try parseDate(std.testing.allocator, "01/02/2026", "Created 25/01/2026");
    defer if (d4.iso) |s| std.testing.allocator.free(s);
    try std.testing.expectEqualStrings("2026-02-01", d4.iso.?);
}
