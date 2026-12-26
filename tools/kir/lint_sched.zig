//! Standalone HIX2-KIR scheduling & hygiene linter (`kir lint-sched`).
//!
//! Checks HIP/C++ sources (`.hip`, `.h`) and AMDGCN assembly (`.s`, `.asm`) for:
//!   1. Blanket `s_waitcnt vmcnt(0)` / `lgkmcnt(0)` inside double-buffered / pipelined loops
//!   2. Raw `0x31014000` buffer-resource flag literals outside `hix2_arch_spec.h`
//!   3. Raw `ds_swizzle` / `make_buffer_rsrc` outside `hix2_kir_*.h`
//!   4. Unbalanced `s_setprio` (non-zero at function/file exit or lower when already 0)
//!   5. Static LDS bank-stride conflicts (2D `__shared__` row strides & repeated bank-aligned `ds_*` offsets)
//!   6. `v_dual_*` VOPD dual-issue VALU ratio report (with optional `--min-vopd-pct`)

const std = @import("std");
pub const occupancy_ratchet = @import("occupancy_ratchet.zig");

pub const Severity = enum {
    warn,
    err,

    pub fn label(self: Severity) []const u8 {
        return switch (self) {
            .warn => "warn",
            .err => "error",
        };
    }
};

pub const Finding = struct {
    severity: Severity,
    rule: []const u8,
    path: []u8,
    line: usize,
    message: []u8,
};

pub const VopdStats = struct {
    valu_insns: usize = 0,
    dual_insns: usize = 0,

    pub fn ratioPct(self: VopdStats) ?f64 {
        if (self.valu_insns == 0) return null;
        return (@as(f64, @floatFromInt(self.dual_insns)) * 100.0) / @as(f64, @floatFromInt(self.valu_insns));
    }
};

pub const MallStats = struct {
    load_slc: usize = 0,
    load_dlc: usize = 0,
    load_glc: usize = 0,
    store_slc: usize = 0,

    pub fn total(self: MallStats) usize {
        return self.load_slc + self.load_dlc + self.load_glc + self.store_slc;
    }
};

pub const LintReport = struct {
    files_scanned: usize = 0,
    findings: std.ArrayList(Finding) = .empty,
    vopd: VopdStats = .{},
    mall: MallStats = .{},

    pub fn deinit(self: *LintReport, allocator: std.mem.Allocator) void {
        for (self.findings.items) |f| {
            allocator.free(f.path);
            allocator.free(f.message);
        }
        self.findings.deinit(allocator);
    }

    pub fn errorCount(self: LintReport, strict: bool) usize {
        var n: usize = 0;
        for (self.findings.items) |f| {
            if (f.severity == .err or strict) n += 1;
        }
        return n;
    }

    pub fn warnCount(self: LintReport) usize {
        var n: usize = 0;
        for (self.findings.items) |f| {
            if (f.severity == .warn) n += 1;
        }
        return n;
    }
};

fn addFinding(
    allocator: std.mem.Allocator,
    report: *LintReport,
    severity: Severity,
    rule: []const u8,
    path: []const u8,
    line: usize,
    message: []const u8,
) !void {
    try report.findings.append(allocator, .{
        .severity = severity,
        .rule = rule,
        .path = try allocator.dupe(u8, path),
        .line = line,
        .message = try allocator.dupe(u8, message),
    });
}

fn basename(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| return path[idx + 1 ..];
    return path;
}

fn isKirHeader(path: []const u8) bool {
    const base = basename(path);
    return std.mem.startsWith(u8, base, "hix2_kir_") and std.mem.endsWith(u8, base, ".h");
}

fn isArchSpecHeader(path: []const u8) bool {
    return std.mem.eql(u8, basename(path), "hix2_arch_spec.h");
}

fn isAsmPath(path: []const u8) bool {
    return std.mem.endsWith(u8, path, ".s") or std.mem.endsWith(u8, path, ".asm");
}

fn isSourcePath(path: []const u8) bool {
    return std.mem.endsWith(u8, path, ".hip") or
        std.mem.endsWith(u8, path, ".h") or
        std.mem.endsWith(u8, path, ".hpp") or
        std.mem.endsWith(u8, path, ".cu");
}

fn stripLineComment(line: []const u8, is_asm: bool, in_block_comment: *bool) []const u8 {
    if (is_asm) {
        const semi = std.mem.indexOfScalar(u8, line, ';');
        const sl = std.mem.indexOf(u8, line, "//");
        const cut = if (semi != null and sl != null)
            @min(semi.?, sl.?)
        else
            semi orelse sl;
        return if (cut) |c| line[0..c] else line;
    }

    var start: usize = 0;
    var i: usize = 0;
    while (i < line.len) {
        if (in_block_comment.*) {
            if (i + 1 < line.len and line[i] == '*' and line[i + 1] == '/') {
                in_block_comment.* = false;
                i += 2;
                start = i;
                continue;
            }
            i += 1;
            continue;
        }
        if (i + 1 < line.len and line[i] == '/' and line[i + 1] == '/') {
            return line[start..i];
        }
        if (i + 1 < line.len and line[i] == '/' and line[i + 1] == '*') {
            // For lines starting with /* and closing later on the same line, keep tail after */.
            if (std.mem.indexOf(u8, line[i + 2 ..], "*/")) |rel_end| {
                const after = i + 2 + rel_end + 2;
                if (std.mem.trim(u8, line[start..i], " \t").len == 0) {
                    start = after;
                    i = after;
                    continue;
                }
                return line[start..i];
            }
            in_block_comment.* = true;
            return line[start..i];
        }
        i += 1;
    }
    return if (in_block_comment.*) "" else line[start..];
}

fn stripSourceLine(
    allocator: std.mem.Allocator,
    scratch: *std.ArrayList(u8),
    line: []const u8,
    in_block_comment: *bool,
) ![]const u8 {
    scratch.clearRetainingCapacity();
    var i: usize = 0;
    var quote: u8 = 0;
    while (i < line.len) {
        if (in_block_comment.*) {
            if (i + 1 < line.len and line[i] == '*' and line[i + 1] == '/') {
                in_block_comment.* = false;
                i += 2;
                if (scratch.items.len > 0) try scratch.append(allocator, ' ');
                continue;
            }
            i += 1;
            continue;
        }
        const c = line[i];
        if (quote != 0) {
            try scratch.append(allocator, c);
            if (c == '\\' and i + 1 < line.len) {
                i += 1;
                try scratch.append(allocator, line[i]);
            } else if (c == quote) {
                quote = 0;
            }
            i += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            quote = c;
            try scratch.append(allocator, c);
            i += 1;
            continue;
        }
        if (i + 1 < line.len and c == '/' and line[i + 1] == '/') {
            break;
        }
        if (i + 1 < line.len and c == '/' and line[i + 1] == '*') {
            if (std.mem.indexOf(u8, line[i + 2 ..], "*/")) |rel_end| {
                if (scratch.items.len > 0) try scratch.append(allocator, ' ');
                i = i + 2 + rel_end + 2;
                continue;
            }
            in_block_comment.* = true;
            break;
        }
        try scratch.append(allocator, c);
        i += 1;
    }
    return scratch.items;
}

fn containsCaseInsensitive(haystack: []const u8, needle_lower: []const u8) bool {
    if (needle_lower.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle_lower.len <= haystack.len) : (i += 1) {
        var ok = true;
        for (needle_lower, 0..) |nc, j| {
            if (std.ascii.toLower(haystack[i + j]) != nc) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

fn hasBlanketWaitcnt(text: []const u8) ?[]const u8 {
    if (std.mem.indexOf(u8, text, "s_waitcnt") == null) return null;
    if (std.mem.indexOf(u8, text, "vmcnt(0)") != null and std.mem.indexOf(u8, text, "lgkmcnt(0)") != null) {
        return "s_waitcnt vmcnt(0) lgkmcnt(0)";
    }
    if (std.mem.indexOf(u8, text, "vmcnt(0)") != null) {
        return "s_waitcnt vmcnt(0)";
    }
    if (std.mem.indexOf(u8, text, "lgkmcnt(0)") != null) {
        return "s_waitcnt lgkmcnt(0)";
    }
    return null;
}

fn parseSetPrio(text: []const u8) ?u32 {
    const idx = std.mem.indexOf(u8, text, "s_setprio") orelse return null;
    const rest = std.mem.trimStart(u8, text[idx + "s_setprio".len ..], " \t");
    if (rest.len == 0 or !std.ascii.isDigit(rest[0])) return null;
    var end: usize = 0;
    while (end < rest.len and std.ascii.isDigit(rest[end])) : (end += 1) {}
    return std.fmt.parseInt(u32, rest[0..end], 10) catch null;
}

fn nextSetPrio(text: []const u8, cursor: *usize) ?u32 {
    while (cursor.* < text.len) {
        const rel = std.mem.indexOf(u8, text[cursor.*..], "s_setprio") orelse return null;
        const start = cursor.* + rel + "s_setprio".len;
        cursor.* = start;
        const rest = std.mem.trimStart(u8, text[start..], " \t");
        if (rest.len == 0 or !std.ascii.isDigit(rest[0])) continue;
        var end: usize = 0;
        while (end < rest.len and std.ascii.isDigit(rest[end])) : (end += 1) {}
        return std.fmt.parseInt(u32, rest[0..end], 10) catch continue;
    }
    return null;
}

fn isDoubleBufferHint(text: []const u8) bool {
    const hints = [_][]const u8{
        "NBUF", "nbuf", "stage", "ping", "pong", "prefetch", "double", "nxt", "next_buf", "cur_buf", "slot", "dbuf",
    };
    for (hints) |h| {
        if (std.mem.indexOf(u8, text, h) != null) return true;
    }
    return std.mem.indexOf(u8, text, "^ 1") != null or std.mem.indexOf(u8, text, "^= 1") != null;
}

fn gcd(a_in: usize, b_in: usize) usize {
    var a = a_in;
    var b = b_in;
    while (b != 0) {
        const t = a % b;
        a = b;
        b = t;
    }
    return a;
}

fn evalSimpleIntExpr(raw: []const u8) ?usize {
    const expr = std.mem.trim(u8, raw, " \t");
    if (expr.len == 0) return null;
    // Strip trailing integer suffixes like u/U/l/L.
    var acc: usize = 0;
    var op: u8 = '+';
    var i: usize = 0;
    while (i < expr.len) {
        while (i < expr.len and (expr[i] == ' ' or expr[i] == '\t')) : (i += 1) {}
        if (i >= expr.len) break;
        const start = i;
        while (i < expr.len and (std.ascii.isDigit(expr[i]) or expr[i] == 'x' or expr[i] == 'X' or (expr[i] >= 'a' and expr[i] <= 'f') or (expr[i] >= 'A' and expr[i] <= 'F'))) : (i += 1) {}
        if (i == start) return null;
        const num = std.fmt.parseInt(usize, expr[start..i], 0) catch return null;
        while (i < expr.len and (expr[i] == 'u' or expr[i] == 'U' or expr[i] == 'l' or expr[i] == 'L')) : (i += 1) {}
        switch (op) {
            '+' => acc = std.math.add(usize, acc, num) catch return null,
            '-' => acc = std.math.sub(usize, acc, num) catch return null,
            '*' => acc = std.math.mul(usize, acc, num) catch return null,
            else => return null,
        }
        while (i < expr.len and (expr[i] == ' ' or expr[i] == '\t')) : (i += 1) {}
        if (i < expr.len) {
            if (expr[i] == '+' or expr[i] == '-' or expr[i] == '*') {
                op = expr[i];
                i += 1;
            } else {
                return null;
            }
        }
    }
    return acc;
}

fn elemByteSize(type_tok: []const u8) ?usize {
    const t = std.mem.trim(u8, type_tok, " \t*");
    if (std.mem.eql(u8, t, "float") or std.mem.eql(u8, t, "int") or
        std.mem.eql(u8, t, "int32_t") or std.mem.eql(u8, t, "uint32_t") or
        std.mem.eql(u8, t, "unsigned") or std.mem.eql(u8, t, "half2") or
        std.mem.eql(u8, t, "__half2")) return 4;
    if (std.mem.eql(u8, t, "half") or std.mem.eql(u8, t, "__half") or
        std.mem.eql(u8, t, "_Float16") or std.mem.eql(u8, t, "__hip_bfloat16") or
        std.mem.eql(u8, t, "uint16_t") or std.mem.eql(u8, t, "int16_t") or
        std.mem.eql(u8, t, "short")) return 2;
    if (std.mem.eql(u8, t, "char") or std.mem.eql(u8, t, "int8_t") or
        std.mem.eql(u8, t, "uint8_t")) return 1;
    if (std.mem.eql(u8, t, "double") or std.mem.eql(u8, t, "uint64_t") or
        std.mem.eql(u8, t, "int64_t") or std.mem.eql(u8, t, "float2") or
        std.mem.eql(u8, t, "uint2") or std.mem.eql(u8, t, "u32x2")) return 8;
    if (std.mem.eql(u8, t, "float4") or std.mem.eql(u8, t, "uint4") or
        std.mem.eql(u8, t, "u32x4") or std.mem.eql(u8, t, "int4")) return 16;
    return null;
}

fn checkStaticLdsDecl(
    allocator: std.mem.Allocator,
    report: *LintReport,
    path: []const u8,
    line_no: usize,
    code: []const u8,
) !void {
    const sh_idx = std.mem.indexOf(u8, code, "__shared__") orelse return;
    var rest = std.mem.trim(u8, code[sh_idx + "__shared__".len ..], " \t");
    if (std.mem.startsWith(u8, rest, "alignas(")) {
        const close = std.mem.indexOfScalar(u8, rest, ')') orelse return;
        rest = std.mem.trim(u8, rest[close + 1 ..], " \t");
    }
    if (std.mem.startsWith(u8, rest, "volatile ")) rest = std.mem.trim(u8, rest[9..], " \t");
    if (std.mem.startsWith(u8, rest, "extern ")) return;

    const sp = std.mem.indexOfAny(u8, rest, " \t") orelse return;
    const type_tok = rest[0..sp];
    const elem_bytes = elemByteSize(type_tok) orelse return;
    const decl = std.mem.trim(u8, rest[sp..], " \t");

    const b1_open = std.mem.indexOfScalar(u8, decl, '[') orelse return;
    const b1_close = std.mem.indexOfScalarPos(u8, decl, b1_open + 1, ']') orelse return;
    const b2_open = std.mem.indexOfScalarPos(u8, decl, b1_close + 1, '[') orelse return;
    const b2_close = std.mem.indexOfScalarPos(u8, decl, b2_open + 1, ']') orelse return;
    // Skip 3D+ or expressions with variables.
    const d0 = evalSimpleIntExpr(decl[b1_open + 1 .. b1_close]) orelse return;
    const d1 = evalSimpleIntExpr(decl[b2_open + 1 .. b2_close]) orelse return;
    if (d0 < 2 or d1 < 2) return;

    const row_bytes = d1 * elem_bytes;
    if (row_bytes < 16 or (row_bytes % 4) != 0) return;
    const bank_stride = row_bytes / 4;
    const way = gcd(bank_stride, 32);
    if (way > 1) {
        const name = std.mem.trim(u8, decl[0..b1_open], " \t");
        var buf: [256]u8 = undefined;
        const msg = try std.fmt.bufPrint(
            &buf,
            "__shared__ {s} {s}[{d}][{d}] has row stride {d}B ({d} banks): {d}-way LDS bank conflict on column access; pad inner dim or XOR-swizzle",
            .{ type_tok, name, d0, d1, row_bytes, bank_stride, way },
        );
        try addFinding(allocator, report, .warn, "static_lds_bank_conflict", path, line_no, msg);
    }
}

fn countLineVopd(vopd: *VopdStats, line: []const u8) void {
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (trimmed.len < 2 or trimmed[0] != 'v' or trimmed[1] != '_') return;
    var end: usize = 0;
    while (end < trimmed.len and (std.ascii.isAlphanumeric(trimmed[end]) or trimmed[end] == '_')) : (end += 1) {}
    const mnem = trimmed[0..end];
    if (std.mem.eql(u8, mnem, "v_nop")) return;
    if (std.mem.startsWith(u8, mnem, "v_dual_")) {
        vopd.dual_insns += 1;
        vopd.valu_insns += 1;
    } else {
        vopd.valu_insns += 1;
    }
}

fn hasModToken(line: []const u8, token: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, line, " \t,");
    while (it.next()) |tok| {
        if (std.mem.eql(u8, tok, token)) return true;
    }
    return false;
}

fn countLineMall(mall: *MallStats, line: []const u8) void {
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (std.mem.startsWith(u8, trimmed, "global_load_")) {
        if (hasModToken(trimmed, "slc")) mall.load_slc += 1;
        if (hasModToken(trimmed, "dlc")) mall.load_dlc += 1;
        if (hasModToken(trimmed, "glc")) mall.load_glc += 1;
    } else if (std.mem.startsWith(u8, trimmed, "global_store_")) {
        if (hasModToken(trimmed, "slc")) mall.store_slc += 1;
    }
}

fn parseDsOffset(line: []const u8) ?struct { base: []const u8, off: i64 } {
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (!std.mem.startsWith(u8, trimmed, "ds_read_") and !std.mem.startsWith(u8, trimmed, "ds_write_")) return null;
    const off_pos = std.mem.indexOf(u8, trimmed, "offset:") orelse return null;
    const val_s = std.mem.trimStart(u8, trimmed[off_pos + "offset:".len ..], " \t");
    var end: usize = 0;
    while (end < val_s.len and (std.ascii.isDigit(val_s[end]) or val_s[end] == 'x' or val_s[end] == 'X' or (val_s[end] >= 'a' and val_s[end] <= 'f') or (val_s[end] >= 'A' and val_s[end] <= 'F'))) : (end += 1) {}
    if (end == 0) return null;
    const off = std.fmt.parseInt(i64, val_s[0..end], 0) catch return null;
    const v_pos = std.mem.indexOfScalar(u8, trimmed, ',') orelse return null;
    const after_comma = std.mem.trimStart(u8, trimmed[v_pos + 1 ..], " \t");
    var b_end: usize = 0;
    while (b_end < after_comma.len and after_comma[b_end] != ',' and after_comma[b_end] != ' ' and after_comma[b_end] != '\t') : (b_end += 1) {}
    if (b_end == 0) return null;
    return .{ .base = after_comma[0..b_end], .off = off };
}

fn isBranchTarget(line: []const u8) ?[]const u8 {
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (std.mem.startsWith(u8, trimmed, "s_cbranch_") or std.mem.startsWith(u8, trimmed, "s_branch ") or std.mem.startsWith(u8, trimmed, "s_branch\t")) {
        const sp = std.mem.indexOfAny(u8, trimmed, " \t") orelse return null;
        var tgt = std.mem.trim(u8, trimmed[sp..], " \t");
        if (std.mem.indexOfScalar(u8, tgt, ';')) |semi| tgt = std.mem.trim(u8, tgt[0..semi], " \t");
        if (tgt.len > 0) return tgt;
    }
    return null;
}

fn lintAsmText(
    allocator: std.mem.Allocator,
    report: *LintReport,
    path: []const u8,
    content: []const u8,
) !void {
    const allow_arch_lit = isArchSpecHeader(path);
    const allow_kir_prim = isKirHeader(path);

    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(allocator);
    var lit = std.mem.splitScalar(u8, content, '\n');
    while (lit.next()) |ln| try lines.append(allocator, ln);

    // Pass 1: find labels and backward-branch loop ranges.
    var label_lines = std.StringHashMap(usize).init(allocator);
    defer label_lines.deinit();
    const LoopRange = struct { start: usize, end: usize };
    var loops: std.ArrayList(LoopRange) = .empty;
    defer loops.deinit(allocator);

    for (lines.items, 0..) |raw_line, idx| {
        var dummy = false;
        const code = std.mem.trim(u8, stripLineComment(raw_line, true, &dummy), " \t\r");
        if (code.len == 0) continue;
        if (code[code.len - 1] == ':' and std.mem.indexOfAny(u8, code, " \t") == null) {
            try label_lines.put(code[0 .. code.len - 1], idx);
            continue;
        }
        if (isBranchTarget(code)) |tgt| {
            if (label_lines.get(tgt)) |lbl_idx| {
                if (lbl_idx < idx) try loops.append(allocator, .{ .start = lbl_idx, .end = idx });
            }
        }
    }

    // Check which loops are pipelined / double-buffered (contain both memory loads and compute/LDS ops).
    var in_pipelined_loop = try allocator.alloc(bool, lines.items.len);
    defer allocator.free(in_pipelined_loop);
    @memset(in_pipelined_loop, false);
    for (loops.items) |lp| {
        var has_mem_load = false;
        var has_pipe_op = false;
        for (lines.items[lp.start .. lp.end + 1]) |raw_line| {
            var dummy = false;
            const code = stripLineComment(raw_line, true, &dummy);
            if (std.mem.indexOf(u8, code, "buffer_load_") != null or std.mem.indexOf(u8, code, "global_load_") != null) {
                has_mem_load = true;
            }
            if (std.mem.indexOf(u8, code, "ds_write_") != null or
                std.mem.indexOf(u8, code, "ds_read_") != null or
                std.mem.indexOf(u8, code, "v_dot") != null or
                std.mem.indexOf(u8, code, "v_wmma") != null or
                std.mem.indexOf(u8, code, "v_fma") != null)
            {
                has_pipe_op = true;
            }
        }
        if (has_mem_load and has_pipe_op) {
            @memset(in_pipelined_loop[lp.start .. lp.end + 1], true);
        }
    }

    // Pass 2: line checks.
    var cur_prio: u32 = 0;
    var prio_line: usize = 0;
    var prev_ds_base: ?[]const u8 = null;
    var prev_ds_off: i64 = 0;
    var prev_ds_line: usize = 0;

    for (lines.items, 0..) |raw_line, idx| {
        const line_no = idx + 1;
        var dummy = false;
        const code = std.mem.trim(u8, stripLineComment(raw_line, true, &dummy), " \t\r");
        if (code.len == 0) continue;

        countLineVopd(&report.vopd, code);
        countLineMall(&report.mall, code);

        if (!allow_arch_lit and containsCaseInsensitive(code, "0x31014000")) {
            try addFinding(allocator, report, .err, "raw_buffer_rsrc_flags_literal", path, line_no, "raw 0x31014000 literal outside hix2_arch_spec.h");
        }
        if (!allow_kir_prim and std.mem.indexOf(u8, code, "ds_swizzle") != null) {
            try addFinding(allocator, report, .err, "raw_ds_swizzle", path, line_no, "raw ds_swizzle outside hix2_kir_*.h");
        }
        if (!allow_kir_prim and std.mem.indexOf(u8, code, "make_buffer_rsrc") != null) {
            try addFinding(allocator, report, .err, "raw_make_buffer_rsrc", path, line_no, "raw make_buffer_rsrc outside hix2_kir_*.h");
        }
        if (in_pipelined_loop[idx]) {
            if (hasBlanketWaitcnt(code)) |what| {
                var buf: [160]u8 = undefined;
                const msg = try std.fmt.bufPrint(&buf, "blanket '{s}' inside pipelined/double-buffered loop drains in-flight waves", .{what});
                try addFinding(allocator, report, .err, "blanket_waitcnt_in_loop", path, line_no, msg);
            }
        }
        var prio_cursor: usize = 0;
        while (nextSetPrio(code, &prio_cursor)) |p| {
            if (p == 0) {
                if (cur_prio == 0) {
                    try addFinding(allocator, report, .err, "unbalanced_s_setprio", path, line_no, "s_setprio 0 with no matching non-zero s_setprio");
                }
                cur_prio = 0;
            } else {
                cur_prio = p;
                prio_line = line_no;
            }
        }
        if (std.mem.eql(u8, code, "s_endpgm")) {
            if (cur_prio != 0) {
                var buf: [160]u8 = undefined;
                const msg = try std.fmt.bufPrint(&buf, "s_setprio {d} (line {d}) not restored to 0 before s_endpgm", .{ cur_prio, prio_line });
                try addFinding(allocator, report, .err, "unbalanced_s_setprio", path, line_no, msg);
                cur_prio = 0;
            }
            prev_ds_base = null;
        }
        if (parseDsOffset(code)) |ds| {
            if (prev_ds_base) |pb| {
                if (std.mem.eql(u8, pb, ds.base) and line_no - prev_ds_line <= 4) {
                    const delta = if (ds.off >= prev_ds_off) ds.off - prev_ds_off else prev_ds_off - ds.off;
                    if (delta >= 128 and @mod(delta, 128) == 0) {
                        var buf: [192]u8 = undefined;
                        const msg = try std.fmt.bufPrint(&buf, "consecutive ds_* ops on {s} have {d}B stride (multiple of 128B LDS bank cycle)", .{ ds.base, delta });
                        try addFinding(allocator, report, .warn, "static_lds_bank_conflict", path, line_no, msg);
                    }
                }
            }
            prev_ds_base = ds.base;
            prev_ds_off = ds.off;
            prev_ds_line = line_no;
        }
    }
    if (cur_prio != 0) {
        var buf: [160]u8 = undefined;
        const msg = try std.fmt.bufPrint(&buf, "s_setprio {d} (line {d}) not restored to 0 before end of file", .{ cur_prio, prio_line });
        try addFinding(allocator, report, .err, "unbalanced_s_setprio", path, prio_line, msg);
    }
}

fn lintSourceText(
    allocator: std.mem.Allocator,
    report: *LintReport,
    path: []const u8,
    content: []const u8,
) !void {
    const allow_arch_lit = isArchSpecHeader(path);
    const allow_kir_prim = isKirHeader(path);

    const LoopFrame = struct { brace_depth: usize, double_buffered: bool };
    var loop_stack: std.ArrayList(LoopFrame) = .empty;
    defer loop_stack.deinit(allocator);

    var brace_depth: usize = 0;
    var pending_loop = false;
    var pending_dbuf = false;
    var in_block_comment = false;

    var cur_prio: u32 = 0;
    var prio_line: usize = 0;
    var func_start_depth: ?usize = null;

    var line_scratch: std.ArrayList(u8) = .empty;
    defer line_scratch.deinit(allocator);

    var it = std.mem.splitScalar(u8, content, '\n');
    var line_no: usize = 0;
    while (it.next()) |raw_line| {
        line_no += 1;
        const stripped = try stripSourceLine(allocator, &line_scratch, raw_line, &in_block_comment);
        const code = std.mem.trim(u8, stripped, " \t\r");
        if (code.len == 0) continue;

        if (!allow_arch_lit and containsCaseInsensitive(code, "0x31014000")) {
            try addFinding(allocator, report, .err, "raw_buffer_rsrc_flags_literal", path, line_no, "raw 0x31014000 literal outside hix2_arch_spec.h");
        }
        if (!allow_kir_prim and (std.mem.indexOf(u8, code, "__builtin_amdgcn_ds_swizzle") != null or std.mem.indexOf(u8, code, "ds_swizzle_b32") != null)) {
            try addFinding(allocator, report, .err, "raw_ds_swizzle", path, line_no, "raw ds_swizzle outside hix2_kir_*.h");
        }
        if (!allow_kir_prim and std.mem.indexOf(u8, code, "__builtin_amdgcn_make_buffer_rsrc") != null) {
            try addFinding(allocator, report, .err, "raw_make_buffer_rsrc", path, line_no, "raw make_buffer_rsrc outside hix2_kir_*.h");
        }
        if (!allow_kir_prim and
            (std.mem.indexOf(u8, code, "__builtin_nontemporal_load(") != null or
                std.mem.indexOf(u8, code, "__builtin_nontemporal_store(") != null))
        {
            try addFinding(
                allocator,
                report,
                .warn,
                "raw_nontemporal_builtin",
                path,
                line_no,
                "use hix2_kir_mall.h (kir_load_u32*_slc / kir_store_u32_nt) so LLVM 23/24 preserves slc",
            );
        }

        try checkStaticLdsDecl(allocator, report, path, line_no, code);

        if (std.mem.indexOf(u8, code, "__global__") != null) {
            if (cur_prio != 0) {
                try addFinding(allocator, report, .err, "unbalanced_s_setprio", path, prio_line, "non-zero s_setprio not reset to 0 before next __global__ function");
                cur_prio = 0;
            }
            func_start_depth = brace_depth;
        }

        const starts_loop = std.mem.startsWith(u8, code, "for ") or
            std.mem.startsWith(u8, code, "for(") or
            std.mem.startsWith(u8, code, "while ") or
            std.mem.startsWith(u8, code, "while(") or
            std.mem.startsWith(u8, code, "do {") or
            std.mem.eql(u8, code, "do");
        if (starts_loop) {
            pending_loop = true;
            pending_dbuf = isDoubleBufferHint(code);
        } else if (pending_loop and isDoubleBufferHint(code)) {
            pending_dbuf = true;
        }

        var in_dbuf_loop = false;
        for (loop_stack.items) |fr| {
            if (fr.double_buffered) {
                in_dbuf_loop = true;
                break;
            }
        }
        if (!in_dbuf_loop and loop_stack.items.len > 0 and isDoubleBufferHint(code)) {
            loop_stack.items[loop_stack.items.len - 1].double_buffered = true;
            in_dbuf_loop = true;
        }

        if (in_dbuf_loop) {
            if (hasBlanketWaitcnt(code)) |what| {
                var buf: [160]u8 = undefined;
                const msg = try std.fmt.bufPrint(&buf, "blanket '{s}' inside double-buffered loop drains in-flight waves", .{what});
                try addFinding(allocator, report, .err, "blanket_waitcnt_in_loop", path, line_no, msg);
            }
        }

        var prio_cursor: usize = 0;
        while (nextSetPrio(code, &prio_cursor)) |p| {
            if (p == 0) {
                if (cur_prio == 0) {
                    try addFinding(allocator, report, .err, "unbalanced_s_setprio", path, line_no, "s_setprio 0 with no matching non-zero s_setprio");
                }
                cur_prio = 0;
            } else {
                cur_prio = p;
                prio_line = line_no;
            }
        }

        // Count inline v_* instructions inside quoted asm strings.
        if (std.mem.indexOf(u8, code, "v_") != null and std.mem.indexOfScalar(u8, code, '"') != null) {
            var q_it = std.mem.splitScalar(u8, code, '"');
            var q_idx: usize = 0;
            while (q_it.next()) |seg| : (q_idx += 1) {
                if ((q_idx & 1) == 1) {
                    countLineVopd(&report.vopd, seg);
                }
            }
        }

        for (code) |ch| {
            if (ch == '{') {
                brace_depth += 1;
                if (pending_loop) {
                    try loop_stack.append(allocator, .{ .brace_depth = brace_depth, .double_buffered = pending_dbuf });
                    pending_loop = false;
                    pending_dbuf = false;
                }
            } else if (ch == '}') {
                while (loop_stack.items.len > 0 and loop_stack.items[loop_stack.items.len - 1].brace_depth == brace_depth) {
                    _ = loop_stack.pop();
                }
                if (brace_depth > 0) brace_depth -= 1;
                if (func_start_depth) |fd| {
                    if (brace_depth <= fd) {
                        if (cur_prio != 0) {
                            var buf: [160]u8 = undefined;
                            const msg = try std.fmt.bufPrint(&buf, "s_setprio {d} (line {d}) not restored to 0 before end of __global__ kernel", .{ cur_prio, prio_line });
                            try addFinding(allocator, report, .err, "unbalanced_s_setprio", path, line_no, msg);
                            cur_prio = 0;
                        }
                        func_start_depth = null;
                    }
                }
            }
        }
    }

    if (cur_prio != 0) {
        var buf: [160]u8 = undefined;
        const msg = try std.fmt.bufPrint(&buf, "s_setprio {d} (line {d}) not restored to 0 before end of file", .{ cur_prio, prio_line });
        try addFinding(allocator, report, .err, "unbalanced_s_setprio", path, prio_line, msg);
    }
}

pub fn lintText(
    allocator: std.mem.Allocator,
    report: *LintReport,
    path: []const u8,
    content: []const u8,
) !void {
    report.files_scanned += 1;
    if (isAsmPath(path)) {
        try lintAsmText(allocator, report, path, content);
    } else {
        try lintSourceText(allocator, report, path, content);
    }
}

fn lintDirRecursive(
    allocator: std.mem.Allocator,
    io: std.Io,
    report: *LintReport,
    dir_path: []const u8,
) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, entry.name });
        defer allocator.free(child);
        switch (entry.kind) {
            .directory => try lintDirRecursive(allocator, io, report, child),
            .file => {
                if (isAsmPath(child) or isSourcePath(child)) {
                    const data = try std.Io.Dir.cwd().readFileAlloc(io, child, allocator, .limited(16 * 1024 * 1024));
                    defer allocator.free(data);
                    try lintText(allocator, report, child, data);
                }
            },
            else => {},
        }
    }
}

fn writeJsonStr(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

pub fn runSourceCeilingRatchet(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    report: *LintReport,
) !occupancy_ratchet.SourceRatchetReport {
    var src_rep = try occupancy_ratchet.scanHipDirAgainstCeilings(
        allocator,
        io,
        root,
        &occupancy_ratchet.BASELINE_SOURCE_CEILINGS,
    );
    errdefer src_rep.deinit(allocator);

    report.files_scanned += src_rep.files_scanned;
    for (src_rep.violations.items) |v| {
        const rule = if (v.is_new_file) "source_new_raw_intrinsic" else "source_ceiling_regression";
        var buf: [256]u8 = undefined;
        const msg = try std.fmt.bufPrint(
            &buf,
            "{s}: {d} > ceiling {d}",
            .{ v.kind.label(), v.actual, v.ceiling },
        );
        try addFinding(allocator, report, .err, rule, v.path, 0, msg);
    }
    return src_rep;
}

pub fn runOccupancyLogRatchet(
    allocator: std.mem.Allocator,
    io: std.Io,
    log_path: []const u8,
    default_mcpu: []const u8,
    report: *LintReport,
) !occupancy_ratchet.OccupancyRatchetReport {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, log_path, allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(data);

    var occ_rep = try occupancy_ratchet.checkIsaOutputAgainstBaselines(
        allocator,
        data,
        default_mcpu,
        &occupancy_ratchet.GOLDEN_OCCUPANCY_BASELINES,
    );
    errdefer occ_rep.deinit(allocator);

    report.files_scanned += 1;
    for (occ_rep.violations.items) |v| {
        var path_buf: [192]u8 = undefined;
        const loc = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ v.arch, v.kernel });
        try addFinding(allocator, report, .err, v.kind.label(), loc, 0, v.detail);
    }
    return occ_rep;
}

pub fn runCli(
    allocator: std.mem.Allocator,
    io: std.Io,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var root: []const u8 = ".";
    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(allocator);
    var json_mode = false;
    var strict = false;
    var warn_only = false;
    var min_vopd_pct: ?f64 = null;
    var check_source_ceilings = false;
    var occupancy_log_path: ?[]const u8 = null;
    var mcpu: []const u8 = "gfx1030";

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--root")) {
            root = it.next() orelse {
                try err_w.writeAll("lint-sched: missing value for --root\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--path")) {
            const p = it.next() orelse {
                try err_w.writeAll("lint-sched: missing value for --path\n");
                return 2;
            };
            try paths.append(allocator, p);
        } else if (std.mem.eql(u8, arg, "--min-vopd-pct")) {
            const v = it.next() orelse {
                try err_w.writeAll("lint-sched: missing value for --min-vopd-pct\n");
                return 2;
            };
            min_vopd_pct = std.fmt.parseFloat(f64, v) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--check-source-ceilings")) {
            check_source_ceilings = true;
        } else if (std.mem.eql(u8, arg, "--check-occupancy-log")) {
            occupancy_log_path = it.next() orelse {
                try err_w.writeAll("lint-sched: missing value for --check-occupancy-log\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--mcpu")) {
            mcpu = it.next() orelse {
                try err_w.writeAll("lint-sched: missing value for --mcpu\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--strict")) {
            strict = true;
        } else if (std.mem.eql(u8, arg, "--warn-only")) {
            warn_only = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir lint-sched [--root <dir>] [--path <file-or-dir> ...] [--min-vopd-pct <pct>] [--check-source-ceilings] [--check-occupancy-log <path>] [--mcpu <arch>] [--strict] [--warn-only] [--json]\n");
            return 0;
        } else {
            try err_w.print("Unknown lint-sched flag: {s}\n", .{arg});
            return 2;
        }
    }

    var report = LintReport{};
    defer report.deinit(allocator);

    const ratchet_only = (check_source_ceilings or occupancy_log_path != null) and paths.items.len == 0;
    if (!ratchet_only) {
        if (paths.items.len == 0) {
            const default_dir = try std.fmt.allocPrint(allocator, "{s}/kernels/hip", .{root});
            defer allocator.free(default_dir);
            try lintDirRecursive(allocator, io, &report, default_dir);
        } else {
            for (paths.items) |p| {
                const st = try std.Io.Dir.cwd().statFile(io, p, .{});
                if (st.kind == .directory) {
                    try lintDirRecursive(allocator, io, &report, p);
                } else {
                    const data = try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(16 * 1024 * 1024));
                    defer allocator.free(data);
                    try lintText(allocator, &report, p, data);
                }
            }
        }
    }

    var src_rep_opt: ?occupancy_ratchet.SourceRatchetReport = null;
    defer if (src_rep_opt) |*sr| sr.deinit(allocator);
    if (check_source_ceilings) {
        src_rep_opt = try runSourceCeilingRatchet(allocator, io, root, &report);
    }

    var occ_rep_opt: ?occupancy_ratchet.OccupancyRatchetReport = null;
    defer if (occ_rep_opt) |*orr| orr.deinit(allocator);
    if (occupancy_log_path) |log_path| {
        occ_rep_opt = try runOccupancyLogRatchet(allocator, io, log_path, mcpu, &report);
    }

    var vopd_failed = false;
    if (min_vopd_pct) |min_pct| {
        const actual = report.vopd.ratioPct() orelse 0.0;
        if (actual < min_pct) {
            vopd_failed = true;
            var buf: [160]u8 = undefined;
            const msg = try std.fmt.bufPrint(&buf, "VOPD dual-issue ratio {d:.2}% below threshold {d:.2}%", .{ actual, min_pct });
            try addFinding(allocator, &report, .err, "vopd_ratio_low", "<summary>", 0, msg);
        }
    }

    const errs = report.errorCount(strict);
    const warns = report.warnCount();
    const passed = (errs == 0 and !vopd_failed);

    if (json_mode) {
        try out.print("{{\"files_scanned\":{d},\"errors\":{d},\"warnings\":{d},\"passed\":{s},\"vopd\":{{\"valu_insns\":{d},\"dual_insns\":{d},\"ratio_pct\":", .{
            report.files_scanned,
            errs,
            warns,
            if (passed) "true" else "false",
            report.vopd.valu_insns,
            report.vopd.dual_insns,
        });
        if (report.vopd.ratioPct()) |pct| {
            try out.print("{d:.2}", .{pct});
        } else {
            try out.writeAll("null");
        }
        try out.writeAll("},\"mall\":{\"load_slc\":");
        try out.print("{d},\"load_dlc\":{d},\"load_glc\":{d},\"store_slc\":{d}", .{
            report.mall.load_slc,
            report.mall.load_dlc,
            report.mall.load_glc,
            report.mall.store_slc,
        });
        try out.writeAll("},\"findings\":[");
        for (report.findings.items, 0..) |f, i| {
            if (i > 0) try out.writeByte(',');
            try out.writeAll("{\"severity\":");
            try writeJsonStr(out, f.severity.label());
            try out.writeAll(",\"rule\":");
            try writeJsonStr(out, f.rule);
            try out.writeAll(",\"path\":");
            try writeJsonStr(out, f.path);
            try out.print(",\"line\":{d},\"message\":", .{f.line});
            try writeJsonStr(out, f.message);
            try out.writeByte('}');
        }
        try out.writeAll("]}\n");
    } else {
        for (report.findings.items) |f| {
            try out.print("[{s}] {s}:{d} ({s}): {s}\n", .{ f.severity.label(), f.path, f.line, f.rule, f.message });
        }
        if (report.vopd.ratioPct()) |pct| {
            try out.print(
                "kir lint-sched: {d} files, {d} errors, {d} warnings, vopd={d}/{d} ({d:.2}% dual)",
                .{ report.files_scanned, errs, warns, report.vopd.dual_insns, report.vopd.valu_insns, pct },
            );
        } else {
            try out.print(
                "kir lint-sched: {d} files, {d} errors, {d} warnings, vopd=n/a (0 VALU insns)",
                .{ report.files_scanned, errs, warns },
            );
        }
        if (report.mall.total() > 0) {
            try out.print(
                ", mall(load_slc={d},load_dlc={d},load_glc={d},store_slc={d})",
                .{ report.mall.load_slc, report.mall.load_dlc, report.mall.load_glc, report.mall.store_slc },
            );
        }
        try out.writeByte('\n');
        if (src_rep_opt) |sr| {
            try occupancy_ratchet.formatSourceRatchetReport(out, sr);
        }
        if (occ_rep_opt) |orr| {
            try occupancy_ratchet.formatOccupancyRatchetReport(out, orr);
        }
    }

    if (warn_only) return 0;
    return if (passed) 0 else 1;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "lint-sched detects all required HIP source violations and allows canonical headers" {
    const allocator = std.testing.allocator;
    const bad_src =
        \\__global__ void bad_kernel() {
        \\    __shared__ float tile[32][32];
        \\    __shared__ float padded[32][33];
        \\    auto rsrc = __builtin_amdgcn_make_buffer_rsrc(p, 0, n, 0x31014000);
        \\    int sw = __builtin_amdgcn_ds_swizzle(x, 0x1F);
        \\    for (int stage = 0; stage < K; ++stage) {
        \\        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        \\    }
        \\    asm volatile("s_setprio 1" ::: "memory");
        \\}
    ;

    var rep = LintReport{};
    defer rep.deinit(allocator);
    try lintText(allocator, &rep, "kernels/hip/custom/bad.hip", bad_src);

    var saw_wait = false;
    var saw_lit = false;
    var saw_swz = false;
    var saw_rsrc = false;
    var saw_prio = false;
    var saw_lds: usize = 0;
    for (rep.findings.items) |f| {
        if (std.mem.eql(u8, f.rule, "blanket_waitcnt_in_loop")) saw_wait = true;
        if (std.mem.eql(u8, f.rule, "raw_buffer_rsrc_flags_literal")) saw_lit = true;
        if (std.mem.eql(u8, f.rule, "raw_ds_swizzle")) saw_swz = true;
        if (std.mem.eql(u8, f.rule, "raw_make_buffer_rsrc")) saw_rsrc = true;
        if (std.mem.eql(u8, f.rule, "unbalanced_s_setprio")) saw_prio = true;
        if (std.mem.eql(u8, f.rule, "static_lds_bank_conflict")) saw_lds += 1;
    }
    try std.testing.expect(saw_wait);
    try std.testing.expect(saw_lit);
    try std.testing.expect(saw_swz);
    try std.testing.expect(saw_rsrc);
    try std.testing.expect(saw_prio);
    try std.testing.expectEqual(@as(usize, 1), saw_lds); // tile[32][32] flagged; padded[32][33] clean.

    // Canonical hix2_kir_*.h allows ds_swizzle and make_buffer_rsrc, and balanced s_setprio passes.
    var kir_rep = LintReport{};
    defer kir_rep.deinit(allocator);
    const ok_kir =
        \\__device__ int ok() {
        \\    auto r = __builtin_amdgcn_make_buffer_rsrc(p, 0, n, kFlags);
        \\    return __builtin_amdgcn_ds_swizzle(x, 0x1F);
        \\}
    ;
    try lintText(allocator, &kir_rep, "kernels/hip/common/hix2_kir_test.h", ok_kir);
    try std.testing.expectEqual(@as(usize, 0), kir_rep.findings.items.len);

    var arch_rep = LintReport{};
    defer arch_rep.deinit(allocator);
    try lintText(allocator, &arch_rep, "kernels/hip/common/hix2_arch_spec.h", "constexpr int kBufFlags = 0x31014000;\n");
    try std.testing.expectEqual(@as(usize, 0), arch_rep.findings.items.len);
}

test "lint-sched AMDGCN asm detects loop waitcnt, LDS stride conflicts, unbalanced setprio, and VOPD ratio" {
    const allocator = std.testing.allocator;
    const asm_src =
        \\my_kernel:
        \\        s_setprio 2
        \\.Lloop:
        \\        buffer_load_dwordx4 v[0:3], v4, s[0:3], 0 offen
        \\        ds_read_b128 v[4:7], v8 offset:0
        \\        ds_read_b128 v[8:11], v8 offset:128
        \\        s_waitcnt vmcnt(0)
        \\        v_dual_fmac_f32 v0, v4, v5 :: v_dual_fmac_f32 v1, v6, v7
        \\        v_fma_f32 v2, v4, v5, v2
        \\        s_cbranch_scc1 .Lloop
        \\        s_setprio 0
        \\        s_endpgm
    ;
    var rep = LintReport{};
    defer rep.deinit(allocator);
    try lintText(allocator, &rep, "test.s", asm_src);

    var saw_wait = false;
    var saw_lds = false;
    var saw_prio = false;
    for (rep.findings.items) |f| {
        if (std.mem.eql(u8, f.rule, "blanket_waitcnt_in_loop")) saw_wait = true;
        if (std.mem.eql(u8, f.rule, "static_lds_bank_conflict")) saw_lds = true;
        if (std.mem.eql(u8, f.rule, "unbalanced_s_setprio")) saw_prio = true;
    }
    try std.testing.expect(saw_wait);
    try std.testing.expect(saw_lds);
    try std.testing.expect(!saw_prio); // balanced 2 -> 0 before s_endpgm
    try std.testing.expectEqual(@as(usize, 2), rep.vopd.valu_insns);
    try std.testing.expectEqual(@as(usize, 1), rep.vopd.dual_insns);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), rep.vopd.ratioPct().?, 0.01);
}

test "lint-sched continues scanning code after same-line block comments" {
    const allocator = std.testing.allocator;
    const src =
        \\__global__ void k(float* out) {
        \\    for (int stage = 0; stage < 4; ++stage) {
        \\        float x = out[stage]; /* note */ asm volatile("s_waitcnt vmcnt(0)");
        \\        int y = 0; /* inline */ asm volatile("s_setprio 2");
        \\    }
        \\}
    ;
    var rep = LintReport{};
    defer rep.deinit(allocator);
    try lintText(allocator, &rep, "test_inline_comment.hip", src);

    var saw_wait = false;
    var saw_prio = false;
    for (rep.findings.items) |f| {
        if (std.mem.eql(u8, f.rule, "blanket_waitcnt_in_loop")) saw_wait = true;
        if (std.mem.eql(u8, f.rule, "unbalanced_s_setprio")) saw_prio = true;
    }
    try std.testing.expect(saw_wait);
    try std.testing.expect(saw_prio);
}

test "lint-sched flags raw nontemporal builtins outside hix2_kir_*.h and counts asm MALL ops" {
    const allocator = std.testing.allocator;
    const raw_src =
        \\__device__ uint32_t f(const uint32_t* p, uint32_t* q) {
        \\    uint32_t v = __builtin_nontemporal_load(p);
        \\    __builtin_nontemporal_store(v, q);
        \\    return v;
        \\}
    ;
    var bad_rep = LintReport{};
    defer bad_rep.deinit(allocator);
    try lintText(allocator, &bad_rep, "kernels/hip/custom/raw_nt.hip", raw_src);
    var raw_nt_warns: usize = 0;
    for (bad_rep.findings.items) |f| {
        if (std.mem.eql(u8, f.rule, "raw_nontemporal_builtin") and f.severity == .warn) raw_nt_warns += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), raw_nt_warns);

    var mall_rep = LintReport{};
    defer mall_rep.deinit(allocator);
    try lintText(allocator, &mall_rep, "kernels/hip/common/hix2_kir_mall.h", raw_src);
    try std.testing.expectEqual(@as(usize, 0), mall_rep.findings.items.len);

    const asm_src =
        \\hix2_probe_mall_policy:
        \\        global_load_dword v0, v[1:2], off slc
        \\        global_load_b32 v1, v[3:4], off slc dlc
        \\        global_load_b32 v2, v[5:6], off glc dlc
        \\        global_store_b32 v[7:8], v0, off slc
        \\        s_endpgm
    ;
    var asm_rep = LintReport{};
    defer asm_rep.deinit(allocator);
    try lintText(allocator, &asm_rep, "mall.s", asm_src);
    try std.testing.expectEqual(@as(usize, 2), asm_rep.mall.load_slc);
    try std.testing.expectEqual(@as(usize, 2), asm_rep.mall.load_dlc);
    try std.testing.expectEqual(@as(usize, 1), asm_rep.mall.load_glc);
    try std.testing.expectEqual(@as(usize, 1), asm_rep.mall.store_slc);
}

test "lint-sched wires live source-ceiling and occupancy-log ratchets" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Live source-ceiling ratchet against repo kernels/hip/ passes with 0 findings.
    var src_lint = LintReport{};
    defer src_lint.deinit(allocator);
    var src_rep = try runSourceCeilingRatchet(allocator, io, ".", &src_lint);
    defer src_rep.deinit(allocator);
    try std.testing.expect(src_rep.passed());
    try std.testing.expectEqual(@as(usize, 0), src_lint.errorCount(false));

    // 2. Occupancy-log ratchet catches a real GOLDEN_OCCUPANCY_BASELINES regression from a log file.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const log_text =
        \\[ISA-AUDIT PASS] hix2_dense_gemv_f16_smalln: wave=32 vgpr=65/65 (kd=65, 16w/simd) sgpr=40 spill=0v/0s lds=0B scratch=0B
        \\{"kernel":"hix2_dense_gemv_f16","mcpu":"gfx1011","vgpr":48,"kd_vgpr":48,"sgpr":32,"lds_bytes":0,"scratch_bytes":0,"vgpr_spill":0,"sgpr_spill":0,"vgpr_waves_per_simd":20,"lds_waves_per_simd":null,"effective_waves_per_simd":20}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "check_isa.log", .data = log_text });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const log_path = try std.fmt.allocPrint(allocator, "{s}/check_isa.log", .{path_buf[0..tmp_len]});
    defer allocator.free(log_path);

    var occ_lint = LintReport{};
    defer occ_lint.deinit(allocator);
    var occ_rep = try runOccupancyLogRatchet(allocator, io, log_path, "gfx1030", &occ_lint);
    defer occ_rep.deinit(allocator);
    try std.testing.expect(!occ_rep.passed());
    try std.testing.expectEqual(@as(usize, 1), occ_lint.errorCount(false));
    try std.testing.expectEqualStrings("occupancy_drop", occ_lint.findings.items[0].rule);

    // 3. Empty / error-only occupancy log fails closed with no_metrics.
    try tmp.dir.writeFile(io, .{ .sub_path = "empty_err.log", .data = "[ISA-AUDIT FAIL] k: broken hsaco\n" });
    const empty_log_path = try std.fmt.allocPrint(allocator, "{s}/empty_err.log", .{path_buf[0..tmp_len]});
    defer allocator.free(empty_log_path);

    var empty_lint = LintReport{};
    defer empty_lint.deinit(allocator);
    var empty_rep = try runOccupancyLogRatchet(allocator, io, empty_log_path, "gfx1030", &empty_lint);
    defer empty_rep.deinit(allocator);
    try std.testing.expect(!empty_rep.passed());
    try std.testing.expectEqual(@as(usize, 1), empty_lint.errorCount(false));
    try std.testing.expectEqualStrings("no_metrics", empty_lint.findings.items[0].rule);
}

test {
    _ = occupancy_ratchet;
    std.testing.refAllDecls(occupancy_ratchet);
}
