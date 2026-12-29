const std = @import("std");
const backend = @import("../model/spotlight_types.zig");
const tokenizer_mod = @import("../loader/tokenizer.zig");

pub const MAX_SPOTLIGHT_BODY_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_SPOTLIGHT_QUESTIONS: usize = 32;
pub const MAX_SPOTLIGHT_ITEMS: usize = 32_768;
pub const MAX_SPOTLIGHT_HEADS: usize = backend.MAX_SPOTLIGHT_HEADS;
pub const MAX_SPOTLIGHT_JSON_ARENA_BYTES: usize = 96 * 1024 * 1024;

pub const ContentEncoding = enum {
    identity,
    zstd,
    gzip,
    unsupported,

    pub fn fromHeaderValue(val: []const u8) ContentEncoding {
        const trimmed = std.mem.trim(u8, val, " \t");
        if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "identity")) return .identity;
        if (std.ascii.eqlIgnoreCase(trimmed, "zstd")) return .zstd;
        if (std.ascii.eqlIgnoreCase(trimmed, "gzip") or std.ascii.eqlIgnoreCase(trimmed, "x-gzip")) return .gzip;
        return .unsupported;
    }
};

pub const DecodedBody = struct {
    slice: []const u8,
    owned: ?[]u8 = null,

    pub fn deinit(self: *DecodedBody, allocator: std.mem.Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
        self.* = .{ .slice = &.{}, .owned = null };
    }
};

pub fn decodeSpotlightBody(
    allocator: std.mem.Allocator,
    raw_body: []const u8,
    encoding: ContentEncoding,
) !DecodedBody {
    return decodeSpotlightBodyWithLimit(allocator, raw_body, encoding, MAX_SPOTLIGHT_BODY_BYTES);
}

fn drainBoundedStream(allocator: std.mem.Allocator, reader: *std.Io.Reader, max_bytes: usize) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);

    var chunk: [16 * 1024]u8 = undefined;
    while (true) {
        const n = reader.readSliceShort(&chunk) catch |err| switch (err) {
            error.ReadFailed => return error.InvalidCompressedBody,
        };
        if (n == 0) break;
        if (n > max_bytes -| out.items.len or out.items.len + n > max_bytes) {
            return error.SpotlightPayloadTooLarge;
        }
        const grown = @min(std.ArrayList(u8).growCapacity(out.items.len + n), max_bytes);
        try out.ensureTotalCapacityPrecise(allocator, grown);
        out.appendSliceAssumeCapacity(chunk[0..n]);
    }
    return try out.toOwnedSlice(allocator);
}

pub fn decodeSpotlightBodyWithLimit(
    allocator: std.mem.Allocator,
    raw_body: []const u8,
    encoding: ContentEncoding,
    max_bytes: usize,
) !DecodedBody {
    if (raw_body.len > max_bytes) return error.SpotlightPayloadTooLarge;
    switch (encoding) {
        .identity => return .{ .slice = raw_body, .owned = null },
        .unsupported => return error.UnsupportedContentEncoding,
        .zstd => {
            const win_cap = std.compress.zstd.default_window_len + std.compress.zstd.block_size_max;
            const window_buf = try allocator.alloc(u8, win_cap);
            defer allocator.free(window_buf);
            var in: std.Io.Reader = .fixed(raw_body);
            var stream: std.compress.zstd.Decompress = .init(&in, window_buf, .{});
            const owned = try drainBoundedStream(allocator, &stream.reader, max_bytes);
            return .{ .slice = owned, .owned = owned };
        },
        .gzip => {
            var window_buf: [std.compress.flate.max_window_len]u8 = undefined;
            var in: std.Io.Reader = .fixed(raw_body);
            var stream: std.compress.flate.Decompress = .init(&in, .gzip, &window_buf);
            const owned = try drainBoundedStream(allocator, &stream.reader, max_bytes);
            return .{ .slice = owned, .owned = owned };
        },
    }
}

pub const PromptTemplate = enum {
    inkling2,
    chatml,
    qwen4,
    lfm3,
    mistral5,
    muse_glimmer,
    deepseek41,
    hy41,

    pub fn fromAny(tpl: anytype) PromptTemplate {
        return switch (tpl) {
            .inkling2 => .inkling2,
            .chatml => .chatml,
            .qwen4 => .qwen4,
            .lfm3 => .lfm3,
            .mistral5 => .mistral5,
            .muse_glimmer => .muse_glimmer,
            .deepseek41 => .deepseek41,
            .hy41 => .hy41,
        };
    }
};

pub const RequestMode = enum {
    stencil,
    legacy,
};

pub const Aggregation = enum {
    sum,
    mean,
    max,
};

pub const LineSlice = struct {
    /// 1-based line or item number (0-based = line_num - 1).
    line_num: usize,
    /// Byte offset of item/line content start inside `context_text`.
    start: usize,
    /// Byte offset of item/line content end (excluding trailing \r/\n) inside `context_text`.
    end: usize,
    /// Byte offset including prefix/trailing newline separator inside `context_text`.
    full_end: usize,
};

pub const StencilState = struct {
    task: ?[]u8 = null,
    commands: [][]u8 = &.{},
    said: ?[]u8 = null,
    intent: ?[]u8 = null,

    pub fn deinit(self: *StencilState, allocator: std.mem.Allocator) void {
        if (self.task) |t| allocator.free(t);
        for (self.commands) |cmd| allocator.free(cmd);
        if (self.commands.len > 0) allocator.free(self.commands);
        if (self.said) |s| allocator.free(s);
        if (self.intent) |i| allocator.free(i);
        self.* = .{};
    }
};

pub const SpotlightQuestion = struct {
    id: []u8,
    probe: []u8,
};

pub const ParsedSpotlightRequest = struct {
    allocator: std.mem.Allocator,
    mode: RequestMode,
    model_name: []u8,
    state: StencilState = .{},
    source: ?[]u8 = null,
    questions: []SpotlightQuestion,
    context_text: []u8,
    lines: []LineSlice,
    thinking: backend.SpotlightThinking = .high,
    top_k: usize = 20,
    threshold: f32 = 0.0,
    return_lines: bool = false,
    per_head: bool = false,
    aggregation: Aggregation = .sum,
    use_chat_template: bool = true,
    heads: []backend.SpotlightHeadWeight,

    pub fn deinit(self: *ParsedSpotlightRequest) void {
        self.allocator.free(self.model_name);
        self.state.deinit(self.allocator);
        if (self.source) |s| self.allocator.free(s);
        for (self.questions) |q| {
            self.allocator.free(q.id);
            self.allocator.free(q.probe);
        }
        self.allocator.free(self.questions);
        self.allocator.free(self.context_text);
        self.allocator.free(self.lines);
        self.allocator.free(self.heads);
    }
};

pub const TokenLineWeight = backend.SpotlightTokenLineWeight;
pub const TokenLineEntry = backend.SpotlightTokenLineEntry;

pub const LineSpanMap = struct {
    allocator: std.mem.Allocator,
    num_lines: usize,
    /// Indexed by `tok_idx - ctx_tok_start`.
    token_entries: []TokenLineEntry,
    weights: []TokenLineWeight,

    pub fn deinit(self: *LineSpanMap) void {
        self.allocator.free(self.token_entries);
        self.allocator.free(self.weights);
    }

    /// Maps every context token in `[ctx_tok_start .. ctx_tok_end)` back to 0-based item/line
    /// indices using normalized byte overlap between `token_spans` and `lines`.
    pub fn build(
        allocator: std.mem.Allocator,
        ctx_byte_start: usize,
        ctx_byte_end: usize,
        lines: []const LineSlice,
        token_spans: []const tokenizer_mod.TokenSpan,
        ctx_tok_start: usize,
        ctx_tok_end: usize,
    ) !LineSpanMap {
        const n_ctx_tok = ctx_tok_end - ctx_tok_start;
        const entries = try allocator.alloc(TokenLineEntry, n_ctx_tok);
        errdefer allocator.free(entries);

        var weights_list = std.ArrayList(TokenLineWeight).empty;
        errdefer weights_list.deinit(allocator);

        var tmp_overlaps = std.ArrayList(struct { line_idx: u32, bytes: usize }).empty;
        defer tmp_overlaps.deinit(allocator);

        var line_cursor: usize = 0;
        for (0..n_ctx_tok) |rel| {
            const sp = token_spans[ctx_tok_start + rel];
            const entry_off: u32 = @intCast(weights_list.items.len);
            if (lines.len == 0 or sp.end <= ctx_byte_start or sp.start >= ctx_byte_end) {
                entries[rel] = .{ .offset = entry_off, .len = 0 };
                continue;
            }
            const loc_start = @max(sp.start, ctx_byte_start) - ctx_byte_start;
            const loc_end = @min(sp.end, ctx_byte_end) - ctx_byte_start;
            if (loc_end <= loc_start) {
                entries[rel] = .{ .offset = entry_off, .len = 0 };
                continue;
            }

            while (line_cursor < lines.len and lines[line_cursor].full_end <= loc_start) {
                line_cursor += 1;
            }
            var scan_idx = line_cursor;
            while (scan_idx > 0 and lines[scan_idx - 1].full_end > loc_start) {
                scan_idx -= 1;
            }

            // Pass 1: overlap with item/line content `[start, end)`.
            tmp_overlaps.clearRetainingCapacity();
            var total_bytes: usize = 0;
            var idx = scan_idx;
            while (idx < lines.len and lines[idx].start < loc_end) : (idx += 1) {
                const ln = lines[idx];
                const ov_start = @max(loc_start, ln.start);
                const ov_end = @min(loc_end, ln.end);
                if (ov_end > ov_start) {
                    const b = ov_end - ov_start;
                    try tmp_overlaps.append(allocator, .{ .line_idx = @intCast(idx), .bytes = b });
                    total_bytes += b;
                }
            }

            // Pass 2: pure-newline / separator tokens fall back to `[start, full_end)`.
            if (total_bytes == 0) {
                idx = scan_idx;
                while (idx < lines.len and lines[idx].start < loc_end) : (idx += 1) {
                    const ln = lines[idx];
                    if (ln.end == ln.start) continue;
                    const ov_start = @max(loc_start, ln.start);
                    const ov_end = @min(loc_end, ln.full_end);
                    if (ov_end > ov_start) {
                        const b = ov_end - ov_start;
                        try tmp_overlaps.append(allocator, .{ .line_idx = @intCast(idx), .bytes = b });
                        total_bytes += b;
                    }
                }
            }

            if (total_bytes > 0) {
                const inv_total: f32 = 1.0 / @as(f32, @floatFromInt(total_bytes));
                for (tmp_overlaps.items) |ov| {
                    try weights_list.append(allocator, .{
                        .line_idx = ov.line_idx,
                        .weight = @as(f32, @floatFromInt(ov.bytes)) * inv_total,
                    });
                }
            }
            const added: u16 = @intCast(weights_list.items.len - entry_off);
            entries[rel] = .{ .offset = entry_off, .len = added };
        }

        return .{
            .allocator = allocator,
            .num_lines = lines.len,
            .token_entries = entries,
            .weights = try weights_list.toOwnedSlice(allocator),
        };
    }
};

pub const OwnedQuerySlice = struct {
    tokens: []u32,
    probe_start: usize,
    probe_end: usize,
};

pub const BuiltPrompt = struct {
    allocator: std.mem.Allocator,
    prefix_ids: []u32,
    ctx_tok_start: usize,
    ctx_tok_end: usize,
    queries: []OwnedQuerySlice,
    query_slices: []backend.SpotlightQuerySlice,
    total_input_tokens: usize,
    line_map: LineSpanMap,

    pub fn deinit(self: *BuiltPrompt) void {
        self.allocator.free(self.prefix_ids);
        for (self.queries) |q| self.allocator.free(q.tokens);
        self.allocator.free(self.queries);
        self.allocator.free(self.query_slices);
        self.line_map.deinit();
    }
};

pub const PendingSpotlight = struct {
    allocator: std.mem.Allocator,
    req: ParsedSpotlightRequest,
    built: BuiltPrompt,
    keep_alive: bool,
    req_id_str: [24]u8,
    req_id_len: usize,

    pub fn destroy(self: *PendingSpotlight) void {
        const a = self.allocator;
        self.built.deinit();
        self.req.deinit();
        a.destroy(self);
    }
};

pub const RankedLine = struct {
    line: usize,
    score: f32,
};

pub fn parseSpotlightRequest(
    allocator: std.mem.Allocator,
    body: []const u8,
    default_model_name: []const u8,
) !ParsedSpotlightRequest {
    return parseSpotlightRequestWithMaxItems(allocator, body, default_model_name, MAX_SPOTLIGHT_ITEMS);
}

const CappedAllocator = struct {
    backing: std.mem.Allocator,
    max_bytes: usize,
    cur: usize = 0,
    hit_cap: bool = false,

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const next = std.math.add(usize, self.cur, len) catch {
            self.hit_cap = true;
            return null;
        };
        if (next > self.max_bytes) {
            self.hit_cap = true;
            return null;
        }
        const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.cur = next;
        return ptr;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const next = if (new_len >= memory.len)
            (std.math.add(usize, self.cur, new_len - memory.len) catch {
                self.hit_cap = true;
                return false;
            })
        else
            self.cur - (memory.len - new_len);
        if (next > self.max_bytes) {
            self.hit_cap = true;
            return false;
        }
        if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.cur = next;
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const next = if (new_len >= memory.len)
            (std.math.add(usize, self.cur, new_len - memory.len) catch {
                self.hit_cap = true;
                return null;
            })
        else
            self.cur - (memory.len - new_len);
        if (next > self.max_bytes) {
            self.hit_cap = true;
            return null;
        }
        const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.cur = next;
        return ptr;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        self.backing.rawFree(memory, alignment, ret_addr);
        self.cur -= memory.len;
    }

    fn allocator(self: *@This()) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }
};

pub fn parseSpotlightRequestWithMaxItems(
    allocator: std.mem.Allocator,
    body: []const u8,
    default_model_name: []const u8,
    max_items_limit: usize,
) !ParsedSpotlightRequest {
    if (body.len == 0) return error.InvalidJsonBody;
    if (body.len > MAX_SPOTLIGHT_BODY_BYTES) return error.SpotlightPayloadTooLarge;

    const json_cap = @min(MAX_SPOTLIGHT_JSON_ARENA_BYTES, @max(@as(usize, 4 * 1024 * 1024), body.len *| 8));
    var capped = CappedAllocator{ .backing = allocator, .max_bytes = json_cap };
    var parse_arena = std.heap.ArenaAllocator.init(capped.allocator());
    defer parse_arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return if (capped.hit_cap) error.InvalidSpotlightRequest else error.OutOfMemory,
        else => return error.InvalidJsonBody,
    };
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidJsonBody,
    };

    var model_name = try allocator.dupe(u8, default_model_name);
    errdefer allocator.free(model_name);
    if (root.get("model")) |mv| {
        if (mv != .string) return error.InvalidSpotlightRequest;
        const next_model = try allocator.dupe(u8, mv.string);
        allocator.free(model_name);
        model_name = next_model;
    }

    var per_head = false;
    if (root.get("per_head")) |pv| {
        if (pv == .bool) {
            per_head = pv.bool;
        } else if (pv != .null) {
            return error.InvalidSpotlightRequest;
        }
    }

    var use_chat_template = true;
    if (root.get("chat_template")) |cv| {
        if (cv == .bool) {
            use_chat_template = cv.bool;
        } else if (cv != .null) {
            return error.InvalidSpotlightRequest;
        }
    }

    var thinking: backend.SpotlightThinking = .high;
    if (root.get("thinking")) |thv| {
        if (thv != .null) {
            if (thv != .string) return error.InvalidSpotlightRequest;
            if (std.mem.eql(u8, thv.string, "low")) {
                thinking = .low;
            } else if (std.mem.eql(u8, thv.string, "med") or std.mem.eql(u8, thv.string, "medium")) {
                thinking = .med;
            } else if (std.mem.eql(u8, thv.string, "high")) {
                thinking = .high;
            } else if (std.mem.eql(u8, thv.string, "max")) {
                thinking = .max;
            } else {
                return error.InvalidSpotlightRequest;
            }
        }
    }

    const heads = try parseHeadsArray(allocator, root.get("heads"));
    errdefer allocator.free(heads);

    const max_items = max_items_limit;
    const is_stencil = root.get("items") != null or root.get("questions") != null;
    if (is_stencil) {
        return parseStencilRequest(
            allocator,
            root,
            model_name,
            thinking,
            use_chat_template,
            heads,
            max_items,
        );
    }

    return parseLegacyRequest(
        allocator,
        root,
        model_name,
        thinking,
        per_head,
        use_chat_template,
        heads,
        max_items,
    );
}

fn parseU32JsonInt(v: std.json.Value) ?u32 {
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return null;
    return @intCast(v.integer);
}

fn parseHeadsArray(allocator: std.mem.Allocator, hv_opt: ?std.json.Value) ![]backend.SpotlightHeadWeight {
    var heads_list = std.ArrayList(backend.SpotlightHeadWeight).empty;
    errdefer heads_list.deinit(allocator);
    if (hv_opt) |hv| {
        if (hv != .null) {
            if (hv != .array or hv.array.items.len > MAX_SPOTLIGHT_HEADS) return error.InvalidSpotlightRequest;
            for (hv.array.items) |item| {
                switch (item) {
                    .object => |obj| {
                        const lv = obj.get("layer") orelse return error.InvalidSpotlightRequest;
                        const hdv = obj.get("head") orelse return error.InvalidSpotlightRequest;
                        const layer = parseU32JsonInt(lv) orelse return error.InvalidSpotlightRequest;
                        const head = parseU32JsonInt(hdv) orelse return error.InvalidSpotlightRequest;
                        var w: f32 = 1.0;
                        if (obj.get("weight")) |wv| {
                            if (wv != .null) {
                                w = jsonFloat(wv) orelse return error.InvalidSpotlightRequest;
                            }
                        }
                        try heads_list.append(allocator, .{
                            .layer = layer,
                            .head = head,
                            .weight = w,
                        });
                    },
                    .array => |arr| {
                        if (arr.items.len < 2 or arr.items.len > 3) return error.InvalidSpotlightRequest;
                        const layer = parseU32JsonInt(arr.items[0]) orelse return error.InvalidSpotlightRequest;
                        const head = parseU32JsonInt(arr.items[1]) orelse return error.InvalidSpotlightRequest;
                        var w: f32 = 1.0;
                        if (arr.items.len == 3) {
                            w = jsonFloat(arr.items[2]) orelse return error.InvalidSpotlightRequest;
                        }
                        try heads_list.append(allocator, .{
                            .layer = layer,
                            .head = head,
                            .weight = w,
                        });
                    },
                    else => return error.InvalidSpotlightRequest,
                }
            }
        }
    }
    return try heads_list.toOwnedSlice(allocator);
}

fn parseStencilRequest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    model_name: []u8,
    thinking: backend.SpotlightThinking,
    use_chat_template: bool,
    heads: []backend.SpotlightHeadWeight,
    max_items: usize,
) !ParsedSpotlightRequest {
    const items_v = root.get("items") orelse return error.InvalidSpotlightRequest;
    if (items_v != .array or items_v.array.items.len == 0 or items_v.array.items.len > max_items) {
        return error.InvalidSpotlightRequest;
    }

    const qmap_v = root.get("questions") orelse return error.InvalidSpotlightRequest;
    if (qmap_v != .object) return error.InvalidSpotlightRequest;
    const q_count = qmap_v.object.count();
    if (q_count == 0 or q_count > MAX_SPOTLIGHT_QUESTIONS) return error.InvalidSpotlightRequest;

    var state = StencilState{};
    errdefer state.deinit(allocator);
    if (root.get("state")) |sv| {
        if (sv != .null) {
            if (sv != .object) return error.InvalidSpotlightRequest;
            if (sv.object.get("task")) |tv| {
                if (tv != .null) {
                    if (tv != .string) return error.InvalidSpotlightRequest;
                    state.task = try allocator.dupe(u8, tv.string);
                }
            }
            if (sv.object.get("said")) |sdv| {
                if (sdv != .null) {
                    if (sdv != .string) return error.InvalidSpotlightRequest;
                    state.said = try allocator.dupe(u8, sdv.string);
                }
            }
            if (sv.object.get("intent")) |iv| {
                if (iv != .null) {
                    if (iv != .string) return error.InvalidSpotlightRequest;
                    state.intent = try allocator.dupe(u8, iv.string);
                }
            }
            if (sv.object.get("commands")) |cv| {
                if (cv != .null) {
                    if (cv != .array) return error.InvalidSpotlightRequest;
                    const cmds = try allocator.alloc([]u8, cv.array.items.len);
                    var done_cmds: usize = 0;
                    errdefer {
                        for (cmds[0..done_cmds]) |c| allocator.free(c);
                        allocator.free(cmds);
                    }
                    for (cv.array.items, 0..) |ci, i| {
                        if (ci != .string) return error.InvalidSpotlightRequest;
                        cmds[i] = try allocator.dupe(u8, ci.string);
                        done_cmds += 1;
                    }
                    state.commands = cmds;
                }
            }
        }
    }

    var source: ?[]u8 = null;
    errdefer if (source) |s| allocator.free(s);
    if (root.get("source")) |src_v| {
        if (src_v != .null) {
            if (src_v != .string) return error.InvalidSpotlightRequest;
            source = try allocator.dupe(u8, src_v.string);
        }
    }

    var questions = try allocator.alloc(SpotlightQuestion, q_count);
    var q_done: usize = 0;
    errdefer {
        for (questions[0..q_done]) |q| {
            allocator.free(q.id);
            allocator.free(q.probe);
        }
        allocator.free(questions);
    }
    var q_it = qmap_v.object.iterator();
    while (q_it.next()) |entry| {
        if (entry.key_ptr.*.len == 0) return error.InvalidSpotlightRequest;
        if (entry.value_ptr.* != .object) return error.InvalidSpotlightRequest;
        const pv = entry.value_ptr.object.get("probe") orelse return error.InvalidSpotlightRequest;
        if (pv != .string or pv.string.len == 0) return error.InvalidSpotlightRequest;
        const qid = try allocator.dupe(u8, entry.key_ptr.*);
        errdefer allocator.free(qid);
        const probe = try allocator.dupe(u8, pv.string);
        questions[q_done] = .{ .id = qid, .probe = probe };
        q_done += 1;
    }

    var ctx_buf = std.ArrayList(u8).empty;
    errdefer ctx_buf.deinit(allocator);
    const lines = try allocator.alloc(LineSlice, items_v.array.items.len);
    errdefer allocator.free(lines);
    var hdr_buf: [32]u8 = undefined;
    for (items_v.array.items, 0..) |item, i| {
        if (item != .string) return error.InvalidSpotlightRequest;
        const hdr = try std.fmt.bufPrint(&hdr_buf, "[{d}] ", .{i});
        if (ctx_buf.items.len + hdr.len + item.string.len + 1 > MAX_SPOTLIGHT_BODY_BYTES) {
            return error.SpotlightPayloadTooLarge;
        }
        try ctx_buf.appendSlice(allocator, hdr);
        const start = ctx_buf.items.len;
        try ctx_buf.appendSlice(allocator, item.string);
        const end = ctx_buf.items.len;
        try ctx_buf.append(allocator, '\n');
        lines[i] = .{
            .line_num = i + 1,
            .start = start,
            .end = end,
            .full_end = ctx_buf.items.len,
        };
    }

    return .{
        .allocator = allocator,
        .mode = .stencil,
        .model_name = model_name,
        .state = state,
        .source = source,
        .questions = questions,
        .context_text = try ctx_buf.toOwnedSlice(allocator),
        .lines = lines,
        .thinking = thinking,
        // Stencil responses only emit aggregate scores; avoid per-head tensor allocations.
        .per_head = false,
        .use_chat_template = use_chat_template,
        .heads = heads,
    };
}

fn parseLegacyRequest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    model_name: []u8,
    thinking: backend.SpotlightThinking,
    per_head: bool,
    use_chat_template: bool,
    heads: []backend.SpotlightHeadWeight,
    max_items: usize,
) !ParsedSpotlightRequest {
    const qv = root.get("query") orelse return error.InvalidSpotlightRequest;
    if (qv != .string or qv.string.len == 0) return error.InvalidSpotlightRequest;

    const has_text = root.get("text") != null and root.get("text").? != .null;
    const has_lines = root.get("lines") != null and root.get("lines").? != .null;
    if (has_text == has_lines) return error.InvalidSpotlightRequest;

    var context_text: []u8 = undefined;
    var lines: []LineSlice = undefined;
    if (has_text) {
        const tv = root.get("text").?;
        if (tv != .string or tv.string.len == 0) return error.InvalidSpotlightRequest;
        context_text = try allocator.dupe(u8, tv.string);
        errdefer allocator.free(context_text);
        lines = try splitTextLinesWithLimit(allocator, context_text, max_items);
    } else {
        const lv = root.get("lines").?;
        if (lv != .array or lv.array.items.len == 0 or lv.array.items.len > max_items) {
            return error.InvalidSpotlightRequest;
        }
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        const line_list = try allocator.alloc(LineSlice, lv.array.items.len);
        errdefer allocator.free(line_list);
        for (lv.array.items, 0..) |item, i| {
            if (item != .string) return error.InvalidSpotlightRequest;
            const start = buf.items.len;
            try buf.appendSlice(allocator, item.string);
            const end = buf.items.len;
            try buf.append(allocator, '\n');
            line_list[i] = .{
                .line_num = i + 1,
                .start = start,
                .end = end,
                .full_end = buf.items.len,
            };
        }
        context_text = try buf.toOwnedSlice(allocator);
        lines = line_list;
    }
    errdefer allocator.free(context_text);
    errdefer allocator.free(lines);

    var top_k: usize = 20;
    if (root.get("top_k")) |kv| {
        if (kv == .null) {} else if (kv == .integer and kv.integer >= 0) {
            top_k = @intCast(kv.integer);
        } else return error.InvalidSpotlightRequest;
    }

    var threshold: f32 = 0.0;
    if (root.get("threshold")) |tv| {
        if (tv == .null) {} else {
            threshold = jsonFloat(tv) orelse return error.InvalidSpotlightRequest;
        }
    }

    var return_lines = false;
    if (root.get("return_lines")) |rv| {
        if (rv == .bool) {
            return_lines = rv.bool;
        } else if (rv != .null) {
            return error.InvalidSpotlightRequest;
        }
    }

    var aggregation: Aggregation = .sum;
    if (root.get("aggregation")) |av| {
        if (av == .string) {
            if (std.mem.eql(u8, av.string, "sum")) {
                aggregation = .sum;
            } else if (std.mem.eql(u8, av.string, "mean")) {
                aggregation = .mean;
            } else if (std.mem.eql(u8, av.string, "max")) {
                aggregation = .max;
            } else return error.InvalidSpotlightRequest;
        } else if (av != .null) {
            return error.InvalidSpotlightRequest;
        }
    }

    const questions = try allocator.alloc(SpotlightQuestion, 1);
    errdefer allocator.free(questions);
    const qid = try allocator.dupe(u8, "q0");
    errdefer allocator.free(qid);
    const probe = try allocator.dupe(u8, qv.string);
    questions[0] = .{ .id = qid, .probe = probe };

    return .{
        .allocator = allocator,
        .mode = .legacy,
        .model_name = model_name,
        .questions = questions,
        .context_text = context_text,
        .lines = lines,
        .thinking = thinking,
        .top_k = top_k,
        .threshold = threshold,
        .return_lines = return_lines,
        .per_head = per_head,
        .aggregation = aggregation,
        .use_chat_template = use_chat_template,
        .heads = heads,
    };
}

fn jsonFloat(v: std.json.Value) ?f32 {
    const out: f32 = switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    if (!std.math.isFinite(out)) return null;
    return out;
}

pub fn splitTextLines(allocator: std.mem.Allocator, text: []const u8) ![]LineSlice {
    return splitTextLinesWithLimit(allocator, text, MAX_SPOTLIGHT_ITEMS);
}

pub fn splitTextLinesWithLimit(allocator: std.mem.Allocator, text: []const u8, max_lines: usize) ![]LineSlice {
    var out = std.ArrayList(LineSlice).empty;
    errdefer out.deinit(allocator);
    if (text.len == 0) return try out.toOwnedSlice(allocator);

    var pos: usize = 0;
    var line_num: usize = 1;
    while (pos < text.len) {
        if (out.items.len >= max_lines) return error.InvalidSpotlightRequest;
        const nl_rel = std.mem.indexOfScalarPos(u8, text, pos, '\n');
        const line_end = nl_rel orelse text.len;
        var content_end = line_end;
        if (content_end > pos and text[content_end - 1] == '\r') {
            content_end -= 1;
        }
        const full_end = if (nl_rel != null) line_end + 1 else text.len;
        try out.append(allocator, .{
            .line_num = line_num,
            .start = pos,
            .end = content_end,
            .full_end = full_end,
        });
        line_num += 1;
        pos = full_end;
    }
    return try out.toOwnedSlice(allocator);
}

fn appendPromptBoilerplate(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    template: PromptTemplate,
    is_prefix: bool,
) !void {
    if (is_prefix) {
        switch (template) {
            .inkling2 => try prompt.appendSlice(allocator, "<|start|>user\n"),
            .chatml => try prompt.appendSlice(allocator, "<|im_start|>user\n"),
            .qwen4 => try prompt.appendSlice(allocator, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n"),
            .lfm3 => try prompt.appendSlice(allocator, "<|startoftext|><|im_start|>user\n"),
            .mistral5 => try prompt.appendSlice(allocator, "<s>[INST]"),
            .muse_glimmer => try prompt.appendSlice(allocator, "<|begin_of_text|><|start|>user<|message|>"),
            .deepseek41 => try prompt.appendSlice(allocator, "<｜begin▁of▁sentence｜><｜User｜>"),
            .hy41 => try prompt.appendSlice(allocator, "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>"),
        }
    } else {
        switch (template) {
            .inkling2 => try prompt.appendSlice(allocator, "<|end|>\n<|start|>assistant\n"),
            .chatml => try prompt.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n"),
            .qwen4 => try prompt.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n<think>"),
            .lfm3 => try prompt.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n<think></think>"),
            .mistral5 => try prompt.appendSlice(allocator, "[/INST]"),
            .muse_glimmer => try prompt.appendSlice(allocator, "<|eot|><|start|>assistant to=user<|message|>"),
            .deepseek41 => try prompt.appendSlice(allocator, "<｜Assistant｜><think>"),
            .hy41 => try prompt.appendSlice(allocator, "<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"),
        }
    }
}

fn encodeWithSpansOrBytes(
    allocator: std.mem.Allocator,
    tok_opt: ?*const tokenizer_mod.BpeTokenizer,
    text: []const u8,
    max_tokens_opt: ?usize,
) ![]tokenizer_mod.TokenSpan {
    if (tok_opt) |tok| {
        return try tok.encodeWithSpansBounded(allocator, text, false, max_tokens_opt);
    }
    if (max_tokens_opt) |cap| {
        if (text.len > cap) return error.SequenceTooLong;
    }
    const byte_spans = try allocator.alloc(tokenizer_mod.TokenSpan, text.len);
    for (text, 0..) |b, bi| {
        byte_spans[bi] = .{ .id = b, .start = @intCast(bi), .end = @intCast(bi + 1) };
    }
    return byte_spans;
}

fn appendStateAndSourcePrefix(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    req: *const ParsedSpotlightRequest,
) !void {
    if (req.state.task) |t| {
        if (t.len > 0) {
            try buf.appendSlice(allocator, "[Task]\n");
            try buf.appendSlice(allocator, t);
            try buf.append(allocator, '\n');
        }
    }
    if (req.state.commands.len > 0) {
        try buf.appendSlice(allocator, "[Commands]\n");
        for (req.state.commands) |cmd| {
            try buf.appendSlice(allocator, "- ");
            try buf.appendSlice(allocator, cmd);
            try buf.append(allocator, '\n');
        }
    }
    if (req.state.said) |s| {
        if (s.len > 0) {
            try buf.appendSlice(allocator, "[Said]\n");
            try buf.appendSlice(allocator, s);
            try buf.append(allocator, '\n');
        }
    }
    if (req.state.intent) |in_s| {
        if (in_s.len > 0) {
            try buf.appendSlice(allocator, "[Intent]\n");
            try buf.appendSlice(allocator, in_s);
            try buf.append(allocator, '\n');
        }
    }
    if (req.source) |src| {
        if (src.len > 0) {
            try buf.appendSlice(allocator, "[Source]\n");
            try buf.appendSlice(allocator, src);
            try buf.append(allocator, '\n');
        }
    }
    if (req.mode == .stencil) {
        try buf.appendSlice(allocator, "[Items]\n");
    }
}

pub fn buildSpotlightPrompt(
    allocator: std.mem.Allocator,
    tok_opt: ?*const tokenizer_mod.BpeTokenizer,
    req: *const ParsedSpotlightRequest,
    template: PromptTemplate,
) !BuiltPrompt {
    return buildSpotlightPromptWithMaxSeqLen(allocator, tok_opt, req, template, null);
}

pub fn buildSpotlightPromptWithMaxSeqLen(
    allocator: std.mem.Allocator,
    tok_opt: ?*const tokenizer_mod.BpeTokenizer,
    req: *const ParsedSpotlightRequest,
    template: PromptTemplate,
    max_seq_len_opt: ?usize,
) !BuiltPrompt {
    var prefix_buf = std.ArrayList(u8).empty;
    defer prefix_buf.deinit(allocator);

    if (req.use_chat_template) {
        try appendPromptBoilerplate(allocator, &prefix_buf, template, true);
    }
    try appendStateAndSourcePrefix(allocator, &prefix_buf, req);
    const ctx_byte_start = prefix_buf.items.len;
    try prefix_buf.appendSlice(allocator, req.context_text);
    const ctx_byte_end = prefix_buf.items.len;

    const prefix_max_opt = if (max_seq_len_opt) |cap| (if (cap == 0) @as(usize, 0) else cap - 1) else null;
    const prefix_spans = try encodeWithSpansOrBytes(allocator, tok_opt, prefix_buf.items, prefix_max_opt);
    defer allocator.free(prefix_spans);
    if (max_seq_len_opt) |cap| {
        if (prefix_spans.len >= cap) return error.SequenceTooLong;
    }

    const prefix_ids = try allocator.alloc(u32, prefix_spans.len);
    errdefer allocator.free(prefix_ids);

    var ctx_tok_start: usize = prefix_spans.len;
    var ctx_tok_end: usize = 0;
    for (prefix_spans, 0..) |sp, i| {
        prefix_ids[i] = sp.id;
        if (sp.end > ctx_byte_start and sp.start < ctx_byte_end) {
            if (i < ctx_tok_start) ctx_tok_start = i;
            ctx_tok_end = i + 1;
        }
    }
    if (ctx_tok_start >= ctx_tok_end) return error.EmptyContextTokens;
    if (req.per_head and ((ctx_tok_end - ctx_tok_start) > backend.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS or req.questions.len > 1)) {
        return error.InvalidSpotlightRequest;
    }

    var line_map = try LineSpanMap.build(
        allocator,
        ctx_byte_start,
        ctx_byte_end,
        req.lines,
        prefix_spans,
        ctx_tok_start,
        ctx_tok_end,
    );
    errdefer line_map.deinit();

    const queries = try allocator.alloc(OwnedQuerySlice, req.questions.len);
    var q_done: usize = 0;
    errdefer {
        for (queries[0..q_done]) |q| allocator.free(q.tokens);
        allocator.free(queries);
    }
    const query_slices = try allocator.alloc(backend.SpotlightQuerySlice, req.questions.len);
    errdefer allocator.free(query_slices);

    var total_input_tokens: usize = prefix_ids.len;
    var q_buf = std.ArrayList(u8).empty;
    defer q_buf.deinit(allocator);

    for (req.questions, 0..) |q_item, qi| {
        q_buf.clearRetainingCapacity();
        if (req.context_text.len > 0 and req.context_text[req.context_text.len - 1] != '\n') {
            try q_buf.append(allocator, '\n');
        }
        if (req.mode == .stencil) {
            try q_buf.appendSlice(allocator, "\n[Question]\n");
        } else {
            try q_buf.appendSlice(allocator, "\nQuery: ");
        }
        const probe_byte_start = q_buf.items.len;
        try q_buf.appendSlice(allocator, q_item.probe);
        const probe_byte_end = q_buf.items.len;
        if (req.use_chat_template) {
            try appendPromptBoilerplate(allocator, &q_buf, template, false);
        }

        const q_rem_opt = if (max_seq_len_opt) |cap| (cap -| prefix_ids.len) else null;
        const q_spans = try encodeWithSpansOrBytes(allocator, tok_opt, q_buf.items, q_rem_opt);
        defer allocator.free(q_spans);
        if (q_spans.len == 0) return error.EmptyQueryTokens;
        if (max_seq_len_opt) |cap| {
            if (prefix_ids.len + q_spans.len > cap) return error.SequenceTooLong;
        }

        const q_ids = try allocator.alloc(u32, q_spans.len);
        errdefer allocator.free(q_ids);

        var probe_start: usize = q_spans.len;
        var probe_end: usize = 0;
        for (q_spans, 0..) |sp, i| {
            q_ids[i] = sp.id;
            if (sp.end > probe_byte_start and sp.start < probe_byte_end) {
                if (i < probe_start) probe_start = i;
                probe_end = i + 1;
            }
        }
        if (probe_start >= probe_end) {
            probe_start = 0;
            probe_end = q_ids.len;
        }

        queries[qi] = .{ .tokens = q_ids, .probe_start = probe_start, .probe_end = probe_end };
        query_slices[qi] = .{ .tokens = q_ids, .probe_start = probe_start, .probe_end = probe_end };
        total_input_tokens += q_ids.len;
        q_done += 1;
    }

    return .{
        .allocator = allocator,
        .prefix_ids = prefix_ids,
        .ctx_tok_start = ctx_tok_start,
        .ctx_tok_end = ctx_tok_end,
        .queries = queries,
        .query_slices = query_slices,
        .total_input_tokens = total_input_tokens,
        .line_map = line_map,
    };
}

pub fn aggregateItemScores(
    allocator: std.mem.Allocator,
    map: *const LineSpanMap,
    token_scores: []const f32,
) ![]f32 {
    const out = try allocator.alloc(f32, map.num_lines);
    @memset(out, 0.0);
    if (map.num_lines == 0 or token_scores.len != map.token_entries.len) return out;

    for (map.token_entries, 0..) |entry, rel| {
        const s = token_scores[rel];
        if (!std.math.isFinite(s) or s <= 0.0) continue;
        const wslice = map.weights[entry.offset .. entry.offset + entry.len];
        for (wslice) |tw| {
            out[tw.line_idx] += s * tw.weight;
        }
    }

    var total: f32 = 0.0;
    for (out) |*v| {
        if (!std.math.isFinite(v.*) or v.* < 0.0) v.* = 0.0;
        total += v.*;
    }
    if (total > 0.0 and std.math.isFinite(total)) {
        const inv: f32 = 1.0 / total;
        for (out) |*v| {
            const norm = v.* * inv;
            v.* = if (std.math.isFinite(norm)) @max(@as(f32, 0.0), @min(@as(f32, 1.0), norm)) else 0.0;
        }
    }
    return out;
}

pub fn aggregateItemMeanScores(
    allocator: std.mem.Allocator,
    map: *const LineSpanMap,
    token_scores: []const f32,
) ![]f32 {
    const out = try allocator.alloc(f32, map.num_lines);
    @memset(out, 0.0);
    if (map.num_lines == 0 or token_scores.len != map.token_entries.len) return out;

    const w_sum = try allocator.alloc(f64, map.num_lines);
    defer allocator.free(w_sum);
    @memset(w_sum, 0.0);

    const val_sum = try allocator.alloc(f64, map.num_lines);
    defer allocator.free(val_sum);
    @memset(val_sum, 0.0);

    for (map.token_entries, 0..) |entry, rel| {
        const s = token_scores[rel];
        if (!std.math.isFinite(s)) continue;
        const clamped: f64 = @max(@as(f64, 0.0), @min(@as(f64, 1.0), @as(f64, s)));
        const wslice = map.weights[entry.offset .. entry.offset + entry.len];
        for (wslice) |tw| {
            if (!std.math.isFinite(tw.weight) or tw.weight <= 0.0) continue;
            const w: f64 = @as(f64, tw.weight);
            val_sum[tw.line_idx] += clamped * w;
            w_sum[tw.line_idx] += w;
        }
    }

    for (out, 0..) |*v, i| {
        if (w_sum[i] > 0.0) {
            const mean_val: f32 = @floatCast(val_sum[i] / w_sum[i]);
            v.* = if (std.math.isFinite(mean_val)) @max(@as(f32, 0.0), @min(@as(f32, 1.0), mean_val)) else 0.0;
        }
    }
    return out;
}

pub fn aggregateAndRankLines(
    allocator: std.mem.Allocator,
    map: *const LineSpanMap,
    token_scores: []const f32,
    aggregation: Aggregation,
    threshold: f32,
    top_k: usize,
) ![]RankedLine {
    if (map.num_lines == 0 or token_scores.len != map.token_entries.len) {
        return try allocator.alloc(RankedLine, 0);
    }

    const line_raw = try allocator.alloc(f32, map.num_lines);
    defer allocator.free(line_raw);
    @memset(line_raw, 0.0);

    const line_w = try allocator.alloc(f32, map.num_lines);
    defer allocator.free(line_w);
    @memset(line_w, 0.0);

    for (map.token_entries, 0..) |entry, rel| {
        const s = token_scores[rel];
        if (!std.math.isFinite(s)) continue;
        const wslice = map.weights[entry.offset .. entry.offset + entry.len];
        for (wslice) |tw| {
            const li = tw.line_idx;
            switch (aggregation) {
                .sum => {
                    line_raw[li] += s * tw.weight;
                    line_w[li] = 1.0;
                },
                .mean => {
                    line_raw[li] += s * tw.weight;
                    line_w[li] += tw.weight;
                },
                .max => {
                    if (line_w[li] == 0.0 or s > line_raw[li]) {
                        line_raw[li] = s;
                    }
                    line_w[li] = 1.0;
                },
            }
        }
    }

    var filtered = std.ArrayList(RankedLine).empty;
    errdefer filtered.deinit(allocator);
    for (0..map.num_lines) |li| {
        var score: f32 = 0.0;
        if (line_w[li] > 0.0) {
            score = switch (aggregation) {
                .sum, .max => line_raw[li],
                .mean => line_raw[li] / line_w[li],
            };
        }
        if (std.math.isFinite(score) and score >= threshold) {
            try filtered.append(allocator, .{ .line = li + 1, .score = score });
        }
    }

    std.mem.sort(RankedLine, filtered.items, {}, struct {
        fn lessThan(_: void, a: RankedLine, b: RankedLine) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.line < b.line;
        }
    }.lessThan);

    if (top_k > 0 and filtered.items.len > top_k) {
        filtered.shrinkRetainingCapacity(top_k);
    }
    return try filtered.toOwnedSlice(allocator);
}

fn appendJsonEscaped(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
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
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    _ = try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c});
                    try out.appendSlice(allocator, &buf);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

pub fn formatStencilErrorJson(allocator: std.mem.Allocator, code: []const u8, message: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"error\":");
    try appendJsonEscaped(allocator, &out, code);
    try out.appendSlice(allocator, ",\"message\":");
    try appendJsonEscaped(allocator, &out, message);
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatSpotlightResponseJson(
    allocator: std.mem.Allocator,
    req: *const ParsedSpotlightRequest,
    built: *const BuiltPrompt,
    result: *const backend.SpotlightResult,
) ![]u8 {
    if (req.mode == .legacy) {
        return formatLegacyResponseJson(allocator, req, built, result);
    }

    if (result.query_scores.len != req.questions.len) return error.SpotlightScoreCountMismatch;

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var num_buf: [64]u8 = undefined;

    try out.appendSlice(allocator, "{\"answers\":{");
    for (req.questions, 0..) |q_item, qi| {
        if (qi > 0) try out.append(allocator, ',');
        try appendJsonEscaped(allocator, &out, q_item.id);
        try out.appendSlice(allocator, ":{\"scores\":[");

        const qs = result.query_scores[qi];
        const use_sidecar = (qs.line_scores.len == built.line_map.num_lines);
        const item_scores = if (use_sidecar)
            qs.line_scores
        else if (qs.scores_are_probabilities)
            try aggregateItemMeanScores(allocator, &built.line_map, qs.token_scores)
        else
            try aggregateItemScores(allocator, &built.line_map, qs.token_scores);
        defer if (!use_sidecar) allocator.free(item_scores);
        for (item_scores, 0..) |sc, si| {
            if (si > 0) try out.append(allocator, ',');
            const val_s = try std.fmt.bufPrint(&num_buf, "{d:.6}", .{sc});
            try out.appendSlice(allocator, val_s);
        }
        try out.appendSlice(allocator, "]}");
    }

    const tail = try std.fmt.bufPrint(&num_buf, "}},\"usage\":{{\"input_tokens\":{d}}}}}\n", .{built.total_input_tokens});
    try out.appendSlice(allocator, tail);
    return try out.toOwnedSlice(allocator);
}

fn formatLegacyResponseJson(
    allocator: std.mem.Allocator,
    req: *const ParsedSpotlightRequest,
    built: *const BuiltPrompt,
    result: *const backend.SpotlightResult,
) ![]u8 {
    if (result.query_scores.len == 0) return error.SpotlightScoreCountMismatch;
    const qs0 = result.query_scores[0];
    const ranked = try aggregateAndRankLines(
        allocator,
        &built.line_map,
        qs0.token_scores,
        req.aggregation,
        req.threshold,
        req.top_k,
    );
    defer allocator.free(ranked);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var num_buf: [64]u8 = undefined;

    try out.appendSlice(allocator, "{\"object\":\"spotlight.score\",\"model\":");
    try appendJsonEscaped(allocator, &out, req.model_name);
    const meta = try std.fmt.allocPrint(
        allocator,
        ",\"prompt_tokens\":{d},\"context_tokens\":{d},\"query_tokens\":{d},\"scored_lines\":{d},\"results\":[",
        .{
            built.total_input_tokens,
            built.ctx_tok_end - built.ctx_tok_start,
            built.queries[0].tokens.len,
            req.lines.len,
        },
    );
    defer allocator.free(meta);
    try out.appendSlice(allocator, meta);

    for (ranked, 0..) |item, i| {
        if (i > 0) try out.append(allocator, ',');
        const head_str = try std.fmt.bufPrint(&num_buf, "{{\"line\":{d},\"score\":{d:.6}", .{ item.line, item.score });
        try out.appendSlice(allocator, head_str);
        if (req.return_lines) {
            const ls = req.lines[item.line - 1];
            try out.appendSlice(allocator, ",\"text\":");
            try appendJsonEscaped(allocator, &out, req.context_text[ls.start..ls.end]);
        }
        try out.append(allocator, '}');
    }
    try out.append(allocator, ']');

    if (req.per_head and qs0.head_scores.len > 0) {
        try out.appendSlice(allocator, ",\"head_scores\":[");
        for (qs0.head_scores, 0..) |hs, hi| {
            if (hi > 0) try out.append(allocator, ',');
            const h_prefix = try std.fmt.bufPrint(&num_buf, "{{\"layer\":{d},\"head\":{d},\"results\":[", .{ hs.layer, hs.head });
            try out.appendSlice(allocator, h_prefix);
            const h_ranked = try aggregateAndRankLines(
                allocator,
                &built.line_map,
                hs.token_scores,
                req.aggregation,
                req.threshold,
                req.top_k,
            );
            defer allocator.free(h_ranked);
            for (h_ranked, 0..) |rit, ri| {
                if (ri > 0) try out.append(allocator, ',');
                const r_str = try std.fmt.bufPrint(&num_buf, "{{\"line\":{d},\"score\":{d:.6}}}", .{ rit.line, rit.score });
                try out.appendSlice(allocator, r_str);
            }
            try out.appendSlice(allocator, "]}");
        }
        try out.append(allocator, ']');
    }

    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "splitTextLines handles trailing newline, CRLF, and blank lines" {
    const a = std.testing.allocator;
    const text = "alpha\r\nbeta\n\ngamma\n";
    const lines = try splitTextLines(a, text);
    defer a.free(lines);

    try std.testing.expectEqual(@as(usize, 4), lines.len);
    try std.testing.expectEqualStrings("alpha", text[lines[0].start..lines[0].end]);
    try std.testing.expectEqual(@as(usize, 1), lines[0].line_num);
    try std.testing.expectEqualStrings("beta", text[lines[1].start..lines[1].end]);
    try std.testing.expectEqualStrings("", text[lines[2].start..lines[2].end]);
    try std.testing.expectEqualStrings("gamma", text[lines[3].start..lines[3].end]);
    try std.testing.expectEqual(@as(usize, text.len), lines[3].full_end);
}

test "parseSpotlightRequest parses canonical Stencil schema and enforces constraints" {
    const a = std.testing.allocator;
    const body =
        \\{"model":"whiskers-1.0.0","state":{"task":"fix auth","commands":["zig build test"],"said":"checking token","intent":"locate verifier"},"source":"src/auth.zig","items":["fn foo() {}","fn verifyToken() { return true; }",""],"questions":{"q1":{"probe":"where is verifyToken"},"q2":{"probe":"where is foo"}},"thinking":"low"}
    ;
    var req = try parseSpotlightRequest(a, body, "qwen4");
    defer req.deinit();

    try std.testing.expectEqual(RequestMode.stencil, req.mode);
    try std.testing.expectEqualStrings("whiskers-1.0.0", req.model_name);
    try std.testing.expectEqualStrings("fix auth", req.state.task.?);
    try std.testing.expectEqual(@as(usize, 1), req.state.commands.len);
    try std.testing.expectEqualStrings("src/auth.zig", req.source.?);
    try std.testing.expectEqual(@as(usize, 3), req.lines.len);
    try std.testing.expectEqual(@as(usize, 2), req.questions.len);
    try std.testing.expectEqualStrings("q1", req.questions[0].id);
    try std.testing.expectEqualStrings("where is verifyToken", req.questions[0].probe);
    try std.testing.expectEqualStrings("q2", req.questions[1].id);
    try std.testing.expectEqual(backend.SpotlightThinking.low, req.thinking);

    // Invalid cases: empty items, empty questions, invalid thinking, item count cap
    try std.testing.expectError(error.InvalidSpotlightRequest, parseSpotlightRequest(a, "{\"items\":[],\"questions\":{\"q\":{\"probe\":\"x\"}}}", "m"));
    try std.testing.expectError(error.InvalidSpotlightRequest, parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{}}", "m"));
    try std.testing.expectError(error.InvalidSpotlightRequest, parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"thinking\":\"bogus\"}", "m"));
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequestWithMaxItems(a, "{\"items\":[\"a\",\"b\",\"c\"],\"questions\":{\"q\":{\"probe\":\"x\"}}}", "m", 2),
    );
    try std.testing.expectError(error.InvalidSpotlightRequest, splitTextLinesWithLimit(a, "a\nb\nc", 2));

    // Stencil ignores per_head=true to prevent multi-GiB head tensor allocations when output omits head_scores.
    var st_per_head = try parseSpotlightRequest(
        a,
        "{\"items\":[\"a\",\"b\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"per_head\":true}",
        "m",
    );
    defer st_per_head.deinit();
    try std.testing.expect(!st_per_head.per_head);

    var legacy_per_head = try parseSpotlightRequest(
        a,
        "{\"query\":\"x\",\"lines\":[\"a\",\"b\"],\"per_head\":true}",
        "m",
    );
    defer legacy_per_head.deinit();
    try std.testing.expect(legacy_per_head.per_head);

    // Oversize prefix or probe rejected during bounded tokenization without materializing full spans.
    var tiny_scratch: [4096]u8 = undefined;
    var tiny_fba = std.heap.FixedBufferAllocator.init(&tiny_scratch);
    try std.testing.expectError(
        error.SequenceTooLong,
        buildSpotlightPromptWithMaxSeqLen(tiny_fba.allocator(), null, &st_per_head, .chatml, 16),
    );
    var big_probe_req = try parseSpotlightRequest(
        a,
        "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"this_probe_is_longer_than_remaining_budget\"}},\"chat_template\":false}",
        "m",
    );
    defer big_probe_req.deinit();
    try std.testing.expectError(
        error.SequenceTooLong,
        buildSpotlightPromptWithMaxSeqLen(a, null, &big_probe_req, .chatml, 32),
    );

    // Probe span excludes both preceding question header and trailing assistant boilerplate.
    var built_tpl = try buildSpotlightPrompt(a, null, &st_per_head, .lfm3);
    defer built_tpl.deinit();
    const qs0 = built_tpl.query_slices[0];
    try std.testing.expect(qs0.probe_start > 0);
    try std.testing.expect(qs0.probe_end < qs0.tokens.len);
    try std.testing.expectEqual(@as(usize, 1), qs0.probe_end - qs0.probe_start);
    try std.testing.expectEqual(@as(u32, 'x'), qs0.tokens[qs0.probe_start]);

    // Head layer/head indices > u32 max are rejected with InvalidSpotlightRequest without @intCast trap.
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[{\"layer\":4294967296,\"head\":0}]}", "m"),
    );
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[{\"layer\":0,\"head\":4294967296}]}", "m"),
    );
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[[4294967296,0]]}", "m"),
    );
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[[0,4294967296]]}", "m"),
    );
    var max_u32_heads = try parseSpotlightRequest(
        a,
        "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[{\"layer\":4294967295,\"head\":4294967295}]}",
        "m",
    );
    defer max_u32_heads.deinit();
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), max_u32_heads.heads[0].layer);
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), max_u32_heads.heads[0].head);

    // Legacy per_head=true is bounded to MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS.
    const big_legacy_ctx = try a.alloc(u8, backend.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS + 64);
    defer a.free(big_legacy_ctx);
    @memset(big_legacy_ctx, 'a');
    const big_legacy_json = try std.fmt.allocPrint(
        a,
        "{{\"query\":\"x\",\"text\":\"{s}\",\"per_head\":true,\"chat_template\":false}}",
        .{big_legacy_ctx},
    );
    defer a.free(big_legacy_json);
    var big_legacy_req = try parseSpotlightRequest(a, big_legacy_json, "m");
    defer big_legacy_req.deinit();
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        buildSpotlightPrompt(a, null, &big_legacy_req, .chatml),
    );

    // Explicit heads list exceeding MAX_SPOTLIGHT_HEADS is rejected cleanly without unbounded allocation.
    var many_heads_json = std.ArrayList(u8).empty;
    defer many_heads_json.deinit(a);
    try many_heads_json.appendSlice(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[");
    for (0..MAX_SPOTLIGHT_HEADS + 1) |hi| {
        if (hi > 0) try many_heads_json.append(a, ',');
        try many_heads_json.appendSlice(a, "[0,0]");
    }
    try many_heads_json.appendSlice(a, "]}");
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequest(a, many_heads_json.items, "m"),
    );

    // Reject head weights that overflow f32 to infinity when narrowed from JSON f64.
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[[0,0,1e40]]}", "m"),
    );
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequest(a, "{\"items\":[\"a\"],\"questions\":{\"q\":{\"probe\":\"x\"}},\"heads\":[{\"layer\":0,\"head\":0,\"weight\":-1e40}]}", "m"),
    );
}

test "decodeSpotlightBody supports zstd, gzip, corrupt error, and 32 MiB size limit" {
    const a = std.testing.allocator;
    const zstd_payload = [_]u8{
        0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x05, 0x03, 0x00, 0xa2, 0xc6, 0x15, 0x1a, 0x80, 0xc7, 0x19,
        0x03, 0xb3, 0x15, 0x51, 0xac, 0x9b, 0x88, 0x76, 0x64, 0x3c, 0x53, 0x05, 0x4d, 0x64, 0x85, 0xe6,
        0xdf, 0x76, 0x20, 0xc9, 0x40, 0xa6, 0x02, 0xef, 0x86, 0xa5, 0x71, 0xc2, 0xd2, 0x64, 0x29, 0x6a,
        0x9f, 0xf7, 0xc6, 0x73, 0xc0, 0x18, 0x65, 0x87, 0x1b, 0xcb, 0x0e, 0xdf, 0xc5, 0xb4, 0x6d, 0x16,
        0x96, 0x8f, 0x60, 0x95, 0x4d, 0x87, 0x4c, 0x48, 0xe6, 0xfa, 0x7c, 0x20, 0x25, 0x1d, 0x07, 0xf0,
        0x55, 0xd9, 0xf4, 0x73, 0x41, 0x14, 0x84, 0x01, 0x58, 0x26, 0x93, 0x55, 0xd4, 0x8c, 0xa7, 0x44,
        0x98, 0xda, 0x05, 0x01, 0x00, 0x55, 0xcb, 0x54, 0x14, 0x26, 0x05, 0xdb, 0x04,
    };
    var dec_z = try decodeSpotlightBody(a, &zstd_payload, .zstd);
    defer dec_z.deinit(a);
    var req_z = try parseSpotlightRequest(a, dec_z.slice, "whiskers-1.0.0");
    defer req_z.deinit();
    try std.testing.expectEqual(@as(usize, 2), req_z.lines.len);
    try std.testing.expectEqual(backend.SpotlightThinking.low, req_z.thinking);

    // Decompressed size exceeding tight max_bytes triggers SpotlightPayloadTooLarge (413).
    try std.testing.expectError(
        error.SpotlightPayloadTooLarge,
        decodeSpotlightBodyWithLimit(a, &zstd_payload, .zstd, zstd_payload.len),
    );

    const gzip_payload = [_]u8{
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x25, 0x8c, 0x4b, 0x0a, 0x80, 0x20,
        0x00, 0x05, 0xaf, 0x12, 0x6f, 0x6d, 0xa2, 0x5b, 0xaf, 0x12, 0x2d, 0x8a, 0x1e, 0x28, 0xf9, 0xa9,
        0x2c, 0x5a, 0x88, 0x77, 0x4f, 0x69, 0x33, 0x8b, 0x61, 0x98, 0x82, 0x90, 0x36, 0x7a, 0x18, 0xbc,
        0xd6, 0xe5, 0x9d, 0x57, 0x1e, 0xb5, 0x54, 0x52, 0x41, 0xc0, 0xdd, 0x0c, 0x19, 0x66, 0xc2, 0xe2,
        0x0f, 0xbb, 0x34, 0x11, 0xc9, 0xcd, 0x73, 0xe8, 0x1e, 0xb3, 0xc0, 0xf9, 0x30, 0xdf, 0x2e, 0xc5,
        0xd6, 0x14, 0x9c, 0xba, 0xf3, 0xb8, 0xd2, 0xca, 0xf6, 0xfa, 0x4b, 0xd4, 0x5a, 0x3f, 0x1d, 0xe6,
        0xb9, 0xc8, 0x60, 0x00, 0x00, 0x00,
    };
    var dec_g = try decodeSpotlightBody(a, &gzip_payload, .gzip);
    defer dec_g.deinit(a);
    var req_g = try parseSpotlightRequest(a, dec_g.slice, "whiskers-1.0.0");
    defer req_g.deinit();
    try std.testing.expectEqual(@as(usize, 2), req_g.lines.len);

    // Corrupt zstd rejected cleanly.
    try std.testing.expectError(error.InvalidCompressedBody, decodeSpotlightBody(a, "not-zstd", .zstd));

    // Compressed payloads expanding past max_bytes (1 MiB zstd / 128 KiB gzip) must abort
    // cleanly without allocating an unbounded output buffer.
    const zstd_bomb = [_]u8{
        0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x68, 0x4c, 0x00, 0x00, 0x08, 0x00, 0x01, 0x00, 0xfc, 0xff, 0x39,
        0x10, 0x02, 0x02, 0x00, 0x10, 0x00, 0x02, 0x00, 0x10, 0x00, 0x02, 0x00, 0x10, 0x00, 0x02, 0x00,
        0x10, 0x00, 0x02, 0x00, 0x10, 0x00, 0x02, 0x00, 0x10, 0x00, 0x02, 0x00, 0x10, 0x00, 0x02, 0x00,
        0x10, 0x00,
    };
    const gzip_bomb = [_]u8{
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xed, 0xc1, 0x31, 0x01, 0x00, 0x00,
        0x00, 0xc2, 0xa0, 0xf5, 0x4f, 0xed, 0x61, 0x0d, 0xa0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6e, 0xcd, 0xcd, 0xe8, 0x7e, 0x00, 0x00, 0x02,
        0x00,
    };
    const TrackingAlloc = struct {
        backing: std.mem.Allocator,
        cur: usize = 0,
        peak: usize = 0,
        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
            self.cur += len;
            self.peak = @max(self.peak, self.cur);
            return ptr;
        }
        fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
            self.cur = self.cur - memory.len + new_len;
            self.peak = @max(self.peak, self.cur);
            return true;
        }
        fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
            self.cur = self.cur - memory.len + new_len;
            self.peak = @max(self.peak, self.cur);
            return ptr;
        }
        fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.backing.rawFree(memory, alignment, ret_addr);
            self.cur -= memory.len;
        }
        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            } };
        }
    };
    // Exact boundary passes; 1 byte tighter fails (zstd_payload expands past raw length).
    var exact_z = try decodeSpotlightBodyWithLimit(a, &zstd_payload, .zstd, dec_z.slice.len);
    exact_z.deinit(a);
    try std.testing.expectError(
        error.SpotlightPayloadTooLarge,
        decodeSpotlightBodyWithLimit(a, &zstd_payload, .zstd, dec_z.slice.len - 1),
    );
    try std.testing.expectError(
        error.SpotlightPayloadTooLarge,
        decodeSpotlightBodyWithLimit(a, &gzip_payload, .gzip, dec_g.slice.len),
    );

    // Gzip bomb (128 KiB) with max_bytes=256 fails on first chunk with 0 heap output allocations.
    var gz_scratch: [16 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&gz_scratch);
    try std.testing.expectError(
        error.SpotlightPayloadTooLarge,
        decodeSpotlightBodyWithLimit(fba.allocator(), &gzip_bomb, .gzip, 256),
    );
    // Zstd bomb (1 MiB) with max_bytes=256 allocates only the fixed window buffer (0 output bytes).
    var tr = TrackingAlloc{ .backing = a };
    try std.testing.expectError(
        error.SpotlightPayloadTooLarge,
        decodeSpotlightBodyWithLimit(tr.allocator(), &zstd_bomb, .zstd, 256),
    );
    try std.testing.expectEqual(@as(usize, 0), tr.cur);
    try std.testing.expectEqual(std.compress.zstd.default_window_len + std.compress.zstd.block_size_max, tr.peak);
}

test "Stencil multi-question shared prefill and response invariants" {
    const a = std.testing.allocator;
    const body =
        \\{"model":"whiskers-1.0.0","state":{"task":"find bug","commands":["rg"],"said":"look","intent":"find"},"source":"foo.zig","items":["fn alpha()","fn needle()",""],"questions":{"q1":{"probe":"needle"},"q2":{"probe":"alpha"}}}
    ;
    var req = try parseSpotlightRequest(a, body, "qwen4");
    defer req.deinit();

    var built = try buildSpotlightPrompt(a, null, &req, .chatml);
    defer built.deinit();

    try std.testing.expectEqual(@as(usize, 2), built.query_slices.len);
    const n_ctx = built.ctx_tok_end - built.ctx_tok_start;

    const q1_scores = try a.alloc(f32, n_ctx);
    @memset(q1_scores, 0.01);
    const q2_scores = try a.alloc(f32, n_ctx);
    @memset(q2_scores, 0.01);
    // Boost tokens belonging to item 1 ("fn needle()") in q1 and item 0 ("fn alpha()") in q2.
    for (built.line_map.token_entries, 0..) |entry, ti| {
        for (built.line_map.weights[entry.offset .. entry.offset + entry.len]) |tw| {
            if (tw.line_idx == 1) q1_scores[ti] = 0.90;
            if (tw.line_idx == 0) q2_scores[ti] = 0.90;
        }
    }
    const qs = try a.alloc(backend.SpotlightQueryScores, 2);
    qs[0] = .{ .token_scores = q1_scores };
    qs[1] = .{ .token_scores = q2_scores };
    var res = backend.SpotlightResult{ .query_scores = qs };
    defer res.deinit(a);

    const json_bytes = try formatSpotlightResponseJson(a, &req, &built, &res);
    defer a.free(json_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const answers = root.get("answers").?.object;
    try std.testing.expectEqual(@as(usize, 2), answers.count());
    for ([_][]const u8{ "q1", "q2" }) |qid| {
        const sc_arr = answers.get(qid).?.object.get("scores").?.array.items;
        try std.testing.expectEqual(@as(usize, 3), sc_arr.len);
        for (sc_arr) |sv| {
            const f = jsonFloat(sv).?;
            try std.testing.expect(std.math.isFinite(f) and f >= 0.0 and f <= 1.0);
        }
    }
    try std.testing.expect(jsonFloat(answers.get("q1").?.object.get("scores").?.array.items[1]).? >
        jsonFloat(answers.get("q1").?.object.get("scores").?.array.items[0]).?);
    try std.testing.expect(jsonFloat(answers.get("q2").?.object.get("scores").?.array.items[0]).? >
        jsonFloat(answers.get("q2").?.object.get("scores").?.array.items[1]).?);
    try std.testing.expectEqual(@as(i64, @intCast(built.total_input_tokens)), root.get("usage").?.object.get("input_tokens").?.integer);
}

test "parseSpotlightRequest legacy fallback and LineSpanMap aggregation" {
    const a = std.testing.allocator;
    const body =
        \\{"query":"find key","lines":["l1","l2"],"top_k":5,"threshold":0.05,"return_lines":true,"per_head":true,"aggregation":"max","heads":[{"layer":2,"head":3,"weight":1.5},[6,1],[10,4,0.25]]}
    ;
    var req = try parseSpotlightRequest(a, body, "lfm3");
    defer req.deinit();

    try std.testing.expectEqual(RequestMode.legacy, req.mode);
    try std.testing.expectEqualStrings("lfm3", req.model_name);
    try std.testing.expectEqual(@as(usize, 1), req.questions.len);
    try std.testing.expectEqualStrings("find key", req.questions[0].probe);
    try std.testing.expectEqual(@as(usize, 3), req.heads.len);

    const ctx = "aa\nbbbb\n";
    const lines = try splitTextLines(a, ctx);
    defer a.free(lines);
    const spans = [_]tokenizer_mod.TokenSpan{
        .{ .id = 10, .start = 0, .end = 10 },
        .{ .id = 11, .start = 10, .end = 15 },
        .{ .id = 12, .start = 15, .end = 18 },
        .{ .id = 13, .start = 18, .end = 25 },
    };
    var map = try LineSpanMap.build(a, 10, 10 + ctx.len, lines, &spans, 1, 3);
    defer map.deinit();

    const scores = [_]f32{ 0.4, 0.5 };
    const ranked_sum = try aggregateAndRankLines(a, &map, &scores, .sum, 0.0, 0);
    defer a.free(ranked_sum);
    try std.testing.expectEqual(@as(usize, 2), ranked_sum.len);
    try std.testing.expectEqual(@as(usize, 2), ranked_sum[0].line);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), ranked_sum[0].score, 1e-5);
}

test "aggregateItemMeanScores preserves calibrated per-item probability independently of item length" {
    const a = std.testing.allocator;
    const body =
        \\{"items":["short needle","this is a very long irrelevant boilerplate line with many more bytes"],"questions":{"q0":{"probe":"needle"}}}
    ;
    var req = try parseSpotlightRequest(a, body, "ctxprune-small");
    defer req.deinit();
    req.use_chat_template = false;

    var built = try buildSpotlightPrompt(a, null, &req, .chatml);
    defer built.deinit();

    const n_ctx = built.ctx_tok_end - built.ctx_tok_start;
    const tok_probs = try a.alloc(f32, n_ctx);
    @memset(tok_probs, 0.05);
    for (built.line_map.token_entries, 0..) |entry, ti| {
        for (built.line_map.weights[entry.offset .. entry.offset + entry.len]) |tw| {
            if (tw.line_idx == 0) tok_probs[ti] = 0.92;
        }
    }

    const qs = try a.alloc(backend.SpotlightQueryScores, 1);
    qs[0] = .{ .token_scores = tok_probs, .scores_are_probabilities = true };
    var res = backend.SpotlightResult{ .query_scores = qs };
    defer res.deinit(a);

    const json_bytes = try formatSpotlightResponseJson(a, &req, &built, &res);
    defer a.free(json_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
    defer parsed.deinit();
    const sc = parsed.value.object.get("answers").?.object.get("q0").?.object.get("scores").?.array.items;
    try std.testing.expectApproxEqAbs(@as(f32, 0.92), jsonFloat(sc[0]).?, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), jsonFloat(sc[1]).?, 1e-4);
}

test "parseSpotlightRequest rejects more than MAX_SPOTLIGHT_ITEMS even under 262K max_seq_len" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 32_768), MAX_SPOTLIGHT_ITEMS);
    var body = std.ArrayList(u8).empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"items\":[");
    for (0..MAX_SPOTLIGHT_ITEMS + 1) |i| {
        if (i > 0) try body.append(a, ',');
        try body.appendSlice(a, "\"x\"");
    }
    try body.appendSlice(a, "],\"questions\":{\"q\":{\"probe\":\"x\"}}}");
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        parseSpotlightRequestWithMaxItems(a, body.items, "qwen4", @min(@as(usize, 262_144), MAX_SPOTLIGHT_ITEMS)),
    );
}
