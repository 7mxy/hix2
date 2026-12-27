const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");

pub const MergeInfo = struct {
    rank: u32,
    merged_id: u32,
};

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool,
    lstrip: bool = false,
    rstrip: bool = false,
};

pub const TokenSpan = struct {
    id: u32,
    start: u32,
    end: u32,
};

pub const BpeTokenizer = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMap(u32),
    id_to_token: [][]const u8,
    id_to_bytes: [][]const u8,
    id_is_special: []bool,
    merges: std.AutoHashMap(u64, MergeInfo),
    added_buckets: [256]std.ArrayList(AddedToken),
    byte_to_id: [256]?u32,
    bos_id: ?u32,
    eos_id: ?u32,
    eos_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_count: u8 = 0,
    cls_id: ?u32 = null,
    sep_id: ?u32 = null,
    pad_id: ?u32 = null,
    mask_id: ?u32 = null,
    unk_id: ?u32 = null,
    image_token_id: ?u32 = null,
    single_digit_numbers: bool = false,
    is_tekken: bool = false,
    tekken_num_special: u32 = 0,
    max_non_ws_tok_bytes: u32 = 1,
    max_ws_tok_bytes: u32 = 1,
    is_metaspace: bool = false,
    metaspace_prepend_always: bool = false,
    byte_fallback: bool = false,
    has_lstrip_added: bool = false,
    metaspace_sep_id: ?u32 = null,

    // Precomputed ByteLevel bijection
    byte_to_utf8: [256][4]u8,
    byte_to_utf8_len: [256]u8,
    cp_to_byte: [324]i16,

    pub fn addEosId(self: *BpeTokenizer, id: u32) void {
        if (self.eos_id == null) self.eos_id = id;
        for (self.eos_ids[0..self.eos_count]) |ex| {
            if (ex == id) return;
        }
        if (self.eos_count < self.eos_ids.len) {
            self.eos_ids[self.eos_count] = id;
            self.eos_count += 1;
        }
    }

    pub fn eosSlice(self: *const BpeTokenizer) []const u32 {
        return self.eos_ids[0..self.eos_count];
    }

    pub fn isEos(self: *const BpeTokenizer, id: u32) bool {
        for (self.eos_ids[0..self.eos_count]) |eid| {
            if (eid == id) return true;
        }
        if (self.eos_id) |eid| return id == eid;
        return false;
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, path: []const u8) !BpeTokenizer {
        const data = if (comptime builtin.os.tag == .linux)
            try util.common.readFileMalloc(allocator, path, 128 * 1024 * 1024)
        else blk: {
            var threaded = std.Io.Threaded.init(allocator, .{});
            defer threaded.deinit();
            break :blk try std.Io.Dir.cwd().readFileAlloc(threaded.io(), path, allocator, .limited(128 * 1024 * 1024));
        };
        defer allocator.free(data);
        return loadFromSlice(allocator, data);
    }

    pub fn loadFromSlice(allocator: std.mem.Allocator, json_bytes: []const u8) !BpeTokenizer {
        var self = BpeTokenizer{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .vocab = undefined,
            .id_to_token = &.{},
            .id_to_bytes = &.{},
            .id_is_special = &.{},
            .merges = std.AutoHashMap(u64, MergeInfo).init(allocator),
            .added_buckets = @splat(std.ArrayList(AddedToken).empty),
            .byte_to_id = @splat(null),
            .bos_id = null,
            .eos_id = null,
            .image_token_id = null,
            .byte_to_utf8 = undefined,
            .byte_to_utf8_len = undefined,
            .cp_to_byte = @splat(-1),
        };
        errdefer self.deinit();

        self.initByteLevelTables();
        const aa = self.arena.allocator();
        self.vocab = std.StringHashMap(u32).init(allocator);

        var parse_arena = std.heap.ArenaAllocator.init(allocator);
        defer parse_arena.deinit();

        const parsed = try std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), json_bytes, .{});
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };

        if (root.get("model") == null and root.get("vocab") != null) {
            try self.loadTekkenRoot(root, allocator);
            return self;
        }

        const model_val = root.get("model") orelse return error.InvalidTokenizerJson;
        const model_obj = switch (model_val) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };
        const vocab_val = model_obj.get("vocab") orelse return error.InvalidTokenizerJson;
        const vocab_obj = switch (vocab_val) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };

        var max_id: u32 = 0;
        var vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const id_i = switch (entry.value_ptr.*) {
                .integer => |v| v,
                else => return error.InvalidTokenizerJson,
            };
            if (id_i < 0) return error.InvalidTokenizerJson;
            const id_u: u32 = @intCast(id_i);
            if (id_u > max_id) max_id = id_u;
        }

        if (root.get("added_tokens")) |at_val| {
            const at_arr = switch (at_val) {
                .array => |a| a,
                else => return error.InvalidTokenizerJson,
            };
            for (at_arr.items) |item| {
                const obj = switch (item) {
                    .object => |o| o,
                    else => continue,
                };
                const id_v = obj.get("id") orelse continue;
                const id_i = switch (id_v) {
                    .integer => |v| v,
                    else => continue,
                };
                if (id_i >= 0 and @as(u32, @intCast(id_i)) > max_id) {
                    max_id = @intCast(id_i);
                }
            }
        }

        const total_ids: usize = @as(usize, max_id) + 1;
        self.id_to_token = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_token, "");
        self.id_is_special = try aa.alloc(bool, total_ids);
        @memset(self.id_is_special, false);

        try self.vocab.ensureTotalCapacity(@intCast(vocab_obj.count() + 1024));
        vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const id_u: u32 = @intCast(entry.value_ptr.*.integer);
            const tok_dup = try aa.dupe(u8, entry.key_ptr.*);
            try self.vocab.put(tok_dup, id_u);
            self.id_to_token[id_u] = tok_dup;
        }

        // Parse added_tokens (into vocab + first-byte buckets sorted longest-first).
        if (root.get("added_tokens")) |at_val| {
            const at_arr = switch (at_val) {
                .array => |a| a,
                else => return error.InvalidTokenizerJson,
            };
            for (at_arr.items) |item| {
                const obj = switch (item) {
                    .object => |o| o,
                    else => continue,
                };
                const id_i = (obj.get("id") orelse continue).integer;
                const content = (obj.get("content") orelse continue).string;
                const special = if (obj.get("special")) |sv| (if (sv == .bool) sv.bool else false) else false;
                const lstrip = if (obj.get("lstrip")) |lv| (if (lv == .bool) lv.bool else false) else false;
                const rstrip = if (obj.get("rstrip")) |rv| (if (rv == .bool) rv.bool else false) else false;
                if (id_i < 0 or content.len == 0) continue;
                const id_u: u32 = @intCast(id_i);
                const c_dup = try aa.dupe(u8, content);
                if (!self.vocab.contains(c_dup)) {
                    try self.vocab.put(c_dup, id_u);
                }
                if (id_u < total_ids) {
                    self.id_to_token[id_u] = c_dup;
                    self.id_is_special[id_u] = special;
                }
                if (lstrip) self.has_lstrip_added = true;
                try self.added_buckets[c_dup[0]].append(self.allocator, .{
                    .id = id_u,
                    .content = c_dup,
                    .special = special,
                    .lstrip = lstrip,
                    .rstrip = rstrip,
                });
                if (std.mem.eql(u8, c_dup, "<｜hy_start:opensource｜>") or
                    std.mem.eql(u8, c_dup, "<|begin_of_text|>") or
                    std.mem.eql(u8, c_dup, "<s>") or
                    std.mem.eql(u8, c_dup, "<bos>"))
                {
                    if (self.bos_id == null) self.bos_id = id_u;
                }
                if (std.mem.eql(u8, c_dup, "<｜hy_pad:opensource｜>") or
                    std.mem.eql(u8, c_dup, "<|end_of_text|>") or
                    std.mem.eql(u8, c_dup, "<|endoftext|>") or
                    std.mem.eql(u8, c_dup, "<|im_end|>") or
                    std.mem.eql(u8, c_dup, "</s>") or
                    std.mem.eql(u8, c_dup, "<eos>"))
                {
                    self.addEosId(id_u);
                }
                if (std.mem.eql(u8, c_dup, "<pad>") or std.mem.eql(u8, c_dup, "[PAD]")) {
                    if (self.pad_id == null) self.pad_id = id_u;
                }
                if (std.mem.eql(u8, c_dup, "<mask>") or std.mem.eql(u8, c_dup, "[MASK]")) {
                    if (self.mask_id == null) self.mask_id = id_u;
                }
                if (std.mem.eql(u8, c_dup, "<unk>") or std.mem.eql(u8, c_dup, "[UNK]")) {
                    if (self.unk_id == null) self.unk_id = id_u;
                }
                if (std.mem.eql(u8, c_dup, "[CLS]") or std.mem.eql(u8, c_dup, "<cls>")) {
                    if (self.cls_id == null) self.cls_id = id_u;
                }
                if (std.mem.eql(u8, c_dup, "[SEP]") or std.mem.eql(u8, c_dup, "<sep>")) {
                    if (self.sep_id == null) self.sep_id = id_u;
                }
                if (std.mem.eql(u8, c_dup, "<|content_image|>") or
                    std.mem.eql(u8, c_dup, "<image>") or
                    std.mem.eql(u8, c_dup, "<|image_pad|>"))
                {
                    if (self.image_token_id == null) self.image_token_id = id_u;
                }
            }
            for (&self.added_buckets) |*b| {
                if (b.items.len > 1) {
                    std.mem.sort(AddedToken, b.items, {}, struct {
                        fn lessThan(_: void, x: AddedToken, y: AddedToken) bool {
                            return x.content.len > y.content.len;
                        }
                    }.lessThan);
                }
            }
        }

        // Parse pre_tokenizer & model hints (Metaspace / byte_fallback / single-digit regex)
        if (model_obj.get("byte_fallback")) |bf_val| {
            if (bf_val == .bool) self.byte_fallback = bf_val.bool;
        }
        if (model_obj.get("unk_token")) |ut_val| {
            if (ut_val == .string and self.unk_id == null) {
                self.unk_id = self.vocab.get(ut_val.string);
            }
        }
        if (root.get("pre_tokenizer")) |pt_val| {
            self.single_digit_numbers = hasSingleDigitRegex(pt_val);
            const ms_info = detectMetaspacePretokenizer(pt_val);
            if (ms_info.is_metaspace) {
                self.is_metaspace = true;
                self.metaspace_prepend_always = ms_info.prepend_always;
                self.metaspace_sep_id = self.vocab.get("\xE2\x96\x81");
            }
        }

        // Precompute single-byte ByteLevel -> vocab ID map
        for (0..256) |b| {
            const sym = self.byte_to_utf8[b][0..self.byte_to_utf8_len[b]];
            self.byte_to_id[b] = self.vocab.get(sym);
        }

        // Precompute decoded byte slice per token ID (stored in arena)
        self.id_to_bytes = try aa.alloc([]const u8, total_ids);
        {
            var dec_scratch = std.ArrayList(u8).empty;
            defer dec_scratch.deinit(allocator);
            for (0..total_ids) |tid| {
                const tok = self.id_to_token[tid];
                if (tok.len == 0 or self.id_is_special[tid]) {
                    self.id_to_bytes[tid] = tok;
                    continue;
                }
                if (self.is_metaspace) {
                    if (self.byte_fallback) {
                        if (parseByteFallbackToken(tok)) |fb_byte| {
                            const b_slice = try aa.alloc(u8, 1);
                            b_slice[0] = fb_byte;
                            self.id_to_bytes[tid] = b_slice;
                            continue;
                        }
                    }
                    if (std.mem.indexOf(u8, tok, "\xE2\x96\x81") == null) {
                        self.id_to_bytes[tid] = tok;
                    } else {
                        dec_scratch.clearRetainingCapacity();
                        var ti: usize = 0;
                        while (ti < tok.len) {
                            if (ti + 3 <= tok.len and std.mem.eql(u8, tok[ti..][0..3], "\xE2\x96\x81")) {
                                try dec_scratch.append(allocator, ' ');
                                ti += 3;
                            } else {
                                try dec_scratch.append(allocator, tok[ti]);
                                ti += 1;
                            }
                        }
                        self.id_to_bytes[tid] = try aa.dupe(u8, dec_scratch.items);
                    }
                    continue;
                }
                dec_scratch.clearRetainingCapacity();
                var ti: usize = 0;
                var identical = true;
                while (ti < tok.len) {
                    const cl = utf8SeqLen(tok[ti..]);
                    const cp = decodeUtf8Safe(tok[ti..][0..cl]);
                    if (cp < self.cp_to_byte.len and self.cp_to_byte[cp] >= 0) {
                        const b: u8 = @intCast(self.cp_to_byte[cp]);
                        if (cl != 1 or b != tok[ti]) identical = false;
                        try dec_scratch.append(allocator, b);
                    } else {
                        try dec_scratch.appendSlice(allocator, tok[ti..][0..cl]);
                    }
                    ti += cl;
                }
                self.id_to_bytes[tid] = if (identical) tok else try aa.dupe(u8, dec_scratch.items);
            }
        }

        // Parse merges (supports both `"A B"` string and `["A", "B"]` 2-elem array)
        if (model_obj.get("merges")) |m_val| {
            const m_arr = switch (m_val) {
                .array => |a| a,
                else => return error.InvalidTokenizerJson,
            };
            try self.merges.ensureTotalCapacity(@intCast(m_arr.items.len));
            var concat_buf = std.ArrayList(u8).empty;
            defer concat_buf.deinit(allocator);

            for (m_arr.items, 0..) |m_item, rank_idx| {
                var part_a: []const u8 = "";
                var part_b: []const u8 = "";
                switch (m_item) {
                    .string => |s| {
                        const sp = std.mem.indexOfScalar(u8, s, ' ') orelse continue;
                        part_a = s[0..sp];
                        part_b = s[sp + 1 ..];
                    },
                    .array => |a| {
                        if (a.items.len != 2) continue;
                        part_a = switch (a.items[0]) {
                            .string => |s| s,
                            else => continue,
                        };
                        part_b = switch (a.items[1]) {
                            .string => |s| s,
                            else => continue,
                        };
                    },
                    else => continue,
                }
                const id_a = self.vocab.get(part_a) orelse continue;
                const id_b = self.vocab.get(part_b) orelse continue;
                concat_buf.clearRetainingCapacity();
                try concat_buf.appendSlice(allocator, part_a);
                try concat_buf.appendSlice(allocator, part_b);
                const merged_id = self.vocab.get(concat_buf.items) orelse continue;
                const key = packPair(id_a, id_b);
                if (!self.merges.contains(key)) {
                    try self.merges.put(key, .{ .rank = @intCast(rank_idx), .merged_id = merged_id });
                }
            }
        }

        self.computeMaxTokenBytes();
        return self;
    }

    fn loadTekkenRoot(self: *BpeTokenizer, root: std.json.ObjectMap, allocator: std.mem.Allocator) !void {
        self.is_tekken = true;
        const aa = self.arena.allocator();

        var num_special: u32 = 1000;
        var num_vocab_cfg: u32 = 0;
        if (root.get("config")) |cv| {
            if (cv == .object) {
                if (cv.object.get("default_num_special_tokens")) |nv| {
                    if (nv == .integer and nv.integer >= 0) num_special = @intCast(nv.integer);
                }
                if (cv.object.get("num_vocab_tokens")) |nv| {
                    if (nv == .integer and nv.integer > 0) num_vocab_cfg = @intCast(nv.integer);
                }
                if (cv.object.get("pattern")) |pv| {
                    if (pv == .string and std.mem.indexOf(u8, pv.string, "\\p{N}|") != null and std.mem.indexOf(u8, pv.string, "\\p{N}{") == null) {
                        self.single_digit_numbers = true;
                    }
                }
            }
        }
        self.tekken_num_special = num_special;

        const vocab_val = root.get("vocab") orelse return error.InvalidTokenizerJson;
        const vocab_arr = switch (vocab_val) {
            .array => |a| a,
            else => return error.InvalidTokenizerJson,
        };

        var max_id: u32 = if (num_vocab_cfg > 0) num_vocab_cfg - 1 else 0;
        for (vocab_arr.items) |item| {
            const obj = switch (item) {
                .object => |o| o,
                else => return error.InvalidTokenizerJson,
            };
            const r_val = obj.get("rank") orelse return error.InvalidTokenizerJson;
            const r_i = switch (r_val) {
                .integer => |v| v,
                else => return error.InvalidTokenizerJson,
            };
            if (r_i < 0) return error.InvalidTokenizerJson;
            const id_u: u32 = @as(u32, @intCast(r_i)) + num_special;
            if (id_u > max_id) max_id = id_u;
        }
        if (root.get("special_tokens")) |st_val| {
            if (st_val == .array) {
                for (st_val.array.items) |item| {
                    const obj = switch (item) {
                        .object => |o| o,
                        else => continue,
                    };
                    const r_val = obj.get("rank") orelse continue;
                    const r_i = switch (r_val) {
                        .integer => |v| v,
                        else => continue,
                    };
                    if (r_i >= 0 and @as(u32, @intCast(r_i)) > max_id) max_id = @intCast(r_i);
                }
            }
        }

        const total_ids: usize = @as(usize, max_id) + 1;
        self.id_to_token = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_token, "");
        self.id_to_bytes = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_bytes, "");
        self.id_is_special = try aa.alloc(bool, total_ids);
        @memset(self.id_is_special, false);

        try self.vocab.ensureTotalCapacity(@intCast(vocab_arr.items.len + 1024));
        const decoder = std.base64.standard.Decoder;
        for (vocab_arr.items) |item| {
            const obj = item.object;
            const rank_u: u32 = @intCast(obj.get("rank").?.integer);
            const id_u: u32 = rank_u + num_special;
            const b64_val = obj.get("token_bytes") orelse return error.InvalidTokenizerJson;
            const b64 = switch (b64_val) {
                .string => |s| s,
                else => return error.InvalidTokenizerJson,
            };
            const max_dec_len = decoder.calcSizeForSlice(b64) catch return error.InvalidTokenizerJson;
            const raw_buf = try aa.alloc(u8, max_dec_len);
            decoder.decode(raw_buf, b64) catch return error.InvalidTokenizerJson;
            self.id_to_token[id_u] = raw_buf;
            self.id_to_bytes[id_u] = raw_buf;
            if (!self.vocab.contains(raw_buf)) {
                try self.vocab.put(raw_buf, id_u);
            }
            if (raw_buf.len == 1 and self.byte_to_id[raw_buf[0]] == null) {
                self.byte_to_id[raw_buf[0]] = id_u;
            }
        }

        if (root.get("special_tokens")) |st_val| {
            if (st_val == .array) {
                for (st_val.array.items) |item| {
                    const obj = switch (item) {
                        .object => |o| o,
                        else => continue,
                    };
                    const r_v = obj.get("rank") orelse continue;
                    const s_v = obj.get("token_str") orelse continue;
                    if (r_v != .integer or r_v.integer < 0 or s_v != .string or s_v.string.len == 0) continue;
                    const id_u: u32 = @intCast(r_v.integer);
                    const is_ctrl = if (obj.get("is_control")) |cv| (if (cv == .bool) cv.bool else false) else false;
                    const s_dup = try aa.dupe(u8, s_v.string);
                    if (id_u < total_ids) {
                        self.id_to_token[id_u] = s_dup;
                        self.id_to_bytes[id_u] = s_dup;
                        self.id_is_special[id_u] = is_ctrl;
                    }
                    if (!std.mem.startsWith(u8, s_dup, "<SPECIAL_")) {
                        if (!self.vocab.contains(s_dup)) {
                            try self.vocab.put(s_dup, id_u);
                        }
                        try self.added_buckets[s_dup[0]].append(allocator, .{
                            .id = id_u,
                            .content = s_dup,
                            .special = is_ctrl,
                        });
                    }
                    if (std.mem.eql(u8, s_dup, "<s>")) {
                        if (self.bos_id == null) self.bos_id = id_u;
                    } else if (std.mem.eql(u8, s_dup, "</s>")) {
                        self.addEosId(id_u);
                    } else if (std.mem.eql(u8, s_dup, "[IMG]")) {
                        if (self.image_token_id == null) self.image_token_id = id_u;
                    }
                }
                for (&self.added_buckets) |*b| {
                    if (b.items.len > 1) {
                        std.mem.sort(AddedToken, b.items, {}, struct {
                            fn lessThan(_: void, x: AddedToken, y: AddedToken) bool {
                                return x.content.len > y.content.len;
                            }
                        }.lessThan);
                    }
                }
            }
        }
        self.computeMaxTokenBytes();
    }

    fn computeMaxTokenBytes(self: *BpeTokenizer) void {
        var max_non_ws: u32 = 1;
        var max_ws: u32 = 1;
        for (self.id_to_bytes, 0..) |b, tid| {
            if (tid < self.id_is_special.len and self.id_is_special[tid]) continue;
            if (b.len == 0) continue;
            var all_ws = true;
            for (b) |ch| {
                if (ch != ' ' and ch != '\t' and ch != '\r' and ch != '\n') {
                    all_ws = false;
                    break;
                }
            }
            const len_u32: u32 = @intCast(@min(b.len, std.math.maxInt(u32)));
            if (all_ws) {
                if (len_u32 > max_ws) max_ws = len_u32;
            } else {
                if (len_u32 > max_non_ws) max_non_ws = len_u32;
            }
        }
        self.max_non_ws_tok_bytes = max_non_ws;
        self.max_ws_tok_bytes = max_ws;
    }

    const MAX_BOUNDED_CHUNK_BYTES: usize = 64 * 1024;

    fn checkChunkBudget(self: *const BpeTokenizer, chunk: []const u8, out_spans: ?*const SpanSink) !void {
        const os = out_spans orelse return;
        const cap = os.max_tokens orelse return;
        // Hard-cap single pretokenized chunk scratch (7x u32 = 28 B/byte -> <= 1.75 MiB)
        // regardless of max_token_bytes so adversarial multi-MiB word runs fail before alloc.
        if (chunk.len > MAX_BOUNDED_CHUNK_BYTES) return error.SequenceTooLong;
        const rem = cap -| os.list.items.len;
        var all_ws = true;
        for (chunk) |ch| {
            if (ch != ' ' and ch != '\t' and ch != '\r' and ch != '\n') {
                all_ws = false;
                break;
            }
        }
        const per_tok: usize = @max(@as(usize, if (all_ws) self.max_ws_tok_bytes else self.max_non_ws_tok_bytes), 1);
        const max_bytes = std.math.mul(usize, rem, per_tok) catch std.math.maxInt(usize);
        if (chunk.len > max_bytes) return error.SequenceTooLong;
    }

    pub fn deinit(self: *BpeTokenizer) void {
        self.merges.deinit();
        for (&self.added_buckets) |*b| b.deinit(self.allocator);
        self.vocab.deinit();
        self.arena.deinit();
    }

    fn initByteLevelTables(self: *BpeTokenizer) void {
        @memset(&self.cp_to_byte, -1);
        var next_extra: u21 = 256;
        for (0..256) |b| {
            const direct = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF);
            const cp: u21 = if (direct) @intCast(b) else blk: {
                const v = next_extra;
                next_extra += 1;
                break :blk v;
            };
            const enc_len = std.unicode.utf8Encode(cp, &self.byte_to_utf8[b]) catch 1;
            self.byte_to_utf8_len[b] = @intCast(enc_len);
            if (cp < self.cp_to_byte.len) {
                self.cp_to_byte[@intCast(cp)] = @intCast(b);
            }
        }
    }

    inline fn packPair(a: u32, b: u32) u64 {
        return (@as(u64, a) << 32) | @as(u64, b);
    }

    fn matchAddedAt(self: *const BpeTokenizer, text: []const u8, pos: usize) ?AddedToken {
        const list = self.added_buckets[text[pos]].items;
        for (list) |tok| {
            if (pos + tok.content.len <= text.len and std.mem.eql(u8, text[pos..][0..tok.content.len], tok.content)) {
                return tok;
            }
        }
        return null;
    }

    const SpanSink = struct {
        list: std.ArrayList(TokenSpan) = .empty,
        max_tokens: ?usize = null,

        fn deinit(self: *SpanSink, allocator: std.mem.Allocator) void {
            self.list.deinit(allocator);
        }

        fn append(self: *SpanSink, allocator: std.mem.Allocator, span: TokenSpan) !void {
            if (self.max_tokens) |cap| {
                if (self.list.items.len >= cap) return error.SequenceTooLong;
            }
            try self.list.append(allocator, span);
        }
    };

    pub fn encode(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8, add_bos: bool) ![]u32 {
        var out = std.ArrayList(u32).empty;
        errdefer out.deinit(allocator);
        try self.encodeImpl(allocator, text, add_bos, &out, null);
        return try out.toOwnedSlice(allocator);
    }

    pub fn encodeWithSpans(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8, add_bos: bool) ![]TokenSpan {
        return self.encodeWithSpansBounded(allocator, text, add_bos, null);
    }

    pub fn encodeWithSpansBounded(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        add_bos: bool,
        max_tokens: ?usize,
    ) ![]TokenSpan {
        var out = SpanSink{ .max_tokens = max_tokens };
        errdefer out.deinit(allocator);
        try self.encodeImpl(allocator, text, add_bos, null, &out);
        return try out.list.toOwnedSlice(allocator);
    }

    fn encodeImpl(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        add_bos: bool,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        if (add_bos) {
            if (self.bos_id) |bid| try emitChunkTok(allocator, out, out_spans, bid, 0, 0);
        }

        var pos: usize = 0;
        var span_start: usize = 0;
        while (pos < text.len) {
            // Check lstrip added tokens (e.g. `<mask>`) at the start of a whitespace run so
            // preceding whitespace including `\n` is absorbed before non-lstrip tokens like `\n`.
            if (self.has_lstrip_added and std.ascii.isWhitespace(text[pos])) {
                var ws_end = pos + 1;
                while (ws_end < text.len and std.ascii.isWhitespace(text[ws_end])) : (ws_end += 1) {}
                if (ws_end < text.len) {
                    if (self.matchAddedAt(text, ws_end)) |ltok| {
                        if (ltok.lstrip) {
                            if (pos > span_start) {
                                try self.encodeNormalSpan(allocator, text[span_start..pos], span_start, out, out_spans);
                            }
                            var tok_end = ws_end + ltok.content.len;
                            if (ltok.rstrip) {
                                while (tok_end < text.len and std.ascii.isWhitespace(text[tok_end])) : (tok_end += 1) {}
                            }
                            try emitChunkTok(allocator, out, out_spans, ltok.id, pos, tok_end);
                            pos = tok_end;
                            span_start = pos;
                            continue;
                        }
                    }
                }
            }
            if (self.matchAddedAt(text, pos)) |tok| {
                var eff_pos = pos;
                if (tok.lstrip) {
                    while (eff_pos > span_start and std.ascii.isWhitespace(text[eff_pos - 1])) {
                        eff_pos -= 1;
                    }
                }
                if (eff_pos > span_start) {
                    try self.encodeNormalSpan(allocator, text[span_start..eff_pos], span_start, out, out_spans);
                }
                var tok_end = pos + tok.content.len;
                if (tok.rstrip) {
                    while (tok_end < text.len and std.ascii.isWhitespace(text[tok_end])) : (tok_end += 1) {}
                }
                try emitChunkTok(allocator, out, out_spans, tok.id, eff_pos, tok_end);
                pos = tok_end;
                span_start = pos;
            } else {
                pos += 1;
            }
        }
        if (text.len > span_start) {
            try self.encodeNormalSpan(allocator, text[span_start..], span_start, out, out_spans);
        }
    }

    fn encodeNormalSpan(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        span: []const u8,
        base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        if (self.is_tekken) {
            try self.pretokTekken(allocator, span, base_offset, out, out_spans);
            return;
        }
        if (self.is_metaspace) {
            try self.encodeMetaspaceSpan(allocator, span, base_offset, out, out_spans);
            return;
        }
        // Stage 1 + Stage 2: isolate \p{N}{1,3} (or \p{N} for Qwen4) and CJK/Kana runs (exact HF Sequence pretokenizer),
        // then apply Stage 3 ByteLevel regex splitting within remaining chunks.
        const max_digits: usize = if (self.single_digit_numbers) 1 else 3;
        var idx: usize = 0;
        var rem_start: usize = 0;
        while (idx < span.len) {
            const cp_len = std.unicode.utf8ByteSequenceLength(span[idx]) catch 1;
            const safe_len = @min(cp_len, span.len - idx);
            const cp = decodeUtf8Safe(span[idx..][0..safe_len]);
            if (isUnicodeNumber(cp)) {
                if (idx > rem_start) try self.pretokStage3(allocator, span[rem_start..idx], base_offset + rem_start, out, out_spans);
                var count: usize = 0;
                const num_start = idx;
                while (idx < span.len and count < max_digits) {
                    const cl = std.unicode.utf8ByteSequenceLength(span[idx]) catch 1;
                    const sl = @min(cl, span.len - idx);
                    const ncp = decodeUtf8Safe(span[idx..][0..sl]);
                    if (!isUnicodeNumber(ncp)) break;
                    idx += sl;
                    count += 1;
                }
                try self.bpeChunk(allocator, span[num_start..idx], base_offset + num_start, out, out_spans);
                rem_start = idx;
            } else if (isCjkOrKana(cp)) {
                if (idx > rem_start) try self.pretokStage3(allocator, span[rem_start..idx], base_offset + rem_start, out, out_spans);
                const cjk_start = idx;
                idx += safe_len;
                while (idx < span.len) {
                    const cl = std.unicode.utf8ByteSequenceLength(span[idx]) catch 1;
                    const sl = @min(cl, span.len - idx);
                    const ccp = decodeUtf8Safe(span[idx..][0..sl]);
                    if (!isCjkOrKana(ccp)) break;
                    idx += sl;
                }
                try self.bpeChunk(allocator, span[cjk_start..idx], base_offset + cjk_start, out, out_spans);
                rem_start = idx;
            } else {
                idx += safe_len;
            }
        }
        if (span.len > rem_start) {
            try self.pretokStage3(allocator, span[rem_start..], base_offset + rem_start, out, out_spans);
        }
    }

    fn metaspaceSepLen(span: []const u8, i: usize) usize {
        if (span[i] == ' ') return 1;
        if (i + 3 <= span.len and span[i] == 0xE2 and span[i + 1] == 0x96 and span[i + 2] == 0x81) return 3;
        return 0;
    }

    fn encodeMetaspaceSpan(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        span: []const u8,
        base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        if (span.len == 0) return;
        var i: usize = 0;
        var first = true;
        while (i < span.len) {
            const start = i;
            const sep_len = metaspaceSepLen(span, i);
            const synthetic_prepend = first and self.metaspace_prepend_always and sep_len == 0;
            first = false;
            if (sep_len > 0) i += sep_len;
            while (i < span.len and metaspaceSepLen(span, i) == 0) {
                i += utf8SeqLen(span[i..]);
            }
            try self.bpeChunkMetaspace(allocator, span[start..i], synthetic_prepend, base_offset + start, out, out_spans);
        }
    }

    fn bpeChunkMetaspace(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        synthetic_prepend: bool,
        chunk_base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        if (chunk.len == 0 and !synthetic_prepend) return;
        try self.checkChunkBudget(chunk, out_spans);
        const max_syms = chunk.len + @as(usize, @intFromBool(synthetic_prepend));
        const STACK_CAP: usize = 64;
        var stack_toks: [STACK_CAP]u32 = undefined;
        var stack_start: [STACK_CAP]u32 = undefined;
        var stack_end: [STACK_CAP]u32 = undefined;
        var stack_prev: [STACK_CAP]i32 = undefined;
        var stack_next: [STACK_CAP]i32 = undefined;
        var stack_rank: [STACK_CAP]u32 = undefined;
        var stack_merged: [STACK_CAP]u32 = undefined;

        const heap_toks: ?[]u32 = if (max_syms > STACK_CAP) try allocator.alloc(u32, max_syms) else null;
        defer if (heap_toks) |p| allocator.free(p);
        const heap_start: ?[]u32 = if (max_syms > STACK_CAP) try allocator.alloc(u32, max_syms) else null;
        defer if (heap_start) |p| allocator.free(p);
        const heap_end: ?[]u32 = if (max_syms > STACK_CAP) try allocator.alloc(u32, max_syms) else null;
        defer if (heap_end) |p| allocator.free(p);
        const heap_prev: ?[]i32 = if (max_syms > STACK_CAP) try allocator.alloc(i32, max_syms) else null;
        defer if (heap_prev) |p| allocator.free(p);
        const heap_next: ?[]i32 = if (max_syms > STACK_CAP) try allocator.alloc(i32, max_syms) else null;
        defer if (heap_next) |p| allocator.free(p);
        const heap_rank: ?[]u32 = if (max_syms > STACK_CAP) try allocator.alloc(u32, max_syms) else null;
        defer if (heap_rank) |p| allocator.free(p);
        const heap_merged: ?[]u32 = if (max_syms > STACK_CAP) try allocator.alloc(u32, max_syms) else null;
        defer if (heap_merged) |p| allocator.free(p);

        const toks = if (heap_toks) |p| p else stack_toks[0..max_syms];
        const t_start = if (heap_start) |p| p else stack_start[0..max_syms];
        const t_end = if (heap_end) |p| p else stack_end[0..max_syms];
        const prev = if (heap_prev) |p| p else stack_prev[0..max_syms];
        const next = if (heap_next) |p| p else stack_next[0..max_syms];
        const pair_rank = if (heap_rank) |p| p else stack_rank[0..max_syms];
        const pair_merged = if (heap_merged) |p| p else stack_merged[0..max_syms];

        var n: usize = 0;
        if (synthetic_prepend) {
            if (self.metaspace_sep_id) |sid| {
                toks[n] = sid;
                t_start[n] = 0;
                t_end[n] = 0;
                n += 1;
            }
        }
        var bi: usize = 0;
        while (bi < chunk.len) {
            if (chunk[bi] == ' ') {
                if (self.metaspace_sep_id) |sid| {
                    toks[n] = sid;
                    t_start[n] = @intCast(bi);
                    t_end[n] = @intCast(bi + 1);
                    n += 1;
                }
                bi += 1;
                continue;
            }
            const cl = utf8SeqLen(chunk[bi..]);
            const cp_slice = chunk[bi..][0..cl];
            if (self.vocab.get(cp_slice)) |vid| {
                toks[n] = vid;
                t_start[n] = @intCast(bi);
                t_end[n] = @intCast(bi + cl);
                n += 1;
            } else if (self.byte_fallback) {
                for (cp_slice, 0..) |b, k| {
                    var hex_buf: [8]u8 = undefined;
                    const hex_tok = std.fmt.bufPrint(&hex_buf, "<0x{X:0>2}>", .{b}) catch continue;
                    const fid = self.vocab.get(hex_tok) orelse self.unk_id orelse continue;
                    toks[n] = fid;
                    t_start[n] = @intCast(bi + k);
                    t_end[n] = @intCast(bi + k + 1);
                    n += 1;
                }
            } else if (self.unk_id) |uid| {
                toks[n] = uid;
                t_start[n] = @intCast(bi);
                t_end[n] = @intCast(bi + cl);
                n += 1;
            }
            bi += cl;
        }
        try self.runBpeMerges(allocator, toks[0..n], t_start[0..n], t_end[0..n], prev[0..n], next[0..n], pair_rank[0..n], pair_merged[0..n], chunk_base_offset, out, out_spans);
    }

    /// Stage 3 regex approximation matching:
    /// `[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    fn pretokStage3(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            const c0 = text[i];

            // Branch 1: ASCII punctuation followed by [A-Za-z]+ (e.g. 't, 'm, 'll, .b)
            if (isAsciiPunctForWord(c0) and i + 1 < text.len and isAsciiAlpha(text[i + 1])) {
                i += 1;
                while (i < text.len and isAsciiAlpha(text[i])) i += 1;
                try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }

            const cp0_len = utf8SeqLen(text[i..]);
            const cp0 = decodeUtf8Safe(text[i..][0..cp0_len]);

            // Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            if (isLetterOrMark(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (!isLetterOrMark(cp)) break;
                    i += l;
                }
                try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
            if (c0 != '\r' and c0 != '\n' and !isUnicodePunctOrSym(cp0)) {
                if (i + cp0_len < text.len) {
                    const l1 = utf8SeqLen(text[i + cp0_len ..]);
                    const cp1 = decodeUtf8Safe(text[i + cp0_len ..][0..l1]);
                    if (isLetterOrMark(cp1)) {
                        i += cp0_len + l1;
                        while (i < text.len) {
                            const l = utf8SeqLen(text[i..]);
                            const cp = decodeUtf8Safe(text[i..][0..l]);
                            if (!isLetterOrMark(cp)) break;
                            i += l;
                        }
                        try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                        continue;
                    }
                }
            }

            // Branch 3: " ?[\p{P}\p{S}]+[\r\n]*"
            if (isUnicodePunctOrSym(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (!isUnicodePunctOrSym(cp)) break;
                    i += l;
                }
                while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
            if (c0 == ' ' and i + 1 < text.len) {
                const l1 = utf8SeqLen(text[i + 1 ..]);
                const cp1 = decodeUtf8Safe(text[i + 1 ..][0..l1]);
                if (isUnicodePunctOrSym(cp1)) {
                    i += 1 + l1;
                    while (i < text.len) {
                        const l = utf8SeqLen(text[i..]);
                        const cp = decodeUtf8Safe(text[i..][0..l]);
                        if (!isUnicodePunctOrSym(cp)) break;
                        i += l;
                    }
                    while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                    try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
            }

            // Branch 4/5/6: whitespace & newlines:
            // Newline sequence [\r\n]+ or horizontal whitespace run before non-whitespace / newline.
            if (c0 == '\r' or c0 == '\n') {
                while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }

            if (isWhitespace(cp0)) {
                var j = i + cp0_len;
                while (j < text.len) {
                    const l = utf8SeqLen(text[j..]);
                    const cp = decodeUtf8Safe(text[j..][0..l]);
                    if (cp == '\r' or cp == '\n' or !isWhitespace(cp)) break;
                    j += l;
                }
                if (j < text.len and (text[j] == '\r' or text[j] == '\n')) {
                    // Check if followed directly by more non-whitespace vs multi-space + newline:
                    // If only 1..N horizontal spaces before newline, keep trailing newline separate
                    // unless single space or end-of-line; emit spaces then newline.
                    i = j;
                    try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
                if (j < text.len and j - start > cp0_len) {
                    // `\s+(?!\S)` leaves the final single whitespace attached to the following token!
                    const prev = prevUtf8Start(text, j);
                    i = prev;
                    try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
                i = j;
                try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }

            // Fallback single codepoint
            i += cp0_len;
            try self.bpeChunk(allocator, text[start..i], base_offset + start, out, out_spans);
        }
    }

    fn consumeTekkenWordRun(text: []const u8, start_pos: usize) usize {
        var i = start_pos;
        // Consume leading [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* (approximated as uppercase/non-lower letters).
        while (i < text.len) {
            const l = utf8SeqLen(text[i..]);
            const cp = decodeUtf8Safe(text[i..][0..l]);
            if (!isLetterOrMark(cp) or isUnicodeLowerLetter(cp)) break;
            i += l;
        }
        // Consume following [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ / [\p{Ll}...]*.
        while (i < text.len) {
            const l = utf8SeqLen(text[i..]);
            const cp = decodeUtf8Safe(text[i..][0..l]);
            if (!isLetterOrMark(cp) or isUnicodeUpperLetter(cp)) break;
            i += l;
        }
        return i;
    }

    /// Tekken v15 regex pretokenizer:
    /// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    fn pretokTekken(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            const c0 = text[i];
            const cp0_len = utf8SeqLen(text[i..]);
            const cp0 = decodeUtf8Safe(text[i..][0..cp0_len]);

            // Branches 1 & 2: optional non-[\r\n\p{L}\p{N}] followed by word letter run.
            if (isLetterOrMark(cp0)) {
                i = consumeTekkenWordRun(text, i);
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
            if (c0 != '\r' and c0 != '\n' and !isUnicodeNumber(cp0) and i + cp0_len < text.len) {
                const l1 = utf8SeqLen(text[i + cp0_len ..]);
                const cp1 = decodeUtf8Safe(text[i + cp0_len ..][0..l1]);
                if (isLetterOrMark(cp1)) {
                    i = consumeTekkenWordRun(text, i + cp0_len);
                    try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
            }

            // Branches 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
            if (isUnicodeNumber(cp0)) {
                var dig_end = i;
                var dig_count: usize = 0;
                while (dig_end < text.len) {
                    const dl = utf8SeqLen(text[dig_end..]);
                    const dcp = decodeUtf8Safe(text[dig_end..][0..dl]);
                    if (!isUnicodeNumber(dcp)) break;
                    dig_end += dl;
                    dig_count += 1;
                }
                const rem = dig_count % 3;
                const take_cnt: usize = if (rem != 0) rem else @min(@as(usize, 3), dig_count);
                var k: usize = 0;
                while (k < take_cnt and i < dig_end) : (k += 1) {
                    i += utf8SeqLen(text[i..]);
                }
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }

            // Branch 5: " ?[^\s\p{L}\p{N}]+[\r\n/]*"
            if (!isWhitespace(cp0) and !isLetterOrMark(cp0) and !isUnicodeNumber(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (isWhitespace(cp) or isLetterOrMark(cp) or isUnicodeNumber(cp)) break;
                    i += l;
                }
                while (i < text.len and (text[i] == '\r' or text[i] == '\n' or text[i] == '/')) i += 1;
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
            if (c0 == ' ' and i + 1 < text.len) {
                const l1 = utf8SeqLen(text[i + 1 ..]);
                const cp1 = decodeUtf8Safe(text[i + 1 ..][0..l1]);
                if (!isWhitespace(cp1) and !isLetterOrMark(cp1) and !isUnicodeNumber(cp1)) {
                    i += 1 + l1;
                    while (i < text.len) {
                        const l = utf8SeqLen(text[i..]);
                        const cp = decodeUtf8Safe(text[i..][0..l]);
                        if (isWhitespace(cp) or isLetterOrMark(cp) or isUnicodeNumber(cp)) break;
                        i += l;
                    }
                    while (i < text.len and (text[i] == '\r' or text[i] == '\n' or text[i] == '/')) i += 1;
                    try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
            }

            // Branches 6, 7, 8: "\s*[\r\n]+|\s+(?!\S)|\s+"
            if (isWhitespace(cp0)) {
                var ws_end = i;
                var last_nl_end: ?usize = null;
                while (ws_end < text.len) {
                    const l = utf8SeqLen(text[ws_end..]);
                    const cp = decodeUtf8Safe(text[ws_end..][0..l]);
                    if (!isWhitespace(cp)) break;
                    ws_end += l;
                    if (cp == '\r' or cp == '\n') last_nl_end = ws_end;
                }
                if (last_nl_end) |nle| {
                    i = nle;
                } else if (ws_end < text.len and ws_end - start > cp0_len) {
                    i = prevUtf8Start(text, ws_end);
                } else {
                    i = ws_end;
                }
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }

            i += cp0_len;
            try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
        }
    }

    fn emitChunkTok(
        allocator: std.mem.Allocator,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
        id: u32,
        start: usize,
        end: usize,
    ) !void {
        if (out) |o| try o.append(allocator, id);
        if (out_spans) |os| try os.append(allocator, .{
            .id = id,
            .start = @intCast(start),
            .end = @intCast(end),
        });
    }

    fn bpeChunkTekken(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        chunk_base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        if (chunk.len == 0) return;
        if (chunk.len <= 128) {
            if (self.vocab.get(chunk)) |direct_id| {
                try emitChunkTok(allocator, out, out_spans, direct_id, chunk_base_offset, chunk_base_offset + chunk.len);
                return;
            }
        }
        if (chunk.len == 1) {
            if (self.byte_to_id[chunk[0]]) |bid| {
                try emitChunkTok(allocator, out, out_spans, bid, chunk_base_offset, chunk_base_offset + 1);
            }
            return;
        }
        try self.checkChunkBudget(chunk, out_spans);

        const STACK_CAP: usize = 64;
        var stack_toks: [STACK_CAP]u32 = undefined;
        var stack_start: [STACK_CAP]u32 = undefined;
        var stack_end: [STACK_CAP]u32 = undefined;
        var stack_prev: [STACK_CAP]i32 = undefined;
        var stack_next: [STACK_CAP]i32 = undefined;
        var stack_rank: [STACK_CAP]u32 = undefined;
        var stack_merged: [STACK_CAP]u32 = undefined;

        const heap_toks: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_toks) |p| allocator.free(p);
        const heap_start: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_start) |p| allocator.free(p);
        const heap_end: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_end) |p| allocator.free(p);
        const heap_prev: ?[]i32 = if (chunk.len > STACK_CAP) try allocator.alloc(i32, chunk.len) else null;
        defer if (heap_prev) |p| allocator.free(p);
        const heap_next: ?[]i32 = if (chunk.len > STACK_CAP) try allocator.alloc(i32, chunk.len) else null;
        defer if (heap_next) |p| allocator.free(p);
        const heap_rank: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_rank) |p| allocator.free(p);
        const heap_merged: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_merged) |p| allocator.free(p);

        const toks = if (heap_toks) |p| p else stack_toks[0..chunk.len];
        const t_start = if (heap_start) |p| p else stack_start[0..chunk.len];
        const t_end = if (heap_end) |p| p else stack_end[0..chunk.len];
        const prev = if (heap_prev) |p| p else stack_prev[0..chunk.len];
        const next = if (heap_next) |p| p else stack_next[0..chunk.len];
        const pair_rank = if (heap_rank) |p| p else stack_rank[0..chunk.len];
        const pair_merged = if (heap_merged) |p| p else stack_merged[0..chunk.len];

        const n = chunk.len;
        for (chunk, 0..) |b, idx| {
            toks[idx] = self.byte_to_id[b] orelse (@as(u32, b) + self.tekken_num_special);
            t_start[idx] = @intCast(idx);
            t_end[idx] = @intCast(idx + 1);
            prev[idx] = @as(i32, @intCast(idx)) - 1;
            next[idx] = if (idx + 1 < n) @as(i32, @intCast(idx + 1)) else -1;
        }
        for (0..n) |idx| {
            if (next[idx] >= 0) {
                const nx: usize = @intCast(next[idx]);
                if (self.vocab.get(chunk[t_start[idx]..t_end[nx]])) |mid| {
                    if (mid >= self.tekken_num_special) {
                        pair_rank[idx] = mid - self.tekken_num_special;
                        pair_merged[idx] = mid;
                        continue;
                    }
                }
            }
            pair_rank[idx] = std.math.maxInt(u32);
        }

        const head: i32 = 0;
        var live: usize = n;
        while (live >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var first_match: i32 = -1;
            var cur: i32 = head;
            while (cur >= 0) {
                const c: usize = @intCast(cur);
                if (pair_rank[c] < best_rank) {
                    best_rank = pair_rank[c];
                    first_match = cur;
                }
                cur = next[c];
            }
            if (best_rank == std.math.maxInt(u32) or first_match < 0) break;

            const fm: usize = @intCast(first_match);
            const best_a = toks[fm];
            const best_b = toks[@intCast(next[fm])];

            cur = first_match;
            while (cur >= 0) {
                const c: usize = @intCast(cur);
                const nx = next[c];
                if (nx >= 0 and toks[c] == best_a and toks[@intCast(nx)] == best_b) {
                    const nxu: usize = @intCast(nx);
                    const nnx = next[nxu];
                    toks[c] = pair_merged[c];
                    t_end[c] = t_end[nxu];
                    next[c] = nnx;
                    if (nnx >= 0) prev[@intCast(nnx)] = cur;
                    live -= 1;

                    pair_rank[c] = std.math.maxInt(u32);
                    if (nnx >= 0) {
                        const nnxu: usize = @intCast(nnx);
                        if (self.vocab.get(chunk[t_start[c]..t_end[nnxu]])) |mid| {
                            if (mid >= self.tekken_num_special) {
                                pair_rank[c] = mid - self.tekken_num_special;
                                pair_merged[c] = mid;
                            }
                        }
                    }

                    if (prev[c] >= 0) {
                        const pc: usize = @intCast(prev[c]);
                        pair_rank[pc] = std.math.maxInt(u32);
                        if (self.vocab.get(chunk[t_start[pc]..t_end[c]])) |mid| {
                            if (mid >= self.tekken_num_special) {
                                pair_rank[pc] = mid - self.tekken_num_special;
                                pair_merged[pc] = mid;
                            }
                        }
                    }
                    cur = nnx;
                } else {
                    cur = nx;
                }
            }
        }

        var emit_tk: i32 = head;
        while (emit_tk >= 0) {
            const c: usize = @intCast(emit_tk);
            try emitChunkTok(allocator, out, out_spans, toks[c], chunk_base_offset + t_start[c], chunk_base_offset + t_end[c]);
            emit_tk = next[c];
        }
    }

    fn runBpeMerges(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        toks: []u32,
        t_start: []u32,
        t_end: []u32,
        prev: []i32,
        next: []i32,
        pair_rank: []u32,
        pair_merged: []u32,
        chunk_base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        const n = toks.len;
        if (n == 0) return;
        if (n == 1) {
            try emitChunkTok(allocator, out, out_spans, toks[0], chunk_base_offset + t_start[0], chunk_base_offset + t_end[0]);
            return;
        }

        for (0..n) |i| {
            prev[i] = @as(i32, @intCast(i)) - 1;
            next[i] = if (i + 1 < n) @as(i32, @intCast(i + 1)) else -1;
            if (i + 1 < n) {
                if (self.merges.get(packPair(toks[i], toks[i + 1]))) |mi| {
                    pair_rank[i] = mi.rank;
                    pair_merged[i] = mi.merged_id;
                } else {
                    pair_rank[i] = std.math.maxInt(u32);
                }
            } else {
                pair_rank[i] = std.math.maxInt(u32);
            }
        }

        const head: i32 = 0;
        var live: usize = n;
        while (live >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var first_match: i32 = -1;
            var cur: i32 = head;
            while (cur >= 0) {
                const c: usize = @intCast(cur);
                const r = pair_rank[c];
                if (r < best_rank) {
                    best_rank = r;
                    first_match = cur;
                }
                cur = next[c];
            }
            if (best_rank == std.math.maxInt(u32) or first_match < 0) break;

            const fm: usize = @intCast(first_match);
            const best_a = toks[fm];
            const best_b = toks[@intCast(next[fm])];

            cur = first_match;
            while (cur >= 0) {
                const c: usize = @intCast(cur);
                const nx = next[c];
                if (nx >= 0 and toks[c] == best_a and toks[@intCast(nx)] == best_b) {
                    const nxu: usize = @intCast(nx);
                    const nnx = next[nxu];
                    toks[c] = pair_merged[c];
                    t_end[c] = t_end[nxu];
                    next[c] = nnx;
                    if (nnx >= 0) prev[@intCast(nnx)] = cur;
                    live -= 1;

                    if (nnx >= 0) {
                        if (self.merges.get(packPair(toks[c], toks[@intCast(nnx)]))) |mi| {
                            pair_rank[c] = mi.rank;
                            pair_merged[c] = mi.merged_id;
                        } else {
                            pair_rank[c] = std.math.maxInt(u32);
                        }
                    } else {
                        pair_rank[c] = std.math.maxInt(u32);
                    }

                    if (prev[c] >= 0) {
                        const pc: usize = @intCast(prev[c]);
                        if (self.merges.get(packPair(toks[pc], toks[c]))) |mi| {
                            pair_rank[pc] = mi.rank;
                            pair_merged[pc] = mi.merged_id;
                        } else {
                            pair_rank[pc] = std.math.maxInt(u32);
                        }
                    }

                    cur = nnx;
                } else {
                    cur = nx;
                }
            }
        }

        var emit: i32 = head;
        while (emit >= 0) {
            const c: usize = @intCast(emit);
            try emitChunkTok(allocator, out, out_spans, toks[c], chunk_base_offset + t_start[c], chunk_base_offset + t_end[c]);
            emit = next[c];
        }
    }

    fn bpeChunk(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        chunk_base_offset: usize,
        out: ?*std.ArrayList(u32),
        out_spans: ?*SpanSink,
    ) !void {
        if (chunk.len == 0) return;

        // Fast exact check when entire chunk has <= 64 bytes and matches a single vocab symbol
        if (chunk.len <= 32) {
            var sym_buf: [128]u8 = undefined;
            var sym_len: usize = 0;
            for (chunk) |b| {
                const l = self.byte_to_utf8_len[b];
                if (sym_len + l > sym_buf.len) {
                    sym_len = 0;
                    break;
                }
                @memcpy(sym_buf[sym_len..][0..l], self.byte_to_utf8[b][0..l]);
                sym_len += l;
            }
            if (sym_len > 0) {
                if (self.vocab.get(sym_buf[0..sym_len])) |direct_id| {
                    try emitChunkTok(allocator, out, out_spans, direct_id, chunk_base_offset, chunk_base_offset + chunk.len);
                    return;
                }
            }
        }
        try self.checkChunkBudget(chunk, out_spans);

        const STACK_CAP: usize = 64;
        var stack_toks: [STACK_CAP]u32 = undefined;
        var stack_start: [STACK_CAP]u32 = undefined;
        var stack_end: [STACK_CAP]u32 = undefined;
        var stack_prev: [STACK_CAP]i32 = undefined;
        var stack_next: [STACK_CAP]i32 = undefined;
        var stack_rank: [STACK_CAP]u32 = undefined;
        var stack_merged: [STACK_CAP]u32 = undefined;

        const heap_toks: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_toks) |ht| allocator.free(ht);
        const heap_start: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_start) |hs| allocator.free(hs);
        const heap_end: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_end) |he| allocator.free(he);
        const heap_prev: ?[]i32 = if (chunk.len > STACK_CAP) try allocator.alloc(i32, chunk.len) else null;
        defer if (heap_prev) |hp| allocator.free(hp);
        const heap_next: ?[]i32 = if (chunk.len > STACK_CAP) try allocator.alloc(i32, chunk.len) else null;
        defer if (heap_next) |hn| allocator.free(hn);
        const heap_rank: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_rank) |hr| allocator.free(hr);
        const heap_merged: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_merged) |hm| allocator.free(hm);

        const toks = if (heap_toks) |ht| ht else stack_toks[0..chunk.len];
        const t_start = if (heap_start) |hs| hs else stack_start[0..chunk.len];
        const t_end = if (heap_end) |he| he else stack_end[0..chunk.len];
        const prev = if (heap_prev) |hp| hp else stack_prev[0..chunk.len];
        const next = if (heap_next) |hn| hn else stack_next[0..chunk.len];
        const pair_rank = if (heap_rank) |hr| hr else stack_rank[0..chunk.len];
        const pair_merged = if (heap_merged) |hm| hm else stack_merged[0..chunk.len];

        var n: usize = 0;
        for (chunk, 0..) |b, bi| {
            if (self.byte_to_id[b]) |bid| {
                toks[n] = bid;
                t_start[n] = @intCast(bi);
                t_end[n] = @intCast(bi + 1);
                n += 1;
            } else {
                var hex_buf: [8]u8 = undefined;
                const hex_tok = std.fmt.bufPrint(&hex_buf, "<0x{X:0>2}>", .{b}) catch continue;
                if (self.vocab.get(hex_tok)) |hid| {
                    toks[n] = hid;
                    t_start[n] = @intCast(bi);
                    t_end[n] = @intCast(bi + 1);
                    n += 1;
                }
            }
        }
        try self.runBpeMerges(allocator, toks[0..n], t_start[0..n], t_end[0..n], prev[0..n], next[0..n], pair_rank[0..n], pair_merged[0..n], chunk_base_offset, out, out_spans);
    }

    pub fn decodedTokenBytes(self: *const BpeTokenizer, id: u32, skip_special: bool) []const u8 {
        if (id >= self.id_to_bytes.len) return "";
        if (skip_special and self.id_is_special[id]) return "";
        return self.id_to_bytes[id];
    }

    pub fn decode(self: *const BpeTokenizer, allocator: std.mem.Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        for (ids) |id| {
            try self.appendDecodedToken(allocator, id, skip_special, &out);
        }
        return try out.toOwnedSlice(allocator);
    }

    fn appendDecodedToken(self: *const BpeTokenizer, allocator: std.mem.Allocator, id: u32, skip_special: bool, out: *std.ArrayList(u8)) !void {
        const bytes = self.decodedTokenBytes(id, skip_special);
        if (bytes.len > 0) try out.appendSlice(allocator, bytes);
    }

    pub const StreamDecoder = struct {
        tok: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        skip_special: bool,
        pending: [8]u8 = undefined,
        pending_len: usize = 0,

        pub fn init(tok: *const BpeTokenizer, allocator: std.mem.Allocator, skip_special: bool) StreamDecoder {
            return .{ .tok = tok, .allocator = allocator, .skip_special = skip_special };
        }

        pub fn pushToken(self: *StreamDecoder, id: u32) ![]u8 {
            const tok_bytes = self.tok.decodedTokenBytes(id, self.skip_special);
            if (self.pending_len == 0) {
                const valid_end = validUtf8PrefixLen(tok_bytes);
                const rem = tok_bytes.len - valid_end;
                if (rem > 0 and rem <= self.pending.len) {
                    @memcpy(self.pending[0..rem], tok_bytes[valid_end..]);
                    self.pending_len = rem;
                    return try self.allocator.dupe(u8, tok_bytes[0..valid_end]);
                }
                return try self.allocator.dupe(u8, tok_bytes);
            }

            const total_len = self.pending_len + tok_bytes.len;
            var stack_buf: [64]u8 = undefined;
            const heap_buf: ?[]u8 = if (total_len > stack_buf.len) try self.allocator.alloc(u8, total_len) else null;
            defer if (heap_buf) |hb| self.allocator.free(hb);
            const combined = if (heap_buf) |hb| hb else stack_buf[0..total_len];
            @memcpy(combined[0..self.pending_len], self.pending[0..self.pending_len]);
            @memcpy(combined[self.pending_len..total_len], tok_bytes);
            self.pending_len = 0;

            const valid_end = validUtf8PrefixLen(combined);
            const rem = combined.len - valid_end;
            if (rem > 0 and rem <= self.pending.len) {
                @memcpy(self.pending[0..rem], combined[valid_end..]);
                self.pending_len = rem;
                return try self.allocator.dupe(u8, combined[0..valid_end]);
            }
            return try self.allocator.dupe(u8, combined);
        }

        pub fn flush(self: *StreamDecoder) ![]u8 {
            if (self.pending_len == 0) return try self.allocator.alloc(u8, 0);
            const out = try self.allocator.dupe(u8, self.pending[0..self.pending_len]);
            self.pending_len = 0;
            return out;
        }
    };
};

const MetaspacePretokInfo = struct {
    is_metaspace: bool = false,
    prepend_always: bool = false,
};

fn detectMetaspacePretokenizer(val: std.json.Value) MetaspacePretokInfo {
    switch (val) {
        .object => |obj| {
            if (obj.get("type")) |tv| {
                if (tv == .string and std.mem.eql(u8, tv.string, "Metaspace")) {
                    var prepend_always = true;
                    if (obj.get("prepend_scheme")) |ps| {
                        if (ps == .string and std.mem.eql(u8, ps.string, "never")) {
                            prepend_always = false;
                        }
                    }
                    return .{ .is_metaspace = true, .prepend_always = prepend_always };
                }
            }
            if (obj.get("pretokenizers")) |pts| {
                return detectMetaspacePretokenizer(pts);
            }
            return .{};
        },
        .array => |arr| {
            for (arr.items) |it| {
                const info = detectMetaspacePretokenizer(it);
                if (info.is_metaspace) return info;
            }
            return .{};
        },
        else => return .{},
    }
}

fn parseByteFallbackToken(tok: []const u8) ?u8 {
    if (tok.len != 6) return null;
    if (!std.mem.startsWith(u8, tok, "<0x") or tok[5] != '>') return null;
    return std.fmt.parseInt(u8, tok[3..5], 16) catch null;
}

fn hasSingleDigitRegex(val: std.json.Value) bool {
    switch (val) {
        .string => |s| {
            return std.mem.indexOf(u8, s, "\\p{N}|") != null and std.mem.indexOf(u8, s, "\\p{N}{") == null;
        },
        .array => |arr| {
            for (arr.items) |it| {
                if (hasSingleDigitRegex(it)) return true;
            }
            return false;
        },
        .object => |obj| {
            var it = obj.iterator();
            while (it.next()) |e| {
                if (hasSingleDigitRegex(e.value_ptr.*)) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn validUtf8PrefixLen(bytes: []const u8) usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const b0 = bytes[i];
        const expected: usize = if (b0 < 0x80) 1 else if ((b0 & 0xE0) == 0xC0) 2 else if ((b0 & 0xF0) == 0xE0) 3 else if ((b0 & 0xF8) == 0xF0) 4 else 1;
        if (i + expected > bytes.len) {
            return i;
        }
        i += expected;
    }
    return bytes.len;
}

fn utf8SeqLen(s: []const u8) usize {
    const l = std.unicode.utf8ByteSequenceLength(s[0]) catch return 1;
    return @min(l, s.len);
}

fn prevUtf8Start(s: []const u8, end: usize) usize {
    if (end == 0) return 0;
    var p = end - 1;
    while (p > 0 and (s[p] & 0xC0) == 0x80) p -= 1;
    return p;
}

fn decodeUtf8Safe(bytes: []const u8) u21 {
    return std.unicode.utf8Decode(bytes) catch @intCast(bytes[0]);
}

fn isAsciiAlpha(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
}

fn isAsciiPunctForWord(c: u8) bool {
    return switch (c) {
        '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~' => true,
        else => false,
    };
}

fn isUnicodeNumber(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

fn isCjkOrKana(cp: u21) bool {
    return (cp >= 0x4E00 and cp <= 0x9FA5) or (cp >= 0x3040 and cp <= 0x309F) or (cp >= 0x30A0 and cp <= 0x30FF);
}

fn isLetterOrMark(cp: u21) bool {
    if (cp < 0x80) return isAsciiAlpha(@intCast(cp));
    if (cp >= 0x00C0 and cp <= 0x024F) return cp != 0x00D7 and cp != 0x00F7;
    if (cp >= 0x0300 and cp <= 0x036F) return true; // Combining diacritics \p{M}
    if (cp >= 0x0370 and cp <= 0x1FFF) return true;
    if (cp >= 0x2C00 and cp <= 0xD7AF) return true;
    return false;
}

fn isUnicodeUpperLetter(cp: u21) bool {
    if (cp >= 'A' and cp <= 'Z') return true;
    if (cp >= 0x00C0 and cp <= 0x00DE and cp != 0x00D7) return true;
    if (cp >= 0x0391 and cp <= 0x03AB) return true; // Greek upper
    if (cp >= 0x0410 and cp <= 0x042F) return true; // Cyrillic upper
    return false;
}

fn isUnicodeLowerLetter(cp: u21) bool {
    if (cp >= 'a' and cp <= 'z') return true;
    if (cp >= 0x00DF and cp <= 0x00FF and cp != 0x00F7) return true;
    if (cp >= 0x03B1 and cp <= 0x03CB) return true; // Greek lower
    if (cp >= 0x0430 and cp <= 0x044F) return true; // Cyrillic lower
    return false;
}

fn isUnicodePunctOrSym(cp: u21) bool {
    if (cp < 0x80) return isAsciiPunctForWord(@intCast(cp));
    if (cp == 0x00D7 or cp == 0x00F7) return true; // Latin-1 multiplication and division signs
    if (cp >= 0x2000 and cp <= 0x2BFF) return true;
    if (cp >= 0x3000 and cp <= 0x303F) return true;
    if (cp >= 0xFE00 and cp <= 0xFE6F) return true;
    if (cp >= 0xFF00 and cp <= 0xFFEF) return true;
    if (cp >= 0x1F000) return true;
    return false;
}

fn isWhitespace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or cp == 0xA0;
}

pub fn runTokenizerSelfTest(allocator: std.mem.Allocator, tok_path: []const u8, out: anytype) !void {
    var tok = try BpeTokenizer.loadFromFile(allocator, tok_path);
    defer tok.deinit();

    const samples = [_][]const u8{
        "Hello, world!",
        "  123456 foo",
        "I'm don't we'll",
        "fn main() -> !void { const x = 42; }\n  ",
        "<｜hy_start:opensource｜>Hi there<｜hy_middle:opensource｜>",
        "a.b :func   \n\n  x",
    };

    for (samples) |s| {
        const ids = try tok.encode(allocator, s, false);
        defer allocator.free(ids);
        const dec = try tok.decode(allocator, ids, false);
        defer allocator.free(dec);
        if (!std.mem.eql(u8, dec, s)) {
            try out.print("FAIL tokenizer roundtrip for {s}: got {s}\n", .{ s, dec });
            return error.VerificationFailed;
        }
        try out.print("[TOK] n={d} ids[0..min(6)]=", .{ids.len});
        const show = @min(ids.len, 6);
        for (ids[0..show], 0..) |id, i| {
            if (i > 0) try out.print(",", .{});
            try out.print("{d}", .{id});
        }
        try out.print("\n", .{});
    }
    try out.print("[PASS] tokenizer ({s}): vocab={d} merges={d} roundtrip=exact\n", .{
        tok_path,
        tok.vocab.count(),
        tok.merges.count(),
    });
}

test "bytelevel BPE encode, decode, special tokens, and streaming UTF-8" {
    const allocator = std.testing.allocator;
    const sample_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 100, "content": "<|im_start|>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "a": 0, "b": 1, "c": 2, "d": 3, "h": 4, "i": 5, "Ġ": 6,
        \\      "hi": 7, "ab": 8, "Ġhi": 9, "ä": 10, "½": 11, "ł": 12
        \\    },
        \\    "merges": [
        \\      ["h", "i"],
        \\      "a b",
        \\      ["Ġ", "hi"]
        \\    ]
        \\  }
        \\}
    ;
    var tok = try BpeTokenizer.loadFromSlice(allocator, sample_json);
    defer tok.deinit();

    const ids = try tok.encode(allocator, "<|im_start|>hi ab", false);
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 100, 7, 6, 8 }, ids);

    const dec = try tok.decode(allocator, ids, false);
    defer allocator.free(dec);
    try std.testing.expectEqualStrings("<|im_start|>hi ab", dec);

    // StreamDecoder must buffer split 3-byte UTF-8 rune ("你" = E4 BD A0 -> mapped across tokens 10, 11, 12 -> E4 BD A0)
    // Using raw bytes directly via byte-level mapping of E4, BD, A0:
    // Notice E4 (0xE4=228 -> direct cp 228 'ä' = tok 10), BD (0xBD=189 -> cp 189 '½' = tok 11), A0 (0xA0=160 -> cp 323 'Ń').
    // Test partial UTF-8 buffering over two calls by feeding split bytes through vocab check:
    var sd = BpeTokenizer.StreamDecoder.init(&tok, allocator, false);
    const p0 = try sd.pushToken(10); // 0xE4
    defer allocator.free(p0);
    try std.testing.expectEqual(@as(usize, 0), p0.len);
    const p1 = try sd.pushToken(11); // 0xBD
    defer allocator.free(p1);
    try std.testing.expectEqual(@as(usize, 0), p1.len);
    const tail = try sd.flush();
    defer allocator.free(tail);
    try std.testing.expectEqualSlices(u8, &.{ 0xE4, 0xBD }, tail);
}

test "bytelevel BPE merges a leading space with Latin-1 math symbols" {
    const allocator = std.testing.allocator;
    const json =
        \\{
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"Ġ":0, "Ã":1, "Ĺ":2, "·":3, "ÃĹ":4, "Ã·":5, "ĠÃĹ":6, "ĠÃ·":7},
        \\    "merges": [["Ã","Ĺ"], ["Ã","·"], ["Ġ","ÃĹ"], ["Ġ","Ã·"]]
        \\  }
        \\}
    ;
    var tok = try BpeTokenizer.loadFromSlice(allocator, json);
    defer tok.deinit();

    const ids = try tok.encode(allocator, " × ÷", false);
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 6, 7 }, ids);
}

test "BpeTokenizer recognizes ChatML multi-EOS and Qwen4 image_pad special tokens" {
    const allocator = std.testing.allocator;
    const sample_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 248044, "content": "<|endoftext|>", "special": true},
        \\    {"id": 248046, "content": "<|im_end|>", "special": true},
        \\    {"id": 248056, "content": "<|image_pad|>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"h": 0, "i": 1},
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try BpeTokenizer.loadFromSlice(allocator, sample_json);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 248044), tok.eos_id);
    try std.testing.expectEqual(@as(usize, 2), tok.eosSlice().len);
    try std.testing.expect(tok.isEos(248044));
    try std.testing.expect(tok.isEos(248046));
    try std.testing.expect(!tok.isEos(0));
    try std.testing.expectEqual(@as(?u32, 248056), tok.image_token_id);
}

test "BpeTokenizer single-digit \\p{N}| regex pretokenizer splits multi-digit runs" {
    const allocator = std.testing.allocator;
    const single_digit_json =
        \\{
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {"type": "Split", "pattern": {"Regex": "|\\p{N}|"}}
        \\    ]
        \\  },
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"1": 16, "5": 20, "15": 99},
        \\    "merges": [["1", "5"]]
        \\  }
        \\}
    ;
    var tok_q4 = try BpeTokenizer.loadFromSlice(allocator, single_digit_json);
    defer tok_q4.deinit();
    try std.testing.expect(tok_q4.single_digit_numbers);
    const ids_q4 = try tok_q4.encode(allocator, "15", false);
    defer allocator.free(ids_q4);
    try std.testing.expectEqualSlices(u32, &.{ 16, 20 }, ids_q4);

    const grouped_digit_json =
        \\{
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"1": 16, "5": 20, "15": 99},
        \\    "merges": [["1", "5"]]
        \\  }
        \\}
    ;
    var tok_def = try BpeTokenizer.loadFromSlice(allocator, grouped_digit_json);
    defer tok_def.deinit();
    try std.testing.expect(!tok_def.single_digit_numbers);
    const ids_def = try tok_def.encode(allocator, "15", false);
    defer allocator.free(ids_def);
    try std.testing.expectEqualSlices(u32, &.{99}, ids_def);
}

test "BpeTokenizer loads Tekken v15 JSON, matches special tokens, splits numbers/words, and roundtrips" {
    const allocator = std.testing.allocator;
    // Build minimal Tekken v15 JSON with 256 base byte tokens (ranks 0..255) + merged tokens + special_tokens.
    var jbuf = std.ArrayList(u8).empty;
    defer jbuf.deinit(allocator);
    try jbuf.appendSlice(allocator,
        \\{"config":{"num_vocab_tokens":1300,"default_num_special_tokens":1000,"version":"v15"},
        \\"special_tokens":[
        \\  {"rank":0,"token_str":"<unk>","is_control":true},
        \\  {"rank":1,"token_str":"<s>","is_control":true},
        \\  {"rank":2,"token_str":"</s>","is_control":true},
        \\  {"rank":3,"token_str":"[INST]","is_control":true},
        \\  {"rank":4,"token_str":"[/INST]","is_control":true},
        \\  {"rank":17,"token_str":"[SYSTEM_PROMPT]","is_control":true},
        \\  {"rank":18,"token_str":"[/SYSTEM_PROMPT]","is_control":true},
        \\  {"rank":34,"token_str":"[THINK]","is_control":false}
        \\],"vocab":[
    );
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        var raw = [1]u8{@intCast(b)};
        var b64_buf: [8]u8 = undefined;
        const b64 = enc.encode(&b64_buf, &raw);
        if (b > 0) try jbuf.append(allocator, ',');
        var item_buf: [64]u8 = undefined;
        const item_str = try std.fmt.bufPrint(&item_buf, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, b64 });
        try jbuf.appendSlice(allocator, item_str);
    }
    const merges_extra = [_]struct { rank: u32, raw: []const u8 }{
        .{ .rank = 256, .raw = "hi" },
        .{ .rank = 257, .raw = " hi" },
        .{ .rank = 258, .raw = "234" },
    };
    for (merges_extra) |me| {
        var b64_buf: [32]u8 = undefined;
        const b64 = enc.encode(&b64_buf, me.raw);
        var item_buf: [96]u8 = undefined;
        const item_str = try std.fmt.bufPrint(&item_buf, ",{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ me.rank, b64 });
        try jbuf.appendSlice(allocator, item_str);
    }
    try jbuf.appendSlice(allocator, "]}");

    var tok = try BpeTokenizer.loadFromSlice(allocator, jbuf.items);
    defer tok.deinit();

    try std.testing.expect(tok.is_tekken);
    try std.testing.expectEqual(@as(?u32, 1), tok.bos_id);
    try std.testing.expect(tok.isEos(2));
    try std.testing.expect(!tok.id_is_special[34]); // [THINK] is non-control

    const ids = try tok.encode(allocator, "<s>[INST]hi hi 1234[/INST]", false);
    defer allocator.free(ids);
    // "<s>"=1, "[INST]"=3, "hi"=1256, " hi"=1257, " "=1032, "1"=1049, "234"=1258, "[/INST]"=4
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 1256, 1257, 1032, 1049, 1258, 4 }, ids);

    const dec_keep = try tok.decode(allocator, ids, false);
    defer allocator.free(dec_keep);
    try std.testing.expectEqualStrings("<s>[INST]hi hi 1234[/INST]", dec_keep);

    const dec_skip = try tok.decode(allocator, ids, true);
    defer allocator.free(dec_skip);
    try std.testing.expectEqualStrings("hi hi 1234", dec_skip);

    const tspans = try tok.encodeWithSpans(allocator, "<s>[INST]hi hi 1234[/INST]", false);
    defer allocator.free(tspans);
    try std.testing.expectEqual(ids.len, tspans.len);
    for (ids, tspans) |id, sp| {
        try std.testing.expectEqual(id, sp.id);
    }
    try std.testing.expectEqualStrings("hi", "<s>[INST]hi hi 1234[/INST]"[tspans[2].start..tspans[2].end]);
    try std.testing.expectEqualStrings(" hi", "<s>[INST]hi hi 1234[/INST]"[tspans[3].start..tspans[3].end]);
}

test "BpeTokenizer encodeWithSpans covers ByteLevel text contiguously across lines" {
    const allocator = std.testing.allocator;
    const sample_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 100, "content": "<|im_start|>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "a": 0, "b": 1, "c": 2, "d": 3, "h": 4, "i": 5, "Ġ": 6,
        \\      "hi": 7, "ab": 8, "Ġhi": 9, "Ċ": 10
        \\    },
        \\    "merges": [
        \\      ["h", "i"],
        \\      "a b",
        \\      ["Ġ", "hi"]
        \\    ]
        \\  }
        \\}
    ;
    var tok = try BpeTokenizer.loadFromSlice(allocator, sample_json);
    defer tok.deinit();

    const text = "hi ab\nab hi";
    const ids = try tok.encode(allocator, text, false);
    defer allocator.free(ids);
    const spans = try tok.encodeWithSpans(allocator, text, false);
    defer allocator.free(spans);
    try std.testing.expectEqual(ids.len, spans.len);
    var cursor: u32 = 0;
    for (ids, spans) |id, sp| {
        try std.testing.expectEqual(id, sp.id);
        try std.testing.expectEqual(cursor, sp.start);
        cursor = sp.end;
    }
    try std.testing.expectEqual(@as(u32, @intCast(text.len)), cursor);
    try std.testing.expectEqualStrings("\n", text[spans[3].start..spans[3].end]);

    // Bounded span encoding aborts cleanly before materializing oversized low-merge inputs.
    var long_buf: [4096]u8 = undefined;
    for (&long_buf, 0..) |*ch, idx| {
        ch.* = switch (idx % 4) {
            0 => 'a',
            1 => ' ',
            2 => 'c',
            else => 'd',
        };
    }
    var scratch: [2048]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&scratch);
    try std.testing.expectError(
        error.SequenceTooLong,
        tok.encodeWithSpansBounded(fba.allocator(), &long_buf, false, 16),
    );

    // Single unsplit contiguous ASCII letter run exceeding chunk scratch cap fails fast
    // even when max_tokens * max_token_bytes is large (e.g. 262,144 * 128).
    const huge_word = try allocator.alloc(u8, 128 * 1024);
    defer allocator.free(huge_word);
    @memset(huge_word, 'a');
    fba.reset();
    try std.testing.expectError(
        error.SequenceTooLong,
        tok.encodeWithSpansBounded(fba.allocator(), huge_word, false, 262_144),
    );
}

test "BpeTokenizer Metaspace Gemma2 handles prepend_scheme, ByteFallback, lstrip, and encodeWithSpans" {
    const allocator = std.testing.allocator;
    const sample_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<pad>", "special": true},
        \\    {"id": 1, "content": "<eos>", "special": true},
        \\    {"id": 2, "content": "<bos>", "special": true},
        \\    {"id": 3, "content": "<unk>", "special": true},
        \\    {"id": 4, "content": "<mask>", "special": true, "lstrip": true},
        \\    {"id": 16, "content": "<rmask>", "special": true, "rstrip": true},
        \\    {"id": 5, "content": "\n", "special": false}
        \\  ],
        \\  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        \\  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        \\  "model": {
        \\    "type": "BPE",
        \\    "byte_fallback": true,
        \\    "unk_token": "<unk>",
        \\    "vocab": {
        \\      "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<mask>": 4, "\n": 5,
        \\      "▁": 6, "h": 7, "i": 8, "a": 9, "b": 10, "<0x00>": 11,
        \\      "▁h": 12, "▁hi": 13, "▁a": 14, "▁ab": 15, "<rmask>": 16
        \\    },
        \\    "merges": [
        \\      ["▁", "h"],
        \\      ["▁h", "i"],
        \\      ["▁", "a"],
        \\      ["▁a", "b"]
        \\    ]
        \\  }
        \\}
    ;
    var tok = try BpeTokenizer.loadFromSlice(allocator, sample_json);
    defer tok.deinit();

    try std.testing.expect(tok.is_metaspace);
    try std.testing.expectEqual(@as(?u32, 2), tok.bos_id);
    try std.testing.expectEqual(@as(?u32, 1), tok.eos_id);
    try std.testing.expectEqual(@as(?u32, 4), tok.mask_id);

    const text = "hi  ab\n\x00 <mask>";
    const spans = try tok.encodeWithSpans(allocator, text, true);
    defer allocator.free(spans);
    // <bos>(2), ▁hi(13)[0..2), ▁(6)[2..3), ▁ab(15)[3..6), \n(5)[6..7), ▁(6)[7..7), <0x00>(11)[7..8), <mask>(4)[8..15)
    try std.testing.expectEqual(@as(usize, 8), spans.len);
    try std.testing.expectEqual(@as(u32, 2), spans[0].id);
    try std.testing.expectEqual(@as(u32, 13), spans[1].id);
    try std.testing.expectEqualStrings("hi", text[spans[1].start..spans[1].end]);
    try std.testing.expectEqual(@as(u32, 6), spans[2].id);
    try std.testing.expectEqualStrings(" ", text[spans[2].start..spans[2].end]);
    try std.testing.expectEqual(@as(u32, 15), spans[3].id);
    try std.testing.expectEqualStrings(" ab", text[spans[3].start..spans[3].end]);
    try std.testing.expectEqual(@as(u32, 5), spans[4].id);
    try std.testing.expectEqual(@as(u32, 6), spans[5].id);
    try std.testing.expectEqual(@as(u32, 11), spans[6].id);
    try std.testing.expectEqual(@as(u32, 4), spans[7].id);
    try std.testing.expectEqualStrings(" <mask>", text[spans[7].start..spans[7].end]);

    const dec = try tok.decode(allocator, &.{ 13, 6, 15, 5, 11 }, true);
    defer allocator.free(dec);
    try std.testing.expectEqualStrings(" hi  ab\n\x00", dec);

    // lstrip added tokens (like <mask>) must also absorb preceding newlines/CRLF/tabs.
    const nl_mask = "hi\r\n\t <mask>ab";
    const nl_spans = try tok.encodeWithSpans(allocator, nl_mask, false);
    defer allocator.free(nl_spans);
    try std.testing.expectEqual(@as(usize, 3), nl_spans.len);
    try std.testing.expectEqual(@as(u32, 13), nl_spans[0].id);
    try std.testing.expectEqual(@as(u32, 4), nl_spans[1].id);
    try std.testing.expectEqualStrings("\r\n\t <mask>", nl_mask[nl_spans[1].start..nl_spans[1].end]);
    try std.testing.expectEqual(@as(u32, 15), nl_spans[2].id);

    // rstrip added tokens must absorb trailing spaces/tabs/newlines.
    const r_mask = "hi<rmask> \t\r\nab";
    const r_spans = try tok.encodeWithSpans(allocator, r_mask, false);
    defer allocator.free(r_spans);
    try std.testing.expectEqual(@as(usize, 3), r_spans.len);
    try std.testing.expectEqual(@as(u32, 13), r_spans[0].id);
    try std.testing.expectEqual(@as(u32, 16), r_spans[1].id);
    try std.testing.expectEqualStrings("<rmask> \t\r\n", r_mask[r_spans[1].start..r_spans[1].end]);
    try std.testing.expectEqual(@as(u32, 15), r_spans[2].id);
}
