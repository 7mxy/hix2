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
    tiktoken_pretok: TiktokenPretok = .tekken,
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

    pub const TiktokenPretok = enum { tekken, cl100k, o200k };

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

    pub fn isTiktokenModelPath(path: []const u8) bool {
        return std.mem.endsWith(u8, path, "tiktoken.model") or
            std.mem.endsWith(u8, path, "/tokenizer.model") or
            std.mem.eql(u8, path, "tokenizer.model") or
            std.mem.endsWith(u8, path, ".tiktoken");
    }

    fn readFileBytesAlloc(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
        if (comptime builtin.os.tag == .linux) {
            return util.common.readFileMalloc(allocator, path, max_bytes);
        }
        var threaded = std.Io.Threaded.init(allocator, .{});
        defer threaded.deinit();
        return std.Io.Dir.cwd().readFileAlloc(threaded.io(), path, allocator, .limited(max_bytes));
    }

    fn readOptionalSiblingAlloc(allocator: std.mem.Allocator, tok_path: []const u8, name: []const u8, max_bytes: usize) !?[]u8 {
        const dir = std.fs.path.dirname(tok_path) orelse ".";
        var threaded = std.Io.Threaded.init(allocator, .{});
        defer threaded.deinit();
        const joined = try std.fs.path.join(allocator, &.{ dir, name });
        defer allocator.free(joined);
        if (std.Io.Dir.cwd().readFileAlloc(threaded.io(), joined, allocator, .limited(max_bytes))) |bytes| {
            return bytes;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        // For nested `tiktoken/tokenizer.model` layouts, fall back to snapshot root configs.
        if (std.mem.eql(u8, std.fs.path.basename(dir), "tiktoken")) {
            const parent = std.fs.path.dirname(dir) orelse ".";
            const root_joined = try std.fs.path.join(allocator, &.{ parent, name });
            defer allocator.free(root_joined);
            return std.Io.Dir.cwd().readFileAlloc(threaded.io(), root_joined, allocator, .limited(max_bytes)) catch |err| switch (err) {
                error.FileNotFound => return null,
                else => return err,
            };
        }
        return null;
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, path: []const u8) !BpeTokenizer {
        const data = try readFileBytesAlloc(allocator, path, 128 * 1024 * 1024);
        defer allocator.free(data);
        if (isTiktokenModelPath(path)) {
            const tc_bytes = try readOptionalSiblingAlloc(allocator, path, "tokenizer_config.json", 16 * 1024 * 1024);
            defer if (tc_bytes) |b| allocator.free(b);
            const cfg_bytes = try readOptionalSiblingAlloc(allocator, path, "config.json", 16 * 1024 * 1024);
            defer if (cfg_bytes) |b| allocator.free(b);
            return loadFromTiktokenSlice(allocator, data, tc_bytes, cfg_bytes);
        }
        return loadFromSlice(allocator, data);
    }

    pub fn loadFromTiktokenSlice(
        allocator: std.mem.Allocator,
        tiktoken_bytes: []const u8,
        tokenizer_config_json: ?[]const u8,
        config_json: ?[]const u8,
    ) !BpeTokenizer {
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
        self.is_tekken = true;
        self.tekken_num_special = 0;
        const aa = self.arena.allocator();
        self.vocab = std.StringHashMap(u32).init(allocator);

        const Entry = struct {
            rank: u32,
            raw: []const u8,
        };
        var entries = std.ArrayList(Entry).empty;
        defer entries.deinit(allocator);
        var seen_ranks = std.AutoHashMap(u32, void).init(allocator);
        defer seen_ranks.deinit();

        const max_tiktoken_id: u32 = 1_048_576;
        const decoder = std.base64.standard.Decoder;
        var max_id: u32 = 0;
        var lines = std.mem.splitScalar(u8, tiktoken_bytes, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (line.len == 0) continue;
            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.InvalidTiktokenModel;
            if (std.mem.indexOfScalarPos(u8, line, sp + 1, ' ') != null) return error.InvalidTiktokenModel;
            const b64 = line[0..sp];
            const rank_str = line[sp + 1 ..];
            if (b64.len == 0 or rank_str.len == 0) return error.InvalidTiktokenModel;
            const rank_u = std.fmt.parseInt(u32, rank_str, 10) catch return error.InvalidTiktokenModel;
            if (rank_u > max_tiktoken_id) return error.InvalidTiktokenModel;
            if ((try seen_ranks.fetchPut(rank_u, {})) != null) return error.InvalidTiktokenModel;
            const dec_len = decoder.calcSizeForSlice(b64) catch return error.InvalidTiktokenModel;
            const raw_buf = try aa.alloc(u8, dec_len);
            decoder.decode(raw_buf, b64) catch return error.InvalidTiktokenModel;
            try entries.append(allocator, .{ .rank = rank_u, .raw = raw_buf });
            if (rank_u > max_id) max_id = rank_u;
        }
        if (entries.items.len == 0) return error.InvalidTiktokenModel;

        const SpecialEntry = struct {
            id: u32,
            content: []const u8,
            special: bool,
            lstrip: bool,
            rstrip: bool,
        };
        var specials = std.ArrayList(SpecialEntry).empty;
        defer specials.deinit(allocator);

        var parse_arena = std.heap.ArenaAllocator.init(allocator);
        defer parse_arena.deinit();
        var tc_root: ?std.json.ObjectMap = null;
        if (tokenizer_config_json) |tc_bytes| {
            const parsed = try std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), tc_bytes, .{});
            tc_root = switch (parsed.value) {
                .object => |o| o,
                else => return error.InvalidTokenizerJson,
            };
            if (tc_root.?.get("added_tokens_decoder")) |dec_val| {
                if (dec_val == .object) {
                    var dit = dec_val.object.iterator();
                    while (dit.next()) |e| {
                        const id_u = std.fmt.parseInt(u32, e.key_ptr.*, 10) catch continue;
                        const obj = switch (e.value_ptr.*) {
                            .object => |o| o,
                            else => continue,
                        };
                        const c_val = obj.get("content") orelse continue;
                        const content = switch (c_val) {
                            .string => |s| s,
                            else => continue,
                        };
                        if (content.len == 0) continue;
                        const special = if (obj.get("special")) |sv| (if (sv == .bool) sv.bool else true) else true;
                        const lstrip = if (obj.get("lstrip")) |lv| (if (lv == .bool) lv.bool else false) else false;
                        const rstrip = if (obj.get("rstrip")) |rv| (if (rv == .bool) rv.bool else false) else false;
                        const c_dup = try aa.dupe(u8, content);
                        try specials.append(allocator, .{
                            .id = id_u,
                            .content = c_dup,
                            .special = special,
                            .lstrip = lstrip,
                            .rstrip = rstrip,
                        });
                        if (id_u > max_tiktoken_id) return error.InvalidTiktokenModel;
                        if (seen_ranks.contains(id_u)) return error.InvalidTiktokenModel;
                        if (id_u > max_id) max_id = id_u;
                    }
                }
            }
        }

        const max_sparse_ids: usize = @max(entries.items.len + specials.items.len + 1024, 4096);
        if (@as(usize, max_id) > max_sparse_ids * 4) return error.InvalidTiktokenModel;
        const total_ids: usize = @as(usize, max_id) + 1;
        self.id_to_token = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_token, "");
        self.id_to_bytes = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_bytes, "");
        self.id_is_special = try aa.alloc(bool, total_ids);
        @memset(self.id_is_special, false);

        try self.vocab.ensureTotalCapacity(@intCast(entries.items.len + specials.items.len + 256));
        for (entries.items) |ent| {
            self.id_to_token[ent.rank] = ent.raw;
            self.id_to_bytes[ent.rank] = ent.raw;
            if (!self.vocab.contains(ent.raw)) {
                try self.vocab.put(ent.raw, ent.rank);
            }
            if (ent.raw.len == 1 and self.byte_to_id[ent.raw[0]] == null) {
                self.byte_to_id[ent.raw[0]] = ent.rank;
            }
        }

        for (self.byte_to_id) |bid| {
            if (bid == null) return error.InvalidTiktokenModel;
        }

        for (specials.items) |sp_ent| {
            self.id_to_token[sp_ent.id] = sp_ent.content;
            self.id_to_bytes[sp_ent.id] = sp_ent.content;
            self.id_is_special[sp_ent.id] = sp_ent.special;
            if (!self.vocab.contains(sp_ent.content)) {
                try self.vocab.put(sp_ent.content, sp_ent.id);
            }
            if (sp_ent.lstrip) self.has_lstrip_added = true;
            try self.added_buckets[sp_ent.content[0]].append(allocator, .{
                .id = sp_ent.id,
                .content = sp_ent.content,
                .special = sp_ent.special,
                .lstrip = sp_ent.lstrip,
                .rstrip = sp_ent.rstrip,
            });
            self.registerSpecialTokenMeta(sp_ent.content, sp_ent.id);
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

        var explicit_pretok: ?TiktokenPretok = null;
        if (tc_root) |root| {
            if (try parseTiktokenPretokOpt(root)) |pt| {
                explicit_pretok = pt;
            }
            if (extractJsonTokenString(root, "bos_token")) |tok_s| {
                if (self.bos_id == null) self.bos_id = self.vocab.get(tok_s);
            }
            if (extractJsonTokenString(root, "eos_token")) |tok_s| {
                if (self.vocab.get(tok_s)) |eid| self.addEosId(eid);
            }
            if (extractJsonTokenString(root, "pad_token")) |tok_s| {
                if (self.pad_id == null) self.pad_id = self.vocab.get(tok_s);
            }
            if (extractJsonTokenString(root, "unk_token")) |tok_s| {
                if (self.unk_id == null) self.unk_id = self.vocab.get(tok_s);
            }
            if (extractJsonTokenString(root, "mask_token")) |tok_s| {
                if (self.mask_id == null) self.mask_id = self.vocab.get(tok_s);
            }
        }

        if (config_json) |cfg_bytes| {
            const parsed = try std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), cfg_bytes, .{});
            const cfg_root = switch (parsed.value) {
                .object => |o| o,
                else => return error.InvalidTokenizerJson,
            };
            const tc_cfg: std.json.ObjectMap = if (cfg_root.get("text_config")) |tv|
                (if (tv == .object) tv.object else cfg_root)
            else
                cfg_root;
            if (self.bos_id == null) self.bos_id = jsonTokenId(tc_cfg, "bos_token_id") orelse jsonTokenId(cfg_root, "bos_token_id");
            if (self.pad_id == null) self.pad_id = jsonTokenId(tc_cfg, "pad_token_id") orelse jsonTokenId(cfg_root, "pad_token_id");
            if (self.unk_id == null) self.unk_id = jsonTokenId(tc_cfg, "unk_token_id") orelse jsonTokenId(cfg_root, "unk_token_id");
            if (self.image_token_id == null) self.image_token_id = jsonTokenId(tc_cfg, "image_token_id") orelse jsonTokenId(cfg_root, "image_token_id");
            if (explicit_pretok == null) {
                explicit_pretok = try parseTiktokenPretokOpt(tc_cfg) orelse try parseTiktokenPretokOpt(cfg_root);
            }
            self.addConfigEosIds(tc_cfg);
            self.addConfigEosIds(cfg_root);
        }

        // When no encoding hint is present on a bare tiktoken.model (e.g.
        // thinkingmachines/Inkling-2-Mini/tiktoken/tokenizer.model), select o200k_base
        // for large vocabs (>= 150K) and cl100k_base otherwise per standard tiktoken convention.
        self.tiktoken_pretok = explicit_pretok orelse if (total_ids >= 150_000) .o200k else .cl100k;
        self.computeMaxTokenBytes();
        return self;
    }

    fn addConfigEosIds(self: *BpeTokenizer, obj: std.json.ObjectMap) void {
        const val = obj.get("eos_token_id") orelse return;
        switch (val) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) self.addEosId(@intCast(i)),
            .array => |arr| for (arr.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                    self.addEosId(@intCast(it.integer));
                }
            },
            else => {},
        }
    }

    fn registerSpecialTokenMeta(self: *BpeTokenizer, c_dup: []const u8, id_u: u32) void {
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
            std.mem.eql(u8, c_dup, "<|eot_id|>") or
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
                self.registerSpecialTokenMeta(c_dup, id_u);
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
            if (self.has_lstrip_added and whitespaceLenAt(text, pos) != null) {
                var ws_end = pos;
                while (ws_end < text.len) {
                    const wl = whitespaceLenAt(text, ws_end) orelse break;
                    ws_end += wl;
                }
                if (ws_end < text.len) {
                    if (self.matchAddedAt(text, ws_end)) |ltok| {
                        if (ltok.lstrip) {
                            if (pos > span_start) {
                                try self.encodeNormalSpan(allocator, text[span_start..pos], span_start, out, out_spans);
                            }
                            var tok_end = ws_end + ltok.content.len;
                            if (ltok.rstrip) {
                                while (tok_end < text.len) {
                                    const wl = whitespaceLenAt(text, tok_end) orelse break;
                                    tok_end += wl;
                                }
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
                    while (prevWhitespaceStart(text, span_start, eff_pos)) |ws_start| {
                        eff_pos = ws_start;
                    }
                }
                if (eff_pos > span_start) {
                    try self.encodeNormalSpan(allocator, text[span_start..eff_pos], span_start, out, out_spans);
                }
                var tok_end = pos + tok.content.len;
                if (tok.rstrip) {
                    while (tok_end < text.len) {
                        const wl = whitespaceLenAt(text, tok_end) orelse break;
                        tok_end += wl;
                    }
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
            switch (self.tiktoken_pretok) {
                .tekken => try self.pretokTekken(allocator, span, base_offset, out, out_spans),
                .cl100k => try self.pretokCl100k(allocator, span, base_offset, out, out_spans),
                .o200k => try self.pretokO200k(allocator, span, base_offset, out, out_spans),
            }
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

    fn parseTiktokenPretokOpt(root: std.json.ObjectMap) !?TiktokenPretok {
        const keys = [_][]const u8{ "tiktoken_pattern", "encoding_name", "pre_tokenizer" };
        for (keys) |k| {
            if (root.get(k)) |val| {
                if (val == .string) {
                    const p = val.string;
                    const cl100k_pat = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
                    if (std.mem.eql(u8, p, "cl100k_base") or
                        std.mem.eql(u8, p, "llama3") or
                        std.mem.eql(u8, p, cl100k_pat))
                    {
                        return .cl100k;
                    }
                    if (std.mem.eql(u8, p, "o200k_base")) {
                        return .o200k;
                    }
                    if (std.mem.eql(u8, p, "tekken") or std.mem.eql(u8, p, "tekken_v15")) {
                        return .tekken;
                    }
                    return error.UnsupportedTiktokenPattern;
                }
            }
        }
        return null;
    }

    fn matchCl100kContraction(text: []const u8, i: usize) ?usize {
        if (i + 1 >= text.len or text[i] != '\'') return null;
        const rem = text[i + 1 ..];
        if (rem.len >= 2) {
            const c1 = std.ascii.toLower(rem[0]);
            const c2 = std.ascii.toLower(rem[1]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                return 3;
            }
        }
        const c1 = std.ascii.toLower(rem[0]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return 2;
        return null;
    }

    /// `cl100k_base` / Llama-3 regex pretokenizer over raw UTF-8 bytes:
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    fn pretokCl100k(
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
            if (matchCl100kContraction(text, i)) |clen| {
                i += clen;
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }

            const c0 = text[i];
            const cp0_len = utf8SeqLen(text[i..]);
            const cp0 = decodeUtf8Safe(text[i..][0..cp0_len]);

            // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
            if (isUnicodeLetter(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (!isUnicodeLetter(cp)) break;
                    i += l;
                }
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
            if (c0 != '\r' and c0 != '\n' and !isUnicodeNumber(cp0) and i + cp0_len < text.len) {
                const l1 = utf8SeqLen(text[i + cp0_len ..]);
                const cp1 = decodeUtf8Safe(text[i + cp0_len ..][0..l1]);
                if (isUnicodeLetter(cp1)) {
                    i += cp0_len + l1;
                    while (i < text.len) {
                        const l = utf8SeqLen(text[i..]);
                        const cp = decodeUtf8Safe(text[i..][0..l]);
                        if (!isUnicodeLetter(cp)) break;
                        i += l;
                    }
                    try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
            }

            // Branch 3: \p{N}{1,3} (left-aligned)
            if (isUnicodeNumber(cp0)) {
                var dig_count: usize = 0;
                while (i < text.len and dig_count < 3) {
                    const dl = utf8SeqLen(text[i..]);
                    const dcp = decodeUtf8Safe(text[i..][0..dl]);
                    if (!isUnicodeNumber(dcp)) break;
                    i += dl;
                    dig_count += 1;
                }
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }

            // Branch 4: " ?[^\s\p{L}\p{N}]+[\r\n]*"
            if (!isWhitespace(cp0) and !isUnicodeLetter(cp0) and !isUnicodeNumber(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (isWhitespace(cp) or isUnicodeLetter(cp) or isUnicodeNumber(cp)) break;
                    i += l;
                }
                while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
            if (c0 == ' ' and i + 1 < text.len) {
                const l1 = utf8SeqLen(text[i + 1 ..]);
                const cp1 = decodeUtf8Safe(text[i + 1 ..][0..l1]);
                if (!isWhitespace(cp1) and !isUnicodeLetter(cp1) and !isUnicodeNumber(cp1)) {
                    i += 1 + l1;
                    while (i < text.len) {
                        const l = utf8SeqLen(text[i..]);
                        const cp = decodeUtf8Safe(text[i..][0..l]);
                        if (isWhitespace(cp) or isUnicodeLetter(cp) or isUnicodeNumber(cp)) break;
                        i += l;
                    }
                    while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                    try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
            }

            // Branches 5, 6, 7: "\s*[\r\n]+|\s+(?!\S)|\s+"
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

    /// `o200k_base` regex pretokenizer over raw UTF-8 bytes: case-grouped words with
    /// optional trailing English contraction, left-aligned 1–3 Unicode digits, punct/CR/LF/`,/`.
    fn pretokO200k(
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

            if (isLetterOrMark(cp0)) {
                i = consumeTekkenWordRun(text, i);
                if (matchCl100kContraction(text, i)) |clen| i += clen;
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
            if (c0 != '\r' and c0 != '\n' and !isUnicodeNumber(cp0) and i + cp0_len < text.len) {
                const l1 = utf8SeqLen(text[i + cp0_len ..]);
                const cp1 = decodeUtf8Safe(text[i + cp0_len ..][0..l1]);
                if (isLetterOrMark(cp1)) {
                    i = consumeTekkenWordRun(text, i + cp0_len);
                    if (matchCl100kContraction(text, i)) |clen| i += clen;
                    try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                    continue;
                }
            }
            if (isUnicodeNumber(cp0)) {
                var dig_count: usize = 0;
                while (i < text.len and dig_count < 3) {
                    const dl = utf8SeqLen(text[i..]);
                    const dcp = decodeUtf8Safe(text[i..][0..dl]);
                    if (!isUnicodeNumber(dcp)) break;
                    i += dl;
                    dig_count += 1;
                }
                try self.bpeChunkTekken(allocator, text[start..i], base_offset + start, out, out_spans);
                continue;
            }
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
                if (direct_id >= self.tekken_num_special and direct_id < self.id_is_special.len and !self.id_is_special[direct_id]) {
                    try emitChunkTok(allocator, out, out_spans, direct_id, chunk_base_offset, chunk_base_offset + chunk.len);
                    return;
                }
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
                    if (mid >= self.tekken_num_special and mid < self.id_is_special.len and !self.id_is_special[mid]) {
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
                            if (mid >= self.tekken_num_special and mid < self.id_is_special.len and !self.id_is_special[mid]) {
                                pair_rank[c] = mid - self.tekken_num_special;
                                pair_merged[c] = mid;
                            }
                        }
                    }

                    if (prev[c] >= 0) {
                        const pc: usize = @intCast(prev[c]);
                        pair_rank[pc] = std.math.maxInt(u32);
                        if (self.vocab.get(chunk[t_start[pc]..t_end[c]])) |mid| {
                            if (mid >= self.tekken_num_special and mid < self.id_is_special.len and !self.id_is_special[mid]) {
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

fn extractJsonTokenString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .string => |s| if (s.len > 0) s else null,
        .object => |o| blk: {
            const cv = o.get("content") orelse break :blk null;
            break :blk if (cv == .string and cv.string.len > 0) cv.string else null;
        },
        else => null,
    };
}

fn jsonTokenId(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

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

const CpRange = struct { lo: u21, hi: u21 };

fn inCpRanges(cp: u21, ranges: []const CpRange) bool {
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const r = ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

// Exact Unicode 17.0.0 General Category ranges (cp >= 0x80) for \p{N} and [\p{L}\p{M}].
const unicode_number_ranges = [_]CpRange{
    .{ .lo = 0xB2, .hi = 0xB3 }, .{ .lo = 0xB9, .hi = 0xB9 }, .{ .lo = 0xBC, .hi = 0xBE }, .{ .lo = 0x660, .hi = 0x669 }, .{ .lo = 0x6F0, .hi = 0x6F9 }, .{ .lo = 0x7C0, .hi = 0x7C9 }, .{ .lo = 0x966, .hi = 0x96F }, .{ .lo = 0x9E6, .hi = 0x9EF },
    .{ .lo = 0x9F4, .hi = 0x9F9 }, .{ .lo = 0xA66, .hi = 0xA6F }, .{ .lo = 0xAE6, .hi = 0xAEF }, .{ .lo = 0xB66, .hi = 0xB6F }, .{ .lo = 0xB72, .hi = 0xB77 }, .{ .lo = 0xBE6, .hi = 0xBF2 }, .{ .lo = 0xC66, .hi = 0xC6F }, .{ .lo = 0xC78, .hi = 0xC7E },
    .{ .lo = 0xCE6, .hi = 0xCEF }, .{ .lo = 0xD58, .hi = 0xD5E }, .{ .lo = 0xD66, .hi = 0xD78 }, .{ .lo = 0xDE6, .hi = 0xDEF }, .{ .lo = 0xE50, .hi = 0xE59 }, .{ .lo = 0xED0, .hi = 0xED9 }, .{ .lo = 0xF20, .hi = 0xF33 }, .{ .lo = 0x1040, .hi = 0x1049 },
    .{ .lo = 0x1090, .hi = 0x1099 }, .{ .lo = 0x1369, .hi = 0x137C }, .{ .lo = 0x16EE, .hi = 0x16F0 }, .{ .lo = 0x17E0, .hi = 0x17E9 }, .{ .lo = 0x17F0, .hi = 0x17F9 }, .{ .lo = 0x1810, .hi = 0x1819 }, .{ .lo = 0x1946, .hi = 0x194F }, .{ .lo = 0x19D0, .hi = 0x19DA },
    .{ .lo = 0x1A80, .hi = 0x1A89 }, .{ .lo = 0x1A90, .hi = 0x1A99 }, .{ .lo = 0x1B50, .hi = 0x1B59 }, .{ .lo = 0x1BB0, .hi = 0x1BB9 }, .{ .lo = 0x1C40, .hi = 0x1C49 }, .{ .lo = 0x1C50, .hi = 0x1C59 }, .{ .lo = 0x2070, .hi = 0x2070 }, .{ .lo = 0x2074, .hi = 0x2079 },
    .{ .lo = 0x2080, .hi = 0x2089 }, .{ .lo = 0x2150, .hi = 0x2182 }, .{ .lo = 0x2185, .hi = 0x2189 }, .{ .lo = 0x2460, .hi = 0x249B }, .{ .lo = 0x24EA, .hi = 0x24FF }, .{ .lo = 0x2776, .hi = 0x2793 }, .{ .lo = 0x2CFD, .hi = 0x2CFD }, .{ .lo = 0x3007, .hi = 0x3007 },
    .{ .lo = 0x3021, .hi = 0x3029 }, .{ .lo = 0x3038, .hi = 0x303A }, .{ .lo = 0x3192, .hi = 0x3195 }, .{ .lo = 0x3220, .hi = 0x3229 }, .{ .lo = 0x3248, .hi = 0x324F }, .{ .lo = 0x3251, .hi = 0x325F }, .{ .lo = 0x3280, .hi = 0x3289 }, .{ .lo = 0x32B1, .hi = 0x32BF },
    .{ .lo = 0xA620, .hi = 0xA629 }, .{ .lo = 0xA6E6, .hi = 0xA6EF }, .{ .lo = 0xA830, .hi = 0xA835 }, .{ .lo = 0xA8D0, .hi = 0xA8D9 }, .{ .lo = 0xA900, .hi = 0xA909 }, .{ .lo = 0xA9D0, .hi = 0xA9D9 }, .{ .lo = 0xA9F0, .hi = 0xA9F9 }, .{ .lo = 0xAA50, .hi = 0xAA59 },
    .{ .lo = 0xABF0, .hi = 0xABF9 }, .{ .lo = 0xFF10, .hi = 0xFF19 }, .{ .lo = 0x10107, .hi = 0x10133 }, .{ .lo = 0x10140, .hi = 0x10178 }, .{ .lo = 0x1018A, .hi = 0x1018B }, .{ .lo = 0x102E1, .hi = 0x102FB }, .{ .lo = 0x10320, .hi = 0x10323 }, .{ .lo = 0x10341, .hi = 0x10341 },
    .{ .lo = 0x1034A, .hi = 0x1034A }, .{ .lo = 0x103D1, .hi = 0x103D5 }, .{ .lo = 0x104A0, .hi = 0x104A9 }, .{ .lo = 0x10858, .hi = 0x1085F }, .{ .lo = 0x10879, .hi = 0x1087F }, .{ .lo = 0x108A7, .hi = 0x108AF }, .{ .lo = 0x108FB, .hi = 0x108FF }, .{ .lo = 0x10916, .hi = 0x1091B },
    .{ .lo = 0x109BC, .hi = 0x109BD }, .{ .lo = 0x109C0, .hi = 0x109CF }, .{ .lo = 0x109D2, .hi = 0x109FF }, .{ .lo = 0x10A40, .hi = 0x10A48 }, .{ .lo = 0x10A7D, .hi = 0x10A7E }, .{ .lo = 0x10A9D, .hi = 0x10A9F }, .{ .lo = 0x10AEB, .hi = 0x10AEF }, .{ .lo = 0x10B58, .hi = 0x10B5F },
    .{ .lo = 0x10B78, .hi = 0x10B7F }, .{ .lo = 0x10BA9, .hi = 0x10BAF }, .{ .lo = 0x10CFA, .hi = 0x10CFF }, .{ .lo = 0x10D30, .hi = 0x10D39 }, .{ .lo = 0x10D40, .hi = 0x10D49 }, .{ .lo = 0x10E60, .hi = 0x10E7E }, .{ .lo = 0x10F1D, .hi = 0x10F26 }, .{ .lo = 0x10F51, .hi = 0x10F54 },
    .{ .lo = 0x10FC5, .hi = 0x10FCB }, .{ .lo = 0x11052, .hi = 0x1106F }, .{ .lo = 0x110F0, .hi = 0x110F9 }, .{ .lo = 0x11136, .hi = 0x1113F }, .{ .lo = 0x111D0, .hi = 0x111D9 }, .{ .lo = 0x111E1, .hi = 0x111F4 }, .{ .lo = 0x112F0, .hi = 0x112F9 }, .{ .lo = 0x11450, .hi = 0x11459 },
    .{ .lo = 0x114D0, .hi = 0x114D9 }, .{ .lo = 0x11650, .hi = 0x11659 }, .{ .lo = 0x116C0, .hi = 0x116C9 }, .{ .lo = 0x116D0, .hi = 0x116E3 }, .{ .lo = 0x11730, .hi = 0x1173B }, .{ .lo = 0x118E0, .hi = 0x118F2 }, .{ .lo = 0x11950, .hi = 0x11959 }, .{ .lo = 0x11BF0, .hi = 0x11BF9 },
    .{ .lo = 0x11C50, .hi = 0x11C6C }, .{ .lo = 0x11D50, .hi = 0x11D59 }, .{ .lo = 0x11DA0, .hi = 0x11DA9 }, .{ .lo = 0x11DE0, .hi = 0x11DE9 }, .{ .lo = 0x11F50, .hi = 0x11F59 }, .{ .lo = 0x11FC0, .hi = 0x11FD4 }, .{ .lo = 0x12400, .hi = 0x1246E }, .{ .lo = 0x16130, .hi = 0x16139 },
    .{ .lo = 0x16A60, .hi = 0x16A69 }, .{ .lo = 0x16AC0, .hi = 0x16AC9 }, .{ .lo = 0x16B50, .hi = 0x16B59 }, .{ .lo = 0x16B5B, .hi = 0x16B61 }, .{ .lo = 0x16D70, .hi = 0x16D79 }, .{ .lo = 0x16E80, .hi = 0x16E96 }, .{ .lo = 0x16FF4, .hi = 0x16FF6 }, .{ .lo = 0x1CCF0, .hi = 0x1CCF9 },
    .{ .lo = 0x1D2C0, .hi = 0x1D2D3 }, .{ .lo = 0x1D2E0, .hi = 0x1D2F3 }, .{ .lo = 0x1D360, .hi = 0x1D378 }, .{ .lo = 0x1D7CE, .hi = 0x1D7FF }, .{ .lo = 0x1E140, .hi = 0x1E149 }, .{ .lo = 0x1E2F0, .hi = 0x1E2F9 }, .{ .lo = 0x1E4F0, .hi = 0x1E4F9 }, .{ .lo = 0x1E5F1, .hi = 0x1E5FA },
    .{ .lo = 0x1E8C7, .hi = 0x1E8CF }, .{ .lo = 0x1E950, .hi = 0x1E959 }, .{ .lo = 0x1EC71, .hi = 0x1ECAB }, .{ .lo = 0x1ECAD, .hi = 0x1ECAF }, .{ .lo = 0x1ECB1, .hi = 0x1ECB4 }, .{ .lo = 0x1ED01, .hi = 0x1ED2D }, .{ .lo = 0x1ED2F, .hi = 0x1ED3D }, .{ .lo = 0x1F100, .hi = 0x1F10C },
    .{ .lo = 0x1FBF0, .hi = 0x1FBF9 },
};

const unicode_letter_or_mark_ranges = [_]CpRange{
    .{ .lo = 0xAA, .hi = 0xAA }, .{ .lo = 0xB5, .hi = 0xB5 }, .{ .lo = 0xBA, .hi = 0xBA }, .{ .lo = 0xC0, .hi = 0xD6 }, .{ .lo = 0xD8, .hi = 0xF6 }, .{ .lo = 0xF8, .hi = 0x2C1 }, .{ .lo = 0x2C6, .hi = 0x2D1 }, .{ .lo = 0x2E0, .hi = 0x2E4 },
    .{ .lo = 0x2EC, .hi = 0x2EC }, .{ .lo = 0x2EE, .hi = 0x2EE }, .{ .lo = 0x300, .hi = 0x374 }, .{ .lo = 0x376, .hi = 0x377 }, .{ .lo = 0x37A, .hi = 0x37D }, .{ .lo = 0x37F, .hi = 0x37F }, .{ .lo = 0x386, .hi = 0x386 }, .{ .lo = 0x388, .hi = 0x38A },
    .{ .lo = 0x38C, .hi = 0x38C }, .{ .lo = 0x38E, .hi = 0x3A1 }, .{ .lo = 0x3A3, .hi = 0x3F5 }, .{ .lo = 0x3F7, .hi = 0x481 }, .{ .lo = 0x483, .hi = 0x52F }, .{ .lo = 0x531, .hi = 0x556 }, .{ .lo = 0x559, .hi = 0x559 }, .{ .lo = 0x560, .hi = 0x588 },
    .{ .lo = 0x591, .hi = 0x5BD }, .{ .lo = 0x5BF, .hi = 0x5BF }, .{ .lo = 0x5C1, .hi = 0x5C2 }, .{ .lo = 0x5C4, .hi = 0x5C5 }, .{ .lo = 0x5C7, .hi = 0x5C7 }, .{ .lo = 0x5D0, .hi = 0x5EA }, .{ .lo = 0x5EF, .hi = 0x5F2 }, .{ .lo = 0x610, .hi = 0x61A },
    .{ .lo = 0x620, .hi = 0x65F }, .{ .lo = 0x66E, .hi = 0x6D3 }, .{ .lo = 0x6D5, .hi = 0x6DC }, .{ .lo = 0x6DF, .hi = 0x6E8 }, .{ .lo = 0x6EA, .hi = 0x6EF }, .{ .lo = 0x6FA, .hi = 0x6FC }, .{ .lo = 0x6FF, .hi = 0x6FF }, .{ .lo = 0x710, .hi = 0x74A },
    .{ .lo = 0x74D, .hi = 0x7B1 }, .{ .lo = 0x7CA, .hi = 0x7F5 }, .{ .lo = 0x7FA, .hi = 0x7FA }, .{ .lo = 0x7FD, .hi = 0x7FD }, .{ .lo = 0x800, .hi = 0x82D }, .{ .lo = 0x840, .hi = 0x85B }, .{ .lo = 0x860, .hi = 0x86A }, .{ .lo = 0x870, .hi = 0x887 },
    .{ .lo = 0x889, .hi = 0x88F }, .{ .lo = 0x897, .hi = 0x8E1 }, .{ .lo = 0x8E3, .hi = 0x963 }, .{ .lo = 0x971, .hi = 0x983 }, .{ .lo = 0x985, .hi = 0x98C }, .{ .lo = 0x98F, .hi = 0x990 }, .{ .lo = 0x993, .hi = 0x9A8 }, .{ .lo = 0x9AA, .hi = 0x9B0 },
    .{ .lo = 0x9B2, .hi = 0x9B2 }, .{ .lo = 0x9B6, .hi = 0x9B9 }, .{ .lo = 0x9BC, .hi = 0x9C4 }, .{ .lo = 0x9C7, .hi = 0x9C8 }, .{ .lo = 0x9CB, .hi = 0x9CE }, .{ .lo = 0x9D7, .hi = 0x9D7 }, .{ .lo = 0x9DC, .hi = 0x9DD }, .{ .lo = 0x9DF, .hi = 0x9E3 },
    .{ .lo = 0x9F0, .hi = 0x9F1 }, .{ .lo = 0x9FC, .hi = 0x9FC }, .{ .lo = 0x9FE, .hi = 0x9FE }, .{ .lo = 0xA01, .hi = 0xA03 }, .{ .lo = 0xA05, .hi = 0xA0A }, .{ .lo = 0xA0F, .hi = 0xA10 }, .{ .lo = 0xA13, .hi = 0xA28 }, .{ .lo = 0xA2A, .hi = 0xA30 },
    .{ .lo = 0xA32, .hi = 0xA33 }, .{ .lo = 0xA35, .hi = 0xA36 }, .{ .lo = 0xA38, .hi = 0xA39 }, .{ .lo = 0xA3C, .hi = 0xA3C }, .{ .lo = 0xA3E, .hi = 0xA42 }, .{ .lo = 0xA47, .hi = 0xA48 }, .{ .lo = 0xA4B, .hi = 0xA4D }, .{ .lo = 0xA51, .hi = 0xA51 },
    .{ .lo = 0xA59, .hi = 0xA5C }, .{ .lo = 0xA5E, .hi = 0xA5E }, .{ .lo = 0xA70, .hi = 0xA75 }, .{ .lo = 0xA81, .hi = 0xA83 }, .{ .lo = 0xA85, .hi = 0xA8D }, .{ .lo = 0xA8F, .hi = 0xA91 }, .{ .lo = 0xA93, .hi = 0xAA8 }, .{ .lo = 0xAAA, .hi = 0xAB0 },
    .{ .lo = 0xAB2, .hi = 0xAB3 }, .{ .lo = 0xAB5, .hi = 0xAB9 }, .{ .lo = 0xABC, .hi = 0xAC5 }, .{ .lo = 0xAC7, .hi = 0xAC9 }, .{ .lo = 0xACB, .hi = 0xACD }, .{ .lo = 0xAD0, .hi = 0xAD0 }, .{ .lo = 0xAE0, .hi = 0xAE3 }, .{ .lo = 0xAF9, .hi = 0xAFF },
    .{ .lo = 0xB01, .hi = 0xB03 }, .{ .lo = 0xB05, .hi = 0xB0C }, .{ .lo = 0xB0F, .hi = 0xB10 }, .{ .lo = 0xB13, .hi = 0xB28 }, .{ .lo = 0xB2A, .hi = 0xB30 }, .{ .lo = 0xB32, .hi = 0xB33 }, .{ .lo = 0xB35, .hi = 0xB39 }, .{ .lo = 0xB3C, .hi = 0xB44 },
    .{ .lo = 0xB47, .hi = 0xB48 }, .{ .lo = 0xB4B, .hi = 0xB4D }, .{ .lo = 0xB55, .hi = 0xB57 }, .{ .lo = 0xB5C, .hi = 0xB5D }, .{ .lo = 0xB5F, .hi = 0xB63 }, .{ .lo = 0xB71, .hi = 0xB71 }, .{ .lo = 0xB82, .hi = 0xB83 }, .{ .lo = 0xB85, .hi = 0xB8A },
    .{ .lo = 0xB8E, .hi = 0xB90 }, .{ .lo = 0xB92, .hi = 0xB95 }, .{ .lo = 0xB99, .hi = 0xB9A }, .{ .lo = 0xB9C, .hi = 0xB9C }, .{ .lo = 0xB9E, .hi = 0xB9F }, .{ .lo = 0xBA3, .hi = 0xBA4 }, .{ .lo = 0xBA8, .hi = 0xBAA }, .{ .lo = 0xBAE, .hi = 0xBB9 },
    .{ .lo = 0xBBE, .hi = 0xBC2 }, .{ .lo = 0xBC6, .hi = 0xBC8 }, .{ .lo = 0xBCA, .hi = 0xBCD }, .{ .lo = 0xBD0, .hi = 0xBD0 }, .{ .lo = 0xBD7, .hi = 0xBD7 }, .{ .lo = 0xC00, .hi = 0xC0C }, .{ .lo = 0xC0E, .hi = 0xC10 }, .{ .lo = 0xC12, .hi = 0xC28 },
    .{ .lo = 0xC2A, .hi = 0xC39 }, .{ .lo = 0xC3C, .hi = 0xC44 }, .{ .lo = 0xC46, .hi = 0xC48 }, .{ .lo = 0xC4A, .hi = 0xC4D }, .{ .lo = 0xC55, .hi = 0xC56 }, .{ .lo = 0xC58, .hi = 0xC5A }, .{ .lo = 0xC5C, .hi = 0xC5D }, .{ .lo = 0xC60, .hi = 0xC63 },
    .{ .lo = 0xC80, .hi = 0xC83 }, .{ .lo = 0xC85, .hi = 0xC8C }, .{ .lo = 0xC8E, .hi = 0xC90 }, .{ .lo = 0xC92, .hi = 0xCA8 }, .{ .lo = 0xCAA, .hi = 0xCB3 }, .{ .lo = 0xCB5, .hi = 0xCB9 }, .{ .lo = 0xCBC, .hi = 0xCC4 }, .{ .lo = 0xCC6, .hi = 0xCC8 },
    .{ .lo = 0xCCA, .hi = 0xCCD }, .{ .lo = 0xCD5, .hi = 0xCD6 }, .{ .lo = 0xCDC, .hi = 0xCDE }, .{ .lo = 0xCE0, .hi = 0xCE3 }, .{ .lo = 0xCF1, .hi = 0xCF3 }, .{ .lo = 0xD00, .hi = 0xD0C }, .{ .lo = 0xD0E, .hi = 0xD10 }, .{ .lo = 0xD12, .hi = 0xD44 },
    .{ .lo = 0xD46, .hi = 0xD48 }, .{ .lo = 0xD4A, .hi = 0xD4E }, .{ .lo = 0xD54, .hi = 0xD57 }, .{ .lo = 0xD5F, .hi = 0xD63 }, .{ .lo = 0xD7A, .hi = 0xD7F }, .{ .lo = 0xD81, .hi = 0xD83 }, .{ .lo = 0xD85, .hi = 0xD96 }, .{ .lo = 0xD9A, .hi = 0xDB1 },
    .{ .lo = 0xDB3, .hi = 0xDBB }, .{ .lo = 0xDBD, .hi = 0xDBD }, .{ .lo = 0xDC0, .hi = 0xDC6 }, .{ .lo = 0xDCA, .hi = 0xDCA }, .{ .lo = 0xDCF, .hi = 0xDD4 }, .{ .lo = 0xDD6, .hi = 0xDD6 }, .{ .lo = 0xDD8, .hi = 0xDDF }, .{ .lo = 0xDF2, .hi = 0xDF3 },
    .{ .lo = 0xE01, .hi = 0xE3A }, .{ .lo = 0xE40, .hi = 0xE4E }, .{ .lo = 0xE81, .hi = 0xE82 }, .{ .lo = 0xE84, .hi = 0xE84 }, .{ .lo = 0xE86, .hi = 0xE8A }, .{ .lo = 0xE8C, .hi = 0xEA3 }, .{ .lo = 0xEA5, .hi = 0xEA5 }, .{ .lo = 0xEA7, .hi = 0xEBD },
    .{ .lo = 0xEC0, .hi = 0xEC4 }, .{ .lo = 0xEC6, .hi = 0xEC6 }, .{ .lo = 0xEC8, .hi = 0xECE }, .{ .lo = 0xEDC, .hi = 0xEDF }, .{ .lo = 0xF00, .hi = 0xF00 }, .{ .lo = 0xF18, .hi = 0xF19 }, .{ .lo = 0xF35, .hi = 0xF35 }, .{ .lo = 0xF37, .hi = 0xF37 },
    .{ .lo = 0xF39, .hi = 0xF39 }, .{ .lo = 0xF3E, .hi = 0xF47 }, .{ .lo = 0xF49, .hi = 0xF6C }, .{ .lo = 0xF71, .hi = 0xF84 }, .{ .lo = 0xF86, .hi = 0xF97 }, .{ .lo = 0xF99, .hi = 0xFBC }, .{ .lo = 0xFC6, .hi = 0xFC6 }, .{ .lo = 0x1000, .hi = 0x103F },
    .{ .lo = 0x1050, .hi = 0x108F }, .{ .lo = 0x109A, .hi = 0x109D }, .{ .lo = 0x10A0, .hi = 0x10C5 }, .{ .lo = 0x10C7, .hi = 0x10C7 }, .{ .lo = 0x10CD, .hi = 0x10CD }, .{ .lo = 0x10D0, .hi = 0x10FA }, .{ .lo = 0x10FC, .hi = 0x1248 }, .{ .lo = 0x124A, .hi = 0x124D },
    .{ .lo = 0x1250, .hi = 0x1256 }, .{ .lo = 0x1258, .hi = 0x1258 }, .{ .lo = 0x125A, .hi = 0x125D }, .{ .lo = 0x1260, .hi = 0x1288 }, .{ .lo = 0x128A, .hi = 0x128D }, .{ .lo = 0x1290, .hi = 0x12B0 }, .{ .lo = 0x12B2, .hi = 0x12B5 }, .{ .lo = 0x12B8, .hi = 0x12BE },
    .{ .lo = 0x12C0, .hi = 0x12C0 }, .{ .lo = 0x12C2, .hi = 0x12C5 }, .{ .lo = 0x12C8, .hi = 0x12D6 }, .{ .lo = 0x12D8, .hi = 0x1310 }, .{ .lo = 0x1312, .hi = 0x1315 }, .{ .lo = 0x1318, .hi = 0x135A }, .{ .lo = 0x135D, .hi = 0x135F }, .{ .lo = 0x1380, .hi = 0x138F },
    .{ .lo = 0x13A0, .hi = 0x13F5 }, .{ .lo = 0x13F8, .hi = 0x13FD }, .{ .lo = 0x1401, .hi = 0x166C }, .{ .lo = 0x166F, .hi = 0x167F }, .{ .lo = 0x1681, .hi = 0x169A }, .{ .lo = 0x16A0, .hi = 0x16EA }, .{ .lo = 0x16F1, .hi = 0x16F8 }, .{ .lo = 0x1700, .hi = 0x1715 },
    .{ .lo = 0x171F, .hi = 0x1734 }, .{ .lo = 0x1740, .hi = 0x1753 }, .{ .lo = 0x1760, .hi = 0x176C }, .{ .lo = 0x176E, .hi = 0x1770 }, .{ .lo = 0x1772, .hi = 0x1773 }, .{ .lo = 0x1780, .hi = 0x17D3 }, .{ .lo = 0x17D7, .hi = 0x17D7 }, .{ .lo = 0x17DC, .hi = 0x17DD },
    .{ .lo = 0x180B, .hi = 0x180D }, .{ .lo = 0x180F, .hi = 0x180F }, .{ .lo = 0x1820, .hi = 0x1878 }, .{ .lo = 0x1880, .hi = 0x18AA }, .{ .lo = 0x18B0, .hi = 0x18F5 }, .{ .lo = 0x1900, .hi = 0x191E }, .{ .lo = 0x1920, .hi = 0x192B }, .{ .lo = 0x1930, .hi = 0x193B },
    .{ .lo = 0x1950, .hi = 0x196D }, .{ .lo = 0x1970, .hi = 0x1974 }, .{ .lo = 0x1980, .hi = 0x19AB }, .{ .lo = 0x19B0, .hi = 0x19C9 }, .{ .lo = 0x1A00, .hi = 0x1A1B }, .{ .lo = 0x1A20, .hi = 0x1A5E }, .{ .lo = 0x1A60, .hi = 0x1A7C }, .{ .lo = 0x1A7F, .hi = 0x1A7F },
    .{ .lo = 0x1AA7, .hi = 0x1AA7 }, .{ .lo = 0x1AB0, .hi = 0x1ADD }, .{ .lo = 0x1AE0, .hi = 0x1AEB }, .{ .lo = 0x1B00, .hi = 0x1B4C }, .{ .lo = 0x1B6B, .hi = 0x1B73 }, .{ .lo = 0x1B80, .hi = 0x1BAF }, .{ .lo = 0x1BBA, .hi = 0x1BF3 }, .{ .lo = 0x1C00, .hi = 0x1C37 },
    .{ .lo = 0x1C4D, .hi = 0x1C4F }, .{ .lo = 0x1C5A, .hi = 0x1C7D }, .{ .lo = 0x1C80, .hi = 0x1C8A }, .{ .lo = 0x1C90, .hi = 0x1CBA }, .{ .lo = 0x1CBD, .hi = 0x1CBF }, .{ .lo = 0x1CD0, .hi = 0x1CD2 }, .{ .lo = 0x1CD4, .hi = 0x1CFA }, .{ .lo = 0x1D00, .hi = 0x1F15 },
    .{ .lo = 0x1F18, .hi = 0x1F1D }, .{ .lo = 0x1F20, .hi = 0x1F45 }, .{ .lo = 0x1F48, .hi = 0x1F4D }, .{ .lo = 0x1F50, .hi = 0x1F57 }, .{ .lo = 0x1F59, .hi = 0x1F59 }, .{ .lo = 0x1F5B, .hi = 0x1F5B }, .{ .lo = 0x1F5D, .hi = 0x1F5D }, .{ .lo = 0x1F5F, .hi = 0x1F7D },
    .{ .lo = 0x1F80, .hi = 0x1FB4 }, .{ .lo = 0x1FB6, .hi = 0x1FBC }, .{ .lo = 0x1FBE, .hi = 0x1FBE }, .{ .lo = 0x1FC2, .hi = 0x1FC4 }, .{ .lo = 0x1FC6, .hi = 0x1FCC }, .{ .lo = 0x1FD0, .hi = 0x1FD3 }, .{ .lo = 0x1FD6, .hi = 0x1FDB }, .{ .lo = 0x1FE0, .hi = 0x1FEC },
    .{ .lo = 0x1FF2, .hi = 0x1FF4 }, .{ .lo = 0x1FF6, .hi = 0x1FFC }, .{ .lo = 0x2071, .hi = 0x2071 }, .{ .lo = 0x207F, .hi = 0x207F }, .{ .lo = 0x2090, .hi = 0x209C }, .{ .lo = 0x20D0, .hi = 0x20F0 }, .{ .lo = 0x2102, .hi = 0x2102 }, .{ .lo = 0x2107, .hi = 0x2107 },
    .{ .lo = 0x210A, .hi = 0x2113 }, .{ .lo = 0x2115, .hi = 0x2115 }, .{ .lo = 0x2119, .hi = 0x211D }, .{ .lo = 0x2124, .hi = 0x2124 }, .{ .lo = 0x2126, .hi = 0x2126 }, .{ .lo = 0x2128, .hi = 0x2128 }, .{ .lo = 0x212A, .hi = 0x212D }, .{ .lo = 0x212F, .hi = 0x2139 },
    .{ .lo = 0x213C, .hi = 0x213F }, .{ .lo = 0x2145, .hi = 0x2149 }, .{ .lo = 0x214E, .hi = 0x214E }, .{ .lo = 0x2183, .hi = 0x2184 }, .{ .lo = 0x2C00, .hi = 0x2CE4 }, .{ .lo = 0x2CEB, .hi = 0x2CF3 }, .{ .lo = 0x2D00, .hi = 0x2D25 }, .{ .lo = 0x2D27, .hi = 0x2D27 },
    .{ .lo = 0x2D2D, .hi = 0x2D2D }, .{ .lo = 0x2D30, .hi = 0x2D67 }, .{ .lo = 0x2D6F, .hi = 0x2D6F }, .{ .lo = 0x2D7F, .hi = 0x2D96 }, .{ .lo = 0x2DA0, .hi = 0x2DA6 }, .{ .lo = 0x2DA8, .hi = 0x2DAE }, .{ .lo = 0x2DB0, .hi = 0x2DB6 }, .{ .lo = 0x2DB8, .hi = 0x2DBE },
    .{ .lo = 0x2DC0, .hi = 0x2DC6 }, .{ .lo = 0x2DC8, .hi = 0x2DCE }, .{ .lo = 0x2DD0, .hi = 0x2DD6 }, .{ .lo = 0x2DD8, .hi = 0x2DDE }, .{ .lo = 0x2DE0, .hi = 0x2DFF }, .{ .lo = 0x2E2F, .hi = 0x2E2F }, .{ .lo = 0x3005, .hi = 0x3006 }, .{ .lo = 0x302A, .hi = 0x302F },
    .{ .lo = 0x3031, .hi = 0x3035 }, .{ .lo = 0x303B, .hi = 0x303C }, .{ .lo = 0x3041, .hi = 0x3096 }, .{ .lo = 0x3099, .hi = 0x309A }, .{ .lo = 0x309D, .hi = 0x309F }, .{ .lo = 0x30A1, .hi = 0x30FA }, .{ .lo = 0x30FC, .hi = 0x30FF }, .{ .lo = 0x3105, .hi = 0x312F },
    .{ .lo = 0x3131, .hi = 0x318E }, .{ .lo = 0x31A0, .hi = 0x31BF }, .{ .lo = 0x31F0, .hi = 0x31FF }, .{ .lo = 0x3400, .hi = 0x4DBF }, .{ .lo = 0x4E00, .hi = 0xA48C }, .{ .lo = 0xA4D0, .hi = 0xA4FD }, .{ .lo = 0xA500, .hi = 0xA60C }, .{ .lo = 0xA610, .hi = 0xA61F },
    .{ .lo = 0xA62A, .hi = 0xA62B }, .{ .lo = 0xA640, .hi = 0xA672 }, .{ .lo = 0xA674, .hi = 0xA67D }, .{ .lo = 0xA67F, .hi = 0xA6E5 }, .{ .lo = 0xA6F0, .hi = 0xA6F1 }, .{ .lo = 0xA717, .hi = 0xA71F }, .{ .lo = 0xA722, .hi = 0xA788 }, .{ .lo = 0xA78B, .hi = 0xA7DC },
    .{ .lo = 0xA7F1, .hi = 0xA827 }, .{ .lo = 0xA82C, .hi = 0xA82C }, .{ .lo = 0xA840, .hi = 0xA873 }, .{ .lo = 0xA880, .hi = 0xA8C5 }, .{ .lo = 0xA8E0, .hi = 0xA8F7 }, .{ .lo = 0xA8FB, .hi = 0xA8FB }, .{ .lo = 0xA8FD, .hi = 0xA8FF }, .{ .lo = 0xA90A, .hi = 0xA92D },
    .{ .lo = 0xA930, .hi = 0xA953 }, .{ .lo = 0xA960, .hi = 0xA97C }, .{ .lo = 0xA980, .hi = 0xA9C0 }, .{ .lo = 0xA9CF, .hi = 0xA9CF }, .{ .lo = 0xA9E0, .hi = 0xA9EF }, .{ .lo = 0xA9FA, .hi = 0xA9FE }, .{ .lo = 0xAA00, .hi = 0xAA36 }, .{ .lo = 0xAA40, .hi = 0xAA4D },
    .{ .lo = 0xAA60, .hi = 0xAA76 }, .{ .lo = 0xAA7A, .hi = 0xAAC2 }, .{ .lo = 0xAADB, .hi = 0xAADD }, .{ .lo = 0xAAE0, .hi = 0xAAEF }, .{ .lo = 0xAAF2, .hi = 0xAAF6 }, .{ .lo = 0xAB01, .hi = 0xAB06 }, .{ .lo = 0xAB09, .hi = 0xAB0E }, .{ .lo = 0xAB11, .hi = 0xAB16 },
    .{ .lo = 0xAB20, .hi = 0xAB26 }, .{ .lo = 0xAB28, .hi = 0xAB2E }, .{ .lo = 0xAB30, .hi = 0xAB5A }, .{ .lo = 0xAB5C, .hi = 0xAB69 }, .{ .lo = 0xAB70, .hi = 0xABEA }, .{ .lo = 0xABEC, .hi = 0xABED }, .{ .lo = 0xAC00, .hi = 0xD7A3 }, .{ .lo = 0xD7B0, .hi = 0xD7C6 },
    .{ .lo = 0xD7CB, .hi = 0xD7FB }, .{ .lo = 0xF900, .hi = 0xFA6D }, .{ .lo = 0xFA70, .hi = 0xFAD9 }, .{ .lo = 0xFB00, .hi = 0xFB06 }, .{ .lo = 0xFB13, .hi = 0xFB17 }, .{ .lo = 0xFB1D, .hi = 0xFB28 }, .{ .lo = 0xFB2A, .hi = 0xFB36 }, .{ .lo = 0xFB38, .hi = 0xFB3C },
    .{ .lo = 0xFB3E, .hi = 0xFB3E }, .{ .lo = 0xFB40, .hi = 0xFB41 }, .{ .lo = 0xFB43, .hi = 0xFB44 }, .{ .lo = 0xFB46, .hi = 0xFBB1 }, .{ .lo = 0xFBD3, .hi = 0xFD3D }, .{ .lo = 0xFD50, .hi = 0xFD8F }, .{ .lo = 0xFD92, .hi = 0xFDC7 }, .{ .lo = 0xFDF0, .hi = 0xFDFB },
    .{ .lo = 0xFE00, .hi = 0xFE0F }, .{ .lo = 0xFE20, .hi = 0xFE2F }, .{ .lo = 0xFE70, .hi = 0xFE74 }, .{ .lo = 0xFE76, .hi = 0xFEFC }, .{ .lo = 0xFF21, .hi = 0xFF3A }, .{ .lo = 0xFF41, .hi = 0xFF5A }, .{ .lo = 0xFF66, .hi = 0xFFBE }, .{ .lo = 0xFFC2, .hi = 0xFFC7 },
    .{ .lo = 0xFFCA, .hi = 0xFFCF }, .{ .lo = 0xFFD2, .hi = 0xFFD7 }, .{ .lo = 0xFFDA, .hi = 0xFFDC }, .{ .lo = 0x10000, .hi = 0x1000B }, .{ .lo = 0x1000D, .hi = 0x10026 }, .{ .lo = 0x10028, .hi = 0x1003A }, .{ .lo = 0x1003C, .hi = 0x1003D }, .{ .lo = 0x1003F, .hi = 0x1004D },
    .{ .lo = 0x10050, .hi = 0x1005D }, .{ .lo = 0x10080, .hi = 0x100FA }, .{ .lo = 0x101FD, .hi = 0x101FD }, .{ .lo = 0x10280, .hi = 0x1029C }, .{ .lo = 0x102A0, .hi = 0x102D0 }, .{ .lo = 0x102E0, .hi = 0x102E0 }, .{ .lo = 0x10300, .hi = 0x1031F }, .{ .lo = 0x1032D, .hi = 0x10340 },
    .{ .lo = 0x10342, .hi = 0x10349 }, .{ .lo = 0x10350, .hi = 0x1037A }, .{ .lo = 0x10380, .hi = 0x1039D }, .{ .lo = 0x103A0, .hi = 0x103C3 }, .{ .lo = 0x103C8, .hi = 0x103CF }, .{ .lo = 0x10400, .hi = 0x1049D }, .{ .lo = 0x104B0, .hi = 0x104D3 }, .{ .lo = 0x104D8, .hi = 0x104FB },
    .{ .lo = 0x10500, .hi = 0x10527 }, .{ .lo = 0x10530, .hi = 0x10563 }, .{ .lo = 0x10570, .hi = 0x1057A }, .{ .lo = 0x1057C, .hi = 0x1058A }, .{ .lo = 0x1058C, .hi = 0x10592 }, .{ .lo = 0x10594, .hi = 0x10595 }, .{ .lo = 0x10597, .hi = 0x105A1 }, .{ .lo = 0x105A3, .hi = 0x105B1 },
    .{ .lo = 0x105B3, .hi = 0x105B9 }, .{ .lo = 0x105BB, .hi = 0x105BC }, .{ .lo = 0x105C0, .hi = 0x105F3 }, .{ .lo = 0x10600, .hi = 0x10736 }, .{ .lo = 0x10740, .hi = 0x10755 }, .{ .lo = 0x10760, .hi = 0x10767 }, .{ .lo = 0x10780, .hi = 0x10785 }, .{ .lo = 0x10787, .hi = 0x107B0 },
    .{ .lo = 0x107B2, .hi = 0x107BA }, .{ .lo = 0x10800, .hi = 0x10805 }, .{ .lo = 0x10808, .hi = 0x10808 }, .{ .lo = 0x1080A, .hi = 0x10835 }, .{ .lo = 0x10837, .hi = 0x10838 }, .{ .lo = 0x1083C, .hi = 0x1083C }, .{ .lo = 0x1083F, .hi = 0x10855 }, .{ .lo = 0x10860, .hi = 0x10876 },
    .{ .lo = 0x10880, .hi = 0x1089E }, .{ .lo = 0x108E0, .hi = 0x108F2 }, .{ .lo = 0x108F4, .hi = 0x108F5 }, .{ .lo = 0x10900, .hi = 0x10915 }, .{ .lo = 0x10920, .hi = 0x10939 }, .{ .lo = 0x10940, .hi = 0x10959 }, .{ .lo = 0x10980, .hi = 0x109B7 }, .{ .lo = 0x109BE, .hi = 0x109BF },
    .{ .lo = 0x10A00, .hi = 0x10A03 }, .{ .lo = 0x10A05, .hi = 0x10A06 }, .{ .lo = 0x10A0C, .hi = 0x10A13 }, .{ .lo = 0x10A15, .hi = 0x10A17 }, .{ .lo = 0x10A19, .hi = 0x10A35 }, .{ .lo = 0x10A38, .hi = 0x10A3A }, .{ .lo = 0x10A3F, .hi = 0x10A3F }, .{ .lo = 0x10A60, .hi = 0x10A7C },
    .{ .lo = 0x10A80, .hi = 0x10A9C }, .{ .lo = 0x10AC0, .hi = 0x10AC7 }, .{ .lo = 0x10AC9, .hi = 0x10AE6 }, .{ .lo = 0x10B00, .hi = 0x10B35 }, .{ .lo = 0x10B40, .hi = 0x10B55 }, .{ .lo = 0x10B60, .hi = 0x10B72 }, .{ .lo = 0x10B80, .hi = 0x10B91 }, .{ .lo = 0x10C00, .hi = 0x10C48 },
    .{ .lo = 0x10C80, .hi = 0x10CB2 }, .{ .lo = 0x10CC0, .hi = 0x10CF2 }, .{ .lo = 0x10D00, .hi = 0x10D27 }, .{ .lo = 0x10D4A, .hi = 0x10D65 }, .{ .lo = 0x10D69, .hi = 0x10D6D }, .{ .lo = 0x10D6F, .hi = 0x10D85 }, .{ .lo = 0x10E80, .hi = 0x10EA9 }, .{ .lo = 0x10EAB, .hi = 0x10EAC },
    .{ .lo = 0x10EB0, .hi = 0x10EB1 }, .{ .lo = 0x10EC2, .hi = 0x10EC7 }, .{ .lo = 0x10EFA, .hi = 0x10F1C }, .{ .lo = 0x10F27, .hi = 0x10F27 }, .{ .lo = 0x10F30, .hi = 0x10F50 }, .{ .lo = 0x10F70, .hi = 0x10F85 }, .{ .lo = 0x10FB0, .hi = 0x10FC4 }, .{ .lo = 0x10FE0, .hi = 0x10FF6 },
    .{ .lo = 0x11000, .hi = 0x11046 }, .{ .lo = 0x11070, .hi = 0x11075 }, .{ .lo = 0x1107F, .hi = 0x110BA }, .{ .lo = 0x110C2, .hi = 0x110C2 }, .{ .lo = 0x110D0, .hi = 0x110E8 }, .{ .lo = 0x11100, .hi = 0x11134 }, .{ .lo = 0x11144, .hi = 0x11147 }, .{ .lo = 0x11150, .hi = 0x11173 },
    .{ .lo = 0x11176, .hi = 0x11176 }, .{ .lo = 0x11180, .hi = 0x111C4 }, .{ .lo = 0x111C9, .hi = 0x111CC }, .{ .lo = 0x111CE, .hi = 0x111CF }, .{ .lo = 0x111DA, .hi = 0x111DA }, .{ .lo = 0x111DC, .hi = 0x111DC }, .{ .lo = 0x11200, .hi = 0x11211 }, .{ .lo = 0x11213, .hi = 0x11237 },
    .{ .lo = 0x1123E, .hi = 0x11241 }, .{ .lo = 0x11280, .hi = 0x11286 }, .{ .lo = 0x11288, .hi = 0x11288 }, .{ .lo = 0x1128A, .hi = 0x1128D }, .{ .lo = 0x1128F, .hi = 0x1129D }, .{ .lo = 0x1129F, .hi = 0x112A8 }, .{ .lo = 0x112B0, .hi = 0x112EA }, .{ .lo = 0x11300, .hi = 0x11303 },
    .{ .lo = 0x11305, .hi = 0x1130C }, .{ .lo = 0x1130F, .hi = 0x11310 }, .{ .lo = 0x11313, .hi = 0x11328 }, .{ .lo = 0x1132A, .hi = 0x11330 }, .{ .lo = 0x11332, .hi = 0x11333 }, .{ .lo = 0x11335, .hi = 0x11339 }, .{ .lo = 0x1133B, .hi = 0x11344 }, .{ .lo = 0x11347, .hi = 0x11348 },
    .{ .lo = 0x1134B, .hi = 0x1134D }, .{ .lo = 0x11350, .hi = 0x11350 }, .{ .lo = 0x11357, .hi = 0x11357 }, .{ .lo = 0x1135D, .hi = 0x11363 }, .{ .lo = 0x11366, .hi = 0x1136C }, .{ .lo = 0x11370, .hi = 0x11374 }, .{ .lo = 0x11380, .hi = 0x11389 }, .{ .lo = 0x1138B, .hi = 0x1138B },
    .{ .lo = 0x1138E, .hi = 0x1138E }, .{ .lo = 0x11390, .hi = 0x113B5 }, .{ .lo = 0x113B7, .hi = 0x113C0 }, .{ .lo = 0x113C2, .hi = 0x113C2 }, .{ .lo = 0x113C5, .hi = 0x113C5 }, .{ .lo = 0x113C7, .hi = 0x113CA }, .{ .lo = 0x113CC, .hi = 0x113D3 }, .{ .lo = 0x113E1, .hi = 0x113E2 },
    .{ .lo = 0x11400, .hi = 0x1144A }, .{ .lo = 0x1145E, .hi = 0x11461 }, .{ .lo = 0x11480, .hi = 0x114C5 }, .{ .lo = 0x114C7, .hi = 0x114C7 }, .{ .lo = 0x11580, .hi = 0x115B5 }, .{ .lo = 0x115B8, .hi = 0x115C0 }, .{ .lo = 0x115D8, .hi = 0x115DD }, .{ .lo = 0x11600, .hi = 0x11640 },
    .{ .lo = 0x11644, .hi = 0x11644 }, .{ .lo = 0x11680, .hi = 0x116B8 }, .{ .lo = 0x11700, .hi = 0x1171A }, .{ .lo = 0x1171D, .hi = 0x1172B }, .{ .lo = 0x11740, .hi = 0x11746 }, .{ .lo = 0x11800, .hi = 0x1183A }, .{ .lo = 0x118A0, .hi = 0x118DF }, .{ .lo = 0x118FF, .hi = 0x11906 },
    .{ .lo = 0x11909, .hi = 0x11909 }, .{ .lo = 0x1190C, .hi = 0x11913 }, .{ .lo = 0x11915, .hi = 0x11916 }, .{ .lo = 0x11918, .hi = 0x11935 }, .{ .lo = 0x11937, .hi = 0x11938 }, .{ .lo = 0x1193B, .hi = 0x11943 }, .{ .lo = 0x119A0, .hi = 0x119A7 }, .{ .lo = 0x119AA, .hi = 0x119D7 },
    .{ .lo = 0x119DA, .hi = 0x119E1 }, .{ .lo = 0x119E3, .hi = 0x119E4 }, .{ .lo = 0x11A00, .hi = 0x11A3E }, .{ .lo = 0x11A47, .hi = 0x11A47 }, .{ .lo = 0x11A50, .hi = 0x11A99 }, .{ .lo = 0x11A9D, .hi = 0x11A9D }, .{ .lo = 0x11AB0, .hi = 0x11AF8 }, .{ .lo = 0x11B60, .hi = 0x11B67 },
    .{ .lo = 0x11BC0, .hi = 0x11BE0 }, .{ .lo = 0x11C00, .hi = 0x11C08 }, .{ .lo = 0x11C0A, .hi = 0x11C36 }, .{ .lo = 0x11C38, .hi = 0x11C40 }, .{ .lo = 0x11C72, .hi = 0x11C8F }, .{ .lo = 0x11C92, .hi = 0x11CA7 }, .{ .lo = 0x11CA9, .hi = 0x11CB6 }, .{ .lo = 0x11D00, .hi = 0x11D06 },
    .{ .lo = 0x11D08, .hi = 0x11D09 }, .{ .lo = 0x11D0B, .hi = 0x11D36 }, .{ .lo = 0x11D3A, .hi = 0x11D3A }, .{ .lo = 0x11D3C, .hi = 0x11D3D }, .{ .lo = 0x11D3F, .hi = 0x11D47 }, .{ .lo = 0x11D60, .hi = 0x11D65 }, .{ .lo = 0x11D67, .hi = 0x11D68 }, .{ .lo = 0x11D6A, .hi = 0x11D8E },
    .{ .lo = 0x11D90, .hi = 0x11D91 }, .{ .lo = 0x11D93, .hi = 0x11D98 }, .{ .lo = 0x11DB0, .hi = 0x11DDB }, .{ .lo = 0x11EE0, .hi = 0x11EF6 }, .{ .lo = 0x11F00, .hi = 0x11F10 }, .{ .lo = 0x11F12, .hi = 0x11F3A }, .{ .lo = 0x11F3E, .hi = 0x11F42 }, .{ .lo = 0x11F5A, .hi = 0x11F5A },
    .{ .lo = 0x11FB0, .hi = 0x11FB0 }, .{ .lo = 0x12000, .hi = 0x12399 }, .{ .lo = 0x12480, .hi = 0x12543 }, .{ .lo = 0x12F90, .hi = 0x12FF0 }, .{ .lo = 0x13000, .hi = 0x1342F }, .{ .lo = 0x13440, .hi = 0x13455 }, .{ .lo = 0x13460, .hi = 0x143FA }, .{ .lo = 0x14400, .hi = 0x14646 },
    .{ .lo = 0x16100, .hi = 0x1612F }, .{ .lo = 0x16800, .hi = 0x16A38 }, .{ .lo = 0x16A40, .hi = 0x16A5E }, .{ .lo = 0x16A70, .hi = 0x16ABE }, .{ .lo = 0x16AD0, .hi = 0x16AED }, .{ .lo = 0x16AF0, .hi = 0x16AF4 }, .{ .lo = 0x16B00, .hi = 0x16B36 }, .{ .lo = 0x16B40, .hi = 0x16B43 },
    .{ .lo = 0x16B63, .hi = 0x16B77 }, .{ .lo = 0x16B7D, .hi = 0x16B8F }, .{ .lo = 0x16D40, .hi = 0x16D6C }, .{ .lo = 0x16E40, .hi = 0x16E7F }, .{ .lo = 0x16EA0, .hi = 0x16EB8 }, .{ .lo = 0x16EBB, .hi = 0x16ED3 }, .{ .lo = 0x16F00, .hi = 0x16F4A }, .{ .lo = 0x16F4F, .hi = 0x16F87 },
    .{ .lo = 0x16F8F, .hi = 0x16F9F }, .{ .lo = 0x16FE0, .hi = 0x16FE1 }, .{ .lo = 0x16FE3, .hi = 0x16FE4 }, .{ .lo = 0x16FF0, .hi = 0x16FF3 }, .{ .lo = 0x17000, .hi = 0x18CD5 }, .{ .lo = 0x18CFF, .hi = 0x18D1E }, .{ .lo = 0x18D80, .hi = 0x18DF2 }, .{ .lo = 0x1AFF0, .hi = 0x1AFF3 },
    .{ .lo = 0x1AFF5, .hi = 0x1AFFB }, .{ .lo = 0x1AFFD, .hi = 0x1AFFE }, .{ .lo = 0x1B000, .hi = 0x1B122 }, .{ .lo = 0x1B132, .hi = 0x1B132 }, .{ .lo = 0x1B150, .hi = 0x1B152 }, .{ .lo = 0x1B155, .hi = 0x1B155 }, .{ .lo = 0x1B164, .hi = 0x1B167 }, .{ .lo = 0x1B170, .hi = 0x1B2FB },
    .{ .lo = 0x1BC00, .hi = 0x1BC6A }, .{ .lo = 0x1BC70, .hi = 0x1BC7C }, .{ .lo = 0x1BC80, .hi = 0x1BC88 }, .{ .lo = 0x1BC90, .hi = 0x1BC99 }, .{ .lo = 0x1BC9D, .hi = 0x1BC9E }, .{ .lo = 0x1CF00, .hi = 0x1CF2D }, .{ .lo = 0x1CF30, .hi = 0x1CF46 }, .{ .lo = 0x1D165, .hi = 0x1D169 },
    .{ .lo = 0x1D16D, .hi = 0x1D172 }, .{ .lo = 0x1D17B, .hi = 0x1D182 }, .{ .lo = 0x1D185, .hi = 0x1D18B }, .{ .lo = 0x1D1AA, .hi = 0x1D1AD }, .{ .lo = 0x1D242, .hi = 0x1D244 }, .{ .lo = 0x1D400, .hi = 0x1D454 }, .{ .lo = 0x1D456, .hi = 0x1D49C }, .{ .lo = 0x1D49E, .hi = 0x1D49F },
    .{ .lo = 0x1D4A2, .hi = 0x1D4A2 }, .{ .lo = 0x1D4A5, .hi = 0x1D4A6 }, .{ .lo = 0x1D4A9, .hi = 0x1D4AC }, .{ .lo = 0x1D4AE, .hi = 0x1D4B9 }, .{ .lo = 0x1D4BB, .hi = 0x1D4BB }, .{ .lo = 0x1D4BD, .hi = 0x1D4C3 }, .{ .lo = 0x1D4C5, .hi = 0x1D505 }, .{ .lo = 0x1D507, .hi = 0x1D50A },
    .{ .lo = 0x1D50D, .hi = 0x1D514 }, .{ .lo = 0x1D516, .hi = 0x1D51C }, .{ .lo = 0x1D51E, .hi = 0x1D539 }, .{ .lo = 0x1D53B, .hi = 0x1D53E }, .{ .lo = 0x1D540, .hi = 0x1D544 }, .{ .lo = 0x1D546, .hi = 0x1D546 }, .{ .lo = 0x1D54A, .hi = 0x1D550 }, .{ .lo = 0x1D552, .hi = 0x1D6A5 },
    .{ .lo = 0x1D6A8, .hi = 0x1D6C0 }, .{ .lo = 0x1D6C2, .hi = 0x1D6DA }, .{ .lo = 0x1D6DC, .hi = 0x1D6FA }, .{ .lo = 0x1D6FC, .hi = 0x1D714 }, .{ .lo = 0x1D716, .hi = 0x1D734 }, .{ .lo = 0x1D736, .hi = 0x1D74E }, .{ .lo = 0x1D750, .hi = 0x1D76E }, .{ .lo = 0x1D770, .hi = 0x1D788 },
    .{ .lo = 0x1D78A, .hi = 0x1D7A8 }, .{ .lo = 0x1D7AA, .hi = 0x1D7C2 }, .{ .lo = 0x1D7C4, .hi = 0x1D7CB }, .{ .lo = 0x1DA00, .hi = 0x1DA36 }, .{ .lo = 0x1DA3B, .hi = 0x1DA6C }, .{ .lo = 0x1DA75, .hi = 0x1DA75 }, .{ .lo = 0x1DA84, .hi = 0x1DA84 }, .{ .lo = 0x1DA9B, .hi = 0x1DA9F },
    .{ .lo = 0x1DAA1, .hi = 0x1DAAF }, .{ .lo = 0x1DF00, .hi = 0x1DF1E }, .{ .lo = 0x1DF25, .hi = 0x1DF2A }, .{ .lo = 0x1E000, .hi = 0x1E006 }, .{ .lo = 0x1E008, .hi = 0x1E018 }, .{ .lo = 0x1E01B, .hi = 0x1E021 }, .{ .lo = 0x1E023, .hi = 0x1E024 }, .{ .lo = 0x1E026, .hi = 0x1E02A },
    .{ .lo = 0x1E030, .hi = 0x1E06D }, .{ .lo = 0x1E08F, .hi = 0x1E08F }, .{ .lo = 0x1E100, .hi = 0x1E12C }, .{ .lo = 0x1E130, .hi = 0x1E13D }, .{ .lo = 0x1E14E, .hi = 0x1E14E }, .{ .lo = 0x1E290, .hi = 0x1E2AE }, .{ .lo = 0x1E2C0, .hi = 0x1E2EF }, .{ .lo = 0x1E4D0, .hi = 0x1E4EF },
    .{ .lo = 0x1E5D0, .hi = 0x1E5F0 }, .{ .lo = 0x1E6C0, .hi = 0x1E6DE }, .{ .lo = 0x1E6E0, .hi = 0x1E6F5 }, .{ .lo = 0x1E6FE, .hi = 0x1E6FF }, .{ .lo = 0x1E7E0, .hi = 0x1E7E6 }, .{ .lo = 0x1E7E8, .hi = 0x1E7EB }, .{ .lo = 0x1E7ED, .hi = 0x1E7EE }, .{ .lo = 0x1E7F0, .hi = 0x1E7FE },
    .{ .lo = 0x1E800, .hi = 0x1E8C4 }, .{ .lo = 0x1E8D0, .hi = 0x1E8D6 }, .{ .lo = 0x1E900, .hi = 0x1E94B }, .{ .lo = 0x1EE00, .hi = 0x1EE03 }, .{ .lo = 0x1EE05, .hi = 0x1EE1F }, .{ .lo = 0x1EE21, .hi = 0x1EE22 }, .{ .lo = 0x1EE24, .hi = 0x1EE24 }, .{ .lo = 0x1EE27, .hi = 0x1EE27 },
    .{ .lo = 0x1EE29, .hi = 0x1EE32 }, .{ .lo = 0x1EE34, .hi = 0x1EE37 }, .{ .lo = 0x1EE39, .hi = 0x1EE39 }, .{ .lo = 0x1EE3B, .hi = 0x1EE3B }, .{ .lo = 0x1EE42, .hi = 0x1EE42 }, .{ .lo = 0x1EE47, .hi = 0x1EE47 }, .{ .lo = 0x1EE49, .hi = 0x1EE49 }, .{ .lo = 0x1EE4B, .hi = 0x1EE4B },
    .{ .lo = 0x1EE4D, .hi = 0x1EE4F }, .{ .lo = 0x1EE51, .hi = 0x1EE52 }, .{ .lo = 0x1EE54, .hi = 0x1EE54 }, .{ .lo = 0x1EE57, .hi = 0x1EE57 }, .{ .lo = 0x1EE59, .hi = 0x1EE59 }, .{ .lo = 0x1EE5B, .hi = 0x1EE5B }, .{ .lo = 0x1EE5D, .hi = 0x1EE5D }, .{ .lo = 0x1EE5F, .hi = 0x1EE5F },
    .{ .lo = 0x1EE61, .hi = 0x1EE62 }, .{ .lo = 0x1EE64, .hi = 0x1EE64 }, .{ .lo = 0x1EE67, .hi = 0x1EE6A }, .{ .lo = 0x1EE6C, .hi = 0x1EE72 }, .{ .lo = 0x1EE74, .hi = 0x1EE77 }, .{ .lo = 0x1EE79, .hi = 0x1EE7C }, .{ .lo = 0x1EE7E, .hi = 0x1EE7E }, .{ .lo = 0x1EE80, .hi = 0x1EE89 },
    .{ .lo = 0x1EE8B, .hi = 0x1EE9B }, .{ .lo = 0x1EEA1, .hi = 0x1EEA3 }, .{ .lo = 0x1EEA5, .hi = 0x1EEA9 }, .{ .lo = 0x1EEAB, .hi = 0x1EEBB }, .{ .lo = 0x20000, .hi = 0x2A6DF }, .{ .lo = 0x2A700, .hi = 0x2B81D }, .{ .lo = 0x2B820, .hi = 0x2CEAD }, .{ .lo = 0x2CEB0, .hi = 0x2EBE0 },
    .{ .lo = 0x2EBF0, .hi = 0x2EE5D }, .{ .lo = 0x2F800, .hi = 0x2FA1D }, .{ .lo = 0x30000, .hi = 0x3134A }, .{ .lo = 0x31350, .hi = 0x33479 }, .{ .lo = 0xE0100, .hi = 0xE01EF },
};

fn isUnicodeNumber(cp: u21) bool {
    if (cp < 0x80) return cp >= '0' and cp <= '9';
    return inCpRanges(cp, &unicode_number_ranges);
}

fn isCjkOrKana(cp: u21) bool {
    return (cp >= 0x4E00 and cp <= 0x9FA5) or (cp >= 0x3040 and cp <= 0x309F) or (cp >= 0x30A0 and cp <= 0x30FF);
}

const unicode_letter_ranges = [_]CpRange{
    .{ .lo = 0xAA, .hi = 0xAA }, .{ .lo = 0xB5, .hi = 0xB5 }, .{ .lo = 0xBA, .hi = 0xBA }, .{ .lo = 0xC0, .hi = 0xD6 }, .{ .lo = 0xD8, .hi = 0xF6 }, .{ .lo = 0xF8, .hi = 0x2C1 }, .{ .lo = 0x2C6, .hi = 0x2D1 }, .{ .lo = 0x2E0, .hi = 0x2E4 },
    .{ .lo = 0x2EC, .hi = 0x2EC }, .{ .lo = 0x2EE, .hi = 0x2EE }, .{ .lo = 0x370, .hi = 0x374 }, .{ .lo = 0x376, .hi = 0x377 }, .{ .lo = 0x37A, .hi = 0x37D }, .{ .lo = 0x37F, .hi = 0x37F }, .{ .lo = 0x386, .hi = 0x386 }, .{ .lo = 0x388, .hi = 0x38A },
    .{ .lo = 0x38C, .hi = 0x38C }, .{ .lo = 0x38E, .hi = 0x3A1 }, .{ .lo = 0x3A3, .hi = 0x3F5 }, .{ .lo = 0x3F7, .hi = 0x481 }, .{ .lo = 0x48A, .hi = 0x52F }, .{ .lo = 0x531, .hi = 0x556 }, .{ .lo = 0x559, .hi = 0x559 }, .{ .lo = 0x560, .hi = 0x588 },
    .{ .lo = 0x5D0, .hi = 0x5EA }, .{ .lo = 0x5EF, .hi = 0x5F2 }, .{ .lo = 0x620, .hi = 0x64A }, .{ .lo = 0x66E, .hi = 0x66F }, .{ .lo = 0x671, .hi = 0x6D3 }, .{ .lo = 0x6D5, .hi = 0x6D5 }, .{ .lo = 0x6E5, .hi = 0x6E6 }, .{ .lo = 0x6EE, .hi = 0x6EF },
    .{ .lo = 0x6FA, .hi = 0x6FC }, .{ .lo = 0x6FF, .hi = 0x6FF }, .{ .lo = 0x710, .hi = 0x710 }, .{ .lo = 0x712, .hi = 0x72F }, .{ .lo = 0x74D, .hi = 0x7A5 }, .{ .lo = 0x7B1, .hi = 0x7B1 }, .{ .lo = 0x7CA, .hi = 0x7EA }, .{ .lo = 0x7F4, .hi = 0x7F5 },
    .{ .lo = 0x7FA, .hi = 0x7FA }, .{ .lo = 0x800, .hi = 0x815 }, .{ .lo = 0x81A, .hi = 0x81A }, .{ .lo = 0x824, .hi = 0x824 }, .{ .lo = 0x828, .hi = 0x828 }, .{ .lo = 0x840, .hi = 0x858 }, .{ .lo = 0x860, .hi = 0x86A }, .{ .lo = 0x870, .hi = 0x887 },
    .{ .lo = 0x889, .hi = 0x88F }, .{ .lo = 0x8A0, .hi = 0x8C9 }, .{ .lo = 0x904, .hi = 0x939 }, .{ .lo = 0x93D, .hi = 0x93D }, .{ .lo = 0x950, .hi = 0x950 }, .{ .lo = 0x958, .hi = 0x961 }, .{ .lo = 0x971, .hi = 0x980 }, .{ .lo = 0x985, .hi = 0x98C },
    .{ .lo = 0x98F, .hi = 0x990 }, .{ .lo = 0x993, .hi = 0x9A8 }, .{ .lo = 0x9AA, .hi = 0x9B0 }, .{ .lo = 0x9B2, .hi = 0x9B2 }, .{ .lo = 0x9B6, .hi = 0x9B9 }, .{ .lo = 0x9BD, .hi = 0x9BD }, .{ .lo = 0x9CE, .hi = 0x9CE }, .{ .lo = 0x9DC, .hi = 0x9DD },
    .{ .lo = 0x9DF, .hi = 0x9E1 }, .{ .lo = 0x9F0, .hi = 0x9F1 }, .{ .lo = 0x9FC, .hi = 0x9FC }, .{ .lo = 0xA05, .hi = 0xA0A }, .{ .lo = 0xA0F, .hi = 0xA10 }, .{ .lo = 0xA13, .hi = 0xA28 }, .{ .lo = 0xA2A, .hi = 0xA30 }, .{ .lo = 0xA32, .hi = 0xA33 },
    .{ .lo = 0xA35, .hi = 0xA36 }, .{ .lo = 0xA38, .hi = 0xA39 }, .{ .lo = 0xA59, .hi = 0xA5C }, .{ .lo = 0xA5E, .hi = 0xA5E }, .{ .lo = 0xA72, .hi = 0xA74 }, .{ .lo = 0xA85, .hi = 0xA8D }, .{ .lo = 0xA8F, .hi = 0xA91 }, .{ .lo = 0xA93, .hi = 0xAA8 },
    .{ .lo = 0xAAA, .hi = 0xAB0 }, .{ .lo = 0xAB2, .hi = 0xAB3 }, .{ .lo = 0xAB5, .hi = 0xAB9 }, .{ .lo = 0xABD, .hi = 0xABD }, .{ .lo = 0xAD0, .hi = 0xAD0 }, .{ .lo = 0xAE0, .hi = 0xAE1 }, .{ .lo = 0xAF9, .hi = 0xAF9 }, .{ .lo = 0xB05, .hi = 0xB0C },
    .{ .lo = 0xB0F, .hi = 0xB10 }, .{ .lo = 0xB13, .hi = 0xB28 }, .{ .lo = 0xB2A, .hi = 0xB30 }, .{ .lo = 0xB32, .hi = 0xB33 }, .{ .lo = 0xB35, .hi = 0xB39 }, .{ .lo = 0xB3D, .hi = 0xB3D }, .{ .lo = 0xB5C, .hi = 0xB5D }, .{ .lo = 0xB5F, .hi = 0xB61 },
    .{ .lo = 0xB71, .hi = 0xB71 }, .{ .lo = 0xB83, .hi = 0xB83 }, .{ .lo = 0xB85, .hi = 0xB8A }, .{ .lo = 0xB8E, .hi = 0xB90 }, .{ .lo = 0xB92, .hi = 0xB95 }, .{ .lo = 0xB99, .hi = 0xB9A }, .{ .lo = 0xB9C, .hi = 0xB9C }, .{ .lo = 0xB9E, .hi = 0xB9F },
    .{ .lo = 0xBA3, .hi = 0xBA4 }, .{ .lo = 0xBA8, .hi = 0xBAA }, .{ .lo = 0xBAE, .hi = 0xBB9 }, .{ .lo = 0xBD0, .hi = 0xBD0 }, .{ .lo = 0xC05, .hi = 0xC0C }, .{ .lo = 0xC0E, .hi = 0xC10 }, .{ .lo = 0xC12, .hi = 0xC28 }, .{ .lo = 0xC2A, .hi = 0xC39 },
    .{ .lo = 0xC3D, .hi = 0xC3D }, .{ .lo = 0xC58, .hi = 0xC5A }, .{ .lo = 0xC5C, .hi = 0xC5D }, .{ .lo = 0xC60, .hi = 0xC61 }, .{ .lo = 0xC80, .hi = 0xC80 }, .{ .lo = 0xC85, .hi = 0xC8C }, .{ .lo = 0xC8E, .hi = 0xC90 }, .{ .lo = 0xC92, .hi = 0xCA8 },
    .{ .lo = 0xCAA, .hi = 0xCB3 }, .{ .lo = 0xCB5, .hi = 0xCB9 }, .{ .lo = 0xCBD, .hi = 0xCBD }, .{ .lo = 0xCDC, .hi = 0xCDE }, .{ .lo = 0xCE0, .hi = 0xCE1 }, .{ .lo = 0xCF1, .hi = 0xCF2 }, .{ .lo = 0xD04, .hi = 0xD0C }, .{ .lo = 0xD0E, .hi = 0xD10 },
    .{ .lo = 0xD12, .hi = 0xD3A }, .{ .lo = 0xD3D, .hi = 0xD3D }, .{ .lo = 0xD4E, .hi = 0xD4E }, .{ .lo = 0xD54, .hi = 0xD56 }, .{ .lo = 0xD5F, .hi = 0xD61 }, .{ .lo = 0xD7A, .hi = 0xD7F }, .{ .lo = 0xD85, .hi = 0xD96 }, .{ .lo = 0xD9A, .hi = 0xDB1 },
    .{ .lo = 0xDB3, .hi = 0xDBB }, .{ .lo = 0xDBD, .hi = 0xDBD }, .{ .lo = 0xDC0, .hi = 0xDC6 }, .{ .lo = 0xE01, .hi = 0xE30 }, .{ .lo = 0xE32, .hi = 0xE33 }, .{ .lo = 0xE40, .hi = 0xE46 }, .{ .lo = 0xE81, .hi = 0xE82 }, .{ .lo = 0xE84, .hi = 0xE84 },
    .{ .lo = 0xE86, .hi = 0xE8A }, .{ .lo = 0xE8C, .hi = 0xEA3 }, .{ .lo = 0xEA5, .hi = 0xEA5 }, .{ .lo = 0xEA7, .hi = 0xEB0 }, .{ .lo = 0xEB2, .hi = 0xEB3 }, .{ .lo = 0xEBD, .hi = 0xEBD }, .{ .lo = 0xEC0, .hi = 0xEC4 }, .{ .lo = 0xEC6, .hi = 0xEC6 },
    .{ .lo = 0xEDC, .hi = 0xEDF }, .{ .lo = 0xF00, .hi = 0xF00 }, .{ .lo = 0xF40, .hi = 0xF47 }, .{ .lo = 0xF49, .hi = 0xF6C }, .{ .lo = 0xF88, .hi = 0xF8C }, .{ .lo = 0x1000, .hi = 0x102A }, .{ .lo = 0x103F, .hi = 0x103F }, .{ .lo = 0x1050, .hi = 0x1055 },
    .{ .lo = 0x105A, .hi = 0x105D }, .{ .lo = 0x1061, .hi = 0x1061 }, .{ .lo = 0x1065, .hi = 0x1066 }, .{ .lo = 0x106E, .hi = 0x1070 }, .{ .lo = 0x1075, .hi = 0x1081 }, .{ .lo = 0x108E, .hi = 0x108E }, .{ .lo = 0x10A0, .hi = 0x10C5 }, .{ .lo = 0x10C7, .hi = 0x10C7 },
    .{ .lo = 0x10CD, .hi = 0x10CD }, .{ .lo = 0x10D0, .hi = 0x10FA }, .{ .lo = 0x10FC, .hi = 0x1248 }, .{ .lo = 0x124A, .hi = 0x124D }, .{ .lo = 0x1250, .hi = 0x1256 }, .{ .lo = 0x1258, .hi = 0x1258 }, .{ .lo = 0x125A, .hi = 0x125D }, .{ .lo = 0x1260, .hi = 0x1288 },
    .{ .lo = 0x128A, .hi = 0x128D }, .{ .lo = 0x1290, .hi = 0x12B0 }, .{ .lo = 0x12B2, .hi = 0x12B5 }, .{ .lo = 0x12B8, .hi = 0x12BE }, .{ .lo = 0x12C0, .hi = 0x12C0 }, .{ .lo = 0x12C2, .hi = 0x12C5 }, .{ .lo = 0x12C8, .hi = 0x12D6 }, .{ .lo = 0x12D8, .hi = 0x1310 },
    .{ .lo = 0x1312, .hi = 0x1315 }, .{ .lo = 0x1318, .hi = 0x135A }, .{ .lo = 0x1380, .hi = 0x138F }, .{ .lo = 0x13A0, .hi = 0x13F5 }, .{ .lo = 0x13F8, .hi = 0x13FD }, .{ .lo = 0x1401, .hi = 0x166C }, .{ .lo = 0x166F, .hi = 0x167F }, .{ .lo = 0x1681, .hi = 0x169A },
    .{ .lo = 0x16A0, .hi = 0x16EA }, .{ .lo = 0x16F1, .hi = 0x16F8 }, .{ .lo = 0x1700, .hi = 0x1711 }, .{ .lo = 0x171F, .hi = 0x1731 }, .{ .lo = 0x1740, .hi = 0x1751 }, .{ .lo = 0x1760, .hi = 0x176C }, .{ .lo = 0x176E, .hi = 0x1770 }, .{ .lo = 0x1780, .hi = 0x17B3 },
    .{ .lo = 0x17D7, .hi = 0x17D7 }, .{ .lo = 0x17DC, .hi = 0x17DC }, .{ .lo = 0x1820, .hi = 0x1878 }, .{ .lo = 0x1880, .hi = 0x1884 }, .{ .lo = 0x1887, .hi = 0x18A8 }, .{ .lo = 0x18AA, .hi = 0x18AA }, .{ .lo = 0x18B0, .hi = 0x18F5 }, .{ .lo = 0x1900, .hi = 0x191E },
    .{ .lo = 0x1950, .hi = 0x196D }, .{ .lo = 0x1970, .hi = 0x1974 }, .{ .lo = 0x1980, .hi = 0x19AB }, .{ .lo = 0x19B0, .hi = 0x19C9 }, .{ .lo = 0x1A00, .hi = 0x1A16 }, .{ .lo = 0x1A20, .hi = 0x1A54 }, .{ .lo = 0x1AA7, .hi = 0x1AA7 }, .{ .lo = 0x1B05, .hi = 0x1B33 },
    .{ .lo = 0x1B45, .hi = 0x1B4C }, .{ .lo = 0x1B83, .hi = 0x1BA0 }, .{ .lo = 0x1BAE, .hi = 0x1BAF }, .{ .lo = 0x1BBA, .hi = 0x1BE5 }, .{ .lo = 0x1C00, .hi = 0x1C23 }, .{ .lo = 0x1C4D, .hi = 0x1C4F }, .{ .lo = 0x1C5A, .hi = 0x1C7D }, .{ .lo = 0x1C80, .hi = 0x1C8A },
    .{ .lo = 0x1C90, .hi = 0x1CBA }, .{ .lo = 0x1CBD, .hi = 0x1CBF }, .{ .lo = 0x1CE9, .hi = 0x1CEC }, .{ .lo = 0x1CEE, .hi = 0x1CF3 }, .{ .lo = 0x1CF5, .hi = 0x1CF6 }, .{ .lo = 0x1CFA, .hi = 0x1CFA }, .{ .lo = 0x1D00, .hi = 0x1DBF }, .{ .lo = 0x1E00, .hi = 0x1F15 },
    .{ .lo = 0x1F18, .hi = 0x1F1D }, .{ .lo = 0x1F20, .hi = 0x1F45 }, .{ .lo = 0x1F48, .hi = 0x1F4D }, .{ .lo = 0x1F50, .hi = 0x1F57 }, .{ .lo = 0x1F59, .hi = 0x1F59 }, .{ .lo = 0x1F5B, .hi = 0x1F5B }, .{ .lo = 0x1F5D, .hi = 0x1F5D }, .{ .lo = 0x1F5F, .hi = 0x1F7D },
    .{ .lo = 0x1F80, .hi = 0x1FB4 }, .{ .lo = 0x1FB6, .hi = 0x1FBC }, .{ .lo = 0x1FBE, .hi = 0x1FBE }, .{ .lo = 0x1FC2, .hi = 0x1FC4 }, .{ .lo = 0x1FC6, .hi = 0x1FCC }, .{ .lo = 0x1FD0, .hi = 0x1FD3 }, .{ .lo = 0x1FD6, .hi = 0x1FDB }, .{ .lo = 0x1FE0, .hi = 0x1FEC },
    .{ .lo = 0x1FF2, .hi = 0x1FF4 }, .{ .lo = 0x1FF6, .hi = 0x1FFC }, .{ .lo = 0x2071, .hi = 0x2071 }, .{ .lo = 0x207F, .hi = 0x207F }, .{ .lo = 0x2090, .hi = 0x209C }, .{ .lo = 0x2102, .hi = 0x2102 }, .{ .lo = 0x2107, .hi = 0x2107 }, .{ .lo = 0x210A, .hi = 0x2113 },
    .{ .lo = 0x2115, .hi = 0x2115 }, .{ .lo = 0x2119, .hi = 0x211D }, .{ .lo = 0x2124, .hi = 0x2124 }, .{ .lo = 0x2126, .hi = 0x2126 }, .{ .lo = 0x2128, .hi = 0x2128 }, .{ .lo = 0x212A, .hi = 0x212D }, .{ .lo = 0x212F, .hi = 0x2139 }, .{ .lo = 0x213C, .hi = 0x213F },
    .{ .lo = 0x2145, .hi = 0x2149 }, .{ .lo = 0x214E, .hi = 0x214E }, .{ .lo = 0x2183, .hi = 0x2184 }, .{ .lo = 0x2C00, .hi = 0x2CE4 }, .{ .lo = 0x2CEB, .hi = 0x2CEE }, .{ .lo = 0x2CF2, .hi = 0x2CF3 }, .{ .lo = 0x2D00, .hi = 0x2D25 }, .{ .lo = 0x2D27, .hi = 0x2D27 },
    .{ .lo = 0x2D2D, .hi = 0x2D2D }, .{ .lo = 0x2D30, .hi = 0x2D67 }, .{ .lo = 0x2D6F, .hi = 0x2D6F }, .{ .lo = 0x2D80, .hi = 0x2D96 }, .{ .lo = 0x2DA0, .hi = 0x2DA6 }, .{ .lo = 0x2DA8, .hi = 0x2DAE }, .{ .lo = 0x2DB0, .hi = 0x2DB6 }, .{ .lo = 0x2DB8, .hi = 0x2DBE },
    .{ .lo = 0x2DC0, .hi = 0x2DC6 }, .{ .lo = 0x2DC8, .hi = 0x2DCE }, .{ .lo = 0x2DD0, .hi = 0x2DD6 }, .{ .lo = 0x2DD8, .hi = 0x2DDE }, .{ .lo = 0x2E2F, .hi = 0x2E2F }, .{ .lo = 0x3005, .hi = 0x3006 }, .{ .lo = 0x3031, .hi = 0x3035 }, .{ .lo = 0x303B, .hi = 0x303C },
    .{ .lo = 0x3041, .hi = 0x3096 }, .{ .lo = 0x309D, .hi = 0x309F }, .{ .lo = 0x30A1, .hi = 0x30FA }, .{ .lo = 0x30FC, .hi = 0x30FF }, .{ .lo = 0x3105, .hi = 0x312F }, .{ .lo = 0x3131, .hi = 0x318E }, .{ .lo = 0x31A0, .hi = 0x31BF }, .{ .lo = 0x31F0, .hi = 0x31FF },
    .{ .lo = 0x3400, .hi = 0x4DBF }, .{ .lo = 0x4E00, .hi = 0xA48C }, .{ .lo = 0xA4D0, .hi = 0xA4FD }, .{ .lo = 0xA500, .hi = 0xA60C }, .{ .lo = 0xA610, .hi = 0xA61F }, .{ .lo = 0xA62A, .hi = 0xA62B }, .{ .lo = 0xA640, .hi = 0xA66E }, .{ .lo = 0xA67F, .hi = 0xA69D },
    .{ .lo = 0xA6A0, .hi = 0xA6E5 }, .{ .lo = 0xA717, .hi = 0xA71F }, .{ .lo = 0xA722, .hi = 0xA788 }, .{ .lo = 0xA78B, .hi = 0xA7DC }, .{ .lo = 0xA7F1, .hi = 0xA801 }, .{ .lo = 0xA803, .hi = 0xA805 }, .{ .lo = 0xA807, .hi = 0xA80A }, .{ .lo = 0xA80C, .hi = 0xA822 },
    .{ .lo = 0xA840, .hi = 0xA873 }, .{ .lo = 0xA882, .hi = 0xA8B3 }, .{ .lo = 0xA8F2, .hi = 0xA8F7 }, .{ .lo = 0xA8FB, .hi = 0xA8FB }, .{ .lo = 0xA8FD, .hi = 0xA8FE }, .{ .lo = 0xA90A, .hi = 0xA925 }, .{ .lo = 0xA930, .hi = 0xA946 }, .{ .lo = 0xA960, .hi = 0xA97C },
    .{ .lo = 0xA984, .hi = 0xA9B2 }, .{ .lo = 0xA9CF, .hi = 0xA9CF }, .{ .lo = 0xA9E0, .hi = 0xA9E4 }, .{ .lo = 0xA9E6, .hi = 0xA9EF }, .{ .lo = 0xA9FA, .hi = 0xA9FE }, .{ .lo = 0xAA00, .hi = 0xAA28 }, .{ .lo = 0xAA40, .hi = 0xAA42 }, .{ .lo = 0xAA44, .hi = 0xAA4B },
    .{ .lo = 0xAA60, .hi = 0xAA76 }, .{ .lo = 0xAA7A, .hi = 0xAA7A }, .{ .lo = 0xAA7E, .hi = 0xAAAF }, .{ .lo = 0xAAB1, .hi = 0xAAB1 }, .{ .lo = 0xAAB5, .hi = 0xAAB6 }, .{ .lo = 0xAAB9, .hi = 0xAABD }, .{ .lo = 0xAAC0, .hi = 0xAAC0 }, .{ .lo = 0xAAC2, .hi = 0xAAC2 },
    .{ .lo = 0xAADB, .hi = 0xAADD }, .{ .lo = 0xAAE0, .hi = 0xAAEA }, .{ .lo = 0xAAF2, .hi = 0xAAF4 }, .{ .lo = 0xAB01, .hi = 0xAB06 }, .{ .lo = 0xAB09, .hi = 0xAB0E }, .{ .lo = 0xAB11, .hi = 0xAB16 }, .{ .lo = 0xAB20, .hi = 0xAB26 }, .{ .lo = 0xAB28, .hi = 0xAB2E },
    .{ .lo = 0xAB30, .hi = 0xAB5A }, .{ .lo = 0xAB5C, .hi = 0xAB69 }, .{ .lo = 0xAB70, .hi = 0xABE2 }, .{ .lo = 0xAC00, .hi = 0xD7A3 }, .{ .lo = 0xD7B0, .hi = 0xD7C6 }, .{ .lo = 0xD7CB, .hi = 0xD7FB }, .{ .lo = 0xF900, .hi = 0xFA6D }, .{ .lo = 0xFA70, .hi = 0xFAD9 },
    .{ .lo = 0xFB00, .hi = 0xFB06 }, .{ .lo = 0xFB13, .hi = 0xFB17 }, .{ .lo = 0xFB1D, .hi = 0xFB1D }, .{ .lo = 0xFB1F, .hi = 0xFB28 }, .{ .lo = 0xFB2A, .hi = 0xFB36 }, .{ .lo = 0xFB38, .hi = 0xFB3C }, .{ .lo = 0xFB3E, .hi = 0xFB3E }, .{ .lo = 0xFB40, .hi = 0xFB41 },
    .{ .lo = 0xFB43, .hi = 0xFB44 }, .{ .lo = 0xFB46, .hi = 0xFBB1 }, .{ .lo = 0xFBD3, .hi = 0xFD3D }, .{ .lo = 0xFD50, .hi = 0xFD8F }, .{ .lo = 0xFD92, .hi = 0xFDC7 }, .{ .lo = 0xFDF0, .hi = 0xFDFB }, .{ .lo = 0xFE70, .hi = 0xFE74 }, .{ .lo = 0xFE76, .hi = 0xFEFC },
    .{ .lo = 0xFF21, .hi = 0xFF3A }, .{ .lo = 0xFF41, .hi = 0xFF5A }, .{ .lo = 0xFF66, .hi = 0xFFBE }, .{ .lo = 0xFFC2, .hi = 0xFFC7 }, .{ .lo = 0xFFCA, .hi = 0xFFCF }, .{ .lo = 0xFFD2, .hi = 0xFFD7 }, .{ .lo = 0xFFDA, .hi = 0xFFDC }, .{ .lo = 0x10000, .hi = 0x1000B },
    .{ .lo = 0x1000D, .hi = 0x10026 }, .{ .lo = 0x10028, .hi = 0x1003A }, .{ .lo = 0x1003C, .hi = 0x1003D }, .{ .lo = 0x1003F, .hi = 0x1004D }, .{ .lo = 0x10050, .hi = 0x1005D }, .{ .lo = 0x10080, .hi = 0x100FA }, .{ .lo = 0x10280, .hi = 0x1029C }, .{ .lo = 0x102A0, .hi = 0x102D0 },
    .{ .lo = 0x10300, .hi = 0x1031F }, .{ .lo = 0x1032D, .hi = 0x10340 }, .{ .lo = 0x10342, .hi = 0x10349 }, .{ .lo = 0x10350, .hi = 0x10375 }, .{ .lo = 0x10380, .hi = 0x1039D }, .{ .lo = 0x103A0, .hi = 0x103C3 }, .{ .lo = 0x103C8, .hi = 0x103CF }, .{ .lo = 0x10400, .hi = 0x1049D },
    .{ .lo = 0x104B0, .hi = 0x104D3 }, .{ .lo = 0x104D8, .hi = 0x104FB }, .{ .lo = 0x10500, .hi = 0x10527 }, .{ .lo = 0x10530, .hi = 0x10563 }, .{ .lo = 0x10570, .hi = 0x1057A }, .{ .lo = 0x1057C, .hi = 0x1058A }, .{ .lo = 0x1058C, .hi = 0x10592 }, .{ .lo = 0x10594, .hi = 0x10595 },
    .{ .lo = 0x10597, .hi = 0x105A1 }, .{ .lo = 0x105A3, .hi = 0x105B1 }, .{ .lo = 0x105B3, .hi = 0x105B9 }, .{ .lo = 0x105BB, .hi = 0x105BC }, .{ .lo = 0x105C0, .hi = 0x105F3 }, .{ .lo = 0x10600, .hi = 0x10736 }, .{ .lo = 0x10740, .hi = 0x10755 }, .{ .lo = 0x10760, .hi = 0x10767 },
    .{ .lo = 0x10780, .hi = 0x10785 }, .{ .lo = 0x10787, .hi = 0x107B0 }, .{ .lo = 0x107B2, .hi = 0x107BA }, .{ .lo = 0x10800, .hi = 0x10805 }, .{ .lo = 0x10808, .hi = 0x10808 }, .{ .lo = 0x1080A, .hi = 0x10835 }, .{ .lo = 0x10837, .hi = 0x10838 }, .{ .lo = 0x1083C, .hi = 0x1083C },
    .{ .lo = 0x1083F, .hi = 0x10855 }, .{ .lo = 0x10860, .hi = 0x10876 }, .{ .lo = 0x10880, .hi = 0x1089E }, .{ .lo = 0x108E0, .hi = 0x108F2 }, .{ .lo = 0x108F4, .hi = 0x108F5 }, .{ .lo = 0x10900, .hi = 0x10915 }, .{ .lo = 0x10920, .hi = 0x10939 }, .{ .lo = 0x10940, .hi = 0x10959 },
    .{ .lo = 0x10980, .hi = 0x109B7 }, .{ .lo = 0x109BE, .hi = 0x109BF }, .{ .lo = 0x10A00, .hi = 0x10A00 }, .{ .lo = 0x10A10, .hi = 0x10A13 }, .{ .lo = 0x10A15, .hi = 0x10A17 }, .{ .lo = 0x10A19, .hi = 0x10A35 }, .{ .lo = 0x10A60, .hi = 0x10A7C }, .{ .lo = 0x10A80, .hi = 0x10A9C },
    .{ .lo = 0x10AC0, .hi = 0x10AC7 }, .{ .lo = 0x10AC9, .hi = 0x10AE4 }, .{ .lo = 0x10B00, .hi = 0x10B35 }, .{ .lo = 0x10B40, .hi = 0x10B55 }, .{ .lo = 0x10B60, .hi = 0x10B72 }, .{ .lo = 0x10B80, .hi = 0x10B91 }, .{ .lo = 0x10C00, .hi = 0x10C48 }, .{ .lo = 0x10C80, .hi = 0x10CB2 },
    .{ .lo = 0x10CC0, .hi = 0x10CF2 }, .{ .lo = 0x10D00, .hi = 0x10D23 }, .{ .lo = 0x10D4A, .hi = 0x10D65 }, .{ .lo = 0x10D6F, .hi = 0x10D85 }, .{ .lo = 0x10E80, .hi = 0x10EA9 }, .{ .lo = 0x10EB0, .hi = 0x10EB1 }, .{ .lo = 0x10EC2, .hi = 0x10EC7 }, .{ .lo = 0x10F00, .hi = 0x10F1C },
    .{ .lo = 0x10F27, .hi = 0x10F27 }, .{ .lo = 0x10F30, .hi = 0x10F45 }, .{ .lo = 0x10F70, .hi = 0x10F81 }, .{ .lo = 0x10FB0, .hi = 0x10FC4 }, .{ .lo = 0x10FE0, .hi = 0x10FF6 }, .{ .lo = 0x11003, .hi = 0x11037 }, .{ .lo = 0x11071, .hi = 0x11072 }, .{ .lo = 0x11075, .hi = 0x11075 },
    .{ .lo = 0x11083, .hi = 0x110AF }, .{ .lo = 0x110D0, .hi = 0x110E8 }, .{ .lo = 0x11103, .hi = 0x11126 }, .{ .lo = 0x11144, .hi = 0x11144 }, .{ .lo = 0x11147, .hi = 0x11147 }, .{ .lo = 0x11150, .hi = 0x11172 }, .{ .lo = 0x11176, .hi = 0x11176 }, .{ .lo = 0x11183, .hi = 0x111B2 },
    .{ .lo = 0x111C1, .hi = 0x111C4 }, .{ .lo = 0x111DA, .hi = 0x111DA }, .{ .lo = 0x111DC, .hi = 0x111DC }, .{ .lo = 0x11200, .hi = 0x11211 }, .{ .lo = 0x11213, .hi = 0x1122B }, .{ .lo = 0x1123F, .hi = 0x11240 }, .{ .lo = 0x11280, .hi = 0x11286 }, .{ .lo = 0x11288, .hi = 0x11288 },
    .{ .lo = 0x1128A, .hi = 0x1128D }, .{ .lo = 0x1128F, .hi = 0x1129D }, .{ .lo = 0x1129F, .hi = 0x112A8 }, .{ .lo = 0x112B0, .hi = 0x112DE }, .{ .lo = 0x11305, .hi = 0x1130C }, .{ .lo = 0x1130F, .hi = 0x11310 }, .{ .lo = 0x11313, .hi = 0x11328 }, .{ .lo = 0x1132A, .hi = 0x11330 },
    .{ .lo = 0x11332, .hi = 0x11333 }, .{ .lo = 0x11335, .hi = 0x11339 }, .{ .lo = 0x1133D, .hi = 0x1133D }, .{ .lo = 0x11350, .hi = 0x11350 }, .{ .lo = 0x1135D, .hi = 0x11361 }, .{ .lo = 0x11380, .hi = 0x11389 }, .{ .lo = 0x1138B, .hi = 0x1138B }, .{ .lo = 0x1138E, .hi = 0x1138E },
    .{ .lo = 0x11390, .hi = 0x113B5 }, .{ .lo = 0x113B7, .hi = 0x113B7 }, .{ .lo = 0x113D1, .hi = 0x113D1 }, .{ .lo = 0x113D3, .hi = 0x113D3 }, .{ .lo = 0x11400, .hi = 0x11434 }, .{ .lo = 0x11447, .hi = 0x1144A }, .{ .lo = 0x1145F, .hi = 0x11461 }, .{ .lo = 0x11480, .hi = 0x114AF },
    .{ .lo = 0x114C4, .hi = 0x114C5 }, .{ .lo = 0x114C7, .hi = 0x114C7 }, .{ .lo = 0x11580, .hi = 0x115AE }, .{ .lo = 0x115D8, .hi = 0x115DB }, .{ .lo = 0x11600, .hi = 0x1162F }, .{ .lo = 0x11644, .hi = 0x11644 }, .{ .lo = 0x11680, .hi = 0x116AA }, .{ .lo = 0x116B8, .hi = 0x116B8 },
    .{ .lo = 0x11700, .hi = 0x1171A }, .{ .lo = 0x11740, .hi = 0x11746 }, .{ .lo = 0x11800, .hi = 0x1182B }, .{ .lo = 0x118A0, .hi = 0x118DF }, .{ .lo = 0x118FF, .hi = 0x11906 }, .{ .lo = 0x11909, .hi = 0x11909 }, .{ .lo = 0x1190C, .hi = 0x11913 }, .{ .lo = 0x11915, .hi = 0x11916 },
    .{ .lo = 0x11918, .hi = 0x1192F }, .{ .lo = 0x1193F, .hi = 0x1193F }, .{ .lo = 0x11941, .hi = 0x11941 }, .{ .lo = 0x119A0, .hi = 0x119A7 }, .{ .lo = 0x119AA, .hi = 0x119D0 }, .{ .lo = 0x119E1, .hi = 0x119E1 }, .{ .lo = 0x119E3, .hi = 0x119E3 }, .{ .lo = 0x11A00, .hi = 0x11A00 },
    .{ .lo = 0x11A0B, .hi = 0x11A32 }, .{ .lo = 0x11A3A, .hi = 0x11A3A }, .{ .lo = 0x11A50, .hi = 0x11A50 }, .{ .lo = 0x11A5C, .hi = 0x11A89 }, .{ .lo = 0x11A9D, .hi = 0x11A9D }, .{ .lo = 0x11AB0, .hi = 0x11AF8 }, .{ .lo = 0x11BC0, .hi = 0x11BE0 }, .{ .lo = 0x11C00, .hi = 0x11C08 },
    .{ .lo = 0x11C0A, .hi = 0x11C2E }, .{ .lo = 0x11C40, .hi = 0x11C40 }, .{ .lo = 0x11C72, .hi = 0x11C8F }, .{ .lo = 0x11D00, .hi = 0x11D06 }, .{ .lo = 0x11D08, .hi = 0x11D09 }, .{ .lo = 0x11D0B, .hi = 0x11D30 }, .{ .lo = 0x11D46, .hi = 0x11D46 }, .{ .lo = 0x11D60, .hi = 0x11D65 },
    .{ .lo = 0x11D67, .hi = 0x11D68 }, .{ .lo = 0x11D6A, .hi = 0x11D89 }, .{ .lo = 0x11D98, .hi = 0x11D98 }, .{ .lo = 0x11DB0, .hi = 0x11DDB }, .{ .lo = 0x11EE0, .hi = 0x11EF2 }, .{ .lo = 0x11F02, .hi = 0x11F02 }, .{ .lo = 0x11F04, .hi = 0x11F10 }, .{ .lo = 0x11F12, .hi = 0x11F33 },
    .{ .lo = 0x11FB0, .hi = 0x11FB0 }, .{ .lo = 0x12000, .hi = 0x12399 }, .{ .lo = 0x12480, .hi = 0x12543 }, .{ .lo = 0x12F90, .hi = 0x12FF0 }, .{ .lo = 0x13000, .hi = 0x1342F }, .{ .lo = 0x13441, .hi = 0x13446 }, .{ .lo = 0x13460, .hi = 0x143FA }, .{ .lo = 0x14400, .hi = 0x14646 },
    .{ .lo = 0x16100, .hi = 0x1611D }, .{ .lo = 0x16800, .hi = 0x16A38 }, .{ .lo = 0x16A40, .hi = 0x16A5E }, .{ .lo = 0x16A70, .hi = 0x16ABE }, .{ .lo = 0x16AD0, .hi = 0x16AED }, .{ .lo = 0x16B00, .hi = 0x16B2F }, .{ .lo = 0x16B40, .hi = 0x16B43 }, .{ .lo = 0x16B63, .hi = 0x16B77 },
    .{ .lo = 0x16B7D, .hi = 0x16B8F }, .{ .lo = 0x16D40, .hi = 0x16D6C }, .{ .lo = 0x16E40, .hi = 0x16E7F }, .{ .lo = 0x16EA0, .hi = 0x16EB8 }, .{ .lo = 0x16EBB, .hi = 0x16ED3 }, .{ .lo = 0x16F00, .hi = 0x16F4A }, .{ .lo = 0x16F50, .hi = 0x16F50 }, .{ .lo = 0x16F93, .hi = 0x16F9F },
    .{ .lo = 0x16FE0, .hi = 0x16FE1 }, .{ .lo = 0x16FE3, .hi = 0x16FE3 }, .{ .lo = 0x16FF2, .hi = 0x16FF3 }, .{ .lo = 0x17000, .hi = 0x18CD5 }, .{ .lo = 0x18CFF, .hi = 0x18D1E }, .{ .lo = 0x18D80, .hi = 0x18DF2 }, .{ .lo = 0x1AFF0, .hi = 0x1AFF3 }, .{ .lo = 0x1AFF5, .hi = 0x1AFFB },
    .{ .lo = 0x1AFFD, .hi = 0x1AFFE }, .{ .lo = 0x1B000, .hi = 0x1B122 }, .{ .lo = 0x1B132, .hi = 0x1B132 }, .{ .lo = 0x1B150, .hi = 0x1B152 }, .{ .lo = 0x1B155, .hi = 0x1B155 }, .{ .lo = 0x1B164, .hi = 0x1B167 }, .{ .lo = 0x1B170, .hi = 0x1B2FB }, .{ .lo = 0x1BC00, .hi = 0x1BC6A },
    .{ .lo = 0x1BC70, .hi = 0x1BC7C }, .{ .lo = 0x1BC80, .hi = 0x1BC88 }, .{ .lo = 0x1BC90, .hi = 0x1BC99 }, .{ .lo = 0x1D400, .hi = 0x1D454 }, .{ .lo = 0x1D456, .hi = 0x1D49C }, .{ .lo = 0x1D49E, .hi = 0x1D49F }, .{ .lo = 0x1D4A2, .hi = 0x1D4A2 }, .{ .lo = 0x1D4A5, .hi = 0x1D4A6 },
    .{ .lo = 0x1D4A9, .hi = 0x1D4AC }, .{ .lo = 0x1D4AE, .hi = 0x1D4B9 }, .{ .lo = 0x1D4BB, .hi = 0x1D4BB }, .{ .lo = 0x1D4BD, .hi = 0x1D4C3 }, .{ .lo = 0x1D4C5, .hi = 0x1D505 }, .{ .lo = 0x1D507, .hi = 0x1D50A }, .{ .lo = 0x1D50D, .hi = 0x1D514 }, .{ .lo = 0x1D516, .hi = 0x1D51C },
    .{ .lo = 0x1D51E, .hi = 0x1D539 }, .{ .lo = 0x1D53B, .hi = 0x1D53E }, .{ .lo = 0x1D540, .hi = 0x1D544 }, .{ .lo = 0x1D546, .hi = 0x1D546 }, .{ .lo = 0x1D54A, .hi = 0x1D550 }, .{ .lo = 0x1D552, .hi = 0x1D6A5 }, .{ .lo = 0x1D6A8, .hi = 0x1D6C0 }, .{ .lo = 0x1D6C2, .hi = 0x1D6DA },
    .{ .lo = 0x1D6DC, .hi = 0x1D6FA }, .{ .lo = 0x1D6FC, .hi = 0x1D714 }, .{ .lo = 0x1D716, .hi = 0x1D734 }, .{ .lo = 0x1D736, .hi = 0x1D74E }, .{ .lo = 0x1D750, .hi = 0x1D76E }, .{ .lo = 0x1D770, .hi = 0x1D788 }, .{ .lo = 0x1D78A, .hi = 0x1D7A8 }, .{ .lo = 0x1D7AA, .hi = 0x1D7C2 },
    .{ .lo = 0x1D7C4, .hi = 0x1D7CB }, .{ .lo = 0x1DF00, .hi = 0x1DF1E }, .{ .lo = 0x1DF25, .hi = 0x1DF2A }, .{ .lo = 0x1E030, .hi = 0x1E06D }, .{ .lo = 0x1E100, .hi = 0x1E12C }, .{ .lo = 0x1E137, .hi = 0x1E13D }, .{ .lo = 0x1E14E, .hi = 0x1E14E }, .{ .lo = 0x1E290, .hi = 0x1E2AD },
    .{ .lo = 0x1E2C0, .hi = 0x1E2EB }, .{ .lo = 0x1E4D0, .hi = 0x1E4EB }, .{ .lo = 0x1E5D0, .hi = 0x1E5ED }, .{ .lo = 0x1E5F0, .hi = 0x1E5F0 }, .{ .lo = 0x1E6C0, .hi = 0x1E6DE }, .{ .lo = 0x1E6E0, .hi = 0x1E6E2 }, .{ .lo = 0x1E6E4, .hi = 0x1E6E5 }, .{ .lo = 0x1E6E7, .hi = 0x1E6ED },
    .{ .lo = 0x1E6F0, .hi = 0x1E6F4 }, .{ .lo = 0x1E6FE, .hi = 0x1E6FF }, .{ .lo = 0x1E7E0, .hi = 0x1E7E6 }, .{ .lo = 0x1E7E8, .hi = 0x1E7EB }, .{ .lo = 0x1E7ED, .hi = 0x1E7EE }, .{ .lo = 0x1E7F0, .hi = 0x1E7FE }, .{ .lo = 0x1E800, .hi = 0x1E8C4 }, .{ .lo = 0x1E900, .hi = 0x1E943 },
    .{ .lo = 0x1E94B, .hi = 0x1E94B }, .{ .lo = 0x1EE00, .hi = 0x1EE03 }, .{ .lo = 0x1EE05, .hi = 0x1EE1F }, .{ .lo = 0x1EE21, .hi = 0x1EE22 }, .{ .lo = 0x1EE24, .hi = 0x1EE24 }, .{ .lo = 0x1EE27, .hi = 0x1EE27 }, .{ .lo = 0x1EE29, .hi = 0x1EE32 }, .{ .lo = 0x1EE34, .hi = 0x1EE37 },
    .{ .lo = 0x1EE39, .hi = 0x1EE39 }, .{ .lo = 0x1EE3B, .hi = 0x1EE3B }, .{ .lo = 0x1EE42, .hi = 0x1EE42 }, .{ .lo = 0x1EE47, .hi = 0x1EE47 }, .{ .lo = 0x1EE49, .hi = 0x1EE49 }, .{ .lo = 0x1EE4B, .hi = 0x1EE4B }, .{ .lo = 0x1EE4D, .hi = 0x1EE4F }, .{ .lo = 0x1EE51, .hi = 0x1EE52 },
    .{ .lo = 0x1EE54, .hi = 0x1EE54 }, .{ .lo = 0x1EE57, .hi = 0x1EE57 }, .{ .lo = 0x1EE59, .hi = 0x1EE59 }, .{ .lo = 0x1EE5B, .hi = 0x1EE5B }, .{ .lo = 0x1EE5D, .hi = 0x1EE5D }, .{ .lo = 0x1EE5F, .hi = 0x1EE5F }, .{ .lo = 0x1EE61, .hi = 0x1EE62 }, .{ .lo = 0x1EE64, .hi = 0x1EE64 },
    .{ .lo = 0x1EE67, .hi = 0x1EE6A }, .{ .lo = 0x1EE6C, .hi = 0x1EE72 }, .{ .lo = 0x1EE74, .hi = 0x1EE77 }, .{ .lo = 0x1EE79, .hi = 0x1EE7C }, .{ .lo = 0x1EE7E, .hi = 0x1EE7E }, .{ .lo = 0x1EE80, .hi = 0x1EE89 }, .{ .lo = 0x1EE8B, .hi = 0x1EE9B }, .{ .lo = 0x1EEA1, .hi = 0x1EEA3 },
    .{ .lo = 0x1EEA5, .hi = 0x1EEA9 }, .{ .lo = 0x1EEAB, .hi = 0x1EEBB }, .{ .lo = 0x20000, .hi = 0x2A6DF }, .{ .lo = 0x2A700, .hi = 0x2B81D }, .{ .lo = 0x2B820, .hi = 0x2CEAD }, .{ .lo = 0x2CEB0, .hi = 0x2EBE0 }, .{ .lo = 0x2EBF0, .hi = 0x2EE5D }, .{ .lo = 0x2F800, .hi = 0x2FA1D },
    .{ .lo = 0x30000, .hi = 0x3134A }, .{ .lo = 0x31350, .hi = 0x33479 },
};

fn isUnicodeLetter(cp: u21) bool {
    if (cp < 0x80) return isAsciiAlpha(@intCast(cp));
    return inCpRanges(cp, &unicode_letter_ranges);
}

fn isLetterOrMark(cp: u21) bool {
    if (cp < 0x80) return isAsciiAlpha(@intCast(cp));
    return inCpRanges(cp, &unicode_letter_or_mark_ranges);
}

const unicode_upper_ranges = [_]CpRange{
    .{ .lo = 0xC0, .hi = 0xD6 }, .{ .lo = 0xD8, .hi = 0xDE }, .{ .lo = 0x100, .hi = 0x100 }, .{ .lo = 0x102, .hi = 0x102 }, .{ .lo = 0x104, .hi = 0x104 }, .{ .lo = 0x106, .hi = 0x106 }, .{ .lo = 0x108, .hi = 0x108 }, .{ .lo = 0x10A, .hi = 0x10A },
    .{ .lo = 0x10C, .hi = 0x10C }, .{ .lo = 0x10E, .hi = 0x10E }, .{ .lo = 0x110, .hi = 0x110 }, .{ .lo = 0x112, .hi = 0x112 }, .{ .lo = 0x114, .hi = 0x114 }, .{ .lo = 0x116, .hi = 0x116 }, .{ .lo = 0x118, .hi = 0x118 }, .{ .lo = 0x11A, .hi = 0x11A },
    .{ .lo = 0x11C, .hi = 0x11C }, .{ .lo = 0x11E, .hi = 0x11E }, .{ .lo = 0x120, .hi = 0x120 }, .{ .lo = 0x122, .hi = 0x122 }, .{ .lo = 0x124, .hi = 0x124 }, .{ .lo = 0x126, .hi = 0x126 }, .{ .lo = 0x128, .hi = 0x128 }, .{ .lo = 0x12A, .hi = 0x12A },
    .{ .lo = 0x12C, .hi = 0x12C }, .{ .lo = 0x12E, .hi = 0x12E }, .{ .lo = 0x130, .hi = 0x130 }, .{ .lo = 0x132, .hi = 0x132 }, .{ .lo = 0x134, .hi = 0x134 }, .{ .lo = 0x136, .hi = 0x136 }, .{ .lo = 0x139, .hi = 0x139 }, .{ .lo = 0x13B, .hi = 0x13B },
    .{ .lo = 0x13D, .hi = 0x13D }, .{ .lo = 0x13F, .hi = 0x13F }, .{ .lo = 0x141, .hi = 0x141 }, .{ .lo = 0x143, .hi = 0x143 }, .{ .lo = 0x145, .hi = 0x145 }, .{ .lo = 0x147, .hi = 0x147 }, .{ .lo = 0x14A, .hi = 0x14A }, .{ .lo = 0x14C, .hi = 0x14C },
    .{ .lo = 0x14E, .hi = 0x14E }, .{ .lo = 0x150, .hi = 0x150 }, .{ .lo = 0x152, .hi = 0x152 }, .{ .lo = 0x154, .hi = 0x154 }, .{ .lo = 0x156, .hi = 0x156 }, .{ .lo = 0x158, .hi = 0x158 }, .{ .lo = 0x15A, .hi = 0x15A }, .{ .lo = 0x15C, .hi = 0x15C },
    .{ .lo = 0x15E, .hi = 0x15E }, .{ .lo = 0x160, .hi = 0x160 }, .{ .lo = 0x162, .hi = 0x162 }, .{ .lo = 0x164, .hi = 0x164 }, .{ .lo = 0x166, .hi = 0x166 }, .{ .lo = 0x168, .hi = 0x168 }, .{ .lo = 0x16A, .hi = 0x16A }, .{ .lo = 0x16C, .hi = 0x16C },
    .{ .lo = 0x16E, .hi = 0x16E }, .{ .lo = 0x170, .hi = 0x170 }, .{ .lo = 0x172, .hi = 0x172 }, .{ .lo = 0x174, .hi = 0x174 }, .{ .lo = 0x176, .hi = 0x176 }, .{ .lo = 0x178, .hi = 0x179 }, .{ .lo = 0x17B, .hi = 0x17B }, .{ .lo = 0x17D, .hi = 0x17D },
    .{ .lo = 0x181, .hi = 0x182 }, .{ .lo = 0x184, .hi = 0x184 }, .{ .lo = 0x186, .hi = 0x187 }, .{ .lo = 0x189, .hi = 0x18B }, .{ .lo = 0x18E, .hi = 0x191 }, .{ .lo = 0x193, .hi = 0x194 }, .{ .lo = 0x196, .hi = 0x198 }, .{ .lo = 0x19C, .hi = 0x19D },
    .{ .lo = 0x19F, .hi = 0x1A0 }, .{ .lo = 0x1A2, .hi = 0x1A2 }, .{ .lo = 0x1A4, .hi = 0x1A4 }, .{ .lo = 0x1A6, .hi = 0x1A7 }, .{ .lo = 0x1A9, .hi = 0x1A9 }, .{ .lo = 0x1AC, .hi = 0x1AC }, .{ .lo = 0x1AE, .hi = 0x1AF }, .{ .lo = 0x1B1, .hi = 0x1B3 },
    .{ .lo = 0x1B5, .hi = 0x1B5 }, .{ .lo = 0x1B7, .hi = 0x1B8 }, .{ .lo = 0x1BC, .hi = 0x1BC }, .{ .lo = 0x1C4, .hi = 0x1C4 }, .{ .lo = 0x1C7, .hi = 0x1C7 }, .{ .lo = 0x1CA, .hi = 0x1CA }, .{ .lo = 0x1CD, .hi = 0x1CD }, .{ .lo = 0x1CF, .hi = 0x1CF },
    .{ .lo = 0x1D1, .hi = 0x1D1 }, .{ .lo = 0x1D3, .hi = 0x1D3 }, .{ .lo = 0x1D5, .hi = 0x1D5 }, .{ .lo = 0x1D7, .hi = 0x1D7 }, .{ .lo = 0x1D9, .hi = 0x1D9 }, .{ .lo = 0x1DB, .hi = 0x1DB }, .{ .lo = 0x1DE, .hi = 0x1DE }, .{ .lo = 0x1E0, .hi = 0x1E0 },
    .{ .lo = 0x1E2, .hi = 0x1E2 }, .{ .lo = 0x1E4, .hi = 0x1E4 }, .{ .lo = 0x1E6, .hi = 0x1E6 }, .{ .lo = 0x1E8, .hi = 0x1E8 }, .{ .lo = 0x1EA, .hi = 0x1EA }, .{ .lo = 0x1EC, .hi = 0x1EC }, .{ .lo = 0x1EE, .hi = 0x1EE }, .{ .lo = 0x1F1, .hi = 0x1F1 },
    .{ .lo = 0x1F4, .hi = 0x1F4 }, .{ .lo = 0x1F6, .hi = 0x1F8 }, .{ .lo = 0x1FA, .hi = 0x1FA }, .{ .lo = 0x1FC, .hi = 0x1FC }, .{ .lo = 0x1FE, .hi = 0x1FE }, .{ .lo = 0x200, .hi = 0x200 }, .{ .lo = 0x202, .hi = 0x202 }, .{ .lo = 0x204, .hi = 0x204 },
    .{ .lo = 0x206, .hi = 0x206 }, .{ .lo = 0x208, .hi = 0x208 }, .{ .lo = 0x20A, .hi = 0x20A }, .{ .lo = 0x20C, .hi = 0x20C }, .{ .lo = 0x20E, .hi = 0x20E }, .{ .lo = 0x210, .hi = 0x210 }, .{ .lo = 0x212, .hi = 0x212 }, .{ .lo = 0x214, .hi = 0x214 },
    .{ .lo = 0x216, .hi = 0x216 }, .{ .lo = 0x218, .hi = 0x218 }, .{ .lo = 0x21A, .hi = 0x21A }, .{ .lo = 0x21C, .hi = 0x21C }, .{ .lo = 0x21E, .hi = 0x21E }, .{ .lo = 0x220, .hi = 0x220 }, .{ .lo = 0x222, .hi = 0x222 }, .{ .lo = 0x224, .hi = 0x224 },
    .{ .lo = 0x226, .hi = 0x226 }, .{ .lo = 0x228, .hi = 0x228 }, .{ .lo = 0x22A, .hi = 0x22A }, .{ .lo = 0x22C, .hi = 0x22C }, .{ .lo = 0x22E, .hi = 0x22E }, .{ .lo = 0x230, .hi = 0x230 }, .{ .lo = 0x232, .hi = 0x232 }, .{ .lo = 0x23A, .hi = 0x23B },
    .{ .lo = 0x23D, .hi = 0x23E }, .{ .lo = 0x241, .hi = 0x241 }, .{ .lo = 0x243, .hi = 0x246 }, .{ .lo = 0x248, .hi = 0x248 }, .{ .lo = 0x24A, .hi = 0x24A }, .{ .lo = 0x24C, .hi = 0x24C }, .{ .lo = 0x24E, .hi = 0x24E }, .{ .lo = 0x370, .hi = 0x370 },
    .{ .lo = 0x372, .hi = 0x372 }, .{ .lo = 0x376, .hi = 0x376 }, .{ .lo = 0x37F, .hi = 0x37F }, .{ .lo = 0x386, .hi = 0x386 }, .{ .lo = 0x388, .hi = 0x38A }, .{ .lo = 0x38C, .hi = 0x38C }, .{ .lo = 0x38E, .hi = 0x38F }, .{ .lo = 0x391, .hi = 0x3A1 },
    .{ .lo = 0x3A3, .hi = 0x3AB }, .{ .lo = 0x3CF, .hi = 0x3CF }, .{ .lo = 0x3D2, .hi = 0x3D4 }, .{ .lo = 0x3D8, .hi = 0x3D8 }, .{ .lo = 0x3DA, .hi = 0x3DA }, .{ .lo = 0x3DC, .hi = 0x3DC }, .{ .lo = 0x3DE, .hi = 0x3DE }, .{ .lo = 0x3E0, .hi = 0x3E0 },
    .{ .lo = 0x3E2, .hi = 0x3E2 }, .{ .lo = 0x3E4, .hi = 0x3E4 }, .{ .lo = 0x3E6, .hi = 0x3E6 }, .{ .lo = 0x3E8, .hi = 0x3E8 }, .{ .lo = 0x3EA, .hi = 0x3EA }, .{ .lo = 0x3EC, .hi = 0x3EC }, .{ .lo = 0x3EE, .hi = 0x3EE }, .{ .lo = 0x3F4, .hi = 0x3F4 },
    .{ .lo = 0x3F7, .hi = 0x3F7 }, .{ .lo = 0x3F9, .hi = 0x3FA }, .{ .lo = 0x3FD, .hi = 0x42F }, .{ .lo = 0x460, .hi = 0x460 }, .{ .lo = 0x462, .hi = 0x462 }, .{ .lo = 0x464, .hi = 0x464 }, .{ .lo = 0x466, .hi = 0x466 }, .{ .lo = 0x468, .hi = 0x468 },
    .{ .lo = 0x46A, .hi = 0x46A }, .{ .lo = 0x46C, .hi = 0x46C }, .{ .lo = 0x46E, .hi = 0x46E }, .{ .lo = 0x470, .hi = 0x470 }, .{ .lo = 0x472, .hi = 0x472 }, .{ .lo = 0x474, .hi = 0x474 }, .{ .lo = 0x476, .hi = 0x476 }, .{ .lo = 0x478, .hi = 0x478 },
    .{ .lo = 0x47A, .hi = 0x47A }, .{ .lo = 0x47C, .hi = 0x47C }, .{ .lo = 0x47E, .hi = 0x47E }, .{ .lo = 0x480, .hi = 0x480 }, .{ .lo = 0x48A, .hi = 0x48A }, .{ .lo = 0x48C, .hi = 0x48C }, .{ .lo = 0x48E, .hi = 0x48E }, .{ .lo = 0x490, .hi = 0x490 },
    .{ .lo = 0x492, .hi = 0x492 }, .{ .lo = 0x494, .hi = 0x494 }, .{ .lo = 0x496, .hi = 0x496 }, .{ .lo = 0x498, .hi = 0x498 }, .{ .lo = 0x49A, .hi = 0x49A }, .{ .lo = 0x49C, .hi = 0x49C }, .{ .lo = 0x49E, .hi = 0x49E }, .{ .lo = 0x4A0, .hi = 0x4A0 },
    .{ .lo = 0x4A2, .hi = 0x4A2 }, .{ .lo = 0x4A4, .hi = 0x4A4 }, .{ .lo = 0x4A6, .hi = 0x4A6 }, .{ .lo = 0x4A8, .hi = 0x4A8 }, .{ .lo = 0x4AA, .hi = 0x4AA }, .{ .lo = 0x4AC, .hi = 0x4AC }, .{ .lo = 0x4AE, .hi = 0x4AE }, .{ .lo = 0x4B0, .hi = 0x4B0 },
    .{ .lo = 0x4B2, .hi = 0x4B2 }, .{ .lo = 0x4B4, .hi = 0x4B4 }, .{ .lo = 0x4B6, .hi = 0x4B6 }, .{ .lo = 0x4B8, .hi = 0x4B8 }, .{ .lo = 0x4BA, .hi = 0x4BA }, .{ .lo = 0x4BC, .hi = 0x4BC }, .{ .lo = 0x4BE, .hi = 0x4BE }, .{ .lo = 0x4C0, .hi = 0x4C1 },
    .{ .lo = 0x4C3, .hi = 0x4C3 }, .{ .lo = 0x4C5, .hi = 0x4C5 }, .{ .lo = 0x4C7, .hi = 0x4C7 }, .{ .lo = 0x4C9, .hi = 0x4C9 }, .{ .lo = 0x4CB, .hi = 0x4CB }, .{ .lo = 0x4CD, .hi = 0x4CD }, .{ .lo = 0x4D0, .hi = 0x4D0 }, .{ .lo = 0x4D2, .hi = 0x4D2 },
    .{ .lo = 0x4D4, .hi = 0x4D4 }, .{ .lo = 0x4D6, .hi = 0x4D6 }, .{ .lo = 0x4D8, .hi = 0x4D8 }, .{ .lo = 0x4DA, .hi = 0x4DA }, .{ .lo = 0x4DC, .hi = 0x4DC }, .{ .lo = 0x4DE, .hi = 0x4DE }, .{ .lo = 0x4E0, .hi = 0x4E0 }, .{ .lo = 0x4E2, .hi = 0x4E2 },
    .{ .lo = 0x4E4, .hi = 0x4E4 }, .{ .lo = 0x4E6, .hi = 0x4E6 }, .{ .lo = 0x4E8, .hi = 0x4E8 }, .{ .lo = 0x4EA, .hi = 0x4EA }, .{ .lo = 0x4EC, .hi = 0x4EC }, .{ .lo = 0x4EE, .hi = 0x4EE }, .{ .lo = 0x4F0, .hi = 0x4F0 }, .{ .lo = 0x4F2, .hi = 0x4F2 },
    .{ .lo = 0x4F4, .hi = 0x4F4 }, .{ .lo = 0x4F6, .hi = 0x4F6 }, .{ .lo = 0x4F8, .hi = 0x4F8 }, .{ .lo = 0x4FA, .hi = 0x4FA }, .{ .lo = 0x4FC, .hi = 0x4FC }, .{ .lo = 0x4FE, .hi = 0x4FE }, .{ .lo = 0x500, .hi = 0x500 }, .{ .lo = 0x502, .hi = 0x502 },
    .{ .lo = 0x504, .hi = 0x504 }, .{ .lo = 0x506, .hi = 0x506 }, .{ .lo = 0x508, .hi = 0x508 }, .{ .lo = 0x50A, .hi = 0x50A }, .{ .lo = 0x50C, .hi = 0x50C }, .{ .lo = 0x50E, .hi = 0x50E }, .{ .lo = 0x510, .hi = 0x510 }, .{ .lo = 0x512, .hi = 0x512 },
    .{ .lo = 0x514, .hi = 0x514 }, .{ .lo = 0x516, .hi = 0x516 }, .{ .lo = 0x518, .hi = 0x518 }, .{ .lo = 0x51A, .hi = 0x51A }, .{ .lo = 0x51C, .hi = 0x51C }, .{ .lo = 0x51E, .hi = 0x51E }, .{ .lo = 0x520, .hi = 0x520 }, .{ .lo = 0x522, .hi = 0x522 },
    .{ .lo = 0x524, .hi = 0x524 }, .{ .lo = 0x526, .hi = 0x526 }, .{ .lo = 0x528, .hi = 0x528 }, .{ .lo = 0x52A, .hi = 0x52A }, .{ .lo = 0x52C, .hi = 0x52C }, .{ .lo = 0x52E, .hi = 0x52E }, .{ .lo = 0x531, .hi = 0x556 }, .{ .lo = 0x10A0, .hi = 0x10C5 },
    .{ .lo = 0x10C7, .hi = 0x10C7 }, .{ .lo = 0x10CD, .hi = 0x10CD }, .{ .lo = 0x13A0, .hi = 0x13F5 }, .{ .lo = 0x1C89, .hi = 0x1C89 }, .{ .lo = 0x1C90, .hi = 0x1CBA }, .{ .lo = 0x1CBD, .hi = 0x1CBF }, .{ .lo = 0x1E00, .hi = 0x1E00 }, .{ .lo = 0x1E02, .hi = 0x1E02 },
    .{ .lo = 0x1E04, .hi = 0x1E04 }, .{ .lo = 0x1E06, .hi = 0x1E06 }, .{ .lo = 0x1E08, .hi = 0x1E08 }, .{ .lo = 0x1E0A, .hi = 0x1E0A }, .{ .lo = 0x1E0C, .hi = 0x1E0C }, .{ .lo = 0x1E0E, .hi = 0x1E0E }, .{ .lo = 0x1E10, .hi = 0x1E10 }, .{ .lo = 0x1E12, .hi = 0x1E12 },
    .{ .lo = 0x1E14, .hi = 0x1E14 }, .{ .lo = 0x1E16, .hi = 0x1E16 }, .{ .lo = 0x1E18, .hi = 0x1E18 }, .{ .lo = 0x1E1A, .hi = 0x1E1A }, .{ .lo = 0x1E1C, .hi = 0x1E1C }, .{ .lo = 0x1E1E, .hi = 0x1E1E }, .{ .lo = 0x1E20, .hi = 0x1E20 }, .{ .lo = 0x1E22, .hi = 0x1E22 },
    .{ .lo = 0x1E24, .hi = 0x1E24 }, .{ .lo = 0x1E26, .hi = 0x1E26 }, .{ .lo = 0x1E28, .hi = 0x1E28 }, .{ .lo = 0x1E2A, .hi = 0x1E2A }, .{ .lo = 0x1E2C, .hi = 0x1E2C }, .{ .lo = 0x1E2E, .hi = 0x1E2E }, .{ .lo = 0x1E30, .hi = 0x1E30 }, .{ .lo = 0x1E32, .hi = 0x1E32 },
    .{ .lo = 0x1E34, .hi = 0x1E34 }, .{ .lo = 0x1E36, .hi = 0x1E36 }, .{ .lo = 0x1E38, .hi = 0x1E38 }, .{ .lo = 0x1E3A, .hi = 0x1E3A }, .{ .lo = 0x1E3C, .hi = 0x1E3C }, .{ .lo = 0x1E3E, .hi = 0x1E3E }, .{ .lo = 0x1E40, .hi = 0x1E40 }, .{ .lo = 0x1E42, .hi = 0x1E42 },
    .{ .lo = 0x1E44, .hi = 0x1E44 }, .{ .lo = 0x1E46, .hi = 0x1E46 }, .{ .lo = 0x1E48, .hi = 0x1E48 }, .{ .lo = 0x1E4A, .hi = 0x1E4A }, .{ .lo = 0x1E4C, .hi = 0x1E4C }, .{ .lo = 0x1E4E, .hi = 0x1E4E }, .{ .lo = 0x1E50, .hi = 0x1E50 }, .{ .lo = 0x1E52, .hi = 0x1E52 },
    .{ .lo = 0x1E54, .hi = 0x1E54 }, .{ .lo = 0x1E56, .hi = 0x1E56 }, .{ .lo = 0x1E58, .hi = 0x1E58 }, .{ .lo = 0x1E5A, .hi = 0x1E5A }, .{ .lo = 0x1E5C, .hi = 0x1E5C }, .{ .lo = 0x1E5E, .hi = 0x1E5E }, .{ .lo = 0x1E60, .hi = 0x1E60 }, .{ .lo = 0x1E62, .hi = 0x1E62 },
    .{ .lo = 0x1E64, .hi = 0x1E64 }, .{ .lo = 0x1E66, .hi = 0x1E66 }, .{ .lo = 0x1E68, .hi = 0x1E68 }, .{ .lo = 0x1E6A, .hi = 0x1E6A }, .{ .lo = 0x1E6C, .hi = 0x1E6C }, .{ .lo = 0x1E6E, .hi = 0x1E6E }, .{ .lo = 0x1E70, .hi = 0x1E70 }, .{ .lo = 0x1E72, .hi = 0x1E72 },
    .{ .lo = 0x1E74, .hi = 0x1E74 }, .{ .lo = 0x1E76, .hi = 0x1E76 }, .{ .lo = 0x1E78, .hi = 0x1E78 }, .{ .lo = 0x1E7A, .hi = 0x1E7A }, .{ .lo = 0x1E7C, .hi = 0x1E7C }, .{ .lo = 0x1E7E, .hi = 0x1E7E }, .{ .lo = 0x1E80, .hi = 0x1E80 }, .{ .lo = 0x1E82, .hi = 0x1E82 },
    .{ .lo = 0x1E84, .hi = 0x1E84 }, .{ .lo = 0x1E86, .hi = 0x1E86 }, .{ .lo = 0x1E88, .hi = 0x1E88 }, .{ .lo = 0x1E8A, .hi = 0x1E8A }, .{ .lo = 0x1E8C, .hi = 0x1E8C }, .{ .lo = 0x1E8E, .hi = 0x1E8E }, .{ .lo = 0x1E90, .hi = 0x1E90 }, .{ .lo = 0x1E92, .hi = 0x1E92 },
    .{ .lo = 0x1E94, .hi = 0x1E94 }, .{ .lo = 0x1E9E, .hi = 0x1E9E }, .{ .lo = 0x1EA0, .hi = 0x1EA0 }, .{ .lo = 0x1EA2, .hi = 0x1EA2 }, .{ .lo = 0x1EA4, .hi = 0x1EA4 }, .{ .lo = 0x1EA6, .hi = 0x1EA6 }, .{ .lo = 0x1EA8, .hi = 0x1EA8 }, .{ .lo = 0x1EAA, .hi = 0x1EAA },
    .{ .lo = 0x1EAC, .hi = 0x1EAC }, .{ .lo = 0x1EAE, .hi = 0x1EAE }, .{ .lo = 0x1EB0, .hi = 0x1EB0 }, .{ .lo = 0x1EB2, .hi = 0x1EB2 }, .{ .lo = 0x1EB4, .hi = 0x1EB4 }, .{ .lo = 0x1EB6, .hi = 0x1EB6 }, .{ .lo = 0x1EB8, .hi = 0x1EB8 }, .{ .lo = 0x1EBA, .hi = 0x1EBA },
    .{ .lo = 0x1EBC, .hi = 0x1EBC }, .{ .lo = 0x1EBE, .hi = 0x1EBE }, .{ .lo = 0x1EC0, .hi = 0x1EC0 }, .{ .lo = 0x1EC2, .hi = 0x1EC2 }, .{ .lo = 0x1EC4, .hi = 0x1EC4 }, .{ .lo = 0x1EC6, .hi = 0x1EC6 }, .{ .lo = 0x1EC8, .hi = 0x1EC8 }, .{ .lo = 0x1ECA, .hi = 0x1ECA },
    .{ .lo = 0x1ECC, .hi = 0x1ECC }, .{ .lo = 0x1ECE, .hi = 0x1ECE }, .{ .lo = 0x1ED0, .hi = 0x1ED0 }, .{ .lo = 0x1ED2, .hi = 0x1ED2 }, .{ .lo = 0x1ED4, .hi = 0x1ED4 }, .{ .lo = 0x1ED6, .hi = 0x1ED6 }, .{ .lo = 0x1ED8, .hi = 0x1ED8 }, .{ .lo = 0x1EDA, .hi = 0x1EDA },
    .{ .lo = 0x1EDC, .hi = 0x1EDC }, .{ .lo = 0x1EDE, .hi = 0x1EDE }, .{ .lo = 0x1EE0, .hi = 0x1EE0 }, .{ .lo = 0x1EE2, .hi = 0x1EE2 }, .{ .lo = 0x1EE4, .hi = 0x1EE4 }, .{ .lo = 0x1EE6, .hi = 0x1EE6 }, .{ .lo = 0x1EE8, .hi = 0x1EE8 }, .{ .lo = 0x1EEA, .hi = 0x1EEA },
    .{ .lo = 0x1EEC, .hi = 0x1EEC }, .{ .lo = 0x1EEE, .hi = 0x1EEE }, .{ .lo = 0x1EF0, .hi = 0x1EF0 }, .{ .lo = 0x1EF2, .hi = 0x1EF2 }, .{ .lo = 0x1EF4, .hi = 0x1EF4 }, .{ .lo = 0x1EF6, .hi = 0x1EF6 }, .{ .lo = 0x1EF8, .hi = 0x1EF8 }, .{ .lo = 0x1EFA, .hi = 0x1EFA },
    .{ .lo = 0x1EFC, .hi = 0x1EFC }, .{ .lo = 0x1EFE, .hi = 0x1EFE }, .{ .lo = 0x1F08, .hi = 0x1F0F }, .{ .lo = 0x1F18, .hi = 0x1F1D }, .{ .lo = 0x1F28, .hi = 0x1F2F }, .{ .lo = 0x1F38, .hi = 0x1F3F }, .{ .lo = 0x1F48, .hi = 0x1F4D }, .{ .lo = 0x1F59, .hi = 0x1F59 },
    .{ .lo = 0x1F5B, .hi = 0x1F5B }, .{ .lo = 0x1F5D, .hi = 0x1F5D }, .{ .lo = 0x1F5F, .hi = 0x1F5F }, .{ .lo = 0x1F68, .hi = 0x1F6F }, .{ .lo = 0x1FB8, .hi = 0x1FBB }, .{ .lo = 0x1FC8, .hi = 0x1FCB }, .{ .lo = 0x1FD8, .hi = 0x1FDB }, .{ .lo = 0x1FE8, .hi = 0x1FEC },
    .{ .lo = 0x1FF8, .hi = 0x1FFB }, .{ .lo = 0x2102, .hi = 0x2102 }, .{ .lo = 0x2107, .hi = 0x2107 }, .{ .lo = 0x210B, .hi = 0x210D }, .{ .lo = 0x2110, .hi = 0x2112 }, .{ .lo = 0x2115, .hi = 0x2115 }, .{ .lo = 0x2119, .hi = 0x211D }, .{ .lo = 0x2124, .hi = 0x2124 },
    .{ .lo = 0x2126, .hi = 0x2126 }, .{ .lo = 0x2128, .hi = 0x2128 }, .{ .lo = 0x212A, .hi = 0x212D }, .{ .lo = 0x2130, .hi = 0x2133 }, .{ .lo = 0x213E, .hi = 0x213F }, .{ .lo = 0x2145, .hi = 0x2145 }, .{ .lo = 0x2183, .hi = 0x2183 }, .{ .lo = 0x2C00, .hi = 0x2C2F },
    .{ .lo = 0x2C60, .hi = 0x2C60 }, .{ .lo = 0x2C62, .hi = 0x2C64 }, .{ .lo = 0x2C67, .hi = 0x2C67 }, .{ .lo = 0x2C69, .hi = 0x2C69 }, .{ .lo = 0x2C6B, .hi = 0x2C6B }, .{ .lo = 0x2C6D, .hi = 0x2C70 }, .{ .lo = 0x2C72, .hi = 0x2C72 }, .{ .lo = 0x2C75, .hi = 0x2C75 },
    .{ .lo = 0x2C7E, .hi = 0x2C80 }, .{ .lo = 0x2C82, .hi = 0x2C82 }, .{ .lo = 0x2C84, .hi = 0x2C84 }, .{ .lo = 0x2C86, .hi = 0x2C86 }, .{ .lo = 0x2C88, .hi = 0x2C88 }, .{ .lo = 0x2C8A, .hi = 0x2C8A }, .{ .lo = 0x2C8C, .hi = 0x2C8C }, .{ .lo = 0x2C8E, .hi = 0x2C8E },
    .{ .lo = 0x2C90, .hi = 0x2C90 }, .{ .lo = 0x2C92, .hi = 0x2C92 }, .{ .lo = 0x2C94, .hi = 0x2C94 }, .{ .lo = 0x2C96, .hi = 0x2C96 }, .{ .lo = 0x2C98, .hi = 0x2C98 }, .{ .lo = 0x2C9A, .hi = 0x2C9A }, .{ .lo = 0x2C9C, .hi = 0x2C9C }, .{ .lo = 0x2C9E, .hi = 0x2C9E },
    .{ .lo = 0x2CA0, .hi = 0x2CA0 }, .{ .lo = 0x2CA2, .hi = 0x2CA2 }, .{ .lo = 0x2CA4, .hi = 0x2CA4 }, .{ .lo = 0x2CA6, .hi = 0x2CA6 }, .{ .lo = 0x2CA8, .hi = 0x2CA8 }, .{ .lo = 0x2CAA, .hi = 0x2CAA }, .{ .lo = 0x2CAC, .hi = 0x2CAC }, .{ .lo = 0x2CAE, .hi = 0x2CAE },
    .{ .lo = 0x2CB0, .hi = 0x2CB0 }, .{ .lo = 0x2CB2, .hi = 0x2CB2 }, .{ .lo = 0x2CB4, .hi = 0x2CB4 }, .{ .lo = 0x2CB6, .hi = 0x2CB6 }, .{ .lo = 0x2CB8, .hi = 0x2CB8 }, .{ .lo = 0x2CBA, .hi = 0x2CBA }, .{ .lo = 0x2CBC, .hi = 0x2CBC }, .{ .lo = 0x2CBE, .hi = 0x2CBE },
    .{ .lo = 0x2CC0, .hi = 0x2CC0 }, .{ .lo = 0x2CC2, .hi = 0x2CC2 }, .{ .lo = 0x2CC4, .hi = 0x2CC4 }, .{ .lo = 0x2CC6, .hi = 0x2CC6 }, .{ .lo = 0x2CC8, .hi = 0x2CC8 }, .{ .lo = 0x2CCA, .hi = 0x2CCA }, .{ .lo = 0x2CCC, .hi = 0x2CCC }, .{ .lo = 0x2CCE, .hi = 0x2CCE },
    .{ .lo = 0x2CD0, .hi = 0x2CD0 }, .{ .lo = 0x2CD2, .hi = 0x2CD2 }, .{ .lo = 0x2CD4, .hi = 0x2CD4 }, .{ .lo = 0x2CD6, .hi = 0x2CD6 }, .{ .lo = 0x2CD8, .hi = 0x2CD8 }, .{ .lo = 0x2CDA, .hi = 0x2CDA }, .{ .lo = 0x2CDC, .hi = 0x2CDC }, .{ .lo = 0x2CDE, .hi = 0x2CDE },
    .{ .lo = 0x2CE0, .hi = 0x2CE0 }, .{ .lo = 0x2CE2, .hi = 0x2CE2 }, .{ .lo = 0x2CEB, .hi = 0x2CEB }, .{ .lo = 0x2CED, .hi = 0x2CED }, .{ .lo = 0x2CF2, .hi = 0x2CF2 }, .{ .lo = 0xA640, .hi = 0xA640 }, .{ .lo = 0xA642, .hi = 0xA642 }, .{ .lo = 0xA644, .hi = 0xA644 },
    .{ .lo = 0xA646, .hi = 0xA646 }, .{ .lo = 0xA648, .hi = 0xA648 }, .{ .lo = 0xA64A, .hi = 0xA64A }, .{ .lo = 0xA64C, .hi = 0xA64C }, .{ .lo = 0xA64E, .hi = 0xA64E }, .{ .lo = 0xA650, .hi = 0xA650 }, .{ .lo = 0xA652, .hi = 0xA652 }, .{ .lo = 0xA654, .hi = 0xA654 },
    .{ .lo = 0xA656, .hi = 0xA656 }, .{ .lo = 0xA658, .hi = 0xA658 }, .{ .lo = 0xA65A, .hi = 0xA65A }, .{ .lo = 0xA65C, .hi = 0xA65C }, .{ .lo = 0xA65E, .hi = 0xA65E }, .{ .lo = 0xA660, .hi = 0xA660 }, .{ .lo = 0xA662, .hi = 0xA662 }, .{ .lo = 0xA664, .hi = 0xA664 },
    .{ .lo = 0xA666, .hi = 0xA666 }, .{ .lo = 0xA668, .hi = 0xA668 }, .{ .lo = 0xA66A, .hi = 0xA66A }, .{ .lo = 0xA66C, .hi = 0xA66C }, .{ .lo = 0xA680, .hi = 0xA680 }, .{ .lo = 0xA682, .hi = 0xA682 }, .{ .lo = 0xA684, .hi = 0xA684 }, .{ .lo = 0xA686, .hi = 0xA686 },
    .{ .lo = 0xA688, .hi = 0xA688 }, .{ .lo = 0xA68A, .hi = 0xA68A }, .{ .lo = 0xA68C, .hi = 0xA68C }, .{ .lo = 0xA68E, .hi = 0xA68E }, .{ .lo = 0xA690, .hi = 0xA690 }, .{ .lo = 0xA692, .hi = 0xA692 }, .{ .lo = 0xA694, .hi = 0xA694 }, .{ .lo = 0xA696, .hi = 0xA696 },
    .{ .lo = 0xA698, .hi = 0xA698 }, .{ .lo = 0xA69A, .hi = 0xA69A }, .{ .lo = 0xA722, .hi = 0xA722 }, .{ .lo = 0xA724, .hi = 0xA724 }, .{ .lo = 0xA726, .hi = 0xA726 }, .{ .lo = 0xA728, .hi = 0xA728 }, .{ .lo = 0xA72A, .hi = 0xA72A }, .{ .lo = 0xA72C, .hi = 0xA72C },
    .{ .lo = 0xA72E, .hi = 0xA72E }, .{ .lo = 0xA732, .hi = 0xA732 }, .{ .lo = 0xA734, .hi = 0xA734 }, .{ .lo = 0xA736, .hi = 0xA736 }, .{ .lo = 0xA738, .hi = 0xA738 }, .{ .lo = 0xA73A, .hi = 0xA73A }, .{ .lo = 0xA73C, .hi = 0xA73C }, .{ .lo = 0xA73E, .hi = 0xA73E },
    .{ .lo = 0xA740, .hi = 0xA740 }, .{ .lo = 0xA742, .hi = 0xA742 }, .{ .lo = 0xA744, .hi = 0xA744 }, .{ .lo = 0xA746, .hi = 0xA746 }, .{ .lo = 0xA748, .hi = 0xA748 }, .{ .lo = 0xA74A, .hi = 0xA74A }, .{ .lo = 0xA74C, .hi = 0xA74C }, .{ .lo = 0xA74E, .hi = 0xA74E },
    .{ .lo = 0xA750, .hi = 0xA750 }, .{ .lo = 0xA752, .hi = 0xA752 }, .{ .lo = 0xA754, .hi = 0xA754 }, .{ .lo = 0xA756, .hi = 0xA756 }, .{ .lo = 0xA758, .hi = 0xA758 }, .{ .lo = 0xA75A, .hi = 0xA75A }, .{ .lo = 0xA75C, .hi = 0xA75C }, .{ .lo = 0xA75E, .hi = 0xA75E },
    .{ .lo = 0xA760, .hi = 0xA760 }, .{ .lo = 0xA762, .hi = 0xA762 }, .{ .lo = 0xA764, .hi = 0xA764 }, .{ .lo = 0xA766, .hi = 0xA766 }, .{ .lo = 0xA768, .hi = 0xA768 }, .{ .lo = 0xA76A, .hi = 0xA76A }, .{ .lo = 0xA76C, .hi = 0xA76C }, .{ .lo = 0xA76E, .hi = 0xA76E },
    .{ .lo = 0xA779, .hi = 0xA779 }, .{ .lo = 0xA77B, .hi = 0xA77B }, .{ .lo = 0xA77D, .hi = 0xA77E }, .{ .lo = 0xA780, .hi = 0xA780 }, .{ .lo = 0xA782, .hi = 0xA782 }, .{ .lo = 0xA784, .hi = 0xA784 }, .{ .lo = 0xA786, .hi = 0xA786 }, .{ .lo = 0xA78B, .hi = 0xA78B },
    .{ .lo = 0xA78D, .hi = 0xA78D }, .{ .lo = 0xA790, .hi = 0xA790 }, .{ .lo = 0xA792, .hi = 0xA792 }, .{ .lo = 0xA796, .hi = 0xA796 }, .{ .lo = 0xA798, .hi = 0xA798 }, .{ .lo = 0xA79A, .hi = 0xA79A }, .{ .lo = 0xA79C, .hi = 0xA79C }, .{ .lo = 0xA79E, .hi = 0xA79E },
    .{ .lo = 0xA7A0, .hi = 0xA7A0 }, .{ .lo = 0xA7A2, .hi = 0xA7A2 }, .{ .lo = 0xA7A4, .hi = 0xA7A4 }, .{ .lo = 0xA7A6, .hi = 0xA7A6 }, .{ .lo = 0xA7A8, .hi = 0xA7A8 }, .{ .lo = 0xA7AA, .hi = 0xA7AE }, .{ .lo = 0xA7B0, .hi = 0xA7B4 }, .{ .lo = 0xA7B6, .hi = 0xA7B6 },
    .{ .lo = 0xA7B8, .hi = 0xA7B8 }, .{ .lo = 0xA7BA, .hi = 0xA7BA }, .{ .lo = 0xA7BC, .hi = 0xA7BC }, .{ .lo = 0xA7BE, .hi = 0xA7BE }, .{ .lo = 0xA7C0, .hi = 0xA7C0 }, .{ .lo = 0xA7C2, .hi = 0xA7C2 }, .{ .lo = 0xA7C4, .hi = 0xA7C7 }, .{ .lo = 0xA7C9, .hi = 0xA7C9 },
    .{ .lo = 0xA7CB, .hi = 0xA7CC }, .{ .lo = 0xA7CE, .hi = 0xA7CE }, .{ .lo = 0xA7D0, .hi = 0xA7D0 }, .{ .lo = 0xA7D2, .hi = 0xA7D2 }, .{ .lo = 0xA7D4, .hi = 0xA7D4 }, .{ .lo = 0xA7D6, .hi = 0xA7D6 }, .{ .lo = 0xA7D8, .hi = 0xA7D8 }, .{ .lo = 0xA7DA, .hi = 0xA7DA },
    .{ .lo = 0xA7DC, .hi = 0xA7DC }, .{ .lo = 0xA7F5, .hi = 0xA7F5 }, .{ .lo = 0xFF21, .hi = 0xFF3A }, .{ .lo = 0x10400, .hi = 0x10427 }, .{ .lo = 0x104B0, .hi = 0x104D3 }, .{ .lo = 0x10570, .hi = 0x1057A }, .{ .lo = 0x1057C, .hi = 0x1058A }, .{ .lo = 0x1058C, .hi = 0x10592 },
    .{ .lo = 0x10594, .hi = 0x10595 }, .{ .lo = 0x10C80, .hi = 0x10CB2 }, .{ .lo = 0x10D50, .hi = 0x10D65 }, .{ .lo = 0x118A0, .hi = 0x118BF }, .{ .lo = 0x16E40, .hi = 0x16E5F }, .{ .lo = 0x16EA0, .hi = 0x16EB8 }, .{ .lo = 0x1D400, .hi = 0x1D419 }, .{ .lo = 0x1D434, .hi = 0x1D44D },
    .{ .lo = 0x1D468, .hi = 0x1D481 }, .{ .lo = 0x1D49C, .hi = 0x1D49C }, .{ .lo = 0x1D49E, .hi = 0x1D49F }, .{ .lo = 0x1D4A2, .hi = 0x1D4A2 }, .{ .lo = 0x1D4A5, .hi = 0x1D4A6 }, .{ .lo = 0x1D4A9, .hi = 0x1D4AC }, .{ .lo = 0x1D4AE, .hi = 0x1D4B5 }, .{ .lo = 0x1D4D0, .hi = 0x1D4E9 },
    .{ .lo = 0x1D504, .hi = 0x1D505 }, .{ .lo = 0x1D507, .hi = 0x1D50A }, .{ .lo = 0x1D50D, .hi = 0x1D514 }, .{ .lo = 0x1D516, .hi = 0x1D51C }, .{ .lo = 0x1D538, .hi = 0x1D539 }, .{ .lo = 0x1D53B, .hi = 0x1D53E }, .{ .lo = 0x1D540, .hi = 0x1D544 }, .{ .lo = 0x1D546, .hi = 0x1D546 },
    .{ .lo = 0x1D54A, .hi = 0x1D550 }, .{ .lo = 0x1D56C, .hi = 0x1D585 }, .{ .lo = 0x1D5A0, .hi = 0x1D5B9 }, .{ .lo = 0x1D5D4, .hi = 0x1D5ED }, .{ .lo = 0x1D608, .hi = 0x1D621 }, .{ .lo = 0x1D63C, .hi = 0x1D655 }, .{ .lo = 0x1D670, .hi = 0x1D689 }, .{ .lo = 0x1D6A8, .hi = 0x1D6C0 },
    .{ .lo = 0x1D6E2, .hi = 0x1D6FA }, .{ .lo = 0x1D71C, .hi = 0x1D734 }, .{ .lo = 0x1D756, .hi = 0x1D76E }, .{ .lo = 0x1D790, .hi = 0x1D7A8 }, .{ .lo = 0x1D7CA, .hi = 0x1D7CA }, .{ .lo = 0x1E900, .hi = 0x1E921 },
};

const unicode_lower_ranges = [_]CpRange{
    .{ .lo = 0xB5, .hi = 0xB5 }, .{ .lo = 0xDF, .hi = 0xF6 }, .{ .lo = 0xF8, .hi = 0xFF }, .{ .lo = 0x101, .hi = 0x101 }, .{ .lo = 0x103, .hi = 0x103 }, .{ .lo = 0x105, .hi = 0x105 }, .{ .lo = 0x107, .hi = 0x107 }, .{ .lo = 0x109, .hi = 0x109 },
    .{ .lo = 0x10B, .hi = 0x10B }, .{ .lo = 0x10D, .hi = 0x10D }, .{ .lo = 0x10F, .hi = 0x10F }, .{ .lo = 0x111, .hi = 0x111 }, .{ .lo = 0x113, .hi = 0x113 }, .{ .lo = 0x115, .hi = 0x115 }, .{ .lo = 0x117, .hi = 0x117 }, .{ .lo = 0x119, .hi = 0x119 },
    .{ .lo = 0x11B, .hi = 0x11B }, .{ .lo = 0x11D, .hi = 0x11D }, .{ .lo = 0x11F, .hi = 0x11F }, .{ .lo = 0x121, .hi = 0x121 }, .{ .lo = 0x123, .hi = 0x123 }, .{ .lo = 0x125, .hi = 0x125 }, .{ .lo = 0x127, .hi = 0x127 }, .{ .lo = 0x129, .hi = 0x129 },
    .{ .lo = 0x12B, .hi = 0x12B }, .{ .lo = 0x12D, .hi = 0x12D }, .{ .lo = 0x12F, .hi = 0x12F }, .{ .lo = 0x131, .hi = 0x131 }, .{ .lo = 0x133, .hi = 0x133 }, .{ .lo = 0x135, .hi = 0x135 }, .{ .lo = 0x137, .hi = 0x138 }, .{ .lo = 0x13A, .hi = 0x13A },
    .{ .lo = 0x13C, .hi = 0x13C }, .{ .lo = 0x13E, .hi = 0x13E }, .{ .lo = 0x140, .hi = 0x140 }, .{ .lo = 0x142, .hi = 0x142 }, .{ .lo = 0x144, .hi = 0x144 }, .{ .lo = 0x146, .hi = 0x146 }, .{ .lo = 0x148, .hi = 0x149 }, .{ .lo = 0x14B, .hi = 0x14B },
    .{ .lo = 0x14D, .hi = 0x14D }, .{ .lo = 0x14F, .hi = 0x14F }, .{ .lo = 0x151, .hi = 0x151 }, .{ .lo = 0x153, .hi = 0x153 }, .{ .lo = 0x155, .hi = 0x155 }, .{ .lo = 0x157, .hi = 0x157 }, .{ .lo = 0x159, .hi = 0x159 }, .{ .lo = 0x15B, .hi = 0x15B },
    .{ .lo = 0x15D, .hi = 0x15D }, .{ .lo = 0x15F, .hi = 0x15F }, .{ .lo = 0x161, .hi = 0x161 }, .{ .lo = 0x163, .hi = 0x163 }, .{ .lo = 0x165, .hi = 0x165 }, .{ .lo = 0x167, .hi = 0x167 }, .{ .lo = 0x169, .hi = 0x169 }, .{ .lo = 0x16B, .hi = 0x16B },
    .{ .lo = 0x16D, .hi = 0x16D }, .{ .lo = 0x16F, .hi = 0x16F }, .{ .lo = 0x171, .hi = 0x171 }, .{ .lo = 0x173, .hi = 0x173 }, .{ .lo = 0x175, .hi = 0x175 }, .{ .lo = 0x177, .hi = 0x177 }, .{ .lo = 0x17A, .hi = 0x17A }, .{ .lo = 0x17C, .hi = 0x17C },
    .{ .lo = 0x17E, .hi = 0x180 }, .{ .lo = 0x183, .hi = 0x183 }, .{ .lo = 0x185, .hi = 0x185 }, .{ .lo = 0x188, .hi = 0x188 }, .{ .lo = 0x18C, .hi = 0x18D }, .{ .lo = 0x192, .hi = 0x192 }, .{ .lo = 0x195, .hi = 0x195 }, .{ .lo = 0x199, .hi = 0x19B },
    .{ .lo = 0x19E, .hi = 0x19E }, .{ .lo = 0x1A1, .hi = 0x1A1 }, .{ .lo = 0x1A3, .hi = 0x1A3 }, .{ .lo = 0x1A5, .hi = 0x1A5 }, .{ .lo = 0x1A8, .hi = 0x1A8 }, .{ .lo = 0x1AA, .hi = 0x1AB }, .{ .lo = 0x1AD, .hi = 0x1AD }, .{ .lo = 0x1B0, .hi = 0x1B0 },
    .{ .lo = 0x1B4, .hi = 0x1B4 }, .{ .lo = 0x1B6, .hi = 0x1B6 }, .{ .lo = 0x1B9, .hi = 0x1BA }, .{ .lo = 0x1BD, .hi = 0x1BF }, .{ .lo = 0x1C6, .hi = 0x1C6 }, .{ .lo = 0x1C9, .hi = 0x1C9 }, .{ .lo = 0x1CC, .hi = 0x1CC }, .{ .lo = 0x1CE, .hi = 0x1CE },
    .{ .lo = 0x1D0, .hi = 0x1D0 }, .{ .lo = 0x1D2, .hi = 0x1D2 }, .{ .lo = 0x1D4, .hi = 0x1D4 }, .{ .lo = 0x1D6, .hi = 0x1D6 }, .{ .lo = 0x1D8, .hi = 0x1D8 }, .{ .lo = 0x1DA, .hi = 0x1DA }, .{ .lo = 0x1DC, .hi = 0x1DD }, .{ .lo = 0x1DF, .hi = 0x1DF },
    .{ .lo = 0x1E1, .hi = 0x1E1 }, .{ .lo = 0x1E3, .hi = 0x1E3 }, .{ .lo = 0x1E5, .hi = 0x1E5 }, .{ .lo = 0x1E7, .hi = 0x1E7 }, .{ .lo = 0x1E9, .hi = 0x1E9 }, .{ .lo = 0x1EB, .hi = 0x1EB }, .{ .lo = 0x1ED, .hi = 0x1ED }, .{ .lo = 0x1EF, .hi = 0x1F0 },
    .{ .lo = 0x1F3, .hi = 0x1F3 }, .{ .lo = 0x1F5, .hi = 0x1F5 }, .{ .lo = 0x1F9, .hi = 0x1F9 }, .{ .lo = 0x1FB, .hi = 0x1FB }, .{ .lo = 0x1FD, .hi = 0x1FD }, .{ .lo = 0x1FF, .hi = 0x1FF }, .{ .lo = 0x201, .hi = 0x201 }, .{ .lo = 0x203, .hi = 0x203 },
    .{ .lo = 0x205, .hi = 0x205 }, .{ .lo = 0x207, .hi = 0x207 }, .{ .lo = 0x209, .hi = 0x209 }, .{ .lo = 0x20B, .hi = 0x20B }, .{ .lo = 0x20D, .hi = 0x20D }, .{ .lo = 0x20F, .hi = 0x20F }, .{ .lo = 0x211, .hi = 0x211 }, .{ .lo = 0x213, .hi = 0x213 },
    .{ .lo = 0x215, .hi = 0x215 }, .{ .lo = 0x217, .hi = 0x217 }, .{ .lo = 0x219, .hi = 0x219 }, .{ .lo = 0x21B, .hi = 0x21B }, .{ .lo = 0x21D, .hi = 0x21D }, .{ .lo = 0x21F, .hi = 0x21F }, .{ .lo = 0x221, .hi = 0x221 }, .{ .lo = 0x223, .hi = 0x223 },
    .{ .lo = 0x225, .hi = 0x225 }, .{ .lo = 0x227, .hi = 0x227 }, .{ .lo = 0x229, .hi = 0x229 }, .{ .lo = 0x22B, .hi = 0x22B }, .{ .lo = 0x22D, .hi = 0x22D }, .{ .lo = 0x22F, .hi = 0x22F }, .{ .lo = 0x231, .hi = 0x231 }, .{ .lo = 0x233, .hi = 0x239 },
    .{ .lo = 0x23C, .hi = 0x23C }, .{ .lo = 0x23F, .hi = 0x240 }, .{ .lo = 0x242, .hi = 0x242 }, .{ .lo = 0x247, .hi = 0x247 }, .{ .lo = 0x249, .hi = 0x249 }, .{ .lo = 0x24B, .hi = 0x24B }, .{ .lo = 0x24D, .hi = 0x24D }, .{ .lo = 0x24F, .hi = 0x293 },
    .{ .lo = 0x296, .hi = 0x2AF }, .{ .lo = 0x371, .hi = 0x371 }, .{ .lo = 0x373, .hi = 0x373 }, .{ .lo = 0x377, .hi = 0x377 }, .{ .lo = 0x37B, .hi = 0x37D }, .{ .lo = 0x390, .hi = 0x390 }, .{ .lo = 0x3AC, .hi = 0x3CE }, .{ .lo = 0x3D0, .hi = 0x3D1 },
    .{ .lo = 0x3D5, .hi = 0x3D7 }, .{ .lo = 0x3D9, .hi = 0x3D9 }, .{ .lo = 0x3DB, .hi = 0x3DB }, .{ .lo = 0x3DD, .hi = 0x3DD }, .{ .lo = 0x3DF, .hi = 0x3DF }, .{ .lo = 0x3E1, .hi = 0x3E1 }, .{ .lo = 0x3E3, .hi = 0x3E3 }, .{ .lo = 0x3E5, .hi = 0x3E5 },
    .{ .lo = 0x3E7, .hi = 0x3E7 }, .{ .lo = 0x3E9, .hi = 0x3E9 }, .{ .lo = 0x3EB, .hi = 0x3EB }, .{ .lo = 0x3ED, .hi = 0x3ED }, .{ .lo = 0x3EF, .hi = 0x3F3 }, .{ .lo = 0x3F5, .hi = 0x3F5 }, .{ .lo = 0x3F8, .hi = 0x3F8 }, .{ .lo = 0x3FB, .hi = 0x3FC },
    .{ .lo = 0x430, .hi = 0x45F }, .{ .lo = 0x461, .hi = 0x461 }, .{ .lo = 0x463, .hi = 0x463 }, .{ .lo = 0x465, .hi = 0x465 }, .{ .lo = 0x467, .hi = 0x467 }, .{ .lo = 0x469, .hi = 0x469 }, .{ .lo = 0x46B, .hi = 0x46B }, .{ .lo = 0x46D, .hi = 0x46D },
    .{ .lo = 0x46F, .hi = 0x46F }, .{ .lo = 0x471, .hi = 0x471 }, .{ .lo = 0x473, .hi = 0x473 }, .{ .lo = 0x475, .hi = 0x475 }, .{ .lo = 0x477, .hi = 0x477 }, .{ .lo = 0x479, .hi = 0x479 }, .{ .lo = 0x47B, .hi = 0x47B }, .{ .lo = 0x47D, .hi = 0x47D },
    .{ .lo = 0x47F, .hi = 0x47F }, .{ .lo = 0x481, .hi = 0x481 }, .{ .lo = 0x48B, .hi = 0x48B }, .{ .lo = 0x48D, .hi = 0x48D }, .{ .lo = 0x48F, .hi = 0x48F }, .{ .lo = 0x491, .hi = 0x491 }, .{ .lo = 0x493, .hi = 0x493 }, .{ .lo = 0x495, .hi = 0x495 },
    .{ .lo = 0x497, .hi = 0x497 }, .{ .lo = 0x499, .hi = 0x499 }, .{ .lo = 0x49B, .hi = 0x49B }, .{ .lo = 0x49D, .hi = 0x49D }, .{ .lo = 0x49F, .hi = 0x49F }, .{ .lo = 0x4A1, .hi = 0x4A1 }, .{ .lo = 0x4A3, .hi = 0x4A3 }, .{ .lo = 0x4A5, .hi = 0x4A5 },
    .{ .lo = 0x4A7, .hi = 0x4A7 }, .{ .lo = 0x4A9, .hi = 0x4A9 }, .{ .lo = 0x4AB, .hi = 0x4AB }, .{ .lo = 0x4AD, .hi = 0x4AD }, .{ .lo = 0x4AF, .hi = 0x4AF }, .{ .lo = 0x4B1, .hi = 0x4B1 }, .{ .lo = 0x4B3, .hi = 0x4B3 }, .{ .lo = 0x4B5, .hi = 0x4B5 },
    .{ .lo = 0x4B7, .hi = 0x4B7 }, .{ .lo = 0x4B9, .hi = 0x4B9 }, .{ .lo = 0x4BB, .hi = 0x4BB }, .{ .lo = 0x4BD, .hi = 0x4BD }, .{ .lo = 0x4BF, .hi = 0x4BF }, .{ .lo = 0x4C2, .hi = 0x4C2 }, .{ .lo = 0x4C4, .hi = 0x4C4 }, .{ .lo = 0x4C6, .hi = 0x4C6 },
    .{ .lo = 0x4C8, .hi = 0x4C8 }, .{ .lo = 0x4CA, .hi = 0x4CA }, .{ .lo = 0x4CC, .hi = 0x4CC }, .{ .lo = 0x4CE, .hi = 0x4CF }, .{ .lo = 0x4D1, .hi = 0x4D1 }, .{ .lo = 0x4D3, .hi = 0x4D3 }, .{ .lo = 0x4D5, .hi = 0x4D5 }, .{ .lo = 0x4D7, .hi = 0x4D7 },
    .{ .lo = 0x4D9, .hi = 0x4D9 }, .{ .lo = 0x4DB, .hi = 0x4DB }, .{ .lo = 0x4DD, .hi = 0x4DD }, .{ .lo = 0x4DF, .hi = 0x4DF }, .{ .lo = 0x4E1, .hi = 0x4E1 }, .{ .lo = 0x4E3, .hi = 0x4E3 }, .{ .lo = 0x4E5, .hi = 0x4E5 }, .{ .lo = 0x4E7, .hi = 0x4E7 },
    .{ .lo = 0x4E9, .hi = 0x4E9 }, .{ .lo = 0x4EB, .hi = 0x4EB }, .{ .lo = 0x4ED, .hi = 0x4ED }, .{ .lo = 0x4EF, .hi = 0x4EF }, .{ .lo = 0x4F1, .hi = 0x4F1 }, .{ .lo = 0x4F3, .hi = 0x4F3 }, .{ .lo = 0x4F5, .hi = 0x4F5 }, .{ .lo = 0x4F7, .hi = 0x4F7 },
    .{ .lo = 0x4F9, .hi = 0x4F9 }, .{ .lo = 0x4FB, .hi = 0x4FB }, .{ .lo = 0x4FD, .hi = 0x4FD }, .{ .lo = 0x4FF, .hi = 0x4FF }, .{ .lo = 0x501, .hi = 0x501 }, .{ .lo = 0x503, .hi = 0x503 }, .{ .lo = 0x505, .hi = 0x505 }, .{ .lo = 0x507, .hi = 0x507 },
    .{ .lo = 0x509, .hi = 0x509 }, .{ .lo = 0x50B, .hi = 0x50B }, .{ .lo = 0x50D, .hi = 0x50D }, .{ .lo = 0x50F, .hi = 0x50F }, .{ .lo = 0x511, .hi = 0x511 }, .{ .lo = 0x513, .hi = 0x513 }, .{ .lo = 0x515, .hi = 0x515 }, .{ .lo = 0x517, .hi = 0x517 },
    .{ .lo = 0x519, .hi = 0x519 }, .{ .lo = 0x51B, .hi = 0x51B }, .{ .lo = 0x51D, .hi = 0x51D }, .{ .lo = 0x51F, .hi = 0x51F }, .{ .lo = 0x521, .hi = 0x521 }, .{ .lo = 0x523, .hi = 0x523 }, .{ .lo = 0x525, .hi = 0x525 }, .{ .lo = 0x527, .hi = 0x527 },
    .{ .lo = 0x529, .hi = 0x529 }, .{ .lo = 0x52B, .hi = 0x52B }, .{ .lo = 0x52D, .hi = 0x52D }, .{ .lo = 0x52F, .hi = 0x52F }, .{ .lo = 0x560, .hi = 0x588 }, .{ .lo = 0x10D0, .hi = 0x10FA }, .{ .lo = 0x10FD, .hi = 0x10FF }, .{ .lo = 0x13F8, .hi = 0x13FD },
    .{ .lo = 0x1C80, .hi = 0x1C88 }, .{ .lo = 0x1C8A, .hi = 0x1C8A }, .{ .lo = 0x1D00, .hi = 0x1D2B }, .{ .lo = 0x1D6B, .hi = 0x1D77 }, .{ .lo = 0x1D79, .hi = 0x1D9A }, .{ .lo = 0x1E01, .hi = 0x1E01 }, .{ .lo = 0x1E03, .hi = 0x1E03 }, .{ .lo = 0x1E05, .hi = 0x1E05 },
    .{ .lo = 0x1E07, .hi = 0x1E07 }, .{ .lo = 0x1E09, .hi = 0x1E09 }, .{ .lo = 0x1E0B, .hi = 0x1E0B }, .{ .lo = 0x1E0D, .hi = 0x1E0D }, .{ .lo = 0x1E0F, .hi = 0x1E0F }, .{ .lo = 0x1E11, .hi = 0x1E11 }, .{ .lo = 0x1E13, .hi = 0x1E13 }, .{ .lo = 0x1E15, .hi = 0x1E15 },
    .{ .lo = 0x1E17, .hi = 0x1E17 }, .{ .lo = 0x1E19, .hi = 0x1E19 }, .{ .lo = 0x1E1B, .hi = 0x1E1B }, .{ .lo = 0x1E1D, .hi = 0x1E1D }, .{ .lo = 0x1E1F, .hi = 0x1E1F }, .{ .lo = 0x1E21, .hi = 0x1E21 }, .{ .lo = 0x1E23, .hi = 0x1E23 }, .{ .lo = 0x1E25, .hi = 0x1E25 },
    .{ .lo = 0x1E27, .hi = 0x1E27 }, .{ .lo = 0x1E29, .hi = 0x1E29 }, .{ .lo = 0x1E2B, .hi = 0x1E2B }, .{ .lo = 0x1E2D, .hi = 0x1E2D }, .{ .lo = 0x1E2F, .hi = 0x1E2F }, .{ .lo = 0x1E31, .hi = 0x1E31 }, .{ .lo = 0x1E33, .hi = 0x1E33 }, .{ .lo = 0x1E35, .hi = 0x1E35 },
    .{ .lo = 0x1E37, .hi = 0x1E37 }, .{ .lo = 0x1E39, .hi = 0x1E39 }, .{ .lo = 0x1E3B, .hi = 0x1E3B }, .{ .lo = 0x1E3D, .hi = 0x1E3D }, .{ .lo = 0x1E3F, .hi = 0x1E3F }, .{ .lo = 0x1E41, .hi = 0x1E41 }, .{ .lo = 0x1E43, .hi = 0x1E43 }, .{ .lo = 0x1E45, .hi = 0x1E45 },
    .{ .lo = 0x1E47, .hi = 0x1E47 }, .{ .lo = 0x1E49, .hi = 0x1E49 }, .{ .lo = 0x1E4B, .hi = 0x1E4B }, .{ .lo = 0x1E4D, .hi = 0x1E4D }, .{ .lo = 0x1E4F, .hi = 0x1E4F }, .{ .lo = 0x1E51, .hi = 0x1E51 }, .{ .lo = 0x1E53, .hi = 0x1E53 }, .{ .lo = 0x1E55, .hi = 0x1E55 },
    .{ .lo = 0x1E57, .hi = 0x1E57 }, .{ .lo = 0x1E59, .hi = 0x1E59 }, .{ .lo = 0x1E5B, .hi = 0x1E5B }, .{ .lo = 0x1E5D, .hi = 0x1E5D }, .{ .lo = 0x1E5F, .hi = 0x1E5F }, .{ .lo = 0x1E61, .hi = 0x1E61 }, .{ .lo = 0x1E63, .hi = 0x1E63 }, .{ .lo = 0x1E65, .hi = 0x1E65 },
    .{ .lo = 0x1E67, .hi = 0x1E67 }, .{ .lo = 0x1E69, .hi = 0x1E69 }, .{ .lo = 0x1E6B, .hi = 0x1E6B }, .{ .lo = 0x1E6D, .hi = 0x1E6D }, .{ .lo = 0x1E6F, .hi = 0x1E6F }, .{ .lo = 0x1E71, .hi = 0x1E71 }, .{ .lo = 0x1E73, .hi = 0x1E73 }, .{ .lo = 0x1E75, .hi = 0x1E75 },
    .{ .lo = 0x1E77, .hi = 0x1E77 }, .{ .lo = 0x1E79, .hi = 0x1E79 }, .{ .lo = 0x1E7B, .hi = 0x1E7B }, .{ .lo = 0x1E7D, .hi = 0x1E7D }, .{ .lo = 0x1E7F, .hi = 0x1E7F }, .{ .lo = 0x1E81, .hi = 0x1E81 }, .{ .lo = 0x1E83, .hi = 0x1E83 }, .{ .lo = 0x1E85, .hi = 0x1E85 },
    .{ .lo = 0x1E87, .hi = 0x1E87 }, .{ .lo = 0x1E89, .hi = 0x1E89 }, .{ .lo = 0x1E8B, .hi = 0x1E8B }, .{ .lo = 0x1E8D, .hi = 0x1E8D }, .{ .lo = 0x1E8F, .hi = 0x1E8F }, .{ .lo = 0x1E91, .hi = 0x1E91 }, .{ .lo = 0x1E93, .hi = 0x1E93 }, .{ .lo = 0x1E95, .hi = 0x1E9D },
    .{ .lo = 0x1E9F, .hi = 0x1E9F }, .{ .lo = 0x1EA1, .hi = 0x1EA1 }, .{ .lo = 0x1EA3, .hi = 0x1EA3 }, .{ .lo = 0x1EA5, .hi = 0x1EA5 }, .{ .lo = 0x1EA7, .hi = 0x1EA7 }, .{ .lo = 0x1EA9, .hi = 0x1EA9 }, .{ .lo = 0x1EAB, .hi = 0x1EAB }, .{ .lo = 0x1EAD, .hi = 0x1EAD },
    .{ .lo = 0x1EAF, .hi = 0x1EAF }, .{ .lo = 0x1EB1, .hi = 0x1EB1 }, .{ .lo = 0x1EB3, .hi = 0x1EB3 }, .{ .lo = 0x1EB5, .hi = 0x1EB5 }, .{ .lo = 0x1EB7, .hi = 0x1EB7 }, .{ .lo = 0x1EB9, .hi = 0x1EB9 }, .{ .lo = 0x1EBB, .hi = 0x1EBB }, .{ .lo = 0x1EBD, .hi = 0x1EBD },
    .{ .lo = 0x1EBF, .hi = 0x1EBF }, .{ .lo = 0x1EC1, .hi = 0x1EC1 }, .{ .lo = 0x1EC3, .hi = 0x1EC3 }, .{ .lo = 0x1EC5, .hi = 0x1EC5 }, .{ .lo = 0x1EC7, .hi = 0x1EC7 }, .{ .lo = 0x1EC9, .hi = 0x1EC9 }, .{ .lo = 0x1ECB, .hi = 0x1ECB }, .{ .lo = 0x1ECD, .hi = 0x1ECD },
    .{ .lo = 0x1ECF, .hi = 0x1ECF }, .{ .lo = 0x1ED1, .hi = 0x1ED1 }, .{ .lo = 0x1ED3, .hi = 0x1ED3 }, .{ .lo = 0x1ED5, .hi = 0x1ED5 }, .{ .lo = 0x1ED7, .hi = 0x1ED7 }, .{ .lo = 0x1ED9, .hi = 0x1ED9 }, .{ .lo = 0x1EDB, .hi = 0x1EDB }, .{ .lo = 0x1EDD, .hi = 0x1EDD },
    .{ .lo = 0x1EDF, .hi = 0x1EDF }, .{ .lo = 0x1EE1, .hi = 0x1EE1 }, .{ .lo = 0x1EE3, .hi = 0x1EE3 }, .{ .lo = 0x1EE5, .hi = 0x1EE5 }, .{ .lo = 0x1EE7, .hi = 0x1EE7 }, .{ .lo = 0x1EE9, .hi = 0x1EE9 }, .{ .lo = 0x1EEB, .hi = 0x1EEB }, .{ .lo = 0x1EED, .hi = 0x1EED },
    .{ .lo = 0x1EEF, .hi = 0x1EEF }, .{ .lo = 0x1EF1, .hi = 0x1EF1 }, .{ .lo = 0x1EF3, .hi = 0x1EF3 }, .{ .lo = 0x1EF5, .hi = 0x1EF5 }, .{ .lo = 0x1EF7, .hi = 0x1EF7 }, .{ .lo = 0x1EF9, .hi = 0x1EF9 }, .{ .lo = 0x1EFB, .hi = 0x1EFB }, .{ .lo = 0x1EFD, .hi = 0x1EFD },
    .{ .lo = 0x1EFF, .hi = 0x1F07 }, .{ .lo = 0x1F10, .hi = 0x1F15 }, .{ .lo = 0x1F20, .hi = 0x1F27 }, .{ .lo = 0x1F30, .hi = 0x1F37 }, .{ .lo = 0x1F40, .hi = 0x1F45 }, .{ .lo = 0x1F50, .hi = 0x1F57 }, .{ .lo = 0x1F60, .hi = 0x1F67 }, .{ .lo = 0x1F70, .hi = 0x1F7D },
    .{ .lo = 0x1F80, .hi = 0x1F87 }, .{ .lo = 0x1F90, .hi = 0x1F97 }, .{ .lo = 0x1FA0, .hi = 0x1FA7 }, .{ .lo = 0x1FB0, .hi = 0x1FB4 }, .{ .lo = 0x1FB6, .hi = 0x1FB7 }, .{ .lo = 0x1FBE, .hi = 0x1FBE }, .{ .lo = 0x1FC2, .hi = 0x1FC4 }, .{ .lo = 0x1FC6, .hi = 0x1FC7 },
    .{ .lo = 0x1FD0, .hi = 0x1FD3 }, .{ .lo = 0x1FD6, .hi = 0x1FD7 }, .{ .lo = 0x1FE0, .hi = 0x1FE7 }, .{ .lo = 0x1FF2, .hi = 0x1FF4 }, .{ .lo = 0x1FF6, .hi = 0x1FF7 }, .{ .lo = 0x210A, .hi = 0x210A }, .{ .lo = 0x210E, .hi = 0x210F }, .{ .lo = 0x2113, .hi = 0x2113 },
    .{ .lo = 0x212F, .hi = 0x212F }, .{ .lo = 0x2134, .hi = 0x2134 }, .{ .lo = 0x2139, .hi = 0x2139 }, .{ .lo = 0x213C, .hi = 0x213D }, .{ .lo = 0x2146, .hi = 0x2149 }, .{ .lo = 0x214E, .hi = 0x214E }, .{ .lo = 0x2184, .hi = 0x2184 }, .{ .lo = 0x2C30, .hi = 0x2C5F },
    .{ .lo = 0x2C61, .hi = 0x2C61 }, .{ .lo = 0x2C65, .hi = 0x2C66 }, .{ .lo = 0x2C68, .hi = 0x2C68 }, .{ .lo = 0x2C6A, .hi = 0x2C6A }, .{ .lo = 0x2C6C, .hi = 0x2C6C }, .{ .lo = 0x2C71, .hi = 0x2C71 }, .{ .lo = 0x2C73, .hi = 0x2C74 }, .{ .lo = 0x2C76, .hi = 0x2C7B },
    .{ .lo = 0x2C81, .hi = 0x2C81 }, .{ .lo = 0x2C83, .hi = 0x2C83 }, .{ .lo = 0x2C85, .hi = 0x2C85 }, .{ .lo = 0x2C87, .hi = 0x2C87 }, .{ .lo = 0x2C89, .hi = 0x2C89 }, .{ .lo = 0x2C8B, .hi = 0x2C8B }, .{ .lo = 0x2C8D, .hi = 0x2C8D }, .{ .lo = 0x2C8F, .hi = 0x2C8F },
    .{ .lo = 0x2C91, .hi = 0x2C91 }, .{ .lo = 0x2C93, .hi = 0x2C93 }, .{ .lo = 0x2C95, .hi = 0x2C95 }, .{ .lo = 0x2C97, .hi = 0x2C97 }, .{ .lo = 0x2C99, .hi = 0x2C99 }, .{ .lo = 0x2C9B, .hi = 0x2C9B }, .{ .lo = 0x2C9D, .hi = 0x2C9D }, .{ .lo = 0x2C9F, .hi = 0x2C9F },
    .{ .lo = 0x2CA1, .hi = 0x2CA1 }, .{ .lo = 0x2CA3, .hi = 0x2CA3 }, .{ .lo = 0x2CA5, .hi = 0x2CA5 }, .{ .lo = 0x2CA7, .hi = 0x2CA7 }, .{ .lo = 0x2CA9, .hi = 0x2CA9 }, .{ .lo = 0x2CAB, .hi = 0x2CAB }, .{ .lo = 0x2CAD, .hi = 0x2CAD }, .{ .lo = 0x2CAF, .hi = 0x2CAF },
    .{ .lo = 0x2CB1, .hi = 0x2CB1 }, .{ .lo = 0x2CB3, .hi = 0x2CB3 }, .{ .lo = 0x2CB5, .hi = 0x2CB5 }, .{ .lo = 0x2CB7, .hi = 0x2CB7 }, .{ .lo = 0x2CB9, .hi = 0x2CB9 }, .{ .lo = 0x2CBB, .hi = 0x2CBB }, .{ .lo = 0x2CBD, .hi = 0x2CBD }, .{ .lo = 0x2CBF, .hi = 0x2CBF },
    .{ .lo = 0x2CC1, .hi = 0x2CC1 }, .{ .lo = 0x2CC3, .hi = 0x2CC3 }, .{ .lo = 0x2CC5, .hi = 0x2CC5 }, .{ .lo = 0x2CC7, .hi = 0x2CC7 }, .{ .lo = 0x2CC9, .hi = 0x2CC9 }, .{ .lo = 0x2CCB, .hi = 0x2CCB }, .{ .lo = 0x2CCD, .hi = 0x2CCD }, .{ .lo = 0x2CCF, .hi = 0x2CCF },
    .{ .lo = 0x2CD1, .hi = 0x2CD1 }, .{ .lo = 0x2CD3, .hi = 0x2CD3 }, .{ .lo = 0x2CD5, .hi = 0x2CD5 }, .{ .lo = 0x2CD7, .hi = 0x2CD7 }, .{ .lo = 0x2CD9, .hi = 0x2CD9 }, .{ .lo = 0x2CDB, .hi = 0x2CDB }, .{ .lo = 0x2CDD, .hi = 0x2CDD }, .{ .lo = 0x2CDF, .hi = 0x2CDF },
    .{ .lo = 0x2CE1, .hi = 0x2CE1 }, .{ .lo = 0x2CE3, .hi = 0x2CE4 }, .{ .lo = 0x2CEC, .hi = 0x2CEC }, .{ .lo = 0x2CEE, .hi = 0x2CEE }, .{ .lo = 0x2CF3, .hi = 0x2CF3 }, .{ .lo = 0x2D00, .hi = 0x2D25 }, .{ .lo = 0x2D27, .hi = 0x2D27 }, .{ .lo = 0x2D2D, .hi = 0x2D2D },
    .{ .lo = 0xA641, .hi = 0xA641 }, .{ .lo = 0xA643, .hi = 0xA643 }, .{ .lo = 0xA645, .hi = 0xA645 }, .{ .lo = 0xA647, .hi = 0xA647 }, .{ .lo = 0xA649, .hi = 0xA649 }, .{ .lo = 0xA64B, .hi = 0xA64B }, .{ .lo = 0xA64D, .hi = 0xA64D }, .{ .lo = 0xA64F, .hi = 0xA64F },
    .{ .lo = 0xA651, .hi = 0xA651 }, .{ .lo = 0xA653, .hi = 0xA653 }, .{ .lo = 0xA655, .hi = 0xA655 }, .{ .lo = 0xA657, .hi = 0xA657 }, .{ .lo = 0xA659, .hi = 0xA659 }, .{ .lo = 0xA65B, .hi = 0xA65B }, .{ .lo = 0xA65D, .hi = 0xA65D }, .{ .lo = 0xA65F, .hi = 0xA65F },
    .{ .lo = 0xA661, .hi = 0xA661 }, .{ .lo = 0xA663, .hi = 0xA663 }, .{ .lo = 0xA665, .hi = 0xA665 }, .{ .lo = 0xA667, .hi = 0xA667 }, .{ .lo = 0xA669, .hi = 0xA669 }, .{ .lo = 0xA66B, .hi = 0xA66B }, .{ .lo = 0xA66D, .hi = 0xA66D }, .{ .lo = 0xA681, .hi = 0xA681 },
    .{ .lo = 0xA683, .hi = 0xA683 }, .{ .lo = 0xA685, .hi = 0xA685 }, .{ .lo = 0xA687, .hi = 0xA687 }, .{ .lo = 0xA689, .hi = 0xA689 }, .{ .lo = 0xA68B, .hi = 0xA68B }, .{ .lo = 0xA68D, .hi = 0xA68D }, .{ .lo = 0xA68F, .hi = 0xA68F }, .{ .lo = 0xA691, .hi = 0xA691 },
    .{ .lo = 0xA693, .hi = 0xA693 }, .{ .lo = 0xA695, .hi = 0xA695 }, .{ .lo = 0xA697, .hi = 0xA697 }, .{ .lo = 0xA699, .hi = 0xA699 }, .{ .lo = 0xA69B, .hi = 0xA69B }, .{ .lo = 0xA723, .hi = 0xA723 }, .{ .lo = 0xA725, .hi = 0xA725 }, .{ .lo = 0xA727, .hi = 0xA727 },
    .{ .lo = 0xA729, .hi = 0xA729 }, .{ .lo = 0xA72B, .hi = 0xA72B }, .{ .lo = 0xA72D, .hi = 0xA72D }, .{ .lo = 0xA72F, .hi = 0xA731 }, .{ .lo = 0xA733, .hi = 0xA733 }, .{ .lo = 0xA735, .hi = 0xA735 }, .{ .lo = 0xA737, .hi = 0xA737 }, .{ .lo = 0xA739, .hi = 0xA739 },
    .{ .lo = 0xA73B, .hi = 0xA73B }, .{ .lo = 0xA73D, .hi = 0xA73D }, .{ .lo = 0xA73F, .hi = 0xA73F }, .{ .lo = 0xA741, .hi = 0xA741 }, .{ .lo = 0xA743, .hi = 0xA743 }, .{ .lo = 0xA745, .hi = 0xA745 }, .{ .lo = 0xA747, .hi = 0xA747 }, .{ .lo = 0xA749, .hi = 0xA749 },
    .{ .lo = 0xA74B, .hi = 0xA74B }, .{ .lo = 0xA74D, .hi = 0xA74D }, .{ .lo = 0xA74F, .hi = 0xA74F }, .{ .lo = 0xA751, .hi = 0xA751 }, .{ .lo = 0xA753, .hi = 0xA753 }, .{ .lo = 0xA755, .hi = 0xA755 }, .{ .lo = 0xA757, .hi = 0xA757 }, .{ .lo = 0xA759, .hi = 0xA759 },
    .{ .lo = 0xA75B, .hi = 0xA75B }, .{ .lo = 0xA75D, .hi = 0xA75D }, .{ .lo = 0xA75F, .hi = 0xA75F }, .{ .lo = 0xA761, .hi = 0xA761 }, .{ .lo = 0xA763, .hi = 0xA763 }, .{ .lo = 0xA765, .hi = 0xA765 }, .{ .lo = 0xA767, .hi = 0xA767 }, .{ .lo = 0xA769, .hi = 0xA769 },
    .{ .lo = 0xA76B, .hi = 0xA76B }, .{ .lo = 0xA76D, .hi = 0xA76D }, .{ .lo = 0xA76F, .hi = 0xA76F }, .{ .lo = 0xA771, .hi = 0xA778 }, .{ .lo = 0xA77A, .hi = 0xA77A }, .{ .lo = 0xA77C, .hi = 0xA77C }, .{ .lo = 0xA77F, .hi = 0xA77F }, .{ .lo = 0xA781, .hi = 0xA781 },
    .{ .lo = 0xA783, .hi = 0xA783 }, .{ .lo = 0xA785, .hi = 0xA785 }, .{ .lo = 0xA787, .hi = 0xA787 }, .{ .lo = 0xA78C, .hi = 0xA78C }, .{ .lo = 0xA78E, .hi = 0xA78E }, .{ .lo = 0xA791, .hi = 0xA791 }, .{ .lo = 0xA793, .hi = 0xA795 }, .{ .lo = 0xA797, .hi = 0xA797 },
    .{ .lo = 0xA799, .hi = 0xA799 }, .{ .lo = 0xA79B, .hi = 0xA79B }, .{ .lo = 0xA79D, .hi = 0xA79D }, .{ .lo = 0xA79F, .hi = 0xA79F }, .{ .lo = 0xA7A1, .hi = 0xA7A1 }, .{ .lo = 0xA7A3, .hi = 0xA7A3 }, .{ .lo = 0xA7A5, .hi = 0xA7A5 }, .{ .lo = 0xA7A7, .hi = 0xA7A7 },
    .{ .lo = 0xA7A9, .hi = 0xA7A9 }, .{ .lo = 0xA7AF, .hi = 0xA7AF }, .{ .lo = 0xA7B5, .hi = 0xA7B5 }, .{ .lo = 0xA7B7, .hi = 0xA7B7 }, .{ .lo = 0xA7B9, .hi = 0xA7B9 }, .{ .lo = 0xA7BB, .hi = 0xA7BB }, .{ .lo = 0xA7BD, .hi = 0xA7BD }, .{ .lo = 0xA7BF, .hi = 0xA7BF },
    .{ .lo = 0xA7C1, .hi = 0xA7C1 }, .{ .lo = 0xA7C3, .hi = 0xA7C3 }, .{ .lo = 0xA7C8, .hi = 0xA7C8 }, .{ .lo = 0xA7CA, .hi = 0xA7CA }, .{ .lo = 0xA7CD, .hi = 0xA7CD }, .{ .lo = 0xA7CF, .hi = 0xA7CF }, .{ .lo = 0xA7D1, .hi = 0xA7D1 }, .{ .lo = 0xA7D3, .hi = 0xA7D3 },
    .{ .lo = 0xA7D5, .hi = 0xA7D5 }, .{ .lo = 0xA7D7, .hi = 0xA7D7 }, .{ .lo = 0xA7D9, .hi = 0xA7D9 }, .{ .lo = 0xA7DB, .hi = 0xA7DB }, .{ .lo = 0xA7F6, .hi = 0xA7F6 }, .{ .lo = 0xA7FA, .hi = 0xA7FA }, .{ .lo = 0xAB30, .hi = 0xAB5A }, .{ .lo = 0xAB60, .hi = 0xAB68 },
    .{ .lo = 0xAB70, .hi = 0xABBF }, .{ .lo = 0xFB00, .hi = 0xFB06 }, .{ .lo = 0xFB13, .hi = 0xFB17 }, .{ .lo = 0xFF41, .hi = 0xFF5A }, .{ .lo = 0x10428, .hi = 0x1044F }, .{ .lo = 0x104D8, .hi = 0x104FB }, .{ .lo = 0x10597, .hi = 0x105A1 }, .{ .lo = 0x105A3, .hi = 0x105B1 },
    .{ .lo = 0x105B3, .hi = 0x105B9 }, .{ .lo = 0x105BB, .hi = 0x105BC }, .{ .lo = 0x10CC0, .hi = 0x10CF2 }, .{ .lo = 0x10D70, .hi = 0x10D85 }, .{ .lo = 0x118C0, .hi = 0x118DF }, .{ .lo = 0x16E60, .hi = 0x16E7F }, .{ .lo = 0x16EBB, .hi = 0x16ED3 }, .{ .lo = 0x1D41A, .hi = 0x1D433 },
    .{ .lo = 0x1D44E, .hi = 0x1D454 }, .{ .lo = 0x1D456, .hi = 0x1D467 }, .{ .lo = 0x1D482, .hi = 0x1D49B }, .{ .lo = 0x1D4B6, .hi = 0x1D4B9 }, .{ .lo = 0x1D4BB, .hi = 0x1D4BB }, .{ .lo = 0x1D4BD, .hi = 0x1D4C3 }, .{ .lo = 0x1D4C5, .hi = 0x1D4CF }, .{ .lo = 0x1D4EA, .hi = 0x1D503 },
    .{ .lo = 0x1D51E, .hi = 0x1D537 }, .{ .lo = 0x1D552, .hi = 0x1D56B }, .{ .lo = 0x1D586, .hi = 0x1D59F }, .{ .lo = 0x1D5BA, .hi = 0x1D5D3 }, .{ .lo = 0x1D5EE, .hi = 0x1D607 }, .{ .lo = 0x1D622, .hi = 0x1D63B }, .{ .lo = 0x1D656, .hi = 0x1D66F }, .{ .lo = 0x1D68A, .hi = 0x1D6A5 },
    .{ .lo = 0x1D6C2, .hi = 0x1D6DA }, .{ .lo = 0x1D6DC, .hi = 0x1D6E1 }, .{ .lo = 0x1D6FC, .hi = 0x1D714 }, .{ .lo = 0x1D716, .hi = 0x1D71B }, .{ .lo = 0x1D736, .hi = 0x1D74E }, .{ .lo = 0x1D750, .hi = 0x1D755 }, .{ .lo = 0x1D770, .hi = 0x1D788 }, .{ .lo = 0x1D78A, .hi = 0x1D78F },
    .{ .lo = 0x1D7AA, .hi = 0x1D7C2 }, .{ .lo = 0x1D7C4, .hi = 0x1D7C9 }, .{ .lo = 0x1D7CB, .hi = 0x1D7CB }, .{ .lo = 0x1DF00, .hi = 0x1DF09 }, .{ .lo = 0x1DF0B, .hi = 0x1DF1E }, .{ .lo = 0x1DF25, .hi = 0x1DF2A }, .{ .lo = 0x1E922, .hi = 0x1E943 },
};

fn isUnicodeUpperLetter(cp: u21) bool {
    if (cp < 0x80) return cp >= 'A' and cp <= 'Z';
    return inCpRanges(cp, &unicode_upper_ranges);
}

fn isUnicodeLowerLetter(cp: u21) bool {
    if (cp < 0x80) return cp >= 'a' and cp <= 'z';
    return inCpRanges(cp, &unicode_lower_ranges);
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

fn whitespaceLenAt(text: []const u8, pos: usize) ?usize {
    if (pos >= text.len) return null;
    if (text[pos] < 0x80) return if (std.ascii.isWhitespace(text[pos])) 1 else null;
    const len = utf8SeqLen(text[pos..]);
    const cp = decodeUtf8Safe(text[pos..][0..len]);
    return if (isWhitespace(cp)) len else null;
}

fn prevWhitespaceStart(text: []const u8, min_pos: usize, end_pos: usize) ?usize {
    if (end_pos <= min_pos) return null;
    const start = prevUtf8Start(text, end_pos);
    if (start < min_pos) return null;
    const wl = whitespaceLenAt(text, start) orelse return null;
    return if (start + wl == end_pos) start else null;
}

fn isWhitespace(cp: u21) bool {
    return switch (cp) {
        0x0009...0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
        0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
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

test "BpeTokenizer loads native tiktoken.model with special tokens, roundtrips, and rejects malformed inputs" {
    const allocator = std.testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        var raw = [1]u8{@intCast(b)};
        var b64_buf: [8]u8 = undefined;
        const b64 = enc.encode(&b64_buf, &raw);
        var line_buf: [32]u8 = undefined;
        const line = try std.fmt.bufPrint(&line_buf, "{s} {d}\n", .{ b64, b });
        try buf.appendSlice(allocator, line);
    }
    const merges = [_]struct { rank: u32, raw: []const u8 }{
        .{ .rank = 256, .raw = "hi" },
        .{ .rank = 257, .raw = " hi" },
        .{ .rank = 258, .raw = "234" },
    };
    for (merges) |m| {
        var b64_buf: [32]u8 = undefined;
        const b64 = enc.encode(&b64_buf, m.raw);
        var line_buf: [64]u8 = undefined;
        const line = try std.fmt.bufPrint(&line_buf, "{s} {d}\r\n", .{ b64, m.rank });
        try buf.appendSlice(allocator, line);
    }
    // Add an entry whose bytes would match a special token if not guarded.
    {
        var b64_buf: [32]u8 = undefined;
        const b64 = enc.encode(&b64_buf, "<|tok|>");
        var line_buf: [64]u8 = undefined;
        const line = try std.fmt.bufPrint(&line_buf, "{s} 259\n", .{b64});
        try buf.appendSlice(allocator, line);
    }

    const tc_json =
        \\{
        \\  "encoding_name": "tekken",
        \\  "bos_token": "<|begin_of_text|>",
        \\  "eos_token": {"content": "<|end_of_text|>"},
        \\  "pad_token": "<|pad|>",
        \\  "added_tokens_decoder": {
        \\    "1000": {"content": "<|begin_of_text|>", "special": true},
        \\    "1001": {"content": "<|end_of_text|>", "special": true},
        \\    "1002": {"content": "<|eot_id|>", "special": true},
        \\    "1003": {"content": "<|pad|>", "special": true},
        \\    "1004": {"content": "<|tok|>", "special": true, "lstrip": true}
        \\  }
        \\}
    ;
    const cfg_json =
        \\{
        \\  "bos_token_id": 1000,
        \\  "eos_token_id": [1001, 1002],
        \\  "image_token_id": 1005
        \\}
    ;

    var tok = try BpeTokenizer.loadFromTiktokenSlice(allocator, buf.items, tc_json, cfg_json);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 1000), tok.bos_id);
    try std.testing.expect(tok.isEos(1001));
    try std.testing.expect(tok.isEos(1002));
    try std.testing.expect(!tok.isEos(256));
    try std.testing.expectEqual(@as(?u32, 1003), tok.pad_id);
    try std.testing.expectEqual(@as(?u32, 1005), tok.image_token_id);

    const text = "hi hi 1234 <|tok|>hello";
    const ids = try tok.encode(allocator, text, true);
    defer allocator.free(ids);
    // BOS(1000), "hi"(256), " hi"(257), " "(' '=32), "1"('1'=49), "234"(258), " <|tok|>"(1004 via lstrip), h,e,l,l,o
    try std.testing.expectEqualSlices(u32, &.{ 1000, 256, 257, 32, 49, 258, 1004, 'h', 'e', 'l', 'l', 'o' }, ids);

    const dec_keep = try tok.decode(allocator, ids, false);
    defer allocator.free(dec_keep);
    try std.testing.expectEqualStrings("<|begin_of_text|>hi hi 1234<|tok|>hello", dec_keep);

    const spans = try tok.encodeWithSpans(allocator, text, true);
    defer allocator.free(spans);
    try std.testing.expectEqualStrings(" <|tok|>", text[spans[6].start..spans[6].end]);

    const dec_skip = try tok.decode(allocator, ids, true);
    defer allocator.free(dec_skip);
    try std.testing.expectEqualStrings("hi hi 1234hello", dec_skip);

    // Multi-byte UTF-8 round-trip ("café 🚀")
    const utf8_text = "caf\xC3\xA9 \xF0\x9F\x9A\x80";
    const utf8_ids = try tok.encode(allocator, utf8_text, false);
    defer allocator.free(utf8_ids);
    const utf8_dec = try tok.decode(allocator, utf8_ids, false);
    defer allocator.free(utf8_dec);
    try std.testing.expectEqualStrings(utf8_text, utf8_dec);

    // StreamDecoder round-trip over split UTF-8 bytes
    var sd = BpeTokenizer.StreamDecoder.init(&tok, allocator, false);
    var sd_out = std.ArrayList(u8).empty;
    defer sd_out.deinit(allocator);
    for (utf8_ids) |id| {
        const piece = try sd.pushToken(id);
        defer allocator.free(piece);
        try sd_out.appendSlice(allocator, piece);
    }
    const tail = try sd.flush();
    defer allocator.free(tail);
    try sd_out.appendSlice(allocator, tail);
    try std.testing.expectEqualStrings(utf8_text, sd_out.items);

    // Malformed / empty tiktoken inputs fail closed
    try std.testing.expectError(error.InvalidTiktokenModel, BpeTokenizer.loadFromTiktokenSlice(allocator, "", null, null));
    try std.testing.expectError(error.InvalidTiktokenModel, BpeTokenizer.loadFromTiktokenSlice(allocator, "YQ==\n", null, null));
    try std.testing.expectError(error.InvalidTiktokenModel, BpeTokenizer.loadFromTiktokenSlice(allocator, "YQ== -1\n", null, null));
    try std.testing.expectError(error.InvalidTiktokenModel, BpeTokenizer.loadFromTiktokenSlice(allocator, "!!! 0\n", null, null));
    try std.testing.expectError(error.InvalidTiktokenModel, BpeTokenizer.loadFromTiktokenSlice(allocator, "YQ== 0\nYg== 0\n", null, null));
    try std.testing.expectError(error.InvalidTiktokenModel, BpeTokenizer.loadFromTiktokenSlice(allocator, "YQ== 0 extra\n", null, null));

    // loadFromFile picks up sibling tokenizer_config.json + config.json and rejects missing files.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiktoken.model", .data = buf.items });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = tc_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    const file_path = try std.fs.path.join(allocator, &.{ dir_path, "tiktoken.model" });
    defer allocator.free(file_path);
    try std.testing.expect(BpeTokenizer.isTiktokenModelPath(file_path));
    var tok_f = try BpeTokenizer.loadFromFile(allocator, file_path);
    defer tok_f.deinit();
    try std.testing.expectEqual(@as(?u32, 1000), tok_f.bos_id);
    try std.testing.expect(tok_f.isEos(1002));
    // lstrip absorbs preceding Unicode whitespace (U+2003 em space) with <|tok|>.
    const ls_ids = try tok_f.encode(allocator, "a\xE2\x80\x83<|tok|>b", false);
    defer allocator.free(ls_ids);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 1004, 'b' }, ls_ids);
    const missing_path = try std.fs.path.join(allocator, &.{ dir_path, "missing.tiktoken" });
    defer allocator.free(missing_path);
    const missing_err = if (comptime builtin.os.tag == .linux) error.OpenFailed else error.FileNotFound;
    try std.testing.expectError(missing_err, BpeTokenizer.loadFromFile(allocator, missing_path));
}

test "BpeTokenizer tiktoken cl100k_base pre-tokenizer splits contractions and left-aligned digits" {
    const allocator = std.testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        var raw = [1]u8{@intCast(b)};
        var b64_buf: [8]u8 = undefined;
        const b64 = enc.encode(&b64_buf, &raw);
        var line_buf: [32]u8 = undefined;
        const line = try std.fmt.bufPrint(&line_buf, "{s} {d}\n", .{ b64, b });
        try buf.appendSlice(allocator, line);
    }
    const merges = [_]struct { rank: u32, raw: []const u8 }{
        .{ .rank = 256, .raw = "'m" },
        .{ .rank = 257, .raw = "'s" },
        .{ .rank = 258, .raw = "123" },
        .{ .rank = 259, .raw = " foo" },
        .{ .rank = 260, .raw = "bar" },
    };
    for (merges) |m| {
        var b64_buf: [32]u8 = undefined;
        const b64 = enc.encode(&b64_buf, m.raw);
        var line_buf: [64]u8 = undefined;
        const line = try std.fmt.bufPrint(&line_buf, "{s} {d}\n", .{ b64, m.rank });
        try buf.appendSlice(allocator, line);
    }

    var tok = try BpeTokenizer.loadFromTiktokenSlice(
        allocator,
        buf.items,
        "{\"encoding_name\":\"cl100k_base\"}",
        null,
    );
    defer tok.deinit();

    const ids = try tok.encode(allocator, "I'm foo'sbar 1234", false);
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 'I', 256, 259, 257, 260, ' ', 258, '4' }, ids);

    // Bare tiktoken.model (<150K vocab) defaults to cl100k_base.
    var tok_bare = try BpeTokenizer.loadFromTiktokenSlice(allocator, buf.items, null, null);
    defer tok_bare.deinit();
    try std.testing.expectEqual(BpeTokenizer.TiktokenPretok.cl100k, tok_bare.tiktoken_pretok);
    const bare_ids = try tok_bare.encode(allocator, "I'm foo'sbar 1234", false);
    defer allocator.free(bare_ids);
    try std.testing.expectEqualSlices(u32, &.{ 'I', 256, 259, 257, 260, ' ', 258, '4' }, bare_ids);

    // Explicit o200k_base is supported.
    var tok_o200k = try BpeTokenizer.loadFromTiktokenSlice(allocator, buf.items, "{\"encoding_name\":\"o200k_base\"}", null);
    defer tok_o200k.deinit();
    try std.testing.expectEqual(BpeTokenizer.TiktokenPretok.o200k, tok_o200k.tiktoken_pretok);

    // Non-ASCII Unicode letters (U+20000 CJK Ext-B) and digits (U+0660..U+0663 Arabic-Indic) use exact Unicode tables.
    try std.testing.expect(isLetterOrMark(0x20000));
    try std.testing.expect(isUnicodeNumber(0x0660));
    try std.testing.expect(isUnicodeNumber(0x00B2));
    try std.testing.expect(!isLetterOrMark(0x00D7));
    try std.testing.expect(!isLetterOrMark(0x2000));
    try std.testing.expect(isLetterOrMark(0x0301));
    try std.testing.expect(!isUnicodeLetter(0x0301));
    try std.testing.expect(isWhitespace(0x2003));
    // Armenian case properties (U+0531 upper Ա, U+0561 lower ա) split lower->upper in o200k_base.
    try std.testing.expect(isUnicodeUpperLetter(0x0531));
    try std.testing.expect(!isUnicodeLowerLetter(0x0531));
    try std.testing.expect(isUnicodeLowerLetter(0x0561));
    try std.testing.expect(!isUnicodeUpperLetter(0x0561));
    const arm_ids = try tok_o200k.encode(allocator, "\u{0561}\u{0531}", false);
    defer allocator.free(arm_ids);
    try std.testing.expectEqualSlices(u32, &.{ 0xD5, 0xA1, 0xD4, 0xB1 }, arm_ids);
    try std.testing.expect(BpeTokenizer.isTiktokenModelPath("foo/tiktoken/tokenizer.model"));
    try std.testing.expect(BpeTokenizer.isTiktokenModelPath("tokenizer.model"));
    // Combining acute (U+0301) is kept out of preceding cl100k \p{L} run.
    const cm_ids = try tok_bare.encode(allocator, "a\xCC\x81b", false);
    defer allocator.free(cm_ids);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 0xCC, 0x81, 'b' }, cm_ids);
    // Em space (U+2003) splits from adjacent punctuation via Unicode White_Space.
    const ws_ids = try tok_bare.encode(allocator, "!\xE2\x80\x83!", false);
    defer allocator.free(ws_ids);
    try std.testing.expectEqualSlices(u32, &.{ '!', 0xE2, 0x80, 0x83, '!' }, ws_ids);
    try std.testing.expectError(
        error.UnsupportedTiktokenPattern,
        BpeTokenizer.loadFromTiktokenSlice(allocator, buf.items, "{\"encoding_name\":\"unknown_enc\"}", null),
    );
    // Partial/modified cl100k pattern must fail closed.
    try std.testing.expectError(
        error.UnsupportedTiktokenPattern,
        BpeTokenizer.loadFromTiktokenSlice(allocator, buf.items, "{\"tiktoken_pattern\":\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|\\\\p{N}{1,2}\"}", null),
    );
    // Out-of-range rank, sparse rank, incomplete byte vocab, and colliding special ID must fail closed.
    try std.testing.expectError(
        error.InvalidTiktokenModel,
        BpeTokenizer.loadFromTiktokenSlice(allocator, "YQ== 4294967295\n", null, null),
    );
    try std.testing.expectError(
        error.InvalidTiktokenModel,
        BpeTokenizer.loadFromTiktokenSlice(allocator, "YQ== 0\n", null, null),
    );
    try std.testing.expectError(
        error.InvalidTiktokenModel,
        BpeTokenizer.loadFromTiktokenSlice(allocator, buf.items, "{\"added_tokens_decoder\":{\"256\":{\"content\":\"<|x|>\",\"special\":true}}}", null),
    );
    try std.testing.expectError(
        error.InvalidTiktokenModel,
        BpeTokenizer.loadFromTiktokenSlice(allocator, buf.items, "{\"added_tokens_decoder\":{\"4294967295\":{\"content\":\"<|x|>\",\"special\":true}}}", null),
    );
}

test "StreamDecoder O(1) pre-decoded ByteLevel UTF-8 splits, skip_special mid-char, >64B heap path, and flush" {
    const allocator = std.testing.allocator;
    // Build a minimal tiktoken vocab (all 256 raw bytes + 1 special token + 1 >64B merged token).
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    var enc_buf: [128]u8 = undefined;
    for (0..256) |b| {
        const raw = [1]u8{@intCast(b)};
        const b64 = std.base64.standard.Encoder.encode(&enc_buf, &raw);
        try buf.print(allocator, "{s} {d}\n", .{ b64, b });
    }
    const long_tok = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    const long_b64 = std.base64.standard.Encoder.encode(&enc_buf, long_tok);
    try buf.print(allocator, "{s} 256\n", .{long_b64});

    var tok = try BpeTokenizer.loadFromTiktokenSlice(
        allocator,
        buf.items,
        "{\"added_tokens_decoder\":{\"257\":{\"content\":\"<|eos|>\",\"special\":true}}}",
        null,
    );
    defer tok.deinit();

    var sd = BpeTokenizer.StreamDecoder.init(&tok, allocator, true);
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);

    // 4-byte UTF-8 emoji U+1F600 (F0 9F 98 80) split byte-by-byte with a skipped special token mid-sequence.
    const seq = [_]u32{ 0xF0, 0x9F, 257, 0x98, 0x80, 256, 0xC3, 0xA9 }; // emoji + 72*'A' + 'é'
    for (seq) |tid| {
        const chunk = try sd.pushToken(tid);
        defer allocator.free(chunk);
        try out.appendSlice(allocator, chunk);
    }
    const tail = try sd.flush();
    defer allocator.free(tail);
    try out.appendSlice(allocator, tail);
    try std.testing.expectEqualStrings("\xF0\x9F\x98\x80" ++ long_tok ++ "\xC3\xA9", out.items);

    // Truncated trailing bytes are buffered until flush() releases them without loss.
    const p1 = try sd.pushToken(0xE2);
    defer allocator.free(p1);
    try std.testing.expectEqual(@as(usize, 0), p1.len);
    const p2 = try sd.pushToken(0x82);
    defer allocator.free(p2);
    try std.testing.expectEqual(@as(usize, 0), p2.len);
    const flushed = try sd.flush();
    defer allocator.free(flushed);
    try std.testing.expectEqualSlices(u8, &.{ 0xE2, 0x82 }, flushed);
    const empty_flush = try sd.flush();
    defer allocator.free(empty_flush);
    try std.testing.expectEqual(@as(usize, 0), empty_flush.len);
}
