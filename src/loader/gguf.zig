//! Zero-copy GGUF v2/v3 parser and mmap loader.
//! Matches upstream `llama.cpp/ggml` GGUF container layout and GGML type traits.

const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};

pub const GGUF_MAGIC: [4]u8 = "GGUF".*;
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const MAX_DIMS: usize = 4;

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    nvfp4 = 40,
    q1_0 = 41,
    q2_0 = 42,
    f8_e4m3 = 43,

    pub fn fromU32(raw: u32) !GgmlType {
        return switch (raw) {
            0 => .f32,
            1 => .f16,
            2 => .q4_0,
            3 => .q4_1,
            6 => .q5_0,
            7 => .q5_1,
            8 => .q8_0,
            9 => .q8_1,
            10 => .q2_k,
            11 => .q3_k,
            12 => .q4_k,
            13 => .q5_k,
            14 => .q6_k,
            15 => .q8_k,
            16 => .iq2_xxs,
            17 => .iq2_xs,
            18 => .iq3_xxs,
            19 => .iq1_s,
            20 => .iq4_nl,
            21 => .iq3_s,
            22 => .iq2_s,
            23 => .iq4_xs,
            24 => .i8,
            25 => .i16,
            26 => .i32,
            27 => .i64,
            28 => .f64,
            29 => .iq1_m,
            30 => .bf16,
            34 => .tq1_0,
            35 => .tq2_0,
            39 => .mxfp4,
            40 => .nvfp4,
            41 => .q1_0,
            42 => .q2_0,
            43 => .f8_e4m3,
            else => error.UnsupportedGgmlType,
        };
    }

    pub fn blockSize(self: GgmlType) u64 {
        return switch (self) {
            .f32, .f16, .i8, .i16, .i32, .i64, .f64, .bf16, .f8_e4m3 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .iq4_nl, .mxfp4 => 32,
            .q2_0, .nvfp4 => 64,
            .q1_0 => 128,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq1_s, .iq3_s, .iq2_s, .iq4_xs, .iq1_m, .tq1_0, .tq2_0 => 256,
        };
    }

    pub fn typeSize(self: GgmlType) u64 {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .q4_0 => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q8_1 => 36,
            .q2_k => 84,
            .q3_k => 110,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .q8_k => 292,
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq3_xxs => 98,
            .iq1_s => 50,
            .iq4_nl => 18,
            .iq3_s => 110,
            .iq2_s => 82,
            .iq4_xs => 136,
            .i8 => 1,
            .i16 => 2,
            .i32 => 4,
            .i64 => 8,
            .f64 => 8,
            .iq1_m => 56,
            .bf16 => 2,
            .tq1_0 => 54,
            .tq2_0 => 66,
            .mxfp4 => 17,
            .nvfp4 => 36,
            .q1_0 => 18,
            .q2_0 => 18,
            .f8_e4m3 => 1,
        };
    }

    pub fn tensorByteSize(self: GgmlType, dims: []const u64) !u64 {
        if (dims.len == 0 or dims.len > MAX_DIMS) return error.InvalidTensorDims;
        const bs = self.blockSize();
        if (dims[0] % bs != 0) return error.UnalignedGgmlBlockDim;
        var row_bytes = (dims[0] / bs) * self.typeSize();
        for (dims[1..]) |d| {
            row_bytes = std.math.mul(u64, row_bytes, d) catch return error.TensorSizeOverflow;
        }
        return row_bytes;
    }
};

pub const GgufValueType = enum(u32) {
    u8_t = 0,
    i8_t = 1,
    u16_t = 2,
    i16_t = 3,
    u32_t = 4,
    i32_t = 5,
    f32_t = 6,
    bool_t = 7,
    string_t = 8,
    array_t = 9,
    u64_t = 10,
    i64_t = 11,
    f64_t = 12,

    pub fn fromU32(raw: u32) !GgufValueType {
        if (raw > 12) return error.InvalidGgufValueType;
        return @enumFromInt(raw);
    }
};

pub const MetadataArray = struct {
    elem_type: GgufValueType,
    items: []MetadataValue,

    pub fn deinit(self: *MetadataArray, allocator: std.mem.Allocator) void {
        for (self.items) |*item| item.deinit(allocator);
        allocator.free(self.items);
    }
};

pub const MetadataValue = union(GgufValueType) {
    u8_t: u8,
    i8_t: i8,
    u16_t: u16,
    i16_t: i16,
    u32_t: u32,
    i32_t: i32,
    f32_t: f32,
    bool_t: bool,
    string_t: []u8,
    array_t: MetadataArray,
    u64_t: u64,
    i64_t: i64,
    f64_t: f64,

    pub fn deinit(self: *MetadataValue, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .string_t => |s| allocator.free(s),
            .array_t => |*arr| arr.deinit(allocator),
            else => {},
        }
    }
};

pub const MetadataEntry = struct {
    key: []u8,
    value: MetadataValue,

    pub fn deinit(self: *MetadataEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.key);
        self.value.deinit(allocator);
    }
};

pub const TensorInfo = struct {
    name: []u8,
    n_dims: u32,
    dims: [MAX_DIMS]u64, // GGML order: dims[0] = ne0 (innermost K), dims[1] = ne1 (rows R)
    ggml_type: GgmlType,
    offset: u64,
    byte_len: u64,

    pub fn shapeSlice(self: *const TensorInfo) []const u64 {
        return self.dims[0..self.n_dims];
    }
};

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readBytes(self: *Reader, n: usize) ![]const u8 {
        const end = std.math.add(usize, self.pos, n) catch return error.UnexpectedEof;
        if (end > self.data.len) return error.UnexpectedEof;
        const s = self.data[self.pos..end];
        self.pos = end;
        return s;
    }

    fn readInt(self: *Reader, comptime T: type) !T {
        const b = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, b[0..@sizeOf(T)], .little);
    }

    fn readF32(self: *Reader) !f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readF64(self: *Reader) !f64 {
        return @bitCast(try self.readInt(u64));
    }

    fn readStringCopy(self: *Reader, allocator: std.mem.Allocator, max_len: usize) ![]u8 {
        const len_u64 = try self.readInt(u64);
        if (len_u64 > max_len) return error.GgufStringTooLong;
        const len: usize = @intCast(len_u64);
        const bytes = try self.readBytes(len);
        return allocator.dupe(u8, bytes);
    }
};

fn readValue(
    r: *Reader,
    allocator: std.mem.Allocator,
    vtype: GgufValueType,
    depth: usize,
) !MetadataValue {
    if (depth > 8) return error.GgufNestingTooDeep;
    return switch (vtype) {
        .u8_t => .{ .u8_t = try r.readInt(u8) },
        .i8_t => .{ .i8_t = try r.readInt(i8) },
        .u16_t => .{ .u16_t = try r.readInt(u16) },
        .i16_t => .{ .i16_t = try r.readInt(i16) },
        .u32_t => .{ .u32_t = try r.readInt(u32) },
        .i32_t => .{ .i32_t = try r.readInt(i32) },
        .f32_t => .{ .f32_t = try r.readF32() },
        .bool_t => .{ .bool_t = (try r.readInt(u8)) != 0 },
        .string_t => .{ .string_t = try r.readStringCopy(allocator, 16 * 1024 * 1024) },
        .u64_t => .{ .u64_t = try r.readInt(u64) },
        .i64_t => .{ .i64_t = try r.readInt(i64) },
        .f64_t => .{ .f64_t = try r.readF64() },
        .array_t => {
            const elem_type = try GgufValueType.fromU32(try r.readInt(u32));
            const count_u64 = try r.readInt(u64);
            if (count_u64 > 16 * 1024 * 1024) return error.GgufArrayTooLarge;
            const count: usize = @intCast(count_u64);
            var items = try allocator.alloc(MetadataValue, count);
            var filled: usize = 0;
            errdefer {
                for (items[0..filled]) |*it| it.deinit(allocator);
                allocator.free(items);
            }
            while (filled < count) : (filled += 1) {
                items[filled] = try readValue(r, allocator, elem_type, depth + 1);
            }
            return .{ .array_t = .{ .elem_type = elem_type, .items = items } };
        },
    };
}

pub const GgufFile = struct {
    allocator: std.mem.Allocator,
    mapped: ?[]align(4096) const u8 = null,
    raw_slice: []const u8,
    version: u32,
    alignment: u64,
    data_offset: usize,
    kv_entries: []MetadataEntry,
    kv_map: std.StringHashMap(usize),
    tensors: []TensorInfo,
    tensor_map: std.StringHashMap(usize),

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !GgufFile {
        if (comptime !is_linux) return error.UnsupportedOs;
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
        const fd: i32 = @intCast(open_rc);
        defer _ = linux.close(fd);

        const size_rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(size_rc) != .SUCCESS) return error.SeekFailed;
        const file_size: usize = @intCast(size_rc);
        if (file_size < 24) return error.InvalidGgufFile;

        const map_rc = linux.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        );
        if (linux.errno(map_rc) != .SUCCESS) return error.MmapFailed;
        const mapped_ptr: [*]align(4096) const u8 = @ptrFromInt(map_rc);
        const mapped_slice = mapped_ptr[0..file_size];
        errdefer _ = linux.munmap(@ptrFromInt(map_rc), file_size);

        var gf = try parseSlice(allocator, mapped_slice);
        gf.mapped = mapped_slice;
        return gf;
    }

    pub fn parseSlice(allocator: std.mem.Allocator, data: []const u8) !GgufFile {
        var r = Reader{ .data = data };
        const magic = try r.readBytes(4);
        if (!std.mem.eql(u8, magic, &GGUF_MAGIC)) return error.InvalidGgufMagic;

        const version = try r.readInt(u32);
        if (version != 2 and version != 3) return error.UnsupportedGgufVersion;

        const tensor_count_u64 = try r.readInt(u64);
        const kv_count_u64 = try r.readInt(u64);
        if (tensor_count_u64 > 1_000_000 or kv_count_u64 > 1_000_000) return error.InvalidGgufHeader;
        const tensor_count: usize = @intCast(tensor_count_u64);
        const kv_count: usize = @intCast(kv_count_u64);

        var kv_entries = try allocator.alloc(MetadataEntry, kv_count);
        var kv_filled: usize = 0;
        errdefer {
            for (kv_entries[0..kv_filled]) |*e| e.deinit(allocator);
            allocator.free(kv_entries);
        }
        var kv_map = std.StringHashMap(usize).init(allocator);
        errdefer kv_map.deinit();

        var alignment: u64 = DEFAULT_ALIGNMENT;
        while (kv_filled < kv_count) : (kv_filled += 1) {
            const key = try r.readStringCopy(allocator, 64 * 1024);
            errdefer allocator.free(key);
            const vtype = try GgufValueType.fromU32(try r.readInt(u32));
            var val = try readValue(&r, allocator, vtype, 0);
            errdefer val.deinit(allocator);

            if (std.mem.eql(u8, key, "general.alignment")) {
                alignment = switch (val) {
                    .u32_t => |v| v,
                    .i32_t => |v| if (v > 0) @intCast(v) else return error.InvalidGgufAlignment,
                    .u64_t => |v| v,
                    else => return error.InvalidGgufAlignment,
                };
                if (alignment == 0 or (alignment & (alignment - 1)) != 0) {
                    return error.InvalidGgufAlignment;
                }
            }
            kv_entries[kv_filled] = .{ .key = key, .value = val };
            try kv_map.put(kv_entries[kv_filled].key, kv_filled);
        }

        var tensors = try allocator.alloc(TensorInfo, tensor_count);
        var t_filled: usize = 0;
        errdefer {
            for (tensors[0..t_filled]) |*t| allocator.free(t.name);
            allocator.free(tensors);
        }
        var tensor_map = std.StringHashMap(usize).init(allocator);
        errdefer tensor_map.deinit();

        while (t_filled < tensor_count) : (t_filled += 1) {
            const name = try r.readStringCopy(allocator, 64 * 1024);
            errdefer allocator.free(name);
            const n_dims = try r.readInt(u32);
            if (n_dims == 0 or n_dims > MAX_DIMS) return error.InvalidTensorDims;
            var dims: [MAX_DIMS]u64 = .{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                dims[d] = try r.readInt(u64);
                if (dims[d] == 0) return error.InvalidTensorDims;
            }
            const gtype = try GgmlType.fromU32(try r.readInt(u32));
            const offset = try r.readInt(u64);
            const byte_len = try gtype.tensorByteSize(dims[0..n_dims]);

            tensors[t_filled] = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = gtype,
                .offset = offset,
                .byte_len = byte_len,
            };
            try tensor_map.put(tensors[t_filled].name, t_filled);
        }

        const align_usize: usize = @intCast(alignment);
        const mask = align_usize - 1;
        const padded_off = if (tensor_count > 0)
            (std.math.add(usize, r.pos, mask) catch return error.UnexpectedEof) & ~mask
        else
            r.pos;
        if (padded_off > data.len) return error.UnexpectedEof;

        for (tensors) |t| {
            const start = std.math.add(usize, padded_off, std.math.cast(usize, t.offset) orelse return error.UnexpectedEof) catch return error.UnexpectedEof;
            const end = std.math.add(usize, start, std.math.cast(usize, t.byte_len) orelse return error.UnexpectedEof) catch return error.UnexpectedEof;
            if (end > data.len) return error.TruncatedTensorData;
        }

        return .{
            .allocator = allocator,
            .raw_slice = data,
            .version = version,
            .alignment = alignment,
            .data_offset = padded_off,
            .kv_entries = kv_entries,
            .kv_map = kv_map,
            .tensors = tensors,
            .tensor_map = tensor_map,
        };
    }

    pub fn deinit(self: *GgufFile) void {
        self.tensor_map.deinit();
        for (self.tensors) |*t| self.allocator.free(t.name);
        self.allocator.free(self.tensors);

        self.kv_map.deinit();
        for (self.kv_entries) |*e| e.deinit(self.allocator);
        self.allocator.free(self.kv_entries);

        if (builtin.os.tag == .linux) {
            if (self.mapped) |m| {
                _ = linux.munmap(@ptrFromInt(@intFromPtr(m.ptr)), m.len);
            }
        }
    }

    pub fn findTensor(self: *const GgufFile, name: []const u8) ?*const TensorInfo {
        const idx = self.tensor_map.get(name) orelse return null;
        return &self.tensors[idx];
    }

    pub fn tensorData(self: *const GgufFile, info: *const TensorInfo) []const u8 {
        const start = self.data_offset + @as(usize, @intCast(info.offset));
        const end = start + @as(usize, @intCast(info.byte_len));
        return self.raw_slice[start..end];
    }

    pub fn getValue(self: *const GgufFile, key: []const u8) ?*const MetadataValue {
        const idx = self.kv_map.get(key) orelse return null;
        return &self.kv_entries[idx].value;
    }

    pub fn getString(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const v = self.getValue(key) orelse return null;
        return switch (v.*) {
            .string_t => |s| s,
            else => null,
        };
    }

    pub fn getU32(self: *const GgufFile, key: []const u8) ?u32 {
        const v = self.getValue(key) orelse return null;
        return switch (v.*) {
            .u32_t => |x| x,
            .u16_t => |x| x,
            .u8_t => |x| x,
            .u64_t => |x| std.math.cast(u32, x),
            .i32_t => |x| if (x >= 0) @intCast(x) else null,
            else => null,
        };
    }

    pub fn getI32(self: *const GgufFile, key: []const u8) ?i32 {
        const v = self.getValue(key) orelse return null;
        return switch (v.*) {
            .i32_t => |x| x,
            .i16_t => |x| x,
            .i8_t => |x| x,
            else => null,
        };
    }

    pub fn getF32(self: *const GgufFile, key: []const u8) ?f32 {
        const v = self.getValue(key) orelse return null;
        return switch (v.*) {
            .f32_t => |x| x,
            else => null,
        };
    }

    pub fn getU64(self: *const GgufFile, key: []const u8) ?u64 {
        const v = self.getValue(key) orelse return null;
        return switch (v.*) {
            .u64_t => |x| x,
            .u32_t => |x| x,
            .i64_t => |x| if (x >= 0) @intCast(x) else null,
            else => null,
        };
    }

    pub fn getBool(self: *const GgufFile, key: []const u8) ?bool {
        const v = self.getValue(key) orelse return null;
        return switch (v.*) {
            .bool_t => |b| b,
            else => null,
        };
    }
};

pub fn metaAsI64(v: MetadataValue) ?i64 {
    return switch (v) {
        .u8_t => |x| x,
        .u16_t => |x| x,
        .u32_t => |x| x,
        .u64_t => |x| if (x <= std.math.maxInt(i64)) @intCast(x) else null,
        .i8_t => |x| x,
        .i16_t => |x| x,
        .i32_t => |x| x,
        .i64_t => |x| x,
        else => null,
    };
}

pub fn appendJsonStringEscaped(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

/// Synthesizes HuggingFace-compatible `tokenizer.json` bytes from `tokenizer.ggml.*` KVs.
pub fn synthesizeTokenizerJsonFromKv(
    allocator: std.mem.Allocator,
    tokens_kv: ?*const MetadataValue,
    types_kv: ?*const MetadataValue,
    merges_kv: ?*const MetadataValue,
    pre_str: []const u8,
) ![]u8 {
    const tkv = tokens_kv orelse return error.MissingGgufTokenizer;
    if (tkv.* != .array_t) return error.InvalidGgufTokenizer;
    const tokens = tkv.array_t.items;

    const types_arr = if (types_kv) |tv|
        (if (tv.* == .array_t) tv.array_t.items else null)
    else
        null;
    const merges_arr = if (merges_kv) |mv|
        (if (mv.* == .array_t) mv.array_t.items else null)
    else
        null;

    const single_digit_digits = std.mem.eql(u8, pre_str, "qwen4") or std.mem.eql(u8, pre_str, "qwen2");
    const ignore_merges = std.mem.eql(u8, pre_str, "qwen4") or std.mem.eql(u8, pre_str, "inkling2");

    var aw = std.Io.Writer.Allocating.init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\n");
    try w.writeAll("  \"version\": \"1.0\",\n");
    try w.writeAll("  \"truncation\": null,\n");
    try w.writeAll("  \"padding\": null,\n");
    try w.writeAll("  \"added_tokens\": [");

    var added_count: usize = 0;
    for (tokens, 0..) |tok_v, tid| {
        if (tok_v != .string_t) return error.InvalidGgufTokenizer;
        const tok_s = tok_v.string_t;
        const ttype: i64 = if (types_arr != null and tid < types_arr.?.len)
            (metaAsI64(types_arr.?[tid]) orelse 1)
        else
            (if (std.mem.startsWith(u8, tok_s, "<|") and std.mem.endsWith(u8, tok_s, "|>")) @as(i64, 3) else @as(i64, 1));
        if (ttype == 3 or ttype == 4) {
            if (added_count > 0) try w.writeByte(',');
            try w.writeAll("\n    {\"id\": ");
            try w.print("{d}", .{tid});
            try w.writeAll(", \"content\": ");
            try appendJsonStringEscaped(w, tok_s);
            try w.print(", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": {s}}}", .{
                if (ttype == 3) "true" else "false",
            });
            added_count += 1;
        }
    }
    if (added_count > 0) try w.writeByte('\n');
    try w.writeAll("  ],\n");

    try w.writeAll("  \"normalizer\": null,\n");
    try w.writeAll(
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {
        \\        "type": "Split",
        \\        "pattern": {
        \\
    );
    try w.print("          \"Regex\": \"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{{L}}\\\\p{{N}}]?\\\\p{{L}}+|{s}| ?[^\\\\s\\\\p{{L}}\\\\p{{N}}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"\n", .{
        if (single_digit_digits) "\\\\p{N}" else "\\\\p{N}{1,3}",
    });
    try w.writeAll(
        \\        },
        \\        "behavior": "Isolated",
        \\        "invert": false
        \\      },
        \\      {
        \\        "type": "ByteLevel",
        \\        "add_prefix_space": false,
        \\        "trim_offsets": true,
        \\        "use_regex": false
        \\      }
        \\    ]
        \\  },
        \\  "post_processor": {
        \\    "type": "ByteLevel",
        \\    "add_prefix_space": true,
        \\    "trim_offsets": false,
        \\    "use_regex": true
        \\  },
        \\  "decoder": {
        \\    "type": "ByteLevel",
        \\    "add_prefix_space": true,
        \\    "trim_offsets": true,
        \\    "use_regex": true
        \\  },
        \\  "model": {
        \\    "type": "BPE",
        \\    "dropout": null,
        \\    "unk_token": null,
        \\    "continuing_subword_prefix": "",
        \\    "end_of_word_suffix": "",
        \\    "fuse_unk": false,
        \\    "byte_fallback": false,
        \\
    );
    try w.print("    \"ignore_merges\": {s},\n", .{if (ignore_merges) "true" else "false"});
    try w.writeAll("    \"vocab\": {");
    for (tokens, 0..) |tok_v, tid| {
        if (tid > 0) try w.writeByte(',');
        try w.writeAll("\n      ");
        try appendJsonStringEscaped(w, tok_v.string_t);
        try w.print(": {d}", .{tid});
    }
    try w.writeAll("\n    },\n");
    try w.writeAll("    \"merges\": [");
    if (merges_arr) |m_items| {
        for (m_items, 0..) |mv, mi| {
            if (mv != .string_t) return error.InvalidGgufTokenizer;
            if (mi > 0) try w.writeByte(',');
            try w.writeAll("\n      ");
            try appendJsonStringEscaped(w, mv.string_t);
        }
        if (m_items.len > 0) try w.writeAll("\n    ");
    }
    try w.writeAll("]\n");
    try w.writeAll("  }\n");
    try w.writeAll("}\n");

    return aw.toOwnedSlice();
}

fn containsIgnoreCase(hay: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (hay.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hay[i..][0..needle.len], needle)) return true;
    }
    return false;
}

pub fn rankGgufFilename(name: []const u8) ?u8 {
    if (!std.mem.endsWith(u8, name, ".gguf")) return null;
    if (containsIgnoreCase(name, "mmproj")) return null;
    if (containsIgnoreCase(name, "Q4_K_M")) return 100;
    if (containsIgnoreCase(name, "Q4_K")) return 95;
    if (containsIgnoreCase(name, "Q8_0")) return 90;
    if (containsIgnoreCase(name, "Q5_K_M")) return 85;
    if (containsIgnoreCase(name, "Q5_K")) return 80;
    if (containsIgnoreCase(name, "IQ4_XS")) return 75;
    if (containsIgnoreCase(name, "IQ4_NL")) return 70;
    if (containsIgnoreCase(name, "Q6_K")) return 65;
    if (containsIgnoreCase(name, "BF16") or containsIgnoreCase(name, "F16")) return 50;
    return 10;
}

/// Finds a `.gguf` file at `dir_or_file` (preferring common single-file quants if multiple exist).
pub fn findPreferredGgufFile(allocator: std.mem.Allocator, io: std.Io, dir_or_file: []const u8) !?[]u8 {
    if (std.mem.endsWith(u8, dir_or_file, ".gguf")) {
        const f = if (std.fs.path.isAbsolute(dir_or_file))
            std.Io.Dir.openFileAbsolute(io, dir_or_file, .{}) catch return null
        else
            std.Io.Dir.cwd().openFile(io, dir_or_file, .{}) catch return null;
        f.close(io);
        return try allocator.dupe(u8, dir_or_file);
    }

    var dir = (if (std.fs.path.isAbsolute(dir_or_file))
        std.Io.Dir.openDirAbsolute(io, dir_or_file, .{ .iterate = true })
    else
        std.Io.Dir.cwd().openDir(io, dir_or_file, .{ .iterate = true })) catch return null;
    defer dir.close(io);

    var best_name: ?[]u8 = null;
    var best_rank: u8 = 0;
    defer if (best_name) |bn| allocator.free(bn);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        const r = rankGgufFilename(entry.name) orelse continue;
        if (best_name == null or r > best_rank) {
            const next_name = try allocator.dupe(u8, entry.name);
            if (best_name) |old| allocator.free(old);
            best_name = next_name;
            best_rank = r;
        }
    }
    const bn = best_name orelse return null;
    return try std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, dir_or_file, "/"), bn });
}

pub fn synthesizeTokenizerJson(allocator: std.mem.Allocator, gf: *const GgufFile) ![]u8 {
    return synthesizeTokenizerJsonFromKv(
        allocator,
        gf.getValue("tokenizer.ggml.tokens"),
        gf.getValue("tokenizer.ggml.token_type"),
        gf.getValue("tokenizer.ggml.merges"),
        gf.getString("tokenizer.ggml.pre") orelse "qwen4",
    );
}

// ---------------------------------------------------------------------------
// Synthetic GGUF builder (shared by unit tests and GPU parity tests)
// ---------------------------------------------------------------------------

pub const SyntheticKvSpec = struct {
    key: []const u8,
    value: union(enum) {
        u32_v: u32,
        i32_v: i32,
        f32_v: f32,
        bool_v: bool,
        str_v: []const u8,
        arr_u32: []const u32,
        arr_str: []const []const u8,
    },
};

pub const SyntheticTensorSpec = struct {
    name: []const u8,
    dims: []const u64, // GGML dims order: [ne0, ne1, ...]
    ggml_type: GgmlType,
    data: []const u8,
};

fn appendInt(comptime T: type, list: *std.ArrayList(u8), allocator: std.mem.Allocator, val: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, val, .little);
    try list.appendSlice(allocator, &buf);
}

fn appendGgufStr(list: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try appendInt(u64, list, allocator, s.len);
    try list.appendSlice(allocator, s);
}

pub fn buildSyntheticGgufForTest(
    allocator: std.mem.Allocator,
    alignment: u64,
    kvs: []const SyntheticKvSpec,
    tensors: []const SyntheticTensorSpec,
) ![]u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);

    try buf.appendSlice(allocator, &GGUF_MAGIC);
    try appendInt(u32, &buf, allocator, 3); // GGUF v3
    try appendInt(u64, &buf, allocator, tensors.len);
    const has_align_kv = alignment != DEFAULT_ALIGNMENT;
    try appendInt(u64, &buf, allocator, kvs.len + @intFromBool(has_align_kv));

    if (has_align_kv) {
        try appendGgufStr(&buf, allocator, "general.alignment");
        try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.u32_t));
        try appendInt(u32, &buf, allocator, @intCast(alignment));
    }

    for (kvs) |kv| {
        try appendGgufStr(&buf, allocator, kv.key);
        switch (kv.value) {
            .u32_v => |v| {
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.u32_t));
                try appendInt(u32, &buf, allocator, v);
            },
            .i32_v => |v| {
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.i32_t));
                try appendInt(i32, &buf, allocator, v);
            },
            .f32_v => |v| {
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.f32_t));
                try appendInt(u32, &buf, allocator, @bitCast(v));
            },
            .bool_v => |v| {
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.bool_t));
                try appendInt(u8, &buf, allocator, @intFromBool(v));
            },
            .str_v => |s| {
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.string_t));
                try appendGgufStr(&buf, allocator, s);
            },
            .arr_u32 => |arr| {
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.array_t));
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.u32_t));
                try appendInt(u64, &buf, allocator, arr.len);
                for (arr) |x| try appendInt(u32, &buf, allocator, x);
            },
            .arr_str => |arr| {
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.array_t));
                try appendInt(u32, &buf, allocator, @intFromEnum(GgufValueType.string_t));
                try appendInt(u64, &buf, allocator, arr.len);
                for (arr) |s| try appendGgufStr(&buf, allocator, s);
            },
        }
    }

    var offsets = try allocator.alloc(u64, tensors.len);
    defer allocator.free(offsets);
    var cur_off: u64 = 0;
    for (tensors, 0..) |t, i| {
        const expected_len = try t.ggml_type.tensorByteSize(t.dims);
        if (t.data.len != expected_len) return error.TensorDataLengthMismatch;
        const mask = alignment - 1;
        cur_off = (cur_off + mask) & ~mask;
        offsets[i] = cur_off;
        cur_off += expected_len;
    }

    for (tensors, 0..) |t, i| {
        try appendGgufStr(&buf, allocator, t.name);
        try appendInt(u32, &buf, allocator, @intCast(t.dims.len));
        for (t.dims) |d| try appendInt(u64, &buf, allocator, d);
        try appendInt(u32, &buf, allocator, @intFromEnum(t.ggml_type));
        try appendInt(u64, &buf, allocator, offsets[i]);
    }

    if (tensors.len > 0) {
        const mask: usize = @intCast(alignment - 1);
        const data_start = (buf.items.len + mask) & ~mask;
        try buf.appendNTimes(allocator, 0, data_start - buf.items.len);

        for (tensors, 0..) |t, i| {
            const want = data_start + @as(usize, @intCast(offsets[i]));
            if (want > buf.items.len) {
                try buf.appendNTimes(allocator, 0, want - buf.items.len);
            }
            try buf.appendSlice(allocator, t.data);
        }
    }

    return buf.toOwnedSlice(allocator);
}

test "gguf v3 synthetic round-trip metadata and IQ4/F16 tensors" {
    const alloc = std.testing.allocator;
    const nl_bytes: [2 * 18]u8 = @splat(0xAB); // 2 rows x 32 cols = 36 bytes
    const xs_bytes: [136]u8 = @splat(0xCD); // 1 row x 256 cols = 136 bytes
    const f16_bytes = [_]u8{ 0x00, 0x3C, 0x00, 0x40 }; // 2x f16

    const arr_u = [_]u32{ 11, 22, 33 };
    const arr_s = [_][]const u8{ "alpha", "beta" };
    const kvs = [_]SyntheticKvSpec{
        .{ .key = "general.architecture", .value = .{ .str_v = "qwen4_moe" } },
        .{ .key = "qwen4.block_count", .value = .{ .u32_v = 48 } },
        .{ .key = "qwen4.rope.freq_base", .value = .{ .f32_v = 1000000.0 } },
        .{ .key = "qwen4.tie_word_embeddings", .value = .{ .bool_v = false } },
        .{ .key = "qwen4.expert_counts", .value = .{ .arr_u32 = &arr_u } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .arr_str = &arr_s } },
    };
    const tensors = [_]SyntheticTensorSpec{
        .{ .name = "blk.0.ffn_down.weight", .dims = &.{ 32, 2 }, .ggml_type = .iq4_nl, .data = &nl_bytes },
        .{ .name = "blk.0.attn_q.weight", .dims = &.{ 256, 1 }, .ggml_type = .iq4_xs, .data = &xs_bytes },
        .{ .name = "blk.0.attn_norm.weight", .dims = &.{2}, .ggml_type = .f16, .data = &f16_bytes },
    };

    const raw = try buildSyntheticGgufForTest(alloc, 64, &kvs, &tensors);
    defer alloc.free(raw);

    var gf = try GgufFile.parseSlice(alloc, raw);
    defer gf.deinit();

    try std.testing.expectEqual(@as(u32, 3), gf.version);
    try std.testing.expectEqual(@as(u64, 64), gf.alignment);
    try std.testing.expectEqualStrings("qwen4_moe", gf.getString("general.architecture").?);
    try std.testing.expectEqual(@as(u32, 48), gf.getU32("qwen4.block_count").?);
    try std.testing.expectApproxEqAbs(@as(f32, 1000000.0), gf.getF32("qwen4.rope.freq_base").?, 1e-3);
    try std.testing.expectEqual(false, gf.getBool("qwen4.tie_word_embeddings").?);

    const arr_val = gf.getValue("tokenizer.ggml.tokens").?;
    try std.testing.expectEqual(@as(usize, 2), arr_val.array_t.items.len);
    try std.testing.expectEqualStrings("beta", arr_val.array_t.items[1].string_t);

    const t_nl = gf.findTensor("blk.0.ffn_down.weight").?;
    try std.testing.expectEqual(GgmlType.iq4_nl, t_nl.ggml_type);
    try std.testing.expectEqualSlices(u8, &nl_bytes, gf.tensorData(t_nl));

    const t_xs = gf.findTensor("blk.0.attn_q.weight").?;
    try std.testing.expectEqual(GgmlType.iq4_xs, t_xs.ggml_type);
    try std.testing.expectEqualSlices(u8, &xs_bytes, gf.tensorData(t_xs));

    const t_norm = gf.findTensor("blk.0.attn_norm.weight").?;
    try std.testing.expectEqualSlices(u8, &f16_bytes, gf.tensorData(t_norm));
}

test "gguf rejects bad magic, unsupported version, unaligned dim, and truncation" {
    const alloc = std.testing.allocator;

    var bad_magic: [24]u8 = @splat(0);
    @memcpy(bad_magic[0..4], "BAD!");
    try std.testing.expectError(error.InvalidGgufMagic, GgufFile.parseSlice(alloc, &bad_magic));

    var bad_ver: [24]u8 = @splat(0);
    @memcpy(bad_ver[0..5], &[_]u8{ 'G', 'G', 'U', 'F', 1 });
    try std.testing.expectError(error.UnsupportedGgufVersion, GgufFile.parseSlice(alloc, &bad_ver));

    const nl_bytes: [18]u8 = @splat(0);
    const valid = try buildSyntheticGgufForTest(alloc, 32, &.{}, &.{
        .{ .name = "w", .dims = &.{ 32, 1 }, .ggml_type = .iq4_nl, .data = &nl_bytes },
    });
    defer alloc.free(valid);
    try std.testing.expectError(error.TruncatedTensorData, GgufFile.parseSlice(alloc, valid[0 .. valid.len - 1]));

    try std.testing.expectError(error.UnalignedGgmlBlockDim, GgmlType.iq4_xs.tensorByteSize(&.{ 128, 4 }));

    // Synthesize HuggingFace tokenizer.json from GGUF metadata (e.g. Muse-Glimmer inkling2 pretokenizer).
    const tok_buf = try buildSyntheticGgufForTest(alloc, 32, &.{
        .{ .key = "tokenizer.ggml.pre", .value = .{ .str_v = "inkling2" } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .arr_str = &.{ "<|begin_of_text|>", "h", "e", "l", "o", "he" } } },
        .{ .key = "tokenizer.ggml.token_type", .value = .{ .arr_u32 = &.{ 3, 1, 1, 1, 1, 1 } } },
        .{ .key = "tokenizer.ggml.merges", .value = .{ .arr_str = &.{"h e"} } },
    }, &.{});
    defer alloc.free(tok_buf);
    var gf_tok = try GgufFile.parseSlice(alloc, tok_buf);
    defer gf_tok.deinit();
    const tok_json = try synthesizeTokenizerJson(alloc, &gf_tok);
    defer alloc.free(tok_json);
    try std.testing.expect(std.mem.indexOf(u8, tok_json, "\"ignore_merges\": true") != null);
    try std.testing.expect(std.mem.indexOf(u8, tok_json, "\\\\p{N}{1,3}") != null);
    try std.testing.expect(std.mem.indexOf(u8, tok_json, "\"<|begin_of_text|>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, tok_json, "\"h e\"") != null);
}
