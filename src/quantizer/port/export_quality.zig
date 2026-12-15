// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Pure-Zig port of `hi2/export_v6.py`, `hi2/quality.py`, `hi2/size.py` and
//! `hi2/evalq.py` (HI2 v6.2 / hix2 only; legacy read-only writers are rejected).
//!
//! Architecture:
//! - Wire codec descriptors, tile decoding, block-scale validation and
//!   dequantization come from the shared `hi2_v6` module; profile/version and
//!   codec-name validation come from `hi2_v6_profiles`. No encode/decode or
//!   codec tables are duplicated here.
//! - Checkpoint export metadata, SHA-256 manifests, size accounting, quality
//!   assessment, evaluation metric aggregation and evaluation report shape
//!   live in this thin module. Model loading, tensor file IO and row-table
//!   quantization stay in their owning modules.
//! - Tensor arguments are explicit slices and dimensions; local view types
//!   (`SizeTensor`, `V6Container`, `EvalBatch`, ...) describe the views.
//!
//! Module gate:
//!   zig test --dep hi2_v6 --dep hi2_v6_profiles \
//!     -Mroot=src/quantizer/port/export_quality.zig \
//!     --dep hi2_v6 -Mhi2_v6_profiles=src/loader/hi2_v6_profiles.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig

const std = @import("std");
const v6 = @import("hi2_v6");
const v6p = @import("hi2_v6_profiles");

// ---------------------------------------------------------------------------
// Shared constants and primitive helpers
// ---------------------------------------------------------------------------

pub const FORMAT_VERSION_V62: []const u8 = "6.2";
pub const QUANT_METHOD_V6: []const u8 = "hi2";
pub const CODEBOOK_V6: []const u8 = "u24_trellis";
pub const TENSOR_PREFIX_V6: []const u8 = "hi2v6_";
pub const TENSOR_PREFIX_V5: []const u8 = "hi2v5_";
pub const STACK_MARK_V6: []const u8 = "part_off";
pub const TILE_H_V6: usize = @intCast(v6.TILE_H_V6);
pub const TILE_W_V6: usize = @intCast(v6.TILE_W_V6);
pub const SEED_COL: u32 = v6.SEED_COL;
pub const SEED_ROW: u32 = v6.SEED_ROW_V6;
pub const SUPPORTED_ROT_IN = [_]u32{ 128, 256, 512 };
pub const SUPPORTED_ROT_OUT = [_]u32{ 1, 128 };

pub const MANIFEST_FILENAME: []const u8 = "tensor_sha256_manifest.json";
pub const REPORT_FILENAME: []const u8 = "hi2v6_report.json";
pub const QUALITY_REPORT_FILENAME: []const u8 = "hi2_quality.json";
pub const RUN_MANIFEST_FILENAME: []const u8 = "hi2_run.json";
pub const SCHEMA_VERSION: u32 = 1;
pub const LOSSLESS_KLD: f64 = 0.01;

pub const MAX_TILE_CODE_ID: usize = v6.CODES_V6.len;

pub const NameMatcher = struct {
    ctx: ?*const anyopaque = null,
    matchFn: *const fn (?*const anyopaque, []const u8) bool,

    pub fn matches(self: NameMatcher, name: []const u8) bool {
        return self.matchFn(self.ctx, name);
    }
};

pub const MatcherCompiler = struct {
    ctx: ?*const anyopaque = null,
    compileFn: *const fn (?*const anyopaque, std.mem.Allocator, pattern: []const u8) anyerror!NameMatcher,
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn isFiniteF64(x: f64) bool {
    return std.math.isFinite(x);
}

fn isFiniteF32(x: f32) bool {
    return std.math.isFinite(x);
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i..][0..needle.len], needle)) return true;
    }
    return false;
}

/// Python round(float) semantics: round half to even.
pub fn roundHalfEven(x: f64) f64 {
    if (!isFiniteF64(x)) return x;
    const floor_x = @floor(x);
    const frac = x - floor_x;
    if (frac < 0.5) return floor_x;
    if (frac > 0.5) return floor_x + 1.0;
    const half = floor_x * 0.5;
    return if (half == @floor(half)) floor_x else floor_x + 1.0;
}

fn roundToDecimal(x: f64, comptime scale: f64) f64 {
    return roundHalfEven(x * scale) / scale;
}

fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!std.ascii.isHex(c)) return false;
    }
    return true;
}

fn openFileForRead(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, .{});
    return std.Io.Dir.cwd().openFile(io, path, .{});
}

pub fn sha256HexBytes(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn fileDigestHex(io: std.Io, path: []const u8) ![64]u8 {
    var file = try openFileForRead(io, path);
    defer file.close(io);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (true) {
        const n = try file.readPositionalAll(io, &buf, offset);
        if (n == 0) break;
        hasher.update(buf[0..n]);
        offset += n;
        if (n < buf.len) break;
    }
    return std.fmt.bytesToHex(hasher.finalResult(), .lower);
}

/// Atomic replace with an explicit EOF sync, matching the exporter's
/// `*.tmp` -> rename semantics.
pub fn atomicWriteFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    var af = try cwd.createFileAtomic(io, path, .{
        .permissions = std.Io.File.Permissions.fromMode(0o644),
        .make_path = true,
        .replace = true,
    });
    defer af.deinit(io);
    try af.file.writeStreamingAll(io, bytes);
    try af.file.sync(io);
    try af.replace(io);
}

pub fn readFileAlloc(allocator: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes));
}

fn prettyJsonOptions() std.json.Stringify.Options {
    return .{ .whitespace = .indent_2 };
}

// ---------------------------------------------------------------------------
// Safetensors dtype table (used by size accounting and manifests)
// ---------------------------------------------------------------------------

pub const DType = enum {
    F64,
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BOOL,

    pub fn name(self: DType) []const u8 {
        return @tagName(self);
    }

    pub fn fromName(text: []const u8) ?DType {
        inline for (@typeInfo(DType).@"enum".field_names) |field_name| {
            if (eql(text, field_name)) return @field(DType, field_name);
        }
        return null;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .F64, .I64, .U64 => 8,
            .F32, .I32, .U32 => 4,
            .F16, .BF16, .I16, .U16 => 2,
            .F8_E4M3, .F8_E5M2, .I8, .U8, .BOOL => 1,
        };
    }

    pub fn isFloating(self: DType) bool {
        return switch (self) {
            .F64, .F32, .F16, .BF16, .F8_E4M3, .F8_E5M2 => true,
            else => false,
        };
    }
};

// ---------------------------------------------------------------------------
// Size accounting (`hi2/size.py`)
// ---------------------------------------------------------------------------

pub const SizeTensor = struct {
    name: []const u8,
    dtype: DType,
    shape: []const usize,
    shard: []const u8,
    /// Payloads needed to derive per-precision weight shares when the field
    /// shape alone is not enough (packed row tables, v5 block tables, v6 tiles).
    row_nbits: ?[]const u8 = null,
    block_nbits: ?[]const u8 = null,
    tile_code_id: ?[]const u8 = null,
    block_off: ?[]const i32 = null,
};

pub const SizeShard = struct {
    name: []const u8,
    file_bytes: u64,
};

pub const SizeSource = struct {
    path: []const u8,
    tensors: []const SizeTensor,
};

pub const SizeBy = enum {
    kind,
    layer,
    tensor,

    pub fn name(self: SizeBy) []const u8 {
        return switch (self) {
            .kind => "kind",
            .layer => "layer",
            .tensor => "tensor",
        };
    }
};

pub const GROUPS = [_][]const u8{
    "codes",
    "row constants",
    "smoothing vector",
    "row index",
};

pub const GROUPS_LEN = GROUPS.len;

pub const PrecisionShare = struct {
    bits: u16,
    label: []const u8,
    share: f64,
};

pub const LinearsReport = struct {
    bases: usize,
    weights: u64,
    bytes: u64,
    bpw: f64,
    by_field: [GROUPS_LEN]u64,
    bpw_by_field: [GROUPS_LEN]f64,
    precision_share: []const PrecisionShare,
};

pub const DenseEntry = struct {
    name: []const u8,
    bytes: u64,
};

pub const SizeRow = struct {
    name: []const u8,
    bases: usize,
    weights: u64,
    bytes: u64,
    bpw: f64,
};

pub const SourceReport = struct {
    path: []const u8,
    tensor_bytes: u64,
    ratio: f64,
};

pub const SizeReport = struct {
    path: []const u8,
    layout: []const u8,
    shards: usize,
    file_bytes: u64,
    linears: LinearsReport,
    dense: []const DenseEntry,
    dense_bytes: u64,
    tensor_bytes: u64,
    by: []const u8,
    rows: []const SizeRow,
    source: ?SourceReport,
};

pub const OwnedSizeReport = struct {
    arena: std.heap.ArenaAllocator,
    report: SizeReport,

    pub fn deinit(self: *OwnedSizeReport) void {
        self.arena.deinit();
    }
};

const ParsedHi2Name = struct {
    base: []const u8,
    ver: u8,
    field: []const u8,
};

fn isFieldChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '_';
}

fn allFieldChars(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!isFieldChar(c)) return false;
    }
    return true;
}

fn parseHi2TensorName(name: []const u8) ?ParsedHi2Name {
    var best: ?ParsedHi2Name = null;
    var search: usize = 0;
    while (std.mem.indexOfPos(u8, name, search, ".hi2v")) |pos| {
        search = pos + 1;
        if (pos == 0) continue;
        const after = pos + ".hi2v".len;
        if (after >= name.len) break;
        const verch = name[after];
        if (verch != '5' and verch != '6') continue;
        const us = after + 1;
        if (us >= name.len or name[us] != '_') continue;
        const field = name[us + 1 ..];
        if (allFieldChars(field)) {
            best = .{
                .base = name[0..pos],
                .ver = verch - '0',
                .field = field,
            };
        }
    }
    return best;
}

fn fieldGroup(field: []const u8) usize {
    if (eql(field, "codes") or eql(field, "row_i8") or eql(field, "row_codes")) return 0;
    if (eql(field, "row_scale") or eql(field, "blk_scale") or
        eql(field, "cb2") or eql(field, "cb3") or eql(field, "cb4") or
        eql(field, "cb2_i8") or eql(field, "cb3_i8") or eql(field, "cb4_i8") or
        eql(field, "cb3_a") or eql(field, "cb3_b"))
    {
        return 1;
    }
    if (eql(field, "col_scale")) return 2;
    return 3;
}

fn kindOfBase(allocator: std.mem.Allocator, base: []const u8) ![]const u8 {
    var s = base;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, base, i, ".layers.")) |pos| : (i = pos + 1) {
        var j = pos + ".layers.".len;
        const d0 = j;
        while (j < base.len and std.ascii.isDigit(base[j])) j += 1;
        if (j > d0 and j < base.len and base[j] == '.') {
            s = base[j + 1 ..];
            break;
        }
    }

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var copied_until: usize = 0;
    var search: usize = 0;
    while (std.mem.indexOfPos(u8, s, search, ".experts.")) |pos| {
        var j = pos + ".experts.".len;
        const d0 = j;
        while (j < s.len and std.ascii.isDigit(s[j])) j += 1;
        if (j > d0 and j < s.len and s[j] == '.') {
            try out.appendSlice(allocator, s[copied_until..pos]);
            try out.appendSlice(allocator, ".experts*.");
            copied_until = j + 1;
            search = copied_until;
        } else {
            search = pos + 1;
        }
    }
    if (out.items.len == 0) return allocator.dupe(u8, s);
    try out.appendSlice(allocator, s[copied_until..]);
    return out.toOwnedSlice(allocator);
}

fn layerOfBase(base: []const u8) []const u8 {
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, base, i, ".layers.")) |pos| : (i = pos + 1) {
        const start = pos + ".layers.".len;
        var j = start;
        while (j < base.len and std.ascii.isDigit(base[j])) j += 1;
        if (j > start and j < base.len and base[j] == '.') return base[start..j];
    }
    return "other";
}

pub fn denseKind(name: []const u8) []const u8 {
    if (containsIgnoreCase(name, "embed")) return "embeddings";
    if (containsIgnoreCase(name, "lm_head")) return "lm_head";
    if (containsIgnoreCase(name, "norm")) return "norms";
    return "other dense (routers, convolutions, biases)";
}

fn tensorNumel(shape: []const usize) !usize {
    var n: usize = 1;
    for (shape) |d| n = std.math.mul(usize, n, d) catch return error.InvalidTensorShape;
    return n;
}

fn tensorNumBytes(t: SizeTensor) !usize {
    const n = try tensorNumel(t.shape);
    return std.math.mul(usize, n, t.dtype.byteSize()) catch return error.InvalidTensorShape;
}

const PrecisionPair = struct {
    bits: u16,
    weights: u64,
};

fn lessPrecision(_: void, a: PrecisionPair, b: PrecisionPair) bool {
    return a.bits < b.bits;
}

fn addPrecision(list: *std.ArrayList(PrecisionPair), allocator: std.mem.Allocator, bits: u16, weights: u64) !void {
    for (list.items) |*p| {
        if (p.bits == bits) {
            p.weights += weights;
            return;
        }
    }
    try list.append(allocator, .{ .bits = bits, .weights = weights });
}

fn precisionWeightsPackedRow(
    allocator: std.mem.Allocator,
    values: []const u8,
    k: u64,
    out: *std.ArrayList(PrecisionPair),
) !void {
    for (values) |b| {
        try addPrecision(out, allocator, b, k);
    }
}

fn precisionWeightsV5(
    allocator: std.mem.Allocator,
    block_nbits: []const u8,
    rows: u64,
    k: u64,
    out: *std.ArrayList(PrecisionPair),
) !void {
    for (block_nbits, 0..) |b, g| {
        const start = @as(u64, @intCast(g)) * 64;
        const br: u64 = if (start >= rows) 0 else @min(64, rows - start);
        if (br == 0) continue;
        try addPrecision(out, allocator, b, br * k);
    }
}

fn precisionWeightsV6(
    allocator: std.mem.Allocator,
    tile_cids: []const u8,
    out: *std.ArrayList(PrecisionPair),
) !void {
    var counts: [MAX_TILE_CODE_ID]u64 = @splat(0);
    for (tile_cids) |cid| {
        if (cid >= MAX_TILE_CODE_ID) return error.UnknownHi2V6CodeId;
        counts[cid] += 1;
    }
    for (counts, 0..) |count, cid| {
        if (count == 0) continue;
        const spec = v6.codeSpec(@intCast(cid)) catch return error.UnknownHi2V6CodeId;
        const bpw = @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
        const rounded = roundHalfEven(bpw);
        if (rounded < 0 or rounded > std.math.maxInt(u16)) return error.InvalidCodecPrecision;
        try addPrecision(out, allocator, @intFromFloat(rounded), count * 256);
    }
}

const BaseAcc = struct {
    base: []const u8,
    ver: u8,
    bytes: [GROUPS_LEN]u64 = .{ 0, 0, 0, 0 },
    rows: u64 = 0,
    k: u64 = 0,
    weights: u64 = 0,
    n_tiles: u64 = 0,
    row_codes_len: u64 = 0,
    row_table: enum { none, int8row, packedrow } = .none,
    stacked: bool = false,
    nbits_at: ?*const SizeTensor = null,
    block_nbits_at: ?*const SizeTensor = null,
    tile_code_id_at: ?*const SizeTensor = null,
    block_off_at: ?*const SizeTensor = null,
    prec: std.ArrayList(PrecisionPair) = .empty,
};

const RowAcc = struct {
    name: []const u8,
    bases: usize = 0,
    weights: u64 = 0,
    bytes: u64 = 0,
    order: usize = 0,
};

const DenseAcc = struct {
    name: []const u8,
    bytes: u64 = 0,
    order: usize = 0,
};

fn lessRowBytes(_: void, a: RowAcc, b: RowAcc) bool {
    if (a.bytes != b.bytes) return a.bytes > b.bytes;
    return a.order < b.order;
}

fn lessDenseBytes(_: void, a: DenseAcc, b: DenseAcc) bool {
    if (a.bytes != b.bytes) return a.bytes > b.bytes;
    return a.order < b.order;
}

fn findShard(shards: []const SizeShard, name: []const u8) ?u64 {
    for (shards) |s| {
        if (eql(s.name, name)) return s.file_bytes;
    }
    return null;
}

fn roundTo6(x: f64) f64 {
    return roundToDecimal(x, 1_000_000.0);
}

pub fn sizeReport(
    allocator: std.mem.Allocator,
    ckpt_path: []const u8,
    tensors: []const SizeTensor,
    shards: []const SizeShard,
    by: SizeBy,
    source: ?SizeSource,
) !OwnedSizeReport {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var bases = std.ArrayList(BaseAcc).empty;
    var base_index = std.StringHashMap(usize).init(a);
    var dense_list = std.ArrayList(DenseAcc).empty;
    var dense_index = std.StringHashMap(usize).init(a);
    var dense_bytes: u64 = 0;
    var shard_names = std.StringHashMap(void).init(a);

    for (tensors, 0..) |_, ti| {
        const tensor = &tensors[ti];
        const nbytes_u = try tensorNumBytes(tensor.*);
        const nbytes: u64 = @intCast(nbytes_u);
        if (!shard_names.contains(tensor.shard)) {
            try shard_names.put(tensor.shard, {});
        }

        const parsed = parseHi2TensorName(tensor.name) orelse {
            const dk = denseKind(tensor.name);
            dense_bytes += nbytes;
            if (dense_index.get(dk)) |idx| {
                dense_list.items[idx].bytes += nbytes;
            } else {
                const idx = dense_list.items.len;
                try dense_list.append(a, .{
                    .name = dk,
                    .bytes = nbytes,
                    .order = idx,
                });
                try dense_index.put(dk, idx);
            }
            continue;
        };

        const idx = if (base_index.get(parsed.base)) |existing| existing else blk: {
            const new_idx = bases.items.len;
            const base_copy = try a.dupe(u8, parsed.base);
            try bases.append(a, .{
                .base = base_copy,
                .ver = parsed.ver,
            });
            try base_index.put(base_copy, new_idx);
            break :blk new_idx;
        };
        var b = &bases.items[idx];
        const g = fieldGroup(parsed.field);
        b.bytes[g] += nbytes;

        if (eql(parsed.field, "codes") or eql(parsed.field, "row_i8") or
            eql(parsed.field, "row_codes") or eql(parsed.field, "row_scale") or
            eql(parsed.field, "row_nbits") or eql(parsed.field, "block_nbits") or
            eql(parsed.field, "tile_code_id") or eql(parsed.field, "part_off"))
        {
            if (tensor.shape.len == 0) return error.InvalidTensorShape;
        }
        if (eql(parsed.field, "row_scale") or eql(parsed.field, "row_nbits")) {
            b.rows = tensor.shape[0];
        }
        if (eql(parsed.field, "row_i8")) {
            if (tensor.shape.len < 2) return error.InvalidTensorShape;
            b.rows = tensor.shape[0];
            b.k = tensor.shape[1];
            b.row_table = .int8row;
        }
        if (eql(parsed.field, "row_codes")) {
            b.row_table = .packedrow;
            b.row_codes_len = tensor.shape[0];
        }
        if (eql(parsed.field, "row_nbits")) b.nbits_at = tensor;
        if (eql(parsed.field, "block_nbits")) b.block_nbits_at = tensor;
        if (eql(parsed.field, "tile_code_id")) {
            b.n_tiles = tensor.shape[0];
            b.tile_code_id_at = tensor;
        }
        if (eql(parsed.field, "block_off")) b.block_off_at = tensor;
        if (eql(parsed.field, "part_off")) b.stacked = true;
        if (eql(parsed.field, "col_scale")) {
            if (b.k == 0) {
                if (tensor.shape.len == 0) return error.InvalidTensorShape;
                b.k = tensor.shape[tensor.shape.len - 1];
            }
        }
    }

    var totals: [GROUPS_LEN]u64 = @splat(0);
    var total_prec = std.ArrayList(PrecisionPair).empty;

    for (bases.items) |*b| {
        if (b.row_table == .int8row) {
            try addPrecision(&b.prec, a, 8, b.rows * b.k);
            b.weights = b.rows * b.k;
        } else if (b.row_table == .packedrow) {
            const nb_t = b.nbits_at orelse return error.MissingTensorPayload;
            const values = nb_t.row_nbits orelse return error.MissingTensorPayload;
            if (values.len == 0) return error.InvalidRowNbits;
            const nb0: u64 = values[0];
            if (b.k == 0 and b.row_codes_len != 0 and b.rows != 0) {
                if (nb0 == 0) return error.InvalidRowNbits;
                b.k = ((b.row_codes_len / b.rows) * 32) / nb0;
            }
            try precisionWeightsPackedRow(a, values, b.k, &b.prec);
            b.weights = b.rows * b.k;
        } else if (b.ver == 6) {
            if (b.k == 0 and b.rows != 0 and b.n_tiles != 0) {
                if ((b.rows / TILE_H_V6) == 0) return error.InvalidTensorShape;
                b.k = (b.n_tiles / (b.rows / TILE_H_V6)) * TILE_W_V6;
            }
            const cid_t = b.tile_code_id_at orelse return error.MissingTensorPayload;
            const values = cid_t.tile_code_id orelse return error.MissingTensorPayload;
            try precisionWeightsV6(a, values, &b.prec);
            b.weights = b.n_tiles * 256;
        } else if (b.ver == 5) {
            if (b.k == 0 and b.block_off_at != null) {
                const bo_t = b.block_off_at.?;
                const bo = bo_t.block_off orelse return error.MissingTensorPayload;
                if (bo.len < 2) return error.InvalidBlockOff;
                const nb_t = b.block_nbits_at orelse return error.MissingTensorPayload;
                const nb = nb_t.block_nbits orelse return error.MissingTensorPayload;
                if (nb.len == 0) return error.MissingTensorPayload;
                const br0: u64 = @min(64, b.rows);
                const nb0: u64 = nb[0];
                if (br0 == 0 or nb0 == 0) return error.InvalidBlockOff;
                const diff: i64 = @as(i64, bo[1]) - @as(i64, bo[0]);
                if (diff < 0) return error.InvalidBlockOff;
                b.k = (((@as(u64, @intCast(diff)) / br0) * 32) / nb0);
            }
            const nb_t = b.block_nbits_at orelse return error.MissingTensorPayload;
            const nb = nb_t.block_nbits orelse return error.MissingTensorPayload;
            try precisionWeightsV5(a, nb, b.rows, b.k, &b.prec);
            b.weights = b.rows * b.k;
        } else {
            return error.InvalidHi2Version;
        }

        for (b.prec.items) |p| {
            try addPrecision(&total_prec, a, p.bits, p.weights);
        }
        for (0..GROUPS_LEN) |g| totals[g] += b.bytes[g];
        std.mem.sort(PrecisionPair, b.prec.items, {}, lessPrecision);
    }

    // Rows by kind / layer / tensor.
    var row_accs = std.ArrayList(RowAcc).empty;
    var row_index = std.StringHashMap(usize).init(a);
    for (bases.items) |b| {
        const key = switch (by) {
            .kind => try kindOfBase(a, b.base),
            .layer => layerOfBase(b.base),
            .tensor => b.base,
        };
        const idx = if (row_index.get(key)) |existing| existing else blk: {
            const new_idx = row_accs.items.len;
            try row_accs.append(a, .{
                .name = key,
                .order = new_idx,
            });
            try row_index.put(key, new_idx);
            break :blk new_idx;
        };
        var row_acc = &row_accs.items[idx];
        row_acc.bases += 1;
        row_acc.weights += b.weights;
        var bsum: u64 = 0;
        for (b.bytes) |v| bsum += v;
        row_acc.bytes += bsum;
    }
    std.mem.sort(RowAcc, row_accs.items, {}, lessRowBytes);

    const rows = try a.alloc(SizeRow, row_accs.items.len);
    for (row_accs.items, 0..) |row_acc, i| {
        rows[i] = .{
            .name = row_acc.name,
            .bases = row_acc.bases,
            .weights = row_acc.weights,
            .bytes = row_acc.bytes,
            .bpw = if (row_acc.weights != 0)
                8.0 * @as(f64, @floatFromInt(row_acc.bytes)) / @as(f64, @floatFromInt(row_acc.weights))
            else
                0.0,
        };
    }

    var weights_total: u64 = 0;
    var linear_bytes: u64 = 0;
    for (bases.items) |b| weights_total += b.weights;
    for (totals) |v| linear_bytes += v;

    std.mem.sort(PrecisionPair, total_prec.items, {}, lessPrecision);
    const precision_share = try a.alloc(PrecisionShare, total_prec.items.len);
    for (total_prec.items, 0..) |p, i| {
        precision_share[i] = .{
            .bits = p.bits,
            .label = try std.fmt.allocPrint(a, "INT{d}", .{p.bits}),
            .share = if (weights_total != 0)
                @as(f64, @floatFromInt(p.weights)) / @as(f64, @floatFromInt(weights_total))
            else
                0.0,
        };
    }

    std.mem.sort(DenseAcc, dense_list.items, {}, lessDenseBytes);
    const dense = try a.alloc(DenseEntry, dense_list.items.len);
    for (dense_list.items, 0..) |d, i| dense[i] = .{ .name = d.name, .bytes = d.bytes };

    var is_moe = false;
    var any_stacked = false;
    for (bases.items) |b| {
        if (std.mem.indexOf(u8, b.base, ".experts.") != null) is_moe = true;
        if (b.stacked) any_stacked = true;
    }
    const layout: []const u8 = if (any_stacked) "stacked" else if (is_moe) "per-expert" else "dense";

    var file_bytes: u64 = 0;
    var shard_iter = shard_names.keyIterator();
    var unique_shards: usize = 0;
    while (shard_iter.next()) |name| {
        const fb = findShard(shards, name.*) orelse return error.MissingShardSize;
        file_bytes += fb;
        unique_shards += 1;
    }

    var bpw_by_field: [GROUPS_LEN]f64 = undefined;
    for (0..GROUPS_LEN) |g| {
        bpw_by_field[g] = if (weights_total != 0)
            @as(f64, @floatFromInt(totals[g])) * 8.0 / @as(f64, @floatFromInt(weights_total))
        else
            0.0;
    }

    const tensor_bytes = linear_bytes + dense_bytes;
    var source_report: ?SourceReport = null;
    if (source) |s| {
        var sbytes: u64 = 0;
        for (s.tensors) |t| {
            sbytes += @intCast(try tensorNumBytes(t));
        }
        source_report = .{
            .path = try a.dupe(u8, s.path),
            .tensor_bytes = sbytes,
            .ratio = if (tensor_bytes != 0)
                @as(f64, @floatFromInt(sbytes)) / @as(f64, @floatFromInt(tensor_bytes))
            else
                0.0,
        };
    }

    const report = SizeReport{
        .path = try a.dupe(u8, ckpt_path),
        .layout = layout,
        .shards = unique_shards,
        .file_bytes = file_bytes,
        .linears = .{
            .bases = bases.items.len,
            .weights = weights_total,
            .bytes = linear_bytes,
            .bpw = if (weights_total != 0)
                8.0 * @as(f64, @floatFromInt(linear_bytes)) / @as(f64, @floatFromInt(weights_total))
            else
                0.0,
            .by_field = totals,
            .bpw_by_field = bpw_by_field,
            .precision_share = precision_share,
        },
        .dense = dense,
        .dense_bytes = dense_bytes,
        .tensor_bytes = tensor_bytes,
        .by = by.name(),
        .rows = rows,
        .source = source_report,
    };

    return .{ .arena = arena, .report = report };
}

fn writeSpaces(w: *std.Io.Writer, count: usize) !void {
    var n = count;
    while (n > 0) : (n -= 1) try w.writeByte(' ');
}

fn writePaddedRight(w: *std.Io.Writer, text: []const u8, width: usize) !void {
    try w.writeAll(text);
    if (text.len < width) try writeSpaces(w, width - text.len);
}

fn writePaddedLeft(w: *std.Io.Writer, text: []const u8, width: usize) !void {
    if (text.len < width) try writeSpaces(w, width - text.len);
    try w.writeAll(text);
}

fn writeCommaU64(w: *std.Io.Writer, value: u64) !void {
    var buf: [32]u8 = undefined;
    const digits = try std.fmt.bufPrint(&buf, "{d}", .{value});
    for (digits, 0..) |c, i| {
        if (i != 0 and ((digits.len - i) % 3) == 0) try w.writeByte(',');
        try w.writeByte(c);
    }
}

/// Python `f"{n / 2**20:,.1f}"`.
fn writeMib(w: *std.Io.Writer, n: u64) !void {
    const mib = @as(f64, @floatFromInt(n)) / (1024.0 * 1024.0);
    const scaled_f = roundHalfEven(mib * 10.0);
    const scaled: u64 = @intFromFloat(scaled_f);
    try writeCommaU64(w, scaled / 10);
    try w.print(".{d}", .{scaled % 10});
}

fn writeCommaFixed1(w: *std.Io.Writer, value: f64) !void {
    const scaled_f = roundHalfEven(value * 10.0);
    const scaled: u64 = @intFromFloat(scaled_f);
    try writeCommaU64(w, scaled / 10);
    try w.print(".{d}", .{scaled % 10});
}

fn writeFixed(w: *std.Io.Writer, value: f64, comptime decimals: usize) !void {
    const scale: f64 = switch (decimals) {
        1 => 10.0,
        2 => 100.0,
        3 => 1000.0,
        else => @compileError("unsupported fixed decimals"),
    };
    const scaled_f = roundHalfEven(value * scale);
    const negative = scaled_f < 0;
    const abs_scaled: u64 = @intFromFloat(@abs(scaled_f));
    const unit: u64 = @intFromFloat(scale);
    if (negative) try w.writeByte('-');
    try w.print("{d}", .{abs_scaled / unit});
    if (decimals > 0) {
        try w.writeByte('.');
        var frac = abs_scaled % unit;
        var div = unit / 10;
        while (div > 0) : (div /= 10) {
            try w.print("{d}", .{frac / div});
            frac %= div;
        }
    }
}

fn writePercent1(w: *std.Io.Writer, value: f64) !void {
    const scaled_f = roundHalfEven(value * 1000.0);
    const scaled: u64 = @intFromFloat(scaled_f);
    try w.print("{d}.{d}%", .{ scaled / 10, scaled % 10 });
}

fn writeMibField(w: *std.Io.Writer, n: u64, width: usize) !void {
    var buf: [48]u8 = undefined;
    var tmp = std.Io.Writer.fixed(&buf);
    try writeMib(&tmp, n);
    try writePaddedLeft(w, tmp.buffered(), width);
}

fn startReportLine(w: *std.Io.Writer, first: *bool) !void {
    if (!first.*) try w.writeByte('\n');
    first.* = false;
}

/// `hi2 size` aligned text report (joined lines, no trailing newline, like
/// `size.format_report`).
pub fn formatSizeReport(allocator: std.mem.Allocator, rep: SizeReport, top: usize) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    var first = true;

    try startReportLine(w, &first);
    try w.print("{s}  ({s} layout, {d} shard(s), ", .{ rep.path, rep.layout, rep.shards });
    try writeMib(w, rep.file_bytes);
    try w.writeAll(" MiB on disk)");

    try startReportLine(w, &first);

    try startReportLine(w, &first);
    try w.print("Quantized linears: {d} tensor(s), ", .{rep.linears.bases});
    try writeCommaFixed1(w, @as(f64, @floatFromInt(rep.linears.weights)) / 1_000_000.0);
    try w.writeAll(" M weights, ");
    try writeMib(w, rep.linears.bytes);
    try w.writeAll(" MiB, ");
    try writeFixed(w, rep.linears.bpw, 3);
    try w.writeAll(" bpw");

    for (GROUPS, 0..) |group, g| {
        const n = rep.linears.by_field[g];
        if (n == 0) continue;
        try startReportLine(w, &first);
        try w.writeAll("  ");
        try writePaddedRight(w, group, 18);
        try writeMibField(w, n, 12);
        try w.writeAll(" MiB");
        var tmp_buf: [48]u8 = undefined;
        var tmp = std.Io.Writer.fixed(&tmp_buf);
        try writeFixed(&tmp, rep.linears.bpw_by_field[g], 3);
        try writePaddedLeft(w, tmp.buffered(), 9);
        try w.writeAll(" bpw");
    }

    try startReportLine(w, &first);
    try w.writeAll("  weights by precision: ");
    for (rep.linears.precision_share, 0..) |ps, i| {
        if (i != 0) try w.writeAll(", ");
        try w.print("{s} ", .{ps.label});
        try writePercent1(w, ps.share);
    }

    try startReportLine(w, &first);

    try startReportLine(w, &first);
    try w.writeAll("Dense tensors kept: ");
    try writeMib(w, rep.dense_bytes);
    try w.writeAll(" MiB");
    for (rep.dense) |d| {
        try startReportLine(w, &first);
        try w.writeAll("  ");
        try writePaddedRight(w, d.name, 46);
        try writeMibField(w, d.bytes, 12);
        try w.writeAll(" MiB");
    }

    try startReportLine(w, &first);
    try startReportLine(w, &first);
    try w.writeAll("Tensor bytes in total: ");
    try writeMib(w, rep.tensor_bytes);
    try w.writeAll(" MiB");
    if (rep.source) |s| {
        try startReportLine(w, &first);
        try w.writeAll("Source tensors: ");
        try writeMib(w, s.tensor_bytes);
        try w.writeAll(" MiB, compression ");
        try writeFixed(w, s.ratio, 2);
        try w.writeAll("x");
    }

    try startReportLine(w, &first);
    try startReportLine(w, &first);
    try w.print("By {s} (largest first):", .{rep.by});

    try startReportLine(w, &first);
    try w.writeAll("  ");
    try writePaddedRight(w, "name", 44);
    try writePaddedLeft(w, "tensors", 8);
    try writePaddedLeft(w, "M weights", 11);
    try writePaddedLeft(w, "MiB", 10);
    try writePaddedLeft(w, "bpw", 8);

    for (rep.rows, 0..) |r, i| {
        if (i == top) {
            try startReportLine(w, &first);
            try w.print("  ... {d} more (use --top)", .{rep.rows.len - top});
            break;
        }
        try startReportLine(w, &first);
        try w.writeAll("  ");
        try writePaddedRight(w, r.name, 44);
        var tmp_bases: [32]u8 = undefined;
        const bases_s = try std.fmt.bufPrint(&tmp_bases, "{d}", .{r.bases});
        try writePaddedLeft(w, bases_s, 8);

        var weight_buf: [48]u8 = undefined;
        var tmp_w = std.Io.Writer.fixed(&weight_buf);
        try writeFixed(&tmp_w, @as(f64, @floatFromInt(r.weights)) / 1_000_000.0, 2);
        try writePaddedLeft(w, tmp_w.buffered(), 11);

        try writeMibField(w, r.bytes, 10);

        var bpw_buf: [48]u8 = undefined;
        var tmp_b = std.Io.Writer.fixed(&bpw_buf);
        try writeFixed(&tmp_b, r.bpw, 3);
        try writePaddedLeft(w, tmp_b.buffered(), 8);
    }

    return out.toOwnedSlice();
}

// ---------------------------------------------------------------------------
// Tests for size accounting
// ---------------------------------------------------------------------------

test "size accounting matches v6.2 and row-table families" {
    const allocator = std.testing.allocator;

    const cids_a = [_]u8{ 2, 2, 5, 5 };
    const cids_b = [_]u8{ 8, 8, 8, 8 };
    const row_nbits = [_]u8{ 4, 4, 3 };

    const tensors = [_]SizeTensor{
        // model.layers.0.self_attn.q_proj: R=32, 4 tiles -> k=32, weights=1024.
        .{ .name = "model.layers.0.self_attn.q_proj.hi2v6_codes", .dtype = .I32, .shape = &.{20}, .shard = "model.safetensors" },
        .{ .name = "model.layers.0.self_attn.q_proj.hi2v6_tile_off", .dtype = .I32, .shape = &.{5}, .shard = "model.safetensors" },
        .{ .name = "model.layers.0.self_attn.q_proj.hi2v6_tile_code_id", .dtype = .U8, .shape = &.{4}, .shard = "model.safetensors", .tile_code_id = &cids_a },
        .{ .name = "model.layers.0.self_attn.q_proj.hi2v6_row_scale", .dtype = .F32, .shape = &.{32}, .shard = "model.safetensors" },
        // model.layers.0.mlp.down_proj: same layout, codec 8 (3.0 bpw).
        .{ .name = "model.layers.0.mlp.down_proj.hi2v6_codes", .dtype = .I32, .shape = &.{20}, .shard = "model.safetensors" },
        .{ .name = "model.layers.0.mlp.down_proj.hi2v6_tile_off", .dtype = .I32, .shape = &.{5}, .shard = "model.safetensors" },
        .{ .name = "model.layers.0.mlp.down_proj.hi2v6_tile_code_id", .dtype = .U8, .shape = &.{4}, .shard = "model.safetensors", .tile_code_id = &cids_b },
        .{ .name = "model.layers.0.mlp.down_proj.hi2v6_row_scale", .dtype = .F32, .shape = &.{32}, .shard = "model.safetensors" },
        // int8row row table: R=4, k=8, weights=32, INT8=32.
        .{ .name = "model.layers.0.lookup_table.hi2v5_row_i8", .dtype = .I8, .shape = &.{ 4, 8 }, .shard = "model.safetensors" },
        .{ .name = "model.layers.0.lookup_table.hi2v5_row_scale", .dtype = .F16, .shape = &.{4}, .shard = "model.safetensors" },
        // packedrow row table: R=3, k=32, weights=96, INT4=64, INT3=32.
        .{ .name = "model.layers.0.engram_table.hi2v5_row_codes", .dtype = .I32, .shape = &.{12}, .shard = "model.safetensors" },
        .{ .name = "model.layers.0.engram_table.hi2v5_row_nbits", .dtype = .U8, .shape = &.{3}, .shard = "model.safetensors", .row_nbits = &row_nbits },
        .{ .name = "model.layers.0.engram_table.hi2v5_row_scale", .dtype = .F32, .shape = &.{3}, .shard = "model.safetensors" },
        // dense passthrough
        .{ .name = "model.embed_tokens.weight", .dtype = .F16, .shape = &.{ 8, 4 }, .shard = "model.safetensors" },
    };
    const shards = [_]SizeShard{.{ .name = "model.safetensors", .file_bytes = 1000 }};
    const source_tensors = [_]SizeTensor{
        .{ .name = "src.a", .dtype = .F16, .shape = &.{ 8, 4 }, .shard = "src.safetensors" },
        .{ .name = "src.b", .dtype = .F16, .shape = &.{ 4, 4 }, .shard = "src.safetensors" },
    };

    var owned = try sizeReport(
        allocator,
        "ckpt-dir",
        &tensors,
        &shards,
        .kind,
        .{ .path = "src-dir", .tensors = &source_tensors },
    );
    defer owned.deinit();
    const rep = owned.report;

    try std.testing.expectEqualStrings("ckpt-dir", rep.path);
    try std.testing.expectEqualStrings("dense", rep.layout);
    try std.testing.expectEqual(@as(usize, 1), rep.shards);
    try std.testing.expectEqual(@as(u64, 1000), rep.file_bytes);

    try std.testing.expectEqual(@as(usize, 4), rep.linears.bases);
    try std.testing.expectEqual(@as(u64, 2176), rep.linears.weights);
    try std.testing.expectEqual(@as(u64, 567), rep.linears.bytes);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0 * 567.0 / 2176.0), rep.linears.bpw, 1e-12);

    try std.testing.expectEqual(@as(u64, 240), rep.linears.by_field[0]);
    try std.testing.expectEqual(@as(u64, 276), rep.linears.by_field[1]);
    try std.testing.expectEqual(@as(u64, 0), rep.linears.by_field[2]);
    try std.testing.expectEqual(@as(u64, 51), rep.linears.by_field[3]);

    try std.testing.expectEqual(@as(usize, 4), rep.linears.precision_share.len);
    try std.testing.expectEqual(@as(u16, 2), rep.linears.precision_share[0].bits);
    try std.testing.expectEqualStrings("INT2", rep.linears.precision_share[0].label);
    try std.testing.expectApproxEqAbs(512.0 / 2176.0, rep.linears.precision_share[0].share, 1e-12);
    try std.testing.expectEqual(@as(u16, 3), rep.linears.precision_share[1].bits);
    try std.testing.expectApproxEqAbs(1568.0 / 2176.0, rep.linears.precision_share[1].share, 1e-12);
    try std.testing.expectEqual(@as(u16, 4), rep.linears.precision_share[2].bits);
    try std.testing.expectApproxEqAbs(64.0 / 2176.0, rep.linears.precision_share[2].share, 1e-12);
    try std.testing.expectEqual(@as(u16, 8), rep.linears.precision_share[3].bits);
    try std.testing.expectApproxEqAbs(32.0 / 2176.0, rep.linears.precision_share[3].share, 1e-12);

    try std.testing.expectEqual(@as(usize, 1), rep.dense.len);
    try std.testing.expectEqualStrings("embeddings", rep.dense[0].name);
    try std.testing.expectEqual(@as(u64, 64), rep.dense[0].bytes);
    try std.testing.expectEqual(@as(u64, 64), rep.dense_bytes);
    try std.testing.expectEqual(@as(u64, 631), rep.tensor_bytes);
    try std.testing.expectEqualStrings("kind", rep.by);

    try std.testing.expectEqual(@as(usize, 4), rep.rows.len);
    try std.testing.expectEqualStrings("self_attn.q_proj", rep.rows[0].name);
    try std.testing.expectEqual(@as(u64, 232), rep.rows[0].bytes);
    try std.testing.expectEqualStrings("mlp.down_proj", rep.rows[1].name);
    try std.testing.expectEqual(@as(u64, 232), rep.rows[1].bytes);
    try std.testing.expectEqualStrings("engram_table", rep.rows[2].name);
    try std.testing.expectEqual(@as(u64, 63), rep.rows[2].bytes);
    try std.testing.expectEqualStrings("lookup_table", rep.rows[3].name);
    try std.testing.expectEqual(@as(u64, 40), rep.rows[3].bytes);

    const src = rep.source.?;
    try std.testing.expectEqualStrings("src-dir", src.path);
    try std.testing.expectEqual(@as(u64, 96), src.tensor_bytes);
    try std.testing.expectApproxEqAbs(96.0 / 631.0, src.ratio, 1e-12);

    const text = try formatSizeReport(allocator, rep, 20);
    defer allocator.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "ckpt-dir  (dense layout, 1 shard(s), 0.0 MiB on disk)") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Quantized linears: 4 tensor(s), 0.0 M weights, 0.0 MiB, 2.085 bpw") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\n  codes") != null);
    try std.testing.expect(!std.mem.endsWith(u8, text, "\n"));
    try std.testing.expect(std.mem.indexOf(u8, text, "weights by precision: INT2 23.5%, INT3 72.1%, INT4 2.9%, INT8 1.5%") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "self_attn.q_proj") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Source tensors: 0.0 MiB, compression 0.15x") != null);

    // by=layer rolls all four families into layer 0.
    var by_layer = try sizeReport(allocator, "ckpt-dir", &tensors, &shards, .layer, null);
    defer by_layer.deinit();
    try std.testing.expectEqual(@as(usize, 1), by_layer.report.rows.len);
    try std.testing.expectEqualStrings("0", by_layer.report.rows[0].name);
    try std.testing.expectEqual(@as(usize, 4), by_layer.report.rows[0].bases);
    try std.testing.expectEqual(@as(u64, 567), by_layer.report.rows[0].bytes);
}

test "size accounting layout detection and name helpers" {
    try std.testing.expectEqualStrings("embeddings", denseKind("model.embed_tokens.weight"));
    try std.testing.expectEqualStrings("lm_head", denseKind("lm_head.weight"));
    try std.testing.expectEqualStrings("norms", denseKind("model.layers.0.input_layernorm.weight"));
    try std.testing.expectEqualStrings("other dense (routers, convolutions, biases)", denseKind("model.layers.0.self_attn.q_proj.bias"));

    const allocator = std.testing.allocator;
    const kind = try kindOfBase(allocator, "model.layers.3.mlp.experts.12.down_proj");
    defer allocator.free(kind);
    try std.testing.expectEqualStrings("mlp.experts*.down_proj", kind);
    try std.testing.expectEqualStrings("3", layerOfBase("model.layers.3.mlp.experts.12.down_proj"));
    try std.testing.expectEqualStrings("other", layerOfBase("model.embed_tokens"));

    var owned = try sizeReport(allocator, "moe", &.{}, &.{}, .tensor, null);
    defer owned.deinit();
    try std.testing.expectEqualStrings("dense", owned.report.layout);
    try std.testing.expectEqual(@as(usize, 0), owned.report.linears.bases);
}

// ---------------------------------------------------------------------------
// Evaluation metrics (`hi2/evalq.py`)
// ---------------------------------------------------------------------------

pub const EvalBatch = struct {
    /// Reference logits, row-major `[seq_len, vocab]` f32.
    ref_logits: []const f32,
    /// Quantized logits, row-major `[seq_len, vocab]` f32.
    quant_logits: []const f32,
    /// Token ids `[seq_len]`; positions `0..seq_len-2` predict `ids[t+1]`.
    ids: []const u32,
    vocab: usize,
};

pub const EvalMetrics = struct {
    tokens: u64,
    ppl_original: f64,
    ppl_quantized: f64,
    kld_nats_per_token: f64,
    top1_agreement: f64,
    ear: f64,
    lossless: bool,
    dtype: []const u8,

    pub fn toEntries(self: EvalMetrics) [8]MetricEntry {
        return .{
            .{ .key = "tokens", .value = .{ .integer = std.math.cast(i64, self.tokens) orelse std.math.maxInt(i64) } },
            .{ .key = "ppl_original", .value = .{ .float = self.ppl_original } },
            .{ .key = "ppl_quantized", .value = .{ .float = self.ppl_quantized } },
            .{ .key = "kld_nats_per_token", .value = .{ .float = self.kld_nats_per_token } },
            .{ .key = "top1_agreement", .value = .{ .float = self.top1_agreement } },
            .{ .key = "ear", .value = .{ .float = self.ear } },
            .{ .key = "lossless", .value = .{ .boolean = self.lossless } },
            .{ .key = "dtype", .value = .{ .string = self.dtype } },
        };
    }
};

pub fn logSoftmaxRow(logits: []const f32, out: []f64) void {
    std.debug.assert(logits.len == out.len and logits.len > 0);
    var max_v: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const x: f64 = @floatCast(v);
        if (x > max_v) max_v = x;
    }
    var sum: f64 = 0.0;
    for (logits) |v| sum += @exp(@as(f64, @floatCast(v)) - max_v);
    const lse = max_v + @log(sum);
    for (logits, out) |v, *o| {
        o.* = @as(f64, @floatCast(v)) - lse;
    }
}

pub const EvalAccumulator = struct {
    tokens: u64 = 0,
    nll_ref: f64 = 0.0,
    nll_quant: f64 = 0.0,
    kl_sum: f64 = 0.0,
    agree_sum: f64 = 0.0,
    ear_sum: f64 = 0.0,

    pub fn init() EvalAccumulator {
        return .{};
    }

    pub fn addSequence(self: *EvalAccumulator, allocator: std.mem.Allocator, batch: EvalBatch) !void {
        if (batch.ids.len == 0) return error.EmptySequence;
        if (batch.vocab == 0) return error.EmptyVocab;
        const seq_len = batch.ids.len;
        const expected = std.math.mul(usize, seq_len, batch.vocab) catch return error.InvalidLogitsShape;
        if (batch.ref_logits.len != expected or batch.quant_logits.len != expected) {
            return error.InvalidLogitsShape;
        }
        if (seq_len < 2) return;

        const lp_ref = try allocator.alloc(f64, batch.vocab);
        defer allocator.free(lp_ref);
        const lp_quant = try allocator.alloc(f64, batch.vocab);
        defer allocator.free(lp_quant);

        for (0..seq_len - 1) |t| {
            const ref_row = batch.ref_logits[t * batch.vocab ..][0..batch.vocab];
            const quant_row = batch.quant_logits[t * batch.vocab ..][0..batch.vocab];
            logSoftmaxRow(ref_row, lp_ref);
            logSoftmaxRow(quant_row, lp_quant);

            const target = batch.ids[t + 1];
            if (target >= batch.vocab) return error.InvalidTargetToken;

            self.nll_ref += -lp_ref[target];
            self.nll_quant += -lp_quant[target];

            var kl_row: f64 = 0.0;
            var ear_row: f64 = 0.0;
            var argmax_ref: usize = 0;
            var argmax_quant: usize = 0;
            var best_ref = lp_ref[0];
            var best_quant = lp_quant[0];
            for (0..batch.vocab) |v| {
                if (lp_ref[v] > best_ref) {
                    best_ref = lp_ref[v];
                    argmax_ref = v;
                }
                if (lp_quant[v] > best_quant) {
                    best_quant = lp_quant[v];
                    argmax_quant = v;
                }
                const p_ref = @exp(lp_ref[v]);
                const p_quant = @exp(lp_quant[v]);
                kl_row += p_ref * (lp_ref[v] - lp_quant[v]);
                ear_row += @min(p_ref, p_quant);
            }
            self.kl_sum += kl_row;
            self.ear_sum += ear_row;
            if (argmax_ref == argmax_quant) self.agree_sum += 1.0;
            self.tokens += 1;
        }
    }

    pub fn finish(self: EvalAccumulator, dtype: []const u8) EvalMetrics {
        if (self.tokens == 0) {
            const nan = std.math.nan(f64);
            return .{
                .tokens = 0,
                .ppl_original = nan,
                .ppl_quantized = nan,
                .kld_nats_per_token = nan,
                .top1_agreement = nan,
                .ear = nan,
                .lossless = false,
                .dtype = dtype,
            };
        }
        const n: f64 = @floatFromInt(self.tokens);
        const kld = self.kl_sum / n;
        return .{
            .tokens = self.tokens,
            .ppl_original = @exp(self.nll_ref / n),
            .ppl_quantized = @exp(self.nll_quant / n),
            .kld_nats_per_token = kld,
            .top1_agreement = self.agree_sum / n,
            .ear = self.ear_sum / n,
            .lossless = kld < LOSSLESS_KLD,
            .dtype = dtype,
        };
    }
};

pub fn aggregateBatches(
    allocator: std.mem.Allocator,
    batches: []const EvalBatch,
    dtype: []const u8,
) !EvalMetrics {
    var acc = EvalAccumulator.init();
    for (batches) |batch| try acc.addSequence(allocator, batch);
    return acc.finish(dtype);
}

/// Parse JSONL evaluation records (`{"text": ...}`) into the concatenated raw
/// text exactly like `load_calibration_ids_offset` (LF line split, `"\n\n"`
/// join, non-JSONL text passed through).
pub fn extractEvalText(allocator: std.mem.Allocator, raw_text: []const u8, is_jsonl: bool) ![]u8 {
    if (!is_jsonl) return allocator.dupe(u8, raw_text);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var first = true;
    var lines = std.mem.splitScalar(u8, raw_text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r\x0b\x0c");
        if (trimmed.len == 0) continue;
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{
            .duplicate_field_behavior = .@"error",
        }) catch return error.InvalidJsonlRecord;
        defer parsed.deinit();
        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidJsonlRecord,
        };
        const text_val = obj.get("text") orelse return error.InvalidJsonlRecord;
        const text = switch (text_val) {
            .string => |s| s,
            else => return error.InvalidJsonlRecord,
        };
        if (!first) try out.appendSlice(allocator, "\n\n");
        first = false;
        try out.appendSlice(allocator, text);
    }
    return out.toOwnedSlice(allocator);
}

pub fn sliceCalibrationIdsOffset(
    allocator: std.mem.Allocator,
    ids: []const u32,
    samples: usize,
    seq_len: usize,
    skip_tokens: usize,
) ![]u32 {
    if (samples == 0 or seq_len == 0) return error.InvalidEvaluationSampling;
    const need = std.math.mul(usize, samples, seq_len) catch return error.InvalidEvaluationSampling;
    const total = std.math.add(usize, skip_tokens, need) catch return error.NotEnoughTokens;
    if (ids.len < total) return error.NotEnoughTokens;
    return allocator.dupe(u32, ids[skip_tokens .. skip_tokens + need]);
}

pub const TokenizeFn = *const fn (
    ctx: ?*const anyopaque,
    allocator: std.mem.Allocator,
    text: []const u8,
) anyerror![]u32;

/// Tokenize raw/JSONL evaluation text and slice `[skip_tokens : skip_tokens +
/// samples * seq_len]`, returning the flat row-major `[samples, seq_len]` ids.
pub fn loadCalibrationIdsOffset(
    allocator: std.mem.Allocator,
    raw_text: []const u8,
    is_jsonl: bool,
    tokenize_fn: TokenizeFn,
    tokenize_ctx: ?*const anyopaque,
    samples: usize,
    seq_len: usize,
    skip_tokens: usize,
) ![]u32 {
    const raw = try extractEvalText(allocator, raw_text, is_jsonl);
    defer allocator.free(raw);
    const ids = try tokenize_fn(tokenize_ctx, allocator, raw);
    defer allocator.free(ids);
    return sliceCalibrationIdsOffset(allocator, ids, samples, seq_len, skip_tokens);
}

// ---------------------------------------------------------------------------
// Quality acceptance (`hi2/quality.py`)
// ---------------------------------------------------------------------------

pub const MetricValue = union(enum) {
    null_val: void,
    boolean: bool,
    integer: i64,
    float: f64,
    string: []const u8,

    pub fn jsonStringify(self: MetricValue, jw: anytype) !void {
        switch (self) {
            .null_val => try jw.write(null),
            .boolean => |b| try jw.write(b),
            .integer => |i| try jw.write(i),
            .float => |f| {
                if (std.math.isFinite(f)) {
                    try jw.write(f);
                } else {
                    try jw.write(null);
                }
            },
            .string => |s| try jw.write(s),
        }
    }

    fn asFiniteNumber(self: MetricValue) ?f64 {
        return switch (self) {
            .integer => |i| @floatFromInt(i),
            .float => |f| if (std.math.isFinite(f)) f else null,
            else => null,
        };
    }
};

pub const MetricEntry = struct {
    key: []const u8,
    value: MetricValue,
};

pub const QualityStatus = enum {
    not_measured,
    measured,
    target_met,
    target_not_met,

    pub fn name(self: QualityStatus) []const u8 {
        return switch (self) {
            .not_measured => "not_measured",
            .measured => "measured",
            .target_met => "target_met",
            .target_not_met => "target_not_met",
        };
    }
};

pub const QualityCriteria = struct {
    max_kld: ?f64 = null,
    max_ppl_ratio: ?f64 = null,
};

pub const QualityReport = struct {
    schema_version: u32 = SCHEMA_VERSION,
    context: []const u8 = "dense_numerical",
    criteria: QualityCriteria,
    metrics: ?[]const MetricEntry,
    failures: []const []const u8,
    status: QualityStatus,
};

pub const OwnedQualityReport = struct {
    arena: std.heap.ArenaAllocator,
    report: QualityReport,

    pub fn deinit(self: *OwnedQualityReport) void {
        self.arena.deinit();
    }
};

fn validateCriteria(criteria: QualityCriteria) !void {
    if (criteria.max_kld) |v| {
        if (!isFiniteF64(v) or v < 0.0) return error.InvalidCriterion;
    }
    if (criteria.max_ppl_ratio) |v| {
        if (!isFiniteF64(v) or v < 0.0) return error.InvalidCriterion;
    }
}

fn lookupMetric(metrics: []const MetricEntry, key: []const u8) ?MetricValue {
    var found: ?MetricValue = null;
    for (metrics) |entry| {
        if (eql(entry.key, key)) found = entry.value;
    }
    return found;
}

fn finiteNumber(v: ?MetricValue) ?f64 {
    const value = v orelse return null;
    return value.asFiniteNumber();
}

/// Explicit acceptance of a final artifact, separate from allocation
/// predictions. Non-finite numeric metrics become JSON `null`, required
/// measurements must be finite positive tokens/perplexity values, and the
/// thresholds are strict upper bounds (`metric > limit` fails).
pub fn assess(
    allocator: std.mem.Allocator,
    metrics: ?[]const MetricEntry,
    criteria: QualityCriteria,
) !OwnedQualityReport {
    try validateCriteria(criteria);
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var metric_list: std.ArrayList(MetricEntry) = .empty;
    if (metrics) |src| {
        for (src) |entry| {
            var value = entry.value;
            switch (value) {
                .float => |f| {
                    if (!std.math.isFinite(f)) value = .{ .null_val = {} };
                },
                else => {},
            }
            const owned_value: MetricValue = switch (value) {
                .string => |s| .{ .string = try a.dupe(u8, s) },
                else => value,
            };
            try metric_list.append(a, .{
                .key = try a.dupe(u8, entry.key),
                .value = owned_value,
            });
        }
    }

    var failures: std.ArrayList([]const u8) = .empty;
    var status: QualityStatus = .not_measured;

    if (metrics) |src| {
        const tokens_num = finiteNumber(lookupMetric(src, "tokens"));
        const ppl_orig_num = finiteNumber(lookupMetric(src, "ppl_original"));
        const ppl_quant_num = finiteNumber(lookupMetric(src, "ppl_quantized"));
        const kld_num = finiteNumber(lookupMetric(src, "kld_nats_per_token"));
        if (tokens_num == null or ppl_orig_num == null or ppl_quant_num == null or kld_num == null) {
            try failures.append(a, "missing or nonfinite required measurements");
        } else {
            const tokens_v = tokens_num.?;
            const ppl_orig = ppl_orig_num.?;
            const ppl_quant = ppl_quant_num.?;
            const kld = kld_num.?;
            if (tokens_v <= 0.0 or ppl_orig <= 0.0 or ppl_quant <= 0.0) {
                try failures.append(a, "no usable tokens or invalid perplexity");
            } else {
                const ratio = ppl_quant / ppl_orig;
                if (!isFiniteF64(ratio)) {
                    try failures.append(a, "nonfinite perplexity ratio");
                } else {
                    var replaced_ratio = false;
                    for (metric_list.items) |*existing| {
                        if (eql(existing.key, "ppl_ratio")) {
                            existing.value = .{ .float = ratio };
                            replaced_ratio = true;
                            break;
                        }
                    }
                    if (!replaced_ratio) {
                        try metric_list.append(a, .{
                            .key = "ppl_ratio",
                            .value = .{ .float = ratio },
                        });
                    }
                    if (criteria.max_kld) |limit| {
                        if (kld > limit) try failures.append(a, "max_kld");
                    }
                    if (criteria.max_ppl_ratio) |limit| {
                        if (ratio > limit) try failures.append(a, "max_ppl_ratio");
                    }
                    if (failures.items.len != 0) {
                        status = .target_not_met;
                    } else if (criteria.max_kld != null or criteria.max_ppl_ratio != null) {
                        status = .target_met;
                    } else {
                        status = .measured;
                    }
                }
            }
        }
    }

    const metric_slice: ?[]const MetricEntry = if (metrics == null)
        null
    else
        try metric_list.toOwnedSlice(a);
    const failure_slice = try failures.toOwnedSlice(a);
    const report = QualityReport{
        .criteria = criteria,
        .metrics = metric_slice,
        .failures = failure_slice,
        .status = status,
    };
    return .{ .arena = arena, .report = report };
}

fn writeQualityFields(jw: *std.json.Stringify, report: QualityReport) !void {
    try jw.objectField("schema_version");
    try jw.write(report.schema_version);
    try jw.objectField("context");
    try jw.write(report.context);
    try jw.objectField("criteria");
    try jw.beginObject();
    if (report.criteria.max_kld) |v| {
        try jw.objectField("max_kld");
        try jw.write(v);
    }
    if (report.criteria.max_ppl_ratio) |v| {
        try jw.objectField("max_ppl_ratio");
        try jw.write(v);
    }
    try jw.endObject();
    try jw.objectField("metrics");
    if (report.metrics) |metrics| {
        try jw.beginObject();
        for (metrics) |entry| {
            try jw.objectField(entry.key);
            try jw.write(entry.value);
        }
        try jw.endObject();
    } else {
        try jw.write(null);
    }
    try jw.objectField("failures");
    try jw.beginArray();
    for (report.failures) |f| try jw.write(f);
    try jw.endArray();
    try jw.objectField("status");
    try jw.write(report.status.name());
}

pub fn qualityReportToJson(allocator: std.mem.Allocator, report: QualityReport) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var jw: std.json.Stringify = .{
        .writer = &out.writer,
        .options = prettyJsonOptions(),
    };
    try jw.beginObject();
    try writeQualityFields(&jw, report);
    try jw.endObject();
    return out.toOwnedSlice();
}

// ---------------------------------------------------------------------------
// Evaluation split and report shape (`hi2/quality.py` + `hi2/evalq.py`)
// ---------------------------------------------------------------------------

pub const DocumentCorpus = struct {
    /// Resolved corpus path (reference `Path(...).resolve()`).
    path: []const u8,
    documents: []const []const u8,
    sha256: []const u8,
};

pub const EvalDatasetReport = struct {
    path: []const u8,
    sha256: []const u8,
    documents: usize,
    exact_overlap_checked_against: []const []const u8,
    semantic_deduplication: []const u8 = "not_measured",
};

pub const OwnedSplitReport = struct {
    arena: std.heap.ArenaAllocator,
    report: EvalDatasetReport,

    pub fn deinit(self: *OwnedSplitReport) void {
        self.arena.deinit();
    }
};

fn resolveLexical(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fs.path.resolveAlloc(allocator, &.{path});
}

/// Reject exact document overlap with known calibration/tuning inputs and
/// return the dataset identity report. Paths are compared after lexical
/// resolution; callers pass already-resolved paths where symlinks matter.
pub fn checkEvaluationSplit(
    allocator: std.mem.Allocator,
    text: DocumentCorpus,
    excluded: []const DocumentCorpus,
) !OwnedSplitReport {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var doc_set = std.StringHashMap(void).init(a);
    for (text.documents) |doc| try doc_set.put(doc, {});
    if (doc_set.count() == 0) return error.EmptyEvaluationCorpus;

    const text_resolved = try resolveLexical(a, text.path);
    const checked = try a.alloc([]const u8, excluded.len);
    for (excluded, 0..) |corpus, i| {
        const ex_resolved = try resolveLexical(a, corpus.path);
        if (eql(text_resolved, ex_resolved)) return error.EvaluationIsCalibration;
        for (corpus.documents) |doc| {
            if (doc_set.contains(doc)) return error.EvaluationOverlap;
        }
        checked[i] = try a.dupe(u8, ex_resolved);
    }

    const report = EvalDatasetReport{
        .path = try a.dupe(u8, text_resolved),
        .sha256 = try a.dupe(u8, text.sha256),
        .documents = doc_set.count(),
        .exact_overlap_checked_against = checked,
        .semantic_deduplication = "not_measured",
    };
    return .{ .arena = arena, .report = report };
}

pub const RecordedFileIdentity = struct {
    path: []const u8,
    sha256: []const u8,
};

/// Validate recorded calibration file identities and return their validated
/// absolute path strings (borrowed from `records`; only the slice is owned by
/// the caller and released with `allocator.free`).
pub fn validateRecordedCalibrationPaths(
    allocator: std.mem.Allocator,
    io: std.Io,
    records: []const RecordedFileIdentity,
) ![]const []const u8 {
    const paths = try allocator.alloc([]const u8, records.len);
    errdefer allocator.free(paths);
    for (records, 0..) |record, i| {
        if (record.path.len == 0 or !std.fs.path.isAbsolute(record.path)) {
            return error.InvalidCalibrationIdentity;
        }
        if (!isHex64(record.sha256)) return error.InvalidCalibrationIdentity;
        const digest = try fileDigestHex(io, record.path);
        if (!std.ascii.eqlIgnoreCase(&digest, record.sha256)) {
            return error.CalibrationDigestMismatch;
        }
        paths[i] = record.path;
    }
    return paths;
}

pub const AuxiliaryInput = struct {
    role: []const u8,
    path: []const u8,
    sha256: []const u8,
};

pub const RunIdentityManifest = struct {
    source_fingerprint: ?[]const u8 = null,
    auxiliary_inputs: []const AuxiliaryInput = &.{},
    run_id: ?[]const u8 = null,
};

pub const EvalSampling = struct {
    samples: usize,
    seq_len: usize,
    dtype: []const u8,
};

pub const EvalArtifact = struct {
    path: []const u8,
    run_id: ?[]const u8,
};

pub const EvalReference = struct {
    source_fingerprint: []const u8,
    auxiliary_inputs: []const AuxiliaryInput,
    matches_quantization_source: ?bool,
};

pub const QualityEvaluationReport = struct {
    quality: QualityReport,
    dataset: ?EvalDatasetReport = null,
    artifact: ?EvalArtifact = null,
    native_runtime: []const u8 = "not_measured",
    sampling: ?EvalSampling = null,
    reference: ?EvalReference = null,
};

pub const OwnedQualityEvaluationReport = struct {
    arena: std.heap.ArenaAllocator,
    report: QualityEvaluationReport,

    pub fn deinit(self: *OwnedQualityEvaluationReport) void {
        self.arena.deinit();
    }
};

fn auxiliaryInputsEqual(a: []const AuxiliaryInput, b: []const AuxiliaryInput) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (!eql(x.role, y.role) or !eql(x.path, y.path) or !eql(x.sha256, y.sha256)) return false;
    }
    return true;
}

fn copyQualityReport(a: std.mem.Allocator, q: QualityReport) !QualityReport {
    var metrics_out: ?[]const MetricEntry = null;
    if (q.metrics) |src| {
        const ms = try a.alloc(MetricEntry, src.len);
        for (src, 0..) |entry, i| {
            const value: MetricValue = switch (entry.value) {
                .string => |s| .{ .string = try a.dupe(u8, s) },
                else => entry.value,
            };
            ms[i] = .{ .key = try a.dupe(u8, entry.key), .value = value };
        }
        metrics_out = ms;
    }
    const failures = try a.alloc([]const u8, q.failures.len);
    for (q.failures, 0..) |f, i| failures[i] = try a.dupe(u8, f);
    return .{
        .schema_version = q.schema_version,
        .context = try a.dupe(u8, q.context),
        .criteria = q.criteria,
        .metrics = metrics_out,
        .failures = failures,
        .status = q.status,
    };
}

fn copyDatasetReport(a: std.mem.Allocator, d: EvalDatasetReport) !EvalDatasetReport {
    const checked = try a.alloc([]const u8, d.exact_overlap_checked_against.len);
    for (d.exact_overlap_checked_against, 0..) |p, i| checked[i] = try a.dupe(u8, p);
    return .{
        .path = try a.dupe(u8, d.path),
        .sha256 = try a.dupe(u8, d.sha256),
        .documents = d.documents,
        .exact_overlap_checked_against = checked,
        .semantic_deduplication = try a.dupe(u8, d.semantic_deduplication),
    };
}

pub const EvaluateQualityOptions = struct {
    max_kld: ?f64 = null,
    max_ppl_ratio: ?f64 = null,
    strict: bool = true,
    samples: usize = 8,
    seq_len: usize = 2048,
    dtype: []const u8 = "float32",
    /// Optional path (`hi2_quality.json`) to publish before the strict gate
    /// rejects a not-measured/target-not-met report.
    report_path: ?[]const u8 = null,
};

pub const EvaluateQualityInput = struct {
    text: DocumentCorpus,
    /// Known calibration/tuning corpora (the split check rejects exact path or
    /// document overlap). Must contain a corpus for every recorded calibration
    /// path so their content digests can be checked before reading documents.
    excluded: []const DocumentCorpus = &.{},
    calibration_records: []const RecordedFileIdentity = &.{},
    current_auxiliary_inputs: []const AuxiliaryInput = &.{},
    current_source_fingerprint: []const u8,
    manifest: RunIdentityManifest = .{},
    options: EvaluateQualityOptions = .{},
    artifact_path: []const u8,
};

pub const EvalMetricsFn = *const fn (
    ctx: ?*const anyopaque,
    allocator: std.mem.Allocator,
) anyerror!EvalMetrics;

/// Port of `quality.evaluate_quality`: verify reference identity, check split
/// overlap, measure metrics through the supplied evaluator, assess the
/// criteria, and attach the evaluation report fields. In strict mode an
/// unmeasured or target-not-met report is returned through `rejected_out`
/// (when supplied) together with `error.QualityRejected`.
pub fn evaluateQuality(
    allocator: std.mem.Allocator,
    io: std.Io,
    input: EvaluateQualityInput,
    eval_ctx: ?*const anyopaque,
    eval_fn: EvalMetricsFn,
    rejected_out: ?*OwnedQualityEvaluationReport,
) !OwnedQualityEvaluationReport {
    if (input.options.samples == 0 or input.options.seq_len < 2) return error.InvalidEvaluationSampling;
    const criteria = QualityCriteria{
        .max_kld = input.options.max_kld,
        .max_ppl_ratio = input.options.max_ppl_ratio,
    };
    try validateCriteria(criteria);

    if (!auxiliaryInputsEqual(input.current_auxiliary_inputs, input.manifest.auxiliary_inputs)) {
        return error.AuxiliaryInputsDiffer;
    }
    if (input.manifest.source_fingerprint) |expected| {
        if (!eql(expected, input.current_source_fingerprint)) return error.ReferenceSourceMismatch;
    }

    const calib_paths = try validateRecordedCalibrationPaths(allocator, io, input.calibration_records);
    defer allocator.free(calib_paths);
    // Mirror `known = recorded calibration paths + excluded`: recorded
    // identities come first, then user-supplied exclusion corpora.
    var ordered_corpora: std.ArrayList(DocumentCorpus) = .empty;
    defer ordered_corpora.deinit(allocator);
    for (calib_paths) |cp| {
        const cp_resolved = try resolveLexical(allocator, cp);
        defer allocator.free(cp_resolved);
        var matched = false;
        for (input.excluded) |corpus| {
            const corpus_resolved = try resolveLexical(allocator, corpus.path);
            defer allocator.free(corpus_resolved);
            if (eql(cp_resolved, corpus_resolved)) {
                try ordered_corpora.append(allocator, corpus);
                matched = true;
                break;
            }
        }
        if (!matched) return error.MissingCalibrationCorpus;
    }
    try ordered_corpora.appendSlice(allocator, input.excluded);

    var dataset = try checkEvaluationSplit(allocator, input.text, ordered_corpora.items);
    defer dataset.deinit();

    const metrics = try eval_fn(eval_ctx, allocator);
    const entries = metrics.toEntries();
    var quality = try assess(allocator, &entries, criteria);
    defer quality.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    var arena_consumed = false;
    errdefer if (!arena_consumed) arena.deinit();
    const a = arena.allocator();

    const aux_copy = try a.alloc(AuxiliaryInput, input.current_auxiliary_inputs.len);
    for (input.current_auxiliary_inputs, 0..) |aux, i| {
        aux_copy[i] = .{
            .role = try a.dupe(u8, aux.role),
            .path = try a.dupe(u8, aux.path),
            .sha256 = try a.dupe(u8, aux.sha256),
        };
    }

    const report = QualityEvaluationReport{
        .quality = try copyQualityReport(a, quality.report),
        .dataset = try copyDatasetReport(a, dataset.report),
        .artifact = .{
            .path = try a.dupe(u8, input.artifact_path),
            .run_id = if (input.manifest.run_id) |rid| try a.dupe(u8, rid) else null,
        },
        .native_runtime = "not_measured",
        .sampling = .{
            .samples = input.options.samples,
            .seq_len = input.options.seq_len,
            .dtype = try a.dupe(u8, input.options.dtype),
        },
        .reference = .{
            .source_fingerprint = try a.dupe(u8, input.current_source_fingerprint),
            .auxiliary_inputs = aux_copy,
            .matches_quantization_source = if (input.manifest.source_fingerprint != null) true else null,
        },
    };
    var owned = OwnedQualityEvaluationReport{ .arena = arena, .report = report };

    if (input.options.report_path) |publish_path| {
        try writeQualityReportFile(allocator, io, publish_path, owned.report);
    }

    const bad = owned.report.quality.status == .not_measured or
        owned.report.quality.status == .target_not_met;
    if (input.options.strict and bad) {
        if (rejected_out) |out| {
            out.* = owned;
            arena_consumed = true;
            return error.QualityRejected;
        }
        owned.deinit();
        arena_consumed = true;
        return error.QualityRejected;
    }
    arena_consumed = true;
    return owned;
}

pub fn evaluationReportToJson(allocator: std.mem.Allocator, report: QualityEvaluationReport) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var jw: std.json.Stringify = .{
        .writer = &out.writer,
        .options = prettyJsonOptions(),
    };
    try jw.beginObject();
    try writeQualityFields(&jw, report.quality);
    if (report.dataset) |dataset| {
        try jw.objectField("dataset");
        try jw.beginObject();
        try jw.objectField("path");
        try jw.write(dataset.path);
        try jw.objectField("sha256");
        try jw.write(dataset.sha256);
        try jw.objectField("documents");
        try jw.write(dataset.documents);
        try jw.objectField("exact_overlap_checked_against");
        try jw.beginArray();
        for (dataset.exact_overlap_checked_against) |p| try jw.write(p);
        try jw.endArray();
        try jw.objectField("semantic_deduplication");
        try jw.write(dataset.semantic_deduplication);
        try jw.endObject();
    }
    if (report.artifact) |artifact| {
        try jw.objectField("artifact");
        try jw.beginObject();
        try jw.objectField("path");
        try jw.write(artifact.path);
        try jw.objectField("run_id");
        try jw.write(artifact.run_id);
        try jw.endObject();
    }
    try jw.objectField("native_runtime");
    try jw.write(report.native_runtime);
    if (report.sampling) |sampling| {
        try jw.objectField("sampling");
        try jw.beginObject();
        try jw.objectField("samples");
        try jw.write(sampling.samples);
        try jw.objectField("seq_len");
        try jw.write(sampling.seq_len);
        try jw.objectField("dtype");
        try jw.write(sampling.dtype);
        try jw.endObject();
    }
    if (report.reference) |reference| {
        try jw.objectField("reference");
        try jw.beginObject();
        try jw.objectField("source_fingerprint");
        try jw.write(reference.source_fingerprint);
        try jw.objectField("auxiliary_inputs");
        try jw.beginArray();
        for (reference.auxiliary_inputs) |aux| {
            try jw.beginObject();
            try jw.objectField("role");
            try jw.write(aux.role);
            try jw.objectField("path");
            try jw.write(aux.path);
            try jw.objectField("sha256");
            try jw.write(aux.sha256);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.objectField("matches_quantization_source");
        try jw.write(reference.matches_quantization_source);
        try jw.endObject();
    }
    try jw.endObject();
    return out.toOwnedSlice();
}

pub fn writeQualityReportFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    report: QualityEvaluationReport,
) !void {
    const json = try evaluationReportToJson(allocator, report);
    defer allocator.free(json);
    const with_newline = try std.fmt.allocPrint(allocator, "{s}\n", .{json});
    defer allocator.free(with_newline);
    try atomicWriteFile(io, path, with_newline);
}

// ---------------------------------------------------------------------------
// Tests for eval metric aggregation and quality reports
// ---------------------------------------------------------------------------

test "metric aggregation empty and non-empty batches" {
    const allocator = std.testing.allocator;

    // Empty batch list: no tokens, non-finite metrics, never lossless.
    const empty = try aggregateBatches(allocator, &.{}, "float32");
    try std.testing.expectEqual(@as(u64, 0), empty.tokens);
    try std.testing.expect(std.math.isNan(empty.ppl_original));
    try std.testing.expect(std.math.isNan(empty.ppl_quantized));
    try std.testing.expect(std.math.isNan(empty.kld_nats_per_token));
    try std.testing.expect(std.math.isNan(empty.top1_agreement));
    try std.testing.expect(std.math.isNan(empty.ear));
    try std.testing.expect(!empty.lossless);

    var empty_entries = empty.toEntries();
    var empty_report = try assess(allocator, &empty_entries, .{});
    defer empty_report.deinit();
    try std.testing.expectEqual(QualityStatus.not_measured, empty_report.report.status);
    try std.testing.expectEqual(@as(usize, 1), empty_report.report.failures.len);
    try std.testing.expectEqualStrings("missing or nonfinite required measurements", empty_report.report.failures[0]);
    const empty_metrics = empty_report.report.metrics.?;
    const ppl_entry = lookupMetric(empty_metrics, "ppl_original").?;
    try std.testing.expect(ppl_entry == .null_val);

    var null_report = try assess(allocator, null, .{ .max_kld = 0.01 });
    defer null_report.deinit();
    try std.testing.expectEqual(QualityStatus.not_measured, null_report.report.status);
    try std.testing.expect(null_report.report.metrics == null);
    try std.testing.expectEqual(@as(usize, 0), null_report.report.failures.len);

    // Non-empty batches: sequence 1 is uniform (2 tokens), sequence 2 is
    // flipped logits (1 token).
    const ref1 = [_]f32{ 0, 0, 0, 0, 0, 0 };
    const quant1 = [_]f32{ 0, 0, 0, 0, 0, 0 };
    const ids1 = [_]u32{ 0, 1, 0 };
    const ref2 = [_]f32{ 1, 0, 1, 0 };
    const quant2 = [_]f32{ 0, 1, 0, 1 };
    const ids2 = [_]u32{ 1, 0 };

    const batch1 = EvalBatch{ .ref_logits = &ref1, .quant_logits = &quant1, .ids = &ids1, .vocab = 2 };
    const batch2 = EvalBatch{ .ref_logits = &ref2, .quant_logits = &quant2, .ids = &ids2, .vocab = 2 };

    const all = [_]EvalBatch{ batch1, batch2 };
    const metrics = try aggregateBatches(allocator, &all, "float32");

    const ln2 = @log(@as(f64, 2.0));
    const e = @exp(@as(f64, 1.0));
    const p_hi = e / (1.0 + e);
    const p_lo = 1.0 / (1.0 + e);
    const nll_ref2 = -@log(p_hi);
    const nll_q2 = -@log(p_lo);
    const kl2 = p_hi - p_lo;
    const ear2 = 2.0 * p_lo;

    try std.testing.expectEqual(@as(u64, 3), metrics.tokens);
    try std.testing.expectApproxEqAbs(@exp((2.0 * ln2 + nll_ref2) / 3.0), metrics.ppl_original, 1e-12);
    try std.testing.expectApproxEqAbs(@exp((2.0 * ln2 + nll_q2) / 3.0), metrics.ppl_quantized, 1e-12);
    try std.testing.expectApproxEqAbs(kl2 / 3.0, metrics.kld_nats_per_token, 1e-12);
    try std.testing.expectApproxEqAbs(2.0 / 3.0, metrics.top1_agreement, 1e-12);
    try std.testing.expectApproxEqAbs((2.0 + ear2) / 3.0, metrics.ear, 1e-12);
    try std.testing.expect(!metrics.lossless);

    // Batch splitting must not change aggregate metrics.
    const single = [_]EvalBatch{batch1};
    const second = [_]EvalBatch{batch2};
    var acc = EvalAccumulator.init();
    for (single) |b| try acc.addSequence(allocator, b);
    for (second) |b| try acc.addSequence(allocator, b);
    const split = acc.finish("float32");
    try std.testing.expectEqual(metrics.tokens, split.tokens);
    try std.testing.expectApproxEqAbs(metrics.kld_nats_per_token, split.kld_nats_per_token, 1e-15);
    try std.testing.expectApproxEqAbs(metrics.ppl_quantized, split.ppl_quantized, 1e-15);

    var entries = metrics.toEntries();
    var measured = try assess(allocator, &entries, .{});
    defer measured.deinit();
    try std.testing.expectEqual(QualityStatus.measured, measured.report.status);
    try std.testing.expectEqual(@as(usize, 0), measured.report.failures.len);
    const ratio_expected = metrics.ppl_quantized / metrics.ppl_original;
    try std.testing.expectApproxEqAbs(
        ratio_expected,
        lookupMetric(measured.report.metrics.?, "ppl_ratio").?.float,
        1e-12,
    );

    var failing = try assess(allocator, &entries, .{ .max_kld = 0.01, .max_ppl_ratio = 1.0 });
    defer failing.deinit();
    try std.testing.expectEqual(QualityStatus.target_not_met, failing.report.status);
    try std.testing.expectEqual(@as(usize, 2), failing.report.failures.len);
    try std.testing.expectEqualStrings("max_kld", failing.report.failures[0]);
    try std.testing.expectEqualStrings("max_ppl_ratio", failing.report.failures[1]);

    var passing = try assess(allocator, &entries, .{ .max_kld = 1.0, .max_ppl_ratio = 2.0 });
    defer passing.deinit();
    try std.testing.expectEqual(QualityStatus.target_met, passing.report.status);
    try std.testing.expectEqual(@as(usize, 0), passing.report.failures.len);

    // Invalid thresholds and invalid metrics.
    try std.testing.expectError(error.InvalidCriterion, assess(allocator, &entries, .{ .max_kld = -1.0 }));
    try std.testing.expectError(error.InvalidCriterion, assess(allocator, &entries, .{ .max_ppl_ratio = std.math.nan(f64) }));

    const bad_entries = [_]MetricEntry{
        .{ .key = "tokens", .value = .{ .integer = 0 } },
        .{ .key = "ppl_original", .value = .{ .float = 2.0 } },
        .{ .key = "ppl_quantized", .value = .{ .float = 2.1 } },
        .{ .key = "kld_nats_per_token", .value = .{ .float = 0.01 } },
    };
    var zero_tokens = try assess(allocator, &bad_entries, .{});
    defer zero_tokens.deinit();
    try std.testing.expectEqual(QualityStatus.not_measured, zero_tokens.report.status);
    try std.testing.expectEqualStrings("no usable tokens or invalid perplexity", zero_tokens.report.failures[0]);

    const boolean_tokens = [_]MetricEntry{
        .{ .key = "tokens", .value = .{ .boolean = true } },
        .{ .key = "ppl_original", .value = .{ .float = 2.0 } },
        .{ .key = "ppl_quantized", .value = .{ .float = 2.1 } },
        .{ .key = "kld_nats_per_token", .value = .{ .float = 0.01 } },
    };
    var bad_tokens = try assess(allocator, &boolean_tokens, .{});
    defer bad_tokens.deinit();
    try std.testing.expectEqual(QualityStatus.not_measured, bad_tokens.report.status);
    try std.testing.expectEqualStrings("missing or nonfinite required measurements", bad_tokens.report.failures[0]);

    // JSON shape and non-finite replacement.
    const json = try qualityReportToJson(allocator, empty_report.report);
    defer allocator.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("not_measured", parsed.value.object.get("status").?.string);
    try std.testing.expect(parsed.value.object.get("metrics").?.object.get("ppl_original").? == .null);
}

const EvalCallbackCtx = struct {
    metrics: EvalMetrics,
};

fn evalCallback(
    ctx: ?*const anyopaque,
    allocator: std.mem.Allocator,
) anyerror!EvalMetrics {
    _ = allocator;
    const c: *const EvalCallbackCtx = @ptrCast(@alignCast(ctx.?));
    return c.metrics;
}

test "evaluation report shape and strict quality gate" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const text_sha = sha256HexBytes("held-out text");
    const calib_sha = sha256HexBytes("calibration text");
    const text_docs = [_][]const u8{ "doc a", "doc b" };
    const calib_docs = [_][]const u8{ "calib a" };
    const excluded = [_]DocumentCorpus{.{
        .path = "/tmp/hi2-eval/calib.txt",
        .documents = &calib_docs,
        .sha256 = &calib_sha,
    }};

    const metrics = EvalMetrics{
        .tokens = 6,
        .ppl_original = 10.0,
        .ppl_quantized = 10.1,
        .kld_nats_per_token = 0.001,
        .top1_agreement = 0.95,
        .ear = 0.97,
        .lossless = true,
        .dtype = "float32",
    };
    var ctx = EvalCallbackCtx{ .metrics = metrics };

    const input = EvaluateQualityInput{
        .text = .{
            .path = "/tmp/hi2-eval/eval.txt",
            .documents = &text_docs,
            .sha256 = &text_sha,
        },
        .excluded = &excluded,
        .current_source_fingerprint = "source-fp",
        .manifest = .{
            .source_fingerprint = "source-fp",
            .run_id = "run-123",
        },
        .options = .{
            .max_kld = 0.01,
            .max_ppl_ratio = 1.05,
            .strict = false,
            .samples = 2,
            .seq_len = 4,
            .dtype = "float32",
        },
        .artifact_path = "/tmp/hi2-eval/out",
    };

    var report = try evaluateQuality(allocator, io, input, &ctx, evalCallback, null);
    defer report.deinit();
    try std.testing.expectEqual(QualityStatus.target_met, report.report.quality.status);
    try std.testing.expectEqual(@as(usize, 2), report.report.dataset.?.documents);
    try std.testing.expectEqualStrings("/tmp/hi2-eval/eval.txt", report.report.dataset.?.path);
    try std.testing.expectEqualStrings(&text_sha, report.report.dataset.?.sha256);
    try std.testing.expectEqual(@as(usize, 1), report.report.dataset.?.exact_overlap_checked_against.len);
    try std.testing.expectEqualStrings("/tmp/hi2-eval/calib.txt", report.report.dataset.?.exact_overlap_checked_against[0]);
    try std.testing.expectEqualStrings("not_measured", report.report.dataset.?.semantic_deduplication);
    try std.testing.expectEqualStrings("/tmp/hi2-eval/out", report.report.artifact.?.path);
    try std.testing.expectEqualStrings("run-123", report.report.artifact.?.run_id.?);
    try std.testing.expectEqualStrings("not_measured", report.report.native_runtime);
    try std.testing.expectEqual(@as(usize, 2), report.report.sampling.?.samples);
    try std.testing.expectEqual(@as(usize, 4), report.report.sampling.?.seq_len);
    try std.testing.expectEqualStrings("float32", report.report.sampling.?.dtype);
    try std.testing.expectEqualStrings("source-fp", report.report.reference.?.source_fingerprint);
    try std.testing.expectEqual(true, report.report.reference.?.matches_quantization_source.?);

    const json = try evaluationReportToJson(allocator, report.report);
    defer allocator.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("target_met", root.get("status").?.string);
    try std.testing.expectEqualStrings("not_measured", root.get("native_runtime").?.string);
    try std.testing.expectEqual(@as(i64, 2), root.get("sampling").?.object.get("samples").?.integer);
    try std.testing.expectEqualStrings("source-fp", root.get("reference").?.object.get("source_fingerprint").?.string);
    try std.testing.expect(root.get("reference").?.object.get("auxiliary_inputs").?.array.items.len == 0);
    try std.testing.expect(root.get("dataset").?.object.get("documents").?.integer == 2);
    try std.testing.expect(root.get("artifact").?.object.get("run_id").?.string.len == 7);

    // Strict rejection carries the report back like QualityRejected.report.
    var fail_ctx = EvalCallbackCtx{ .metrics = .{
        .tokens = 6,
        .ppl_original = 10.0,
        .ppl_quantized = 11.0,
        .kld_nats_per_token = 0.02,
        .top1_agreement = 0.9,
        .ear = 0.9,
        .lossless = false,
        .dtype = "float32",
    } };
    var rejected_storage: OwnedQualityEvaluationReport = undefined;
    var strict_input = input;
    strict_input.options.strict = true;
    strict_input.options.max_kld = 0.01;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const quality_path = try std.fmt.allocPrint(allocator, "{s}/hi2_quality.json", .{path_buf[0..dir_len]});
    defer allocator.free(quality_path);
    strict_input.options.report_path = quality_path;
    try std.testing.expectError(
        error.QualityRejected,
        evaluateQuality(allocator, io, strict_input, &fail_ctx, evalCallback, &rejected_storage),
    );
    try std.testing.expectEqual(QualityStatus.target_not_met, rejected_storage.report.quality.status);
    rejected_storage.deinit();
    const published_bytes = try readFileAlloc(allocator, io, quality_path, 1 << 20);
    defer allocator.free(published_bytes);
    var published = try std.json.parseFromSlice(std.json.Value, allocator, published_bytes, .{});
    defer published.deinit();
    try std.testing.expectEqualStrings("target_not_met", published.value.object.get("status").?.string);

    // Overlap and identity checks.
    const overlap_docs = [_][]const u8{ "doc b" };
    const overlap_excl = [_]DocumentCorpus{.{
        .path = "/tmp/hi2-eval/other.txt",
        .documents = &overlap_docs,
        .sha256 = "0000000000000000000000000000000000000000000000000000000000000000",
    }};
    var overlap_input = input;
    overlap_input.excluded = &overlap_excl;
    try std.testing.expectError(
        error.EvaluationOverlap,
        evaluateQuality(allocator, io, overlap_input, &ctx, evalCallback, null),
    );

    var empty_docs = [_][]const u8{};
    var empty_text = input.text;
    empty_text.documents = &empty_docs;
    var empty_input = input;
    empty_input.text = empty_text;
    try std.testing.expectError(
        error.EmptyEvaluationCorpus,
        evaluateQuality(allocator, io, empty_input, &ctx, evalCallback, null),
    );

    var bad_ref = input;
    bad_ref.manifest.source_fingerprint = "different-fp";
    try std.testing.expectError(
        error.ReferenceSourceMismatch,
        evaluateQuality(allocator, io, bad_ref, &ctx, evalCallback, null),
    );

    const aux = [_]AuxiliaryInput{.{
        .role = "mmproj",
        .path = "/tmp/mmproj.gguf",
        .sha256 = "abcd",
    }};
    var bad_aux = input;
    bad_aux.current_auxiliary_inputs = &aux;
    try std.testing.expectError(
        error.AuxiliaryInputsDiffer,
        evaluateQuality(allocator, io, bad_aux, &ctx, evalCallback, null),
    );

    var bad_opt = input;
    bad_opt.options.seq_len = 1;
    try std.testing.expectError(
        error.InvalidEvaluationSampling,
        evaluateQuality(allocator, io, bad_opt, &ctx, evalCallback, null),
    );

    // Summary-line JSON also works for a plain quality report.
    var plain = try assess(allocator, &metrics.toEntries(), .{});
    defer plain.deinit();
    const plain_json = try qualityReportToJson(allocator, plain.report);
    defer allocator.free(plain_json);
    try std.testing.expect(std.mem.indexOf(u8, plain_json, "\"status\": \"measured\"") != null);
}

test "eval text extraction and calibration id offset slicing" {
    const allocator = std.testing.allocator;

    const raw_jsonl = "{\"text\":\"alpha\"}\n\n{\"text\":\"beta\"}\n";
    const extracted = try extractEvalText(allocator, raw_jsonl, true);
    defer allocator.free(extracted);
    try std.testing.expectEqualStrings("alpha\n\nbeta", extracted);

    const ids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const sliced = try sliceCalibrationIdsOffset(allocator, &ids, 2, 3, 2);
    defer allocator.free(sliced);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 4, 5, 6, 7 }, sliced);
    try std.testing.expectError(error.NotEnoughTokens, sliceCalibrationIdsOffset(allocator, &ids, 2, 3, 5));
}

// ---------------------------------------------------------------------------
// Export v6 tensor selection and BPW maps (`hi2/export_v6.py`)
// ---------------------------------------------------------------------------

fn endsWithSuffix(name: []const u8, suffix: []const u8) bool {
    return std.mem.endsWith(u8, name, suffix);
}

fn boundarySuffix(name: []const u8, suffix: []const u8) bool {
    if (eql(name, suffix)) return true;
    if (!endsWithSuffix(name, suffix)) return false;
    return name.len > suffix.len and name[name.len - suffix.len - 1] == '.';
}

fn tokenFollowedByDot(name: []const u8, token: []const u8) bool {
    var search: usize = 0;
    while (std.mem.indexOfPos(u8, name, search, token)) |pos| : (search = pos + 1) {
        if (pos == 0 or name[pos - 1] == '.') {
            const after = pos + token.len;
            if (after < name.len and name[after] == '.') return true;
        }
    }
    return false;
}

fn containsNgramShard(name: []const u8) bool {
    const lit = "ngram_embedding.shard_";
    var search: usize = 0;
    while (std.mem.indexOfPos(u8, name, search, lit)) |pos| : (search = pos + 1) {
        const start = pos + lit.len;
        var j = start;
        while (j < name.len and std.ascii.isDigit(name[j])) j += 1;
        if (j > start) return true;
    }
    return false;
}

pub fn hardExcludeV6(name: []const u8) bool {
    if (std.mem.indexOf(u8, name, "norm") != null or
        std.mem.indexOf(u8, name, "router") != null or
        std.mem.indexOf(u8, name, "indexer") != null or
        std.mem.indexOf(u8, name, "conv1d") != null or
        std.mem.indexOf(u8, name, "hyper_connection") != null or
        std.mem.indexOf(u8, name, "shared_expert_gate") != null or
        std.mem.indexOf(u8, name, ".ple.key_proj") != null or
        std.mem.indexOf(u8, name, ".ple.value_proj") != null or
        std.mem.indexOf(u8, name, ".ple.conv1d") != null or
        std.mem.indexOf(u8, name, "engram_layer.multi_head_embedding") != null or
        std.mem.indexOf(u8, name, "hc_attn_layer") != null or
        std.mem.indexOf(u8, name, "hc_mlp_layer") != null or
        std.mem.indexOf(u8, name, "attn_hc") != null or
        std.mem.indexOf(u8, name, "ffn_hc") != null or
        std.mem.indexOf(u8, name, "hc_head") != null)
    {
        return true;
    }
    if(endsWithSuffix(name, ".mlp.gate") or endsWithSuffix(name, ".mlp.gate.weight") or
        endsWithSuffix(name, ".in_proj_a") or endsWithSuffix(name, ".in_proj_a.weight") or
        endsWithSuffix(name, ".in_proj_b") or endsWithSuffix(name, ".in_proj_b.weight") or
        endsWithSuffix(name, ".bias"))
    {
        return true;
    }
    if (tokenFollowedByDot(name, "visual") or tokenFollowedByDot(name, "mtp") or
        tokenFollowedByDot(name, "vit") or tokenFollowedByDot(name, "vision_tower") or
        tokenFollowedByDot(name, "dfly_layers"))
    {
        return true;
    }
    if (containsNgramShard(name)) return true;
    return false;
}

pub fn defaultExcludeV6(name: []const u8) bool {
    if (std.mem.indexOf(u8, name, "embed") != null or
        std.mem.indexOf(u8, name, "lm_head") != null)
    {
        return true;
    }
    return hardExcludeV6(name);
}

fn matchesEngramEmbedding(name: []const u8) bool {
    const lit = "engram_layer.multi_head_embedding";
    var search: usize = 0;
    while (std.mem.indexOfPos(u8, name, search, lit)) |pos| : (search = pos + 1) {
        if (pos != 0 and name[pos - 1] != '.') continue;
        const after = pos + lit.len;
        if (after >= name.len or name[after] != '.') continue;
        var segments = std.mem.splitScalar(u8, name[after + 1 ..], '.');
        var last: ?[]const u8 = null;
        var ok = true;
        while (segments.next()) |segment| {
            if (segment.len == 0) {
                ok = false;
                break;
            }
            last = segment;
        }
        if (ok and last != null and eql(last.?, "weight")) return true;
    }
    return false;
}

/// Regex `DEFAULT_ROW_TABLE_INCLUDE` from `export_v5.py`.
pub fn defaultRowTableIncludeV6(name: []const u8) bool {
    if (boundarySuffix(name, "embed_tokens.weight") or
        boundarySuffix(name, "lookup_table.weight") or
        boundarySuffix(name, "engram_table.weight"))
    {
        return true;
    }
    if (endsWithSuffix(name, ".weight") or eql(name, "weight")) {
        const lit = "ngram_embedding.shard_";
        var search: usize = 0;
        while (std.mem.indexOfPos(u8, name, search, lit)) |pos| : (search = pos + 1) {
            if (pos != 0 and name[pos - 1] != '.') continue;
            var j = pos + lit.len;
            const d0 = j;
            while (j < name.len and std.ascii.isDigit(name[j])) j += 1;
            if (j > d0 and eql(name[j..], ".weight")) return true;
        }
    }
    return matchesEngramEmbedding(name);
}

pub const EligibilityOptions = struct {
    include: ?NameMatcher = null,
    /// `null` uses `DEFAULT_EXCLUDE` (the exporter default).
    exclude: ?NameMatcher = null,
    rot_in: u32 = 128,
    plain6_include: ?NameMatcher = null,
    tier6_include: ?NameMatcher = null,
    plain8_include: ?NameMatcher = null,
    row_table_include: ?NameMatcher = null,
};

/// HI2 v6 linear eligibility: 2-D floating `.weight`, rows multiple of 16,
/// cols multiple of `rot_in`, with the `_HARD_EXCLUDE_V6` structural filters,
/// optional include/exclude patterns and plain6/tier6/plain8 pins.
pub fn isEligibleV6(name: []const u8, shape: []const usize, dtype: DType, opts: EligibilityOptions) bool {
    if (shape.len != 2 or
        !endsWithSuffix(name, ".weight") or
        !dtype.isFloating() or
        shape[1] == 0 or
        opts.rot_in == 0 or
        shape[1] % opts.rot_in != 0 or
        shape[0] < TILE_H_V6 or
        shape[0] % TILE_H_V6 != 0)
    {
        return false;
    }
    if (opts.row_table_include) |m| {
        if (m.matches(name)) return false;
    }
    if (hardExcludeV6(name)) return false;
    if (opts.include) |m| {
        if (!m.matches(name)) return false;
    }
    if (opts.plain8_include) |m| {
        if (m.matches(name)) return true;
    }
    if (opts.tier6_include) |m| {
        if (m.matches(name)) return true;
    }
    if (opts.plain6_include) |m| {
        if (m.matches(name)) return true;
    }
    if (opts.exclude) |m| return !m.matches(name);
    return !defaultExcludeV6(name);
}

/// Explicit tier pin precedence: plain8 > tier6 > plain6.
pub fn resolveForcedV6Code(name: []const u8, profile: []const u8, opts: EligibilityOptions) ?[]const u8 {
    if (opts.plain8_include) |m| {
        if (m.matches(name)) return "plain8";
    }
    if (opts.tier6_include) |m| {
        if (m.matches(name)) return if (eql(profile, "fast")) "u24_p3sum_f4" else "u24_p4sum_f4";
    }
    if (opts.plain6_include) |m| {
        if (m.matches(name)) return "plain6";
    }
    return null;
}

/// `_row_table_kind`: int8row takes precedence over packedrow.
pub fn rowTableKind(fields: []const []const u8) ?[]const u8 {
    var has_packed = false;
    for (fields) |f| {
        if (eql(f, "row_i8")) return "int8row";
        if (eql(f, "row_codes")) has_packed = true;
    }
    if (has_packed) return "packedrow";
    return null;
}

pub const BpwRule = struct {
    pattern: []const u8,
    bpw: f64,
    matcher: ?NameMatcher = null,
};

pub const OwnedBpwRules = struct {
    arena: std.heap.ArenaAllocator,
    rules: []const BpwRule,

    pub fn deinit(self: *OwnedBpwRules) void {
        self.arena.deinit();
    }
};

fn trimAsciiSpace(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

/// Parse `pattern=bpw[,pattern=bpw...]` into ordered rules. A supplied
/// matcher compiler validates and compiles each pattern (the reference uses
/// `re.compile` here); when omitted, rules parse but `resolveBpw` requires a
/// compiled matcher rather than faking regex semantics.
pub fn parseBpwMap(
    allocator: std.mem.Allocator,
    spec: ?[]const u8,
    compiler: ?MatcherCompiler,
) !OwnedBpwRules {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    var rules: std.ArrayList(BpwRule) = .empty;
    if (spec) |full| {
        if (full.len > 0) {
            var parts = std.mem.splitScalar(u8, full, ',');
            while (parts.next()) |raw_part| {
                const part = trimAsciiSpace(raw_part);
                if (part.len == 0) continue;
                const eq = std.mem.lastIndexOfScalar(u8, part, '=') orelse return error.InvalidBpwMap;
                const pat = part[0..eq];
                const val_text = trimAsciiSpace(part[eq + 1 ..]);
                if (pat.len == 0 or eq == 0) return error.InvalidBpwMap;
                const bpw = std.fmt.parseFloat(f64, val_text) catch return error.InvalidBpwMap;
                if (!(bpw >= 0.5 and bpw <= 16.0)) return error.InvalidBpwMap;
                const pat_copy = try a.dupe(u8, pat);
                const matcher: ?NameMatcher = if (compiler) |c|
                    try c.compileFn(c.ctx, a, pat_copy)
                else
                    null;
                try rules.append(a, .{
                    .pattern = pat_copy,
                    .bpw = bpw,
                    .matcher = matcher,
                });
            }
        }
    }
    return .{ .arena = arena, .rules = try rules.toOwnedSlice(a) };
}

/// First matching rule wins; otherwise the default.
pub fn resolveBpw(name: []const u8, default_bpw: f64, rules: []const BpwRule) !f64 {
    for (rules) |rule| {
        const matcher = rule.matcher orelse return error.MatcherNotCompiled;
        if (matcher.matches(name)) return rule.bpw;
    }
    return default_bpw;
}

// ---------------------------------------------------------------------------
// SHA-256 integrity manifest (`conformance_v5.py` / `conformance_v6.py`)
// ---------------------------------------------------------------------------

pub const ManifestFileEntry = struct {
    name: []const u8,
    sha256: []const u8,
};

pub const ManifestTensorEntry = struct {
    name: []const u8,
    shard: []const u8,
    dtype: []const u8,
    shape: []const usize,
    nbytes: usize,
    sha256: []const u8,
};

pub const Sha256Manifest = struct {
    manifest_version: u32 = 1,
    format_version: []const u8,
    tensor_count: usize,
    files: []const ManifestFileEntry,
    tensors: []const ManifestTensorEntry,
};

pub const OwnedSha256Manifest = struct {
    arena: std.heap.ArenaAllocator,
    manifest: Sha256Manifest,

    pub fn deinit(self: *OwnedSha256Manifest) void {
        self.arena.deinit();
    }
};

pub const ManifestTensorInput = struct {
    name: []const u8,
    shard: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

pub const ManifestFileInput = struct {
    name: []const u8,
    data: []const u8,
};

pub const ManifestVerification = struct {
    manifest_ok: bool = true,
    checked_tensors: usize,
    checked_files: usize,
};

fn lessFileName(_: void, a: ManifestFileEntry, b: ManifestFileEntry) bool {
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn lessTensorName(_: void, a: ManifestTensorEntry, b: ManifestTensorEntry) bool {
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn lessString(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn shapesEqual(a: []const usize, b: []const usize) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x != y) return false;
    return true;
}

pub fn buildSha256Manifest(
    allocator: std.mem.Allocator,
    format_version: []const u8,
    tensors: []const ManifestTensorInput,
    files: []const ManifestFileInput,
) !OwnedSha256Manifest {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    const file_entries = try a.alloc(ManifestFileEntry, files.len);
    for (files, 0..) |f, i| {
        const digest = sha256HexBytes(f.data);
        file_entries[i] = .{
            .name = try a.dupe(u8, f.name),
            .sha256 = try a.dupe(u8, &digest),
        };
    }
    std.mem.sort(ManifestFileEntry, file_entries, {}, lessFileName);
    for (1..file_entries.len) |i| {
        if (eql(file_entries[i - 1].name, file_entries[i].name)) return error.DuplicateFileName;
    }

    const tensor_entries = try a.alloc(ManifestTensorEntry, tensors.len);
    for (tensors, 0..) |t, i| {
        const digest = sha256HexBytes(t.data);
        const shape_copy = try a.alloc(usize, t.shape.len);
        @memcpy(shape_copy, t.shape);
        tensor_entries[i] = .{
            .name = try a.dupe(u8, t.name),
            .shard = try a.dupe(u8, t.shard),
            .dtype = try a.dupe(u8, t.dtype),
            .shape = shape_copy,
            .nbytes = t.data.len,
            .sha256 = try a.dupe(u8, &digest),
        };
    }
    std.mem.sort(ManifestTensorEntry, tensor_entries, {}, lessTensorName);
    for (1..tensor_entries.len) |i| {
        if (eql(tensor_entries[i - 1].name, tensor_entries[i].name)) return error.DuplicateTensorName;
    }

    const manifest = Sha256Manifest{
        .manifest_version = 1,
        .format_version = try a.dupe(u8, format_version),
        .tensor_count = tensor_entries.len,
        .files = file_entries,
        .tensors = tensor_entries,
    };
    return .{ .arena = arena, .manifest = manifest };
}

pub fn manifestToJson(allocator: std.mem.Allocator, manifest: Sha256Manifest) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var jw: std.json.Stringify = .{
        .writer = &out.writer,
        .options = prettyJsonOptions(),
    };
    try jw.beginObject();
    try jw.objectField("files");
    try jw.beginObject();
    for (manifest.files) |f| {
        try jw.objectField(f.name);
        try jw.write(f.sha256);
    }
    try jw.endObject();
    try jw.objectField("format_version");
    try jw.write(manifest.format_version);
    try jw.objectField("manifest_version");
    try jw.write(manifest.manifest_version);
    try jw.objectField("tensor_count");
    try jw.write(manifest.tensor_count);
    try jw.objectField("tensors");
    try jw.beginObject();
    for (manifest.tensors) |t| {
        try jw.objectField(t.name);
        try jw.beginObject();
        try jw.objectField("dtype");
        try jw.write(t.dtype);
        try jw.objectField("nbytes");
        try jw.write(t.nbytes);
        try jw.objectField("sha256");
        try jw.write(t.sha256);
        try jw.objectField("shape");
        try jw.beginArray();
        for (t.shape) |dim| try jw.write(dim);
        try jw.endArray();
        try jw.objectField("shard");
        try jw.write(t.shard);
        try jw.endObject();
    }
    try jw.endObject();
    try jw.endObject();
    return out.toOwnedSlice();
}

fn jsonAsInt(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |f| if (std.math.isFinite(f) and f >= @as(f64, @floatFromInt(std.math.minInt(i64) + 1)) and f <= @as(f64, @floatFromInt(std.math.maxInt(i64))) and f == @floor(f))
            @intFromFloat(f)
        else
            null,
        else => null,
    };
}

fn jsonObjectString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonPythonTruthy(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |i| i != 0,
        .float => |f| f != 0.0,
        .number_string => |s| s.len != 0,
        .string => |s| s.len != 0,
        .array => |a| a.items.len != 0,
        .object => |o| o.count() != 0,
    };
}

pub fn parseSha256Manifest(allocator: std.mem.Allocator, json_bytes: []const u8) !OwnedSha256Manifest {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidManifest;
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidManifest,
    };
    const manifest_version: i64 = if (root.get("manifest_version")) |v|
        jsonAsInt(v) orelse return error.InvalidManifest
    else
        1;
    if (manifest_version < 0 or manifest_version > std.math.maxInt(u32)) return error.InvalidManifest;
    const format_version: []const u8 = if (root.get("format_version")) |v| switch (v) {
        .string => |s| s,
        else => return error.InvalidManifest,
    } else "";
    const tensor_count_given: ?i64 = if (root.get("tensor_count")) |v| blk: {
        const i = jsonAsInt(v) orelse return error.InvalidManifest;
        if (i < 0) return error.InvalidManifest;
        break :blk i;
    } else null;

    const files_obj = if (root.get("files")) |files_val| switch (files_val) {
        .object => |o| o,
        else => return error.InvalidManifest,
    } else std.json.ObjectMap{};
    const file_entries = try a.alloc(ManifestFileEntry, files_obj.count());
    var file_it = files_obj.iterator();
    var fi: usize = 0;
    while (file_it.next()) |entry| : (fi += 1) {
        const digest = switch (entry.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        file_entries[fi] = .{
            .name = try a.dupe(u8, entry.key_ptr.*),
            .sha256 = try a.dupe(u8, digest),
        };
    }
    std.mem.sort(ManifestFileEntry, file_entries, {}, lessFileName);

    const tensors_obj = if (root.get("tensors")) |tensors_val| switch (tensors_val) {
        .object => |o| o,
        else => return error.InvalidManifest,
    } else std.json.ObjectMap{};
    const tensor_entries = try a.alloc(ManifestTensorEntry, tensors_obj.count());
    var tensor_it = tensors_obj.iterator();
    var ti: usize = 0;
    while (tensor_it.next()) |entry| : (ti += 1) {
        const name = try a.dupe(u8, entry.key_ptr.*);
        const obj = switch (entry.value_ptr.*) {
            .object => |o| o,
            else => return error.InvalidManifest,
        };
        const shard = try a.dupe(u8, jsonObjectString(obj, "shard") orelse return error.InvalidManifest);
        const dtype = try a.dupe(u8, jsonObjectString(obj, "dtype") orelse return error.InvalidManifest);
        const sha = try a.dupe(u8, jsonObjectString(obj, "sha256") orelse return error.InvalidManifest);
        const nbytes_i: i64 = if (obj.get("nbytes")) |v| blk: {
            const i = jsonAsInt(v) orelse return error.InvalidManifest;
            if (i < 0) return error.InvalidManifest;
            break :blk i;
        } else 0;
        const shape_val = obj.get("shape") orelse return error.InvalidManifest;
        const shape_arr = switch (shape_val) {
            .array => |arr| arr,
            else => return error.InvalidManifest,
        };
        const shape = try a.alloc(usize, shape_arr.items.len);
        for (shape_arr.items, 0..) |dim_val, di| {
            const dim = jsonAsInt(dim_val) orelse return error.InvalidManifest;
            if (dim < 0) return error.InvalidManifest;
            shape[di] = @intCast(dim);
        }
        tensor_entries[ti] = .{
            .name = name,
            .shard = shard,
            .dtype = dtype,
            .shape = shape,
            .nbytes = @intCast(nbytes_i),
            .sha256 = sha,
        };
    }
    std.mem.sort(ManifestTensorEntry, tensor_entries, {}, lessTensorName);

    const manifest = Sha256Manifest{
        .manifest_version = @intCast(manifest_version),
        .format_version = try a.dupe(u8, format_version),
        .tensor_count = @intCast(tensor_count_given orelse @as(i64, @intCast(tensor_entries.len))),
        .files = file_entries,
        .tensors = tensor_entries,
    };
    return .{ .arena = arena, .manifest = manifest };
}

pub fn verifySha256Manifest(
    allocator: std.mem.Allocator,
    manifest: Sha256Manifest,
    tensors: []const ManifestTensorInput,
    files: []const ManifestFileInput,
) !ManifestVerification {
    var file_map = std.StringHashMap(usize).init(allocator);
    defer file_map.deinit();
    for (files, 0..) |f, i| {
        if (file_map.contains(f.name)) return error.DuplicateFileName;
        try file_map.put(f.name, i);
    }
    var checked_files: usize = 0;
    for (manifest.files) |entry| {
        const idx = file_map.get(entry.name) orelse return error.MissingTrackedFile;
        const got = sha256HexBytes(files[idx].data);
        if (!eql(&got, entry.sha256)) return error.DigestMismatch;
        checked_files += 1;
    }

    var tensor_map = std.StringHashMap(usize).init(allocator);
    defer tensor_map.deinit();
    var shard_set = std.StringHashMap(void).init(allocator);
    defer shard_set.deinit();
    for (tensors, 0..) |t, i| {
        if (tensor_map.contains(t.name)) return error.DuplicateTensorName;
        try tensor_map.put(t.name, i);
        try shard_set.put(t.shard, {});
    }

    var shard_list: std.ArrayList([]const u8) = .empty;
    defer shard_list.deinit(allocator);
    var seen_shards = std.StringHashMap(void).init(allocator);
    defer seen_shards.deinit();
    for (manifest.tensors) |entry| {
        if (!seen_shards.contains(entry.shard)) {
            try seen_shards.put(entry.shard, {});
            try shard_list.append(allocator, entry.shard);
        }
    }
    std.mem.sort([]const u8, shard_list.items, {}, lessString);

    var checked_tensors: usize = 0;
    for (shard_list.items) |shard| {
        if (!shard_set.contains(shard)) return error.MissingShard;
        for (manifest.tensors) |entry| {
            if (!eql(entry.shard, shard)) continue;
            const idx = tensor_map.get(entry.name) orelse return error.MissingTensor;
            const input = tensors[idx];
            if (!eql(input.shard, shard)) return error.MissingTensor;
            if (!shapesEqual(input.shape, entry.shape)) return error.ShapeMismatch;
            if (!eql(input.dtype, entry.dtype)) return error.DtypeMismatch;
            const got = sha256HexBytes(input.data);
            if (!eql(&got, entry.sha256)) return error.DigestMismatch;
            checked_tensors += 1;
        }
    }
    return .{
        .manifest_ok = true,
        .checked_tensors = checked_tensors,
        .checked_files = checked_files,
    };
}

pub fn writeSha256ManifestFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    manifest: Sha256Manifest,
) !void {
    const json = try manifestToJson(allocator, manifest);
    defer allocator.free(json);
    const with_newline = try std.fmt.allocPrint(allocator, "{s}\n", .{json});
    defer allocator.free(with_newline);
    try atomicWriteFile(io, path, with_newline);
}

pub fn readSha256ManifestFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_bytes: usize,
) !OwnedSha256Manifest {
    const bytes = try readFileAlloc(allocator, io, path, max_bytes);
    defer allocator.free(bytes);
    return parseSha256Manifest(allocator, bytes);
}

// ---------------------------------------------------------------------------
// HI2 v6 container validation and structural report (`export_v6.py` + `format_v6.py`)
// ---------------------------------------------------------------------------

/// Local HI2 v6 wire container view. Integer fields use the unsigned bit
/// pattern of the wire `int32` where decoding expects u32; shapes are implied
/// by slice lengths (`row_scale.len` = R, tile count divisible by R/16).
/// `part_off` marks a stacked container and then `cb3_a`/`cb3_b`/`blk_scale`
/// are stacked per piece (`[n_pieces, 8]` / `[R_total, n_bk]`).
pub const V6Container = struct {
    base: []const u8 = "",
    codes: ?[]const u32 = null,
    tile_off: ?[]const u32 = null,
    tile_code_id: ?[]const u8 = null,
    row_scale: ?[]const f32 = null,
    part_off: ?[]const u32 = null,
    cb3_a: ?[]const i8 = null,
    cb3_b: ?[]const i8 = null,
    blk_scale: ?[]const u16 = null,
    blk_scale_cols: usize = 0,
    rot_in: u32 = 128,
    rot_out: u32 = 1,
    outer_svh: bool = true,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW,
    col_off: u32 = 0,
    row_off: u32 = 0,
    nparts: ?usize = null,
};

pub const ContainerValidation = struct {
    n_logical: usize,
    weights: u64,
    bit_sum: f64,
    has_cb: bool,
    is_stacked: bool,
    used_codes: []const []const u8,

    pub fn deinit(self: *ContainerValidation, allocator: std.mem.Allocator) void {
        allocator.free(self.used_codes);
    }
};

const ExpandedSlimLayout = struct {
    ids: []u8,
    offs: []u32,
    n_kt: usize,

    fn deinit(self: *ExpandedSlimLayout, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
        allocator.free(self.offs);
    }
};

/// Port of `format_v6.expand_slim_layout_v6` using the shared codec
/// descriptor table for per-strip word counts.
fn expandSlimLayout(
    allocator: std.mem.Allocator,
    strip_cid: []const u8,
    codes_len: usize,
    n_rt: usize,
) !ExpandedSlimLayout {
    if (strip_cid.len != n_rt or n_rt == 0) return error.InvalidSlimLayout;
    const nws = try allocator.alloc(usize, n_rt);
    defer allocator.free(nws);
    var total_words: usize = 0;
    for (strip_cid, 0..) |cid, i| {
        const spec = v6.codeSpec(cid) catch return error.UnknownHi2V6CodeId;
        const nw: usize = spec.n_words;
        if (nw == 0) return error.InvalidSlimLayout;
        nws[i] = nw;
        total_words = std.math.add(usize, total_words, nw) catch return error.InvalidSlimLayout;
    }
    if (total_words == 0 or codes_len % total_words != 0) return error.InvalidSlimLayout;
    const n_kt = codes_len / total_words;
    if (n_kt == 0) return error.InvalidSlimLayout;
    const n_tiles = std.math.mul(usize, n_rt, n_kt) catch return error.InvalidSlimLayout;

    const ids = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(ids);
    const offs = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(offs);

    var base: usize = 0;
    for (0..n_rt) |rt| {
        const nw = nws[rt];
        for (0..n_kt) |kt| {
            const idx = rt * n_kt + kt;
            ids[idx] = strip_cid[rt];
            const off = base + kt * nw;
            if (off > std.math.maxInt(u32)) return error.InvalidSlimLayout;
            offs[idx] = @intCast(off);
        }
        base += nw * n_kt;
    }
    if (codes_len > std.math.maxInt(u32)) return error.InvalidSlimLayout;
    offs[n_tiles] = @intCast(codes_len);
    return .{ .ids = ids, .offs = offs, .n_kt = n_kt };
}

fn validateRotation(rows: usize, cols: usize, rot_in: u32, rot_out: u32) !void {
    var rot_in_ok = false;
    for (SUPPORTED_ROT_IN) |v| if (rot_in == v) {
        rot_in_ok = true;
    };
    if (!rot_in_ok) return error.UnsupportedHi2Rotation;
    var rot_out_ok = false;
    for (SUPPORTED_ROT_OUT) |v| if (rot_out == v) {
        rot_out_ok = true;
    };
    if (!rot_out_ok) return error.UnsupportedHi2Rotation;
    if (rows == 0 or rows % TILE_H_V6 != 0) return error.InvalidHi2V6Shape;
    if (cols == 0 or cols % TILE_W_V6 != 0 or cols % rot_in != 0) return error.UnsupportedHi2Rotation;
    if (rot_out > 1 and rows % rot_out != 0) return error.UnsupportedHi2Rotation;
}

fn validateCb3Override(cb: []const i8) !void {
    if (cb.len != 8) return error.InvalidCb3Override;
    for (cb) |v| {
        if (v < -127 or v > 127) return error.InvalidCb3Override;
    }
    for (0..8) |i| {
        if (@as(i16, cb[i]) != -@as(i16, cb[7 - i])) return error.InvalidCb3Override;
    }
}

fn cb3Array(slice: ?[]const i8) !?[8]i8 {
    const cb = slice orelse return null;
    if (cb.len != 8) return error.InvalidCb3Override;
    var arr: [8]i8 = undefined;
    @memcpy(&arr, cb[0..8]);
    return arr;
}

fn tensorNbytesV6View(
    rows: usize,
    tile_cid_count: usize,
    codes_len: usize,
    tile_off_len: usize,
    row_scale_len: usize,
    has_cb_a: bool,
    has_cb_b: bool,
    blk_scale_len: usize,
    slim: bool,
) u64 {
    var n: u64 = @as(u64, @intCast(codes_len)) * 4;
    if (slim) {
        n += rows / TILE_H_V6;
    } else {
        n += @as(u64, @intCast(tile_off_len)) * 4;
        n += @as(u64, @intCast(tile_cid_count));
    }
    n += @as(u64, @intCast(row_scale_len)) * 4;
    if (has_cb_a) n += 8;
    if (has_cb_b) n += 8;
    n += @as(u64, @intCast(blk_scale_len)) * 2;
    return n;
}

fn memberBitSum(nbytes: u64, nw: u64) f64 {
    if (nw == 0) return 0.0;
    const bpw = 8.0 * @as(f64, @floatFromInt(nbytes)) / @as(f64, @floatFromInt(nw));
    return bpw * @as(f64, @floatFromInt(nw));
}

pub fn validateV6Container(allocator: std.mem.Allocator, c: V6Container) !ContainerValidation {
    const codes = c.codes orelse return error.MissingV6Field;
    const strip_cid = c.tile_code_id orelse return error.MissingV6Field;
    const row_scale = c.row_scale orelse return error.MissingV6Field;
    const slim = c.tile_off == null;
    const stacked = c.part_off != null;

    if (row_scale.len == 0 or row_scale.len % TILE_H_V6 != 0) return error.InvalidRowScale;
    for (row_scale) |v| {
        if (!isFiniteF32(v) or v < 0.0) return error.InvalidRowScale;
    }
    const r = row_scale.len;
    const n_rt_all = r / TILE_H_V6;

    if (stacked) {
        if ((c.cb3_a == null) != (c.cb3_b == null)) return error.InvalidCb3Override;
    } else {
        if (c.cb3_a) |cb| try validateCb3Override(cb);
        if (c.cb3_b) |cb| try validateCb3Override(cb);
    }

    var expanded: ?ExpandedSlimLayout = null;
    defer if (expanded) |*e| e.deinit(allocator);
    var ids: []const u8 = strip_cid;
    var offs: []const u32 = undefined;
    var n_tiles: usize = 0;

    if (slim) {
        expanded = try expandSlimLayout(allocator, strip_cid, codes.len, n_rt_all);
        ids = expanded.?.ids;
        offs = expanded.?.offs;
        n_tiles = ids.len;
    } else {
        const to = c.tile_off.?;
        if (strip_cid.len == 0) return error.InvalidTileCodeIds;
        if (to.len != strip_cid.len + 1) return error.InvalidTileOffsets;
        if (to[0] != 0 or to[to.len - 1] != codes.len) return error.InvalidTileBounds;
        ids = strip_cid;
        offs = to;
        n_tiles = strip_cid.len;
    }
    if (n_tiles == 0 or n_tiles % n_rt_all != 0) return error.InvalidHi2V6Shape;
    const n_kt = n_tiles / n_rt_all;
    const k = n_kt * TILE_W_V6;
    try validateRotation(r, k, c.rot_in, c.rot_out);

    var present: [MAX_TILE_CODE_ID]bool = @splat(false);
    for (ids) |cid| {
        if (cid >= MAX_TILE_CODE_ID) return error.UnknownHi2V6CodeId;
        _ = v6.codeSpec(cid) catch return error.UnknownHi2V6CodeId;
        present[cid] = true;
    }

    var blk_k: u32 = 0;
    if (c.blk_scale) |bs| {
        if (c.blk_scale_cols == 0 or k % c.blk_scale_cols != 0) return error.InvalidHi2V6BlkScale;
        const inferred = k / c.blk_scale_cols;
        if (inferred == 0) return error.InvalidHi2V6BlkScale;
        v6.validateBlkScale(bs, 1, @intCast(r), @intCast(k), @intCast(c.rot_in), @intCast(inferred)) catch
            return error.InvalidHi2V6BlkScale;
        blk_k = @intCast(inferred);
    }

    const has_cb = c.cb3_a != null or c.cb3_b != null;
    var n_logical: usize = 0;
    var weight_sum: u64 = 0;
    var bit_sum: f64 = 0.0;
    if (stacked) {
        const po = c.part_off.?;
        const nparts = c.nparts orelse return error.InvalidStackParts;
        if (nparts == 0 or po.len < 2) return error.InvalidStackParts;
        if (po[0] != 0 or po[po.len - 1] != r) return error.InvalidStackBounds;
        for (1..po.len) |i| {
            if (po[i] <= po[i - 1]) return error.InvalidStackBounds;
        }
        const n_pieces = po.len - 1;
        if (n_pieces % nparts != 0) return error.InvalidStackParts;
        if (c.cb3_a) |cb| if (cb.len != n_pieces * 8) return error.InvalidCb3Override;
        if (c.cb3_b) |cb| if (cb.len != n_pieces * 8) return error.InvalidCb3Override;
        const e_count = n_pieces / nparts;

        for (0..n_pieces) |piece| {
            const r0: usize = @intCast(po[piece]);
            const r1: usize = @intCast(po[piece + 1]);
            if (r0 % TILE_H_V6 != 0 or r1 % TILE_H_V6 != 0 or r1 <= r0) {
                return error.InvalidStackBounds;
            }
            const tile0 = (r0 / TILE_H_V6) * n_kt;
            const tile1 = (r1 / TILE_H_V6) * n_kt;
            if (tile1 > n_tiles) return error.InvalidStackBounds;
            const w0: usize = offs[tile0];
            const w1: usize = offs[tile1];
            if (w1 < w0 or w1 > codes.len) return error.InvalidTileBounds;

            const rows_piece = r1 - r0;
            const tiles_piece = tile1 - tile0;
            const bs_piece_len: usize = if (c.blk_scale != null) rows_piece * c.blk_scale_cols else 0;
            const nbytes = tensorNbytesV6View(
                rows_piece,
                tiles_piece,
                w1 - w0,
                tiles_piece + 1,
                rows_piece,
                c.cb3_a != null,
                c.cb3_b != null,
                bs_piece_len,
                slim,
            );
            const nw_piece: u64 = @as(u64, @intCast(rows_piece)) * @as(u64, @intCast(k));
            n_logical += 1;
            weight_sum += nw_piece;
            bit_sum += memberBitSum(nbytes, nw_piece);

            const ei = piece / nparts;
            if (ei == 0 or (e_count <= 2 and rows_piece <= 128)) {
                const piece_offs = try allocator.alloc(u32, tiles_piece + 1);
                defer allocator.free(piece_offs);
                for (0..tiles_piece + 1) |ti| {
                    const global_off: usize = offs[tile0 + ti];
                    if (global_off < w0) return error.InvalidTileBounds;
                    piece_offs[ti] = @intCast(global_off - w0);
                }
                const piece_cb_a: ?[8]i8 = if (c.cb3_a) |cb| blk: {
                    var arr: [8]i8 = undefined;
                    @memcpy(&arr, cb[piece * 8 ..][0..8]);
                    break :blk arr;
                } else null;
                const piece_cb_b: ?[8]i8 = if (c.cb3_b) |cb| blk: {
                    var arr: [8]i8 = undefined;
                    @memcpy(&arr, cb[piece * 8 ..][0..8]);
                    break :blk arr;
                } else null;

                const q = try v6.decodeTilesV6(
                    allocator,
                    codes[w0..w1],
                    piece_offs,
                    ids[tile0..tile1],
                    @intCast(rows_piece),
                    @intCast(k),
                    piece_cb_a,
                    piece_cb_b,
                    true,
                );
                defer allocator.free(q);
                for (q) |qv| {
                    if (qv < -127) return error.InvalidStoredWeight;
                }
                const rs_piece = row_scale[r0..r1];
                const bs_piece: ?[]const u16 = if (c.blk_scale) |bs|
                    bs[r0 * c.blk_scale_cols .. r1 * c.blk_scale_cols]
                else
                    null;
                const params = v6.DequantParamsV6{
                    .rot_in = @intCast(c.rot_in),
                    .rot_out = @intCast(c.rot_out),
                    .outer_svh = c.outer_svh,
                    .col_seed = c.col_seed,
                    .row_seed = c.row_seed,
                    .col_off = c.col_off,
                    .row_off = c.row_off,
                    .cb3_a = piece_cb_a,
                    .cb3_b = piece_cb_b,
                    .blk_scale = bs_piece,
                    .blk_k = blk_k,
                };
                const deq = try v6.dequantizeLinearV6F64(
                    allocator,
                    codes[w0..w1],
                    piece_offs,
                    ids[tile0..tile1],
                    rs_piece,
                    @intCast(rows_piece),
                    @intCast(k),
                    params,
                );
                defer allocator.free(deq);
                for (deq) |v| {
                    if (!isFiniteF64(v)) return error.NonFiniteDequant;
                }
            }
        }
    } else {
        if (c.nparts != null) return error.InvalidStackParts;
        const cb_a_single = try cb3Array(c.cb3_a);
        const cb_b_single = try cb3Array(c.cb3_b);
        const nw: u64 = @as(u64, @intCast(r)) * @as(u64, @intCast(k));
        const q = try v6.decodeTilesV6(
            allocator,
            codes,
            offs,
            ids,
            @intCast(r),
            @intCast(k),
            cb_a_single,
            cb_b_single,
            true,
        );
        defer allocator.free(q);
        for (q) |qv| {
            if (qv < -127) return error.InvalidStoredWeight;
        }
        const params = v6.DequantParamsV6{
            .rot_in = @intCast(c.rot_in),
            .rot_out = @intCast(c.rot_out),
            .outer_svh = c.outer_svh,
            .col_seed = c.col_seed,
            .row_seed = c.row_seed,
            .col_off = c.col_off,
            .row_off = c.row_off,
            .cb3_a = cb_a_single,
            .cb3_b = cb_b_single,
            .blk_scale = c.blk_scale,
            .blk_k = blk_k,
        };
        const deq = try v6.dequantizeLinearV6F64(
            allocator,
            codes,
            offs,
            ids,
            row_scale,
            @intCast(r),
            @intCast(k),
            params,
        );
        defer allocator.free(deq);
        for (deq) |v| {
            if (!isFiniteF64(v)) return error.NonFiniteDequant;
        }
        n_logical = 1;
        weight_sum = nw;
        // Non-stacked validation expands slim containers before from_tensors_v6,
        // so reference tensor_bpw_v6 counts the expanded (non-slim) fields.
        const blk_len: usize = if (c.blk_scale) |bs| bs.len else 0;
        const nbytes = tensorNbytesV6View(
            r,
            n_tiles,
            codes.len,
            n_tiles + 1,
            r,
            c.cb3_a != null,
            c.cb3_b != null,
            blk_len,
            false,
        );
        bit_sum = memberBitSum(nbytes, nw);
    }

    var used_count: usize = 0;
    for (present) |p| if (p) {
        used_count += 1;
    };
    const used_codes = try allocator.alloc([]const u8, used_count);
    errdefer allocator.free(used_codes);
    var ui: usize = 0;
    for (present, 0..) |p, cid| {
        if (!p) continue;
        used_codes[ui] = (v6.codeSpec(@intCast(cid)) catch return error.UnknownHi2V6CodeId).name;
        ui += 1;
    }
    std.mem.sort([]const u8, used_codes, {}, lessString);

    return .{
        .n_logical = n_logical,
        .weights = weight_sum,
        .bit_sum = bit_sum,
        .has_cb = has_cb,
        .is_stacked = stacked,
        .used_codes = used_codes,
    };
}

/// Exact FP64 dequantization of a single v6 container view via shared
/// `hi2_v6.dequantizeLinearV6F64` (slim layout expanded with shared codec
/// descriptors first).
pub fn dequantizeContainer(allocator: std.mem.Allocator, c: V6Container) ![]f64 {
    if (c.part_off != null) return error.InvalidV6Container; // stacked pieces are dequantized per part
    const codes = c.codes orelse return error.MissingV6Field;
    const strip_cid = c.tile_code_id orelse return error.MissingV6Field;
    const row_scale = c.row_scale orelse return error.MissingV6Field;
    if (row_scale.len == 0 or row_scale.len % TILE_H_V6 != 0) return error.InvalidRowScale;
    const r = row_scale.len;
    const n_rt = r / TILE_H_V6;
    const slim = c.tile_off == null;

    var expanded: ?ExpandedSlimLayout = null;
    defer if (expanded) |*e| e.deinit(allocator);
    var ids: []const u8 = strip_cid;
    var offs: []const u32 = undefined;
    if (slim) {
        expanded = try expandSlimLayout(allocator, strip_cid, codes.len, n_rt);
        ids = expanded.?.ids;
        offs = expanded.?.offs;
    } else {
        const to = c.tile_off.?;
        if (to.len != strip_cid.len + 1) return error.InvalidTileOffsets;
        ids = strip_cid;
        offs = to;
    }
    if (ids.len == 0 or ids.len % n_rt != 0) return error.InvalidHi2V6Shape;
    const k = (ids.len / n_rt) * TILE_W_V6;
    try validateRotation(r, k, c.rot_in, c.rot_out);

    var blk_k: u32 = 0;
    if (c.blk_scale) |bs| {
        if (c.blk_scale_cols == 0 or k % c.blk_scale_cols != 0) return error.InvalidHi2V6BlkScale;
        blk_k = @intCast(k / c.blk_scale_cols);
        _ = bs;
    }
    const params = v6.DequantParamsV6{
        .rot_in = @intCast(c.rot_in),
        .rot_out = @intCast(c.rot_out),
        .outer_svh = c.outer_svh,
        .col_seed = c.col_seed,
        .row_seed = c.row_seed,
        .col_off = c.col_off,
        .row_off = c.row_off,
        .cb3_a = try cb3Array(c.cb3_a),
        .cb3_b = try cb3Array(c.cb3_b),
        .blk_scale = c.blk_scale,
        .blk_k = blk_k,
    };
    return v6.dequantizeLinearV6F64(
        allocator,
        codes,
        offs,
        ids,
        row_scale,
        @intCast(r),
        @intCast(k),
        params,
    );
}

pub const StructuralValidationInput = struct {
    containers: []const ContainerValidation = &.{},
    row_table_count: usize = 0,
    non_quantized_tensors: usize = 0,
    shards: usize = 0,
    report_checked: bool = false,
    sha256_manifest: ?ManifestVerification = null,
    requires: ?[]const []const u8 = null,
    expected_tensors: ?[]const []const u8 = null,
    quantized_logical_tensors: ?[]const []const u8 = null,
    dense_names: []const []const u8 = &.{},
};

pub const StructuralReport = struct {
    mode: []const u8 = "full_structural",
    status: []const u8 = "ok",
    ok: bool = true,
    format_version: []const u8,
    tensors: usize,
    row_tables: usize,
    stacks: usize,
    codes_used: []const []const u8,
    avg_bpw: f64,
    has_cb3_overrides: bool,
    non_quantized_tensors: usize,
    shards: usize,
    report_checked: bool,
    sha256_manifest: ?ManifestVerification,
    native_runtime: []const u8 = "not_run",
};

pub const OwnedStructuralReport = struct {
    arena: std.heap.ArenaAllocator,
    report: StructuralReport,

    pub fn deinit(self: *OwnedStructuralReport) void {
        self.arena.deinit();
    }
};

pub fn buildStructuralReport(
    allocator: std.mem.Allocator,
    format_version: []const u8,
    input: StructuralValidationInput,
) !OwnedStructuralReport {
    if (input.containers.len == 0 and input.row_table_count == 0) return error.NoQuantizedTensors;

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var present: [MAX_TILE_CODE_ID]bool = @splat(false);
    var n_logical: usize = 0;
    var stack_count: usize = 0;
    var weight_sum: u64 = 0;
    var bit_sum: f64 = 0.0;
    var has_cb = false;
    for (input.containers) |cv| {
        n_logical += cv.n_logical;
        weight_sum += cv.weights;
        bit_sum += cv.bit_sum;
        if (cv.has_cb) has_cb = true;
        if (cv.is_stacked) stack_count += 1;
        for (cv.used_codes) |name| {
            const spec = v6p.codecByName(name) catch return error.UnknownHi2V6CodecName;
            present[spec.code_id] = true;
        }
    }

    var used_list: std.ArrayList([]const u8) = .empty;
    for (present, 0..) |p, cid| {
        if (!p) continue;
        const spec = v6.codeSpec(@intCast(cid)) catch return error.UnknownHi2V6CodeId;
        try used_list.append(a, spec.name);
    }
    std.mem.sort([]const u8, used_list.items, {}, lessString);

    if (input.requires) |req| {
        for (used_list.items) |code| {
            var found = false;
            for (req) |rname| {
                if (eql(code, rname)) {
                    found = true;
                    break;
                }
            }
            if (!found) return error.MissingRequiredCode;
        }
    }

    if (input.quantized_logical_tensors) |logical| {
        for (logical) |qname| {
            for (input.dense_names) |dname| {
                if (eql(qname, dname)) return error.DuplicateLogicalTensor;
            }
        }
    }
    if (input.expected_tensors) |expected| {
        const logical = input.quantized_logical_tensors orelse return error.MissingLogicalTensorList;
        var exp_seen = std.StringHashMap(void).init(a);
        for (expected) |name| try exp_seen.put(name, {});
        for (logical) |name| {
            if (!exp_seen.contains(name)) return error.ExpectedTensorMismatch;
            _ = exp_seen.remove(name);
        }
        if (exp_seen.count() != 0) return error.ExpectedTensorMismatch;
    }

    const avg_bpw = roundTo6(bit_sum / @as(f64, @floatFromInt(@max(weight_sum, 1))));
    const report = StructuralReport{
        .format_version = try a.dupe(u8, format_version),
        .tensors = n_logical,
        .row_tables = input.row_table_count,
        .stacks = stack_count,
        .codes_used = try used_list.toOwnedSlice(a),
        .avg_bpw = avg_bpw,
        .has_cb3_overrides = has_cb,
        .non_quantized_tensors = input.non_quantized_tensors,
        .shards = input.shards,
        .report_checked = input.report_checked,
        .sha256_manifest = input.sha256_manifest,
    };
    return .{ .arena = arena, .report = report };
}

// ---------------------------------------------------------------------------
// Export quantization config parsing (`export_v6.validate_v6_checkpoint`)
// ---------------------------------------------------------------------------

pub const LayerOverride = struct {
    base: []const u8,
    rot_in: u32,
    rot_out: u32,
};

pub const V6ConfigSummary = struct {
    format_version: []const u8,
    rot_in: u32 = 128,
    rot_out: u32 = 1,
    outer_svh: bool = true,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW,
    col_off: u32 = 0,
    row_off: u32 = 0,
    layout: []const u8 = "per-expert",
    requires: ?[]const []const u8 = null,
    layer_overrides: []const LayerOverride = &.{},
};

pub const OwnedV6ConfigSummary = struct {
    arena: std.heap.ArenaAllocator,
    config: V6ConfigSummary,

    pub fn deinit(self: *OwnedV6ConfigSummary) void {
        self.arena.deinit();
    }
};

fn jsonU32Field(obj: std.json.ObjectMap, key: []const u8, default: u32) !u32 {
    const v = obj.get(key) orelse return default;
    const i = jsonAsInt(v) orelse return error.InvalidQuantizationConfig;
    if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidQuantizationConfig;
    return @intCast(i);
}

pub fn parseV6Config(allocator: std.mem.Allocator, config_json: []const u8) !OwnedV6ConfigSummary {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, config_json, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidQuantizationConfig;
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidQuantizationConfig,
    };
    const qcfg_val = root.get("quantization_config") orelse return error.MissingQuantizationConfig;
    const qcfg = switch (qcfg_val) {
        .object => |o| o,
        else => return error.InvalidQuantizationConfig,
    };
    const quant_method = jsonObjectString(qcfg, "quant_method") orelse return error.InvalidQuantMethod;
    if (!eql(quant_method, QUANT_METHOD_V6)) return error.InvalidQuantMethod;

    const ver = jsonObjectString(qcfg, "format_version") orelse return error.UnsupportedHi2V6Version;
    if (!eql(ver, "6.0") and !eql(ver, "6.1") and !eql(ver, "6.2") and !eql(ver, "6.3")) {
        return error.UnsupportedHi2V6Version;
    }
    const rot_in = try jsonU32Field(qcfg, "rot_in", 128);
    const rot_out = try jsonU32Field(qcfg, "rot_out", 1);
    var rot_in_ok = false;
    for (SUPPORTED_ROT_IN) |v| if (rot_in == v) {
        rot_in_ok = true;
    };
    var rot_out_ok = false;
    for (SUPPORTED_ROT_OUT) |v| if (rot_out == v) {
        rot_out_ok = true;
    };
    if (!rot_in_ok or !rot_out_ok) return error.InvalidRotParams;

    const outer_svh = if (qcfg.get("outer_svh")) |v| jsonPythonTruthy(v) else true;
    const col_seed = try jsonU32Field(qcfg, "col_seed", SEED_COL);
    const row_seed = try jsonU32Field(qcfg, "row_seed", SEED_ROW);
    const col_off = try jsonU32Field(qcfg, "col_off", 0);
    const row_off = try jsonU32Field(qcfg, "row_off", 0);
    const layout = jsonObjectString(qcfg, "moe_layout") orelse "per-expert";

    var requires_out: ?[]const []const u8 = null;
    if (qcfg.get("requires")) |req_val| {
        switch (req_val) {
            .array => |arr| {
                const out = try a.alloc([]const u8, arr.items.len);
                for (arr.items, 0..) |item, i| {
                    out[i] = switch (item) {
                        .string => |s| try a.dupe(u8, s),
                        else => return error.InvalidQuantizationConfig,
                    };
                }
                requires_out = out;
            },
            else => {}, // Python checks isinstance(req_list, list)
        }
    }

    var overrides: std.ArrayList(LayerOverride) = .empty;
    if (qcfg.get("layer_overrides")) |ov_val| {
        switch (ov_val) {
            .object => |ov_obj| {
                var it = ov_obj.iterator();
                while (it.next()) |entry| {
                    const base = try a.dupe(u8, entry.key_ptr.*);
                    var ri = rot_in;
                    var ro = rot_out;
                    switch (entry.value_ptr.*) {
                        .object => |ov| {
                            if (ov.get("rot_in")) |v| {
                                const i = jsonAsInt(v) orelse return error.InvalidRotParams;
                                if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidRotParams;
                                ri = @intCast(i);
                            }
                            if (ov.get("rot_out")) |v| {
                                const i = jsonAsInt(v) orelse return error.InvalidRotParams;
                                if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidRotParams;
                                ro = @intCast(i);
                            }
                        },
                        else => return error.InvalidQuantizationConfig,
                    }
                    try overrides.append(a, .{ .base = base, .rot_in = ri, .rot_out = ro });
                }
            },
            else => return error.InvalidQuantizationConfig,
        }
    }

    const config = V6ConfigSummary{
        .format_version = try a.dupe(u8, ver),
        .rot_in = rot_in,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .col_off = col_off,
        .row_off = row_off,
        .layout = try a.dupe(u8, layout),
        .requires = requires_out,
        .layer_overrides = try overrides.toOwnedSlice(a),
    };
    return .{ .arena = arena, .config = config };
}

// ---------------------------------------------------------------------------
// Export quantization config and report (`hi2/export_v6.py`)
// ---------------------------------------------------------------------------

pub const CodeWeightCount = struct {
    code: []const u8,
    weights: u64,
};

pub const RowTableReport = struct {
    key: []const u8,
    mode: []const u8,
    shape: [2]usize,
    bytes: u64,
};

pub const QadSummary = struct {
    ran: bool = false,
    steps: u32 = 0,
    lr_scale: ?f64 = null,
    first_kl: ?f64 = null,
    last_kl: ?f64 = null,
};

pub const QuantizationConfig = struct {
    quant_method: []const u8 = QUANT_METHOD_V6,
    format_version: []const u8,
    codebook: []const u8 = CODEBOOK_V6,
    profile: []const u8,
    transform: []const u8 = "fwht_1d",
    activation_quant: []const u8 = "pertok_sym_int8",
    outer_svh: bool,
    rot_in: u32,
    rot_out: u32 = 1,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW,
    tile: [2]usize = .{ TILE_H_V6, TILE_W_V6 },
    requires: []const []const u8 = &.{},
    target_bpw: f64,
    rounding: []const u8 = "nearest",
    qad: bool = false,
    blk_k: ?u32 = null,
    tile_alloc: ?[]const u8 = "error_v1",
    bpw_map: ?[]const u8 = null,
    layer_overrides: []const LayerOverride = &.{},
    row_table_quant: ?[]const u8 = null,
    qheal_manifest: ?[]const u8 = null,
};

pub const FracEntry = struct {
    code: []const u8,
    fraction: f64,
};

pub const NumericalReport = struct {
    mode: []const u8 = "sampled_numerical",
    status: []const u8 = "ok",
    checked: usize,
    expected: usize,
    worst_unweighted_energy_loss: f64,
    sha256_manifest: ?ManifestVerification = null,
    native_runtime: []const u8 = "not_run",
};

pub const ExportVerification = struct {
    structural: StructuralReport,
    numerical: NumericalReport,
};

pub const ExportReport = struct {
    source: []const u8,
    destination: []const u8,
    format_version: []const u8,
    quantization_config: QuantizationConfig,
    quantized_layers: usize,
    row_tables: []const RowTableReport,
    non_quantized_tensors: usize,
    total_linear_weights: u64,
    calib_tokens: u64,
    allow_short_calib: bool,
    modeled_bpw: f64,
    actual_quant_bytes: u64,
    actual_quant_bpw: f64,
    frac_by_code: []const FracEntry,
    qad_summary: QadSummary,
    src_safetensors_bytes: u64,
    dst_safetensors_bytes: u64,
    sha256_manifest: []const u8,
    export_sec: f64,
    verification: ?ExportVerification = null,
};

pub const ExportReportInput = struct {
    source: []const u8,
    destination: []const u8,
    format_version: []const u8 = FORMAT_VERSION_V62,
    profile: []const u8 = "fast",
    outer_svh: bool = true,
    rot_in: u32 = 128,
    target_bpw: f64 = 3.0,
    calibrated: bool = false,
    blk_k: ?u32 = null,
    bpw_map: ?[]const u8 = null,
    layer_overrides: []const LayerOverride = &.{},
    row_table_quant: ?[]const u8 = null,
    qheal_manifest: ?[]const u8 = null,
    row_tables: []const RowTableReport = &.{},
    quantized_layers: usize = 0,
    non_quantized_tensors: usize = 0,
    total_linear_weights: u64 = 0,
    calib_tokens: u64 = 0,
    allow_short_calib: bool = false,
    modeled_sum: f64 = 0.0,
    total_quant_bytes: u64 = 0,
    code_weight_counts: []const CodeWeightCount = &.{},
    qad_summary: QadSummary = .{},
    src_safetensors_bytes: u64 = 0,
    dst_safetensors_bytes: u64 = 0,
    sha256_manifest: []const u8 = MANIFEST_FILENAME,
    export_sec: f64 = 0.0,
    verification: ?ExportVerification = null,
};

pub const OwnedExportReport = struct {
    arena: std.heap.ArenaAllocator,
    report: ExportReport,

    pub fn deinit(self: *OwnedExportReport) void {
        self.arena.deinit();
    }
};

fn lessCodeWeight(_: void, a: CodeWeightCount, b: CodeWeightCount) bool {
    return std.mem.order(u8, a.code, b.code) == .lt;
}

fn normalizeWritableFormatVersion(version: []const u8) ![]const u8 {
    const profile = v6p.requireWritableText(version) catch |err| switch (err) {
        error.LegacyReadOnly => return error.LegacyReadOnly,
        else => return error.UnsupportedHi2V6Version,
    };
    return profile.canonicalVersion();
}

fn validateSupportedRot(rot_in: u32, rot_out: u32) !void {
    var ri_ok = false;
    for (SUPPORTED_ROT_IN) |v| if (rot_in == v) {
        ri_ok = true;
    };
    var ro_ok = false;
    for (SUPPORTED_ROT_OUT) |v| if (rot_out == v) {
        ro_ok = true;
    };
    if (!ri_ok or !ro_ok) return error.InvalidRotParams;
}

fn copyStructuralReport(a: std.mem.Allocator, s: StructuralReport) !StructuralReport {
    const codes = try a.alloc([]const u8, s.codes_used.len);
    for (s.codes_used, 0..) |code, i| codes[i] = try a.dupe(u8, code);
    return .{
        .mode = try a.dupe(u8, s.mode),
        .status = try a.dupe(u8, s.status),
        .ok = s.ok,
        .format_version = try a.dupe(u8, s.format_version),
        .tensors = s.tensors,
        .row_tables = s.row_tables,
        .stacks = s.stacks,
        .codes_used = codes,
        .avg_bpw = s.avg_bpw,
        .has_cb3_overrides = s.has_cb3_overrides,
        .non_quantized_tensors = s.non_quantized_tensors,
        .shards = s.shards,
        .report_checked = s.report_checked,
        .sha256_manifest = s.sha256_manifest,
        .native_runtime = try a.dupe(u8, s.native_runtime),
    };
}

fn copyNumericalReport(a: std.mem.Allocator, n: NumericalReport) !NumericalReport {
    return .{
        .mode = try a.dupe(u8, n.mode),
        .status = try a.dupe(u8, n.status),
        .checked = n.checked,
        .expected = n.expected,
        .worst_unweighted_energy_loss = n.worst_unweighted_energy_loss,
        .sha256_manifest = n.sha256_manifest,
        .native_runtime = try a.dupe(u8, n.native_runtime),
    };
}

pub fn buildExportReport(allocator: std.mem.Allocator, input: ExportReportInput) !OwnedExportReport {
    const fmt_ver = try normalizeWritableFormatVersion(input.format_version);
    if (!eql(input.profile, "fast") and !eql(input.profile, "quality")) {
        return error.InvalidProfile;
    }
    try validateSupportedRot(input.rot_in, 1);
    if (!isFiniteF64(input.target_bpw) or input.target_bpw <= 0.0) return error.InvalidTargetBpw;
    if (!isFiniteF64(input.modeled_sum)) return error.NonFiniteMetric;
    if (!isFiniteF64(input.export_sec)) return error.NonFiniteMetric;
    if (input.row_table_quant) |mode| {
        if (!eql(mode, "none") and !eql(mode, "int8row") and !eql(mode, "packedrow")) {
            return error.InvalidRowTableQuant;
        }
    }
    if (input.row_tables.len != 0) {
        const mode = input.row_table_quant orelse return error.InvalidRowTableQuant;
        if (eql(mode, "none")) return error.InvalidRowTableQuant;
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    var code_counts: std.ArrayList(CodeWeightCount) = .empty;
    for (input.code_weight_counts) |cw| {
        var merged = false;
        for (code_counts.items) |*existing| {
            if (eql(existing.code, cw.code)) {
                existing.weights += cw.weights;
                merged = true;
                break;
            }
        }
        if (!merged) {
            try code_counts.append(a, .{
                .code = try a.dupe(u8, cw.code),
                .weights = cw.weights,
            });
        }
    }
    std.mem.sort(CodeWeightCount, code_counts.items, {}, lessCodeWeight);
    const requires = try a.alloc([]const u8, code_counts.items.len);
    for (code_counts.items, 0..) |cw, i| requires[i] = cw.code;

    const overrides = try a.alloc(LayerOverride, input.layer_overrides.len);
    for (input.layer_overrides, 0..) |ov, i| {
        overrides[i] = .{
            .base = try a.dupe(u8, ov.base),
            .rot_in = ov.rot_in,
            .rot_out = ov.rot_out,
        };
    }

    const row_tables = try a.alloc(RowTableReport, input.row_tables.len);
    for (input.row_tables, 0..) |rt, i| {
        row_tables[i] = .{
            .key = try a.dupe(u8, rt.key),
            .mode = try a.dupe(u8, rt.mode),
            .shape = rt.shape,
            .bytes = rt.bytes,
        };
    }

    const row_table_quant: ?[]const u8 = if (row_tables.len != 0) try a.dupe(u8, input.row_table_quant.?) else null;
    // v6.2 default: low-bit codecs beat block scales, so blk_scale is dropped
    // unless requested or the target is at/above 3.0 bpw.
    const eff_blk_k: u32 = if (input.blk_k) |bk| bk else if (input.target_bpw < 3.0) 0 else input.rot_in;
    const qcfg = QuantizationConfig{
        .format_version = try a.dupe(u8, fmt_ver),
        .profile = try a.dupe(u8, input.profile),
        .outer_svh = input.outer_svh,
        .rot_in = input.rot_in,
        .rot_out = 1,
        .col_seed = SEED_COL,
        .row_seed = SEED_ROW,
        .requires = requires,
        .target_bpw = input.target_bpw,
        .rounding = if (input.calibrated) "ldlq" else "nearest",
        .qad = input.qad_summary.ran,
        .blk_k = eff_blk_k,
        .tile_alloc = "error_v1",
        .bpw_map = if (input.bpw_map) |m| (if (m.len != 0) try a.dupe(u8, m) else null) else null,
        .layer_overrides = overrides,
        .row_table_quant = row_table_quant,
        .qheal_manifest = if (input.qheal_manifest) |p| try a.dupe(u8, p) else null,
    };

    const denom: f64 = @floatFromInt(@max(input.total_linear_weights, 1));
    const frac = try a.alloc(FracEntry, code_counts.items.len);
    for (code_counts.items, 0..) |cw, i| {
        frac[i] = .{
            .code = cw.code,
            .fraction = @as(f64, @floatFromInt(cw.weights)) / denom,
        };
    }

    var verification: ?ExportVerification = null;
    if (input.verification) |v| {
        verification = .{
            .structural = try copyStructuralReport(a, v.structural),
            .numerical = try copyNumericalReport(a, v.numerical),
        };
    }

    const report = ExportReport{
        .source = try a.dupe(u8, input.source),
        .destination = try a.dupe(u8, input.destination),
        .format_version = try a.dupe(u8, fmt_ver),
        .quantization_config = qcfg,
        .quantized_layers = input.quantized_layers,
        .row_tables = row_tables,
        .non_quantized_tensors = input.non_quantized_tensors,
        .total_linear_weights = input.total_linear_weights,
        .calib_tokens = input.calib_tokens,
        .allow_short_calib = input.allow_short_calib,
        .modeled_bpw = input.modeled_sum / denom,
        .actual_quant_bytes = input.total_quant_bytes,
        .actual_quant_bpw = @as(f64, @floatFromInt(input.total_quant_bytes)) * 8.0 / denom,
        .frac_by_code = frac,
        .qad_summary = input.qad_summary,
        .src_safetensors_bytes = input.src_safetensors_bytes,
        .dst_safetensors_bytes = input.dst_safetensors_bytes,
        .sha256_manifest = try a.dupe(u8, input.sha256_manifest),
        .export_sec = roundToDecimal(input.export_sec, 100.0),
        .verification = verification,
    };
    return .{ .arena = arena, .report = report };
}

fn writeQuantizationConfigFields(jw: *std.json.Stringify, q: QuantizationConfig) !void {
    try jw.objectField("quant_method");
    try jw.write(q.quant_method);
    try jw.objectField("format_version");
    try jw.write(q.format_version);
    try jw.objectField("codebook");
    try jw.write(q.codebook);
    try jw.objectField("profile");
    try jw.write(q.profile);
    try jw.objectField("transform");
    try jw.write(q.transform);
    try jw.objectField("activation_quant");
    try jw.write(q.activation_quant);
    try jw.objectField("outer_svh");
    try jw.write(q.outer_svh);
    try jw.objectField("rot_in");
    try jw.write(q.rot_in);
    try jw.objectField("rot_out");
    try jw.write(q.rot_out);
    try jw.objectField("col_seed");
    try jw.write(q.col_seed);
    try jw.objectField("row_seed");
    try jw.write(q.row_seed);
    try jw.objectField("tile");
    try jw.beginArray();
    try jw.write(q.tile[0]);
    try jw.write(q.tile[1]);
    try jw.endArray();
    try jw.objectField("requires");
    try jw.beginArray();
    for (q.requires) |code| try jw.write(code);
    try jw.endArray();
    try jw.objectField("target_bpw");
    try jw.write(q.target_bpw);
    try jw.objectField("rounding");
    try jw.write(q.rounding);
    try jw.objectField("qad");
    try jw.write(q.qad);
    if (q.blk_k) |v| {
        try jw.objectField("blk_k");
        try jw.write(v);
    }
    if (q.tile_alloc) |v| {
        try jw.objectField("tile_alloc");
        try jw.write(v);
    }
    if (q.bpw_map) |v| {
        try jw.objectField("bpw_map");
        try jw.write(v);
    }
    if (q.layer_overrides.len != 0) {
        try jw.objectField("layer_overrides");
        try jw.beginObject();
        for (q.layer_overrides) |ov| {
            try jw.objectField(ov.base);
            try jw.beginObject();
            try jw.objectField("rot_in");
            try jw.write(ov.rot_in);
            try jw.objectField("rot_out");
            try jw.write(ov.rot_out);
            try jw.endObject();
        }
        try jw.endObject();
    }
    if (q.row_table_quant) |v| {
        try jw.objectField("row_table_quant");
        try jw.write(v);
    }
    if (q.qheal_manifest) |v| {
        try jw.objectField("qheal_manifest");
        try jw.write(v);
    }
}

pub fn quantizationConfigToJson(allocator: std.mem.Allocator, q: QuantizationConfig) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var jw: std.json.Stringify = .{
        .writer = &out.writer,
        .options = prettyJsonOptions(),
    };
    try jw.beginObject();
    try writeQuantizationConfigFields(&jw, q);
    try jw.endObject();
    return out.toOwnedSlice();
}

fn writeManifestVerificationField(jw: *std.json.Stringify, verification: ?ManifestVerification) !void {
    if (verification) |v| {
        try jw.beginObject();
        try jw.objectField("manifest_ok");
        try jw.write(v.manifest_ok);
        try jw.objectField("checked_tensors");
        try jw.write(v.checked_tensors);
        try jw.objectField("checked_files");
        try jw.write(v.checked_files);
        try jw.endObject();
    } else {
        try jw.write(null);
    }
}

fn writeStructuralReportFields(jw: *std.json.Stringify, s: StructuralReport) !void {
    try jw.objectField("mode");
    try jw.write(s.mode);
    try jw.objectField("status");
    try jw.write(s.status);
    try jw.objectField("ok");
    try jw.write(s.ok);
    try jw.objectField("format_version");
    try jw.write(s.format_version);
    try jw.objectField("tensors");
    try jw.write(s.tensors);
    try jw.objectField("row_tables");
    try jw.write(s.row_tables);
    try jw.objectField("stacks");
    try jw.write(s.stacks);
    try jw.objectField("codes_used");
    try jw.beginArray();
    for (s.codes_used) |code| try jw.write(code);
    try jw.endArray();
    try jw.objectField("avg_bpw");
    try jw.write(s.avg_bpw);
    try jw.objectField("has_cb3_overrides");
    try jw.write(s.has_cb3_overrides);
    try jw.objectField("non_quantized_tensors");
    try jw.write(s.non_quantized_tensors);
    try jw.objectField("shards");
    try jw.write(s.shards);
    try jw.objectField("report_checked");
    try jw.write(s.report_checked);
    try jw.objectField("sha256_manifest");
    try writeManifestVerificationField(jw, s.sha256_manifest);
    try jw.objectField("native_runtime");
    try jw.write(s.native_runtime);
}

fn writeNumericalReportFields(jw: *std.json.Stringify, n: NumericalReport) !void {
    try jw.objectField("mode");
    try jw.write(n.mode);
    try jw.objectField("status");
    try jw.write(n.status);
    try jw.objectField("checked");
    try jw.write(n.checked);
    try jw.objectField("expected");
    try jw.write(n.expected);
    try jw.objectField("worst_unweighted_energy_loss");
    try jw.write(n.worst_unweighted_energy_loss);
    try jw.objectField("sha256_manifest");
    try writeManifestVerificationField(jw, n.sha256_manifest);
    try jw.objectField("native_runtime");
    try jw.write(n.native_runtime);
}

fn writeExportReportFields(jw: *std.json.Stringify, report: ExportReport) !void {
    try jw.objectField("source");
    try jw.write(report.source);
    try jw.objectField("destination");
    try jw.write(report.destination);
    try jw.objectField("format_version");
    try jw.write(report.format_version);
    try jw.objectField("quantization_config");
    try jw.beginObject();
    try writeQuantizationConfigFields(jw, report.quantization_config);
    try jw.endObject();
    try jw.objectField("quantized_layers");
    try jw.write(report.quantized_layers);
    try jw.objectField("row_tables");
    try jw.beginArray();
    for (report.row_tables) |rt| {
        try jw.beginObject();
        try jw.objectField("key");
        try jw.write(rt.key);
        try jw.objectField("mode");
        try jw.write(rt.mode);
        try jw.objectField("shape");
        try jw.beginArray();
        try jw.write(rt.shape[0]);
        try jw.write(rt.shape[1]);
        try jw.endArray();
        try jw.objectField("bytes");
        try jw.write(rt.bytes);
        try jw.endObject();
    }
    try jw.endArray();
    try jw.objectField("non_quantized_tensors");
    try jw.write(report.non_quantized_tensors);
    try jw.objectField("total_linear_weights");
    try jw.write(report.total_linear_weights);
    try jw.objectField("calib_tokens");
    try jw.write(report.calib_tokens);
    try jw.objectField("allow_short_calib");
    try jw.write(report.allow_short_calib);
    try jw.objectField("modeled_bpw");
    try jw.write(report.modeled_bpw);
    try jw.objectField("actual_quant_bytes");
    try jw.write(report.actual_quant_bytes);
    try jw.objectField("actual_quant_bpw");
    try jw.write(report.actual_quant_bpw);
    try jw.objectField("frac_by_code");
    try jw.beginObject();
    for (report.frac_by_code) |entry| {
        try jw.objectField(entry.code);
        try jw.write(entry.fraction);
    }
    try jw.endObject();
    try jw.objectField("qad_summary");
    try jw.beginObject();
    try jw.objectField("ran");
    try jw.write(report.qad_summary.ran);
    try jw.objectField("steps");
    try jw.write(report.qad_summary.steps);
    if (report.qad_summary.lr_scale) |v| {
        try jw.objectField("lr_scale");
        try jw.write(v);
    }
    if (report.qad_summary.first_kl) |v| {
        try jw.objectField("first_kl");
        try jw.write(v);
    }
    if (report.qad_summary.last_kl) |v| {
        try jw.objectField("last_kl");
        try jw.write(v);
    }
    try jw.endObject();
    try jw.objectField("src_safetensors_bytes");
    try jw.write(report.src_safetensors_bytes);
    try jw.objectField("dst_safetensors_bytes");
    try jw.write(report.dst_safetensors_bytes);
    try jw.objectField("sha256_manifest");
    try jw.write(report.sha256_manifest);
    try jw.objectField("export_sec");
    try jw.write(report.export_sec);
    if (report.verification) |v| {
        try jw.objectField("verification");
        try jw.beginObject();
        try jw.objectField("structural");
        try jw.beginObject();
        try writeStructuralReportFields(jw, v.structural);
        try jw.endObject();
        try jw.objectField("numerical");
        try jw.beginObject();
        try writeNumericalReportFields(jw, v.numerical);
        try jw.endObject();
        try jw.endObject();
    }
}

pub fn exportReportToJson(allocator: std.mem.Allocator, report: ExportReport) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var jw: std.json.Stringify = .{
        .writer = &out.writer,
        .options = prettyJsonOptions(),
    };
    try jw.beginObject();
    try writeExportReportFields(&jw, report);
    try jw.endObject();
    return out.toOwnedSlice();
}

/// Merge `qcfg` (a JSON object) into the source model `config.json` contents
/// under `quantization_config`, replacing any previous key, and pretty-print
/// with a trailing newline like `json.dumps(cfg, indent=2) + "\n"`.
pub fn applyQuantizationConfigToModelConfig(
    allocator: std.mem.Allocator,
    base_config_json: []const u8,
    qcfg_json: []const u8,
) ![]u8 {
    var base_parsed = std.json.parseFromSlice(std.json.Value, allocator, base_config_json, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidModelConfig;
    defer base_parsed.deinit();
    var q_parsed = std.json.parseFromSlice(std.json.Value, allocator, qcfg_json, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidQuantizationConfig;
    defer q_parsed.deinit();

    switch (base_parsed.value) {
        .object => |*obj| try obj.put(base_parsed.arena.allocator(), "quantization_config", q_parsed.value),
        else => return error.InvalidModelConfig,
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var jw: std.json.Stringify = .{
        .writer = &out.writer,
        .options = prettyJsonOptions(),
    };
    try jw.write(base_parsed.value);
    const json = try out.toOwnedSlice();
    defer allocator.free(json);
    return std.fmt.allocPrint(allocator, "{s}\n", .{json});
}

pub fn writeExportMetadata(
    allocator: std.mem.Allocator,
    io: std.Io,
    dst_dir: []const u8,
    base_config_json: []const u8,
    input: ExportReportInput,
    manifest: ?Sha256Manifest,
) !OwnedExportReport {
    var owned = try buildExportReport(allocator, input);
    errdefer owned.deinit();

    const qcfg_json = try quantizationConfigToJson(allocator, owned.report.quantization_config);
    defer allocator.free(qcfg_json);
    const merged_config = try applyQuantizationConfigToModelConfig(allocator, base_config_json, qcfg_json);
    defer allocator.free(merged_config);
    const report_json = try exportReportToJson(allocator, owned.report);
    defer allocator.free(report_json);
    const report_with_newline = try std.fmt.allocPrint(allocator, "{s}\n", .{report_json});
    defer allocator.free(report_with_newline);

    const config_path = try std.fs.path.join(allocator, &.{ dst_dir, "config.json" });
    defer allocator.free(config_path);
    try atomicWriteFile(io, config_path, merged_config);

    const report_path = try std.fs.path.join(allocator, &.{ dst_dir, REPORT_FILENAME });
    defer allocator.free(report_path);
    try atomicWriteFile(io, report_path, report_with_newline);

    if (manifest) |m| {
        const manifest_path = try std.fs.path.join(allocator, &.{ dst_dir, MANIFEST_FILENAME });
        defer allocator.free(manifest_path);
        try writeSha256ManifestFile(allocator, io, manifest_path, m);
    }
    return owned;
}

// ---------------------------------------------------------------------------
// Sampled numerical verification (`export_v6.verify_v6_sampled`)
// ---------------------------------------------------------------------------

pub const SampleLinear = struct {
    base: []const u8,
    container: V6Container,
    /// Source weights (`[R, K]` row-major double precision).
    source_weight: []const f64,
};

pub const SampleRowTable = struct {
    base: []const u8,
    mode: []const u8,
    /// Already dequantized by the shared row-table primitive (int8row/packedrow).
    decoded_weight: []const f32,
    source_weight: []const f64,
};

fn energyLoss64(decoded: []const f64, source_weight: []const f64) !f64 {
    if (decoded.len != source_weight.len) return error.ShapeMismatch;
    var loss: f64 = 0.0;
    var energy: f64 = 0.0;
    for (decoded, source_weight) |d, w| {
        const diff = d - w;
        loss += diff * diff;
        energy += w * w;
    }
    return if (energy != 0.0) loss / energy else 0.0;
}

/// Port of `export_v6.verify_v6_sampled`: dequantize sampled linear containers
/// with the shared `hi2_v6` reference path and compare unweighted energy loss
/// (and caller-supplied dequantized row tables) against source weights.
pub fn verifyV6Sampled(
    allocator: std.mem.Allocator,
    linears: []const SampleLinear,
    row_tables: []const SampleRowTable,
    max_tensors: usize,
) !NumericalReport {
    if (linears.len == 0 and row_tables.len == 0) return error.NoQuantizedTensors;

    const expected = linears.len + row_tables.len;
    var worst: f64 = 0.0;
    var checked: usize = 0;

    if (linears.len != 0) {
        const reserve = @min(2, row_tables.len);
        const avail = if (max_tensors > reserve) max_tensors - reserve else 1;
        const linear_limit = @min(linears.len, @max(1, avail));
        for (linears[0..linear_limit]) |sample| {
            const decoded = try dequantizeContainer(allocator, sample.container);
            defer allocator.free(decoded);
            const rel = try energyLoss64(decoded, sample.source_weight);
            if (rel > worst) worst = rel;
            checked += 1;
        }
    }

    const row_limit = if (max_tensors > checked) @min(row_tables.len, max_tensors - checked) else 0;
    for (row_tables[0..row_limit]) |sample| {
        if (!eql(sample.mode, "int8row") and !eql(sample.mode, "packedrow")) return error.InvalidRowTableMode;
        if (sample.decoded_weight.len != sample.source_weight.len) return error.ShapeMismatch;
        const decoded = try allocator.alloc(f64, sample.decoded_weight.len);
        defer allocator.free(decoded);
        for (sample.decoded_weight, 0..) |v, i| decoded[i] = @floatCast(v);
        const rel = try energyLoss64(decoded, sample.source_weight);
        if (rel > worst) worst = rel;
        checked += 1;
    }

    return .{
        .checked = checked,
        .expected = expected,
        .worst_unweighted_energy_loss = worst,
        .native_runtime = "not_run",
    };
}

// ---------------------------------------------------------------------------
// Tests for export selection, config/report metadata and manifests
// ---------------------------------------------------------------------------

const LiteralMatchCtx = struct {
    needle: []const u8,
};

fn literalMatch(ctx: ?*const anyopaque, name: []const u8) bool {
    const c: *const LiteralMatchCtx = @ptrCast(@alignCast(ctx.?));
    return std.mem.indexOf(u8, name, c.needle) != null;
}

fn compileLiteralMatcher(
    _: ?*const anyopaque,
    allocator: std.mem.Allocator,
    pattern: []const u8,
) anyerror!NameMatcher {
    const ctx = try allocator.create(LiteralMatchCtx);
    ctx.* = .{ .needle = pattern };
    return .{ .ctx = ctx, .matchFn = literalMatch };
}

fn literalMatcherFor(ctx: *const LiteralMatchCtx) NameMatcher {
    return .{ .ctx = ctx, .matchFn = literalMatch };
}

test "export eligibility, forced code, row-table patterns and bpw maps" {
    const allocator = std.testing.allocator;

    try std.testing.expect(isEligibleV6("model.layers.0.self_attn.q_proj.weight", &.{ 32, 256 }, .F32, .{}));
    try std.testing.expect(!isEligibleV6("model.embed_tokens.weight", &.{ 32, 256 }, .F32, .{}));
    try std.testing.expect(!isEligibleV6("model.layers.0.norm.weight", &.{ 32, 256 }, .F32, .{}));
    try std.testing.expect(!isEligibleV6("model.layers.0.self_attn.q_proj.bias", &.{ 32, 256 }, .F32, .{}));
    try std.testing.expect(!isEligibleV6("model.layers.0.self_attn.q_proj.weight", &.{ 24, 256 }, .F32, .{}));
    try std.testing.expect(!isEligibleV6("model.layers.0.self_attn.q_proj.weight", &.{ 32, 200 }, .F32, .{}));
    try std.testing.expect(!isEligibleV6("model.layers.0.self_attn.q_proj.weight", &.{ 32, 256 }, .I8, .{}));
    try std.testing.expect(isEligibleV6("model.layers.0.self_attn.q_proj.weight", &.{ 32, 128 }, .BF16, .{ .rot_in = 128 }));

    const plain8_ctx = LiteralMatchCtx{ .needle = "q_proj" };
    const tier6_ctx = LiteralMatchCtx{ .needle = "q_proj" };
    const plain6_ctx = LiteralMatchCtx{ .needle = "q_proj" };
    const opts_all = EligibilityOptions{
        .plain8_include = literalMatcherFor(&plain8_ctx),
        .tier6_include = literalMatcherFor(&tier6_ctx),
        .plain6_include = literalMatcherFor(&plain6_ctx),
    };
    try std.testing.expectEqualStrings(
        "plain8",
        resolveForcedV6Code("model.layers.0.self_attn.q_proj.weight", "fast", opts_all).?,
    );
    const opts_tier = EligibilityOptions{
        .tier6_include = literalMatcherFor(&tier6_ctx),
        .plain6_include = literalMatcherFor(&plain6_ctx),
    };
    try std.testing.expectEqualStrings(
        "u24_p3sum_f4",
        resolveForcedV6Code("model.layers.0.self_attn.q_proj.weight", "fast", opts_tier).?,
    );
    try std.testing.expectEqualStrings(
        "u24_p4sum_f4",
        resolveForcedV6Code("model.layers.0.self_attn.q_proj.weight", "quality", opts_tier).?,
    );
    const opts_plain6 = EligibilityOptions{ .plain6_include = literalMatcherFor(&plain6_ctx) };
    try std.testing.expectEqualStrings(
        "plain6",
        resolveForcedV6Code("model.layers.0.self_attn.q_proj.weight", "fast", opts_plain6).?,
    );

    try std.testing.expect(defaultRowTableIncludeV6("model.embed_tokens.weight"));
    try std.testing.expect(defaultRowTableIncludeV6("model.layers.0.lookup_table.weight"));
    try std.testing.expect(defaultRowTableIncludeV6("model.ngram_embedding.shard_3.weight"));
    try std.testing.expect(defaultRowTableIncludeV6("model.engram_layer.multi_head_embedding.weight"));
    try std.testing.expect(defaultRowTableIncludeV6("model.engram_layer.multi_head_embedding.foo.weight"));
    try std.testing.expect(!defaultRowTableIncludeV6("model.myembed_tokens.weight"));
    try std.testing.expect(!defaultRowTableIncludeV6("model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(defaultRowTableIncludeV6("model.ngram_embedding.shard_12.weight"));

    try std.testing.expectEqualStrings("int8row", rowTableKind(&.{ "row_i8", "row_scale" }).?);
    try std.testing.expectEqualStrings("packedrow", rowTableKind(&.{ "row_codes", "row_nbits", "row_scale" }).?);
    try std.testing.expect(rowTableKind(&.{"row_scale"}) == null);

    const compiler = MatcherCompiler{ .compileFn = compileLiteralMatcher };
    var rules = try parseBpwMap(allocator, "alpha=2.5, beta= 3.0", compiler);
    defer rules.deinit();
    try std.testing.expectEqual(@as(usize, 2), rules.rules.len);
    try std.testing.expectApproxEqAbs(2.5, try resolveBpw("model.alpha_proj", 4.0, rules.rules), 1e-12);
    try std.testing.expectApproxEqAbs(3.0, try resolveBpw("model.beta_proj", 4.0, rules.rules), 1e-12);
    try std.testing.expectApproxEqAbs(4.0, try resolveBpw("model.gamma_proj", 4.0, rules.rules), 1e-12);

    try std.testing.expectError(error.InvalidBpwMap, parseBpwMap(allocator, "not_a_rule", compiler));
    try std.testing.expectError(error.InvalidBpwMap, parseBpwMap(allocator, "alpha=0.25", compiler));
    try std.testing.expectError(error.InvalidBpwMap, parseBpwMap(allocator, "alpha=nope", compiler));

    var uncompiled = try parseBpwMap(allocator, "alpha=2.5", null);
    defer uncompiled.deinit();
    try std.testing.expectError(error.MatcherNotCompiled, resolveBpw("alpha", 3.0, uncompiled.rules));
}

test "export manifest round-trip and verification" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const data_a = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const data_b = [_]u8{ 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 12, 13, 14, 15, 16 };
    const config_json = "{\"quantization_config\":{\"quant_method\":\"hi2\"}}";
    const index_json = "{\"metadata\":{}}";
    const shape_a = [_]usize{2};
    const shape_b = [_]usize{ 2, 2 };

    const tensors = [_]ManifestTensorInput{
        .{
            .name = "model.layers.0.self_attn.q_proj.hi2v6_row_scale",
            .shard = "model.safetensors",
            .dtype = "F32",
            .shape = &shape_b,
            .data = &data_b,
        },
        .{
            .name = "model.layers.0.self_attn.q_proj.hi2v6_codes",
            .shard = "model.safetensors",
            .dtype = "I32",
            .shape = &shape_a,
            .data = &data_a,
        },
    };
    const aux_files = [_]ManifestFileInput{
        .{ .name = "model.safetensors.index.json", .data = index_json },
        .{ .name = "config.json", .data = config_json },
    };

    var built = try buildSha256Manifest(allocator, "6.2", &tensors, &aux_files);
    defer built.deinit();
    const m = built.manifest;
    try std.testing.expectEqual(@as(u32, 1), m.manifest_version);
    try std.testing.expectEqualStrings("6.2", m.format_version);
    try std.testing.expectEqual(@as(usize, 2), m.tensor_count);
    try std.testing.expectEqualStrings("config.json", m.files[0].name);
    try std.testing.expectEqualStrings("model.safetensors.index.json", m.files[1].name);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.hi2v6_codes", m.tensors[0].name);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.hi2v6_row_scale", m.tensors[1].name);
    try std.testing.expectEqual(@as(usize, 8), m.tensors[0].nbytes);
    try std.testing.expectEqual(@as(usize, 16), m.tensors[1].nbytes);

    const json = try manifestToJson(allocator, m);
    defer allocator.free(json);
    var parsed = try parseSha256Manifest(allocator, json);
    defer parsed.deinit();
    try std.testing.expectEqualStrings("6.2", parsed.manifest.format_version);
    try std.testing.expectEqual(@as(usize, 2), parsed.manifest.tensors.len);
    try std.testing.expectEqualStrings(m.tensors[0].sha256, parsed.manifest.tensors[0].sha256);
    try std.testing.expectEqualStrings(m.files[0].sha256, parsed.manifest.files[0].sha256);
    try std.testing.expect(shapesEqual(m.tensors[1].shape, parsed.manifest.tensors[1].shape));

    const verification = try verifySha256Manifest(allocator, parsed.manifest, &tensors, &aux_files);
    try std.testing.expect(verification.manifest_ok);
    try std.testing.expectEqual(@as(usize, 2), verification.checked_tensors);
    try std.testing.expectEqual(@as(usize, 2), verification.checked_files);

    // File write/read round-trip.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const manifest_path = try std.fmt.allocPrint(allocator, "{s}/manifest.json", .{path_buf[0..dir_len]});
    defer allocator.free(manifest_path);
    try writeSha256ManifestFile(allocator, io, manifest_path, m);
    var from_file = try readSha256ManifestFile(allocator, io, manifest_path, 1 << 20);
    defer from_file.deinit();
    const verification_file = try verifySha256Manifest(allocator, from_file.manifest, &tensors, &aux_files);
    try std.testing.expectEqual(@as(usize, 2), verification_file.checked_tensors);

    // Verifier-compatible tolerant parse: missing metadata/empty tensors default.
    const lenient_json = try std.fmt.allocPrint(allocator, "{{\"files\":{{\"config.json\":\"{s}\"}}}}", .{m.files[0].sha256});
    defer allocator.free(lenient_json);
    var lenient = try parseSha256Manifest(allocator, lenient_json);
    defer lenient.deinit();
    const lenient_res = try verifySha256Manifest(allocator, lenient.manifest, &.{}, &aux_files);
    try std.testing.expectEqual(@as(usize, 0), lenient_res.checked_tensors);
    try std.testing.expectEqual(@as(usize, 1), lenient_res.checked_files);

    // Negative controls: digest, shape, dtype, missing file/tensor/shard.
    var bad_a = data_a;
    bad_a[0] = 99;
    var bad_tensors = tensors;
    bad_tensors[1].data = &bad_a;
    try std.testing.expectError(
        error.DigestMismatch,
        verifySha256Manifest(allocator, parsed.manifest, &bad_tensors, &aux_files),
    );

    var wrong_shape_tensors = tensors;
    const shape_wrong = [_]usize{4};
    wrong_shape_tensors[1].shape = &shape_wrong;
    try std.testing.expectError(
        error.ShapeMismatch,
        verifySha256Manifest(allocator, parsed.manifest, &wrong_shape_tensors, &aux_files),
    );

    var wrong_dtype_tensors = tensors;
    wrong_dtype_tensors[0].dtype = "F16";
    try std.testing.expectError(
        error.DtypeMismatch,
        verifySha256Manifest(allocator, parsed.manifest, &wrong_dtype_tensors, &aux_files),
    );

    const empty_files = [_]ManifestFileInput{};
    try std.testing.expectError(
        error.MissingTrackedFile,
        verifySha256Manifest(allocator, parsed.manifest, &tensors, &empty_files),
    );

    const only_one = [_]ManifestTensorInput{tensors[0]};
    try std.testing.expectError(
        error.MissingTensor,
        verifySha256Manifest(allocator, parsed.manifest, &only_one, &aux_files),
    );

    var other_shard_tensors = tensors;
    other_shard_tensors[0].shard = "other.safetensors";
    other_shard_tensors[1].shard = "other.safetensors";
    try std.testing.expectError(
        error.MissingShard,
        verifySha256Manifest(allocator, parsed.manifest, &other_shard_tensors, &aux_files),
    );

    try std.testing.expectError(error.InvalidManifest, parseSha256Manifest(allocator, "{\"tensors\":{\"x\":{}}}"));
}

test "v6 container validation, structural report and dequantization" {
    const allocator = std.testing.allocator;

    const allocations = 8 * @as(usize, v6.CODES_V6[23].n_words);
    const codes = try allocator.alloc(u32, allocations);
    defer allocator.free(codes);
    @memset(codes, 0x01010101);
    var row_scale: [16]f32 = @splat(1.0);
    const strip_cid = [_]u8{23};
    const container = V6Container{
        .base = "model.layers.0.self_attn.q_proj",
        .codes = codes,
        .tile_code_id = &strip_cid,
        .row_scale = &row_scale,
        .rot_in = 128,
        .rot_out = 1,
    };
    var cv = try validateV6Container(allocator, container);
    defer cv.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), cv.n_logical);
    try std.testing.expectEqual(@as(u64, 16 * 128), cv.weights);
    try std.testing.expect(!cv.has_cb);
    try std.testing.expect(!cv.is_stacked);
    try std.testing.expectEqual(@as(usize, 1), cv.used_codes.len);
    try std.testing.expectEqualStrings("plain8", cv.used_codes[0]);
    // Expanded non-slim accounting in the reference validator: 512*4 + 9*4 + 8 + 16*4 = 2156 bytes.
    try std.testing.expectApproxEqAbs(8.0 * 2156.0, cv.bit_sum, 1e-9);

    const decoded = try dequantizeContainer(allocator, container);
    defer allocator.free(decoded);
    try std.testing.expectEqual(@as(usize, 16 * 128), decoded.len);
    for (decoded) |v| try std.testing.expect(std.math.isFinite(v));

    // Optional per-row block scale: one block over all 128 columns per row.
    var blk_scales: [16]u16 = @splat(0x3C00); // f16 1.0
    var blk_container = container;
    blk_container.blk_scale = &blk_scales;
    blk_container.blk_scale_cols = 1;
    var blk_cv = try validateV6Container(allocator, blk_container);
    defer blk_cv.deinit(allocator);
    try std.testing.expectApproxEqAbs(8.0 * (2156.0 + 16.0 * 2.0), blk_cv.bit_sum, 1e-9);
    const blk_decoded = try dequantizeContainer(allocator, blk_container);
    defer allocator.free(blk_decoded);
    for (blk_decoded) |v| try std.testing.expect(std.math.isFinite(v));

    var bad_scale: [16]f32 = @splat(1.0);
    bad_scale[0] = -1.0;
    var bad_container = container;
    bad_container.row_scale = &bad_scale;
    try std.testing.expectError(error.InvalidRowScale, validateV6Container(allocator, bad_container));

    try std.testing.expectError(
        error.MissingV6Field,
        validateV6Container(allocator, .{ .codes = codes }),
    );

    const bad_cid = [_]u8{99};
    var unknown_container = container;
    unknown_container.tile_code_id = &bad_cid;
    try std.testing.expectError(error.UnknownHi2V6CodeId, validateV6Container(allocator, unknown_container));

    const sentinel_codes = try allocator.alloc(u32, allocations);
    defer allocator.free(sentinel_codes);
    @memset(sentinel_codes, 0x01010101);
    sentinel_codes[0] = 0x00000080;
    var sentinel_container = container;
    sentinel_container.codes = sentinel_codes;
    try std.testing.expectError(error.InvalidPlain8Sentinel, validateV6Container(allocator, sentinel_container));

    // Stacked experts: 2 parts x 16 rows x 128 cols, slim layout, cb3 overrides.
    const stacked_codes = try allocator.alloc(u32, 2 * 8 * @as(usize, v6.CODES_V6[23].n_words));
    defer allocator.free(stacked_codes);
    @memset(stacked_codes, 0x01010101);
    var stacked_row_scale: [32]f32 = @splat(1.0);
    const stacked_strip = [_]u8{ 23, 23 };
    const part_off = [_]u32{ 0, 16, 32 };
    const stacked_cb = [_]i8{ -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1 };
    const stacked_container = V6Container{
        .base = "model.layers.0.mlp.experts",
        .codes = stacked_codes,
        .tile_code_id = &stacked_strip,
        .row_scale = &stacked_row_scale,
        .part_off = &part_off,
        .nparts = 2,
        .cb3_a = &stacked_cb,
        .cb3_b = &stacked_cb,
        .rot_in = 128,
        .rot_out = 1,
    };
    var stacked_cv = try validateV6Container(allocator, stacked_container);
    defer stacked_cv.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), stacked_cv.n_logical);
    try std.testing.expectEqual(@as(u64, 32 * 128), stacked_cv.weights);
    try std.testing.expect(stacked_cv.has_cb);
    try std.testing.expect(stacked_cv.is_stacked);
    // Each 16x128 member (slim): 512 codes words * 4 + 1 strip id + 16 scales * 4 + 16 cb bytes = 2129 bytes.
    try std.testing.expectApproxEqAbs(8.0 * 2129.0 * 2.0, stacked_cv.bit_sum, 1e-9);
    try std.testing.expectError(error.InvalidV6Container, dequantizeContainer(allocator, stacked_container));

    const logical_names = [_][]const u8{"model.layers.0.self_attn.q_proj.weight"};
    const expected_names = [_][]const u8{"model.layers.0.self_attn.q_proj.weight"};
    var structural = try buildStructuralReport(allocator, "6.2", .{
        .containers = &.{cv},
        .row_table_count = 1,
        .non_quantized_tensors = 3,
        .shards = 2,
        .report_checked = true,
        .sha256_manifest = .{ .checked_tensors = 4, .checked_files = 2 },
        .requires = &.{"plain8"},
        .expected_tensors = &expected_names,
        .quantized_logical_tensors = &logical_names,
    });
    defer structural.deinit();
    const sr = structural.report;
    try std.testing.expectEqualStrings("full_structural", sr.mode);
    try std.testing.expectEqualStrings("ok", sr.status);
    try std.testing.expect(sr.ok);
    try std.testing.expectEqualStrings("6.2", sr.format_version);
    try std.testing.expectEqual(@as(usize, 1), sr.tensors);
    try std.testing.expectEqual(@as(usize, 1), sr.row_tables);
    try std.testing.expectEqual(@as(usize, 0), sr.stacks);
    try std.testing.expectEqualStrings("plain8", sr.codes_used[0]);
    try std.testing.expectApproxEqAbs(8.421875, sr.avg_bpw, 1e-12);
    try std.testing.expect(sr.sha256_manifest.?.checked_tensors == 4);
    try std.testing.expectEqualStrings("not_run", sr.native_runtime);

    try std.testing.expectError(error.MissingRequiredCode, buildStructuralReport(allocator, "6.2", .{
        .containers = &.{cv},
        .requires = &.{"u24_tri_k2p5"},
    }));
    try std.testing.expectError(error.NoQuantizedTensors, buildStructuralReport(allocator, "6.2", .{}));

    const expected_wrong = [_][]const u8{"model.other.weight"};
    try std.testing.expectError(error.ExpectedTensorMismatch, buildStructuralReport(allocator, "6.2", .{
        .containers = &.{cv},
        .expected_tensors = &expected_wrong,
        .quantized_logical_tensors = &logical_names,
    }));

    const sampled_source = try allocator.alloc(f64, decoded.len);
    defer allocator.free(sampled_source);
    @memcpy(sampled_source, decoded);
    const sample = [_]SampleLinear{.{
        .base = "model.layers.0.self_attn.q_proj",
        .container = container,
        .source_weight = sampled_source,
    }};
    const exact = try verifyV6Sampled(allocator, &sample, &.{}, 8);
    try std.testing.expectEqual(@as(usize, 1), exact.checked);
    try std.testing.expectEqual(@as(usize, 1), exact.expected);
    try std.testing.expectApproxEqAbs(0.0, exact.worst_unweighted_energy_loss, 1e-12);

    for (sampled_source) |*v| v.* *= 2.0;
    const scaled = try verifyV6Sampled(allocator, &sample, &.{}, 8);
    try std.testing.expectApproxEqAbs(0.25, scaled.worst_unweighted_energy_loss, 1e-12);

    const row_decoded = [_]f32{ 1.0, 2.0 };
    const row_source = [_]f64{ 1.0, 2.0 };
    const row_sample = [_]SampleRowTable{.{
        .base = "model.embed_tokens",
        .mode = "int8row",
        .decoded_weight = &row_decoded,
        .source_weight = &row_source,
    }};
    _ = try verifyV6Sampled(allocator, &.{}, &row_sample, 8);
}

test "export config and report metadata round-trip" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const overrides = [_]LayerOverride{
        .{ .base = "model.layers.0.self_attn.q_proj", .rot_in = 128, .rot_out = 1 },
        .{ .base = "model.layers.1.self_attn.q_proj", .rot_in = 256, .rot_out = 1 },
    };
    const row_tables = [_]RowTableReport{.{
        .key = "model.embed_tokens.weight",
        .mode = "int8row",
        .shape = .{ 32, 128 },
        .bytes = 1024,
    }};
    const code_counts = [_]CodeWeightCount{
        .{ .code = "u24_tri_k2p5", .weights = 512 },
        .{ .code = "u24_p3sum_f4", .weights = 512 },
    };
    const structural = StructuralReport{
        .format_version = "6.2",
        .tensors = 2,
        .row_tables = 1,
        .stacks = 0,
        .codes_used = &.{"plain8"},
        .avg_bpw = 8.421875,
        .has_cb3_overrides = false,
        .non_quantized_tensors = 3,
        .shards = 1,
        .report_checked = true,
        .sha256_manifest = .{ .checked_tensors = 2, .checked_files = 2 },
    };
    const numerical = NumericalReport{
        .checked = 2,
        .expected = 3,
        .worst_unweighted_energy_loss = 0.125,
    };
    const input = ExportReportInput{
        .source = "/src/model",
        .destination = "/dst/model",
        .format_version = "6.3",
        .profile = "fast",
        .outer_svh = true,
        .rot_in = 256,
        .target_bpw = 2.75,
        .calibrated = true,
        .blk_k = 128,
        .bpw_map = "embed=4.0,self_attn=q",
        .layer_overrides = &overrides,
        .row_table_quant = "int8row",
        .qheal_manifest = "qheal.json",
        .row_tables = &row_tables,
        .quantized_layers = 2,
        .non_quantized_tensors = 3,
        .total_linear_weights = 1024,
        .calib_tokens = 4096,
        .allow_short_calib = false,
        .modeled_sum = 2880.0,
        .total_quant_bytes = 300,
        .code_weight_counts = &code_counts,
        .qad_summary = .{ .ran = true, .steps = 4, .lr_scale = 0.0025, .first_kl = 0.8, .last_kl = 0.1 },
        .src_safetensors_bytes = 4096,
        .dst_safetensors_bytes = 2048,
        .export_sec = 1.239,
        .verification = .{ .structural = structural, .numerical = numerical },
    };

    var owned = try buildExportReport(allocator, input);
    defer owned.deinit();
    const rep = owned.report;
    try std.testing.expectEqualStrings("6.2", rep.format_version);
    try std.testing.expectEqualStrings("hi2", rep.quantization_config.quant_method);
    try std.testing.expectEqualStrings("u24_trellis", rep.quantization_config.codebook);
    try std.testing.expectEqualStrings("fast", rep.quantization_config.profile);
    try std.testing.expectEqual(@as(u32, 256), rep.quantization_config.rot_in);
    try std.testing.expectEqual(@as(u32, 1), rep.quantization_config.rot_out);
    try std.testing.expectEqual(@as(usize, 2), rep.quantization_config.requires.len);
    try std.testing.expectEqualStrings("u24_p3sum_f4", rep.quantization_config.requires[0]);
    try std.testing.expectEqualStrings("u24_tri_k2p5", rep.quantization_config.requires[1]);
    try std.testing.expectEqualStrings("ldlq", rep.quantization_config.rounding);
    try std.testing.expect(rep.quantization_config.qad);
    try std.testing.expectEqual(@as(?u32, 128), rep.quantization_config.blk_k);
    try std.testing.expectEqualStrings("error_v1", rep.quantization_config.tile_alloc.?);
    try std.testing.expectEqualStrings("int8row", rep.quantization_config.row_table_quant.?);
    try std.testing.expectEqualStrings("qheal.json", rep.quantization_config.qheal_manifest.?);
    try std.testing.expectEqual(@as(usize, 2), rep.quantization_config.layer_overrides.len);
    try std.testing.expectEqual(@as(f64, 2.8125), rep.modeled_bpw);
    try std.testing.expectEqual(@as(f64, 2.34375), rep.actual_quant_bpw);
    try std.testing.expectEqual(@as(f64, 1.24), rep.export_sec);
    try std.testing.expectEqual(@as(usize, 2), rep.frac_by_code.len);
    try std.testing.expectEqualStrings("u24_p3sum_f4", rep.frac_by_code[0].code);
    try std.testing.expectApproxEqAbs(0.5, rep.frac_by_code[0].fraction, 1e-12);
    try std.testing.expectApproxEqAbs(0.5, rep.frac_by_code[1].fraction, 1e-12);

    const report_json = try exportReportToJson(allocator, rep);
    defer allocator.free(report_json);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, report_json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("6.2", root.get("format_version").?.string);
    const qcfg = root.get("quantization_config").?.object;
    try std.testing.expectEqual(@as(i64, 1), qcfg.get("rot_out").?.integer);
    try std.testing.expectEqual(@as(usize, 2), qcfg.get("requires").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 2), qcfg.get("layer_overrides").?.object.count());
    try std.testing.expectEqual(@as(i64, 1024), root.get("row_tables").?.array.items[0].object.get("bytes").?.integer);
    try std.testing.expectEqual(@as(usize, 2), root.get("frac_by_code").?.object.count());
    const qad_summary = root.get("qad_summary").?.object;
    try std.testing.expectEqual(@as(i64, 4), qad_summary.get("steps").?.integer);
    try std.testing.expectApproxEqAbs(0.0025, qad_summary.get("lr_scale").?.float, 1e-12);
    const ver = root.get("verification").?.object;
    try std.testing.expectEqualStrings("plain8", ver.get("structural").?.object.get("codes_used").?.array.items[0].string);
    try std.testing.expectEqual(@as(i64, 2), ver.get("numerical").?.object.get("checked").?.integer);

    // Config merge + parse round-trip.
    const base_cfg = "{\n  \"model_type\": \"qwen3\",\n  \"quantization_config\": {\"old\": true}\n}\n";
    const qcfg_json = try quantizationConfigToJson(allocator, rep.quantization_config);
    defer allocator.free(qcfg_json);
    const merged = try applyQuantizationConfigToModelConfig(allocator, base_cfg, qcfg_json);
    defer allocator.free(merged);
    var parsed_cfg = try std.json.parseFromSlice(std.json.Value, allocator, merged, .{});
    defer parsed_cfg.deinit();
    const cfg_root = parsed_cfg.value.object;
    try std.testing.expectEqualStrings("qwen3", cfg_root.get("model_type").?.string);
    const merged_qcfg = cfg_root.get("quantization_config").?.object;
    try std.testing.expectEqualStrings("hi2", merged_qcfg.get("quant_method").?.string);
    try std.testing.expect(merged_qcfg.get("old") == null);

    var parsed_v6 = try parseV6Config(allocator, merged);
    defer parsed_v6.deinit();
    try std.testing.expectEqualStrings("6.2", parsed_v6.config.format_version);
    try std.testing.expectEqual(@as(u32, 256), parsed_v6.config.rot_in);
    try std.testing.expectEqual(@as(u32, 1), parsed_v6.config.rot_out);
    try std.testing.expect(parsed_v6.config.outer_svh);
    try std.testing.expectEqual(SEED_COL, parsed_v6.config.col_seed);
    try std.testing.expectEqual(SEED_ROW, parsed_v6.config.row_seed);
    try std.testing.expectEqualStrings("per-expert", parsed_v6.config.layout);
    try std.testing.expectEqual(@as(usize, 2), parsed_v6.config.requires.?.len);
    try std.testing.expectEqualStrings("u24_p3sum_f4", parsed_v6.config.requires.?[0]);
    try std.testing.expectEqual(@as(usize, 2), parsed_v6.config.layer_overrides.len);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj", parsed_v6.config.layer_overrides[0].base);
    try std.testing.expectEqual(@as(u32, 128), parsed_v6.config.layer_overrides[0].rot_in);

    // Metadata file write round-trip through writeExportMetadata.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dst_dir = path_buf[0..dir_len];

    const data = [_]u8{ 1, 2, 3, 4 };
    const manifest_tensors = [_]ManifestTensorInput{.{
        .name = "model.layers.0.self_attn.q_proj.hi2v6_codes",
        .shard = "model.safetensors",
        .dtype = "I32",
        .shape = &.{1},
        .data = &data,
    }};
    const manifest_files = [_]ManifestFileInput{.{
        .name = "config.json",
        .data = base_cfg,
    }};
    var manifest = try buildSha256Manifest(allocator, "6.2", &manifest_tensors, &manifest_files);
    defer manifest.deinit();

    var written = try writeExportMetadata(allocator, io, dst_dir, base_cfg, input, manifest.manifest);
    defer written.deinit();
    try std.testing.expectEqualStrings("6.2", written.report.format_version);

    const config_path = try std.fs.path.join(allocator, &.{ dst_dir, "config.json" });
    defer allocator.free(config_path);
    const report_path = try std.fs.path.join(allocator, &.{ dst_dir, REPORT_FILENAME });
    defer allocator.free(report_path);
    const manifest_path = try std.fs.path.join(allocator, &.{ dst_dir, MANIFEST_FILENAME });
    defer allocator.free(manifest_path);

    const cfg_bytes = try readFileAlloc(allocator, io, config_path, 1 << 20);
    defer allocator.free(cfg_bytes);
    const rep_bytes = try readFileAlloc(allocator, io, report_path, 1 << 20);
    defer allocator.free(rep_bytes);
    const man_bytes = try readFileAlloc(allocator, io, manifest_path, 1 << 20);
    defer allocator.free(man_bytes);

    var cfg_check = try parseV6Config(allocator, cfg_bytes);
    defer cfg_check.deinit();
    try std.testing.expectEqualStrings("6.2", cfg_check.config.format_version);
    try std.testing.expect(std.mem.indexOf(u8, rep_bytes, "\"quantized_layers\": 2") != null);
    var man_check = try parseSha256Manifest(allocator, man_bytes);
    defer man_check.deinit();
    try std.testing.expectEqual(@as(usize, 1), man_check.manifest.tensor_count);

    // Legacy read-only format writers and invalid modes are rejected.
    var legacy = input;
    legacy.format_version = "6.1";
    try std.testing.expectError(error.LegacyReadOnly, buildExportReport(allocator, legacy));
    var bad_mode = input;
    bad_mode.row_table_quant = "bogus";
    try std.testing.expectError(error.InvalidRowTableQuant, buildExportReport(allocator, bad_mode));
    var bad_profile = input;
    bad_profile.profile = "ultra";
    try std.testing.expectError(error.InvalidProfile, buildExportReport(allocator, bad_profile));
}

test "export structural report and numerical JSON shapes" {
    const allocator = std.testing.allocator;

    const structural = StructuralReport{
        .format_version = "6.2",
        .tensors = 2,
        .row_tables = 1,
        .stacks = 1,
        .codes_used = &.{ "plain8", "u24_tri_k2p5" },
        .avg_bpw = 2.345678,
        .has_cb3_overrides = true,
        .non_quantized_tensors = 4,
        .shards = 2,
        .report_checked = true,
        .sha256_manifest = .{ .checked_tensors = 8, .checked_files = 3 },
        .native_runtime = "not_run",
    };
    const numerical = NumericalReport{
        .checked = 4,
        .expected = 8,
        .worst_unweighted_energy_loss = 0.03125,
        .sha256_manifest = null,
        .native_runtime = "not_run",
    };
    const input = ExportReportInput{
        .source = "src",
        .destination = "dst",
        .verification = .{ .structural = structural, .numerical = numerical },
    };
    var owned = try buildExportReport(allocator, input);
    defer owned.deinit();
    const json = try exportReportToJson(allocator, owned.report);
    defer allocator.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("sampled_numerical", root.get("verification").?.object.get("numerical").?.object.get("mode").?.string);
    try std.testing.expect(root.get("verification").?.object.get("structural").?.object.get("sha256_manifest").?.object.get("manifest_ok").?.bool);
    try std.testing.expect(root.get("verification").?.object.get("numerical").?.object.get("sha256_manifest").? == .null);
    try std.testing.expectEqual(@as(usize, 0), root.get("frac_by_code").?.object.count());
    try std.testing.expectEqual(@as(i64, 0), root.get("quantized_layers").?.integer);
    // Default qcfg fields still present; rot_out is the v6.2 export default 1.
    const qcfg = root.get("quantization_config").?.object;
    try std.testing.expectEqual(@as(i64, 1), qcfg.get("rot_out").?.integer);
    try std.testing.expectEqual(@as(i64, 128), qcfg.get("blk_k").?.integer);
    try std.testing.expectEqualStrings("error_v1", qcfg.get("tile_alloc").?.string);

    var low_bpw_input = input;
    low_bpw_input.target_bpw = 2.75;
    var low_bpw = try buildExportReport(allocator, low_bpw_input);
    defer low_bpw.deinit();
    try std.testing.expectEqual(@as(?u32, 0), low_bpw.report.quantization_config.blk_k);
}
