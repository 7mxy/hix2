//! Compressed multi-arch `.hsaco` bundle (`hsaco/{arch}/{name}.hsaco`) for optional
//! single-file executable packaging (`-Dembed-hsaco=true`).
//!
//! Container format ("H2HBZ1\0\0"):
//!   0..8   magic: "H2HBZ1\x00\x00"
//!   8      codec: 0 = raw, 1 = zlib (std.compress.flate), 2 = zstd (decode-only via std.compress.zstd)
//!   9..12  reserved: 0
//!   12..16 uncompressed_len (u32 LE)
//!   16..20 payload_len (u32 LE)
//!   20..24 crc32 (u32 LE, CRC-32/ISO-HDLC over uncompressed payload)
//!   24..   payload
//!
//! Uncompressed inner format ("H2HB"):
//!   0..4   magic: "H2HB"
//!   4..8   version: u32 LE = 1
//!   8..12  entry_count: u32 LE
//!   12..16 flags: u32 LE = 0
//!   entries (sorted by arch, then name):
//!     arch_len: u16 LE
//!     name_len: u16 LE
//!     data_len: u32 LE
//!     arch: [arch_len]u8
//!     name: [name_len]u8
//!     data: [data_len]u8

const std = @import("std");
const flate = std.compress.flate;
const zstd = std.compress.zstd;

pub const EMBEDDED_SENTINEL: []const u8 = "@embedded";

pub const OUTER_MAGIC = "H2HBZ1\x00\x00";
pub const INNER_MAGIC = "H2HB";
pub const FORMAT_VERSION: u32 = 1;
pub const OUTER_HEADER_LEN: usize = 24;
pub const INNER_HEADER_LEN: usize = 16;

pub const Codec = enum(u8) {
    raw = 0,
    zlib = 1,
    zstd = 2,
};

pub const Entry = struct {
    arch: []const u8,
    name: []const u8,
    data: []const u8,
};

pub const Error = error{
    InvalidBundle,
    UnsupportedCodec,
    ChecksumMismatch,
    SizeMismatch,
    FileNotFound,
    DecompressFailed,
    OutOfMemory,
    WriteFailed,
};

fn entryLessThan(_: void, a: Entry, b: Entry) bool {
    const c = std.mem.order(u8, a.arch, b.arch);
    if (c != .eq) return c == .lt;
    return std.mem.order(u8, a.name, b.name) == .lt;
}

pub fn encodeRawPayload(allocator: std.mem.Allocator, entries: []const Entry) Error![]u8 {
    const sorted = allocator.dupe(Entry, entries) catch return error.OutOfMemory;
    defer allocator.free(sorted);
    std.mem.sort(Entry, sorted, {}, entryLessThan);

    var total: usize = INNER_HEADER_LEN;
    for (sorted) |e| {
        if (e.arch.len > std.math.maxInt(u16) or e.name.len > std.math.maxInt(u16)) {
            return error.InvalidBundle;
        }
        if (e.data.len > std.math.maxInt(u32)) return error.InvalidBundle;
        total = std.math.add(usize, total, 8) catch return error.InvalidBundle;
        total = std.math.add(usize, total, e.arch.len) catch return error.InvalidBundle;
        total = std.math.add(usize, total, e.name.len) catch return error.InvalidBundle;
        total = std.math.add(usize, total, e.data.len) catch return error.InvalidBundle;
    }
    if (total > std.math.maxInt(u32)) return error.InvalidBundle;

    const buf = allocator.alloc(u8, total) catch return error.OutOfMemory;
    errdefer allocator.free(buf);

    @memcpy(buf[0..4], INNER_MAGIC);
    std.mem.writeInt(u32, buf[4..8], FORMAT_VERSION, .little);
    std.mem.writeInt(u32, buf[8..12], @intCast(sorted.len), .little);
    std.mem.writeInt(u32, buf[12..16], 0, .little);

    var pos: usize = INNER_HEADER_LEN;
    for (sorted) |e| {
        std.mem.writeInt(u16, buf[pos..][0..2], @intCast(e.arch.len), .little);
        std.mem.writeInt(u16, buf[pos + 2 ..][0..2], @intCast(e.name.len), .little);
        std.mem.writeInt(u32, buf[pos + 4 ..][0..4], @intCast(e.data.len), .little);
        pos += 8;
        @memcpy(buf[pos .. pos + e.arch.len], e.arch);
        pos += e.arch.len;
        @memcpy(buf[pos .. pos + e.name.len], e.name);
        pos += e.name.len;
        @memcpy(buf[pos .. pos + e.data.len], e.data);
        pos += e.data.len;
    }
    return buf;
}

pub fn wrapBundle(
    allocator: std.mem.Allocator,
    raw_payload: []const u8,
    codec: Codec,
) Error![]u8 {
    if (raw_payload.len > std.math.maxInt(u32)) return error.InvalidBundle;
    const crc = std.hash.Crc32.hash(raw_payload);

    var compressed_owned: ?[]u8 = null;
    defer if (compressed_owned) |c| allocator.free(c);

    const payload: []const u8 = switch (codec) {
        .raw => raw_payload,
        .zlib => blk: {
            var out: std.Io.Writer.Allocating = .init(allocator);
            errdefer out.deinit();
            out.ensureTotalCapacity(64) catch return error.OutOfMemory;
            const win_buf = allocator.alloc(u8, flate.max_window_len) catch return error.OutOfMemory;
            defer allocator.free(win_buf);
            var comp = flate.Compress.init(&out.writer, win_buf, .zlib, .default) catch return error.WriteFailed;
            comp.writer.writeAll(raw_payload) catch return error.WriteFailed;
            comp.finish() catch return error.WriteFailed;
            compressed_owned = out.toOwnedSlice() catch return error.OutOfMemory;
            break :blk compressed_owned.?;
        },
        .zstd => return error.UnsupportedCodec,
    };

    if (payload.len > std.math.maxInt(u32)) return error.InvalidBundle;
    const out = allocator.alloc(u8, OUTER_HEADER_LEN + payload.len) catch return error.OutOfMemory;
    @memcpy(out[0..8], OUTER_MAGIC);
    out[8] = @backingInt(codec);
    out[9] = 0;
    out[10] = 0;
    out[11] = 0;
    std.mem.writeInt(u32, out[12..16], @intCast(raw_payload.len), .little);
    std.mem.writeInt(u32, out[16..20], @intCast(payload.len), .little);
    std.mem.writeInt(u32, out[20..24], crc, .little);
    @memcpy(out[OUTER_HEADER_LEN..], payload);
    return out;
}

pub fn encodeBundle(allocator: std.mem.Allocator, entries: []const Entry, codec: Codec) Error![]u8 {
    const raw = try encodeRawPayload(allocator, entries);
    defer allocator.free(raw);
    return wrapBundle(allocator, raw, codec);
}

pub fn decompressBundle(allocator: std.mem.Allocator, bundle: []const u8) Error![]u8 {
    if (bundle.len < OUTER_HEADER_LEN) return error.InvalidBundle;
    if (!std.mem.eql(u8, bundle[0..8], OUTER_MAGIC)) return error.InvalidBundle;
    const codec_raw = bundle[8];
    if (bundle[9] != 0 or bundle[10] != 0 or bundle[11] != 0) return error.InvalidBundle;

    const uncompressed_len: usize = std.mem.readInt(u32, bundle[12..16], .little);
    const payload_len: usize = std.mem.readInt(u32, bundle[16..20], .little);
    const expected_crc = std.mem.readInt(u32, bundle[20..24], .little);

    if (OUTER_HEADER_LEN + payload_len != bundle.len) return error.InvalidBundle;
    const payload = bundle[OUTER_HEADER_LEN..];

    const codec: Codec = switch (codec_raw) {
        0 => .raw,
        1 => .zlib,
        2 => .zstd,
        else => return error.UnsupportedCodec,
    };

    const raw = switch (codec) {
        .raw => blk: {
            if (payload.len != uncompressed_len) return error.SizeMismatch;
            const copy = allocator.alloc(u8, payload.len) catch return error.OutOfMemory;
            @memcpy(copy, payload);
            break :blk copy;
        },
        .zlib => blk: {
            var out: std.Io.Writer.Allocating = .init(allocator);
            errdefer out.deinit();
            out.ensureTotalCapacity(uncompressed_len) catch return error.OutOfMemory;
            const win_buf = allocator.alloc(u8, flate.max_window_len) catch return error.OutOfMemory;
            defer allocator.free(win_buf);
            var in_r: std.Io.Reader = .fixed(payload);
            var decomp: flate.Decompress = .init(&in_r, .zlib, win_buf);
            _ = decomp.reader.streamRemaining(&out.writer) catch return error.DecompressFailed;
            const slice = out.toOwnedSlice() catch return error.OutOfMemory;
            if (slice.len != uncompressed_len) {
                allocator.free(slice);
                return error.SizeMismatch;
            }
            break :blk slice;
        },
        .zstd => blk: {
            var out: std.Io.Writer.Allocating = .init(allocator);
            errdefer out.deinit();
            out.ensureTotalCapacity(uncompressed_len) catch return error.OutOfMemory;
            const win_buf = allocator.alloc(u8, zstd.default_window_len + zstd.block_size_max) catch return error.OutOfMemory;
            defer allocator.free(win_buf);
            var in_r: std.Io.Reader = .fixed(payload);
            var decomp: zstd.Decompress = .init(&in_r, win_buf, .{});
            _ = decomp.reader.streamRemaining(&out.writer) catch return error.DecompressFailed;
            const slice = out.toOwnedSlice() catch return error.OutOfMemory;
            if (slice.len != uncompressed_len) {
                allocator.free(slice);
                return error.SizeMismatch;
            }
            break :blk slice;
        },
    };
    errdefer allocator.free(raw);

    if (std.hash.Crc32.hash(raw) != expected_crc) return error.ChecksumMismatch;
    try validateRawPayload(raw);
    return raw;
}

pub fn validateRawPayload(raw: []const u8) Error!void {
    if (raw.len < INNER_HEADER_LEN) return error.InvalidBundle;
    if (!std.mem.eql(u8, raw[0..4], INNER_MAGIC)) return error.InvalidBundle;
    const version = std.mem.readInt(u32, raw[4..8], .little);
    if (version != FORMAT_VERSION) return error.InvalidBundle;
    const count = std.mem.readInt(u32, raw[8..12], .little);

    var pos: usize = INNER_HEADER_LEN;
    for (0..count) |_| {
        if (pos + 8 > raw.len) return error.InvalidBundle;
        const arch_len: usize = std.mem.readInt(u16, raw[pos..][0..2], .little);
        const name_len: usize = std.mem.readInt(u16, raw[pos + 2 ..][0..2], .little);
        const data_len: usize = std.mem.readInt(u32, raw[pos + 4 ..][0..4], .little);
        pos += 8;
        const span = std.math.add(usize, arch_len, name_len) catch return error.InvalidBundle;
        const total = std.math.add(usize, span, data_len) catch return error.InvalidBundle;
        if (pos + total > raw.len) return error.InvalidBundle;
        pos += total;
    }
    if (pos != raw.len) return error.InvalidBundle;
}

pub fn lookupInRaw(raw: []const u8, arch: []const u8, name: []const u8) Error![]const u8 {
    if (raw.len < INNER_HEADER_LEN) return error.InvalidBundle;
    if (!std.mem.eql(u8, raw[0..4], INNER_MAGIC)) return error.InvalidBundle;
    const count = std.mem.readInt(u32, raw[8..12], .little);

    var pos: usize = INNER_HEADER_LEN;
    for (0..count) |_| {
        if (pos + 8 > raw.len) return error.InvalidBundle;
        const arch_len: usize = std.mem.readInt(u16, raw[pos..][0..2], .little);
        const name_len: usize = std.mem.readInt(u16, raw[pos + 2 ..][0..2], .little);
        const data_len: usize = std.mem.readInt(u32, raw[pos + 4 ..][0..4], .little);
        pos += 8;
        const e_arch = raw[pos .. pos + arch_len];
        pos += arch_len;
        const e_name = raw[pos .. pos + name_len];
        pos += name_len;
        const e_data = raw[pos .. pos + data_len];
        pos += data_len;
        if (std.mem.eql(u8, e_arch, arch) and std.mem.eql(u8, e_name, name)) {
            return e_data;
        }
    }
    return error.FileNotFound;
}

pub fn entryCount(raw: []const u8) Error!u32 {
    try validateRawPayload(raw);
    return std.mem.readInt(u32, raw[8..12], .little);
}

// ---------------------------------------------------------------------------
// Process-wide embedded bundle hook (set once by src/main.zig at startup)
// ---------------------------------------------------------------------------

var g_lock: std.atomic.Value(u32) = .init(0);
var g_embedded_compressed: []const u8 = &.{};
var g_embedded_raw: ?[]u8 = null;

fn lockGlobal() void {
    while (g_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlockGlobal() void {
    g_lock.store(0, .release);
}

pub fn setEmbeddedBundle(bytes: []const u8) void {
    lockGlobal();
    defer unlockGlobal();
    if (g_embedded_raw) |prev| {
        std.heap.page_allocator.free(prev);
        g_embedded_raw = null;
    }
    g_embedded_compressed = bytes;
}

pub fn hasEmbedded() bool {
    lockGlobal();
    defer unlockGlobal();
    return g_embedded_compressed.len > 0;
}

/// Returns a slice borrowed from the lazily-decompressed process-wide cache.
/// Callers must NOT free the returned slice.
pub fn lookupEmbedded(arch: []const u8, name: []const u8) Error![]const u8 {
    lockGlobal();
    defer unlockGlobal();
    if (g_embedded_compressed.len == 0) return error.FileNotFound;
    if (g_embedded_raw == null) {
        g_embedded_raw = try decompressBundle(std.heap.page_allocator, g_embedded_compressed);
    }
    return lookupInRaw(g_embedded_raw.?, arch, name);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "raw and zlib bundle round-trip with multi-arch entries" {
    const allocator = std.testing.allocator;
    const big_elf = "ELF1030_AAAAAAAAAAAAAAAA" ++ "ELF1030_AAAAAAAAAAAAAAAA" ++
        "ELF1030_AAAAAAAAAAAAAAAA" ++ "ELF1030_AAAAAAAAAAAAAAAA" ++
        "ELF1030_AAAAAAAAAAAAAAAA" ++ "ELF1030_AAAAAAAAAAAAAAAA" ++
        "ELF1030_AAAAAAAAAAAAAAAA" ++ "ELF1030_AAAAAAAAAAAAAAAA";
    const entries = [_]Entry{
        .{ .arch = "gfx1100", .name = "b.hsaco", .data = "ELF1100_BBBBBBBBBBBBBBBB" },
        .{ .arch = "gfx1030", .name = "a.hsaco", .data = big_elf },
        .{ .arch = "gfx1030", .name = "b.hsaco", .data = "ELF1030_BBBB" },
    };

    for ([_]Codec{ .raw, .zlib }) |codec| {
        const packed_buf = try encodeBundle(allocator, &entries, codec);
        defer allocator.free(packed_buf);

        const raw = try decompressBundle(allocator, packed_buf);
        defer allocator.free(raw);

        try std.testing.expectEqual(@as(u32, 3), try entryCount(raw));
        try std.testing.expectEqualStrings(big_elf, try lookupInRaw(raw, "gfx1030", "a.hsaco"));
        try std.testing.expectEqualStrings("ELF1030_BBBB", try lookupInRaw(raw, "gfx1030", "b.hsaco"));
        try std.testing.expectEqualStrings("ELF1100_BBBBBBBBBBBBBBBB", try lookupInRaw(raw, "gfx1100", "b.hsaco"));
        try std.testing.expectError(error.FileNotFound, lookupInRaw(raw, "gfx1011", "a.hsaco"));
        try std.testing.expectError(error.FileNotFound, lookupInRaw(raw, "gfx1030", "missing.hsaco"));

        if (codec == .zlib) {
            try std.testing.expect(packed_buf.len < raw.len);
        }
    }
}

test "decompressBundle validates CRC32, magic, and size" {
    const allocator = std.testing.allocator;
    const entries = [_]Entry{
        .{ .arch = "gfx1030", .name = "k.hsaco", .data = "payload_bytes_12345" },
    };
    const packed_buf = try encodeBundle(allocator, &entries, .zlib);
    defer allocator.free(packed_buf);

    // Corrupt CRC byte.
    const bad_crc = try allocator.dupe(u8, packed_buf);
    defer allocator.free(bad_crc);
    bad_crc[20] ^= 0xFF;
    try std.testing.expectError(error.ChecksumMismatch, decompressBundle(allocator, bad_crc));

    // Corrupt magic.
    const bad_magic = try allocator.dupe(u8, packed_buf);
    defer allocator.free(bad_magic);
    bad_magic[0] = 'X';
    try std.testing.expectError(error.InvalidBundle, decompressBundle(allocator, bad_magic));

    // Corrupt codec byte.
    const bad_codec = try allocator.dupe(u8, packed_buf);
    defer allocator.free(bad_codec);
    bad_codec[8] = 99;
    try std.testing.expectError(error.UnsupportedCodec, decompressBundle(allocator, bad_codec));
}

test "zstd decode-only envelope round-trip via raw zstd frame" {
    const allocator = std.testing.allocator;
    const entries = [_]Entry{
        .{ .arch = "gfx1030", .name = "z.hsaco", .data = "ZSTD" },
    };
    const raw = try encodeRawPayload(allocator, &entries);
    defer allocator.free(raw);

    // Construct a minimal uncompressed zstd frame wrapping `raw`.
    const block_hdr: u32 = (@as(u32, @intCast(raw.len)) << 3) | 1; // last_block=1, block_type=raw(0)
    var frame = std.ArrayList(u8).empty;
    defer frame.deinit(allocator);
    try frame.appendSlice(allocator, "\x28\xb5\x2f\xfd\x20"); // magic + single_segment_flag (1B fcs)
    try frame.append(allocator, @intCast(raw.len));
    try frame.append(allocator, @intCast(block_hdr & 0xFF));
    try frame.append(allocator, @intCast((block_hdr >> 8) & 0xFF));
    try frame.append(allocator, @intCast((block_hdr >> 16) & 0xFF));
    try frame.appendSlice(allocator, raw);

    const envelope = try allocator.alloc(u8, OUTER_HEADER_LEN + frame.items.len);
    defer allocator.free(envelope);
    @memcpy(envelope[0..8], OUTER_MAGIC);
    envelope[8] = @backingInt(Codec.zstd);
    envelope[9] = 0;
    envelope[10] = 0;
    envelope[11] = 0;
    std.mem.writeInt(u32, envelope[12..16], @intCast(raw.len), .little);
    std.mem.writeInt(u32, envelope[16..20], @intCast(frame.items.len), .little);
    std.mem.writeInt(u32, envelope[20..24], std.hash.Crc32.hash(raw), .little);
    @memcpy(envelope[OUTER_HEADER_LEN..], frame.items);

    const decoded = try decompressBundle(allocator, envelope);
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("ZSTD", try lookupInRaw(decoded, "gfx1030", "z.hsaco"));
}
