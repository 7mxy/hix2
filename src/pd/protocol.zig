const std = @import("std");

/// 8-byte wire magic identifying a `hix2` network PD disaggregation snapshot stream.
pub const MAGIC: [8]u8 = "HIX2PD01".*;
/// Current wire format version.
pub const PROTOCOL_VERSION: u32 = 1;
/// Fixed wire size (bytes) of `PdSnapshotHeader`.
pub const HEADER_BYTES: usize = 128;
/// Fixed wire size (bytes) of `PdFrameHeader`.
pub const FRAME_HEADER_BYTES: usize = 32;
/// Default safety cap for `readFrameAlloc` (4 GiB) to guard against malformed streams.
pub const DEFAULT_MAX_FRAME_PAYLOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

/// Computes CRC-32C (Castagnoli / iSCSI polynomial) over `bytes`.
pub fn crc32c(bytes: []const u8) u32 {
    return Crc32c.hash(bytes);
}

/// Optional informational GPU arch tag carried in `PdSnapshotHeader.sender_arch`.
/// Compatibility checks explicitly ignore this field so cross-arch transfers
/// (e.g. `gfx1011 <-> gfx1030 <-> gfx1100`) are permitted.
pub const ArchTag = enum(u32) {
    unknown = 0,
    gfx1011 = 1,
    gfx1030 = 2,
    gfx1100 = 3,
    gfx1101 = 4,
    metal = 5,
    cpu = 6,
    _,
};

/// Wire identifier for KV cache layout/dtype.
pub const KvDtype = enum(u16) {
    fp16 = 0,
    int8_per32 = 1,
    _,
};

/// Wire identifier for checkpoint quantization kind.
pub const QuantKind = enum(u16) {
    none = 0,
    hi2_v4_1 = 1,
    hi2_v5_0 = 2,
    hi2_v6_0 = 3,
    hi2_v6_1 = 4,
    hi2_v7_0 = 5,
    hi4 = 6,
    iq4_nl = 7,
    iq4_xs = 8,
    ggml = 9,
    fitq = 10,
    fractional_q4 = 11,
    mxfp4 = 12,
    mxfp8 = 13,
    mxfp4_mxfp8 = 14,
    trellismx = 15,
    _,
};

/// Typed payload frame kinds carried inside a PD snapshot stream.
pub const FrameKind = enum(u16) {
    qsa_kv_k = 1,
    qsa_kv_v = 2,
    qsa_kv_scales = 3,
    gdn_conv = 4,
    gdn_state = 5,
    ple_cache = 6,
    mla_kv = 7,
    mtp_state = 8,
    end_of_stream = 0xffff,

    pub fn fromWire(raw: u16) ProtocolError!FrameKind {
        return switch (raw) {
            @backingInt(FrameKind.qsa_kv_k) => .qsa_kv_k,
            @backingInt(FrameKind.qsa_kv_v) => .qsa_kv_v,
            @backingInt(FrameKind.qsa_kv_scales) => .qsa_kv_scales,
            @backingInt(FrameKind.gdn_conv) => .gdn_conv,
            @backingInt(FrameKind.gdn_state) => .gdn_state,
            @backingInt(FrameKind.ple_cache) => .ple_cache,
            @backingInt(FrameKind.mla_kv) => .mla_kv,
            @backingInt(FrameKind.mtp_state) => .mtp_state,
            @backingInt(FrameKind.end_of_stream) => .end_of_stream,
            else => error.UnknownFrameKind,
        };
    }
};

pub const ProtocolError = error{
    InvalidMagic,
    UnsupportedVersion,
    HeaderCrcMismatch,
    FrameHeaderCrcMismatch,
    PayloadCrcMismatch,
    InvalidTopology,
    InvalidLayerRange,
    ModelFingerprintMismatch,
    QuantKindMismatch,
    KvDtypeMismatch,
    TpSizeMismatch,
    TpRankMismatch,
    SteerSaltMismatch,
    LayerRangeMismatch,
    OverlappingLayerRange,
    SeqLenMismatch,
    IncompleteLayerCoverage,
    EmptyStageSet,
    UnknownFrameKind,
    InvalidEndOfStreamFrame,
    UnexpectedFrameKind,
    StreamTotalsMismatch,
    FrameTooLarge,
    TruncatedStream,
};

/// Fixed 128-byte wire header beginning every PD snapshot stream.
/// All integer fields are encoded explicitly little-endian via `encode`/`decode`.
pub const PdSnapshotHeader = extern struct {
    magic: [8]u8 = MAGIC,
    version: u32 = PROTOCOL_VERSION,
    quant_kind: u16,
    kv_dtype: u16,
    model_fingerprint: [16]u8,
    tp_rank: u16,
    tp_size: u16,
    pp_stage: u16,
    pp_size: u16,
    layer_start: u16,
    layer_end: u16,
    flags: u32 = 0,
    seq_len: u64,
    num_frames: u64,
    payload_bytes: u64,
    steer_salt: [16]u8 = @splat(0),
    token_hash: u64 = 0,
    /// Informational sender architecture tag; ignored by `validateCompatible`.
    sender_arch: u32 = 0,
    reserved: [24]u8 = @splat(0),
    /// CRC-32C over encoded little-endian bytes `[0..124]`.
    header_crc32c: u32 = 0,

    pub fn steerSaltU128(self: PdSnapshotHeader) u128 {
        return std.mem.readInt(u128, &self.steer_salt, .little);
    }

    pub fn setSteerSaltU128(self: *PdSnapshotHeader, salt: u128) void {
        std.mem.writeInt(u128, &self.steer_salt, salt, .little);
    }

    fn encodeBody(self: PdSnapshotHeader, out: *[HEADER_BYTES]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], &self.magic);
        std.mem.writeInt(u32, out[8..12], self.version, .little);
        std.mem.writeInt(u16, out[12..14], self.quant_kind, .little);
        std.mem.writeInt(u16, out[14..16], self.kv_dtype, .little);
        @memcpy(out[16..32], &self.model_fingerprint);
        std.mem.writeInt(u16, out[32..34], self.tp_rank, .little);
        std.mem.writeInt(u16, out[34..36], self.tp_size, .little);
        std.mem.writeInt(u16, out[36..38], self.pp_stage, .little);
        std.mem.writeInt(u16, out[38..40], self.pp_size, .little);
        std.mem.writeInt(u16, out[40..42], self.layer_start, .little);
        std.mem.writeInt(u16, out[42..44], self.layer_end, .little);
        std.mem.writeInt(u32, out[44..48], self.flags, .little);
        std.mem.writeInt(u64, out[48..56], self.seq_len, .little);
        std.mem.writeInt(u64, out[56..64], self.num_frames, .little);
        std.mem.writeInt(u64, out[64..72], self.payload_bytes, .little);
        @memcpy(out[72..88], &self.steer_salt);
        std.mem.writeInt(u64, out[88..96], self.token_hash, .little);
        std.mem.writeInt(u32, out[96..100], self.sender_arch, .little);
        @memcpy(out[100..124], &self.reserved);
    }

    pub fn computeCrc32c(self: PdSnapshotHeader) u32 {
        var buf: [HEADER_BYTES]u8 = undefined;
        self.encodeBody(&buf);
        return crc32c(buf[0..124]);
    }

    pub fn withCrc(self: PdSnapshotHeader) PdSnapshotHeader {
        var copy = self;
        copy.header_crc32c = copy.computeCrc32c();
        return copy;
    }

    pub fn encode(self: PdSnapshotHeader, out: *[HEADER_BYTES]u8) void {
        self.encodeBody(out);
        const checksum = if (self.header_crc32c != 0) self.header_crc32c else crc32c(out[0..124]);
        std.mem.writeInt(u32, out[124..128], checksum, .little);
    }

    pub fn encodeRecomputed(self: PdSnapshotHeader, out: *[HEADER_BYTES]u8) PdSnapshotHeader {
        var copy = self.withCrc();
        copy.encodeBody(out);
        std.mem.writeInt(u32, out[124..128], copy.header_crc32c, .little);
        return copy;
    }

    pub fn validateInvariants(self: PdSnapshotHeader) ProtocolError!void {
        if (!std.mem.eql(u8, &self.magic, &MAGIC)) return error.InvalidMagic;
        if (self.version != PROTOCOL_VERSION) return error.UnsupportedVersion;
        if (self.tp_size == 0 or self.tp_rank >= self.tp_size) return error.InvalidTopology;
        if (self.pp_size == 0 or self.pp_stage >= self.pp_size) return error.InvalidTopology;
        if (self.layer_start >= self.layer_end) return error.InvalidLayerRange;
    }

    pub fn verify(self: PdSnapshotHeader) ProtocolError!void {
        try self.validateInvariants();
        if (self.header_crc32c != self.computeCrc32c()) return error.HeaderCrcMismatch;
    }

    pub fn decode(buf: *const [HEADER_BYTES]u8) ProtocolError!PdSnapshotHeader {
        const stored_crc = std.mem.readInt(u32, buf[124..128], .little);
        const computed_crc = crc32c(buf[0..124]);
        if (stored_crc != computed_crc) return error.HeaderCrcMismatch;

        var h = PdSnapshotHeader{
            .magic = buf[0..8].*,
            .version = std.mem.readInt(u32, buf[8..12], .little),
            .quant_kind = std.mem.readInt(u16, buf[12..14], .little),
            .kv_dtype = std.mem.readInt(u16, buf[14..16], .little),
            .model_fingerprint = buf[16..32].*,
            .tp_rank = std.mem.readInt(u16, buf[32..34], .little),
            .tp_size = std.mem.readInt(u16, buf[34..36], .little),
            .pp_stage = std.mem.readInt(u16, buf[36..38], .little),
            .pp_size = std.mem.readInt(u16, buf[38..40], .little),
            .layer_start = std.mem.readInt(u16, buf[40..42], .little),
            .layer_end = std.mem.readInt(u16, buf[42..44], .little),
            .flags = std.mem.readInt(u32, buf[44..48], .little),
            .seq_len = std.mem.readInt(u64, buf[48..56], .little),
            .num_frames = std.mem.readInt(u64, buf[56..64], .little),
            .payload_bytes = std.mem.readInt(u64, buf[64..72], .little),
            .steer_salt = buf[72..88].*,
            .token_hash = std.mem.readInt(u64, buf[88..96], .little),
            .sender_arch = std.mem.readInt(u32, buf[96..100], .little),
            .reserved = buf[100..124].*,
            .header_crc32c = stored_crc,
        };
        try h.validateInvariants();
        return h;
    }
};

/// Fixed 32-byte wire header preceding each frame payload in a PD snapshot stream.
pub const PdFrameHeader = extern struct {
    kind: u16,
    flags: u16 = 0,
    layer_idx: u32,
    seq_len: u64,
    payload_len: u64,
    /// CRC-32C over the frame payload bytes (0 for empty payload / `end_of_stream`).
    crc32c: u32 = 0,
    /// CRC-32C over encoded little-endian header bytes `[0..28]`.
    header_crc32c: u32 = 0,

    pub fn frameKind(self: PdFrameHeader) ProtocolError!FrameKind {
        return FrameKind.fromWire(self.kind);
    }

    fn encodeBody(self: PdFrameHeader, out: *[FRAME_HEADER_BYTES]u8) void {
        std.mem.writeInt(u16, out[0..2], self.kind, .little);
        std.mem.writeInt(u16, out[2..4], self.flags, .little);
        std.mem.writeInt(u32, out[4..8], self.layer_idx, .little);
        std.mem.writeInt(u64, out[8..16], self.seq_len, .little);
        std.mem.writeInt(u64, out[16..24], self.payload_len, .little);
        std.mem.writeInt(u32, out[24..28], self.crc32c, .little);
    }

    pub fn withCrc(self: PdFrameHeader) PdFrameHeader {
        var copy = self;
        var buf: [FRAME_HEADER_BYTES]u8 = undefined;
        copy.encodeBody(&buf);
        copy.header_crc32c = crc32c(buf[0..28]);
        return copy;
    }

    pub fn encode(self: PdFrameHeader, out: *[FRAME_HEADER_BYTES]u8) void {
        self.encodeBody(out);
        const checksum = if (self.header_crc32c != 0) self.header_crc32c else crc32c(out[0..28]);
        std.mem.writeInt(u32, out[28..32], checksum, .little);
    }

    pub fn decode(buf: *const [FRAME_HEADER_BYTES]u8) ProtocolError!PdFrameHeader {
        const stored_hdr_crc = std.mem.readInt(u32, buf[28..32], .little);
        if (stored_hdr_crc != crc32c(buf[0..28])) return error.FrameHeaderCrcMismatch;

        const kind_raw = std.mem.readInt(u16, buf[0..2], .little);
        const kind = try FrameKind.fromWire(kind_raw);
        const payload_len = std.mem.readInt(u64, buf[16..24], .little);
        const payload_crc = std.mem.readInt(u32, buf[24..28], .little);
        if (kind == .end_of_stream and (payload_len != 0 or payload_crc != 0)) {
            return error.InvalidEndOfStreamFrame;
        }
        return .{
            .kind = kind_raw,
            .flags = std.mem.readInt(u16, buf[2..4], .little),
            .layer_idx = std.mem.readInt(u32, buf[4..8], .little),
            .seq_len = std.mem.readInt(u64, buf[8..16], .little),
            .payload_len = payload_len,
            .crc32c = payload_crc,
            .header_crc32c = stored_hdr_crc,
        };
    }
};

comptime {
    if (@sizeOf(PdSnapshotHeader) != HEADER_BYTES) {
        @compileError("PdSnapshotHeader must be exactly 128 bytes");
    }
    if (@sizeOf(PdFrameHeader) != FRAME_HEADER_BYTES) {
        @compileError("PdFrameHeader must be exactly 32 bytes");
    }
    if (@offsetOf(PdSnapshotHeader, "header_crc32c") != 124) {
        @compileError("PdSnapshotHeader.header_crc32c must sit at byte offset 124");
    }
}

/// Validates sender/receiver snapshot header compatibility.
///
/// Enforces exact match on `model_fingerprint`, `quant_kind`, `kv_dtype`,
/// `tp_size`, `steer_salt`, and `tp_rank`, and requires the sender's layer range
/// `[layer_start, layer_end)` to fit within the receiver's layer range.
///
/// Explicitly permits:
/// - Cross-architecture transfers (`gfx1011 <-> gfx1030 <-> gfx1100`, etc.)
/// - Cross-PP-stage topology handoffs (e.g. `TP=2xPP=2` stages `[0..20)` + `[20..40)`
///   streaming directly into `TP=2` `[0..40)`).
pub fn validateCompatible(sender: PdSnapshotHeader, receiver: PdSnapshotHeader) ProtocolError!void {
    try sender.validateInvariants();
    try receiver.validateInvariants();

    if (!std.mem.eql(u8, &sender.model_fingerprint, &receiver.model_fingerprint)) {
        return error.ModelFingerprintMismatch;
    }
    if (sender.quant_kind != receiver.quant_kind) return error.QuantKindMismatch;
    if (sender.kv_dtype != receiver.kv_dtype) return error.KvDtypeMismatch;
    if (sender.tp_size != receiver.tp_size) return error.TpSizeMismatch;
    if (!std.mem.eql(u8, &sender.steer_salt, &receiver.steer_salt)) {
        return error.SteerSaltMismatch;
    }
    if (sender.tp_rank != receiver.tp_rank) return error.TpRankMismatch;
    if (sender.layer_start < receiver.layer_start or sender.layer_end > receiver.layer_end) {
        return error.LayerRangeMismatch;
    }
}

/// Validates that a set of sender PP stage headers for a single `tp_rank` are each
/// compatible with `receiver`, match `receiver.seq_len`, have pairwise non-overlapping
/// layer ranges, and exactly cover `[receiver.layer_start, receiver.layer_end)`.
pub fn validateStageSet(stages: []const PdSnapshotHeader, receiver: PdSnapshotHeader) ProtocolError!void {
    if (stages.len == 0) return error.EmptyStageSet;
    var covered_layers: usize = 0;

    for (stages, 0..) |st, i| {
        try validateCompatible(st, receiver);
        if (st.seq_len != receiver.seq_len) return error.SeqLenMismatch;
        for (stages[i + 1 ..]) |other| {
            const disjoint = (st.layer_end <= other.layer_start) or (other.layer_end <= st.layer_start);
            if (!disjoint) return error.OverlappingLayerRange;
        }
        covered_layers += @as(usize, st.layer_end - st.layer_start);
    }

    const need_layers: usize = @as(usize, receiver.layer_end - receiver.layer_start);
    if (covered_layers != need_layers) return error.IncompleteLayerCoverage;
}

fn writeAllCompat(writer: anytype, bytes: []const u8) !void {
    try writer.writeAll(bytes);
}

fn readExactCompat(reader: anytype, buf: []u8) !void {
    const ReaderPtr = @TypeOf(reader);
    const Reader = switch (@typeInfo(ReaderPtr)) {
        .pointer => |p| p.child,
        else => ReaderPtr,
    };
    if (comptime @hasDecl(Reader, "readSliceAll")) {
        reader.readSliceAll(buf) catch |err| switch (err) {
            error.EndOfStream => return error.TruncatedStream,
            else => return err,
        };
        return;
    }
    var off: usize = 0;
    while (off < buf.len) {
        const n = try reader.read(buf[off..]);
        if (n == 0) return error.TruncatedStream;
        off += n;
    }
}

/// Writes a 128-byte `PdSnapshotHeader` (recomputing `header_crc32c` over encoded LE bytes).
pub fn writeSnapshotHeader(writer: anytype, header: PdSnapshotHeader) !PdSnapshotHeader {
    var buf: [HEADER_BYTES]u8 = undefined;
    const finalized = header.encodeRecomputed(&buf);
    try writeAllCompat(writer, &buf);
    return finalized;
}

/// Reads, CRC-verifies, and validates a 128-byte `PdSnapshotHeader`.
pub fn readSnapshotHeader(reader: anytype) !PdSnapshotHeader {
    var buf: [HEADER_BYTES]u8 = undefined;
    try readExactCompat(reader, &buf);
    return try PdSnapshotHeader.decode(&buf);
}

/// Writes a single typed frame header + payload with CRC-32C integrity tags.
pub fn writeFrame(
    writer: anytype,
    kind: FrameKind,
    layer_idx: u32,
    seq_len: u64,
    payload: []const u8,
) !PdFrameHeader {
    if (kind == .end_of_stream and payload.len != 0) return error.InvalidEndOfStreamFrame;
    const hdr = (PdFrameHeader{
        .kind = @backingInt(kind),
        .layer_idx = layer_idx,
        .seq_len = seq_len,
        .payload_len = payload.len,
        .crc32c = if (payload.len == 0) 0 else crc32c(payload),
    }).withCrc();
    var hbuf: [FRAME_HEADER_BYTES]u8 = undefined;
    hdr.encode(&hbuf);
    try writeAllCompat(writer, &hbuf);
    if (payload.len > 0) try writeAllCompat(writer, payload);
    return hdr;
}

/// Writes the terminal `end_of_stream` marker frame.
pub fn writeEndOfStream(writer: anytype, seq_len: u64) !PdFrameHeader {
    return try writeFrame(writer, .end_of_stream, 0, seq_len, &.{});
}

/// Reads and CRC-verifies a single frame header.
pub fn readFrameHeader(reader: anytype) !PdFrameHeader {
    var hbuf: [FRAME_HEADER_BYTES]u8 = undefined;
    try readExactCompat(reader, &hbuf);
    return try PdFrameHeader.decode(&hbuf);
}

/// Reads a frame's payload into `out_buf` (which must have length `== header.payload_len`)
/// and verifies its payload CRC-32C.
pub fn readFramePayloadInto(reader: anytype, header: PdFrameHeader, out_buf: []u8) !void {
    if (out_buf.len != header.payload_len) return error.FrameTooLarge;
    if (out_buf.len > 0) {
        try readExactCompat(reader, out_buf);
    }
    const got_crc: u32 = if (out_buf.len == 0) 0 else crc32c(out_buf);
    if (got_crc != header.crc32c) return error.PayloadCrcMismatch;
}

pub const OwnedFrame = struct {
    header: PdFrameHeader,
    kind: FrameKind,
    payload: []u8,

    pub fn deinit(self: *OwnedFrame, allocator: std.mem.Allocator) void {
        if (self.payload.len > 0) allocator.free(self.payload);
        self.payload = &.{};
    }
};

/// Reads the next frame header and allocates/verifies its payload (bounded by `max_payload_bytes`).
pub fn readFrameAlloc(
    reader: anytype,
    allocator: std.mem.Allocator,
    max_payload_bytes: u64,
) !OwnedFrame {
    const hdr = try readFrameHeader(reader);
    const kind = try hdr.frameKind();
    if (hdr.payload_len > max_payload_bytes) return error.FrameTooLarge;
    const plen: usize = std.math.cast(usize, hdr.payload_len) orelse return error.FrameTooLarge;
    const payload: []u8 = if (plen == 0) &.{} else try allocator.alloc(u8, plen);
    errdefer if (plen > 0) allocator.free(payload);
    try readFramePayloadInto(reader, hdr, payload);
    return .{
        .header = hdr,
        .kind = kind,
        .payload = payload,
    };
}

/// Streaming serializer for emitting a complete PD snapshot (`PdSnapshotHeader` + frames + `end_of_stream`).
pub fn StreamWriter(comptime WriterType: type) type {
    return struct {
        writer: WriterType,
        header: PdSnapshotHeader,
        frames_written: u64 = 0,
        bytes_written: u64 = 0,
        finished: bool = false,

        pub fn init(writer: WriterType, header: PdSnapshotHeader) !@This() {
            const finalized = try writeSnapshotHeader(writer, header);
            return .{ .writer = writer, .header = finalized };
        }

        pub fn writeFrame(
            self: *@This(),
            kind: FrameKind,
            layer_idx: u32,
            seq_len: u64,
            payload: []const u8,
        ) !void {
            std.debug.assert(!self.finished);
            if (kind == .end_of_stream) return error.UnexpectedFrameKind;
            _ = try @import("protocol.zig").writeFrame(self.writer, kind, layer_idx, seq_len, payload);
            self.frames_written += 1;
            self.bytes_written += payload.len;
        }

        pub fn finish(self: *@This()) !void {
            if (self.finished) return;
            if (self.frames_written != self.header.num_frames or self.bytes_written != self.header.payload_bytes) {
                return error.StreamTotalsMismatch;
            }
            _ = try writeEndOfStream(self.writer, self.header.seq_len);
            self.finished = true;
        }
    };
}

// ===========================================================================
// Tests
// ===========================================================================

fn sampleFingerprint(byte: u8) [16]u8 {
    return @splat(byte);
}

fn sampleHeader() PdSnapshotHeader {
    return .{
        .quant_kind = @backingInt(QuantKind.hi2_v7_0),
        .kv_dtype = @backingInt(KvDtype.int8_per32),
        .model_fingerprint = sampleFingerprint(0xAB),
        .tp_rank = 0,
        .tp_size = 2,
        .pp_stage = 0,
        .pp_size = 2,
        .layer_start = 0,
        .layer_end = 20,
        .seq_len = 65_536,
        .num_frames = 3,
        .payload_bytes = 21,
        .sender_arch = @backingInt(ArchTag.gfx1011),
    };
}

test "PdSnapshotHeader is 128 bytes and round-trips with CRC32C" {
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(PdSnapshotHeader));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(PdFrameHeader));

    var h = sampleHeader();
    h.setSteerSaltU128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
    h.token_hash = 0xdead_beef_cafe_babe;

    var buf: [HEADER_BYTES]u8 = undefined;
    const finalized = h.encodeRecomputed(&buf);
    try std.testing.expectEqualSlices(u8, &MAGIC, buf[0..8]);
    try std.testing.expectEqual(finalized.header_crc32c, std.mem.readInt(u32, buf[124..128], .little));

    const dec = try PdSnapshotHeader.decode(&buf);
    try std.testing.expectEqual(h.quant_kind, dec.quant_kind);
    try std.testing.expectEqual(h.kv_dtype, dec.kv_dtype);
    try std.testing.expectEqualSlices(u8, &h.model_fingerprint, &dec.model_fingerprint);
    try std.testing.expectEqual(h.tp_rank, dec.tp_rank);
    try std.testing.expectEqual(h.tp_size, dec.tp_size);
    try std.testing.expectEqual(h.pp_stage, dec.pp_stage);
    try std.testing.expectEqual(h.pp_size, dec.pp_size);
    try std.testing.expectEqual(h.layer_start, dec.layer_start);
    try std.testing.expectEqual(h.layer_end, dec.layer_end);
    try std.testing.expectEqual(h.seq_len, dec.seq_len);
    try std.testing.expectEqual(h.num_frames, dec.num_frames);
    try std.testing.expectEqual(h.payload_bytes, dec.payload_bytes);
    try std.testing.expectEqual(h.steerSaltU128(), dec.steerSaltU128());
    try std.testing.expectEqual(h.token_hash, dec.token_hash);
    try std.testing.expectEqual(h.sender_arch, dec.sender_arch);
}

test "PdSnapshotHeader rejects corrupted CRC, bad magic, version, and invariants" {
    var buf: [HEADER_BYTES]u8 = undefined;
    _ = sampleHeader().encodeRecomputed(&buf);

    var bad_crc = buf;
    bad_crc[48] ^= 0x01;
    try std.testing.expectError(error.HeaderCrcMismatch, PdSnapshotHeader.decode(&bad_crc));

    var bad_magic = sampleHeader();
    bad_magic.magic = "BADMAGIC".*;
    _ = bad_magic.encodeRecomputed(&buf);
    try std.testing.expectError(error.InvalidMagic, PdSnapshotHeader.decode(&buf));

    var bad_ver = sampleHeader();
    bad_ver.version = 99;
    _ = bad_ver.encodeRecomputed(&buf);
    try std.testing.expectError(error.UnsupportedVersion, PdSnapshotHeader.decode(&buf));

    var bad_tp = sampleHeader();
    bad_tp.tp_rank = 2;
    bad_tp.tp_size = 2;
    _ = bad_tp.encodeRecomputed(&buf);
    try std.testing.expectError(error.InvalidTopology, PdSnapshotHeader.decode(&buf));

    var bad_layers = sampleHeader();
    bad_layers.layer_start = 20;
    bad_layers.layer_end = 20;
    _ = bad_layers.encodeRecomputed(&buf);
    try std.testing.expectError(error.InvalidLayerRange, PdSnapshotHeader.decode(&buf));
}

test "validateCompatible allows cross-arch and TP=2xPP=2 to TP=2, rejects mismatches" {
    const s0_bc160 = PdSnapshotHeader{
        .quant_kind = @backingInt(QuantKind.hi2_v7_0),
        .kv_dtype = @backingInt(KvDtype.int8_per32),
        .model_fingerprint = sampleFingerprint(0x42),
        .tp_rank = 1,
        .tp_size = 2,
        .pp_stage = 0,
        .pp_size = 2,
        .layer_start = 0,
        .layer_end = 20,
        .seq_len = 262_144,
        .num_frames = 4,
        .payload_bytes = 1024,
        .sender_arch = @backingInt(ArchTag.gfx1011),
    };
    var s1_bc160 = s0_bc160;
    s1_bc160.pp_stage = 1;
    s1_bc160.layer_start = 20;
    s1_bc160.layer_end = 40;

    var rx_v620 = s0_bc160;
    rx_v620.pp_stage = 0;
    rx_v620.pp_size = 1;
    rx_v620.layer_start = 0;
    rx_v620.layer_end = 40;
    rx_v620.sender_arch = @backingInt(ArchTag.gfx1030);

    try validateCompatible(s0_bc160, rx_v620);
    try validateCompatible(s1_bc160, rx_v620);
    try validateStageSet(&.{ s0_bc160, s1_bc160 }, rx_v620);

    // gfx1100 receiver is equally allowed.
    var rx_r3 = rx_v620;
    rx_r3.sender_arch = @backingInt(ArchTag.gfx1100);
    try validateCompatible(s0_bc160, rx_r3);

    // Model fingerprint mismatch.
    var bad_fp = s0_bc160;
    bad_fp.model_fingerprint = sampleFingerprint(0x43);
    try std.testing.expectError(error.ModelFingerprintMismatch, validateCompatible(bad_fp, rx_v620));

    // Quant kind mismatch.
    var bad_quant = s0_bc160;
    bad_quant.quant_kind = @backingInt(QuantKind.hi2_v5_0);
    try std.testing.expectError(error.QuantKindMismatch, validateCompatible(bad_quant, rx_v620));

    // KV dtype mismatch.
    var bad_kv = s0_bc160;
    bad_kv.kv_dtype = @backingInt(KvDtype.fp16);
    try std.testing.expectError(error.KvDtypeMismatch, validateCompatible(bad_kv, rx_v620));

    // TP size mismatch.
    var bad_tp_size = s0_bc160;
    bad_tp_size.tp_size = 4;
    try std.testing.expectError(error.TpSizeMismatch, validateCompatible(bad_tp_size, rx_v620));

    // TP rank mismatch.
    var bad_tp_rank = s0_bc160;
    bad_tp_rank.tp_rank = 0;
    try std.testing.expectError(error.TpRankMismatch, validateCompatible(bad_tp_rank, rx_v620));

    // Steer salt mismatch.
    var bad_salt = s0_bc160;
    bad_salt.setSteerSaltU128(99);
    try std.testing.expectError(error.SteerSaltMismatch, validateCompatible(bad_salt, rx_v620));

    // Layer range outside receiver range.
    var out_of_range = s1_bc160;
    out_of_range.layer_end = 41;
    try std.testing.expectError(error.LayerRangeMismatch, validateCompatible(out_of_range, rx_v620));

    // Sender vs receiver seq_len mismatch rejected by validateStageSet.
    var bad_seq = rx_v620;
    bad_seq.seq_len = 131_072;
    try std.testing.expectError(error.SeqLenMismatch, validateStageSet(&.{ s0_bc160, s1_bc160 }, bad_seq));

    // Overlapping PP stages rejected.
    var overlap = s1_bc160;
    overlap.layer_start = 19;
    try std.testing.expectError(error.OverlappingLayerRange, validateStageSet(&.{ s0_bc160, overlap }, rx_v620));

    // Gap / incomplete coverage rejected.
    try std.testing.expectError(error.IncompleteLayerCoverage, validateStageSet(&.{s0_bc160}, rx_v620));
}

test "streaming frame serializer/deserializer round-trips and rejects corruption/truncation" {
    const allocator = std.testing.allocator;
    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();

    var sw = try StreamWriter(*std.Io.Writer).init(&aw.writer, sampleHeader());
    const k_bytes = "QSA_K_LAYER0";
    const s_bytes = "GDN_S";
    const m_bytes = "MTP0";
    try sw.writeFrame(.qsa_kv_k, 0, 65_536, k_bytes);
    try sw.writeFrame(.gdn_state, 1, 65_536, s_bytes);
    try sw.writeFrame(.mtp_state, 39, 65_536, m_bytes);
    try sw.finish();
    try std.testing.expectEqual(@as(u64, 3), sw.frames_written);
    try std.testing.expectEqual(@as(u64, k_bytes.len + s_bytes.len + m_bytes.len), sw.bytes_written);

    const wire = aw.written();

    // Clean decode pass.
    {
        var r = std.Io.Reader.fixed(wire);
        const hdr = try readSnapshotHeader(&r);
        try std.testing.expectEqual(@as(u64, 65_536), hdr.seq_len);

        var f1 = try readFrameAlloc(&r, allocator, 1024);
        defer f1.deinit(allocator);
        try std.testing.expectEqual(FrameKind.qsa_kv_k, f1.kind);
        try std.testing.expectEqual(@as(u32, 0), f1.header.layer_idx);
        try std.testing.expectEqualStrings(k_bytes, f1.payload);

        var f2 = try readFrameAlloc(&r, allocator, 1024);
        defer f2.deinit(allocator);
        try std.testing.expectEqual(FrameKind.gdn_state, f2.kind);
        try std.testing.expectEqualStrings(s_bytes, f2.payload);

        var f3 = try readFrameAlloc(&r, allocator, 1024);
        defer f3.deinit(allocator);
        try std.testing.expectEqual(FrameKind.mtp_state, f3.kind);
        try std.testing.expectEqual(@as(u32, 39), f3.header.layer_idx);
        try std.testing.expectEqualStrings(m_bytes, f3.payload);

        var eos = try readFrameAlloc(&r, allocator, 1024);
        defer eos.deinit(allocator);
        try std.testing.expectEqual(FrameKind.end_of_stream, eos.kind);
        try std.testing.expectEqual(@as(usize, 0), eos.payload.len);
    }

    // Corrupted payload byte -> PayloadCrcMismatch.
    {
        const bad = try allocator.dupe(u8, wire);
        defer allocator.free(bad);
        bad[HEADER_BYTES + FRAME_HEADER_BYTES] ^= 0x80;
        var r = std.Io.Reader.fixed(bad);
        _ = try readSnapshotHeader(&r);
        try std.testing.expectError(error.PayloadCrcMismatch, readFrameAlloc(&r, allocator, 1024));
    }

    // Corrupted frame header byte -> FrameHeaderCrcMismatch.
    {
        const bad = try allocator.dupe(u8, wire);
        defer allocator.free(bad);
        bad[HEADER_BYTES + 2] ^= 0x04;
        var r = std.Io.Reader.fixed(bad);
        _ = try readSnapshotHeader(&r);
        try std.testing.expectError(error.FrameHeaderCrcMismatch, readFrameAlloc(&r, allocator, 1024));
    }

    // Truncated header -> TruncatedStream.
    {
        var r = std.Io.Reader.fixed(wire[0 .. HEADER_BYTES - 1]);
        try std.testing.expectError(error.TruncatedStream, readSnapshotHeader(&r));
    }

    // Truncated frame payload -> TruncatedStream.
    {
        var r = std.Io.Reader.fixed(wire[0 .. HEADER_BYTES + FRAME_HEADER_BYTES + 3]);
        _ = try readSnapshotHeader(&r);
        try std.testing.expectError(error.TruncatedStream, readFrameAlloc(&r, allocator, 1024));
    }

    // Mismatched declared num_frames / payload_bytes rejected by finish().
    {
        var aw_bad = std.Io.Writer.Allocating.init(allocator);
        defer aw_bad.deinit();
        var bad_hdr = sampleHeader();
        bad_hdr.num_frames = 2;
        bad_hdr.payload_bytes = 5;
        var sw_bad = try StreamWriter(*std.Io.Writer).init(&aw_bad.writer, bad_hdr);
        try sw_bad.writeFrame(.gdn_state, 0, 65_536, "HELLO");
        try std.testing.expectError(error.StreamTotalsMismatch, sw_bad.finish());
    }
    {
        var aw_bad = std.Io.Writer.Allocating.init(allocator);
        defer aw_bad.deinit();
        var bad_hdr = sampleHeader();
        bad_hdr.num_frames = 1;
        bad_hdr.payload_bytes = 99;
        var sw_bad = try StreamWriter(*std.Io.Writer).init(&aw_bad.writer, bad_hdr);
        try sw_bad.writeFrame(.gdn_state, 0, 65_536, "HELLO");
        try std.testing.expectError(error.StreamTotalsMismatch, sw_bad.finish());
    }
}

test "fsm_check: PdSnapshotHeader round-trip, single-bit CRC32C tamper, and validateCompatible properties" {
    const fc = @import("util").fsm_check;

    const Case = struct {
        tp_size: u16,
        tp_rank: u16,
        pp_size: u16,
        pp_stage: u16,
        layer_start: u16,
        layer_end: u16,
        seq_len: u64,
        salt: u64,
        flip_byte: usize,
        flip_bit: u3,
        arch_other: u32,
    };
    const gen = struct {
        fn f(rng: *fc.Rng) Case {
            const tp_size: u16 = @intCast(rng.rangeUsize(8) + 1);
            const pp_size: u16 = @intCast(rng.rangeUsize(4) + 1);
            const l0: u16 = @intCast(rng.rangeUsize(32));
            const l1: u16 = l0 + @as(u16, @intCast(rng.rangeUsize(32) + 1));
            return .{
                .tp_size = tp_size,
                .tp_rank = @intCast(rng.rangeUsize(tp_size)),
                .pp_size = pp_size,
                .pp_stage = @intCast(rng.rangeUsize(pp_size)),
                .layer_start = l0,
                .layer_end = l1,
                .seq_len = rng.nextU64() & 0xFFFF_F,
                .salt = rng.nextU64(),
                .flip_byte = rng.rangeUsize(HEADER_BYTES),
                .flip_bit = @intCast(rng.rangeUsize(8)),
                .arch_other = @intCast(rng.rangeUsize(7)),
            };
        }
    }.f;
    const shrink = struct {
        fn f(c: Case, attempt: usize) ?Case {
            return switch (attempt) {
                0 => if (fc.shrinkU64Toward(c.flip_byte, 0, 0)) |v| blk: {
                    var n = c;
                    n.flip_byte = @intCast(v);
                    break :blk n;
                } else null,
                1 => if (fc.shrinkU64Toward(c.flip_byte, 0, 1)) |v| blk: {
                    var n = c;
                    n.flip_byte = @intCast(v);
                    break :blk n;
                } else null,
                else => null,
            };
        }
    }.f;
    const prop = struct {
        fn f(c: Case) bool {
            var h: PdSnapshotHeader = .{
                .quant_kind = @backingInt(QuantKind.fitq),
                .kv_dtype = @backingInt(KvDtype.fp16),
                .model_fingerprint = @splat(0x42),
                .tp_rank = c.tp_rank,
                .tp_size = c.tp_size,
                .pp_stage = c.pp_stage,
                .pp_size = c.pp_size,
                .layer_start = c.layer_start,
                .layer_end = c.layer_end,
                .seq_len = c.seq_len,
                .num_frames = 1,
                .payload_bytes = 64,
                .sender_arch = @backingInt(ArchTag.gfx1030),
            };
            h.setSteerSaltU128(c.salt);
            var wire: [HEADER_BYTES]u8 = undefined;
            const with_crc = h.encodeRecomputed(&wire);
            const dec = PdSnapshotHeader.decode(&wire) catch return false;
            if (!std.mem.eql(u8, std.mem.asBytes(&with_crc), std.mem.asBytes(&dec))) return false;

            // Cross-arch and cross-PP compatibility permitted.
            var recv = dec;
            recv.sender_arch = c.arch_other;
            recv.pp_stage = 0;
            recv.pp_size = 1;
            validateCompatible(dec, recv) catch return false;

            // Steer salt mismatch must always fail closed.
            var bad_salt = recv;
            bad_salt.setSteerSaltU128(c.salt ^ 1);
            if (validateCompatible(dec, bad_salt)) |_| return false else |err| {
                if (err != error.SteerSaltMismatch) return false;
            }

            // Flipping any single bit anywhere in the 128-byte header triggers HeaderCrcMismatch.
            var tampered = wire;
            tampered[c.flip_byte] ^= (@as(u8, 1) << c.flip_bit);
            if (PdSnapshotHeader.decode(&tampered)) |_| return false else |err| {
                if (err != error.HeaderCrcMismatch) return false;
            }
            return true;
        }
    }.f;

    const res = fc.forAllShrink(Case, 0x9D01_7001, 512, 32, gen, shrink, prop);
    try std.testing.expect(res == .passed);
}
