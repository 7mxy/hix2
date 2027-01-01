const std = @import("std");
const transport = @import("transport.zig");

/// Shared startup warning printed whenever an opt-in experimental network PD
/// transport is selected.
pub const EXPERIMENTAL_WARNING_PREFIX = "WARNING: --pd-transport ";
pub const EXPERIMENTAL_WARNING_SUFFIX = " is experimental and untested on multi-node hardware";

pub fn warnExperimental(out: anytype, kind: transport.PdTransportKind) !void {
    if (!kind.isNetwork()) return;
    try out.print("{s}{s}{s}\n", .{ EXPERIMENTAL_WARNING_PREFIX, kind.cliName(), EXPERIMENTAL_WARNING_SUFFIX });
}

/// Wire framing magic (`"PDT1"` little-endian) and version shared by TCP/Homa/zcrx.
pub const FRAME_MAGIC: u32 = 0x31544450;
pub const FRAME_VERSION: u16 = 1;
pub const FRAME_FLAG_LAST: u16 = 1 << 0;
pub const MAX_FRAME_BYTES: u64 = 16 * 1024 * 1024 * 1024;

pub const FrameHeader = extern struct {
    magic: u32 = FRAME_MAGIC,
    version: u16 = FRAME_VERSION,
    flags: u16 = 0,
    transfer_id: u64 = 0,
    dst_va: u64 = 0,
    nbytes: u64 = 0,

    pub fn encode(self: FrameHeader) [32]u8 {
        var buf: [32]u8 = undefined;
        std.mem.writeInt(u32, buf[0..4], self.magic, .little);
        std.mem.writeInt(u16, buf[4..6], self.version, .little);
        std.mem.writeInt(u16, buf[6..8], self.flags, .little);
        std.mem.writeInt(u64, buf[8..16], self.transfer_id, .little);
        std.mem.writeInt(u64, buf[16..24], self.dst_va, .little);
        std.mem.writeInt(u64, buf[24..32], self.nbytes, .little);
        return buf;
    }

    pub fn decode(raw: *const [32]u8) transport.Error!FrameHeader {
        const hdr = FrameHeader{
            .magic = std.mem.readInt(u32, raw[0..4], .little),
            .version = std.mem.readInt(u16, raw[4..6], .little),
            .flags = std.mem.readInt(u16, raw[6..8], .little),
            .transfer_id = std.mem.readInt(u64, raw[8..16], .little),
            .dst_va = std.mem.readInt(u64, raw[16..24], .little),
            .nbytes = std.mem.readInt(u64, raw[24..32], .little),
        };
        if (hdr.magic != FRAME_MAGIC or hdr.version != FRAME_VERSION or hdr.nbytes > MAX_FRAME_BYTES) {
            return error.PdTransportFailed;
        }
        return hdr;
    }
};

comptime {
    if (@sizeOf(FrameHeader) != 32) @compileError("FrameHeader must be 32 bytes");
}

/// Returns the index of the last non-zero-byte segment in `segs`, or `null` if
/// `segs` is empty or contains only zero-length segments.
pub fn lastNonZeroSeg(segs: []const transport.PdSegment) ?usize {
    var i: usize = segs.len;
    while (i > 0) {
        i -= 1;
        if (segs[i].nbytes > 0) return i;
    }
    return null;
}

/// Shared bounded in-flight transfer tracker used by all network transports.
pub const MAX_IN_FLIGHT: usize = 64;

pub const InFlightTable = struct {
    pub const Slot = struct {
        handle: transport.TransferHandle = 0,
        state: transport.TransferState = .done,
        nbytes: u64 = 0,
        active: bool = false,
    };

    next_handle: transport.TransferHandle = 1,
    slots: [MAX_IN_FLIGHT]Slot = @splat(.{}),

    pub fn alloc(self: *InFlightTable, nbytes: u64) transport.Error!transport.TransferHandle {
        for (&self.slots) |*slot| {
            if (!slot.active) {
                const h = self.next_handle;
                self.next_handle += 1;
                slot.* = .{ .handle = h, .state = .in_flight, .nbytes = nbytes, .active = true };
                return h;
            }
        }
        return error.PdTransportBusy;
    }

    pub fn find(self: *InFlightTable, handle: transport.TransferHandle) ?*Slot {
        for (&self.slots) |*slot| {
            if (slot.active and slot.handle == handle) return slot;
        }
        return null;
    }

    pub fn mark(self: *InFlightTable, handle: transport.TransferHandle, state: transport.TransferState) void {
        if (self.find(handle)) |slot| {
            slot.state = state;
            if (state != .in_flight) slot.active = (state == .cancelled or state == .failed);
        }
    }

    pub fn poll(self: *InFlightTable, handle: transport.TransferHandle) transport.Error!transport.TransferState {
        const slot = self.find(handle) orelse return error.PdTransportInvalidHandle;
        return slot.state;
    }

    pub fn cancel(self: *InFlightTable, handle: transport.TransferHandle) void {
        if (self.find(handle)) |slot| {
            if (slot.state == .in_flight) slot.state = .cancelled;
        }
    }

    pub fn hasInFlight(self: *const InFlightTable) bool {
        for (self.slots) |slot| {
            if (slot.active and slot.state == .in_flight) return true;
        }
        return false;
    }

    pub fn completeAllInFlight(self: *InFlightTable) void {
        for (&self.slots) |*slot| {
            if (slot.active and slot.state == .in_flight) {
                slot.state = .done;
                slot.active = false;
            }
        }
    }

    pub fn release(self: *InFlightTable, handle: transport.TransferHandle) void {
        if (self.find(handle)) |slot| slot.active = false;
    }
};

test "FrameHeader round-trip and validation reject corrupt headers" {
    const hdr = FrameHeader{
        .flags = FRAME_FLAG_LAST,
        .transfer_id = 0x1234_5678_9ABC_DEF0,
        .dst_va = 0x7FFF_1000_2000,
        .nbytes = 1024 * 1024,
    };
    const raw = hdr.encode();
    const got = try FrameHeader.decode(&raw);
    try std.testing.expectEqualDeep(hdr, got);

    var bad_magic = raw;
    bad_magic[0] ^= 0xFF;
    try std.testing.expectError(error.PdTransportFailed, FrameHeader.decode(&bad_magic));

    var bad_ver = raw;
    std.mem.writeInt(u16, bad_ver[4..6], 99, .little);
    try std.testing.expectError(error.PdTransportFailed, FrameHeader.decode(&bad_ver));

    var bad_sz = raw;
    std.mem.writeInt(u64, bad_sz[24..32], MAX_FRAME_BYTES + 1, .little);
    try std.testing.expectError(error.PdTransportFailed, FrameHeader.decode(&bad_sz));
}

test "InFlightTable handles alloc, cancel, complete, and slot reuse" {
    var tbl = InFlightTable{};
    const h1 = try tbl.alloc(4096);
    const h2 = try tbl.alloc(8192);
    try std.testing.expect(tbl.hasInFlight());
    try std.testing.expectEqual(transport.TransferState.in_flight, try tbl.poll(h1));
    tbl.cancel(h2);
    try std.testing.expectEqual(transport.TransferState.cancelled, try tbl.poll(h2));
    tbl.completeAllInFlight();
    try std.testing.expect(!tbl.hasInFlight());
    try std.testing.expectEqual(transport.TransferState.cancelled, try tbl.poll(h2));
    tbl.release(h2);
    try std.testing.expectError(error.PdTransportInvalidHandle, tbl.poll(h2));
}

test "lastNonZeroSeg handles empty, all-zero, and trailing zero-byte segments" {
    try std.testing.expectEqual(@as(?usize, null), lastNonZeroSeg(&.{}));
    try std.testing.expectEqual(@as(?usize, null), lastNonZeroSeg(&.{
        .{ .dst_va = 0, .src_va = 0, .nbytes = 0 },
    }));
    try std.testing.expectEqual(@as(?usize, 1), lastNonZeroSeg(&.{
        .{ .dst_va = 0x1000, .src_va = 0x2000, .nbytes = 64 },
        .{ .dst_va = 0x3000, .src_va = 0x4000, .nbytes = 128 },
        .{ .dst_va = 0x5000, .src_va = 0x6000, .nbytes = 0 },
    }));
}

test "warnExperimental emits banner for network modes only" {
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try warnExperimental(&w, .local_sdma);
    try std.testing.expectEqual(@as(usize, 0), w.buffered().len);
    try warnExperimental(&w, .tcp_uring);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "experimental and untested on multi-node hardware") != null);
}
