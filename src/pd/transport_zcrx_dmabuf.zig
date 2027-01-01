const std = @import("std");
const builtin = @import("builtin");
const hal = @import("../hal/hal.zig");
const transport = @import("transport.zig");
const common = @import("transport_common.zig");

/// Linux 6.15+ `io_uring` zero-copy RX + DMA-BUF ABI (`include/uapi/linux/io_uring.h`).
pub const IORING_ZCRX_AREA_DMABUF: u64 = 1 << 0;

pub const IoUringZcrxAreaReg = extern struct {
    addr: u64,
    len: u64,
    rq_area_token: u64 = 0,
    flags: u32 = 0,
    dmabuf_fd: u32 = 0,
    __resv: [2]u64 = .{ 0, 0 },
};

pub const IoUringZcrxOffsets = extern struct {
    head: u32 = 0,
    tail: u32 = 0,
    rqes: u32 = 0,
    __resv2: u32 = 0,
    __resv: [2]u64 = .{ 0, 0 },
};

pub const IoUringZcrxIfqReg = extern struct {
    if_idx: u32,
    if_rxq: u32,
    rq_entries: u32,
    flags: u32 = 0,
    area_ptr: u64,
    region_ptr: u64,
    offsets: IoUringZcrxOffsets = .{},
    zcrx_id: u32 = 0,
    __resv2: u32 = 0,
    __resv: [3]u64 = .{ 0, 0, 0 },
};

comptime {
    if (@sizeOf(IoUringZcrxAreaReg) != 48) @compileError("IoUringZcrxAreaReg must be 48 bytes");
    if (@sizeOf(IoUringZcrxOffsets) != 32) @compileError("IoUringZcrxOffsets must be 32 bytes");
    if (@sizeOf(IoUringZcrxIfqReg) != 96) @compileError("IoUringZcrxIfqReg must be 96 bytes");
}

/// Opt-in experimental `io_uring zcrx` + DMA-BUF direct-to-VRAM transport
/// (`zcrx-dmabuf`, Linux `6.15+`, Refs #863). Requires kernel `>= 6.15` and
/// hardware devmem-TCP NIC queue setup (Phase B qualification pending).
pub const ZcrxDmabufTransport = if (builtin.os.tag == .linux) struct {
    const Self = @This();
    const linux = std.os.linux;

    ring: linux.IoUring,
    zcrx_id: u32,
    caps: transport.TransportCapabilities,
    inflight: common.InFlightTable = .{},

    pub fn init(if_idx: u32, if_rxq: u32, dmabuf_fd: u32, dmabuf_len: u64, rq_entries: u32) transport.Error!Self {
        const caps = transport.probeCapabilities();
        if (!caps.zcrx_dmabuf) return error.PdTransportUnsupported;
        var ring = linux.IoUring.init(64, linux.IORING_SETUP_CLAMP) catch return error.PdTransportUnsupported;
        errdefer ring.deinit();

        var area = IoUringZcrxAreaReg{
            .addr = 0,
            .len = dmabuf_len,
            .flags = IORING_ZCRX_AREA_DMABUF,
            .dmabuf_fd = dmabuf_fd,
        };
        var reg = IoUringZcrxIfqReg{
            .if_idx = if_idx,
            .if_rxq = if_rxq,
            .rq_entries = rq_entries,
            .area_ptr = @intFromPtr(&area),
            .region_ptr = 0,
        };
        const rc = linux.io_uring_register(ring.fd, .REGISTER_ZCRX_IFQ, &reg, 1);
        if (linux.errno(rc) != .SUCCESS) return error.PdTransportUnsupported;

        return .{
            .ring = ring,
            .zcrx_id = reg.zcrx_id,
            .caps = caps,
        };
    }

    pub fn asTransport(self: *Self) transport.PdTransport {
        return .{ .ctx = self, .vtable = &vtable };
    }

    fn vtKind(_: *anyopaque) transport.PdTransportKind {
        return .zcrx_dmabuf;
    }

    fn vtCaps(ctx: *anyopaque) transport.TransportCapabilities {
        const self: *Self = @ptrCast(@alignCast(ctx));
        return self.caps;
    }

    fn vtSend(_: *anyopaque, _: []const transport.PdSegment, _: []const hal.Signal) transport.Error!transport.TransferHandle {
        return error.PdTransportNotImplemented;
    }

    fn vtPoll(ctx: *anyopaque, handle: transport.TransferHandle) transport.Error!transport.TransferState {
        const self: *Self = @ptrCast(@alignCast(ctx));
        return self.inflight.poll(handle);
    }

    fn vtWait(ctx: *anyopaque, handle: transport.TransferHandle) transport.Error!void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        const st = self.inflight.poll(handle) catch |err| switch (err) {
            error.PdTransportInvalidHandle => return,
            else => return err,
        };
        if (st == .cancelled) return error.PdTransportCancelled;
        if (st == .failed) return error.PdTransportFailed;
    }

    fn vtCancel(ctx: *anyopaque, handle: transport.TransferHandle) void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        self.inflight.cancel(handle);
    }

    fn vtDrain(ctx: *anyopaque) transport.Error!void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        self.inflight.completeAllInFlight();
    }

    fn vtDeinit(ctx: *anyopaque) void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        self.ring.deinit();
        self.* = undefined;
    }

    pub const vtable = transport.PdTransport.VTable{
        .kind = vtKind,
        .capabilities = vtCaps,
        .send = vtSend,
        .poll = vtPoll,
        .wait = vtWait,
        .cancel = vtCancel,
        .drain = vtDrain,
        .deinit = vtDeinit,
    };
} else struct {
    pub fn init(_: u32, _: u32, _: u32, _: u64, _: u32) transport.Error!@This() {
        return error.PdTransportUnsupported;
    }
};

test "zcrx ABI structs match Linux 6.15+ layout and fail loudly when unsupported" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(IoUringZcrxAreaReg));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(IoUringZcrxOffsets));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(IoUringZcrxIfqReg));
    if (comptime builtin.os.tag != .linux) {
        try std.testing.expectError(error.PdTransportUnsupported, ZcrxDmabufTransport.init(0, 0, 0, 0, 64));
    } else if (!transport.probeCapabilities().zcrx_dmabuf) {
        try std.testing.expectError(error.PdTransportUnsupported, ZcrxDmabufTransport.init(0, 0, 0, 0, 64));
    }
}
