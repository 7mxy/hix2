const std = @import("std");
const builtin = @import("builtin");
const hal = @import("../hal/hal.zig");
const transport = @import("transport.zig");
const common = @import("transport_common.zig");

/// Opt-in experimental `io_uring` TCP transport (`tcp-uring`, Refs #863).
/// Streams `common.FrameHeader` + contiguous segment payloads over a connected
/// TCP socket via `IORING_OP.SEND_ZC` (with automatic `SEND` fallback if the
/// kernel returns `-EINVAL`/`-EOPNOTSUPP`). Host-memory staged; NOT qualified
/// for multi-node production until Phase B completes.
pub const TcpUringTransport = if (builtin.os.tag == .linux) struct {
    const Self = @This();
    const linux = std.os.linux;

    fd: linux.fd_t,
    ring: linux.IoUring,
    owns_fd: bool,
    use_send_zc: bool,
    caps: transport.TransportCapabilities,
    inflight: common.InFlightTable = .{},

    pub fn init(fd: linux.fd_t, owns_fd: bool, ring_entries: u16) transport.Error!Self {
        const caps = transport.probeCapabilities();
        if (!caps.io_uring) return error.PdTransportUnsupported;
        var ring = linux.IoUring.init(ring_entries, linux.IORING_SETUP_CLAMP) catch {
            return error.PdTransportUnsupported;
        };
        errdefer ring.deinit();
        return .{
            .fd = fd,
            .ring = ring,
            .owns_fd = owns_fd,
            .use_send_zc = (caps.kernel_major > 6 or (caps.kernel_major == 6 and caps.kernel_minor >= 0)),
            .caps = caps,
        };
    }

    pub fn asTransport(self: *Self) transport.PdTransport {
        return .{ .ctx = self, .vtable = &vtable };
    }

    fn sendExact(self: *Self, data: []const u8, user_data: u64) transport.Error!void {
        var sent: usize = 0;
        while (sent < data.len) {
            const rem = data[sent..];
            if (self.use_send_zc) {
                _ = self.ring.send_zc(user_data, self.fd, rem, 0, 0) catch return error.PdTransportFailed;
            } else {
                _ = self.ring.send(user_data, self.fd, rem, 0) catch return error.PdTransportFailed;
            }
            _ = self.ring.submit_and_wait(1) catch return error.PdTransportFailed;
            const cqe = self.ring.copy_cqe() catch return error.PdTransportFailed;
            if (self.use_send_zc and (cqe.flags & linux.IORING_CQE_F_MORE) != 0) {
                // Drain trailing IORING_CQE_F_NOTIF before reusing/freeing buffer.
                while (true) {
                    _ = self.ring.submit_and_wait(1) catch |err| switch (err) {
                        error.SignalInterrupt => continue,
                        else => return error.PdTransportFailed,
                    };
                    const ncqe = self.ring.copy_cqe() catch return error.PdTransportFailed;
                    if ((ncqe.flags & linux.IORING_CQE_F_NOTIF) != 0) break;
                }
            }
            if (cqe.res < 0) {
                const err_no = linux.errno(@as(usize, @bitCast(@as(isize, cqe.res))));
                if (self.use_send_zc and (err_no == .INVAL or err_no == .OPNOTSUPP)) {
                    self.use_send_zc = false;
                    continue;
                }
                return error.PdTransportFailed;
            }
            if (cqe.res == 0) return error.PdTransportFailed;
            sent += @intCast(cqe.res);
        }
    }

    pub fn recvExact(self: *Self, dst: []u8, user_data: u64) transport.Error!void {
        var got: usize = 0;
        while (got < dst.len) {
            _ = self.ring.recv(user_data, self.fd, .{ .buffer = dst[got..] }, 0) catch return error.PdTransportFailed;
            _ = self.ring.submit_and_wait(1) catch return error.PdTransportFailed;
            const cqe = self.ring.copy_cqe() catch return error.PdTransportFailed;
            if (cqe.res <= 0) return error.PdTransportFailed;
            got += @intCast(cqe.res);
        }
    }

    fn vtKind(_: *anyopaque) transport.PdTransportKind {
        return .tcp_uring;
    }

    fn vtCaps(ctx: *anyopaque) transport.TransportCapabilities {
        const self: *Self = @ptrCast(@alignCast(ctx));
        return self.caps;
    }

    fn vtSend(ctx: *anyopaque, segs: []const transport.PdSegment, _: []const hal.Signal) transport.Error!transport.TransferHandle {
        const self: *Self = @ptrCast(@alignCast(ctx));
        var total: u64 = 0;
        for (segs) |s| total += s.nbytes;
        const handle = try self.inflight.alloc(total);
        errdefer self.inflight.release(handle);

        const last_nz = common.lastNonZeroSeg(segs) orelse {
            self.inflight.mark(handle, .done);
            return handle;
        };

        for (segs, 0..) |seg, idx| {
            if (seg.nbytes == 0) continue;
            if (seg.nbytes > common.MAX_FRAME_BYTES) return error.PdTransportFailed;
            const hdr = common.FrameHeader{
                .flags = if (idx == last_nz) common.FRAME_FLAG_LAST else 0,
                .transfer_id = handle,
                .dst_va = seg.dst_va,
                .nbytes = seg.nbytes,
            };
            const hdr_bytes = hdr.encode();
            try self.sendExact(&hdr_bytes, handle);
            const src_ptr: [*]const u8 = @ptrFromInt(seg.src_va);
            try self.sendExact(src_ptr[0..@intCast(seg.nbytes)], handle);
        }
        self.inflight.mark(handle, .done);
        return handle;
    }

    fn vtPoll(ctx: *anyopaque, handle: transport.TransferHandle) transport.Error!transport.TransferState {
        const self: *Self = @ptrCast(@alignCast(ctx));
        return self.inflight.poll(handle);
    }

    fn vtWait(ctx: *anyopaque, handle: transport.TransferHandle) transport.Error!void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        const st = self.inflight.poll(handle) catch |err| switch (err) {
            error.PdTransportInvalidHandle => return, // already completed & released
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
        if (self.owns_fd) _ = linux.close(self.fd);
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
    pub fn init(_: i32, _: bool, _: u16) transport.Error!@This() {
        return error.PdTransportUnsupported;
    }
};

test "TcpUringTransport loopback transfer or clean non-Linux unsupported error" {
    if (comptime builtin.os.tag != .linux) {
        try std.testing.expectError(error.PdTransportUnsupported, TcpUringTransport.init(-1, false, 16));
        return;
    }
    const linux = std.os.linux;
    const caps = transport.probeCapabilities();
    if (!caps.io_uring) return;

    // Bind ephemeral IPv4 loopback listener.
    const lfd_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(lfd_rc));
    const lfd: linux.fd_t = @intCast(lfd_rc);
    defer _ = linux.close(lfd);

    var addr = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(linux.bind(lfd, @ptrCast(&addr), @sizeOf(linux.sockaddr.in))));
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(linux.listen(lfd, 1)));
    var alen: linux.socklen_t = @sizeOf(linux.sockaddr.in);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(linux.getsockname(lfd, @ptrCast(&addr), &alen)));

    const cfd_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(cfd_rc));
    const cfd: linux.fd_t = @intCast(cfd_rc);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(linux.connect(cfd, @ptrCast(&addr), @sizeOf(linux.sockaddr.in))));

    const afd_rc = linux.accept(lfd, null, null);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(afd_rc));
    const afd: linux.fd_t = @intCast(afd_rc);

    var sender = try TcpUringTransport.init(cfd, true, 16);
    defer sender.asTransport().deinit();
    var recver = try TcpUringTransport.init(afd, true, 16);
    defer recver.asTransport().deinit();

    const payload1 = "hix2-pd-tcp-uring-seg0-";
    const payload2 = "seg1-bit-exact-check!";
    const segs = [_]transport.PdSegment{
        .{ .dst_va = 0x1000, .src_va = @intFromPtr(payload1.ptr), .nbytes = payload1.len },
        .{ .dst_va = 0x2000, .src_va = @intFromPtr(payload2.ptr), .nbytes = payload2.len },
    };
    const h = try sender.asTransport().send(&segs, &.{});
    try sender.asTransport().wait(h);
    try sender.asTransport().drain();

    var hdr_buf: [32]u8 = undefined;
    var rx1: [payload1.len]u8 = undefined;
    var rx2: [payload2.len]u8 = undefined;

    try recver.recvExact(&hdr_buf, 10);
    const h1 = try common.FrameHeader.decode(&hdr_buf);
    try std.testing.expectEqual(@as(u64, 0x1000), h1.dst_va);
    try std.testing.expectEqual(@as(u16, 0), h1.flags);
    try recver.recvExact(&rx1, 11);
    try std.testing.expectEqualStrings(payload1, &rx1);

    try recver.recvExact(&hdr_buf, 12);
    const h2 = try common.FrameHeader.decode(&hdr_buf);
    try std.testing.expectEqual(@as(u64, 0x2000), h2.dst_va);
    try std.testing.expectEqual(common.FRAME_FLAG_LAST, h2.flags);
    try recver.recvExact(&rx2, 13);
    try std.testing.expectEqualStrings(payload2, &rx2);
}
