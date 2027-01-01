const std = @import("std");
const builtin = @import("builtin");
const hal = @import("../hal/hal.zig");
const transport = @import("transport.zig");
const common = @import("transport_common.zig");

/// Upstream HomaModule `struct homa_sendmsg_args` / `struct homa_recvmsg_args` ABI
/// for `IPPROTO_HOMA` (`146`).
/// TODO(Phase B): verify exact `HOMA_MAX_BPAGES` / `sizeof(homa_recvmsg_args)`
/// against the target node's `HomaModule/homa.h` before wiring `recvmsg`.
pub const HOMA_MAX_BPAGES: usize = 64;

pub const HomaSendmsgArgs = extern struct {
    id: u64 = 0,
    completion_cookie: u64 = 0,
};

pub const HomaRecvmsgArgs = extern struct {
    id: u64 = 0,
    completion_cookie: u64 = 0,
    flags: c_int = 0,
    num_bpages: u32 = 0,
    bpage_offsets: [HOMA_MAX_BPAGES]u32 = @splat(0),
};

comptime {
    if (@sizeOf(HomaSendmsgArgs) != 16) @compileError("HomaSendmsgArgs must be 16 bytes");
    if (@sizeOf(HomaRecvmsgArgs) != 280) {
        @compileError("HomaRecvmsgArgs must be 280 bytes for HOMA_MAX_BPAGES=64");
    }
}

/// Opt-in experimental `IPPROTO_HOMA` RPC transport (`homa`, Refs #863).
/// Requires the out-of-tree Homa Linux kernel module (`IPPROTO_HOMA = 146`)
/// and Phase B multi-node hardware qualification.
pub const HomaTransport = if (builtin.os.tag == .linux) struct {
    const Self = @This();
    const linux = std.os.linux;

    fd: linux.fd_t,
    peer_addr: linux.sockaddr.in,
    caps: transport.TransportCapabilities,
    inflight: common.InFlightTable = .{},

    pub fn init(peer_addr: linux.sockaddr.in) transport.Error!Self {
        const caps = transport.probeCapabilities();
        if (!caps.homa) return error.PdTransportUnsupported;
        const rc = linux.socket(linux.AF.INET, linux.SOCK.DGRAM | linux.SOCK.CLOEXEC, transport.IPPROTO_HOMA);
        if (linux.errno(rc) != .SUCCESS) return error.PdTransportUnsupported;
        return .{
            .fd = @intCast(rc),
            .peer_addr = peer_addr,
            .caps = caps,
        };
    }

    pub fn asTransport(self: *Self) transport.PdTransport {
        return .{ .ctx = self, .vtable = &vtable };
    }

    fn vtKind(_: *anyopaque) transport.PdTransportKind {
        return .homa;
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
            const iov = [_]std.posix.iovec_const{
                .{ .base = &hdr_bytes, .len = hdr_bytes.len },
                .{ .base = @ptrFromInt(seg.src_va), .len = @intCast(seg.nbytes) },
            };
            var hargs = HomaSendmsgArgs{ .id = 0, .completion_cookie = handle };
            const msg = linux.msghdr_const{
                .name = @ptrCast(&self.peer_addr),
                .namelen = @sizeOf(linux.sockaddr.in),
                .iov = &iov,
                .iovlen = iov.len,
                .control = &hargs,
                .controllen = @sizeOf(HomaSendmsgArgs),
                .flags = 0,
            };
            const rc = linux.sendmsg(self.fd, &msg, 0);
            if (linux.errno(rc) != .SUCCESS) return error.PdTransportFailed;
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
        _ = linux.close(self.fd);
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
    pub fn init(_: anytype) transport.Error!@This() {
        return error.PdTransportUnsupported;
    }
};

test "Homa ABI structs match upstream layout and fail loudly without kernel module" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(HomaSendmsgArgs));
    if (comptime builtin.os.tag != .linux) {
        try std.testing.expectError(error.PdTransportUnsupported, HomaTransport.init({}));
    } else if (!transport.probeCapabilities().homa) {
        const addr = std.os.linux.sockaddr.in{
            .family = std.os.linux.AF.INET,
            .port = 0,
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        try std.testing.expectError(error.PdTransportUnsupported, HomaTransport.init(addr));
    }
}
