const std = @import("std");
const builtin = @import("builtin");
const hal = @import("../hal/hal.zig");
const transport = @import("transport.zig");
const common = @import("transport_common.zig");

/// Subset of Linux `infiniband/verbs.h` ABI loaded dynamically via `std.DynLib`
/// (`libibverbs.so.1`) — zero compile-time RDMA SDK or link dependency.
pub const IBV_ACCESS_LOCAL_WRITE: c_int = 1;
pub const IBV_ACCESS_REMOTE_WRITE: c_int = 2;
pub const IBV_ACCESS_REMOTE_READ: c_int = 4;
pub const IBV_WR_RDMA_WRITE: c_int = 0;
pub const IBV_SEND_SIGNALED: c_uint = 2;
pub const IBV_WC_SUCCESS: c_int = 0;

pub const IbvDevice = opaque {};
pub const IbvContext = opaque {};
pub const IbvPd = opaque {};
pub const IbvCq = opaque {};
pub const IbvQp = opaque {};

pub const IbvMr = extern struct {
    context: ?*IbvContext,
    pd: ?*IbvPd,
    addr: ?*anyopaque,
    length: usize,
    handle: u32,
    lkey: u32,
    rkey: u32,
};

pub const IbvSge = extern struct {
    addr: u64,
    length: u32,
    lkey: u32,
};

pub const IbvSendWrRdma = extern struct {
    remote_addr: u64,
    rkey: u32,
    _pad: u32 = 0,
};

pub const IbvSendWr = extern struct {
    wr_id: u64,
    next: ?*IbvSendWr,
    sg_list: ?[*]IbvSge,
    num_sge: c_int,
    opcode: c_int,
    send_flags: c_uint,
    ex_imm_data: u32 = 0,
    wr_rdma: IbvSendWrRdma,
};

pub const IbvWc = extern struct {
    wr_id: u64,
    status: c_int,
    opcode: c_int,
    vendor_err: u32,
    byte_len: u32,
    imm_data: u32,
    qp_num: u32,
    src_qp: u32,
    wc_flags: c_uint,
    pkey_index: u16,
    slid: u16,
    sl: u8,
    dlid_path_bits: u8,
    _pad: [2]u8 = .{ 0, 0 },
};

pub const IbvApi = struct {
    get_device_list: *const fn (num_devices: ?*c_int) callconv(.c) ?[*]?*IbvDevice,
    free_device_list: *const fn (list: ?[*]?*IbvDevice) callconv(.c) void,
    open_device: *const fn (device: *IbvDevice) callconv(.c) ?*IbvContext,
    close_device: *const fn (context: *IbvContext) callconv(.c) c_int,
    alloc_pd: *const fn (context: *IbvContext) callconv(.c) ?*IbvPd,
    dealloc_pd: *const fn (pd: *IbvPd) callconv(.c) c_int,
    reg_dmabuf_mr: ?RegDmabufMrFn,
    dereg_mr: *const fn (mr: *IbvMr) callconv(.c) c_int,
    post_send: *const fn (qp: *IbvQp, wr: *IbvSendWr, bad_wr: *?*IbvSendWr) callconv(.c) c_int,
    poll_cq: *const fn (cq: *IbvCq, num_entries: c_int, wc: [*]IbvWc) callconv(.c) c_int,

    pub const RegDmabufMrFn = *const fn (pd: *IbvPd, offset: u64, length: usize, iova: u64, fd: c_int, access: c_int) callconv(.c) ?*IbvMr;

    pub fn load(lib: *std.DynLib) transport.Error!IbvApi {
        return .{
            .get_device_list = lib.lookup(@TypeOf(@as(IbvApi, undefined).get_device_list), "ibv_get_device_list") orelse return error.PdTransportUnsupported,
            .free_device_list = lib.lookup(@TypeOf(@as(IbvApi, undefined).free_device_list), "ibv_free_device_list") orelse return error.PdTransportUnsupported,
            .open_device = lib.lookup(@TypeOf(@as(IbvApi, undefined).open_device), "ibv_open_device") orelse return error.PdTransportUnsupported,
            .close_device = lib.lookup(@TypeOf(@as(IbvApi, undefined).close_device), "ibv_close_device") orelse return error.PdTransportUnsupported,
            .alloc_pd = lib.lookup(@TypeOf(@as(IbvApi, undefined).alloc_pd), "ibv_alloc_pd") orelse return error.PdTransportUnsupported,
            .dealloc_pd = lib.lookup(@TypeOf(@as(IbvApi, undefined).dealloc_pd), "ibv_dealloc_pd") orelse return error.PdTransportUnsupported,
            .reg_dmabuf_mr = lib.lookup(RegDmabufMrFn, "ibv_reg_dmabuf_mr"),
            .dereg_mr = lib.lookup(@TypeOf(@as(IbvApi, undefined).dereg_mr), "ibv_dereg_mr") orelse return error.PdTransportUnsupported,
            .post_send = lib.lookup(@TypeOf(@as(IbvApi, undefined).post_send), "ibv_post_send") orelse return error.PdTransportUnsupported,
            .poll_cq = lib.lookup(@TypeOf(@as(IbvApi, undefined).poll_cq), "ibv_poll_cq") orelse return error.PdTransportUnsupported,
        };
    }
};

/// Opt-in experimental zero-copy RoCEv2/IB DMA-BUF transport (`rdma-dmabuf`, Refs #863).
/// Loads `libibverbs.so.1` dynamically at runtime (zero new build/link deps).
/// Multi-node QP connection exchange is pending Phase B hardware qualification.
pub const RdmaDmabufTransport = if (builtin.os.tag == .linux) struct {
    const Self = @This();

    lib: std.DynLib,
    api: IbvApi,
    ctx: *IbvContext,
    pd: *IbvPd,
    qp: ?*IbvQp = null,
    cq: ?*IbvCq = null,
    lkey: u32 = 0,
    rkey: u32 = 0,
    caps: transport.TransportCapabilities,
    inflight: common.InFlightTable = .{},

    pub fn init(device_index: usize) transport.Error!Self {
        const caps = transport.probeCapabilities();
        if (!caps.rdma_uverbs) return error.PdTransportUnsupported;
        var lib = std.DynLib.open("libibverbs.so.1") catch return error.PdTransportUnsupported;
        errdefer lib.close();
        const api = try IbvApi.load(&lib);
        if (api.reg_dmabuf_mr == null) return error.PdTransportUnsupported;

        var n_dev: c_int = 0;
        const list = api.get_device_list(&n_dev) orelse return error.PdTransportUnsupported;
        defer api.free_device_list(list);
        if (n_dev <= 0 or device_index >= @as(usize, @intCast(n_dev))) return error.PdTransportUnsupported;
        const dev = list[device_index] orelse return error.PdTransportUnsupported;
        const ctx = api.open_device(dev) orelse return error.PdTransportUnsupported;
        errdefer _ = api.close_device(ctx);
        const pd = api.alloc_pd(ctx) orelse return error.PdTransportUnsupported;
        return .{ .lib = lib, .api = api, .ctx = ctx, .pd = pd, .caps = caps };
    }

    pub fn registerDmabuf(self: *Self, fd: c_int, offset: u64, length: usize, iova: u64) transport.Error!*IbvMr {
        const reg_fn = self.api.reg_dmabuf_mr orelse return error.PdTransportUnsupported;
        return reg_fn(
            self.pd,
            offset,
            length,
            iova,
            fd,
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ,
        ) orelse return error.PdTransportFailed;
    }

    pub fn deregMr(self: *Self, mr: *IbvMr) void {
        _ = self.api.dereg_mr(mr);
    }

    pub fn asTransport(self: *Self) transport.PdTransport {
        return .{ .ctx = self, .vtable = &vtable };
    }

    fn vtKind(_: *anyopaque) transport.PdTransportKind {
        return .rdma_dmabuf;
    }

    fn vtCaps(ctx: *anyopaque) transport.TransportCapabilities {
        const self: *Self = @ptrCast(@alignCast(ctx));
        return self.caps;
    }

    fn vtSend(ctx: *anyopaque, segs: []const transport.PdSegment, _: []const hal.Signal) transport.Error!transport.TransferHandle {
        const self: *Self = @ptrCast(@alignCast(ctx));
        const qp = self.qp orelse return error.PdTransportNotImplemented;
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
            if (seg.nbytes > std.math.maxInt(u32)) return error.PdTransportFailed;
            var sge = IbvSge{ .addr = seg.src_va, .length = @intCast(seg.nbytes), .lkey = self.lkey };
            var wr = IbvSendWr{
                .wr_id = handle,
                .next = null,
                .sg_list = @ptrCast(&sge),
                .num_sge = 1,
                .opcode = IBV_WR_RDMA_WRITE,
                .send_flags = if (idx == last_nz) IBV_SEND_SIGNALED else 0,
                .wr_rdma = .{ .remote_addr = seg.dst_va, .rkey = self.rkey },
            };
            var bad: ?*IbvSendWr = null;
            if (self.api.post_send(qp, &wr, &bad) != 0) return error.PdTransportFailed;
        }
        return handle;
    }

    fn vtPoll(ctx: *anyopaque, handle: transport.TransferHandle) transport.Error!transport.TransferState {
        const self: *Self = @ptrCast(@alignCast(ctx));
        if (self.cq) |cq| {
            var wc: [8]IbvWc = undefined;
            const n = self.api.poll_cq(cq, wc.len, &wc);
            if (n < 0) return error.PdTransportFailed;
            for (wc[0..@intCast(n)]) |c| {
                self.inflight.mark(c.wr_id, if (c.status == IBV_WC_SUCCESS) .done else .failed);
            }
        }
        return self.inflight.poll(handle);
    }

    fn vtWait(ctx: *anyopaque, handle: transport.TransferHandle) transport.Error!void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        while (true) {
            const st = self.vtPoll(ctx, handle) catch |err| switch (err) {
                error.PdTransportInvalidHandle => return,
                else => return err,
            };
            switch (st) {
                .done => return,
                .cancelled => return error.PdTransportCancelled,
                .failed => return error.PdTransportFailed,
                .in_flight => std.atomic.spinLoopHint(),
            }
        }
    }

    fn vtCancel(ctx: *anyopaque, handle: transport.TransferHandle) void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        self.inflight.cancel(handle);
    }

    fn vtDrain(ctx: *anyopaque) transport.Error!void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        const cq = self.cq orelse {
            self.inflight.completeAllInFlight();
            return;
        };
        while (self.inflight.hasInFlight()) {
            var wc: [8]IbvWc = undefined;
            const n = self.api.poll_cq(cq, wc.len, &wc);
            if (n < 0) return error.PdTransportFailed;
            if (n == 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            for (wc[0..@intCast(n)]) |c| {
                self.inflight.mark(c.wr_id, if (c.status == IBV_WC_SUCCESS) .done else .failed);
            }
        }
    }

    fn vtDeinit(ctx: *anyopaque) void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        _ = self.api.dealloc_pd(self.pd);
        _ = self.api.close_device(self.ctx);
        self.lib.close();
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
    pub fn init(_: usize) transport.Error!@This() {
        return error.PdTransportUnsupported;
    }
};

test "Ibv ABI structs match libibverbs layout and init fails cleanly without HCA" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(IbvSge));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(IbvWc));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(IbvSendWrRdma));
    if (comptime builtin.os.tag != .linux) {
        try std.testing.expectError(error.PdTransportUnsupported, RdmaDmabufTransport.init(0));
    } else if (!transport.probeCapabilities().rdma_uverbs) {
        try std.testing.expectError(error.PdTransportUnsupported, RdmaDmabufTransport.init(0));
    }
}
