const std = @import("std");
const builtin = @import("builtin");
const hal = @import("../hal/hal.zig");
const sdma = @import("../hal/sdma.zig");

/// Qualification status of a `PdTransportKind`.
pub const QualificationStatus = enum {
    qualified,
    test_later,
};

/// Transport backend backing a single shared `PdCoordinator` state machine.
/// Default `.auto` always resolves to `.local_sdma` (qualified intra-node path).
/// The four network transports are explicitly marked `.test_later` until
/// multi-node hardware qualification lands (Refs #863).
pub const PdTransportKind = enum {
    auto,
    local_sdma,
    rdma_dmabuf,
    zcrx_dmabuf,
    homa,
    tcp_uring,

    pub fn parse(raw: []const u8) error{InvalidPdTransport}!PdTransportKind {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "local-sdma")) return .local_sdma;
        if (std.mem.eql(u8, raw, "rdma-dmabuf")) return .rdma_dmabuf;
        if (std.mem.eql(u8, raw, "zcrx-dmabuf")) return .zcrx_dmabuf;
        if (std.mem.eql(u8, raw, "homa")) return .homa;
        if (std.mem.eql(u8, raw, "tcp-uring")) return .tcp_uring;
        return error.InvalidPdTransport;
    }

    pub fn cliName(self: PdTransportKind) []const u8 {
        return switch (self) {
            .auto => "auto",
            .local_sdma => "local-sdma",
            .rdma_dmabuf => "rdma-dmabuf",
            .zcrx_dmabuf => "zcrx-dmabuf",
            .homa => "homa",
            .tcp_uring => "tcp-uring",
        };
    }

    pub fn status(self: PdTransportKind) QualificationStatus {
        return switch (self) {
            .auto, .local_sdma => .qualified,
            .rdma_dmabuf, .zcrx_dmabuf, .homa, .tcp_uring => .test_later,
        };
    }

    pub fn isNetwork(self: PdTransportKind) bool {
        return switch (self) {
            .auto, .local_sdma => false,
            .rdma_dmabuf, .zcrx_dmabuf, .homa, .tcp_uring => true,
        };
    }

    pub fn isAvailableOnHost(self: PdTransportKind, caps: TransportCapabilities) bool {
        return switch (self) {
            .auto, .local_sdma => caps.local_sdma,
            .rdma_dmabuf => caps.rdma_uverbs,
            .zcrx_dmabuf => caps.zcrx_dmabuf,
            .homa => caps.homa,
            .tcp_uring => caps.io_uring,
        };
    }

    /// Resolves a requested transport against host capabilities.
    /// `.auto` strictly selects `.local_sdma` so default behavior never changes.
    /// Experimental `.test_later` network modes fail loudly rather than silently
    /// falling back.
    pub fn resolve(self: PdTransportKind, caps: TransportCapabilities) Error!PdTransportKind {
        return switch (self) {
            .auto, .local_sdma => .local_sdma,
            .rdma_dmabuf, .zcrx_dmabuf, .homa, .tcp_uring => {
                if (!self.isAvailableOnHost(caps)) return error.PdTransportUnsupported;
                return error.PdTransportNotImplemented;
            },
        };
    }
};

/// Contiguous `(dst_va, src_va, nbytes)` transfer segment shared across all
/// `PdTransport` implementations (layout-identical to `hal.SdmaCopySeg`).
pub const PdSegment = hal.SdmaCopySeg;

/// Opaque per-transport transfer handle returned by `PdTransport.send`.
pub const TransferHandle = u64;

/// Lifecycle state of an asynchronous `PdTransport` transfer.
pub const TransferState = enum {
    in_flight,
    done,
    cancelled,
    failed,
};

pub const Error = hal.Error || error{
    PdTransportUnsupported,
    PdTransportNotImplemented,
    PdTransportInvalidHandle,
    PdTransportCancelled,
    PdTransportFailed,
    PdTransportBusy,
};

pub const KernelVersion = struct {
    major: u16,
    minor: u16,
};

/// Runtime capability snapshot for PD transport selection and diagnostics.
pub const TransportCapabilities = struct {
    local_sdma: bool = false,
    rdma_uverbs: bool = false,
    zcrx_dmabuf: bool = false,
    homa: bool = false,
    io_uring: bool = false,
    kernel_major: u16 = 0,
    kernel_minor: u16 = 0,
};

/// Linux `IPPROTO_HOMA` protocol number (out-of-tree Homa kernel module).
pub const IPPROTO_HOMA: u32 = 146;

/// Parses the leading `major.minor` pair from a `uname().release` string
/// (e.g. `"6.15.2-arch1-1"` -> `{ .major = 6, .minor = 15 }`).
pub fn parseKernelVersion(release: []const u8) ?KernelVersion {
    const dot1 = std.mem.indexOfScalar(u8, release, '.') orelse return null;
    const major_s = release[0..dot1];
    const rest = release[dot1 + 1 ..];
    var minor_end: usize = 0;
    while (minor_end < rest.len and std.ascii.isDigit(rest[minor_end])) : (minor_end += 1) {}
    if (major_s.len == 0 or minor_end == 0) return null;
    const major = std.fmt.parseInt(u16, major_s, 10) catch return null;
    const minor = std.fmt.parseInt(u16, rest[0..minor_end], 10) catch return null;
    return .{ .major = major, .minor = minor };
}

/// Returns true iff Linux kernel version supports `io_uring zcrx` + `devmem TCP`
/// (`>= 6.15`).
pub fn supportsZcrxKernel(major: u16, minor: u16) bool {
    return major > 6 or (major == 6 and minor >= 15);
}

/// Computes `TransportCapabilities` from raw probe results (pure helper for tests).
pub fn buildCapabilities(
    is_linux: bool,
    kernel_release: []const u8,
    has_uverbs: bool,
    has_homa: bool,
    has_io_uring: bool,
) TransportCapabilities {
    if (!is_linux) return .{};
    const kv = parseKernelVersion(kernel_release) orelse KernelVersion{ .major = 0, .minor = 0 };
    return .{
        .local_sdma = true,
        .rdma_uverbs = has_uverbs,
        .zcrx_dmabuf = has_io_uring and supportsZcrxKernel(kv.major, kv.minor),
        .homa = has_homa,
        .io_uring = has_io_uring,
        .kernel_major = kv.major,
        .kernel_minor = kv.minor,
    };
}

/// Probes host OS capabilities for all `PdTransportKind` backends without
/// allocating memory, loading external libraries, or touching GPUs.
pub fn probeCapabilities() TransportCapabilities {
    if (comptime builtin.os.tag != .linux) return .{};
    const linux = std.os.linux;

    var uts: linux.utsname = undefined;
    const release: []const u8 = if (linux.errno(linux.uname(&uts)) == .SUCCESS)
        std.mem.sliceTo(&uts.release, 0)
    else
        "";

    const has_uverbs = probeLinuxRdmaUverbs();
    const has_homa = probeLinuxHoma();
    const has_io_uring = probeLinuxIoUring();
    return buildCapabilities(true, release, has_uverbs, has_homa, has_io_uring);
}

fn probeLinuxRdmaUverbs() bool {
    if (comptime builtin.os.tag != .linux) return false;
    const linux = std.os.linux;
    const open_rc = linux.open("/dev/infiniband", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
    if (linux.errno(open_rc) != .SUCCESS) return false;
    const fd: linux.fd_t = @intCast(open_rc);
    defer _ = linux.close(fd);

    var buf: [2048]u8 align(@alignOf(linux.dirent64)) = undefined;
    while (true) {
        const n_rc = linux.getdents64(fd, &buf, buf.len);
        if (linux.errno(n_rc) != .SUCCESS or n_rc == 0) return false;
        var pos: usize = 0;
        while (pos + @sizeOf(linux.dirent64) <= n_rc) {
            const ent: *const linux.dirent64 = @ptrCast(@alignCast(buf[pos..].ptr));
            if (ent.reclen == 0 or pos + ent.reclen > n_rc) break;
            const name_ptr: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.sliceTo(name_ptr, 0);
            if (std.mem.startsWith(u8, name, "uverbs")) return true;
            pos += ent.reclen;
        }
    }
}

fn probeLinuxHoma() bool {
    if (comptime builtin.os.tag != .linux) return false;
    const linux = std.os.linux;
    const rc = linux.socket(linux.AF.INET, linux.SOCK.DGRAM | linux.SOCK.CLOEXEC, IPPROTO_HOMA);
    if (linux.errno(rc) != .SUCCESS) return false;
    _ = linux.close(@intCast(rc));
    return true;
}

fn probeLinuxIoUring() bool {
    if (comptime builtin.os.tag != .linux) return false;
    const linux = std.os.linux;
    var params = std.mem.zeroes(linux.io_uring_params);
    const rc = linux.io_uring_setup(1, &params);
    if (linux.errno(rc) != .SUCCESS) return false;
    _ = linux.close(@intCast(rc));
    return true;
}

/// Appends `(dst_va, src_va, nbytes)` to `segs`, coalescing adjacent linear
/// ranges via `hal.sdma.appendCoalescedSeg`.
pub fn appendCoalescedSeg(
    segs: *std.ArrayList(PdSegment),
    allocator: std.mem.Allocator,
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
) hal.Error!void {
    return sdma.appendCoalescedSeg(segs, allocator, dst_va, src_va, nbytes);
}

/// Sorts disjoint transfer segments by `src_va` and merges adjacent
/// `(src_va, dst_va)` runs in place. Recovers full coalescing even when LIFO
/// block free-lists hand out reversed or fragmented KV block mappings.
pub fn sortAndCoalesceSegs(segs: *std.ArrayList(PdSegment)) void {
    const items = segs.items;
    if (items.len < 2) return;
    std.mem.sort(PdSegment, items, {}, struct {
        fn lessThan(_: void, a: PdSegment, b: PdSegment) bool {
            return a.src_va < b.src_va;
        }
    }.lessThan);
    var out_n: usize = 0;
    for (items) |cur| {
        if (cur.nbytes == 0) continue;
        if (out_n > 0) {
            const prev = &items[out_n - 1];
            if (prev.src_va + prev.nbytes == cur.src_va and prev.dst_va + prev.nbytes == cur.dst_va) {
                prev.nbytes += cur.nbytes;
                continue;
            }
        }
        items[out_n] = cur;
        out_n += 1;
    }
    segs.items.len = out_n;
}

/// Thin vtable shared by all PD KV-transfer backends under `PdCoordinator`.
pub const PdTransport = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        kind: *const fn (ctx: *anyopaque) PdTransportKind,
        capabilities: *const fn (ctx: *anyopaque) TransportCapabilities,
        send: *const fn (ctx: *anyopaque, segs: []const PdSegment, wait_sigs: []const hal.Signal) Error!TransferHandle,
        poll: *const fn (ctx: *anyopaque, handle: TransferHandle) Error!TransferState,
        wait: *const fn (ctx: *anyopaque, handle: TransferHandle) Error!void,
        cancel: *const fn (ctx: *anyopaque, handle: TransferHandle) void,
        drain: *const fn (ctx: *anyopaque) Error!void,
        deinit: *const fn (ctx: *anyopaque) void,
    };

    pub fn kind(self: PdTransport) PdTransportKind {
        return self.vtable.kind(self.ctx);
    }

    pub fn capabilities(self: PdTransport) TransportCapabilities {
        return self.vtable.capabilities(self.ctx);
    }

    pub fn send(self: PdTransport, segs: []const PdSegment, wait_sigs: []const hal.Signal) Error!TransferHandle {
        return self.vtable.send(self.ctx, segs, wait_sigs);
    }

    pub fn poll(self: PdTransport, handle: TransferHandle) Error!TransferState {
        return self.vtable.poll(self.ctx, handle);
    }

    pub fn wait(self: PdTransport, handle: TransferHandle) Error!void {
        return self.vtable.wait(self.ctx, handle);
    }

    pub fn cancel(self: PdTransport, handle: TransferHandle) void {
        self.vtable.cancel(self.ctx, handle);
    }

    pub fn drain(self: PdTransport) Error!void {
        return self.vtable.drain(self.ctx);
    }

    pub fn deinit(self: PdTransport) void {
        self.vtable.deinit(self.ctx);
    }
};

test "PdTransportKind parse, cliName, status, and resolve fail loudly on test_later modes" {
    const cases = [_]struct {
        raw: []const u8,
        kind: PdTransportKind,
        status: QualificationStatus,
        is_net: bool,
    }{
        .{ .raw = "auto", .kind = .auto, .status = .qualified, .is_net = false },
        .{ .raw = "local-sdma", .kind = .local_sdma, .status = .qualified, .is_net = false },
        .{ .raw = "rdma-dmabuf", .kind = .rdma_dmabuf, .status = .test_later, .is_net = true },
        .{ .raw = "zcrx-dmabuf", .kind = .zcrx_dmabuf, .status = .test_later, .is_net = true },
        .{ .raw = "homa", .kind = .homa, .status = .test_later, .is_net = true },
        .{ .raw = "tcp-uring", .kind = .tcp_uring, .status = .test_later, .is_net = true },
    };
    const no_caps = TransportCapabilities{};
    const all_caps = TransportCapabilities{
        .local_sdma = true,
        .rdma_uverbs = true,
        .zcrx_dmabuf = true,
        .homa = true,
        .io_uring = true,
        .kernel_major = 6,
        .kernel_minor = 16,
    };
    for (cases) |tc| {
        const parsed = try PdTransportKind.parse(tc.raw);
        try std.testing.expectEqual(tc.kind, parsed);
        try std.testing.expectEqualStrings(tc.raw, parsed.cliName());
        try std.testing.expectEqual(tc.status, parsed.status());
        try std.testing.expectEqual(tc.is_net, parsed.isNetwork());
        if (tc.is_net) {
            try std.testing.expectError(error.PdTransportUnsupported, parsed.resolve(no_caps));
            try std.testing.expectError(error.PdTransportNotImplemented, parsed.resolve(all_caps));
        } else {
            try std.testing.expectEqual(PdTransportKind.local_sdma, try parsed.resolve(no_caps));
            try std.testing.expectEqual(PdTransportKind.local_sdma, try parsed.resolve(all_caps));
        }
    }
    try std.testing.expectError(error.InvalidPdTransport, PdTransportKind.parse("nixl"));
    try std.testing.expectError(error.InvalidPdTransport, PdTransportKind.parse("local_sdma"));
}

test "parseKernelVersion and buildCapabilities enforce zcrx >= 6.15 and non-Linux stubs" {
    const v1 = parseKernelVersion("6.15.2-arch1-1").?;
    try std.testing.expectEqual(@as(u16, 6), v1.major);
    try std.testing.expectEqual(@as(u16, 15), v1.minor);
    const v2 = parseKernelVersion("7.0.0").?;
    try std.testing.expectEqual(@as(u16, 7), v2.major);
    try std.testing.expectEqual(@as(u16, 0), v2.minor);
    try std.testing.expect(parseKernelVersion("custom") == null);

    try std.testing.expect(!supportsZcrxKernel(6, 14));
    try std.testing.expect(supportsZcrxKernel(6, 15));
    try std.testing.expect(supportsZcrxKernel(6, 16));
    try std.testing.expect(supportsZcrxKernel(7, 0));

    const non_linux = buildCapabilities(false, "6.16.0", true, true, true);
    try std.testing.expect(!non_linux.local_sdma);
    try std.testing.expect(!non_linux.rdma_uverbs);
    try std.testing.expect(!non_linux.zcrx_dmabuf);
    try std.testing.expect(!non_linux.homa);
    try std.testing.expect(!non_linux.io_uring);

    const old_k = buildCapabilities(true, "6.12.9-lts", true, false, true);
    try std.testing.expect(old_k.local_sdma);
    try std.testing.expect(old_k.rdma_uverbs);
    try std.testing.expect(!old_k.zcrx_dmabuf);
    try std.testing.expect(!old_k.homa);
    try std.testing.expect(old_k.io_uring);

    const new_k = buildCapabilities(true, "6.15.0-rc3", false, true, true);
    try std.testing.expect(new_k.local_sdma);
    try std.testing.expect(!new_k.rdma_uverbs);
    try std.testing.expect(new_k.zcrx_dmabuf);
    try std.testing.expect(new_k.homa);
    try std.testing.expect(new_k.io_uring);

    const no_uring = buildCapabilities(true, "6.16.1", false, false, false);
    try std.testing.expect(!no_uring.zcrx_dmabuf);

    _ = probeCapabilities();
}

test "sortAndCoalesceSegs merges LIFO-reversed runs and drops zero-length entries" {
    const a = std.testing.allocator;
    var segs: std.ArrayList(PdSegment) = .empty;
    defer segs.deinit(a);
    try appendCoalescedSeg(&segs, a, 0x4000, 0x2000, 4096);
    try segs.append(a, .{ .dst_va = 0x5000, .src_va = 0x3000, .nbytes = 0 });
    try appendCoalescedSeg(&segs, a, 0x3000, 0x1000, 4096);
    try appendCoalescedSeg(&segs, a, 0x9000, 0x8000, 2048);
    try appendCoalescedSeg(&segs, a, 0x5000, 0x3000, 4096);
    sortAndCoalesceSegs(&segs);
    try std.testing.expectEqual(@as(usize, 2), segs.items.len);
    try std.testing.expectEqual(@as(u64, 0x1000), segs.items[0].src_va);
    try std.testing.expectEqual(@as(u64, 0x3000), segs.items[0].dst_va);
    try std.testing.expectEqual(@as(u64, 12288), segs.items[0].nbytes);
    try std.testing.expectEqual(@as(u64, 0x8000), segs.items[1].src_va);
    try std.testing.expectEqual(@as(u64, 0x9000), segs.items[1].dst_va);
    try std.testing.expectEqual(@as(u64, 2048), segs.items[1].nbytes);
}

test "mock PdTransport handles round-trip send/wait and in-flight cancel/drain safely" {
    const Mock = struct {
        const Self = @This();
        const Slot = struct {
            handle: TransferHandle,
            state: TransferState,
            nbytes: u64,
        };
        next_handle: TransferHandle = 1,
        slots: [8]Slot = undefined,
        count: usize = 0,
        deinited: bool = false,

        fn find(self: *Self, h: TransferHandle) ?*Slot {
            for (self.slots[0..self.count]) |*s| {
                if (s.handle == h) return s;
            }
            return null;
        }

        fn vtKind(_: *anyopaque) PdTransportKind {
            return .local_sdma;
        }
        fn vtCaps(_: *anyopaque) TransportCapabilities {
            return .{ .local_sdma = true };
        }
        fn vtSend(ctx: *anyopaque, segs: []const PdSegment, _: []const hal.Signal) Error!TransferHandle {
            const self: *Self = @ptrCast(@alignCast(ctx));
            if (self.count >= self.slots.len) return error.PdTransportBusy;
            var total: u64 = 0;
            for (segs) |s| total += s.nbytes;
            const h = self.next_handle;
            self.next_handle += 1;
            self.slots[self.count] = .{ .handle = h, .state = .in_flight, .nbytes = total };
            self.count += 1;
            return h;
        }
        fn vtPoll(ctx: *anyopaque, h: TransferHandle) Error!TransferState {
            const self: *Self = @ptrCast(@alignCast(ctx));
            const s = self.find(h) orelse return error.PdTransportInvalidHandle;
            return s.state;
        }
        fn vtWait(ctx: *anyopaque, h: TransferHandle) Error!void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            const s = self.find(h) orelse return error.PdTransportInvalidHandle;
            if (s.state == .cancelled) return error.PdTransportCancelled;
            if (s.state == .failed) return error.PdTransportFailed;
            s.state = .done;
        }
        fn vtCancel(ctx: *anyopaque, h: TransferHandle) void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            const s = self.find(h) orelse return;
            if (s.state == .in_flight) s.state = .cancelled;
        }
        fn vtDrain(ctx: *anyopaque) Error!void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            for (self.slots[0..self.count]) |*s| {
                if (s.state == .in_flight) s.state = .done;
            }
        }
        fn vtDeinit(ctx: *anyopaque) void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            self.deinited = true;
        }

        const vtable = PdTransport.VTable{
            .kind = vtKind,
            .capabilities = vtCaps,
            .send = vtSend,
            .poll = vtPoll,
            .wait = vtWait,
            .cancel = vtCancel,
            .drain = vtDrain,
            .deinit = vtDeinit,
        };
    };

    var mock = Mock{};
    const tr = PdTransport{ .ctx = &mock, .vtable = &Mock.vtable };
    try std.testing.expectEqual(PdTransportKind.local_sdma, tr.kind());
    try std.testing.expect(tr.capabilities().local_sdma);

    const h1 = try tr.send(&.{.{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 4096 }}, &.{});
    const h2 = try tr.send(&.{.{ .dst_va = 0x6000, .src_va = 0x5000, .nbytes = 8192 }}, &.{});
    const h3 = try tr.send(&.{.{ .dst_va = 0xA000, .src_va = 0x9000, .nbytes = 2048 }}, &.{});

    try std.testing.expectEqual(TransferState.in_flight, try tr.poll(h1));
    try tr.wait(h1);
    try std.testing.expectEqual(TransferState.done, try tr.poll(h1));

    tr.cancel(h2);
    // Double cancel is a safe no-op; wait on cancelled transfer returns explicit error.
    tr.cancel(h2);
    try std.testing.expectEqual(TransferState.cancelled, try tr.poll(h2));
    try std.testing.expectError(error.PdTransportCancelled, tr.wait(h2));

    // Drain settles remaining in-flight transfer without resurrecting cancelled transfer.
    try tr.drain();
    try std.testing.expectEqual(TransferState.done, try tr.poll(h3));
    try std.testing.expectEqual(TransferState.cancelled, try tr.poll(h2));
    try std.testing.expectError(error.PdTransportInvalidHandle, tr.poll(999));

    tr.deinit();
    try std.testing.expect(mock.deinited);
}
