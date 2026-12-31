//! Zero-overhead `comptime` capability / mock seams (`§20`, Blood `needs`/`provide` pattern).
//!
//! Monomorphized interfaces with zero vtable indirection and zero runtime cost in
//! production builds, paired with deterministic in-memory fakes for fast host unit tests:
//!   - `KfdOps` / `FakeKfdOps`: ioctl, GPU mapping leak tracker, and queue doorbell log.
//!   - `SysIoOps` / `FakeSysIoOps`: pread/pwrite/mlock/munlock/stat with fault injection.
//!   - `ClockOps` / `FakeClockOps`: deterministic monotonic clock advancing on demand.
//!   - `NetOps` / `FakeNetOps`: bidirectional in-memory loopback stream with short-I/O simulation.

const std = @import("std");

/// Verifies at comptime that `Impl` declares every required capability symbol.
pub fn assertProvides(comptime Impl: type, comptime interface_name: []const u8, comptime required: []const []const u8) void {
    inline for (required) |decl_name| {
        if (!@hasDecl(Impl, decl_name)) {
            @compileError(interface_name ++ " implementation '" ++ @typeName(Impl) ++ "' is missing required declaration '" ++ decl_name ++ "'");
        }
    }
}

// ---------------------------------------------------------------------------
// 1. KFD / Kernel-driver capability seam
// ---------------------------------------------------------------------------

pub const kfd_ops_required = [_][]const u8{
    "ioctl",
    "mapMemory",
    "unmapMemory",
    "ringDoorbell",
};

pub fn assertKfdOps(comptime Impl: type) void {
    assertProvides(Impl, "KfdOps", &kfd_ops_required);
}

pub const KfdCallKind = enum {
    ioctl,
    map,
    unmap,
    doorbell,
};

pub const KfdCallRecord = struct {
    kind: KfdCallKind,
    id: u64 = 0,
    arg0: u64 = 0,
    arg1: u64 = 0,
};

pub const FakeKfdError = error{
    InvalidMappingSize,
    MappingFaultInjected,
    DuplicateMappingHandle,
    MappingTableFull,
    UnknownMappingHandle,
};

pub const FakeSysIoError = error{
    IoReadFaultInjected,
    IoWriteFaultInjected,
    OutOfBounds,
    PermissionDenied,
    InvalidLength,
    LockTableFull,
};

pub const FakeNetError = error{
    ConnectionClosed,
    BrokenPipe,
    WouldBlock,
};

/// Deterministic in-memory KFD fake tracking active mappings (leak detection),
/// ioctl errno fault injection, doorbell writes, and an ordered call log.
pub fn FakeKfdOps(comptime max_maps: usize, comptime max_log: usize) type {
    return struct {
        const Self = @This();

        pub const Mapping = struct {
            active: bool = false,
            handle: u64 = 0,
            va: u64 = 0,
            size: u64 = 0,
        };

        maps: [max_maps]Mapping = @splat(.{}),
        log: [max_log]KfdCallRecord = undefined,
        log_len: usize = 0,
        total_calls: usize = 0,
        next_ioctl_errno: i32 = 0,
        ioctl_fail_on_call: ?usize = null,
        ioctl_calls: usize = 0,
        fail_map_after: ?usize = null,
        map_calls: usize = 0,
        last_doorbell_queue: u32 = 0,
        last_doorbell_ptr: u64 = 0,

        pub fn init() Self {
            comptime assertKfdOps(Self);
            return .{};
        }

        fn record(self: *Self, rec: KfdCallRecord) void {
            self.total_calls += 1;
            if (self.log_len < max_log) {
                self.log[self.log_len] = rec;
                self.log_len += 1;
            }
        }

        pub fn ioctl(self: *Self, req: u32, arg: usize) i32 {
            self.ioctl_calls += 1;
            self.record(.{ .kind = .ioctl, .id = req, .arg0 = arg });
            if (self.ioctl_fail_on_call) |target| {
                if (self.ioctl_calls == target) return if (self.next_ioctl_errno != 0) self.next_ioctl_errno else -22;
            }
            return self.next_ioctl_errno;
        }

        pub fn mapMemory(self: *Self, handle: u64, va: u64, size: u64) FakeKfdError!void {
            self.map_calls += 1;
            self.record(.{ .kind = .map, .id = handle, .arg0 = va, .arg1 = size });
            if (size == 0) return error.InvalidMappingSize;
            if (self.fail_map_after) |limit| {
                if (self.map_calls > limit) return error.MappingFaultInjected;
            }
            for (&self.maps) |*m| {
                if (m.active and m.handle == handle) return error.DuplicateMappingHandle;
            }
            for (&self.maps) |*m| {
                if (!m.active) {
                    m.* = .{ .active = true, .handle = handle, .va = va, .size = size };
                    return;
                }
            }
            return error.MappingTableFull;
        }

        pub fn unmapMemory(self: *Self, handle: u64) FakeKfdError!void {
            self.record(.{ .kind = .unmap, .id = handle });
            for (&self.maps) |*m| {
                if (m.active and m.handle == handle) {
                    m.* = .{};
                    return;
                }
            }
            return error.UnknownMappingHandle;
        }

        pub fn ringDoorbell(self: *Self, queue_id: u32, write_ptr: u64) void {
            self.last_doorbell_queue = queue_id;
            self.last_doorbell_ptr = write_ptr;
            self.record(.{ .kind = .doorbell, .id = queue_id, .arg0 = write_ptr });
        }

        pub fn leakedMappings(self: *const Self) usize {
            var count: usize = 0;
            for (self.maps) |m| {
                if (m.active) count += 1;
            }
            return count;
        }

        pub fn callLog(self: *const Self) []const KfdCallRecord {
            return self.log[0..self.log_len];
        }
    };
}

// ---------------------------------------------------------------------------
// 2. Host file / mlock syscall capability seam
// ---------------------------------------------------------------------------

pub const sys_io_ops_required = [_][]const u8{
    "pread",
    "pwrite",
    "mlock",
    "munlock",
    "statSize",
};

pub fn assertSysIoOps(comptime Impl: type) void {
    assertProvides(Impl, "SysIoOps", &sys_io_ops_required);
}

pub fn FakeSysIoOps(comptime max_locks: usize) type {
    return struct {
        const Self = @This();

        pub const LockRange = struct {
            active: bool = false,
            addr: usize = 0,
            len: usize = 0,
        };

        backing: []u8,
        locks: [max_locks]LockRange = @splat(.{}),
        pread_calls: usize = 0,
        pwrite_calls: usize = 0,
        fail_pread_on_call: ?usize = null,
        fail_pwrite_on_call: ?usize = null,
        fail_mlock: bool = false,

        pub fn init(backing: []u8) Self {
            comptime assertSysIoOps(Self);
            return .{ .backing = backing };
        }

        pub fn pread(self: *Self, dst: []u8, offset: u64) FakeSysIoError!usize {
            self.pread_calls += 1;
            if (self.fail_pread_on_call) |target| {
                if (self.pread_calls == target) return error.IoReadFaultInjected;
            }
            if (offset >= self.backing.len) return 0;
            const start: usize = @intCast(offset);
            const avail = self.backing.len - start;
            const n = @min(dst.len, avail);
            @memcpy(dst[0..n], self.backing[start .. start + n]);
            return n;
        }

        pub fn pwrite(self: *Self, src: []const u8, offset: u64) FakeSysIoError!usize {
            self.pwrite_calls += 1;
            if (self.fail_pwrite_on_call) |target| {
                if (self.pwrite_calls == target) return error.IoWriteFaultInjected;
            }
            if (offset > self.backing.len) return error.OutOfBounds;
            const start: usize = @intCast(offset);
            if (src.len > self.backing.len - start) return error.OutOfBounds;
            @memcpy(self.backing[start .. start + src.len], src);
            return src.len;
        }

        pub fn mlock(self: *Self, addr: usize, len: usize) FakeSysIoError!void {
            if (self.fail_mlock) return error.PermissionDenied;
            if (len == 0) return error.InvalidLength;
            for (&self.locks) |*lr| {
                if (!lr.active) {
                    lr.* = .{ .active = true, .addr = addr, .len = len };
                    return;
                }
            }
            return error.LockTableFull;
        }

        pub fn munlock(self: *Self, addr: usize, len: usize) void {
            for (&self.locks) |*lr| {
                if (lr.active and lr.addr == addr and lr.len == len) {
                    lr.* = .{};
                    return;
                }
            }
        }

        pub fn statSize(self: *const Self) FakeSysIoError!u64 {
            return self.backing.len;
        }

        pub fn lockedCount(self: *const Self) usize {
            var count: usize = 0;
            for (self.locks) |lr| {
                if (lr.active) count += 1;
            }
            return count;
        }
    };
}

// ---------------------------------------------------------------------------
// 3. Monotonic clock capability seam
// ---------------------------------------------------------------------------

pub const clock_ops_required = [_][]const u8{
    "nowNs",
    "sleepNs",
};

pub fn assertClockOps(comptime Impl: type) void {
    assertProvides(Impl, "ClockOps", &clock_ops_required);
}

pub const FakeClockOps = struct {
    cur_ns: u64 = 0,
    sleep_calls: usize = 0,
    total_slept_ns: u64 = 0,

    pub fn init(start_ns: u64) FakeClockOps {
        comptime assertClockOps(FakeClockOps);
        return .{ .cur_ns = start_ns };
    }

    pub fn advance(self: *FakeClockOps, delta_ns: u64) void {
        self.cur_ns +|= delta_ns;
    }

    pub fn nowNs(self: *const FakeClockOps) u64 {
        return self.cur_ns;
    }

    pub fn sleepNs(self: *FakeClockOps, ns: u64) void {
        self.sleep_calls += 1;
        self.total_slept_ns +|= ns;
        self.cur_ns +|= ns;
    }
};

// ---------------------------------------------------------------------------
// 4. Loopback stream capability seam (for PD / HTTP tests)
// ---------------------------------------------------------------------------

pub const net_ops_required = [_][]const u8{
    "send",
    "recv",
    "close",
};

pub fn assertNetOps(comptime Impl: type) void {
    assertProvides(Impl, "NetOps", &net_ops_required);
}

pub fn FakeNetOps(comptime cap: usize) type {
    return struct {
        const Self = @This();

        buf: [cap]u8 = undefined,
        head: usize = 0,
        len: usize = 0,
        closed: bool = false,
        max_chunk: usize = cap,
        fail_send_after: ?usize = null,
        send_calls: usize = 0,

        pub fn init() Self {
            comptime assertNetOps(Self);
            return .{};
        }

        pub fn send(self: *Self, data: []const u8) FakeNetError!usize {
            if (self.closed) return error.ConnectionClosed;
            self.send_calls += 1;
            if (self.fail_send_after) |limit| {
                if (self.send_calls > limit) return error.BrokenPipe;
            }
            const free = cap - self.len;
            if (free == 0) return error.WouldBlock;
            const n = @min(@min(data.len, self.max_chunk), free);
            for (0..n) |i| {
                self.buf[(self.head + self.len + i) % cap] = data[i];
            }
            self.len += n;
            return n;
        }

        pub fn recv(self: *Self, dst: []u8) FakeNetError!usize {
            if (self.len == 0) {
                return if (self.closed) 0 else error.WouldBlock;
            }
            const n = @min(@min(dst.len, self.max_chunk), self.len);
            for (0..n) |i| {
                dst[i] = self.buf[(self.head + i) % cap];
            }
            self.head = (self.head + n) % cap;
            self.len -= n;
            return n;
        }

        pub fn close(self: *Self) void {
            self.closed = true;
        }
    };
}

// ---------------------------------------------------------------------------
// Generic monomorphized test helpers demonstrating zero-vtable dispatch
// ---------------------------------------------------------------------------

pub fn sendAll(comptime Ops: type, ops: *Ops, data: []const u8) !void {
    comptime assertNetOps(Ops);
    var off: usize = 0;
    while (off < data.len) {
        const n = try ops.send(data[off..]);
        if (n == 0) return error.ConnectionClosed;
        off += n;
    }
}

pub fn waitWithBackoff(
    comptime Clock: type,
    clock: *Clock,
    timeout_ns: u64,
    step_ns: u64,
    ready_after_ns: u64,
) bool {
    comptime assertClockOps(Clock);
    const start = clock.nowNs();
    while (clock.nowNs() - start < ready_after_ns) {
        if (clock.nowNs() - start >= timeout_ns) return false;
        clock.sleepNs(step_ns);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "FakeKfdOps tracks mappings, leaks, doorbells, call log, and ioctl fault injection" {
    var kfd = FakeKfdOps(4, 16).init();
    try kfd.mapMemory(10, 0x1000, 4096);
    try kfd.mapMemory(11, 0x2000, 8192);
    try std.testing.expectEqual(@as(usize, 2), kfd.leakedMappings());
    try std.testing.expectError(error.DuplicateMappingHandle, kfd.mapMemory(10, 0x3000, 4096));
    try std.testing.expectError(error.InvalidMappingSize, kfd.mapMemory(12, 0x4000, 0));

    kfd.fail_map_after = 4;
    try std.testing.expectError(error.MappingFaultInjected, kfd.mapMemory(13, 0x5000, 4096));

    kfd.ioctl_fail_on_call = 2;
    kfd.next_ioctl_errno = 0;
    try std.testing.expectEqual(@as(i32, 0), kfd.ioctl(0xCAFE, 1));
    try std.testing.expectEqual(@as(i32, -22), kfd.ioctl(0xCAFE, 2));

    kfd.ringDoorbell(3, 64);
    try std.testing.expectEqual(@as(u32, 3), kfd.last_doorbell_queue);
    try std.testing.expectEqual(@as(u64, 64), kfd.last_doorbell_ptr);

    try kfd.unmapMemory(10);
    try std.testing.expectEqual(@as(usize, 1), kfd.leakedMappings());
    try std.testing.expectError(error.UnknownMappingHandle, kfd.unmapMemory(10));
    try kfd.unmapMemory(11);
    try std.testing.expectEqual(@as(usize, 0), kfd.leakedMappings());
    try std.testing.expect(kfd.callLog().len >= 8);
}

test "FakeSysIoOps handles pread/pwrite bounds, mlock/munlock, and fault injection" {
    var backing: [32]u8 = @splat(0);
    var sys = FakeSysIoOps(4).init(&backing);

    try std.testing.expectEqual(@as(u64, 32), try sys.statSize());
    try std.testing.expectEqual(@as(usize, 5), try sys.pwrite("hello", 4));
    try std.testing.expectError(error.OutOfBounds, sys.pwrite("toolong", 30));

    var dst: [8]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 5), try sys.pread(dst[0..5], 4));
    try std.testing.expectEqualStrings("hello", dst[0..5]);
    try std.testing.expectEqual(@as(usize, 0), try sys.pread(dst[0..4], 64));

    sys.fail_pread_on_call = 3;
    try std.testing.expectError(error.IoReadFaultInjected, sys.pread(dst[0..4], 0));

    try sys.mlock(0x1000, 4096);
    try std.testing.expectEqual(@as(usize, 1), sys.lockedCount());
    sys.munlock(0x1000, 4096);
    try std.testing.expectEqual(@as(usize, 0), sys.lockedCount());

    sys.fail_mlock = true;
    try std.testing.expectError(error.PermissionDenied, sys.mlock(0x2000, 4096));
}

test "FakeClockOps advances deterministically for timeout/backoff logic" {
    var clk = FakeClockOps.init(1000);
    try std.testing.expect(waitWithBackoff(FakeClockOps, &clk, 500, 100, 250));
    try std.testing.expectEqual(@as(usize, 3), clk.sleep_calls);
    try std.testing.expectEqual(@as(u64, 1300), clk.nowNs());

    var clk2 = FakeClockOps.init(0);
    try std.testing.expect(!waitWithBackoff(FakeClockOps, &clk2, 200, 100, 500));
    try std.testing.expectEqual(@as(usize, 2), clk2.sleep_calls);
    try std.testing.expectEqual(@as(u64, 200), clk2.nowNs());
}

test "FakeNetOps handles short reads/writes, wrap-around, faults, and EOF on close" {
    var net = FakeNetOps(16).init();
    net.max_chunk = 3;

    try sendAll(FakeNetOps(16), &net, "HIX2PD01!");
    var out: [16]u8 = undefined;
    var got: usize = 0;
    while (got < 9) {
        const n = try net.recv(out[got..]);
        try std.testing.expect(n <= 3);
        got += n;
    }
    try std.testing.expectEqualStrings("HIX2PD01!", out[0..9]);
    try std.testing.expectError(error.WouldBlock, net.recv(&out));

    // Wrap-around write + EOF on close.
    try sendAll(FakeNetOps(16), &net, "0123456789");
    got = 0;
    while (got < 10) : (got += try net.recv(out[got..])) {}
    try std.testing.expectEqualStrings("0123456789", out[0..10]);

    net.close();
    try std.testing.expectEqual(@as(usize, 0), try net.recv(&out));
    try std.testing.expectError(error.ConnectionClosed, net.send("x"));

    var net2 = FakeNetOps(8).init();
    net2.fail_send_after = 1;
    try std.testing.expectEqual(@as(usize, 2), try net2.send("ab"));
    try std.testing.expectError(error.BrokenPipe, net2.send("cd"));
}
