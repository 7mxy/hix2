const std = @import("std");
const builtin = @import("builtin");
const pd_registry = @import("../pd/registry.zig");
const http_wire = @import("http_wire.zig");

pub const DEFAULT_MAX_AFFINITY_ENTRIES: usize = 16_384;
pub const DEFAULT_MAX_ACTIVE_CONNS: usize = 256;
pub const DEFAULT_CLIENT_READ_TIMEOUT_MS: u32 = 30_000;
pub const DEFAULT_HEALTH_POLL_TIMEOUT_MS: u32 = 2_000;
pub const DEFAULT_UPSTREAM_CONNECT_TIMEOUT_MS: u32 = 5_000;
pub const DEFAULT_UPSTREAM_IO_TIMEOUT_MS: u32 = 120_000;
pub const DEFAULT_MAX_INFLIGHT_BODY_BYTES: usize = 256 * 1024 * 1024;

const CORS_PREFLIGHT_RESPONSE =
    "HTTP/1.1 204 No Content\r\n" ++
    http_wire.CORS_HEADERS ++
    "Content-Length: 0\r\n" ++
    "Connection: close\r\n\r\n";

pub const RouterConfig = struct {
    host: []const u8 = "0.0.0.0",
    port: u16 = 8000,
    workers: []const http_wire.WorkerSpec,
    pd_threshold_tokens: u64 = 32_768,
    max_prefill_queue_tokens: u64 = 262_144,
    max_decode_itl_p95_ms: f32 = 0.0,
    health_poll_interval_ms: u64 = 500,
    /// Socket read/write timeout for `/health` probes (0 disables).
    health_poll_timeout_ms: u32 = DEFAULT_HEALTH_POLL_TIMEOUT_MS,
    /// Connect timeout for upstream worker data/control requests (0 disables).
    upstream_connect_timeout_ms: u32 = DEFAULT_UPSTREAM_CONNECT_TIMEOUT_MS,
    /// Idle read/write timeout for upstream worker requests/SSE streams (0 disables).
    upstream_io_timeout_ms: u32 = DEFAULT_UPSTREAM_IO_TIMEOUT_MS,
    max_body_bytes: usize = http_wire.MAX_BODY_BYTES,
    /// Aggregate in-flight request-body memory budget across all connections.
    max_inflight_body_bytes: usize = DEFAULT_MAX_INFLIGHT_BODY_BYTES,
    /// Upper bound on retained `cache_key` and `prefix_hash` affinity entries per map.
    max_affinity_entries: usize = DEFAULT_MAX_AFFINITY_ENTRIES,
    /// Maximum concurrent client handler threads accepted by the router.
    max_active_conns: usize = DEFAULT_MAX_ACTIVE_CONNS,
    /// Socket receive timeout applied to accepted client sockets (0 disables).
    client_read_timeout_ms: u32 = DEFAULT_CLIENT_READ_TIMEOUT_MS,
};

fn setSocketReadTimeout(stream: std.Io.net.Stream, timeout_ms: u32) void {
    const fd = stream.socket.handle;
    if (comptime builtin.os.tag == .linux) {
        const tv = std.os.linux.timeval{
            .sec = @intCast(timeout_ms / 1000),
            .usec = @intCast((timeout_ms % 1000) * 1000),
        };
        _ = std.os.linux.setsockopt(fd, std.os.linux.SOL.SOCKET, std.os.linux.SO.RCVTIMEO, std.mem.asBytes(&tv), @sizeOf(std.os.linux.timeval));
    } else if (comptime builtin.os.tag == .windows) {
        const ms: u32 = timeout_ms;
        _ = WinSock.setsockopt(@intFromPtr(fd), WinSock.SOL_SOCKET, WinSock.SO_RCVTIMEO, std.mem.asBytes(&ms).ptr, @sizeOf(u32));
    } else {
        const tv = std.c.timeval{
            .sec = @intCast(timeout_ms / 1000),
            .usec = @intCast((timeout_ms % 1000) * 1000),
        };
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, std.mem.asBytes(&tv), @sizeOf(std.c.timeval));
    }
}

fn setSocketWriteTimeout(stream: std.Io.net.Stream, timeout_ms: u32) void {
    const fd = stream.socket.handle;
    if (comptime builtin.os.tag == .linux) {
        const tv = std.os.linux.timeval{
            .sec = @intCast(timeout_ms / 1000),
            .usec = @intCast((timeout_ms % 1000) * 1000),
        };
        _ = std.os.linux.setsockopt(fd, std.os.linux.SOL.SOCKET, std.os.linux.SO.SNDTIMEO, std.mem.asBytes(&tv), @sizeOf(std.os.linux.timeval));
    } else if (comptime builtin.os.tag == .windows) {
        const ms: u32 = timeout_ms;
        _ = WinSock.setsockopt(@intFromPtr(fd), WinSock.SOL_SOCKET, WinSock.SO_SNDTIMEO, std.mem.asBytes(&ms).ptr, @sizeOf(u32));
    } else {
        const tv = std.c.timeval{
            .sec = @intCast(timeout_ms / 1000),
            .usec = @intCast((timeout_ms % 1000) * 1000),
        };
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, std.mem.asBytes(&tv), @sizeOf(std.c.timeval));
    }
}

pub const RouterStats = struct {
    requests_total: std.atomic.Value(u64) = .init(0),
    requests_local: std.atomic.Value(u64) = .init(0),
    requests_disaggregated: std.atomic.Value(u64) = .init(0),
    requests_fallback_local: std.atomic.Value(u64) = .init(0),
    requests_warm_affinity: std.atomic.Value(u64) = .init(0),
    requests_aborted_disconnect: std.atomic.Value(u64) = .init(0),
    health_polls_total: std.atomic.Value(u64) = .init(0),
    health_poll_errors: std.atomic.Value(u64) = .init(0),
};

const WorkerMeta = struct {
    id: u32,
    spec: http_wire.WorkerSpec,
    /// Optional advertised model ID from `/health` (`"model_id"` or `"model"`).
    model_id: ?[]u8 = null,
    /// Optional advertised direct P->D ingest `host:port` (defaults to worker `host:port`).
    pd_ingest_addr: []u8 = &.{},
    pd_ingest_owned: bool = false,
    /// True only when `/health` explicitly advertises `"pd_prefill": true` or `"pd_ingest_addr"`.
    pd_capable: bool = false,
    /// True only when `/health` explicitly advertises `"accept_prompt_cache_key": true`.
    accept_prompt_cache_key: bool = false,
    /// True only when `/health` explicitly reports `model_fingerprint`,
    /// `quant_kind`, `kv_dtype`, `tp_size`, and `steer_salt`.
    compat_known: bool = false,
    /// Router-tracked active in-flight requests so workers omitting load fields still load-balance.
    local_inflight: u32 = 0,
    /// Last `active_seqs` reported by the worker's `/health` endpoint.
    reported_active_seqs: u32 = 0,
};

fn defaultCaps() pd_registry.WorkerCapabilities {
    return .{
        // Treat omitted `max_seq_len` as unknown (unbounded) rather than guessing 256K;
        // built-in `hix2 serve` and PD-aware workers report their exact `max_seq_len`.
        .max_seq_len = std.math.maxInt(u64),
        .supports_vision = false,
        .kv_dtype = 0,
        .tp_size = 1,
        .quant_kind = 0,
        .model_fingerprint = @splat(0),
    };
}

fn defaultHealth() pd_registry.WorkerHealth {
    return .{
        .healthy = false,
        .active_seqs = 0,
        .queued_prefill_tokens = 0,
        .free_kv_bytes = std.math.maxInt(u64) / 2,
        .ewma_itl_p95_ms = 0.0,
    };
}

fn connectIpWithTimeoutPosix(addr: std.Io.net.IpAddress, timeout_ms: u32) !std.Io.net.Stream {
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        const af: u32 = switch (addr) {
            .ip4 => linux.AF.INET,
            .ip6 => linux.AF.INET6,
        };
        const fd_rc = linux.socket(af, linux.SOCK.STREAM | linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
        if (linux.errno(fd_rc) != .SUCCESS) return error.ConnectFailed;
        const fd: linux.fd_t = @intCast(fd_rc);
        errdefer _ = linux.close(fd);

        var conn_rc: usize = undefined;
        switch (addr) {
            .ip4 => |ip4| {
                var sa = linux.sockaddr.in{
                    .family = linux.AF.INET,
                    .port = std.mem.nativeToBig(u16, ip4.port),
                    .addr = @bitCast(ip4.bytes),
                };
                conn_rc = linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in));
            },
            .ip6 => |ip6| {
                var sa = linux.sockaddr.in6{
                    .family = linux.AF.INET6,
                    .port = std.mem.nativeToBig(u16, ip6.port),
                    .flowinfo = ip6.flow,
                    .addr = ip6.bytes,
                    .scope_id = ip6.interface.index,
                };
                conn_rc = linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in6));
            },
        }
        const cerr = linux.errno(conn_rc);
        if (cerr != .SUCCESS and cerr != .INPROGRESS) return error.ConnectFailed;
        if (cerr == .INPROGRESS) {
            var pfd = [_]linux.pollfd{.{ .fd = fd, .events = linux.POLL.OUT, .revents = 0 }};
            const prc = linux.poll(&pfd, 1, @intCast(@min(timeout_ms, @as(u32, std.math.maxInt(i32)))));
            if (linux.errno(prc) != .SUCCESS or prc == 0) return error.ConnectTimeout;
            var so_err: c_int = 0;
            var so_len: linux.socklen_t = @sizeOf(c_int);
            const grc = linux.getsockopt(fd, linux.SOL.SOCKET, linux.SO.ERROR, std.mem.asBytes(&so_err), &so_len);
            if (linux.errno(grc) != .SUCCESS or so_err != 0) return error.ConnectFailed;
        }
        const flags = linux.fcntl(fd, linux.F.GETFL, 0);
        if (linux.errno(flags) == .SUCCESS) {
            const nonblock: usize = @bitCast(@as(isize, @as(i32, @bitCast(linux.O{ .NONBLOCK = true }))));
            _ = linux.fcntl(fd, linux.F.SETFL, flags & ~nonblock);
        }
        return .{ .socket = .{ .handle = fd, .address = addr } };
    } else if (comptime builtin.os.tag != .windows) {
        const af: u32 = switch (addr) {
            .ip4 => std.c.AF.INET,
            .ip6 => std.c.AF.INET6,
        };
        const fd = std.c.socket(af, std.c.SOCK.STREAM, std.c.IPPROTO.TCP);
        if (fd < 0) return error.ConnectFailed;
        errdefer _ = std.c.close(fd);

        const orig_flags = std.c.fcntl(fd, std.c.F.GETFL);
        if (orig_flags >= 0) {
            const nb: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
            _ = std.c.fcntl(fd, std.c.F.SETFL, orig_flags | nb);
        }

        const conn_rc = switch (addr) {
            .ip4 => |ip4| blk: {
                var sa = std.c.sockaddr.in{
                    .family = std.c.AF.INET,
                    .port = std.mem.nativeToBig(u16, ip4.port),
                    .addr = @bitCast(ip4.bytes),
                };
                break :blk std.c.connect(fd, @ptrCast(&sa), @sizeOf(std.c.sockaddr.in));
            },
            .ip6 => |ip6| blk: {
                var sa = std.c.sockaddr.in6{
                    .family = std.c.AF.INET6,
                    .port = std.mem.nativeToBig(u16, ip6.port),
                    .flowinfo = ip6.flow,
                    .addr = ip6.bytes,
                    .scope_id = ip6.interface.index,
                };
                break :blk std.c.connect(fd, @ptrCast(&sa), @sizeOf(std.c.sockaddr.in6));
            },
        };
        if (conn_rc < 0) {
            const cerr = std.c.errno(conn_rc);
            if (cerr != .INPROGRESS) return error.ConnectFailed;
            var pfd = [_]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.OUT, .revents = 0 }};
            const prc = std.c.poll(&pfd, 1, @intCast(@min(timeout_ms, @as(u32, std.math.maxInt(i32)))));
            if (prc <= 0) return error.ConnectTimeout;
            var so_err: c_int = 0;
            var so_len: std.c.socklen_t = @sizeOf(c_int);
            if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.ERROR, std.mem.asBytes(&so_err), &so_len) != 0 or so_err != 0) {
                return error.ConnectFailed;
            }
        }
        if (orig_flags >= 0) {
            _ = std.c.fcntl(fd, std.c.F.SETFL, orig_flags);
        }
        return .{ .socket = .{ .handle = fd, .address = addr } };
    } else {
        return error.ConnectFailed;
    }
}

fn connectTcpHostPortTimeout(io: std.Io, host: []const u8, port: u16, timeout_ms: u32) !std.Io.net.Stream {
    const resolved_host = if (std.ascii.eqlIgnoreCase(host, "localhost")) "127.0.0.1" else host;
    const addr = std.Io.net.IpAddress.parse(resolved_host, port) catch {
        const hn = try std.Io.net.HostName.init(host);
        var qbuf: [16]std.Io.net.HostName.LookupResult = undefined;
        var q = std.Io.Queue(std.Io.net.HostName.LookupResult).init(&qbuf);
        try hn.lookup(io, &q, .{ .port = port });
        var last_err: anyerror = error.ConnectFailed;
        while (q.getOne(io)) |item| {
            switch (item) {
                .address => |cand| {
                    const stream = if (timeout_ms > 0 and comptime builtin.os.tag != .windows)
                        connectIpWithTimeoutPosix(cand, timeout_ms)
                    else
                        cand.connect(io, .{ .mode = .stream });
                    return stream catch |err| {
                        last_err = err;
                        continue;
                    };
                },
                .canonical_name => {},
            }
        } else |_| {}
        return last_err;
    };
    if (timeout_ms > 0 and comptime builtin.os.tag != .windows) {
        return try connectIpWithTimeoutPosix(addr, timeout_ms);
    }
    return try addr.connect(io, .{ .mode = .stream });
}

const WinSock = if (builtin.os.tag == .windows) struct {
    const AF_INET: c_int = 2;
    const AF_INET6: c_int = 23;
    const SOCK_STREAM: c_int = 1;
    const IPPROTO_TCP: c_int = 6;
    const SOL_SOCKET: c_int = 0xffff;
    const SO_ERROR: c_int = 0x1007;
    const SO_SNDTIMEO: c_int = 0x1005;
    const SO_RCVTIMEO: c_int = 0x1006;
    const SD_BOTH: c_int = 2;
    const FIONBIO: c_long = @bitCast(@as(u32, 0x8004667e));
    const WSAEWOULDBLOCK: c_int = 10035;
    const INVALID_SOCKET: usize = std.math.maxInt(usize);

    const FdSet = extern struct {
        fd_count: u32,
        fd_array: [64]usize,
    };
    const TimeVal = extern struct {
        tv_sec: i32,
        tv_usec: i32,
    };
    const SockAddrIn = extern struct {
        family: u16,
        port: u16,
        addr: u32,
        zero: [8]u8 = @splat(0),
    };
    const SockAddrIn6 = extern struct {
        family: u16,
        port: u16,
        flowinfo: u32,
        addr: [16]u8,
        scope_id: u32,
    };

    var wsa_once: std.atomic.Value(bool) = .init(false);

    extern "ws2_32" fn WSAStartup(version: u16, data: [*]u8) callconv(.winapi) c_int;
    extern "ws2_32" fn socket(af: c_int, sock_type: c_int, protocol: c_int) callconv(.winapi) usize;
    extern "ws2_32" fn ioctlsocket(s: usize, cmd: c_long, argp: *u32) callconv(.winapi) c_int;
    extern "ws2_32" fn connect(s: usize, name: *const anyopaque, namelen: c_int) callconv(.winapi) c_int;
    extern "ws2_32" fn select(nfds: c_int, readfds: ?*FdSet, writefds: ?*FdSet, exceptfds: ?*FdSet, timeout: ?*const TimeVal) callconv(.winapi) c_int;
    extern "ws2_32" fn getsockopt(s: usize, level: c_int, optname: c_int, optval: [*]u8, optlen: *c_int) callconv(.winapi) c_int;
    extern "ws2_32" fn setsockopt(s: usize, level: c_int, optname: c_int, optval: [*]const u8, optlen: c_int) callconv(.winapi) c_int;
    extern "ws2_32" fn WSAGetLastError() callconv(.winapi) c_int;
    extern "ws2_32" fn send(s: usize, buf: [*]const u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
    extern "ws2_32" fn recv(s: usize, buf: [*]u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
    extern "ws2_32" fn shutdown(s: usize, how: c_int) callconv(.winapi) c_int;
    extern "ws2_32" fn closesocket(s: usize) callconv(.winapi) c_int;

    fn ensureInit() void {
        if (!wsa_once.load(.acquire)) {
            var data: [512]u8 = @splat(0);
            _ = WSAStartup(0x0202, &data);
            wsa_once.store(true, .release);
        }
    }

    fn connectIpTimeout(addr: std.Io.net.IpAddress, timeout_ms: u32) !usize {
        ensureInit();
        const af: c_int = switch (addr) {
            .ip4 => AF_INET,
            .ip6 => AF_INET6,
        };
        const sock = socket(af, SOCK_STREAM, IPPROTO_TCP);
        if (sock == INVALID_SOCKET) return error.ConnectFailed;
        errdefer _ = closesocket(sock);

        var nonblock: u32 = if (timeout_ms > 0) 1 else 0;
        if (timeout_ms > 0) {
            _ = ioctlsocket(sock, FIONBIO, &nonblock);
        }
        const crc = switch (addr) {
            .ip4 => |ip4| blk: {
                var sa = SockAddrIn{
                    .family = @intCast(AF_INET),
                    .port = std.mem.nativeToBig(u16, ip4.port),
                    .addr = @bitCast(ip4.bytes),
                };
                break :blk connect(sock, @ptrCast(&sa), @sizeOf(SockAddrIn));
            },
            .ip6 => |ip6| blk: {
                var sa = SockAddrIn6{
                    .family = @intCast(AF_INET6),
                    .port = std.mem.nativeToBig(u16, ip6.port),
                    .flowinfo = ip6.flow,
                    .addr = ip6.bytes,
                    .scope_id = ip6.interface.index,
                };
                break :blk connect(sock, @ptrCast(&sa), @sizeOf(SockAddrIn6));
            },
        };
        if (crc != 0) {
            if (timeout_ms == 0 or WSAGetLastError() != WSAEWOULDBLOCK) {
                return error.ConnectFailed;
            }
            var write_fds = FdSet{ .fd_count = 1, .fd_array = @splat(0) };
            var except_fds = FdSet{ .fd_count = 1, .fd_array = @splat(0) };
            write_fds.fd_array[0] = sock;
            except_fds.fd_array[0] = sock;
            const tv = TimeVal{
                .tv_sec = @intCast(timeout_ms / 1000),
                .tv_usec = @intCast((timeout_ms % 1000) * 1000),
            };
            const src = select(0, null, &write_fds, &except_fds, &tv);
            if (src <= 0) return error.ConnectTimeout;
            if (except_fds.fd_count > 0) return error.ConnectFailed;
            var so_err: c_int = 0;
            var so_len: c_int = @sizeOf(c_int);
            if (getsockopt(sock, SOL_SOCKET, SO_ERROR, std.mem.asBytes(&so_err).ptr, &so_len) != 0 or so_err != 0) {
                return error.ConnectFailed;
            }
        }
        if (timeout_ms > 0) {
            nonblock = 0;
            _ = ioctlsocket(sock, FIONBIO, &nonblock);
        }
        return sock;
    }
} else struct {};

/// Cross-platform upstream TCP connection wrapper.
/// Uses `std.Io.net.Stream` on Linux/POSIX and raw Winsock2 `SOCKET` on Windows
/// so bounded non-blocking connect (`select`) and `SO_RCVTIMEO`/`SO_SNDTIMEO`
/// work identically across both platforms without hitting Zig 0.17.1's `netConnectIp` TODO panic.
const UpstreamConn = if (builtin.os.tag == .windows) struct {
    sock: usize,

    fn setTimeouts(self: @This(), read_ms: u32, write_ms: u32) void {
        const rms: u32 = read_ms;
        const wms: u32 = write_ms;
        _ = WinSock.setsockopt(self.sock, WinSock.SOL_SOCKET, WinSock.SO_RCVTIMEO, std.mem.asBytes(&rms).ptr, @sizeOf(u32));
        _ = WinSock.setsockopt(self.sock, WinSock.SOL_SOCKET, WinSock.SO_SNDTIMEO, std.mem.asBytes(&wms).ptr, @sizeOf(u32));
    }

    fn writeAll(self: @This(), _: std.Io, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            const chunk: c_int = @intCast(@min(bytes.len - off, @as(usize, std.math.maxInt(c_int))));
            const n = WinSock.send(self.sock, bytes.ptr + off, chunk, 0);
            if (n <= 0) return error.WriteFailed;
            off += @intCast(n);
        }
    }

    fn readSome(self: @This(), _: std.Io, buf: []u8) !usize {
        const cap: c_int = @intCast(@min(buf.len, @as(usize, std.math.maxInt(c_int))));
        const n = WinSock.recv(self.sock, buf.ptr, cap, 0);
        if (n < 0) return error.ReadFailed;
        return @intCast(n);
    }

    fn shutdownBoth(self: @This(), _: std.Io) void {
        _ = WinSock.shutdown(self.sock, WinSock.SD_BOTH);
    }

    fn close(self: @This(), _: std.Io) void {
        _ = WinSock.closesocket(self.sock);
    }
} else struct {
    stream: std.Io.net.Stream,

    fn setTimeouts(self: @This(), read_ms: u32, write_ms: u32) void {
        setSocketReadTimeout(self.stream, read_ms);
        setSocketWriteTimeout(self.stream, write_ms);
    }

    fn writeAll(self: @This(), io: std.Io, bytes: []const u8) !void {
        try writeStreamAll(self.stream, io, bytes);
    }

    fn readSome(self: @This(), io: std.Io, buf: []u8) !usize {
        return try readStreamSome(self.stream, io, buf);
    }

    fn shutdownBoth(self: @This(), io: std.Io) void {
        self.stream.shutdown(io, .both) catch {};
    }

    fn close(self: @This(), io: std.Io) void {
        self.stream.close(io);
    }
};

const MAX_CONCURRENT_DNS_LOOKUPS: usize = 64;

const DnsLookupState = struct {
    io: std.Io,
    host_buf: [256]u8 = undefined,
    host_len: usize = 0,
    port: u16,
    slot_idx: usize = 0,
    addrs: [16]std.Io.net.IpAddress = undefined,
    count: usize = 0,
    err: ?anyerror = null,
    done: std.atomic.Value(bool) = .init(false),
    refs: std.atomic.Value(usize) = .init(2),

    fn release(st: *@This()) void {
        if (st.refs.fetchSub(1, .acq_rel) == 1) {
            std.heap.page_allocator.destroy(st);
        }
    }

    fn run(st: *@This()) void {
        defer {
            // Remove from table before dropping thread ref so no new waiter can
            // acquire a pointer after refcount reaches zero.
            dns_mu.lockUncancelable(st.io);
            if (dns_slots[st.slot_idx] == st) {
                dns_slots[st.slot_idx] = null;
            }
            dns_mu.unlock(st.io);
            st.done.store(true, .release);
            st.release();
        }
        const hn = std.Io.net.HostName.init(st.host_buf[0..st.host_len]) catch |e| {
            st.err = e;
            return;
        };
        var qbuf: [16]std.Io.net.HostName.LookupResult = undefined;
        var q = std.Io.Queue(std.Io.net.HostName.LookupResult).init(&qbuf);
        hn.lookup(st.io, &q, .{ .port = st.port }) catch |e| {
            st.err = e;
            return;
        };
        while (q.getOne(st.io)) |item| {
            switch (item) {
                .address => |cand| {
                    if (st.count < st.addrs.len) {
                        st.addrs[st.count] = cand;
                        st.count += 1;
                    }
                },
                .canonical_name => {},
            }
        } else |_| {}
    }
};

var dns_mu: std.Io.Mutex = .init;
var dns_slots: [MAX_CONCURRENT_DNS_LOOKUPS]?*DnsLookupState = @splat(null);

fn lookupHostBounded(
    io: std.Io,
    host: []const u8,
    port: u16,
    deadline_ms: u64,
    out_addrs: *[16]std.Io.net.IpAddress,
) !usize {
    if (deadline_ms == 0) {
        const hn = try std.Io.net.HostName.init(host);
        var qbuf: [16]std.Io.net.HostName.LookupResult = undefined;
        var q = std.Io.Queue(std.Io.net.HostName.LookupResult).init(&qbuf);
        try hn.lookup(io, &q, .{ .port = port });
        var count: usize = 0;
        while (q.getOne(io)) |item| {
            switch (item) {
                .address => |cand| {
                    if (count < out_addrs.len) {
                        out_addrs[count] = cand;
                        count += 1;
                    }
                },
                .canonical_name => {},
            }
        } else |_| {}
        return count;
    }

    if (nowMonotonicMs() >= deadline_ms) return error.ConnectTimeout;
    if (host.len > 255) return error.NameTooLong;

    // Deduplicate in-flight lookups by (host, port) and cap total concurrent
    // resolver threads so slow/hung DNS never spawns unbounded threads.
    var st_ptr: ?*DnsLookupState = null;
    var spawned_new = false;
    dns_mu.lockUncancelable(io);
    var free_idx: ?usize = null;
    for (dns_slots, 0..) |slot_opt, idx| {
        if (slot_opt) |existing| {
            if (existing.port == port and
                existing.host_len == host.len and
                std.ascii.eqlIgnoreCase(existing.host_buf[0..existing.host_len], host))
            {
                _ = existing.refs.fetchAdd(1, .acq_rel);
                st_ptr = existing;
                break;
            }
        } else if (free_idx == null) {
            free_idx = idx;
        }
    }
    if (st_ptr == null) {
        const sidx = free_idx orelse {
            dns_mu.unlock(io);
            return error.ConnectTimeout;
        };
        const created = std.heap.page_allocator.create(DnsLookupState) catch |err| {
            dns_mu.unlock(io);
            return err;
        };
        created.* = .{ .io = io, .port = port, .slot_idx = sidx };
        @memcpy(created.host_buf[0..host.len], host);
        created.host_len = host.len;
        dns_slots[sidx] = created;
        st_ptr = created;
        spawned_new = true;
    }
    dns_mu.unlock(io);

    const st = st_ptr.?;
    defer st.release();

    if (spawned_new) {
        const thr = std.Thread.spawn(.{}, DnsLookupState.run, .{st}) catch |err| {
            dns_mu.lockUncancelable(io);
            if (dns_slots[st.slot_idx] == st) {
                dns_slots[st.slot_idx] = null;
            }
            dns_mu.unlock(io);
            st.release();
            return err;
        };
        thr.detach();
    }

    while (!st.done.load(.acquire)) {
        const now = nowMonotonicMs();
        if (now >= deadline_ms) return error.ConnectTimeout;
        const step_ms: u64 = @min(@as(u64, 5), deadline_ms - now);
        std.Io.sleep(io, .fromMilliseconds(@intCast(@max(@as(u64, 1), step_ms))), .awake) catch return error.ConnectTimeout;
    }
    if (st.err) |e| return e;
    @memcpy(out_addrs[0..st.count], st.addrs[0..st.count]);
    return st.count;
}

fn connectUpstreamTimeout(
    io: std.Io,
    host: []const u8,
    port: u16,
    connect_timeout_ms: u32,
    io_timeout_ms: u32,
) !UpstreamConn {
    const resolved_host = if (std.ascii.eqlIgnoreCase(host, "localhost")) "127.0.0.1" else host;
    const deadline_ms: u64 = if (connect_timeout_ms > 0) nowMonotonicMs() + connect_timeout_ms else 0;
    const conn: UpstreamConn = blk: {
        const addr = std.Io.net.IpAddress.parse(resolved_host, port) catch {
            var addrs: [16]std.Io.net.IpAddress = undefined;
            const n_addrs = try lookupHostBounded(io, host, port, deadline_ms, &addrs);
            var last_err: anyerror = error.ConnectFailed;
            for (addrs[0..n_addrs]) |cand| {
                const rem_ms: u32 = if (deadline_ms > 0) rem_blk: {
                    const now = nowMonotonicMs();
                    if (now >= deadline_ms) return error.ConnectTimeout;
                    break :rem_blk @intCast(@min(deadline_ms - now, @as(u64, std.math.maxInt(u32))));
                } else 0;
                if (comptime builtin.os.tag == .windows) {
                    const s = WinSock.connectIpTimeout(cand, rem_ms) catch |err| {
                        last_err = err;
                        continue;
                    };
                    break :blk .{ .sock = s };
                } else {
                    const st = (if (rem_ms > 0)
                        connectIpWithTimeoutPosix(cand, rem_ms)
                    else
                        cand.connect(io, .{ .mode = .stream })) catch |err| {
                        last_err = err;
                        continue;
                    };
                    break :blk .{ .stream = st };
                }
            }
            return last_err;
        };
        if (comptime builtin.os.tag == .windows) {
            break :blk .{ .sock = try WinSock.connectIpTimeout(addr, connect_timeout_ms) };
        } else {
            const st = if (connect_timeout_ms > 0)
                try connectIpWithTimeoutPosix(addr, connect_timeout_ms)
            else
                try addr.connect(io, .{ .mode = .stream });
            break :blk .{ .stream = st };
        }
    };
    conn.setTimeouts(io_timeout_ms, io_timeout_ms);
    return conn;
}

fn connectTcpHostPort(io: std.Io, host: []const u8, port: u16) !std.Io.net.Stream {
    return try connectTcpHostPortTimeout(io, host, port, 0);
}

fn writeStreamAll(stream: std.Io.net.Stream, io: std.Io, bytes: []const u8) !void {
    var wbuf: [4096]u8 = undefined;
    var w = stream.writer(io, &wbuf);
    try w.interface.writeAll(bytes);
    try w.interface.flush();
}

fn readStreamSome(stream: std.Io.net.Stream, io: std.Io, buf: []u8) !usize {
    var iov = [_][]u8{buf};
    return try stream.read(io, &iov);
}

fn nowMonotonicMs() u64 {
    if (comptime builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(@max(@as(i64, 0), ts.sec))) * 1000 + @as(u64, @intCast(@max(@as(i64, 0), ts.nsec))) / 1_000_000;
    } else if (comptime builtin.os.tag == .windows) {
        const Kernel32 = struct {
            extern "kernel32" fn GetTickCount64() callconv(.winapi) u64;
        };
        return Kernel32.GetTickCount64();
    } else {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(u64, @intCast(@max(@as(i64, 0), ts.sec))) * 1000 + @as(u64, @intCast(@max(@as(i64, 0), ts.nsec))) / 1_000_000;
    }
}

const HttpRequestData = struct {
    raw: []u8,
    parsed: http_wire.ParsedHttpRequest,
    body: []u8,
    body_owned: bool,
    reserved_bytes: usize = 0,
};

fn reserveInflightBudget(counter: *std.atomic.Value(u64), limit: usize, add: usize) bool {
    if (add == 0) return true;
    const lim: u64 = limit;
    var cur = counter.load(.monotonic);
    while (true) {
        const next = std.math.add(u64, cur, add) catch return false;
        if (next > lim) return false;
        if (counter.cmpxchgWeak(cur, next, .acq_rel, .monotonic)) |actual| {
            cur = actual;
            continue;
        }
        return true;
    }
}

fn readFullHttpRequest(
    allocator: std.mem.Allocator,
    stream: std.Io.net.Stream,
    io: std.Io,
    max_body_bytes: usize,
) !HttpRequestData {
    return try readFullHttpRequestWithBudget(allocator, stream, io, max_body_bytes, 0, null, std.math.maxInt(usize));
}

fn readFullHttpRequestWithBudget(
    allocator: std.mem.Allocator,
    stream: std.Io.net.Stream,
    io: std.Io,
    max_body_bytes: usize,
    timeout_ms: u32,
    inflight_counter: ?*std.atomic.Value(u64),
    max_inflight_bytes: usize,
) !HttpRequestData {
    const deadline_ms: u64 = if (timeout_ms > 0) nowMonotonicMs() + timeout_ms else 0;
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    var reserved: usize = 0;
    errdefer if (reserved > 0) {
        if (inflight_counter) |ctr| _ = ctr.fetchSub(reserved, .release);
    };
    var tmp: [4096]u8 = undefined;
    var parsed_opt: ?http_wire.ParsedHttpRequest = null;
    var chunked_dec = http_wire.ChunkedDecoder{};
    defer chunked_dec.deinit(allocator);

    while (true) {
        if (parsed_opt == null) {
            if (try http_wire.parseRequestHeaders(buf.items)) |pr| {
                parsed_opt = pr;
                if (pr.chunked) {
                    const init_raw = buf.items.len - pr.header_end;
                    if (init_raw > max_body_bytes) return error.BodyTooLarge;
                    if (init_raw > 0) {
                        if (inflight_counter) |ctr| {
                            const need_res = std.math.mul(usize, init_raw, 2) catch return error.InflightBodyBudgetExceeded;
                            if (!reserveInflightBudget(ctr, max_inflight_bytes, need_res)) {
                                return error.InflightBodyBudgetExceeded;
                            }
                            reserved += need_res;
                        }
                    }
                } else if (pr.content_length) |cl| {
                    if (cl > max_body_bytes) return error.BodyTooLarge;
                    if (inflight_counter) |ctr| {
                        if (!reserveInflightBudget(ctr, max_inflight_bytes, cl)) {
                            return error.InflightBodyBudgetExceeded;
                        }
                        reserved = cl;
                    }
                }
                if (pr.expect_continue) {
                    const need_body = pr.chunked or (pr.content_length orelse 0) > buf.items.len - pr.header_end;
                    if (need_body) {
                        writeStreamAll(stream, io, "HTTP/1.1 100 Continue\r\n\r\n") catch return error.UnexpectedEof;
                    }
                }
            } else if (buf.items.len > http_wire.MAX_HEADER_BYTES) {
                return error.HeadersTooLarge;
            }
        }
        if (parsed_opt) |pr| {
            if (pr.chunked) {
                const raw_body_len = buf.items.len - pr.header_end;
                if (raw_body_len > max_body_bytes) return error.BodyTooLarge;
                if (try chunked_dec.advance(allocator, buf.items[pr.header_end..])) {
                    const decoded = try chunked_dec.toOwnedSlice(allocator);
                    errdefer allocator.free(decoded);
                    buf.shrinkAndFree(allocator, pr.header_end);
                    const raw = try buf.toOwnedSlice(allocator);
                    const final_parsed = (try http_wire.parseRequestHeaders(raw)) orelse return error.InvalidHttpRequest;
                    if (inflight_counter) |ctr| {
                        if (reserved > decoded.len) {
                            _ = ctr.fetchSub(reserved - decoded.len, .release);
                            reserved = decoded.len;
                        }
                    }
                    return .{ .raw = raw, .parsed = final_parsed, .body = decoded, .body_owned = true, .reserved_bytes = reserved };
                }
            } else {
                const need = pr.content_length orelse 0;
                if (buf.items.len >= pr.header_end + need) {
                    const raw = try buf.toOwnedSlice(allocator);
                    const final_parsed = (try http_wire.parseRequestHeaders(raw)) orelse return error.InvalidHttpRequest;
                    return .{
                        .raw = raw,
                        .parsed = final_parsed,
                        .body = raw[final_parsed.header_end .. final_parsed.header_end + need],
                        .body_owned = false,
                        .reserved_bytes = reserved,
                    };
                }
            }
        }

        if (deadline_ms > 0) {
            const now = nowMonotonicMs();
            if (now >= deadline_ms) return error.RequestReadTimeout;
            const rem: u32 = @intCast(@min(deadline_ms - now, @as(u64, std.math.maxInt(u32))));
            setSocketReadTimeout(stream, @max(@as(u32, 1), rem));
        }
        const n = readStreamSome(stream, io, &tmp) catch |err| {
            if (std.mem.eql(u8, @errorName(err), "WouldBlock") or
                std.mem.eql(u8, @errorName(err), "Timeout"))
            {
                return error.RequestReadTimeout;
            }
            return err;
        };
        if (n == 0) return error.UnexpectedEof;
        if (parsed_opt) |pr| {
            if (pr.chunked) {
                const raw_after = std.math.add(usize, buf.items.len - pr.header_end, n) catch return error.BodyTooLarge;
                if (raw_after > max_body_bytes) return error.BodyTooLarge;
                if (inflight_counter) |ctr| {
                    // Reserve 2x raw bytes while chunked body is read/decoded so peak
                    // coexistence of `buf` and `ChunkedDecoder.out` stays within budget.
                    const need_res = std.math.mul(usize, n, 2) catch return error.InflightBodyBudgetExceeded;
                    if (!reserveInflightBudget(ctr, max_inflight_bytes, need_res)) {
                        return error.InflightBodyBudgetExceeded;
                    }
                    reserved += need_res;
                }
            }
        }
        try buf.appendSlice(allocator, tmp[0..n]);
    }
}

const HttpResponseBody = struct {
    status_code: u16,
    body: []u8,
};

fn readFullHttpResponseFrom(
    allocator: std.mem.Allocator,
    upstream: anytype,
    io: std.Io,
    max_body_bytes: usize,
) !HttpResponseBody {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    var tmp: [4096]u8 = undefined;
    var parsed_opt: ?http_wire.ParsedHttpResponse = null;
    var chunked_dec = http_wire.ChunkedDecoder{};
    defer chunked_dec.deinit(allocator);

    while (true) {
        if (parsed_opt == null) {
            if (try http_wire.parseResponseHeaders(buf.items)) |pr| {
                parsed_opt = pr;
                if (pr.content_length) |cl| {
                    if (cl > max_body_bytes) return error.BodyTooLarge;
                }
            } else if (buf.items.len > http_wire.MAX_HEADER_BYTES) {
                return error.HeadersTooLarge;
            }
        }
        if (parsed_opt) |pr| {
            if (pr.chunked) {
                if (try chunked_dec.advance(allocator, buf.items[pr.header_end..])) {
                    const decoded = try chunked_dec.toOwnedSlice(allocator);
                    buf.deinit(allocator);
                    return .{ .status_code = pr.status_code, .body = decoded };
                }
            } else if (pr.content_length) |cl| {
                if (buf.items.len >= pr.header_end + cl) {
                    const out = try allocator.dupe(u8, buf.items[pr.header_end .. pr.header_end + cl]);
                    buf.deinit(allocator);
                    return .{ .status_code = pr.status_code, .body = out };
                }
            }
        }

        const n = if (comptime @TypeOf(upstream) == UpstreamConn)
            upstream.readSome(io, &tmp) catch |err| return err
        else
            readStreamSome(upstream, io, &tmp) catch |err| return err;
        if (n == 0) break;
        if (buf.items.len > max_body_bytes + http_wire.MAX_HEADER_BYTES) return error.BodyTooLarge;
        try buf.appendSlice(allocator, tmp[0..n]);
    }

    const pr = parsed_opt orelse return error.InvalidHttpResponse;
    if (pr.content_length) |cl| {
        if (buf.items.len < pr.header_end + cl) return error.UnexpectedEof;
    }
    if (pr.chunked) {
        if (try chunked_dec.advance(allocator, buf.items[pr.header_end..])) {
            const decoded = try chunked_dec.toOwnedSlice(allocator);
            buf.deinit(allocator);
            return .{ .status_code = pr.status_code, .body = decoded };
        }
        return error.InvalidChunkedEncoding;
    }
    const body_slice = if (pr.header_end <= buf.items.len) buf.items[pr.header_end..] else &[_]u8{};
    const out = try allocator.dupe(u8, body_slice);
    buf.deinit(allocator);
    return .{ .status_code = pr.status_code, .body = out };
}

fn readFullHttpResponse(
    allocator: std.mem.Allocator,
    stream: std.Io.net.Stream,
    io: std.Io,
    max_body_bytes: usize,
) !HttpResponseBody {
    return try readFullHttpResponseFrom(allocator, stream, io, max_body_bytes);
}

fn jsonU64Field(obj: std.json.ObjectMap, name: []const u8) ?u64 {
    const v = obj.get(name) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

fn jsonF32Field(obj: std.json.ObjectMap, name: []const u8) ?f32 {
    const v = obj.get(name) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// Native Zig cache-aware + selective PD-orchestrating HTTP/SSE router.
///
/// Control-plane only: during disaggregated execution the router exchanges only
/// small JSON control messages with the prefill worker (`POST /v1/hix2/pd_prefill`)
/// and passes the resulting `session_handle` to the decode worker via
/// `X-Hix2-Pd-Session`. KV + recurrent state bytes flow directly between workers.
pub const RouterServer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    cfg: RouterConfig,
    listener: std.Io.net.Server,
    bound_port: u16,
    mu: std.Io.Mutex = .init,
    registry: pd_registry.WorkerRegistry,
    metas: std.ArrayList(WorkerMeta) = .empty,
    cache_key_ring: std.ArrayList(u64) = .empty,
    cache_key_cursor: usize = 0,
    prefix_ring: std.ArrayList(u64) = .empty,
    prefix_cursor: usize = 0,
    inflight_body_bytes: std.atomic.Value(u64) = .init(0),
    stats: RouterStats = .{},

    pub fn init(allocator: std.mem.Allocator, io: std.Io, cfg: RouterConfig) !RouterServer {
        if (cfg.workers.len == 0) return error.NoWorkersConfigured;

        const bind_host = if (std.ascii.eqlIgnoreCase(cfg.host, "localhost")) "127.0.0.1" else cfg.host;
        const bind_addr = try std.Io.net.IpAddress.parse(bind_host, cfg.port);
        var listener = try bind_addr.listen(io, .{ .reuse_address = true });
        errdefer listener.deinit(io);
        const bound_port = listener.socket.address.getPort();

        var reg = pd_registry.WorkerRegistry.init(allocator, .{
            .pd_threshold_tokens = cfg.pd_threshold_tokens,
            .max_prefill_queue_tokens = cfg.max_prefill_queue_tokens,
            .max_decode_itl_p95_ms = cfg.max_decode_itl_p95_ms,
        });
        errdefer reg.deinit();

        var metas = std.ArrayList(WorkerMeta).empty;
        errdefer {
            for (metas.items) |*m| {
                if (m.pd_ingest_owned) allocator.free(m.pd_ingest_addr);
            }
            metas.deinit(allocator);
        }

        for (cfg.workers, 0..) |ws, idx| {
            const wid: u32 = @intCast(idx + 1);
            try reg.upsertWorker(.{
                .id = wid,
                .role = ws.role,
                .capabilities = defaultCaps(),
                .health = defaultHealth(),
            });
            const ingest = try http_wire.formatHostPortAlloc(allocator, ws.host, ws.port);
            try metas.append(allocator, .{
                .id = wid,
                .spec = ws,
                .pd_ingest_addr = ingest,
                .pd_ingest_owned = true,
                .pd_capable = false,
            });
        }

        return .{
            .allocator = allocator,
            .io = io,
            .cfg = cfg,
            .listener = listener,
            .bound_port = bound_port,
            .registry = reg,
            .metas = metas,
        };
    }

    pub fn deinit(self: *RouterServer) void {
        self.listener.deinit(self.io);
        for (self.metas.items) |*m| {
            if (m.pd_ingest_owned) self.allocator.free(m.pd_ingest_addr);
            if (m.model_id) |mid| self.allocator.free(mid);
        }
        self.metas.deinit(self.allocator);
        self.prefix_ring.deinit(self.allocator);
        self.cache_key_ring.deinit(self.allocator);
        self.registry.deinit();
    }

    /// Signals `run()` to wake from `accept()` and exit cleanly (IPv4 and IPv6).
    pub fn wakeStop(self: *RouterServer, stop_flag: *std.atomic.Value(bool)) void {
        stop_flag.store(true, .release);
        const wake_addr: std.Io.net.IpAddress = switch (self.listener.socket.address) {
            .ip4 => |ip4| blk: {
                const unspec = std.mem.allEqual(u8, &ip4.bytes, 0);
                break :blk .{ .ip4 = .{
                    .bytes = if (unspec) .{ 127, 0, 0, 1 } else ip4.bytes,
                    .port = self.bound_port,
                } };
            },
            .ip6 => |ip6| blk: {
                const unspec = std.mem.allEqual(u8, &ip6.bytes, 0);
                var bytes = ip6.bytes;
                if (unspec) {
                    bytes = @splat(0);
                    bytes[15] = 1;
                }
                break :blk .{ .ip6 = .{
                    .bytes = bytes,
                    .port = self.bound_port,
                    .flow = ip6.flow,
                    .interface = ip6.interface,
                } };
            },
        };
        if (comptime builtin.os.tag == .windows) {
            const s = WinSock.connectIpTimeout(wake_addr, 1_000) catch return;
            _ = WinSock.closesocket(s);
        } else {
            const s = connectIpWithTimeoutPosix(wake_addr, 1_000) catch return;
            s.close(self.io);
        }
    }

    fn findMetaLocked(self: *const RouterServer, worker_id: u32) ?WorkerMeta {
        for (self.metas.items) |m| {
            if (m.id == worker_id) return m;
        }
        return null;
    }

    fn findEntryLocked(self: *const RouterServer, worker_id: u32) ?pd_registry.WorkerEntry {
        for (self.registry.workers.items) |w| {
            if (w.id == worker_id) return w;
        }
        return null;
    }

    const PollJob = struct {
        wid: u32,
        spec: http_wire.WorkerSpec,
    };

    fn pollOneWorker(self: *RouterServer, job: PollJob) void {
        _ = self.stats.health_polls_total.fetchAdd(1, .monotonic);
        const res = self.fetchWorkerHealth(job.spec) catch {
            _ = self.stats.health_poll_errors.fetchAdd(1, .monotonic);
            self.mu.lockUncancelable(self.io);
            if (self.findEntryLocked(job.wid)) |cur| {
                var h = cur.health;
                h.healthy = false;
                _ = self.registry.updateHealth(job.wid, h);
            }
            self.mu.unlock(self.io);
            return;
        };
        defer if (res.ingest_addr) |ia| self.allocator.free(ia);
        defer if (res.model_id) |mid| self.allocator.free(mid);

        self.mu.lockUncancelable(self.io);
        var merged_health = res.health;
        for (self.metas.items) |*m| {
            if (m.id == job.wid) {
                m.pd_capable = res.pd_capable;
                m.accept_prompt_cache_key = res.accept_prompt_cache_key;
                m.compat_known = res.compat_known;
                if (res.model_id) |mid| {
                    const same = if (m.model_id) |cur_mid| std.mem.eql(u8, cur_mid, mid) else false;
                    if (!same) {
                        if (self.allocator.dupe(u8, mid)) |new_mid| {
                            if (m.model_id) |old_mid| self.allocator.free(old_mid);
                            m.model_id = new_mid;
                        } else |_| {}
                    }
                } else {
                    if (m.model_id) |old_mid| self.allocator.free(old_mid);
                    m.model_id = null;
                }
                // Clear `reported_active_seqs` when a successful poll omits it so
                // stale worker load never persists while preserving `local_inflight`.
                m.reported_active_seqs = res.active_seqs_reported orelse 0;
                merged_health.active_seqs = @max(m.reported_active_seqs, m.local_inflight);
                if (res.ingest_addr) |ia| {
                    if (!std.mem.eql(u8, m.pd_ingest_addr, ia)) {
                        if (self.allocator.dupe(u8, ia)) |new_ia| {
                            if (m.pd_ingest_owned) self.allocator.free(m.pd_ingest_addr);
                            m.pd_ingest_addr = new_ia;
                            m.pd_ingest_owned = true;
                        } else |_| {}
                    }
                } else {
                    // Reset back to the configured worker host:port when a poll omits
                    // `pd_ingest_addr` so stale overrides are never retained.
                    if (http_wire.formatHostPortAlloc(self.allocator, m.spec.host, m.spec.port)) |default_ia| {
                        if (std.mem.eql(u8, m.pd_ingest_addr, default_ia)) {
                            self.allocator.free(default_ia);
                        } else {
                            if (m.pd_ingest_owned) self.allocator.free(m.pd_ingest_addr);
                            m.pd_ingest_addr = default_ia;
                            m.pd_ingest_owned = true;
                        }
                    } else |_| {}
                }
                break;
            }
        }
        self.registry.upsertWorker(.{
            .id = job.wid,
            .role = job.spec.role,
            .capabilities = res.caps,
            .health = merged_health,
        }) catch {};
        self.mu.unlock(self.io);
    }

    /// Polls `/health` on every configured worker in parallel (capped at 64
    /// threads) and updates `WorkerRegistry`.
    pub fn pollAllWorkersOnce(self: *RouterServer) void {
        var jobs = std.ArrayList(PollJob).empty;
        defer jobs.deinit(self.allocator);

        self.mu.lockUncancelable(self.io);
        jobs.ensureTotalCapacity(self.allocator, self.metas.items.len) catch {
            self.mu.unlock(self.io);
            return;
        };
        for (self.metas.items) |m| {
            jobs.appendAssumeCapacity(.{
                .wid = m.id,
                .spec = m.spec,
            });
        }
        self.mu.unlock(self.io);

        if (jobs.items.len == 0) return;
        if (jobs.items.len == 1) {
            self.pollOneWorker(jobs.items[0]);
            return;
        }

        const max_poll_threads: usize = 64;
        const PollBatchCtx = struct {
            server: *RouterServer,
            jobs: []const PollJob,
            next_idx: std.atomic.Value(usize) = .init(0),

            fn run(ctx: *@This()) void {
                while (true) {
                    const i = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (i >= ctx.jobs.len) break;
                    ctx.server.pollOneWorker(ctx.jobs[i]);
                }
            }
        };
        var batch = PollBatchCtx{ .server = self, .jobs = jobs.items };
        const n_threads = @min(jobs.items.len, max_poll_threads);
        var threads: [max_poll_threads]?std.Thread = @splat(null);
        for (0..n_threads - 1) |i| {
            threads[i] = std.Thread.spawn(.{}, PollBatchCtx.run, .{&batch}) catch null;
        }
        batch.run();
        for (threads[0 .. n_threads - 1]) |t_opt| {
            if (t_opt) |t| t.join();
        }
    }

    const HealthResult = struct {
        caps: pd_registry.WorkerCapabilities,
        health: pd_registry.WorkerHealth,
        /// Present only when `/health` explicitly reported `"active_seqs"`, so
        /// router-tracked `local_inflight` is never promoted into `reported_active_seqs`.
        active_seqs_reported: ?u32 = null,
        model_id: ?[]u8 = null,
        ingest_addr: ?[]u8 = null,
        pd_capable: bool = false,
        accept_prompt_cache_key: bool = false,
        compat_known: bool = false,
    };

    fn fetchWorkerHealth(
        self: *RouterServer,
        spec: http_wire.WorkerSpec,
    ) !HealthResult {
        // Always start from fresh defaults so omitted `/health` telemetry or
        // capability fields are cleared on every successful poll instead of
        // retaining stale values indefinitely.
        var caps = defaultCaps();
        var health = defaultHealth();

        const upstream = try connectUpstreamTimeout(
            self.io,
            spec.host,
            spec.port,
            self.cfg.health_poll_timeout_ms,
            self.cfg.health_poll_timeout_ms,
        );
        defer upstream.close(self.io);

        const host_hdr = try http_wire.formatHostPortAlloc(self.allocator, spec.host, spec.port);
        defer self.allocator.free(host_hdr);
        const req = try std.fmt.allocPrint(
            self.allocator,
            "GET /health HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n",
            .{host_hdr},
        );
        defer self.allocator.free(req);
        try upstream.writeAll(self.io, req);

        const resp = try readFullHttpResponseFrom(self.allocator, upstream, self.io, 1024 * 1024);
        defer self.allocator.free(resp.body);

        health.healthy = (resp.status_code == 200);
        var active_seqs_reported: ?u32 = null;
        var model_id: ?[]u8 = null;
        errdefer if (model_id) |mid| self.allocator.free(mid);
        var ingest_addr: ?[]u8 = null;
        errdefer if (ingest_addr) |ia| self.allocator.free(ia);
        var pd_capable = false;
        var accept_prompt_cache_key = false;
        var saw_fp = false;
        var saw_quant = false;
        var saw_kv = false;
        var saw_tp = false;
        var saw_steer_salt = false;
        if (resp.status_code == 200 and resp.body.len > 0) {
            if (std.json.parseFromSlice(std.json.Value, self.allocator, resp.body, .{})) |*parsed| {
                defer @constCast(parsed).deinit();
                if (parsed.value == .object) {
                    const obj = parsed.value.object;
                    if (jsonU64Field(obj, "active_seqs")) |v| {
                        const clamped: u32 = @intCast(@min(v, std.math.maxInt(u32)));
                        health.active_seqs = clamped;
                        active_seqs_reported = clamped;
                    }
                    if (jsonU64Field(obj, "queued_prefill_tokens")) |v| health.queued_prefill_tokens = v;
                    if (jsonU64Field(obj, "free_kv_bytes")) |v| health.free_kv_bytes = v;
                    if (jsonF32Field(obj, "ewma_itl_p95_ms")) |v| health.ewma_itl_p95_ms = v;
                    if (jsonU64Field(obj, "max_seq_len")) |v| caps.max_seq_len = v;
                    if (obj.get("supports_vision")) |sv| {
                        if (sv == .bool) caps.supports_vision = sv.bool;
                    }
                    if (obj.get("supports_audio")) |sa| {
                        if (sa == .bool) caps.supports_audio = sa.bool;
                    }
                    if (jsonU64Field(obj, "kv_dtype")) |v| {
                        caps.kv_dtype = @intCast(@min(v, std.math.maxInt(u16)));
                        saw_kv = true;
                    }
                    if (jsonU64Field(obj, "tp_size")) |v| {
                        caps.tp_size = @intCast(@min(v, std.math.maxInt(u16)));
                        saw_tp = true;
                    }
                    if (jsonU64Field(obj, "quant_kind")) |v| {
                        caps.quant_kind = @intCast(@min(v, std.math.maxInt(u16)));
                        saw_quant = true;
                    }
                    if (obj.get("model_fingerprint")) |fpv| {
                        if (fpv == .string) {
                            if (http_wire.parseHex16(fpv.string)) |fp| {
                                caps.model_fingerprint = fp;
                                saw_fp = true;
                            }
                        }
                    }
                    if (obj.get("steer_salt")) |ssv| {
                        if (ssv == .string) {
                            if (http_wire.parseHex16(ssv.string)) |ss| {
                                caps.steer_salt = ss;
                                saw_steer_salt = true;
                            }
                        }
                    }
                    if (obj.get("pd_prefill")) |pv| {
                        if (pv == .bool and pv.bool) pd_capable = true;
                    }
                    if (obj.get("accept_prompt_cache_key")) |cv| {
                        if (cv == .bool) accept_prompt_cache_key = cv.bool;
                    }
                    if (obj.get("pd_ingest_addr")) |iav| {
                        if (iav == .string and iav.string.len > 0) {
                            ingest_addr = try self.allocator.dupe(u8, iav.string);
                            pd_capable = true;
                        }
                    }
                    if (obj.get("model_id") orelse obj.get("model")) |mv| {
                        if (mv == .string and mv.string.len > 0) {
                            model_id = try self.allocator.dupe(u8, mv.string);
                        }
                    }
                }
            } else |_| {}
        }
        const compat_known = saw_fp and saw_quant and saw_kv and saw_tp and saw_steer_salt;
        return .{ .caps = caps, .health = health, .active_seqs_reported = active_seqs_reported, .model_id = model_id, .ingest_addr = ingest_addr, .pd_capable = pd_capable, .accept_prompt_cache_key = accept_prompt_cache_key, .compat_known = compat_known };
    }

    const HealthPollerCtx = struct {
        server: *RouterServer,
        stop_flag: *std.atomic.Value(bool),

        fn run(ctx: *@This()) void {
            const interval_ms = ctx.server.cfg.health_poll_interval_ms;
            if (interval_ms == 0) return;
            while (!ctx.stop_flag.load(.acquire)) {
                ctx.server.pollAllWorkersOnce();
                var slept: u64 = 0;
                while (slept < interval_ms and !ctx.stop_flag.load(.acquire)) {
                    const step_ms: u64 = @min(@as(u64, 50), interval_ms - slept);
                    std.Io.sleep(ctx.server.io, .fromMilliseconds(@intCast(step_ms)), .awake) catch break;
                    slept += step_ms;
                }
            }
        }
    };

    const ConnThreadCtx = struct {
        server: *RouterServer,
        stream: std.Io.net.Stream,
        done: std.atomic.Value(bool) = .init(false),
        upstream_mu: std.Io.Mutex = .init,
        active_upstream: ?UpstreamConn = null,

        fn setUpstream(ctx: *@This(), io: std.Io, conn: UpstreamConn) void {
            ctx.upstream_mu.lockUncancelable(io);
            ctx.active_upstream = conn;
            ctx.upstream_mu.unlock(io);
        }

        fn clearUpstream(ctx: *@This(), io: std.Io) void {
            ctx.upstream_mu.lockUncancelable(io);
            ctx.active_upstream = null;
            ctx.upstream_mu.unlock(io);
        }

        fn shutdownUpstream(ctx: *@This(), io: std.Io) void {
            ctx.upstream_mu.lockUncancelable(io);
            const up = ctx.active_upstream;
            if (up) |u| u.shutdownBoth(io);
            ctx.upstream_mu.unlock(io);
        }

        fn run(ctx: *@This()) void {
            defer ctx.done.store(true, .release);
            ctx.server.handleConnection(ctx.stream, ctx);
            ctx.stream.shutdown(ctx.server.io, .send) catch {};
        }
    };

    /// Runs the accept loop until `stop_flag` becomes `true`.
    /// Performs a synchronous initial health poll before accepting traffic whenever
    /// background health polling is enabled so early requests never hit unpolled workers.
    pub fn run(self: *RouterServer, stop_flag: *std.atomic.Value(bool)) !void {
        if (self.cfg.health_poll_interval_ms > 0) {
            self.pollAllWorkersOnce();
        }
        var poller_ctx = HealthPollerCtx{ .server = self, .stop_flag = stop_flag };
        const poller_thr: ?std.Thread = if (self.cfg.health_poll_interval_ms > 0)
            try std.Thread.spawn(.{}, HealthPollerCtx.run, .{&poller_ctx})
        else
            null;
        defer if (poller_thr) |t| t.join();

        const ActiveConn = struct {
            ctx: *ConnThreadCtx,
            thr: std.Thread,
        };
        var active = std.ArrayList(ActiveConn).empty;
        defer {
            // Interrupt any active client handlers before joining so shutdown
            // cannot block indefinitely on live SSE streams or stalled reads.
            // `RouterServer.run` owns `ac.ctx.stream` until after `join()`, so `shutdown`
            // never races with `close()` (no EBADF).
            for (active.items) |ac| {
                if (!ac.ctx.done.load(.acquire)) {
                    ac.ctx.stream.shutdown(self.io, .both) catch {};
                    ac.ctx.shutdownUpstream(self.io);
                }
            }
            for (active.items) |ac| {
                ac.thr.join();
                ac.ctx.stream.close(self.io);
                self.allocator.destroy(ac.ctx);
            }
            active.deinit(self.allocator);
        }

        while (!stop_flag.load(.acquire)) {
            const client = self.listener.accept(self.io) catch {
                if (stop_flag.load(.acquire)) break;
                continue;
            };
            if (stop_flag.load(.acquire)) {
                client.close(self.io);
                break;
            }

            // Reap finished connection threads opportunistically.
            var i: usize = 0;
            while (i < active.items.len) {
                if (active.items[i].ctx.done.load(.acquire)) {
                    const ac = active.swapRemove(i);
                    ac.thr.join();
                    ac.ctx.stream.close(self.io);
                    self.allocator.destroy(ac.ctx);
                } else {
                    i += 1;
                }
            }

            if (active.items.len >= self.cfg.max_active_conns) {
                setSocketWriteTimeout(client, 1_000);
                self.sendError(client, "503 Service Unavailable", "server_busy", "too many concurrent connections");
                client.close(self.io);
                continue;
            }
            setSocketReadTimeout(client, self.cfg.client_read_timeout_ms);
            setSocketWriteTimeout(client, self.cfg.client_read_timeout_ms);

            active.ensureUnusedCapacity(self.allocator, 1) catch {
                setSocketWriteTimeout(client, 1_000);
                self.sendError(client, "503 Service Unavailable", "server_busy", "out of memory");
                client.close(self.io);
                continue;
            };
            const cctx = self.allocator.create(ConnThreadCtx) catch {
                client.close(self.io);
                continue;
            };
            cctx.* = .{ .server = self, .stream = client };
            const thr = std.Thread.spawn(.{}, ConnThreadCtx.run, .{cctx}) catch {
                self.allocator.destroy(cctx);
                client.close(self.io);
                continue;
            };
            active.appendAssumeCapacity(.{ .ctx = cctx, .thr = thr });
        }
    }

    fn sendError(self: *RouterServer, client: std.Io.net.Stream, status_line: []const u8, err_type: []const u8, msg: []const u8) void {
        const resp = http_wire.buildJsonErrorResponse(self.allocator, status_line, err_type, msg) catch return;
        defer self.allocator.free(resp);
        writeStreamAll(client, self.io, resp) catch {};
    }

    fn handleConnection(self: *RouterServer, client: std.Io.net.Stream, conn_ctx: ?*ConnThreadCtx) void {
        const req = readFullHttpRequestWithBudget(
            self.allocator,
            client,
            self.io,
            self.cfg.max_body_bytes,
            self.cfg.client_read_timeout_ms,
            &self.inflight_body_bytes,
            self.cfg.max_inflight_body_bytes,
        ) catch |err| {
            switch (err) {
                error.RequestReadTimeout => self.sendError(client, "408 Request Timeout", "request_timeout", "request read timed out"),
                error.BodyTooLarge => self.sendError(client, "413 Payload Too Large", "payload_too_large", "request body too large"),
                error.InflightBodyBudgetExceeded => self.sendError(client, "503 Service Unavailable", "server_busy", "in-flight body memory budget exceeded"),
                else => self.sendError(client, "400 Bad Request", "invalid_request_error", "malformed HTTP request"),
            }
            return;
        };
        defer if (req.reserved_bytes > 0) {
            _ = self.inflight_body_bytes.fetchSub(req.reserved_bytes, .release);
        };
        defer self.allocator.free(req.raw);
        defer if (req.body_owned) self.allocator.free(req.body);

        const path = req.parsed.path;
        if (std.mem.eql(u8, req.parsed.method, "OPTIONS")) {
            const known_route = std.mem.eql(u8, path, "/health") or
                std.mem.eql(u8, path, "/v1/hix2/router_stats") or
                std.mem.eql(u8, path, "/v1/models") or
                std.mem.eql(u8, path, "/v1/chat/completions") or
                std.mem.eql(u8, path, "/v1/completions") or
                std.mem.eql(u8, path, "/v1/responses") or
                std.mem.eql(u8, path, "/v1/messages");
            if (known_route) {
                writeStreamAll(client, self.io, CORS_PREFLIGHT_RESPONSE) catch {};
                return;
            }
            self.sendError(client, "404 Not Found", "not_found_error", "unknown route");
            return;
        }
        if (std.mem.eql(u8, path, "/health")) {
            if (!std.mem.eql(u8, req.parsed.method, "GET")) {
                self.sendError(client, "405 Method Not Allowed", "invalid_request_error", "GET required");
                return;
            }
            self.handleHealth(client);
            return;
        }
        if (std.mem.eql(u8, path, "/v1/hix2/router_stats")) {
            if (!std.mem.eql(u8, req.parsed.method, "GET")) {
                self.sendError(client, "405 Method Not Allowed", "invalid_request_error", "GET required");
                return;
            }
            self.handleRouterStats(client);
            return;
        }
        if (std.mem.eql(u8, path, "/v1/models")) {
            if (!std.mem.eql(u8, req.parsed.method, "GET")) {
                self.sendError(client, "405 Method Not Allowed", "invalid_request_error", "GET required");
                return;
            }
            self.handleModels(client, conn_ctx, req.raw[0..req.parsed.header_end]);
            return;
        }
        if (std.mem.eql(u8, path, "/v1/chat/completions") or
            std.mem.eql(u8, path, "/v1/completions") or
            std.mem.eql(u8, path, "/v1/responses") or
            std.mem.eql(u8, path, "/v1/messages"))
        {
            if (!std.mem.eql(u8, req.parsed.method, "POST")) {
                self.sendError(client, "405 Method Not Allowed", "invalid_request_error", "POST required");
                return;
            }
            self.handleInference(client, conn_ctx, req.parsed, req.raw[0..req.parsed.header_end], req.body);
            return;
        }

        self.sendError(client, "404 Not Found", "not_found_error", "unknown route");
    }

    fn handleHealth(self: *RouterServer, client: std.Io.net.Stream) void {
        self.mu.lockUncancelable(self.io);
        const total = self.registry.workers.items.len;
        var healthy: usize = 0;
        var dedicated_prefill: usize = 0;
        for (self.registry.workers.items) |w| {
            if (w.health.healthy) healthy += 1;
            if (w.role == .prefill) dedicated_prefill += 1;
        }
        self.mu.unlock(self.io);

        const body = std.fmt.allocPrint(
            self.allocator,
            "{{\"status\":\"ok\",\"workers_total\":{d},\"workers_healthy\":{d},\"dedicated_prefill_workers\":{d}}}",
            .{ total, healthy, dedicated_prefill },
        ) catch return;
        defer self.allocator.free(body);
        const resp = http_wire.buildJsonOkResponse(self.allocator, body) catch return;
        defer self.allocator.free(resp);
        writeStreamAll(client, self.io, resp) catch {};
    }

    fn handleRouterStats(self: *RouterServer, client: std.Io.net.Stream) void {
        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();
        const w = &aw.writer;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        w.print(
            "{{\"pd_threshold_tokens\":{d},\"requests_total\":{d},\"requests_local\":{d},\"requests_disaggregated\":{d},\"requests_fallback_local\":{d},\"requests_warm_affinity\":{d},\"requests_aborted_disconnect\":{d},\"health_polls_total\":{d},\"health_poll_errors\":{d},\"workers\":[",
            .{
                self.cfg.pd_threshold_tokens,
                self.stats.requests_total.load(.monotonic),
                self.stats.requests_local.load(.monotonic),
                self.stats.requests_disaggregated.load(.monotonic),
                self.stats.requests_fallback_local.load(.monotonic),
                self.stats.requests_warm_affinity.load(.monotonic),
                self.stats.requests_aborted_disconnect.load(.monotonic),
                self.stats.health_polls_total.load(.monotonic),
                self.stats.health_poll_errors.load(.monotonic),
            },
        ) catch return;
        for (self.registry.workers.items, 0..) |entry, idx| {
            if (idx > 0) w.writeAll(",") catch return;
            const meta = self.findMetaLocked(entry.id) orelse continue;
            w.print(
                "{{\"id\":{d},\"role\":\"{s}\",\"url\":\"{s}\",\"healthy\":{},\"active_seqs\":{d},\"queued_prefill_tokens\":{d},\"free_kv_bytes\":{d},\"ewma_itl_p95_ms\":{d:.2}}}",
                .{
                    entry.id,
                    @tagName(entry.role),
                    meta.spec.base_url,
                    entry.health.healthy,
                    entry.health.active_seqs,
                    entry.health.queued_prefill_tokens,
                    entry.health.free_kv_bytes,
                    entry.health.ewma_itl_p95_ms,
                },
            ) catch return;
        }
        w.writeAll("]}") catch return;

        const resp = http_wire.buildJsonOkResponse(self.allocator, aw.written()) catch return;
        defer self.allocator.free(resp);
        writeStreamAll(client, self.io, resp) catch {};
    }

    fn sendProxyError(self: *RouterServer, client: std.Io.net.Stream, err: anyerror, default_msg: []const u8) void {
        switch (err) {
            error.InsecureCredentialTransport => self.sendError(client, "403 Forbidden", "insecure_transport", "refusing to send credentials over plaintext HTTP to non-loopback worker"),
            error.TooManyConnectionOptions => self.sendError(client, "400 Bad Request", "invalid_request_error", "too many Connection header options"),
            else => self.sendError(client, "502 Bad Gateway", "bad_gateway", default_msg),
        }
    }

    fn handleModels(self: *RouterServer, client: std.Io.net.Stream, conn_ctx: ?*ConnThreadCtx, raw_req_headers: []const u8) void {
        self.mu.lockUncancelable(self.io);
        var target: ?http_wire.WorkerSpec = null;
        for (self.registry.workers.items) |w| {
            if (!w.health.healthy) continue;
            if (w.role == .decode or w.role == .both) {
                if (self.findMetaLocked(w.id)) |m| {
                    target = m.spec;
                    break;
                }
            }
        }
        self.mu.unlock(self.io);
        const spec = target orelse {
            self.sendError(client, "503 Service Unavailable", "service_unavailable", "no healthy worker");
            return;
        };

        if (!http_wire.isLoopbackHost(spec.host) and http_wire.hasCredentialHeader(raw_req_headers)) {
            self.sendError(client, "403 Forbidden", "insecure_transport", "refusing to send credentials over plaintext HTTP to non-loopback worker");
            return;
        }

        const upstream = connectUpstreamTimeout(
            self.io,
            spec.host,
            spec.port,
            self.cfg.upstream_connect_timeout_ms,
            self.cfg.upstream_io_timeout_ms,
        ) catch {
            self.sendError(client, "502 Bad Gateway", "bad_gateway", "upstream connect failed");
            return;
        };
        defer upstream.close(self.io);
        if (conn_ctx) |c| c.setUpstream(self.io, upstream);
        defer if (conn_ctx) |c| c.clearUpstream(self.io);

        const host_hdr = http_wire.formatHostPortAlloc(self.allocator, spec.host, spec.port) catch return;
        defer self.allocator.free(host_hdr);
        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();
        const w = &aw.writer;
        w.print("GET /v1/models HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n", .{host_hdr}) catch return;
        http_wire.writeForwardedRequestHeaders(w, raw_req_headers, false, false) catch |err| {
            self.sendProxyError(client, err, "upstream request build failed");
            return;
        };
        w.writeAll("\r\n") catch return;
        upstream.writeAll(self.io, aw.written()) catch {
            self.sendError(client, "502 Bad Gateway", "bad_gateway", "upstream write failed");
            return;
        };
        var headers_sent = false;
        _ = self.relayRawResponse(client, upstream, false, null, &headers_sent, null) catch {
            if (!headers_sent) {
                self.sendError(client, "502 Bad Gateway", "bad_gateway", "upstream models response failed");
            }
        };
    }

    const RouteBuildResult = struct {
        req: pd_registry.PdRouteRequest,
        found_compat: bool,
    };

    fn buildRouteRequestLocked(self: *const RouterServer, hints: http_wire.PromptHints, requested_model: ?[]const u8) !RouteBuildResult {
        // Prefer the first healthy decode/both worker that explicitly advertises
        // all compatibility fields. Refuse to route across multiple workers when
        // none advertise compatibility (preventing silent cross-model/quant mixing).
        var caps = defaultCaps();
        var found_compat = false;
        var healthy_decode_count: usize = 0;
        var pool_model_id: ?[]const u8 = null;
        var missing_model_id = false;
        for (self.registry.workers.items) |w| {
            if (!w.health.healthy or (w.role != .decode and w.role != .both)) continue;
            healthy_decode_count += 1;
            const meta = self.findMetaLocked(w.id) orelse continue;
            if (meta.model_id) |mid| {
                if (healthy_decode_count == 0) return error.NoHealthyWorker;
                if (pool_model_id) |pmid| {
                    if (!std.mem.eql(u8, pmid, mid)) return error.MixedModelPool;
                } else {
                    pool_model_id = mid;
                }
            } else {
                missing_model_id = true;
            }
            if (meta.compat_known) {
                if (!found_compat) {
                    caps = w.capabilities;
                    found_compat = true;
                } else if (!std.mem.eql(u8, &w.capabilities.model_fingerprint, &caps.model_fingerprint)) {
                    // Do not silently anchor mixed-model pools to the first worker.
                    return error.MixedModelPool;
                }
            } else if (!found_compat and healthy_decode_count == 1) {
                caps = w.capabilities;
            }
        }
        if (healthy_decode_count == 0) return error.NoHealthyWorker;
        if (pool_model_id) |pmid| {
            // Ensure dedicated prefill workers in the same pool agree on model_id.
            for (self.registry.workers.items) |w| {
                if (!w.health.healthy or w.role != .prefill) continue;
                const meta = self.findMetaLocked(w.id) orelse continue;
                if (meta.model_id) |mid| {
                    if (!std.mem.eql(u8, pmid, mid)) return error.MixedModelPool;
                } else {
                    missing_model_id = true;
                }
            }
            if (requested_model) |rm| {
                if (rm.len > 0 and (missing_model_id or !std.mem.eql(u8, rm, pmid))) {
                    return error.ModelNotFound;
                }
            }
        } else if (requested_model) |rm| {
            // Fail closed when a client requests a named model but the pool
            // cannot attest which checkpoint is loaded.
            if (rm.len > 0) return error.ModelNotFound;
        }
        if (!found_compat and healthy_decode_count > 1) {
            return error.CompatibilityUnknown;
        }
        return .{
            .found_compat = found_compat,
            .req = .{
                .prompt_tokens = hints.estimated_prompt_tokens,
                // Keep explicit limits strict; when omitted, do not reject smaller-context
                // workers (e.g. 8192) on the implicit 16384 API default.
                .max_output_tokens = if (hints.max_output_tokens_explicit) hints.max_output_tokens else 0,
                .estimated_kv_bytes = 0,
                .requires_vision = hints.requires_vision,
                .requires_audio = hints.requires_audio,
                .prompt_cache_key_hash = hints.prompt_cache_key_hash,
                .prefix_hash = hints.prefix_hash,
                .model_fingerprint = caps.model_fingerprint,
                .quant_kind = caps.quant_kind,
                .kv_dtype = caps.kv_dtype,
                .tp_size = caps.tp_size,
                .steer_salt = caps.steer_salt,
            },
        };
    }

    fn putBoundedAffinity(
        allocator: std.mem.Allocator,
        map: *std.AutoHashMap(u64, u32),
        ring: *std.ArrayList(u64),
        cursor: *usize,
        max_entries: usize,
        key: u64,
        worker_id: u32,
    ) void {
        if (max_entries == 0) return;
        if (map.contains(key)) {
            map.put(key, worker_id) catch {};
            return;
        }
        if (ring.items.len < max_entries) {
            map.put(key, worker_id) catch return;
            ring.append(allocator, key) catch {
                _ = map.remove(key);
                return;
            };
            return;
        }
        const evicted = ring.items[cursor.*];
        _ = map.remove(evicted);
        map.put(key, worker_id) catch return;
        ring.items[cursor.*] = key;
        cursor.* = (cursor.* + 1) % max_entries;
    }

    fn adjustInflightLocked(self: *RouterServer, worker_id: u32, delta: i32) void {
        var next_active: u32 = 0;
        var found = false;
        for (self.metas.items) |*m| {
            if (m.id == worker_id) {
                if (delta > 0) {
                    m.local_inflight +|= @intCast(delta);
                } else {
                    m.local_inflight -|= @intCast(-delta);
                }
                next_active = @max(m.reported_active_seqs, m.local_inflight);
                found = true;
                break;
            }
        }
        if (!found) return;
        for (self.registry.workers.items) |*w| {
            if (w.id == worker_id) {
                w.health.active_seqs = next_active;
                break;
            }
        }
    }

    fn adjustInflight(self: *RouterServer, worker_id: u32, delta: i32) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.adjustInflightLocked(worker_id, delta);
    }

    fn recordAffinityLocked(self: *RouterServer, hints: http_wire.PromptHints, worker_id: u32) void {
        if (hints.prompt_cache_key_hash) |kh| {
            putBoundedAffinity(self.allocator, &self.registry.cache_key_owners, &self.cache_key_ring, &self.cache_key_cursor, self.cfg.max_affinity_entries, kh, worker_id);
        }
        if (hints.prefix_hash) |ph| {
            putBoundedAffinity(self.allocator, &self.registry.prefix_owners, &self.prefix_ring, &self.prefix_cursor, self.cfg.max_affinity_entries, ph, worker_id);
        }
    }

    const StrippedBody = struct {
        owned: ?[]u8 = null,
        reserved: usize = 0,
    };

    fn stripPromptCacheKeyBudgeted(self: *RouterServer, body: []const u8) !StrippedBody {
        if (body.len == 0) return .{};
        if (!reserveInflightBudget(&self.inflight_body_bytes, self.cfg.max_inflight_body_bytes, body.len)) {
            return error.InflightBodyBudgetExceeded;
        }
        var reserved: usize = body.len;
        errdefer _ = self.inflight_body_bytes.fetchSub(reserved, .release);
        const stripped = (http_wire.stripPromptCacheKeyAlloc(self.allocator, body) catch null) orelse {
            _ = self.inflight_body_bytes.fetchSub(reserved, .release);
            return .{};
        };
        if (reserved > stripped.len) {
            _ = self.inflight_body_bytes.fetchSub(reserved - stripped.len, .release);
            reserved = stripped.len;
        }
        return .{ .owned = stripped, .reserved = reserved };
    }

    fn handleInference(self: *RouterServer, client: std.Io.net.Stream, conn_ctx: ?*ConnThreadCtx, parsed: http_wire.ParsedHttpRequest, raw_req_headers: []const u8, body: []const u8) void {
        _ = self.stats.requests_total.fetchAdd(1, .monotonic);
        // Fail closed on compressed request bodies so encoded bytes can never bypass
        // prompt-token context checks, vision gating, or `model` validation.
        if (http_wire.hasNonIdentityContentEncoding(raw_req_headers)) {
            self.sendError(client, "415 Unsupported Media Type", "unsupported_media_type", "compressed Content-Encoding is not supported by router; send uncompressed JSON");
            return;
        }
        const hints = http_wire.extractPromptHints(self.allocator, body);
        const requested_model = http_wire.extractRequestedModelAlloc(self.allocator, body) catch {
            self.sendError(client, "404 Not Found", "model_not_found", "requested model is not served by this pool");
            return;
        };
        defer if (requested_model) |rm| self.allocator.free(rm);

        self.mu.lockUncancelable(self.io);
        const route_build = self.buildRouteRequestLocked(hints, requested_model) catch |err| {
            self.mu.unlock(self.io);
            switch (err) {
                error.NoHealthyWorker => self.sendError(client, "503 Service Unavailable", "service_unavailable", "no compatible healthy worker"),
                error.ModelNotFound => self.sendError(client, "404 Not Found", "model_not_found", "requested model is not served by this pool"),
                error.MixedModelPool => self.sendError(client, "503 Service Unavailable", "service_unavailable", "healthy workers advertise different model fingerprints"),
                else => self.sendError(client, "503 Service Unavailable", "service_unavailable", "worker compatibility fields missing; cannot safely route across multiple workers"),
            }
            return;
        };
        const decision = blk: {
            // When routing with a known-compatibility anchor, temporarily mask out
            // any workers whose compatibility fields are unknown so stale values
            // can never match during selection. Restored by `defer` before `blk`
            // exits, while `self.mu` is still held.
            var masked_indices: [64]usize = undefined;
            var masked_count: usize = 0;
            if (route_build.found_compat) {
                for (self.registry.workers.items, 0..) |*w, wi| {
                    if (!w.health.healthy) continue;
                    const m = self.findMetaLocked(w.id) orelse continue;
                    if (!m.compat_known and masked_count < masked_indices.len) {
                        w.health.healthy = false;
                        masked_indices[masked_count] = wi;
                        masked_count += 1;
                    }
                }
            }
            defer {
                for (masked_indices[0..masked_count]) |wi| {
                    self.registry.workers.items[wi].health.healthy = true;
                }
            }
            break :blk self.registry.route(route_build.req);
        } catch {
            self.mu.unlock(self.io);
            self.sendError(client, "503 Service Unavailable", "service_unavailable", "no compatible healthy worker");
            return;
        };
        var primary_meta: WorkerMeta = undefined;
        var decode_meta: WorkerMeta = undefined;
        var decode_ingest_owned: ?[]u8 = null;
        defer if (decode_ingest_owned) |ia| self.allocator.free(ia);
        var tracked_worker_id: u32 = 0;
        switch (decision) {
            .local => |loc| {
                primary_meta = self.findMetaLocked(loc.worker_id) orelse {
                    self.mu.unlock(self.io);
                    self.sendError(client, "503 Service Unavailable", "service_unavailable", "worker missing");
                    return;
                };
                primary_meta.pd_ingest_addr = &.{};
                tracked_worker_id = loc.worker_id;
            },
            .disaggregated => |dis| {
                primary_meta = self.findMetaLocked(dis.prefill_worker_id) orelse {
                    self.mu.unlock(self.io);
                    self.sendError(client, "503 Service Unavailable", "service_unavailable", "prefill worker missing");
                    return;
                };
                primary_meta.pd_ingest_addr = &.{};
                decode_meta = self.findMetaLocked(dis.decode_worker_id) orelse {
                    self.mu.unlock(self.io);
                    self.sendError(client, "503 Service Unavailable", "service_unavailable", "decode worker missing");
                    return;
                };
                // Duplicate under `self.mu` so concurrent health polls replacing
                // `m.pd_ingest_addr` can never free the slice in flight.
                decode_ingest_owned = self.allocator.dupe(u8, decode_meta.pd_ingest_addr) catch {
                    self.mu.unlock(self.io);
                    self.sendError(client, "503 Service Unavailable", "service_unavailable", "out of memory");
                    return;
                };
                decode_meta.pd_ingest_addr = &.{};
                tracked_worker_id = dis.decode_worker_id;
            },
        }
        self.adjustInflightLocked(tracked_worker_id, 1);
        self.mu.unlock(self.io);
        defer self.adjustInflight(tracked_worker_id, -1);

        switch (decision) {
            .local => |loc| {
                _ = self.stats.requests_local.fetchAdd(1, .monotonic);
                if (loc.reason == .warm_cache_key_affinity or loc.reason == .warm_prefix_affinity) {
                    _ = self.stats.requests_warm_affinity.fetchAdd(1, .monotonic);
                } else if (loc.reason == .no_healthy_prefill_worker or loc.reason == .prefill_overloaded) {
                    _ = self.stats.requests_fallback_local.fetchAdd(1, .monotonic);
                }
                var stripped = StrippedBody{};
                defer {
                    if (stripped.owned) |s| self.allocator.free(s);
                    if (stripped.reserved > 0) _ = self.inflight_body_bytes.fetchSub(stripped.reserved, .release);
                }
                const forward_body = if (!primary_meta.accept_prompt_cache_key) blk: {
                    stripped = self.stripPromptCacheKeyBudgeted(body) catch {
                        self.sendError(client, "503 Service Unavailable", "server_busy", "in-flight body memory budget exceeded");
                        return;
                    };
                    break :blk stripped.owned orelse body;
                } else body;
                var headers_sent = false;
                _ = self.proxyPost(
                    client,
                    conn_ctx,
                    primary_meta.spec,
                    parsed.target,
                    parsed.content_type,
                    raw_req_headers,
                    forward_body,
                    hints.stream,
                    null,
                    null,
                    .{ .hints = hints, .worker_id = loc.worker_id },
                    null,
                    &headers_sent,
                ) catch |err| {
                    if (!headers_sent) self.sendProxyError(client, err, "upstream request failed");
                    return;
                };
            },
            .disaggregated => |dis| {
                var stripped = StrippedBody{};
                defer {
                    if (stripped.owned) |s| self.allocator.free(s);
                    if (stripped.reserved > 0) _ = self.inflight_body_bytes.fetchSub(stripped.reserved, .release);
                }
                const decode_body = if (!decode_meta.accept_prompt_cache_key) blk: {
                    stripped = self.stripPromptCacheKeyBudgeted(body) catch {
                        self.sendError(client, "503 Service Unavailable", "server_busy", "in-flight body memory budget exceeded");
                        return;
                    };
                    break :blk stripped.owned orelse body;
                } else body;
                // Wave PD1 delivers the control-plane router only: active PD handoff
                // requires external workers that advertise `pd_prefill` + `pd_ingest_addr`
                // on `/health` and implement `POST /v1/hix2/pd_prefill` (native `hix2 serve`
                // worker-side PD support lands in Wave PD2, PR #555). Skip the PD control
                // round-trip when the prefill worker has not advertised PD support or
                // either worker omits required compatibility fields. (Compressed
                // `Content-Encoding` bodies are rejected with 415 in `handleInference`.)
                if (!primary_meta.pd_capable or !primary_meta.compat_known or !decode_meta.compat_known) {
                    _ = self.stats.requests_fallback_local.fetchAdd(1, .monotonic);
                    _ = self.stats.requests_local.fetchAdd(1, .monotonic);
                    var fb_headers_sent = false;
                    _ = self.proxyPost(
                        client,
                        conn_ctx,
                        decode_meta.spec,
                        parsed.target,
                        parsed.content_type,
                        raw_req_headers,
                        decode_body,
                        hints.stream,
                        null,
                        null,
                        .{ .hints = hints, .worker_id = dis.decode_worker_id },
                        null,
                        &fb_headers_sent,
                    ) catch |err| {
                        if (!fb_headers_sent) self.sendProxyError(client, err, "fallback decode worker failed");
                        return;
                    };
                    return;
                }
                var prefill_stripped = StrippedBody{};
                defer {
                    if (prefill_stripped.owned) |s| self.allocator.free(s);
                    if (prefill_stripped.reserved > 0) _ = self.inflight_body_bytes.fetchSub(prefill_stripped.reserved, .release);
                }
                const prefill_body = if (primary_meta.accept_prompt_cache_key)
                    body
                else if (!decode_meta.accept_prompt_cache_key)
                    decode_body
                else blk: {
                    prefill_stripped = self.stripPromptCacheKeyBudgeted(body) catch {
                        self.sendError(client, "503 Service Unavailable", "server_busy", "in-flight body memory budget exceeded");
                        return;
                    };
                    break :blk prefill_stripped.owned orelse body;
                };
                // Share a single `DisconnectWatcher` across phase 1 and phase 2 (or
                // fallback) so Windows never has to disable client receives between
                // phases or stall for `client_read_timeout_ms`.
                var pd_watcher = DisconnectWatcher{ .io = self.io, .client = client };
                setSocketReadTimeout(client, 0);
                const pd_watcher_thr = std.Thread.spawn(.{}, DisconnectWatcher.run, .{&pd_watcher}) catch null;
                defer {
                    pd_watcher.done.store(true, .release);
                    if (pd_watcher_thr) |wt| {
                        client.shutdown(self.io, .recv) catch {};
                        wt.join();
                    }
                    if (pd_watcher.aborted.load(.acquire)) {
                        _ = self.stats.requests_aborted_disconnect.fetchAdd(1, .monotonic);
                    }
                }
                // Phase 1 (control plane only): ask prefill worker to compute KV+state and
                // push directly to `decode_meta.pd_ingest_addr` (never via router!).
                const session_handle = blk: {
                    self.adjustInflight(dis.prefill_worker_id, 1);
                    defer self.adjustInflight(dis.prefill_worker_id, -1);
                    break :blk self.invokePdPrefillControl(
                        conn_ctx,
                        primary_meta.spec,
                        decode_ingest_owned.?,
                        parsed.path,
                        raw_req_headers,
                        hints,
                        prefill_body,
                        &pd_watcher,
                    );
                } catch |err| {
                    if (err == error.ClientDisconnected) {
                        // Do not fall back to local decode when the client is already gone.
                        return;
                    }
                    if (err == error.InsecureCredentialTransport or err == error.TooManyConnectionOptions) {
                        self.sendProxyError(client, err, "prefill control request failed");
                        return;
                    }
                    // Graceful local fallback to decode worker when PD handoff fails.
                    _ = self.stats.requests_fallback_local.fetchAdd(1, .monotonic);
                    _ = self.stats.requests_local.fetchAdd(1, .monotonic);
                    var fb_headers_sent = false;
                    _ = self.proxyPost(
                        client,
                        conn_ctx,
                        decode_meta.spec,
                        parsed.target,
                        parsed.content_type,
                        raw_req_headers,
                        decode_body,
                        hints.stream,
                        null,
                        null,
                        .{ .hints = hints, .worker_id = dis.decode_worker_id },
                        &pd_watcher,
                        &fb_headers_sent,
                    ) catch |fb_err| {
                        if (!fb_headers_sent) self.sendProxyError(client, fb_err, "fallback decode worker failed");
                        return;
                    };
                    return;
                };
                defer self.allocator.free(session_handle);

                _ = self.stats.requests_disaggregated.fetchAdd(1, .monotonic);

                // Phase 2 (control plane only): forward decode request carrying X-Hix2-Pd-Session.
                var dec_headers_sent = false;
                _ = self.proxyPost(
                    client,
                    conn_ctx,
                    decode_meta.spec,
                    parsed.target,
                    parsed.content_type,
                    raw_req_headers,
                    decode_body,
                    hints.stream,
                    session_handle,
                    dis.prefill_worker_id,
                    .{ .hints = hints, .worker_id = dis.decode_worker_id },
                    &pd_watcher,
                    &dec_headers_sent,
                ) catch |err| {
                    if (!dec_headers_sent) self.sendProxyError(client, err, "decode worker request failed");
                    return;
                };
            },
        }
    }

    fn invokePdPrefillControl(
        self: *RouterServer,
        conn_ctx: ?*ConnThreadCtx,
        prefill_spec: http_wire.WorkerSpec,
        target_decode_addr: []const u8,
        request_path: []const u8,
        raw_req_headers: []const u8,
        hints: http_wire.PromptHints,
        body: []const u8,
        watcher: *DisconnectWatcher,
    ) ![]u8 {
        if (!http_wire.isLoopbackHost(prefill_spec.host) and http_wire.hasCredentialHeader(raw_req_headers)) {
            return error.InsecureCredentialTransport;
        }
        var prefix_aw = std.Io.Writer.Allocating.init(self.allocator);
        defer prefix_aw.deinit();
        const pw = &prefix_aw.writer;
        try pw.print(
            "{{\"target_decode_addr\":\"{s}\",\"request_path\":\"{s}\",\"estimated_prompt_tokens\":{d},\"prompt_cache_key_hash\":",
            .{ target_decode_addr, request_path, hints.estimated_prompt_tokens },
        );
        if (hints.prompt_cache_key_hash) |kh| {
            try pw.print("{d}", .{kh});
        } else {
            try pw.writeAll("null");
        }
        try pw.writeAll(",\"request_body\":");
        const prefix = prefix_aw.written();
        const body_slice = if (body.len > 0) body else "{}";
        const suffix = "}";
        const content_len = prefix.len + body_slice.len + suffix.len;

        const upstream = try connectUpstreamTimeout(
            self.io,
            prefill_spec.host,
            prefill_spec.port,
            self.cfg.upstream_connect_timeout_ms,
            self.cfg.upstream_io_timeout_ms,
        );
        defer upstream.close(self.io);
        if (conn_ctx) |c| c.setUpstream(self.io, upstream);
        defer if (conn_ctx) |c| c.clearUpstream(self.io);

        const host_hdr = try http_wire.formatHostPortAlloc(self.allocator, prefill_spec.host, prefill_spec.port);
        defer self.allocator.free(host_hdr);
        var hdr_aw = std.Io.Writer.Allocating.init(self.allocator);
        defer hdr_aw.deinit();
        const rw = &hdr_aw.writer;
        try rw.print(
            "POST /v1/hix2/pd_prefill HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n",
            .{ host_hdr, content_len },
        );
        try http_wire.writeForwardedRequestHeaders(rw, raw_req_headers, true, true);
        try rw.writeAll("\r\n");

        // Attach phase-1 upstream to the shared `DisconnectWatcher` so abandoned
        // prefill/KV-transfer work cancels promptly without disabling client
        // receives before phase-2 decode starts.
        watcher.setUpstream(upstream);
        defer watcher.clearUpstream();

        // Stream headers + JSON envelope + body directly (zero full-body copy).
        const send_ok = send_blk: {
            upstream.writeAll(self.io, hdr_aw.written()) catch break :send_blk false;
            upstream.writeAll(self.io, prefix) catch break :send_blk false;
            upstream.writeAll(self.io, body_slice) catch break :send_blk false;
            upstream.writeAll(self.io, suffix) catch break :send_blk false;
            break :send_blk true;
        };
        if (!send_ok) {
            if (watcher.aborted.load(.acquire)) return error.ClientDisconnected;
            return error.PdPrefillFailed;
        }

        const resp = readFullHttpResponseFrom(self.allocator, upstream, self.io, 1024 * 1024) catch |err| {
            if (watcher.aborted.load(.acquire)) return error.ClientDisconnected;
            return err;
        };
        defer self.allocator.free(resp.body);
        if (watcher.aborted.load(.acquire)) return error.ClientDisconnected;
        if (resp.status_code != 200) return error.PdPrefillFailed;

        var parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, resp.body, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.PdPrefillInvalidResponse;
        const sh = parsed.value.object.get("session_handle") orelse return error.PdPrefillMissingSession;
        return switch (sh) {
            .string => |s| if (s.len > 0) try self.allocator.dupe(u8, s) else error.PdPrefillMissingSession,
            .integer => |i| try std.fmt.allocPrint(self.allocator, "{d}", .{i}),
            else => error.PdPrefillInvalidResponse,
        };
    }

    const AffinityOn200 = struct {
        hints: http_wire.PromptHints,
        worker_id: u32,
    };

    fn proxyPost(
        self: *RouterServer,
        client: std.Io.net.Stream,
        conn_ctx: ?*ConnThreadCtx,
        spec: http_wire.WorkerSpec,
        target: []const u8,
        content_type: []const u8,
        raw_req_headers: []const u8,
        body: []const u8,
        stream_requested: bool,
        pd_session: ?[]const u8,
        pd_prefill_id: ?u32,
        affinity_on_200: ?AffinityOn200,
        shared_watcher: ?*DisconnectWatcher,
        headers_sent: *bool,
    ) !u16 {
        if (!http_wire.isLoopbackHost(spec.host) and http_wire.hasCredentialHeader(raw_req_headers)) {
            return error.InsecureCredentialTransport;
        }
        const upstream = try connectUpstreamTimeout(
            self.io,
            spec.host,
            spec.port,
            self.cfg.upstream_connect_timeout_ms,
            self.cfg.upstream_io_timeout_ms,
        );
        defer upstream.close(self.io);
        if (conn_ctx) |c| c.setUpstream(self.io, upstream);
        defer if (conn_ctx) |c| c.clearUpstream(self.io);

        const host_hdr = try http_wire.formatHostPortAlloc(self.allocator, spec.host, spec.port);
        defer self.allocator.free(host_hdr);
        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();
        const w = &aw.writer;
        try w.print(
            "POST {s} HTTP/1.1\r\nHost: {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n",
            .{ target, host_hdr, content_type, body.len },
        );
        try http_wire.writeForwardedRequestHeaders(w, raw_req_headers, true, false);
        if (pd_session) |sh| {
            try w.print("X-Hix2-Pd-Session: {s}\r\n", .{sh});
        }
        if (pd_prefill_id) |pid| {
            try w.print("X-Hix2-Pd-Prefill-Worker: {d}\r\n", .{pid});
        }
        try w.writeAll("\r\n");

        try upstream.writeAll(self.io, aw.written());
        if (body.len > 0) try upstream.writeAll(self.io, body);

        _ = stream_requested;
        // Watch client disconnect for both streaming and non-streaming inference
        // requests so abandoned upstream generation is cancelled promptly.
        return try self.relayRawResponse(client, upstream, true, shared_watcher, headers_sent, affinity_on_200);
    }

    const DisconnectWatcher = struct {
        io: std.Io,
        client: std.Io.net.Stream,
        upstream_mu: std.Io.Mutex = .init,
        upstream: ?UpstreamConn = null,
        done: std.atomic.Value(bool) = .init(false),
        aborted: std.atomic.Value(bool) = .init(false),

        fn setUpstream(ctx: *@This(), u: UpstreamConn) void {
            ctx.upstream_mu.lockUncancelable(ctx.io);
            defer ctx.upstream_mu.unlock(ctx.io);
            ctx.upstream = u;
            if (ctx.aborted.load(.acquire)) {
                u.shutdownBoth(ctx.io);
            }
        }

        fn clearUpstream(ctx: *@This()) void {
            ctx.upstream_mu.lockUncancelable(ctx.io);
            defer ctx.upstream_mu.unlock(ctx.io);
            ctx.upstream = null;
        }

        fn abortActiveUpstream(ctx: *@This()) void {
            ctx.aborted.store(true, .release);
            ctx.upstream_mu.lockUncancelable(ctx.io);
            defer ctx.upstream_mu.unlock(ctx.io);
            if (ctx.upstream) |u| u.shutdownBoth(ctx.io);
        }

        fn run(ctx: *@This()) void {
            if (comptime builtin.os.tag == .linux) {
                const linux = std.os.linux;
                while (!ctx.done.load(.acquire)) {
                    var pfd = [_]linux.pollfd{.{ .fd = ctx.client.socket.handle, .events = 0, .revents = 0 }};
                    const rc = linux.poll(&pfd, 1, 25);
                    if (linux.errno(rc) != .SUCCESS or rc <= 0) continue;
                    // Policy trade-off: TCP sends the same FIN for `close()` and
                    // `shutdown(SHUT_WR)`, so passive `poll()` cannot distinguish
                    // them before response bytes are written. We intentionally
                    // ignore clean read-side FIN (`POLLRDHUP`) so valid half-closed
                    // clients still receive their response; disconnects cancel on
                    // `POLLERR | POLLHUP | POLLNVAL` (including RST once relay writes
                    // resume) and on router shutdown.
                    if ((pfd[0].revents & (linux.POLL.ERR | linux.POLL.HUP | linux.POLL.NVAL)) != 0) {
                        if (!ctx.done.load(.acquire)) {
                            ctx.abortActiveUpstream();
                        }
                        return;
                    }
                }
                return;
            } else if (comptime builtin.os.tag != .windows) {
                while (!ctx.done.load(.acquire)) {
                    // On macOS/BSD, `poll(events = 0)` ignores TCP RST; request `POLL.IN`
                    // and check `SO_ERROR` when `POLL.HUP` fires so RST cancels promptly
                    // while clean `shutdown(SHUT_WR)` (SO_ERROR == 0) still completes.
                    var pfd = [_]std.c.pollfd{.{ .fd = ctx.client.socket.handle, .events = std.c.POLL.IN, .revents = 0 }};
                    const rc = std.c.poll(&pfd, 1, 25);
                    if (rc <= 0) continue;
                    const ev = pfd[0].revents;
                    const hard_err = (ev & (std.c.POLL.ERR | std.c.POLL.NVAL)) != 0;
                    const hup = (ev & std.c.POLL.HUP) != 0;
                    var so_err: c_int = 0;
                    if (hup and !hard_err) {
                        var err_len: std.c.socklen_t = @sizeOf(c_int);
                        if (std.c.getsockopt(ctx.client.socket.handle, std.c.SOL.SOCKET, std.c.SO.ERROR, std.mem.asBytes(&so_err), &err_len) != 0) {
                            so_err = 0;
                        }
                    }
                    if (hard_err or (hup and so_err != 0)) {
                        if (!ctx.done.load(.acquire)) {
                            ctx.abortActiveUpstream();
                        }
                        return;
                    }
                    // Avoid busy-spinning when `POLL.IN`/`POLL.HUP` stays asserted on a
                    // clean write-half EOF or unread pipelined bytes.
                    ctx.io.sleep(.fromMilliseconds(25), .awake) catch return;
                }
                return;
            }
            var b: [1]u8 = undefined;
            while (!ctx.done.load(.acquire)) {
                const n = readStreamSome(ctx.client, ctx.io, &b) catch |err| {
                    // Timeout / would-block on an idle live SSE client is NOT EOF.
                    if (std.mem.eql(u8, @errorName(err), "WouldBlock") or
                        std.mem.eql(u8, @errorName(err), "Timeout"))
                    {
                        continue;
                    }
                    if (!ctx.done.load(.acquire)) {
                        ctx.abortActiveUpstream();
                    }
                    return;
                };
                if (n == 0) {
                    // Write-half close (shutdown(SHUT_WR)) is not a full disconnect.
                    return;
                }
            }
        }
    };

    fn relayRawResponse(
        self: *RouterServer,
        client: std.Io.net.Stream,
        upstream: UpstreamConn,
        watch_disconnect: bool,
        shared_watcher: ?*DisconnectWatcher,
        headers_sent: *bool,
        affinity_on_200: ?AffinityOn200,
    ) !u16 {
        var local_watcher = DisconnectWatcher{
            .io = self.io,
            .client = client,
            .upstream = upstream,
        };
        const watcher_ctx: *DisconnectWatcher = shared_watcher orelse &local_watcher;
        if (shared_watcher) |sw| sw.setUpstream(upstream);
        defer if (shared_watcher) |sw| sw.clearUpstream();

        var watcher_thr: ?std.Thread = null;
        if (watch_disconnect and shared_watcher == null) {
            // Clear the request-read timeout while watching an idle live SSE client.
            setSocketReadTimeout(client, 0);
            watcher_thr = std.Thread.spawn(.{}, DisconnectWatcher.run, .{&local_watcher}) catch null;
        }
        defer {
            if (shared_watcher == null) {
                local_watcher.done.store(true, .release);
                if (watcher_thr) |t| {
                    client.shutdown(self.io, .recv) catch {};
                    t.join();
                }
                if (local_watcher.aborted.load(.acquire)) {
                    _ = self.stats.requests_aborted_disconnect.fetchAdd(1, .monotonic);
                }
            }
        }

        var head_buf = std.ArrayList(u8).empty;
        defer head_buf.deinit(self.allocator);
        var tmp: [4096]u8 = undefined;
        var parsed_opt: ?http_wire.ParsedHttpResponse = null;

        while (true) {
            const n = upstream.readSome(self.io, &tmp) catch |err| {
                if (watcher_ctx.aborted.load(.acquire)) return 0;
                return err;
            };
            if (n == 0) break;
            if (parsed_opt == null) {
                try head_buf.appendSlice(self.allocator, tmp[0..n]);
                // Forward any informational 1xx responses (other than 101 Switching
                // Protocols) verbatim before handling CORS, affinity, and final status.
                while (try http_wire.parseResponseHeaders(head_buf.items)) |pr| {
                    if (pr.status_code >= 100 and pr.status_code < 200 and pr.status_code != 101) {
                        writeStreamAll(client, self.io, head_buf.items[0..pr.header_end]) catch {
                            watcher_ctx.aborted.store(true, .release);
                            upstream.shutdownBoth(self.io);
                            return pr.status_code;
                        };
                        const rem_len = head_buf.items.len - pr.header_end;
                        if (rem_len > 0) {
                            std.mem.copyForwards(u8, head_buf.items[0..rem_len], head_buf.items[pr.header_end..]);
                        }
                        head_buf.items.len = rem_len;
                        continue;
                    }
                    parsed_opt = pr;
                    if (pr.status_code == 200) {
                        if (affinity_on_200) |aff| {
                            self.mu.lockUncancelable(self.io);
                            self.recordAffinityLocked(aff.hints, aff.worker_id);
                            self.mu.unlock(self.io);
                        }
                    }
                    const head_with_line_end = head_buf.items[0 .. pr.header_end - 2];
                    const body_prefix = head_buf.items[pr.header_end..];
                    const has_acao = http_wire.containsIgnoreCase(head_with_line_end, "\naccess-control-allow-origin:");
                    headers_sent.* = true;
                    const write_ok = write_blk: {
                        if (has_acao) {
                            writeStreamAll(client, self.io, head_buf.items) catch break :write_blk false;
                        } else {
                            writeStreamAll(client, self.io, head_with_line_end) catch break :write_blk false;
                            writeStreamAll(client, self.io, http_wire.CORS_HEADERS) catch break :write_blk false;
                            writeStreamAll(client, self.io, "\r\n") catch break :write_blk false;
                            if (body_prefix.len > 0) writeStreamAll(client, self.io, body_prefix) catch break :write_blk false;
                        }
                        break :write_blk true;
                    };
                    if (!write_ok) {
                        watcher_ctx.aborted.store(true, .release);
                        upstream.shutdownBoth(self.io);
                        return pr.status_code;
                    }
                    head_buf.clearAndFree(self.allocator);
                    break;
                }
                if (parsed_opt == null and head_buf.items.len > http_wire.MAX_HEADER_BYTES) {
                    return error.HeadersTooLarge;
                }
            } else {
                writeStreamAll(client, self.io, tmp[0..n]) catch {
                    watcher_ctx.aborted.store(true, .release);
                    upstream.shutdownBoth(self.io);
                    return parsed_opt.?.status_code;
                };
            }
        }

        if (parsed_opt) |pr| return pr.status_code;
        return if (watcher_ctx.aborted.load(.acquire)) 0 else error.InvalidHttpResponse;
    }
};

// ===========================================================================
// Loopback Multi-Mock-Worker Integration Tests
// ===========================================================================

const MockWorkerMode = enum {
    both,
    prefill_ok,
    prefill_fail,
    decode,
    sse_slow,
};

const MockWorker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    listener: std.Io.net.Server,
    port: u16,
    mode: MockWorkerMode,
    worker_label: []const u8,
    healthy: std.atomic.Value(bool) = .init(true),
    minimal_health: std.atomic.Value(bool) = .init(false),
    alt_fingerprint: std.atomic.Value(bool) = .init(false),
    supports_audio: std.atomic.Value(bool) = .init(true),
    prefill_hold: std.atomic.Value(bool) = .init(false),
    stop_flag: std.atomic.Value(bool) = .init(false),
    hit_chat: std.atomic.Value(u32) = .init(0),
    hit_pd_prefill: std.atomic.Value(u32) = .init(0),
    saw_pd_session: std.atomic.Value(bool) = .init(false),
    saw_target_decode_addr: std.atomic.Value(bool) = .init(false),
    saw_prompt_cache_key_in_pd_body: std.atomic.Value(bool) = .init(false),
    sse_aborted_early: std.atomic.Value(bool) = .init(false),
    thr: ?std.Thread = null,

    fn init(allocator: std.mem.Allocator, io: std.Io, mode: MockWorkerMode, label: []const u8) !*MockWorker {
        const addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
        const listener = try addr.listen(io, .{ .reuse_address = true });
        const self = try allocator.create(MockWorker);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .listener = listener,
            .port = listener.socket.address.getPort(),
            .mode = mode,
            .worker_label = label,
        };
        return self;
    }

    fn start(self: *MockWorker) !void {
        self.thr = try std.Thread.spawn(.{}, run, .{self});
    }

    fn stopAndDeinit(self: *MockWorker) void {
        self.stop_flag.store(true, .release);
        if (std.Io.net.IpAddress.parse("127.0.0.1", self.port)) |addr| {
            if (addr.connect(self.io, .{ .mode = .stream })) |s| s.close(self.io) else |_| {}
        } else |_| {}
        if (self.thr) |t| t.join();
        self.listener.deinit(self.io);
        self.allocator.destroy(self);
    }

    fn run(self: *MockWorker) void {
        while (!self.stop_flag.load(.acquire)) {
            const client = self.listener.accept(self.io) catch {
                if (self.stop_flag.load(.acquire)) break;
                continue;
            };
            if (self.stop_flag.load(.acquire)) {
                client.close(self.io);
                break;
            }
            self.handle(client);
            client.close(self.io);
        }
    }

    fn handle(self: *MockWorker, client: std.Io.net.Stream) void {
        const req = readFullHttpRequest(self.allocator, client, self.io, 2 * 1024 * 1024) catch return;
        defer self.allocator.free(req.raw);
        defer if (req.body_owned) self.allocator.free(req.body);

        const path = req.parsed.path;
        if (std.mem.eql(u8, path, "/health")) {
            if (!self.healthy.load(.acquire)) {
                const r = http_wire.buildJsonErrorResponse(self.allocator, "503 Service Unavailable", "unhealthy", "down") catch return;
                defer self.allocator.free(r);
                writeStreamAll(client, self.io, r) catch {};
                return;
            }
            const fp_hex: []const u8 = if (self.alt_fingerprint.load(.acquire))
                "ffeeddccbbaa99887766554433221100"
            else
                "0102030405060708090a0b0c0d0e0f10";
            const body = if (self.minimal_health.load(.acquire))
                self.allocator.dupe(u8, "{\"status\":\"ok\",\"max_seq_len\":262144,\"supports_vision\":false}") catch return
            else
                std.fmt.allocPrint(
                    self.allocator,
                    "{{\"status\":\"ok\",\"active_seqs\":0,\"queued_prefill_tokens\":0,\"free_kv_bytes\":40000000000,\"ewma_itl_p95_ms\":15.0,\"max_seq_len\":262144,\"supports_vision\":true,\"supports_audio\":{},\"kv_dtype\":1,\"tp_size\":2,\"quant_kind\":5,\"model_fingerprint\":\"{s}\",\"model_id\":\"mock-qwen4\",\"steer_salt\":\"00000000000000000000000000000000\",\"pd_ingest_addr\":\"127.0.0.1:{d}\"}}",
                    .{ self.supports_audio.load(.acquire), fp_hex, self.port },
                ) catch return;
            defer self.allocator.free(body);
            const r = http_wire.buildJsonOkResponse(self.allocator, body) catch return;
            defer self.allocator.free(r);
            writeStreamAll(client, self.io, r) catch {};
            return;
        }

        if (std.mem.eql(u8, path, "/v1/models")) {
            const body = "{\"object\":\"list\",\"data\":[{\"id\":\"mock-qwen4\",\"object\":\"model\"}]}";
            const r = http_wire.buildJsonOkResponse(self.allocator, body) catch return;
            defer self.allocator.free(r);
            writeStreamAll(client, self.io, r) catch {};
            return;
        }

        if (std.mem.eql(u8, path, "/v1/hix2/pd_prefill")) {
            _ = self.hit_pd_prefill.fetchAdd(1, .monotonic);
            if (std.mem.indexOf(u8, req.body, "\"target_decode_addr\":\"127.0.0.1:") != null) {
                self.saw_target_decode_addr.store(true, .release);
            }
            if (std.mem.indexOf(u8, req.body, "\"prompt_cache_key\":") != null) {
                self.saw_prompt_cache_key_in_pd_body.store(true, .release);
            }
            if (self.prefill_hold.load(.acquire)) {
                // Hold phase-1 open until the router cancels the socket or stop_flag fires.
                var drain: [64]u8 = undefined;
                var waited: usize = 0;
                while (!self.stop_flag.load(.acquire) and waited < 40) : (waited += 1) {
                    const n = readStreamSome(client, self.io, &drain) catch break;
                    if (n == 0) break;
                    self.io.sleep(.fromMilliseconds(25), .awake) catch break;
                }
                return;
            }
            if (self.mode == .prefill_fail) {
                const r = http_wire.buildJsonErrorResponse(self.allocator, "500 Internal Server Error", "pd_error", "prefill failed") catch return;
                defer self.allocator.free(r);
                writeStreamAll(client, self.io, r) catch {};
                return;
            }
            const body = "{\"session_handle\":\"pd-sess-99\",\"cached_tokens\":65536}";
            const r = http_wire.buildJsonOkResponse(self.allocator, body) catch return;
            defer self.allocator.free(r);
            writeStreamAll(client, self.io, r) catch {};
            return;
        }

        _ = self.hit_chat.fetchAdd(1, .monotonic);
        if (std.mem.indexOf(u8, req.raw, "X-Hix2-Pd-Session: pd-sess-99") != null) {
            self.saw_pd_session.store(true, .release);
        }

        if (self.mode == .sse_slow) {
            const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            writeStreamAll(client, self.io, hdr) catch {
                self.sse_aborted_early.store(true, .release);
                return;
            };
            var seq: usize = 0;
            while (seq < 40) : (seq += 1) {
                const chunk = std.fmt.allocPrint(self.allocator, "data: {{\"tok\":{d}}}\n\n", .{seq}) catch return;
                defer self.allocator.free(chunk);
                writeStreamAll(client, self.io, chunk) catch {
                    self.sse_aborted_early.store(true, .release);
                    return;
                };
                std.Io.sleep(self.io, .fromMilliseconds(20), .awake) catch {};
            }
            return;
        }

        const body = std.fmt.allocPrint(
            self.allocator,
            "{{\"worker\":\"{s}\",\"path\":\"{s}\",\"choices\":[{{\"message\":{{\"content\":\"ok\"}}}}]}}",
            .{ self.worker_label, path },
        ) catch return;
        defer self.allocator.free(body);
        const r = http_wire.buildJsonOkResponse(self.allocator, body) catch return;
        defer self.allocator.free(r);
        writeStreamAll(client, self.io, r) catch {};
    }
};

fn loopbackHttpGet(allocator: std.mem.Allocator, io: std.Io, port: u16, path: []const u8) ![]u8 {
    const s = try connectTcpHostPort(io, "127.0.0.1", port);
    defer s.close(io);
    const req = try std.fmt.allocPrint(allocator, "GET {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", .{path});
    defer allocator.free(req);
    try writeStreamAll(s, io, req);
    const resp = try readFullHttpResponse(allocator, s, io, 2 * 1024 * 1024);
    return resp.body;
}

fn loopbackHttpPost(allocator: std.mem.Allocator, io: std.Io, port: u16, path: []const u8, body: []const u8) !struct { status: u16, body: []u8 } {
    const s = try connectTcpHostPort(io, "127.0.0.1", port);
    defer s.close(io);
    const req = try std.fmt.allocPrint(allocator, "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ path, body.len, body });
    defer allocator.free(req);
    try writeStreamAll(s, io, req);
    const resp = try readFullHttpResponse(allocator, s, io, 2 * 1024 * 1024);
    return .{ .status = resp.status_code, .body = resp.body };
}

test "RouterServer unified pool, warm affinity, /health, /v1/models, and /v1/hix2/router_stats" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w1 = try MockWorker.init(alloc, io, .both, "w1");
    defer w1.stopAndDeinit();
    try w1.start();
    const w2 = try MockWorker.init(alloc, io, .both, "w2");
    defer w2.stopAndDeinit();
    try w2.start();

    const url1 = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w1.port});
    defer alloc.free(url1);
    const url2 = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w2.port});
    defer alloc.free(url2);
    const specs = [_]http_wire.WorkerSpec{
        try http_wire.parseWorkerSpec(url1),
        try http_wire.parseWorkerSpec(url2),
    };

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .pd_threshold_tokens = 16,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    const health = try loopbackHttpGet(alloc, io, srv.bound_port, "/health");
    defer alloc.free(health);
    try std.testing.expect(std.mem.indexOf(u8, health, "\"workers_healthy\":2") != null);

    const models = try loopbackHttpGet(alloc, io, srv.bound_port, "/v1/models");
    defer alloc.free(models);
    try std.testing.expect(std.mem.indexOf(u8, models, "mock-qwen4") != null);

    const r1 = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/chat/completions", "{\"prompt_cache_key\":\"sess-A\",\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}]}");
    defer alloc.free(r1.body);
    try std.testing.expectEqual(@as(u16, 200), r1.status);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"worker\":\"w1\"") != null);

    // Follow-up Anthropic /v1/messages and OpenAI /v1/responses with same cache key stay pinned locally on w1.
    const r2 = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/messages", "{\"prompt_cache_key\":\"sess-A\",\"messages\":[{\"role\":\"user\",\"content\":\"follow up\"}]}");
    defer alloc.free(r2.body);
    try std.testing.expectEqual(@as(u16, 200), r2.status);
    try std.testing.expect(std.mem.indexOf(u8, r2.body, "\"worker\":\"w1\"") != null);

    const r3 = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/responses", "{\"prompt_cache_key\":\"sess-A\",\"input\":\"responses turn\"}");
    defer alloc.free(r3.body);
    try std.testing.expectEqual(@as(u16, 200), r3.status);
    try std.testing.expect(std.mem.indexOf(u8, r3.body, "\"worker\":\"w1\"") != null);

    const stats = try loopbackHttpGet(alloc, io, srv.bound_port, "/v1/hix2/router_stats");
    defer alloc.free(stats);
    try std.testing.expect(std.mem.indexOf(u8, stats, "\"requests_local\":3") != null);
    try std.testing.expect(std.mem.indexOf(u8, stats, "\"requests_warm_affinity\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, stats, "\"requests_disaggregated\":0") != null);
}

test "RouterServer cold PD orchestration, warm follow-up pinning, and graceful local fallback" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const pf = try MockWorker.init(alloc, io, .prefill_ok, "pf");
    defer pf.stopAndDeinit();
    try pf.start();
    const dec = try MockWorker.init(alloc, io, .decode, "dec");
    defer dec.stopAndDeinit();
    try dec.start();

    const up = try std.fmt.allocPrint(alloc, "prefill=http://127.0.0.1:{d}", .{pf.port});
    defer alloc.free(up);
    const ud = try std.fmt.allocPrint(alloc, "decode=http://127.0.0.1:{d}", .{dec.port});
    defer alloc.free(ud);
    const specs = [_]http_wire.WorkerSpec{
        try http_wire.parseWorkerSpec(up),
        try http_wire.parseWorkerSpec(ud),
    };

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .pd_threshold_tokens = 16,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    // 1. Cold prompt >= 16 tokens triggers two-phase PD orchestration (control plane only).
    const cold_body = "{\"prompt_cache_key\":\"sess-pd\",\"messages\":[{\"role\":\"user\",\"content\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}]}";
    const r1 = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/chat/completions", cold_body);
    defer alloc.free(r1.body);
    try std.testing.expectEqual(@as(u16, 200), r1.status);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"worker\":\"dec\"") != null);
    try std.testing.expectEqual(@as(u32, 1), pf.hit_pd_prefill.load(.monotonic));
    try std.testing.expect(pf.saw_target_decode_addr.load(.acquire));
    try std.testing.expect(!pf.saw_prompt_cache_key_in_pd_body.load(.acquire));
    try std.testing.expect(dec.saw_pd_session.load(.acquire));

    // 2. Warm follow-up with same prompt_cache_key stays pinned locally on decode (no PD call!).
    const r2 = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/completions", "{\"prompt_cache_key\":\"sess-pd\",\"prompt\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"}");
    defer alloc.free(r2.body);
    try std.testing.expectEqual(@as(u16, 200), r2.status);
    try std.testing.expectEqual(@as(u32, 1), pf.hit_pd_prefill.load(.monotonic));

    // 3. When prefill worker fails PD control call, router gracefully falls back to decode locally.
    pf.mode = .prefill_fail;
    const r3 = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/chat/completions", "{\"prompt_cache_key\":\"sess-fb\",\"messages\":[{\"role\":\"user\",\"content\":\"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\"}]}");
    defer alloc.free(r3.body);
    try std.testing.expectEqual(@as(u16, 200), r3.status);
    try std.testing.expect(std.mem.indexOf(u8, r3.body, "\"worker\":\"dec\"") != null);

    // 4. When prefill worker becomes unhealthy, router falls back locally without calling prefill.
    pf.healthy.store(false, .release);
    srv.pollAllWorkersOnce();
    const r4 = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/chat/completions", "{\"prompt_cache_key\":\"sess-down\",\"messages\":[{\"role\":\"user\",\"content\":\"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd\"}]}");
    defer alloc.free(r4.body);
    try std.testing.expectEqual(@as(u16, 200), r4.status);
    try std.testing.expectEqual(@as(u32, 2), pf.hit_pd_prefill.load(.monotonic));

    try std.testing.expectEqual(@as(u64, 1), srv.stats.requests_disaggregated.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 2), srv.stats.requests_fallback_local.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 1), srv.stats.requests_warm_affinity.load(.monotonic));
}

test "RouterServer SSE streaming passthrough propagates client disconnect abort" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w = try MockWorker.init(alloc, io, .sse_slow, "sse");
    defer w.stopAndDeinit();
    try w.start();

    const u = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w.port});
    defer alloc.free(u);
    const specs = [_]http_wire.WorkerSpec{try http_wire.parseWorkerSpec(u)};

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    const body = "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"stream me\"}]}";
    const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
    const req = try std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
    defer alloc.free(req);
    try writeStreamAll(s, io, req);

    // Read the first SSE event, then disconnect immediately.
    var buf: [512]u8 = undefined;
    const n = try readStreamSome(s, io, &buf);
    try std.testing.expect(n > 0);
    s.close(io);

    // Give the watcher + upstream worker + relay defer a brief moment to settle.
    var tries: usize = 0;
    while (tries < 50 and (!w.sse_aborted_early.load(.acquire) or srv.stats.requests_aborted_disconnect.load(.monotonic) == 0)) : (tries += 1) {
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    }
    try std.testing.expect(w.sse_aborted_early.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), srv.stats.requests_aborted_disconnect.load(.monotonic));
}

test "putBoundedAffinity enforces max_affinity_entries with FIFO eviction" {
    const alloc = std.testing.allocator;
    var map = std.AutoHashMap(u64, u32).init(alloc);
    defer map.deinit();
    var ring = std.ArrayList(u64).empty;
    defer ring.deinit(alloc);
    var cursor: usize = 0;

    RouterServer.putBoundedAffinity(alloc, &map, &ring, &cursor, 2, 10, 1);
    RouterServer.putBoundedAffinity(alloc, &map, &ring, &cursor, 2, 20, 2);
    RouterServer.putBoundedAffinity(alloc, &map, &ring, &cursor, 2, 30, 3);
    try std.testing.expectEqual(@as(usize, 2), map.count());
    try std.testing.expect(map.get(10) == null);
    try std.testing.expectEqual(@as(?u32, 2), map.get(20));
    try std.testing.expectEqual(@as(?u32, 3), map.get(30));

    // Updating an existing key does not evict another entry.
    RouterServer.putBoundedAffinity(alloc, &map, &ring, &cursor, 2, 20, 4);
    try std.testing.expectEqual(@as(usize, 2), map.count());
    try std.testing.expectEqual(@as(?u32, 4), map.get(20));
    try std.testing.expectEqual(@as(?u32, 3), map.get(30));
}

test "lookupHostBounded enforces expired deadline without blocking" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    var addrs: [16]std.Io.net.IpAddress = undefined;
    const expired = nowMonotonicMs();
    try std.testing.expectError(
        error.ConnectTimeout,
        lookupHostBounded(threaded.io(), "example.invalid", 80, expired, &addrs),
    );
}

test "router answers OPTIONS CORS preflight on inference routes with 204" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const spec = [_]http_wire.WorkerSpec{
        try http_wire.parseWorkerSpec("both=http://127.0.0.1:1"),
    };
    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &spec,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();

    var stop_flag = std.atomic.Value(bool).init(false);
    const run_thr = try std.Thread.spawn(.{}, struct {
        fn run(s: *RouterServer, sf: *std.atomic.Value(bool)) void {
            s.run(sf) catch {};
        }
    }.run, .{ &srv, &stop_flag });
    defer {
        stop_flag.store(true, .release);
        srv.wakeStop(&stop_flag);
        run_thr.join();
    }

    const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
    defer s.close(io);
    try writeStreamAll(
        s,
        io,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://app.example\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: authorization, content-type\r\nConnection: close\r\n\r\n",
    );
    var rbuf: [2048]u8 = undefined;
    var rlen: usize = 0;
    while (rlen < rbuf.len) {
        const n = try readStreamSome(s, io, rbuf[rlen..]);
        if (n == 0) break;
        rlen += n;
    }
    const resp = rbuf[0..rlen];
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 204 No Content\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, resp, "Access-Control-Allow-Origin: *\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, resp, "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, resp, "authorization") != null);
    try std.testing.expect(std.mem.indexOf(u8, resp, "anthropic-version") != null);

    // Unknown routes still return 404 for OPTIONS.
    const s2 = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
    defer s2.close(io);
    try writeStreamAll(s2, io, "OPTIONS /does-not-exist HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    var rlen2: usize = 0;
    while (rlen2 < rbuf.len) {
        const n = try readStreamSome(s2, io, rbuf[rlen2..]);
        if (n == 0) break;
        rlen2 += n;
    }
    try std.testing.expect(std.mem.startsWith(u8, rbuf[0..rlen2], "HTTP/1.1 404 Not Found\r\n"));
}

test "RouterServer rejects multi-worker routing when compatibility fields are omitted" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w1 = try MockWorker.init(alloc, io, .both, "w1");
    defer w1.stopAndDeinit();
    w1.minimal_health.store(true, .release);
    try w1.start();
    const w2 = try MockWorker.init(alloc, io, .both, "w2");
    defer w2.stopAndDeinit();
    w2.minimal_health.store(true, .release);
    try w2.start();

    const url1 = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w1.port});
    defer alloc.free(url1);
    const url2 = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w2.port});
    defer alloc.free(url2);
    const specs = [_]http_wire.WorkerSpec{
        try http_wire.parseWorkerSpec(url1),
        try http_wire.parseWorkerSpec(url2),
    };

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    const resp = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer alloc.free(resp.body);
    try std.testing.expectEqual(@as(u16, 503), resp.status);
    try std.testing.expect(std.mem.indexOf(u8, resp.body, "compatibility fields missing") != null);
}

test "RouterServer rejects mixed model_fingerprint pool with 503" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w1 = try MockWorker.init(alloc, io, .both, "w1");
    defer w1.stopAndDeinit();
    try w1.start();
    const w2 = try MockWorker.init(alloc, io, .both, "w2");
    defer w2.stopAndDeinit();
    w2.alt_fingerprint.store(true, .release);
    try w2.start();

    const url1 = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w1.port});
    defer alloc.free(url1);
    const url2 = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w2.port});
    defer alloc.free(url2);
    const specs = [_]http_wire.WorkerSpec{
        try http_wire.parseWorkerSpec(url1),
        try http_wire.parseWorkerSpec(url2),
    };

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    const resp = try loopbackHttpPost(alloc, io, srv.bound_port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer alloc.free(resp.body);
    try std.testing.expectEqual(@as(u16, 503), resp.status);
    try std.testing.expect(std.mem.indexOf(u8, resp.body, "different model fingerprints") != null);
}

test "relayRawResponse injects CORS headers when upstream omits Access-Control-Allow-Origin" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w = try MockWorker.init(alloc, io, .both, "cors-test");
    defer w.stopAndDeinit();
    try w.start();

    const url = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w.port});
    defer alloc.free(url);
    const specs = [_]http_wire.WorkerSpec{try http_wire.parseWorkerSpec(url)};

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    // Spawn a tiny raw upstream that omits CORS headers entirely.
    const raw_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var raw_srv = try raw_addr.listen(io, .{ .reuse_address = true });
    defer raw_srv.deinit(io);
    const raw_port = raw_srv.socket.address.getPort();
    const raw_thr = try std.Thread.spawn(.{}, struct {
        fn run(l: *std.Io.net.Server, thread_io: std.Io) void {
            const c = l.accept(thread_io) catch return;
            defer c.close(thread_io);
            var buf: [512]u8 = undefined;
            _ = readStreamSome(c, thread_io, &buf) catch {};
            writeStreamAll(c, thread_io, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}") catch {};
        }
    }.run, .{ &raw_srv, io });
    defer raw_thr.join();

    // Connect a loopback client pair so we can inspect the exact raw relayed headers.
    const cap_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var cap_srv = try cap_addr.listen(io, .{ .reuse_address = true });
    defer cap_srv.deinit(io);
    const cap_port = cap_srv.socket.address.getPort();
    const client_end = try connectTcpHostPort(io, "127.0.0.1", cap_port);
    defer client_end.close(io);
    const server_end = try cap_srv.accept(io);
    defer server_end.close(io);

    const up = try connectUpstreamTimeout(io, "127.0.0.1", raw_port, 2_000, 2_000);
    defer up.close(io);
    try up.writeAll(io, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    var headers_sent = false;
    const status = try srv.relayRawResponse(server_end, up, false, null, &headers_sent, null);
    server_end.shutdown(io, .send) catch {};
    try std.testing.expectEqual(@as(u16, 200), status);
    try std.testing.expect(headers_sent);

    var rbuf: [2048]u8 = undefined;
    var rlen: usize = 0;
    while (rlen < rbuf.len) {
        const n = try readStreamSome(client_end, io, rbuf[rlen..]);
        if (n == 0) break;
        rlen += n;
    }
    const got = rbuf[0..rlen];
    try std.testing.expect(std.mem.indexOf(u8, got, "Access-Control-Allow-Origin: *\r\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, got, "\r\n\r\n{}"));
}

test "pollAllWorkersOnce resets pd_ingest_addr to worker host:port when omitted" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w = try MockWorker.init(alloc, io, .both, "reset-ingest");
    defer w.stopAndDeinit();
    try w.start();

    const url = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w.port});
    defer alloc.free(url);
    const specs = [_]http_wire.WorkerSpec{try http_wire.parseWorkerSpec(url)};

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();

    // Simulate a previously advertised custom ingest override and stale dynamic load.
    srv.mu.lockUncancelable(io);
    if (srv.metas.items[0].pd_ingest_owned) alloc.free(srv.metas.items[0].pd_ingest_addr);
    srv.metas.items[0].pd_ingest_addr = try alloc.dupe(u8, "10.9.9.9:19999");
    srv.metas.items[0].pd_ingest_owned = true;
    srv.metas.items[0].reported_active_seqs = 7;
    try srv.registry.upsertWorker(.{
        .id = srv.metas.items[0].id,
        .role = .both,
        .capabilities = defaultCaps(),
        .health = .{
            .healthy = true,
            .active_seqs = 7,
            .queued_prefill_tokens = 999_999,
            .free_kv_bytes = 123,
            .ewma_itl_p95_ms = 55.0,
        },
    });
    srv.mu.unlock(io);

    // Switch MockWorker to minimal health (omits pd_ingest_addr and telemetry) and poll.
    w.minimal_health.store(true, .release);
    srv.pollAllWorkersOnce();

    const expected = try std.fmt.allocPrint(alloc, "127.0.0.1:{d}", .{w.port});
    defer alloc.free(expected);
    try std.testing.expectEqualStrings(expected, srv.metas.items[0].pd_ingest_addr);
    try std.testing.expectEqual(@as(u32, 0), srv.metas.items[0].reported_active_seqs);
    const entry = srv.findEntryLocked(srv.metas.items[0].id).?;
    try std.testing.expect(entry.health.healthy);
    try std.testing.expectEqual(@as(u32, 0), entry.health.active_seqs);
    try std.testing.expectEqual(@as(u64, 0), entry.health.queued_prefill_tokens);
    try std.testing.expectEqual(defaultHealth().free_kv_bytes, entry.health.free_kv_bytes);
    try std.testing.expectEqual(@as(f32, 0.0), entry.health.ewma_itl_p95_ms);
}

test "lookupHostBounded deduplicates in-flight (host, port) lookups" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const fake = try std.heap.page_allocator.create(DnsLookupState);
    fake.* = .{ .io = io, .port = 8080, .slot_idx = 0, .refs = .init(1) };
    const host = "dedup.invalid";
    @memcpy(fake.host_buf[0..host.len], host);
    fake.host_len = host.len;

    dns_mu.lockUncancelable(io);
    dns_slots[0] = fake;
    dns_mu.unlock(io);
    defer {
        dns_mu.lockUncancelable(io);
        dns_slots[0] = null;
        dns_mu.unlock(io);
        fake.release();
    }

    var addrs: [16]std.Io.net.IpAddress = undefined;
    try std.testing.expectError(
        error.ConnectTimeout,
        lookupHostBounded(io, host, 8080, nowMonotonicMs() + 15, &addrs),
    );
    // No duplicate slot was populated and the existing slot refcount returned to 1.
    try std.testing.expectEqual(@as(usize, 1), fake.refs.load(.acquire));
    for (dns_slots[1..]) |s| try std.testing.expect(s == null);
}

test "relayRawResponse skips informational 100 Continue before CORS injection and 200 status" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const spec = [_]http_wire.WorkerSpec{try http_wire.parseWorkerSpec("both=http://127.0.0.1:1")};
    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &spec,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();

    const raw_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var raw_srv = try raw_addr.listen(io, .{ .reuse_address = true });
    defer raw_srv.deinit(io);
    const raw_port = raw_srv.socket.address.getPort();
    const raw_thr = try std.Thread.spawn(.{}, struct {
        fn run(l: *std.Io.net.Server, thread_io: std.Io) void {
            const c = l.accept(thread_io) catch return;
            defer c.close(thread_io);
            var buf: [512]u8 = undefined;
            _ = readStreamSome(c, thread_io, &buf) catch {};
            writeStreamAll(
                c,
                thread_io,
                "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
            ) catch {};
        }
    }.run, .{ &raw_srv, io });
    defer raw_thr.join();

    const cap_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var cap_srv = try cap_addr.listen(io, .{ .reuse_address = true });
    defer cap_srv.deinit(io);
    const cap_port = cap_srv.socket.address.getPort();
    const client_end = try connectTcpHostPort(io, "127.0.0.1", cap_port);
    defer client_end.close(io);
    const server_end = try cap_srv.accept(io);
    defer server_end.close(io);

    const up = try connectUpstreamTimeout(io, "127.0.0.1", raw_port, 2_000, 2_000);
    defer up.close(io);
    try up.writeAll(io, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    var headers_sent = false;
    const status = try srv.relayRawResponse(server_end, up, false, null, &headers_sent, null);
    server_end.shutdown(io, .send) catch {};
    try std.testing.expectEqual(@as(u16, 200), status);

    var rbuf: [2048]u8 = undefined;
    var rlen: usize = 0;
    while (rlen < rbuf.len) {
        const n = try readStreamSome(client_end, io, rbuf[rlen..]);
        if (n == 0) break;
        rlen += n;
    }
    const got = rbuf[0..rlen];
    try std.testing.expect(std.mem.startsWith(u8, got, "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, got, "Access-Control-Allow-Origin: *\r\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, got, "\r\n\r\n{}"));
}

test "proxyPost completes response when client half-closes via shutdown(.send)" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w = try MockWorker.init(alloc, io, .both, "half-close");
    defer w.stopAndDeinit();
    try w.start();

    const url = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w.port});
    defer alloc.free(url);
    const specs = [_]http_wire.WorkerSpec{try http_wire.parseWorkerSpec(url)};

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
    defer s.close(io);
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const req = try std.fmt.allocPrint(
        alloc,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ body.len, body },
    );
    defer alloc.free(req);
    try writeStreamAll(s, io, req);
    // Half-close write side while still waiting to read the full response.
    s.shutdown(io, .send) catch {};

    const resp = try readFullHttpResponse(alloc, s, io, 1024 * 1024);
    defer alloc.free(resp.body);
    try std.testing.expectEqual(@as(u16, 200), resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, resp.body, "\"worker\":\"half-close\"") != null);
    try std.testing.expectEqual(@as(u64, 0), srv.stats.requests_aborted_disconnect.load(.monotonic));
}

test "router rejects mismatched model name with 404 model_not_found" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w = try MockWorker.init(alloc, io, .both, "model-check");
    defer w.stopAndDeinit();
    try w.start();

    const url = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w.port});
    defer alloc.free(url);
    const specs = [_]http_wire.WorkerSpec{try http_wire.parseWorkerSpec(url)};

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    // Compressed Content-Encoding -> 415 fail-closed without forwarding to worker.
    {
        const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
        defer s.close(io);
        const body = "\x1f\x8b\x08\x00fake-gzip";
        const req = try std.fmt.allocPrint(
            alloc,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer alloc.free(req);
        try writeStreamAll(s, io, req);
        const resp = try readFullHttpResponse(alloc, s, io, 1024 * 1024);
        defer alloc.free(resp.body);
        try std.testing.expectEqual(@as(u16, 415), resp.status_code);
        try std.testing.expect(std.mem.indexOf(u8, resp.body, "unsupported_media_type") != null);
        try std.testing.expectEqual(@as(u32, 0), w.hit_chat.load(.monotonic));
    }

    // Mismatched model -> 404 without forwarding to worker.
    {
        const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
        defer s.close(io);
        const body = "{\"model\":\"wrong-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const req = try std.fmt.allocPrint(
            alloc,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer alloc.free(req);
        try writeStreamAll(s, io, req);
        const resp = try readFullHttpResponse(alloc, s, io, 1024 * 1024);
        defer alloc.free(resp.body);
        try std.testing.expectEqual(@as(u16, 404), resp.status_code);
        try std.testing.expect(std.mem.indexOf(u8, resp.body, "model_not_found") != null);
        try std.testing.expectEqual(@as(u32, 0), w.hit_chat.load(.monotonic));
    }

    // Matching model -> 200 forwarded to worker.
    {
        const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
        defer s.close(io);
        const body = "{\"model\":\"mock-qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const req = try std.fmt.allocPrint(
            alloc,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer alloc.free(req);
        try writeStreamAll(s, io, req);
        const resp = try readFullHttpResponse(alloc, s, io, 1024 * 1024);
        defer alloc.free(resp.body);
        try std.testing.expectEqual(@as(u16, 200), resp.status_code);
        try std.testing.expectEqual(@as(u32, 1), w.hit_chat.load(.monotonic));
    }

    // Worker omitting `model_id` on /health -> named model fails closed with 404.
    {
        w.minimal_health.store(true, .release);
        srv.pollAllWorkersOnce();
        const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
        defer s.close(io);
        const body = "{\"model\":\"mock-qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const req = try std.fmt.allocPrint(
            alloc,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer alloc.free(req);
        try writeStreamAll(s, io, req);
        const resp = try readFullHttpResponse(alloc, s, io, 1024 * 1024);
        defer alloc.free(resp.body);
        try std.testing.expectEqual(@as(u16, 404), resp.status_code);
        try std.testing.expect(std.mem.indexOf(u8, resp.body, "model_not_found") != null);
        try std.testing.expectEqual(@as(u32, 1), w.hit_chat.load(.monotonic));
    }
    // Empty/unhealthy decode pool + named model -> 503 (NOT 404).
    {
        w.healthy.store(false, .release);
        srv.pollAllWorkersOnce();
        const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
        defer s.close(io);
        const body = "{\"model\":\"mock-qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const req = try std.fmt.allocPrint(
            alloc,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer alloc.free(req);
        try writeStreamAll(s, io, req);
        const resp = try readFullHttpResponse(alloc, s, io, 1024 * 1024);
        defer alloc.free(resp.body);
        try std.testing.expectEqual(@as(u16, 503), resp.status_code);
        try std.testing.expectEqual(@as(u32, 1), w.hit_chat.load(.monotonic));
    }
}

test "PD phase-1 prefill cancels on client RST disconnect without starting decode" {
    if (comptime builtin.os.tag == .windows) {
        // On Windows, `std.Io.net.Stream` wraps an NT AFD handle where
        // `close()` sends a graceful FIN rather than an abortive TCP RST.
        return error.SkipZigTest;
    }
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const pre = try MockWorker.init(alloc, io, .prefill_ok, "prefill-hold");
    defer pre.stopAndDeinit();
    pre.prefill_hold.store(true, .release);
    try pre.start();

    const dec = try MockWorker.init(alloc, io, .decode, "decode-unused");
    defer dec.stopAndDeinit();
    try dec.start();

    const u_pre = try std.fmt.allocPrint(alloc, "prefill=http://127.0.0.1:{d}", .{pre.port});
    defer alloc.free(u_pre);
    const u_dec = try std.fmt.allocPrint(alloc, "decode=http://127.0.0.1:{d}", .{dec.port});
    defer alloc.free(u_dec);
    const specs = [_]http_wire.WorkerSpec{
        try http_wire.parseWorkerSpec(u_pre),
        try http_wire.parseWorkerSpec(u_dec),
    };

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .pd_threshold_tokens = 10,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
    const body = "{\"model\":\"mock-qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"this prompt easily exceeds the ten token disaggregation threshold for phase one testing\"}]}";
    const req = try std.fmt.allocPrint(
        alloc,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ body.len, body },
    );
    defer alloc.free(req);
    try writeStreamAll(s, io, req);

    // Wait until phase-1 prefill worker actually receives the request.
    var spins: usize = 0;
    while (pre.hit_pd_prefill.load(.monotonic) == 0 and spins < 100) : (spins += 1) {
        io.sleep(.fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expectEqual(@as(u32, 1), pre.hit_pd_prefill.load(.monotonic));

    // Send an immediate TCP RST so the disconnect watcher cancels phase 1 promptly.
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const linger = Linger{ .l_onoff = 1, .l_linger = 0 };
        _ = linux.setsockopt(s.socket.handle, linux.SOL.SOCKET, linux.SO.LINGER, std.mem.asBytes(&linger), @sizeOf(Linger));
    } else if (comptime builtin.os.tag != .windows) {
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const linger = Linger{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(s.socket.handle, std.c.SOL.SOCKET, std.c.SO.LINGER, std.mem.asBytes(&linger), @sizeOf(Linger));
    }
    s.close(io);

    spins = 0;
    while (srv.stats.requests_aborted_disconnect.load(.monotonic) == 0 and spins < 100) : (spins += 1) {
        io.sleep(.fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(srv.stats.requests_aborted_disconnect.load(.monotonic) >= 1);
    try std.testing.expectEqual(@as(u32, 0), dec.hit_chat.load(.monotonic));
}

test "router routes input_audio only to workers advertising supports_audio" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const w_no = try MockWorker.init(alloc, io, .both, "no-audio");
    defer w_no.stopAndDeinit();
    w_no.supports_audio.store(false, .release);
    try w_no.start();

    const w_yes = try MockWorker.init(alloc, io, .both, "yes-audio");
    defer w_yes.stopAndDeinit();
    w_yes.supports_audio.store(true, .release);
    try w_yes.start();

    const u_no = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w_no.port});
    defer alloc.free(u_no);
    const u_yes = try std.fmt.allocPrint(alloc, "both=http://127.0.0.1:{d}", .{w_yes.port});
    defer alloc.free(u_yes);
    const specs = [_]http_wire.WorkerSpec{
        try http_wire.parseWorkerSpec(u_no),
        try http_wire.parseWorkerSpec(u_yes),
    };

    var srv = try RouterServer.init(alloc, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .workers = &specs,
        .health_poll_interval_ms = 0,
    });
    defer srv.deinit();
    srv.pollAllWorkersOnce();

    var stop_flag = std.atomic.Value(bool).init(false);
    const srv_thr = try std.Thread.spawn(.{}, RouterServer.run, .{ &srv, &stop_flag });
    defer {
        srv.wakeStop(&stop_flag);
        srv_thr.join();
    }

    const s = try connectTcpHostPort(io, "127.0.0.1", srv.bound_port);
    defer s.close(io);
    const body = "{\"model\":\"mock-qwen4\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"AAAA\",\"format\":\"wav\"}}]}]}";
    const req = try std.fmt.allocPrint(
        alloc,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ body.len, body },
    );
    defer alloc.free(req);
    try writeStreamAll(s, io, req);
    const resp = try readFullHttpResponse(alloc, s, io, 1024 * 1024);
    defer alloc.free(resp.body);
    try std.testing.expectEqual(@as(u16, 200), resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, resp.body, "\"worker\":\"yes-audio\"") != null);
    try std.testing.expectEqual(@as(u32, 0), w_no.hit_chat.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 1), w_yes.hit_chat.load(.monotonic));
}
