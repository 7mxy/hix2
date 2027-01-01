const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const is_windows = builtin.os.tag == .windows;
const linux = if (is_linux) std.os.linux else struct {};
const util = @import("util");

const ws2 = if (is_windows) struct {
    pub const SOCKET = usize;
    pub const INVALID_SOCKET: SOCKET = std.math.maxInt(usize);
    pub const SOCKET_ERROR: i32 = -1;
    pub const AF_INET: u16 = 2;
    pub const SOCK_STREAM: i32 = 1;
    pub const SOCK_DGRAM: i32 = 2;
    pub const IPPROTO_TCP: i32 = 6;
    pub const IPPROTO_UDP: i32 = 17;
    pub const SOL_SOCKET: i32 = 0xFFFF;
    pub const SO_REUSEADDR: i32 = 0x0004;
    pub const TCP_NODELAY: i32 = 0x0001;
    pub const SD_BOTH: i32 = 2;
    pub const FIONBIO: i32 = @bitCast(@as(u32, 0x8004667E));
    // POLLRDNORM / POLLWRNORM work reliably on all Windows Vista..11 builds.
    pub const POLLIN: i16 = 0x0100;
    pub const POLLOUT: i16 = 0x0010;
    pub const POLLERR: i16 = 0x0001;
    pub const POLLHUP: i16 = 0x0002;
    pub const WSAEINTR: i32 = 10004;
    pub const WSAEWOULDBLOCK: i32 = 10035;

    pub const WSADATA = extern struct {
        wVersion: u16,
        wHighVersion: u16,
        iMaxSockets: u16,
        iMaxUdpDg: u16,
        lpVendorInfo: ?*u8,
        szDescription: [257]u8,
        szSystemStatus: [129]u8,
    };

    pub const sockaddr_in = extern struct {
        sin_family: u16,
        sin_port: u16,
        sin_addr: u32,
        sin_zero: [8]u8 = @splat(0),
    };

    pub const WSAPOLLFD = extern struct {
        fd: SOCKET,
        events: i16,
        revents: i16,
    };

    pub extern "ws2_32" fn WSAStartup(wVersionRequested: u16, lpWSAData: *WSADATA) callconv(.winapi) i32;
    pub extern "ws2_32" fn WSAGetLastError() callconv(.winapi) i32;
    pub extern "ws2_32" fn socket(af: i32, sock_type: i32, protocol: i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn closesocket(s: SOCKET) callconv(.winapi) i32;
    pub extern "ws2_32" fn bind(s: SOCKET, name: *const sockaddr_in, namelen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn listen(s: SOCKET, backlog: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn accept(s: SOCKET, addr: ?*sockaddr_in, addrlen: ?*i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn connect(s: SOCKET, name: *const sockaddr_in, namelen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn getsockname(s: SOCKET, name: *sockaddr_in, namelen: *i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn setsockopt(s: SOCKET, level: i32, optname: i32, optval: [*]const u8, optlen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn ioctlsocket(s: SOCKET, cmd: i32, argp: *u32) callconv(.winapi) i32;
    pub extern "ws2_32" fn shutdown(s: SOCKET, how: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn recv(s: SOCKET, buf: [*]u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn send(s: SOCKET, buf: [*]const u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn sendto(s: SOCKET, buf: [*]const u8, len: i32, flags: i32, to: *const sockaddr_in, tolen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn WSAPoll(fdArray: [*]WSAPOLLFD, fds: u32, timeout: i32) callconv(.winapi) i32;

    var wsa_ready: std.atomic.Value(bool) = .init(false);

    pub fn ensureStartup() !void {
        if (wsa_ready.load(.acquire)) return;
        var wsa: WSADATA = std.mem.zeroes(WSADATA);
        if (WSAStartup(0x0202, &wsa) != 0) return error.SocketFailed;
        wsa_ready.store(true, .release);
    }
} else struct {};

const Fd = if (is_windows) ws2.SOCKET else util.common.Fd;
const INVALID_FD: Fd = if (is_windows) ws2.INVALID_SOCKET else -1;

inline fn isValidFd(fd: Fd) bool {
    return fd != INVALID_FD;
}

inline fn closeSock(fd: Fd) void {
    if (comptime is_windows) {
        if (fd != ws2.INVALID_SOCKET) _ = ws2.closesocket(fd);
    } else {
        util.common.closeFd(fd);
    }
}

fn writeAllFd(fd: Fd, data: []const u8) !void {
    if (comptime is_windows) {
        var off: usize = 0;
        while (off < data.len) {
            const chunk: i32 = @intCast(@min(data.len - off, 0x4000_0000));
            const n = ws2.send(fd, data[off..].ptr, chunk, 0);
            if (n == ws2.SOCKET_ERROR) {
                const e = ws2.WSAGetLastError();
                if (e == ws2.WSAEINTR or e == ws2.WSAEWOULDBLOCK) continue;
                return error.WriteFailed;
            }
            if (n <= 0) return error.WriteFailed;
            off += @intCast(n);
        }
    } else {
        return util.common.writeAllFd(fd, data);
    }
}

const api = @import("openai_anthropic.zig");
const audio_api = @import("audio_api.zig");
const ace_music = @import("../model/ace_music/mod.zig");

const tok_mod = @import("../loader/tokenizer.zig");
const backend_mod = @import("../model/backend.zig");
const mm = @import("multimodal_decode.zig");
const vcn = @import("../hal/vcn.zig");
const prof_mod = @import("../sched/prof.zig");
const telemetry = @import("../gpu/telemetry.zig");
const spotlight_mod = @import("spotlight.zig");
const mistral5_tools = @import("../model/mistral5/tools.zig");
const tool_calls_mod = @import("tool_calls.zig");
const reasoning = @import("reasoning.zig");
const grammar_mask = @import("grammar_mask.zig");

/// Optional backend logit-masking hook for `grammar_mask.DecodeConstraint`
/// (`response_format` and constrained `tool_choice`). Note: `EngineBackend` does
/// not yet consume per-request logit masks during decode, so `handleCompleteRequest`
/// currently fails closed with HTTP 501 for constrained requests even if set.
pub const VocabMaskHook = struct {
    ctx: *anyopaque,
    applyConstraint: *const fn (
        ctx: *anyopaque,
        constraint: *grammar_mask.DecodeConstraint,
        tool_choice: api.ToolChoiceConstraint,
    ) anyerror!void,
    supportsConstraint: ?*const fn (ctx: *const anyopaque) bool = null,

    pub fn isSupported(self: VocabMaskHook) bool {
        if (self.supportsConstraint) |f| return f(self.ctx);
        return true;
    }
};

pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 200_054;

pub const MAX_CONNS: usize = 32;
pub const RX_INIT_CAP: usize = 64 * 1024;
pub const RX_GROW_STEP: usize = 64 * 1024;
pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
pub const MAX_RX_BYTES: usize = MAX_HEADER_BYTES + MAX_BODY_BYTES;

pub const ServerConfig = struct {
    max_conns: usize = MAX_CONNS,
    max_header_bytes: usize = MAX_HEADER_BYTES,
    max_body_bytes: usize = MAX_BODY_BYTES,
    served_model_name: []const u8 = "inkling-2-mini",
    chat_template: api.ChatTemplate = .inkling2,
    default_eos_id: ?u32 = null,
    image_token_id: u32 = DEFAULT_IMAGE_TOKEN_ID,
    telemetry_sampler: ?*telemetry.GpuTelemetrySampler = null,
    ace_music_pipe: ?*const ace_music.pipeline.AceMusicPipeline = null,
    vocab_mask_hook: ?VocabMaskHook = null,
    /// Opt-in when a downstream consumer/router reads `SamplingParams.prompt_cache_key_hash`.
    /// Stays `false` by default so unconsumed `prompt_cache_key` fails closed with HTTP 501.
    accept_prompt_cache_key: bool = false,
    /// Optional real PD compatibility metadata advertised by `GET /health`.
    /// Unset fields are omitted rather than fabricated.
    pd_health_caps: api.PdHealthCapabilities = .{},
    log_requests: bool = !builtin.is_test,

    pub fn validate(self: ServerConfig) !ServerConfig {
        if (self.max_conns == 0 or self.max_conns > 1024) return error.InvalidArgs;
        if (self.max_header_bytes < 4096 or self.max_header_bytes > 1024 * 1024) return error.InvalidArgs;
        if (self.max_body_bytes < 1024 * 1024 or self.max_body_bytes > 512 * 1024 * 1024) return error.InvalidArgs;
        return self;
    }

    pub fn maxRxBytes(self: ServerConfig) usize {
        return self.max_header_bytes + self.max_body_bytes;
    }
};

const SOCK_TAG_ACCEPT: u64 = 1;
const SOCK_TAG_TIMEOUT: u64 = 2;
const SOCK_TAG_CANCEL_IGNORE: u64 = 3;
const SOCK_TAG_WAKE: u64 = 4;

const OP_RECV: u8 = 1;
const OP_SEND: u8 = 2;
const OP_POLL: u8 = 3;

fn connTag(op: u8, gen: u32, idx: usize) u64 {
    return (@as(u64, op) << 48) | (@as(u64, gen) << 16) | @as(u64, @intCast(idx));
}

const FutexMutex = util.common.FutexMutex;

const FutexEvent = if (is_linux) struct {
    seq: std.atomic.Value(u32) = .init(0),

    fn loadSeq(self: *const @This()) u32 {
        return self.seq.load(.acquire);
    }

    fn notify(self: *@This()) void {
        _ = self.seq.fetchAdd(1, .release);
        _ = linux.futex_3arg(&self.seq.raw, .{ .cmd = .WAKE, .private = true }, 1);
    }

    fn wait(self: *@This(), expected: u32) void {
        _ = linux.futex_4arg(&self.seq.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
    }
} else struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    seq: u32 = 0,

    fn loadSeq(self: *@This()) u32 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.seq;
    }

    fn notify(self: *@This()) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.seq +%= 1;
        self.mu.unlock(io);
        self.cond.signal(io);
    }

    fn wait(self: *@This(), expected: u32) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.seq != expected) return;
        self.cond.waitUncancelable(io, &self.mu);
    }
};

const EngineCmd = union(enum) {
    enqueue: struct {
        conn_idx: usize,
        conn_gen: u32,
        prompt_ids: []u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_id: ?u32,
    },
    decisions: struct {
        conn_idx: usize,
        conn_gen: u32,
        keep_alive: bool,
        body: []u8,
    },
    audio_generations: struct {
        conn_idx: usize,
        conn_gen: u32,
        keep_alive: bool,
        body: []u8,
    },
    cancel: u64,
    spotlight: struct {
        conn_idx: usize,
        conn_gen: u32,
        pending: *spotlight_mod.PendingSpotlight,
    },
    prompt_logprobs: struct {
        conn_idx: usize,
        conn_gen: u32,
        keep_alive: bool,
        model_name: []u8,
        prompt_ids: []u32,
        top_k: u16,
        want_prompt_logprobs: bool,
        want_completion_logprobs: bool,
        echo: bool,
        sampling: api.SamplingParams,
        eos_id: ?u32,
        stop_sequences: [][]u8 = &.{},
        echo_prompt_text: ?[]u8 = null,
    },
};

const EngineEvent = union(enum) {
    enqueued: struct {
        conn_idx: usize,
        conn_gen: u32,
        req_id: u64,
    },
    enqueue_err: struct {
        conn_idx: usize,
        conn_gen: u32,
        err: anyerror,
    },
    decisions_done: struct {
        conn_idx: usize,
        conn_gen: u32,
        keep_alive: bool,
        json_body: []u8,
    },
    audio_generations_done: struct {
        conn_idx: usize,
        conn_gen: u32,
        resp: []u8,
        status_code: u16,
        close_conn: bool,
    },
    delta: backend_mod.TokenDelta,
    spotlight_done: struct {
        conn_idx: usize,
        conn_gen: u32,
        json_body: []u8,
        keep_alive: bool,
        req_id_str: [24]u8,
        req_id_len: usize,
    },
    spotlight_err: struct {
        conn_idx: usize,
        conn_gen: u32,
        err: anyerror,
        req_id_str: [24]u8,
        req_id_len: usize,
    },
    prompt_logprobs_done: struct {
        conn_idx: usize,
        conn_gen: u32,
        keep_alive: bool,
        json_body: []u8,
    },
    prompt_logprobs_err: struct {
        conn_idx: usize,
        conn_gen: u32,
        err: anyerror,
    },
};

const OwnedLogprobAcc = struct {
    token_id: u32,
    token: []u8,
    logprob: f32,
    rank: u32 = 1,
    top_tokens: [][]u8 = &.{},
    top_meta: []backend_mod.TopLogprob = &.{},

    fn deinit(self: *OwnedLogprobAcc, alloc: std.mem.Allocator) void {
        alloc.free(self.token);
        for (self.top_tokens) |t| alloc.free(t);
        if (self.top_tokens.len > 0) alloc.free(self.top_tokens);
        if (self.top_meta.len > 0) alloc.free(self.top_meta);
        self.* = undefined;
    }
};

const StreamedToolCallAcc = struct {
    id: []u8 = &.{},
    name: []u8 = &.{},
    output_index: usize = 0,
    args: std.ArrayList(u8) = .empty,

    fn deinit(self: *StreamedToolCallAcc, alloc: std.mem.Allocator) void {
        if (self.id.len > 0) alloc.free(self.id);
        if (self.name.len > 0) alloc.free(self.name);
        self.args.deinit(alloc);
        self.* = .{};
    }
};

const ConnState = struct {
    in_use: bool = false,
    closing: bool = false,
    gen: u32 = 1,
    fd: Fd = INVALID_FD,
    rx_buf: []u8 = &.{},
    rx_len: usize = 0,
    rx_expected_total: usize = 0,
    recv_armed: bool = false,

    // Double-buffered TX: `tx_sending` stays immutable while `send_armed == true`.
    tx_sending: std.ArrayList(u8) = std.ArrayList(u8).empty,
    tx_pending: std.ArrayList(u8) = std.ArrayList(u8).empty,
    tx_off: usize = 0,
    send_armed: bool = false,
    poll_armed: bool = false,
    close_after_send: bool = false,
    keep_alive: bool = true,

    // Active generation metadata
    req_id: u64 = 0,
    enqueue_pending: bool = false,
    route: api.RouteKind = .not_found,
    stream: bool = false,
    include_usage: bool = false,
    model_name: []u8 = &.{},
    escaped_model_name: []const u8 = &.{},
    escaped_model_owned: bool = false,
    stream_text_acc: std.ArrayList(u8) = std.ArrayList(u8).empty,
    audio_acc: std.ArrayList(u8) = std.ArrayList(u8).empty,
    stream_dec: ?tok_mod.BpeTokenizer.StreamDecoder = null,
    native_protocol: bool = false,
    allow_native_tools: bool = false,
    parallel_tool_calls: bool = true,
    emit_anthropic_thinking: bool = false,
    native_stream: tool_calls_mod.NativeStream = .{},
    reasoning_acc: std.ArrayList(u8) = .empty,
    responses_calls: std.ArrayList(StreamedToolCallAcc) = .empty,
    responses_reasoning_started: bool = false,
    responses_reasoning_output_index: usize = 0,
    responses_msg_started: bool = false,
    responses_msg_output_index: usize = 0,
    responses_next_output_index: usize = 0,
    responses_seq: u32 = 0,
    prompt_cache_key_hash: ?u64 = null,
    cache_ephemeral: bool = false,
    stop_sequences: [][]u8 = &.{},
    stop_matcher: api.StopMatcher = .{},
    stop_triggered: bool = false,
    decode_constraint: grammar_mask.DecodeConstraint = .{ .allocator = std.heap.page_allocator, .enabled = false },
    streamed_tool_calls: usize = 0,
    anth_block_open: enum { none, thinking, text, tool_use } = .none,
    anth_block_index: usize = 0,
    anth_any_block_emitted: bool = false,
    prompt_tokens_n: usize = 0,
    req_start_ns: u64 = 0,
    first_tok_ns: u64 = 0,
    want_logprobs: bool = false,
    logprobs_acc: std.ArrayList(OwnedLogprobAcc) = .empty,
    completion_text_offset: usize = 0,
    completion_lp_cursor: usize = 0,
};

pub const HttpParseResult = struct {
    complete: bool = false,
    method: []const u8 = "",
    target: []const u8 = "",
    body: []const u8 = "",
    content_type: []const u8 = "",
    content_encoding: spotlight_mod.ContentEncoding = .identity,
    total_consumed: usize = 0,
    expected_total_bytes: usize = 0,
    keep_alive: bool = true,
};

pub fn parseHttpRequest(buf: []const u8) !HttpParseResult {
    return parseHttpRequestWithLimits(buf, MAX_HEADER_BYTES, MAX_BODY_BYTES);
}

pub fn parseHttpRequestWithLimits(buf: []const u8, max_header_bytes: usize, max_body_bytes: usize) !HttpParseResult {
    const hdr_end = std.mem.indexOf(u8, buf, "\r\n\r\n") orelse {
        if (buf.len > max_header_bytes) return error.HeadersTooLarge;
        return .{ .complete = false };
    };
    if (hdr_end > max_header_bytes) return error.HeadersTooLarge;

    const hdr = buf[0..hdr_end];
    const first_eol = std.mem.indexOf(u8, hdr, "\r\n") orelse hdr.len;
    const req_line = hdr[0..first_eol];

    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return error.MalformedHttp;
    const method = req_line[0..sp1];
    const rest = req_line[sp1 + 1 ..];
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse return error.MalformedHttp;
    const target = rest[0..sp2];
    if (method.len == 0 or target.len == 0) return error.MalformedHttp;

    const q_off = std.mem.indexOfScalar(u8, target, '?') orelse target.len;
    const is_spotlight_post = std.mem.eql(u8, method, "POST") and std.mem.eql(u8, target[0..q_off], "/v1/spotlight");

    var content_len: usize = 0;
    var keep_alive = true;
    var content_type: []const u8 = "";
    var content_encoding: spotlight_mod.ContentEncoding = .identity;
    var it = std.mem.splitSequence(u8, hdr[first_eol..], "\r\n");
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
            const val = std.mem.trim(u8, line["content-length:".len..], " \t");
            const parsed_cl = std.fmt.parseInt(usize, val, 10) catch return error.MalformedHttp;
            if (is_spotlight_post and parsed_cl > @min(max_body_bytes, spotlight_mod.MAX_SPOTLIGHT_BODY_BYTES)) {
                return error.SpotlightPayloadTooLarge;
            }
            if (parsed_cl > max_body_bytes) return error.PayloadTooLarge;
            content_len = parsed_cl;
        } else if (std.ascii.startsWithIgnoreCase(line, "connection:")) {
            const val = std.mem.trim(u8, line["connection:".len..], " \t");
            if (std.ascii.eqlIgnoreCase(val, "close")) keep_alive = false;
        } else if (std.ascii.startsWithIgnoreCase(line, "content-type:")) {
            content_type = std.mem.trim(u8, line["content-type:".len..], " \t");
        } else if (std.ascii.startsWithIgnoreCase(line, "content-encoding:")) {
            content_encoding = spotlight_mod.ContentEncoding.fromHeaderValue(line["content-encoding:".len..]);
        }
    }

    const body_start = hdr_end + 4;
    const expected_total = body_start + content_len;
    if (buf.len < expected_total) {
        return .{
            .complete = false,
            .expected_total_bytes = expected_total,
        };
    }

    return .{
        .complete = true,
        .method = method,
        .target = target,
        .body = buf[body_start..][0..content_len],
        .content_type = content_type,
        .content_encoding = content_encoding,
        .total_consumed = expected_total,
        .expected_total_bytes = expected_total,
        .keep_alive = keep_alive,
    };
}

const CORS_HEADERS =
    "Access-Control-Allow-Origin: *\r\n" ++
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
    "Access-Control-Allow-Headers: authorization, content-type, content-encoding, x-request-id, x-session-id, anthropic-version, anthropic-beta, x-api-key\r\n" ++
    "Access-Control-Expose-Headers: Stencil-Cost-Usd, X-Request-Id\r\n";

fn formatHttpResponse(
    allocator: std.mem.Allocator,
    status_line: []const u8,
    content_type: []const u8,
    body: []const u8,
    keep_alive: bool,
) ![]u8 {
    return try std.fmt.allocPrint(
        allocator,
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\n{s}Content-Length: {d}\r\nConnection: {s}\r\n\r\n{s}",
        .{ status_line, content_type, CORS_HEADERS, body.len, if (keep_alive) "keep-alive" else "close", body },
    );
}

fn formatHttpJsonResponse(allocator: std.mem.Allocator, status_line: []const u8, body: []const u8, keep_alive: bool) ![]u8 {
    return formatHttpResponse(allocator, status_line, "application/json", body, keep_alive);
}

fn formatStencilHttpResponse(
    allocator: std.mem.Allocator,
    status_line: []const u8,
    body: []const u8,
    keep_alive: bool,
    req_id: []const u8,
    include_cost: bool,
) ![]u8 {
    if (include_cost) {
        return try std.fmt.allocPrint(
            allocator,
            "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nStencil-Cost-Usd: 0\r\nX-Request-Id: {s}\r\n{s}Content-Length: {d}\r\nConnection: {s}\r\n\r\n{s}",
            .{ status_line, req_id, CORS_HEADERS, body.len, if (keep_alive) "keep-alive" else "close", body },
        );
    }
    return try std.fmt.allocPrint(
        allocator,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nX-Request-Id: {s}\r\n{s}Content-Length: {d}\r\nConnection: {s}\r\n\r\n{s}",
        .{ status_line, req_id, CORS_HEADERS, body.len, if (keep_alive) "keep-alive" else "close", body },
    );
}

const HTTP_SSE_HEADER =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" ++
    CORS_HEADERS ++
    "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";

fn appendHttpChunk(allocator: std.mem.Allocator, dst: *std.ArrayList(u8), payload: []const u8) !void {
    if (payload.len == 0) return;
    var len_buf: [32]u8 = undefined;
    const hex = try std.fmt.bufPrint(&len_buf, "{x}\r\n", .{payload.len});
    try dst.appendSlice(allocator, hex);
    try dst.appendSlice(allocator, payload);
    try dst.appendSlice(allocator, "\r\n");
}

fn appendHttpChunkWith(
    allocator: std.mem.Allocator,
    dst: *std.ArrayList(u8),
    ctx: anytype,
    comptime appendFn: anytype,
) !void {
    const start = dst.items.len;
    errdefer dst.shrinkRetainingCapacity(start);
    try appendFn(ctx, allocator, dst);
    const payload_len = dst.items.len - start;
    if (payload_len == 0) return;
    var len_buf: [32]u8 = undefined;
    const hex = try std.fmt.bufPrint(&len_buf, "{x}\r\n", .{payload_len});
    try dst.resize(allocator, start + hex.len + payload_len + 2);
    std.mem.copyBackwards(
        u8,
        dst.items[start + hex.len .. start + hex.len + payload_len],
        dst.items[start .. start + payload_len],
    );
    @memcpy(dst.items[start .. start + hex.len], hex);
    @memcpy(dst.items[start + hex.len + payload_len .. start + hex.len + payload_len + 2], "\r\n");
}

fn setFdNonBlockCloexec(fd: Fd) void {
    if (comptime is_windows) {
        var nb: u32 = 1;
        _ = ws2.ioctlsocket(fd, ws2.FIONBIO, &nb);
    } else {
        const fl = std.c.fcntl(fd, std.posix.F.GETFL, @as(c_int, 0));
        if (fl >= 0) {
            const nb: c_int = @bitCast(std.posix.O{ .NONBLOCK = true });
            _ = std.c.fcntl(fd, std.posix.F.SETFL, fl | nb);
        }
        const fdfl = std.c.fcntl(fd, std.posix.F.GETFD, @as(c_int, 0));
        if (fdfl >= 0) {
            _ = std.c.fcntl(fd, std.posix.F.SETFD, fdfl | std.posix.FD_CLOEXEC);
        }
    }
}

fn readFdSome(fd: Fd, buf: []u8) isize {
    if (comptime is_linux) {
        const rc = linux.read(fd, buf.ptr, buf.len);
        const err = linux.errno(rc);
        if (err != .SUCCESS) return -@as(isize, @backingInt(err));
        return @intCast(rc);
    } else if (comptime is_windows) {
        const chunk: i32 = @intCast(@min(buf.len, 0x4000_0000));
        const rc = ws2.recv(fd, buf.ptr, chunk, 0);
        if (rc == ws2.SOCKET_ERROR) return -@as(isize, @intCast(ws2.WSAGetLastError()));
        return @intCast(rc);
    } else {
        return std.c.read(fd, buf.ptr, buf.len);
    }
}

pub const IoUringHttpServer = struct {
    allocator: std.mem.Allocator,
    listen_fd: Fd,
    bound_port: u16,
    ring: if (is_linux) linux.IoUring else void,
    conns: []ConnState,
    max_header_bytes: usize = MAX_HEADER_BYTES,
    max_body_bytes: usize = MAX_BODY_BYTES,
    served_model_name: []const u8 = "inkling-2-mini",
    escaped_served_model_name: []u8,
    chat_template: api.ChatTemplate = .inkling2,
    default_eos_id: ?u32 = null,
    image_token_id: u32 = DEFAULT_IMAGE_TOKEN_ID,
    engine: backend_mod.EngineBackend,
    model_info: backend_mod.ModelInfo,
    tok: ?*const tok_mod.BpeTokenizer,
    wake_fd: Fd,
    wake_write_fd: Fd = INVALID_FD,
    wake_port: u16 = 0,
    wake_buf: u64 = 0,
    wake_armed: bool = false,
    io_mu: FutexMutex = .{},
    worker_event: FutexEvent = .{},
    worker_stop: std.atomic.Value(bool) = .init(false),
    worker_active: bool = false,
    worker_err: ?anyerror = null,
    inbox: std.ArrayList(EngineCmd) = std.ArrayList(EngineCmd).empty,
    outbox: std.ArrayList(EngineEvent) = std.ArrayList(EngineEvent).empty,
    req_to_conn: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    conn_live_gen: []std.atomic.Value(u32),
    dirty_flags: []bool,
    dirty_conns: std.ArrayList(usize) = std.ArrayList(usize).empty,
    metrics_cache: api.EngineMetricsSnapshot = .{},
    accept_armed: bool = false,
    timeout_armed: bool = false,
    next_gen: u32 = 1,
    http_err_400: u64 = 0,
    http_err_413: u64 = 0,
    http_err_422: u64 = 0,
    http_err_500: u64 = 0,
    spotlight_req_seq: u64 = 0,
    prompt_lp_req_seq: u64 = 1,
    prof: ?*prof_mod.ProfSession = null,
    telemetry_sampler: ?*telemetry.GpuTelemetrySampler = null,
    ace_music_pipe: ?*const ace_music.pipeline.AceMusicPipeline = null,
    vocab_mask_hook: ?VocabMaskHook = null,
    /// Opt-in when a downstream consumer/router reads `SamplingParams.prompt_cache_key_hash`.
    /// Stays `false` by default so unconsumed `prompt_cache_key` fails closed with HTTP 501.
    accept_prompt_cache_key: bool = false,
    pd_health_caps: api.PdHealthCapabilities = .{},
    log_requests: bool = !builtin.is_test,

    pub fn init(
        allocator: std.mem.Allocator,
        bind_ip: [4]u8,
        port: u16,
        engine: backend_mod.EngineBackend,
        tok: ?*const tok_mod.BpeTokenizer,
    ) !IoUringHttpServer {
        return initWithConfig(allocator, bind_ip, port, engine, tok, .{});
    }

    pub fn initWithConfig(
        allocator: std.mem.Allocator,
        bind_ip: [4]u8,
        port: u16,
        engine: backend_mod.EngineBackend,
        tok: ?*const tok_mod.BpeTokenizer,
        srv_cfg_in: ServerConfig,
    ) !IoUringHttpServer {
        const sc = try srv_cfg_in.validate();
        const conns = try allocator.alloc(ConnState, sc.max_conns);
        errdefer allocator.free(conns);
        @memset(conns, ConnState{});
        const conn_live_gen = try allocator.alloc(std.atomic.Value(u32), sc.max_conns);
        errdefer allocator.free(conn_live_gen);
        for (conn_live_gen) |*lg| lg.* = .init(0);
        const dirty_flags = try allocator.alloc(bool, sc.max_conns);
        errdefer allocator.free(dirty_flags);
        @memset(dirty_flags, false);
        const escaped_served_model_name = try api.jsonEscapedAlloc(allocator, sc.served_model_name);
        errdefer allocator.free(escaped_served_model_name);

        if (comptime !is_windows) {
            const sa_pipe = std.posix.Sigaction{
                .handler = .{ .handler = std.posix.SIG.IGN },
                .mask = std.posix.sigemptyset(),
                .flags = 0,
            };
            std.posix.sigaction(std.posix.SIG.PIPE, &sa_pipe, null);
        }

        var lfd: Fd = INVALID_FD;
        errdefer if (isValidFd(lfd)) closeSock(lfd);
        var wfd: Fd = INVALID_FD;
        errdefer if (isValidFd(wfd)) closeSock(wfd);
        var wfd_wr: Fd = INVALID_FD;
        errdefer if (isValidFd(wfd_wr)) closeSock(wfd_wr);
        var wake_port: u16 = 0;
        var actual_port: u16 = 0;

        if (comptime is_linux) {
            const s_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
            if (linux.errno(s_rc) != .SUCCESS) return error.SocketFailed;
            lfd = @intCast(s_rc);

            const e_rc = linux.eventfd(0, linux.EFD.NONBLOCK | linux.EFD.CLOEXEC);
            if (linux.errno(e_rc) != .SUCCESS) return error.EventFdFailed;
            wfd = @intCast(e_rc);

            const one: u32 = 1;
            _ = linux.setsockopt(lfd, linux.SOL.SOCKET, linux.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(u32));

            var sa = linux.sockaddr.in{
                .family = linux.AF.INET,
                .port = std.mem.nativeToBig(u16, port),
                .addr = @bitCast(bind_ip),
            };
            const b_rc = linux.bind(lfd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in));
            if (linux.errno(b_rc) != .SUCCESS) return error.BindFailed;

            const backlog: u32 = @intCast(@max(@as(usize, 64), sc.max_conns * 2));
            const l_rc = linux.listen(lfd, backlog);
            if (linux.errno(l_rc) != .SUCCESS) return error.ListenFailed;

            var bound_sa = std.mem.zeroes(linux.sockaddr.in);
            var slen: linux.socklen_t = @sizeOf(linux.sockaddr.in);
            const g_rc = linux.getsockname(lfd, @ptrCast(&bound_sa), &slen);
            if (linux.errno(g_rc) != .SUCCESS) return error.GetsocknameFailed;
            actual_port = std.mem.bigToNative(u16, bound_sa.port);
        } else if (comptime is_windows) {
            try ws2.ensureStartup();
            lfd = ws2.socket(ws2.AF_INET, ws2.SOCK_STREAM, ws2.IPPROTO_TCP);
            if (lfd == ws2.INVALID_SOCKET) return error.SocketFailed;
            setFdNonBlockCloexec(lfd);

            // Single loopback UDP socket serves as non-blocking wake primitive for WSAPoll.
            wfd = ws2.socket(ws2.AF_INET, ws2.SOCK_DGRAM, ws2.IPPROTO_UDP);
            if (wfd == ws2.INVALID_SOCKET) return error.EventFdFailed;
            setFdNonBlockCloexec(wfd);
            var wsa_in = ws2.sockaddr_in{
                .sin_family = ws2.AF_INET,
                .sin_port = 0,
                .sin_addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            if (ws2.bind(wfd, &wsa_in, @sizeOf(ws2.sockaddr_in)) != 0) return error.EventFdFailed;
            var wbound = std.mem.zeroes(ws2.sockaddr_in);
            var wlen: i32 = @sizeOf(ws2.sockaddr_in);
            if (ws2.getsockname(wfd, &wbound, &wlen) != 0) return error.EventFdFailed;
            wake_port = std.mem.bigToNative(u16, wbound.sin_port);

            const one: i32 = 1;
            _ = ws2.setsockopt(lfd, ws2.SOL_SOCKET, ws2.SO_REUSEADDR, std.mem.asBytes(&one).ptr, @sizeOf(i32));

            var sa = ws2.sockaddr_in{
                .sin_family = ws2.AF_INET,
                .sin_port = std.mem.nativeToBig(u16, port),
                .sin_addr = @bitCast(bind_ip),
            };
            if (ws2.bind(lfd, &sa, @sizeOf(ws2.sockaddr_in)) != 0) return error.BindFailed;

            const backlog: i32 = @intCast(@max(@as(usize, 64), sc.max_conns * 2));
            if (ws2.listen(lfd, backlog) != 0) return error.ListenFailed;

            var bound_sa = std.mem.zeroes(ws2.sockaddr_in);
            var slen: i32 = @sizeOf(ws2.sockaddr_in);
            if (ws2.getsockname(lfd, &bound_sa, &slen) != 0) return error.GetsocknameFailed;
            actual_port = std.mem.bigToNative(u16, bound_sa.sin_port);
        } else {
            const s_rc = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, std.posix.IPPROTO.TCP);
            if (s_rc < 0) return error.SocketFailed;
            lfd = @intCast(s_rc);
            setFdNonBlockCloexec(lfd);

            var pipe_fds: [2]c_int = undefined;
            if (std.c.pipe(&pipe_fds) != 0) return error.EventFdFailed;
            wfd = @intCast(pipe_fds[0]);
            wfd_wr = @intCast(pipe_fds[1]);
            setFdNonBlockCloexec(wfd);
            setFdNonBlockCloexec(wfd_wr);

            const one: c_int = 1;
            _ = std.c.setsockopt(lfd, std.posix.SOL.SOCKET, std.posix.SO.REUSEADDR, std.mem.asBytes(&one).ptr, @sizeOf(c_int));

            var sa = std.posix.sockaddr.in{
                .family = std.posix.AF.INET,
                .port = std.mem.nativeToBig(u16, port),
                .addr = @bitCast(bind_ip),
            };
            if (std.c.bind(lfd, @ptrCast(&sa), @sizeOf(std.posix.sockaddr.in)) != 0) return error.BindFailed;

            const backlog: c_uint = @intCast(@max(@as(usize, 64), sc.max_conns * 2));
            if (std.c.listen(lfd, backlog) != 0) return error.ListenFailed;

            var bound_sa = std.mem.zeroes(std.posix.sockaddr.in);
            var slen: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.in);
            if (std.c.getsockname(lfd, @ptrCast(&bound_sa), &slen) != 0) return error.GetsocknameFailed;
            actual_port = std.mem.bigToNative(u16, bound_sa.port);
        }

        const ring = if (comptime is_linux) blk_r: {
            const raw_entries = @min(@as(usize, 4096), @max(@as(usize, 256), sc.max_conns * 4));
            const ring_entries: u16 = @intCast(try std.math.ceilPowerOfTwo(usize, raw_entries));
            break :blk_r try linux.IoUring.init(ring_entries, 0);
        } else {};

        return .{
            .allocator = allocator,
            .listen_fd = lfd,
            .bound_port = actual_port,
            .ring = ring,
            .conns = conns,
            .max_header_bytes = sc.max_header_bytes,
            .max_body_bytes = sc.max_body_bytes,
            .served_model_name = sc.served_model_name,
            .escaped_served_model_name = escaped_served_model_name,
            .chat_template = sc.chat_template,
            .default_eos_id = sc.default_eos_id,
            .image_token_id = sc.image_token_id,
            .engine = engine,
            .model_info = engine.modelInfo(),
            .tok = tok,
            .wake_fd = wfd,
            .wake_write_fd = wfd_wr,
            .wake_port = wake_port,
            .conn_live_gen = conn_live_gen,
            .dirty_flags = dirty_flags,
            .metrics_cache = engine.snapshotMetrics(),
            .prof = if (engine.profSessionOpaque()) |op| @ptrCast(@alignCast(op)) else null,
            .telemetry_sampler = sc.telemetry_sampler,
            .ace_music_pipe = sc.ace_music_pipe,
            .vocab_mask_hook = sc.vocab_mask_hook,
            .accept_prompt_cache_key = sc.accept_prompt_cache_key,
            .pd_health_caps = sc.pd_health_caps,
            .log_requests = sc.log_requests,
        };
    }

    pub fn deinit(self: *IoUringHttpServer) void {
        if (comptime is_linux) {
            if (self.wake_armed) {
                _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, SOCK_TAG_WAKE, 0) catch {};
                self.wake_armed = false;
            }
        }
        for (self.inbox.items) |*cmd| {
            switch (cmd.*) {
                .enqueue => |*ec| {
                    self.allocator.free(ec.prompt_ids);
                    for (ec.images) |*im| im.deinit();
                    if (ec.images.len > 0) self.allocator.free(ec.images);
                },
                .decisions => |dc| self.allocator.free(dc.body),
                .audio_generations => |ag| self.allocator.free(ag.body),
                .cancel => {},
                .spotlight => |sp| sp.pending.destroy(),
                .prompt_logprobs => |pl| self.freePromptLogprobsCmd(pl),
            }
        }
        self.inbox.deinit(self.allocator);
        for (self.outbox.items) |ev| switch (ev) {
            .delta => |d| {
                if (d.audio) |a| self.allocator.free(a);
                if (d.top_logprobs) |tl| self.allocator.free(tl);
            },
            .spotlight_done => |sd| self.allocator.free(sd.json_body),
            .decisions_done => |dd| self.allocator.free(dd.json_body),
            .audio_generations_done => |ag| self.allocator.free(ag.resp),
            .prompt_logprobs_done => |pd| self.allocator.free(pd.json_body),
            else => {},
        };
        self.outbox.deinit(self.allocator);

        for (0..self.conns.len) |ci| {
            self.beginCloseConn(ci);
        }
        if (comptime is_linux) {
            _ = self.ring.submit() catch {};
            var drain_cqes: [64]linux.io_uring_cqe = undefined;
            var tries: usize = 0;
            while (tries < 4) : (tries += 1) {
                var any_busy = false;
                for (self.conns) |c| {
                    if (c.in_use) {
                        any_busy = true;
                        break;
                    }
                }
                if (!any_busy) break;
                const n = self.ring.copy_cqes(&drain_cqes, 0) catch break;
                if (n == 0) {
                    util.common.nanosleepNs(1_000_000);
                    continue;
                }
                for (drain_cqes[0..n]) |cqe| {
                    self.handleClosingCqe(cqe.user_data);
                }
            }
        }
        for (0..self.conns.len) |ci| {
            self.forceFreeConn(ci);
        }
        self.dirty_conns.deinit(self.allocator);
        self.allocator.free(self.dirty_flags);
        self.allocator.free(self.conn_live_gen);
        self.req_to_conn.deinit(self.allocator);
        self.allocator.free(self.escaped_served_model_name);
        self.allocator.free(self.conns);
        if (comptime is_linux) {
            self.ring.deinit();
        }
        if (isValidFd(self.wake_write_fd)) closeSock(self.wake_write_fd);
        closeSock(self.wake_fd);
        closeSock(self.listen_fd);
    }

    fn armWake(self: *IoUringHttpServer) !void {
        if (comptime !is_linux) return;
        if (self.wake_armed) return;
        _ = try self.ring.read(SOCK_TAG_WAKE, self.wake_fd, .{ .buffer = std.mem.asBytes(&self.wake_buf) }, 0);
        self.wake_armed = true;
    }

    fn notifyHttpLoop(self: *IoUringHttpServer) void {
        if (comptime is_linux) {
            var one: u64 = 1;
            _ = linux.write(self.wake_fd, std.mem.asBytes(&one).ptr, 8);
        } else if (comptime is_windows) {
            if (isValidFd(self.wake_fd) and self.wake_port != 0) {
                var one: [1]u8 = .{1};
                const dst = ws2.sockaddr_in{
                    .sin_family = ws2.AF_INET,
                    .sin_port = std.mem.nativeToBig(u16, self.wake_port),
                    .sin_addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
                };
                _ = ws2.sendto(self.wake_fd, &one, 1, 0, &dst, @sizeOf(ws2.sockaddr_in));
            }
        } else if (isValidFd(self.wake_write_fd)) {
            var one: [1]u8 = .{1};
            _ = std.c.write(self.wake_write_fd, &one, 1);
        }
    }

    fn postCancel(self: *IoUringHttpServer, req_id: u64) void {
        if (req_id == 0) return;
        if (self.worker_active) {
            self.io_mu.lock();
            self.inbox.append(self.allocator, .{ .cancel = req_id }) catch {};
            self.io_mu.unlock();
            self.worker_event.notify();
        } else {
            _ = self.engine.cancelRequest(req_id);
        }
    }

    fn clearConnReq(self: *IoUringHttpServer, c: *ConnState) void {
        if (c.req_id != 0) {
            _ = self.req_to_conn.remove(c.req_id);
            c.req_id = 0;
        }
        c.req_start_ns = 0;
        c.first_tok_ns = 0;
        c.want_logprobs = false;
        for (c.logprobs_acc.items) |*lp| lp.deinit(self.allocator);
        c.logprobs_acc.clearRetainingCapacity();
        c.completion_text_offset = 0;
        c.completion_lp_cursor = 0;
        c.decode_constraint.deinit();
        c.decode_constraint = .{ .allocator = self.allocator, .enabled = false };
    }

    fn routeLogPath(route: api.RouteKind) []const u8 {
        return switch (route) {
            .chat_completions => "/v1/chat/completions",
            .responses => "/v1/responses",
            .completions => "/v1/completions",
            .anthropic_messages => "/v1/messages",
            .spotlight, .spotlight_probe => "/v1/spotlight",
            .decisions, .decisions_probe => "/v1/decisions",
            .audio_generations => "/v1/audio/generations",
            .health => "/health",
            .models => "/v1/models",
            .metrics => "/metrics",
            .debug_profile => "/debug/profile",
            .cors_preflight => "OPTIONS",
            .not_found => "/unknown",
        };
    }

    fn formatRequestLogLine(
        buf: []u8,
        req_id: u64,
        route: api.RouteKind,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: []const u8,
        start_ns: u64,
        first_tok_ns: u64,
        end_ns: u64,
    ) []const u8 {
        const total_ns: u64 = if (start_ns > 0) end_ns -| start_ns else 0;
        const ttft_ns: u64 = if (start_ns > 0 and first_tok_ns >= start_ns)
            @min(first_tok_ns - start_ns, total_ns)
        else
            total_ns;
        const ttft_ms: f64 = @as(f64, @floatFromInt(ttft_ns)) / 1.0e6;
        const total_ms: f64 = @as(f64, @floatFromInt(total_ns)) / 1.0e6;
        const dec_ns: u64 = total_ns -| ttft_ns;
        const dec_tps: f64 = if (completion_tokens > 1 and dec_ns > 0)
            @as(f64, @floatFromInt(completion_tokens - 1)) / (@as(f64, @floatFromInt(dec_ns)) / 1.0e9)
        else
            0.0;
        const fr = if (finish_reason.len > 0) finish_reason else "stop";
        return std.fmt.bufPrint(
            buf,
            "[hix2-serve] req={d} {s} prompt={d} gen={d} finish={s} ttft={d:.1}ms total={d:.1}ms dec={d:.1}tok/s\n",
            .{ req_id, routeLogPath(route), prompt_tokens, completion_tokens, fr, ttft_ms, total_ms, dec_tps },
        ) catch "";
    }

    fn logRequestComplete(
        self: *const IoUringHttpServer,
        c: *const ConnState,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: []const u8,
    ) void {
        if (!self.log_requests) return;
        var buf: [256]u8 = undefined;
        const line = formatRequestLogLine(
            &buf,
            c.req_id,
            c.route,
            prompt_tokens,
            completion_tokens,
            finish_reason,
            c.req_start_ns,
            c.first_tok_ns,
            prof_mod.nowMonotonicNs(),
        );
        if (line.len > 0) {
            if (c.prompt_cache_key_hash) |kh| {
                std.debug.print("{s} cache_key={x} ephemeral={}\n", .{ std.mem.trimEnd(u8, line, "\n"), kh, c.cache_ephemeral });
            } else if (c.cache_ephemeral) {
                std.debug.print("{s} ephemeral=true\n", .{std.mem.trimEnd(u8, line, "\n")});
            } else {
                std.debug.print("{s}", .{line});
            }
        }
    }

    fn logRequestError(self: *const IoUringHttpServer, c: *const ConnState, status_code: u16, err: anyerror) void {
        if (!self.log_requests) return;
        std.debug.print(
            "[hix2-serve] req={d} {s} status={d} err={s}\n",
            .{ c.req_id, routeLogPath(c.route), status_code, @errorName(err) },
        );
    }

    fn cancelAndClearConnReq(self: *IoUringHttpServer, c: *ConnState) void {
        if (c.req_id != 0) {
            self.postCancel(c.req_id);
            self.clearConnReq(c);
        }
    }

    fn markDirty(self: *IoUringHttpServer, idx: usize) !void {
        if (!self.dirty_flags[idx]) {
            self.dirty_flags[idx] = true;
            try self.dirty_conns.append(self.allocator, idx);
        }
    }

    fn flushDirtySends(self: *IoUringHttpServer) void {
        const t0 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        var bytes_queued: usize = 0;
        for (self.dirty_conns.items) |ci| {
            self.dirty_flags[ci] = false;
            const c = &self.conns[ci];
            if (!c.in_use or c.closing) continue;
            if (self.prof != null) bytes_queued += c.tx_pending.items.len;
            self.armSend(ci) catch {
                self.beginCloseConn(ci);
                continue;
            };
            if (!c.stream and c.in_use and !c.closing and !c.close_after_send and c.req_id == 0 and !c.enqueue_pending) {
                if (c.rx_len > 0) {
                    self.processConnRxBytes(ci, 0);
                } else {
                    self.armRecv(ci) catch self.beginCloseConn(ci);
                }
            }
        }
        self.dirty_conns.clearRetainingCapacity();
        if (self.prof) |p| {
            if (bytes_queued > 0) p.onIoUringFlush(bytes_queued, prof_mod.nowMonotonicNs() -| t0);
        }
    }

    fn forceFreeConn(self: *IoUringHttpServer, idx: usize) void {
        var c = &self.conns[idx];
        if (!c.in_use) return;
        self.conn_live_gen[idx].store(0, .release);
        self.cancelAndClearConnReq(c);
        c.enqueue_pending = false;
        if (isValidFd(c.fd)) closeSock(c.fd);
        if (c.rx_buf.len > 0) self.allocator.free(c.rx_buf);
        c.tx_sending.deinit(self.allocator);
        c.tx_pending.deinit(self.allocator);
        if (c.escaped_model_owned and c.escaped_model_name.len > 0) self.allocator.free(c.escaped_model_name);
        if (c.model_name.len > 0) self.allocator.free(c.model_name);
        c.stream_text_acc.deinit(self.allocator);
        c.audio_acc.deinit(self.allocator);
        c.native_stream.deinit(self.allocator);
        c.reasoning_acc.deinit(self.allocator);
        for (c.responses_calls.items) |*rc| rc.deinit(self.allocator);
        c.responses_calls.deinit(self.allocator);
        c.stop_matcher.deinit(self.allocator);
        c.decode_constraint.deinit();
        for (c.stop_sequences) |s| self.allocator.free(s);
        if (c.stop_sequences.len > 0) self.allocator.free(c.stop_sequences);
        for (c.logprobs_acc.items) |*lp| lp.deinit(self.allocator);
        c.logprobs_acc.deinit(self.allocator);
        c.* = .{};
    }

    fn tryFinalizeClose(self: *IoUringHttpServer, idx: usize) void {
        const c = &self.conns[idx];
        if (!c.in_use or !c.closing) return;
        if (c.recv_armed or c.send_armed or c.poll_armed) return;
        self.forceFreeConn(idx);
    }

    fn beginCloseConn(self: *IoUringHttpServer, idx: usize) void {
        var c = &self.conns[idx];
        if (!c.in_use) return;
        self.conn_live_gen[idx].store(0, .release);
        self.cancelAndClearConnReq(c);
        c.enqueue_pending = false;
        if (!c.closing) {
            c.closing = true;
            if (isValidFd(c.fd)) {
                if (comptime is_linux) {
                    _ = linux.shutdown(c.fd, linux.SHUT.RDWR);
                } else if (comptime is_windows) {
                    _ = ws2.shutdown(c.fd, ws2.SD_BOTH);
                } else {
                    _ = std.c.shutdown(c.fd, std.posix.SHUT.RDWR);
                }
            }
            if (comptime is_linux) {
                if (c.recv_armed) {
                    _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_RECV, c.gen, idx), 0) catch {};
                }
                if (c.send_armed) {
                    _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_SEND, c.gen, idx), 0) catch {};
                }
                if (c.poll_armed) {
                    _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_POLL, c.gen, idx), 0) catch {};
                }
            } else {
                c.recv_armed = false;
                c.send_armed = false;
                c.poll_armed = false;
            }
        }
        self.tryFinalizeClose(idx);
    }

    fn handleClosingCqe(self: *IoUringHttpServer, tag: u64) void {
        if (tag < (@as(u64, 1) << 48)) return;
        const op: u8 = @intCast((tag >> 48) & 0xFF);
        const gen: u32 = @intCast((tag >> 16) & 0xFFFF_FFFF);
        const idx: usize = @intCast(tag & 0xFFFF);
        if (idx >= self.conns.len) return;
        var c = &self.conns[idx];
        if (!c.in_use or c.gen != gen) return;
        switch (op) {
            OP_RECV => c.recv_armed = false,
            OP_SEND => c.send_armed = false,
            OP_POLL => c.poll_armed = false,
            else => {},
        }
        self.tryFinalizeClose(idx);
    }

    fn ensureRxCapacity(self: *IoUringHttpServer, c: *ConnState) !void {
        std.debug.assert(!c.recv_armed);
        const max_rx = self.max_header_bytes + self.max_body_bytes;
        const desired = @max(c.rx_expected_total, c.rx_len + RX_GROW_STEP);
        if (desired <= c.rx_buf.len) return;
        if (c.rx_len >= max_rx) return error.PayloadTooLarge;
        const capped_desired = @min(desired, max_rx);
        var new_cap = @max(c.rx_buf.len, RX_INIT_CAP);
        while (new_cap < capped_desired) {
            const doubled = new_cap * 2;
            new_cap = if (doubled > max_rx) max_rx else doubled;
        }
        if (new_cap > c.rx_buf.len) {
            c.rx_buf = try self.allocator.realloc(c.rx_buf, new_cap);
        }
    }

    fn armAccept(self: *IoUringHttpServer) !void {
        if (comptime !is_linux) return;
        if (self.accept_armed) return;
        _ = try self.ring.accept(SOCK_TAG_ACCEPT, self.listen_fd, null, null, linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC);
        self.accept_armed = true;
    }

    fn armRecv(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing or c.recv_armed) return;
        try self.ensureRxCapacity(c);
        if (c.rx_len >= c.rx_buf.len) return error.PayloadTooLarge;
        if (comptime is_linux) {
            _ = try self.ring.recv(connTag(OP_RECV, c.gen, idx), c.fd, .{ .buffer = c.rx_buf[c.rx_len..] }, 0);
        }
        c.recv_armed = true;
    }

    fn armSend(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing or c.send_armed) return;
        if (c.tx_off >= c.tx_sending.items.len) {
            c.tx_sending.clearRetainingCapacity();
            c.tx_off = 0;
            if (c.tx_pending.items.len == 0) {
                if (c.close_after_send) {
                    self.beginCloseConn(idx);
                }
                return;
            }
            std.mem.swap(std.ArrayList(u8), &c.tx_sending, &c.tx_pending);
        }
        if (comptime is_linux) {
            _ = try self.ring.send(connTag(OP_SEND, c.gen, idx), c.fd, c.tx_sending.items[c.tx_off..], linux.MSG.NOSIGNAL);
        }
        c.send_armed = true;
    }

    fn armDisconnectPoll(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing or c.poll_armed) return;
        if (comptime is_linux) {
            const poll_mask: u32 = linux.EPOLL.RDHUP | linux.POLL.HUP | linux.POLL.ERR;
            _ = try self.ring.poll_add(connTag(OP_POLL, c.gen, idx), c.fd, poll_mask);
        }
        c.poll_armed = true;
    }

    fn cancelDisconnectPoll(self: *IoUringHttpServer, idx: usize) void {
        var c = &self.conns[idx];
        if (!c.in_use or !c.poll_armed) return;
        if (comptime is_linux) {
            _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_POLL, c.gen, idx), 0) catch {};
        } else {
            c.poll_armed = false;
        }
    }

    fn activeConnectionsCount(self: *const IoUringHttpServer) usize {
        var n: usize = 0;
        for (self.conns) |c| {
            if (c.in_use and !c.closing) n += 1;
        }
        return n;
    }

    fn sendErrorResponse(
        self: *IoUringHttpServer,
        idx: usize,
        status_line: []const u8,
        err_type: []const u8,
        message: []const u8,
    ) void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing) return;
        self.cancelAndClearConnReq(c);
        cancel_err: {
            const body = api.formatApiErrorJson(self.allocator, err_type, message) catch break :cancel_err;
            defer self.allocator.free(body);
            const resp = formatHttpJsonResponse(self.allocator, status_line, body, false) catch break :cancel_err;
            defer self.allocator.free(resp);
            c.tx_pending.appendSlice(self.allocator, resp) catch break :cancel_err;
            c.close_after_send = true;
            self.armSend(idx) catch {
                self.beginCloseConn(idx);
            };
            return;
        }
        self.beginCloseConn(idx);
    }

    fn nextSpotlightReqId(self: *IoUringHttpServer, buf: *[24]u8) usize {
        self.spotlight_req_seq += 1;
        const s = std.fmt.bufPrint(buf, "sp-{x:0>12}", .{self.spotlight_req_seq}) catch "sp-0";
        return s.len;
    }

    fn sendSpotlightError(
        self: *IoUringHttpServer,
        idx: usize,
        status_line: []const u8,
        code: []const u8,
        message: []const u8,
        req_id_opt: ?[]const u8,
    ) void {
        var c = &self.conns[idx];
        var tmp_buf: [24]u8 = undefined;
        const req_id = req_id_opt orelse blk: {
            const n = self.nextSpotlightReqId(&tmp_buf);
            break :blk tmp_buf[0..n];
        };
        const body = spotlight_mod.formatStencilErrorJson(self.allocator, code, message) catch {
            self.beginCloseConn(idx);
            return;
        };
        defer self.allocator.free(body);
        const resp = formatStencilHttpResponse(self.allocator, status_line, body, false, req_id, false) catch {
            self.beginCloseConn(idx);
            return;
        };
        defer self.allocator.free(resp);
        c.tx_pending.appendSlice(self.allocator, resp) catch {
            self.beginCloseConn(idx);
            return;
        };
        c.close_after_send = true;
        self.armSend(idx) catch self.beginCloseConn(idx);
    }

    fn handleSpotlightError(self: *IoUringHttpServer, idx: usize, err: anyerror, req_id_opt: ?[]const u8) void {
        switch (err) {
            error.SpotlightPayloadTooLarge => {
                self.http_err_413 += 1;
                self.sendSpotlightError(idx, "413 Payload Too Large", "payload_too_large", "spotlight request body exceeds 32 MiB limit", req_id_opt);
            },
            error.UnsupportedMediaType => {
                self.http_err_400 += 1;
                self.sendSpotlightError(idx, "415 Unsupported Media Type", "unsupported_media_type", "Content-Type must be application/json", req_id_opt);
            },
            error.UnsupportedContentEncoding => {
                self.http_err_400 += 1;
                self.sendSpotlightError(idx, "415 Unsupported Media Type", "unsupported_encoding", "supported Content-Encoding values are identity, zstd, gzip", req_id_opt);
            },
            error.InvalidCompressedBody => {
                self.http_err_400 += 1;
                self.sendSpotlightError(idx, "400 Bad Request", "invalid_compression", "failed to decompress compressed spotlight payload", req_id_opt);
            },
            error.InvalidJsonBody, error.InvalidSpotlightRequest, error.SequenceTooLong, error.EmptyContextTokens, error.EmptyQueryTokens => {
                self.http_err_400 += 1;
                self.sendSpotlightError(idx, "400 Bad Request", "invalid_request", "invalid spotlight request JSON or sequence length", req_id_opt);
            },
            error.SpotlightNotSupported => {
                self.sendSpotlightError(idx, "501 Not Implemented", "spotlight_not_supported", "spotlight scoring is not supported by this model architecture", req_id_opt);
            },
            error.EngineBusy => {
                self.sendSpotlightError(idx, "503 Service Unavailable", "engine_busy", "engine has active generation requests; retry when idle", req_id_opt);
            },
            else => {
                self.http_err_500 += 1;
                self.sendSpotlightError(idx, "500 Internal Server Error", "internal_error", @errorName(err), req_id_opt);
            },
        }
    }

    fn handleApiError(self: *IoUringHttpServer, idx: usize, err: anyerror) void {
        if (self.conns[idx].route == .spotlight) {
            self.handleSpotlightError(idx, err, null);
            return;
        }
        switch (err) {
            error.InvalidJsonBody,
            error.InvalidSchema,
            error.SchemaTooComplex,
            error.InvalidPrompt,
            error.InvalidPromptLength,
            error.InvalidTokenId,
            error.InvalidArgs,
            error.InvalidSpotlightRequest,
            error.EmptyContextTokens,
            error.EmptyQueryTokens,
            error.InvalidGrid,
            error.MissingInstructions,
            error.NoSingleTokenAlias,
            error.ScoreDigitNotSingleToken,
            error.OptionCountExceedsCodes,
            error.EmptyPrefix,
            error.InvalidPointerEndpoints,
            error.MissingYesNoTokens,
            => {
                self.http_err_400 += 1;
                self.logRequestError(&self.conns[idx], 400, err);
                self.sendErrorResponse(idx, "400 Bad Request", "invalid_request_error", @errorName(err));
            },
            error.UnsupportedOperation => {
                self.http_err_500 += 1;
                self.logRequestError(&self.conns[idx], 501, err);
                self.sendErrorResponse(idx, "501 Not Implemented", "not_implemented_error", @errorName(err));
            },
            error.EngineBusy => {
                self.http_err_500 += 1;
                self.logRequestError(&self.conns[idx], 503, err);
                self.sendErrorResponse(idx, "503 Service Unavailable", "engine_busy", "engine is shutting down or busy");
            },
            error.SpotlightNotSupported => {
                self.logRequestError(&self.conns[idx], 501, err);
                self.sendErrorResponse(idx, "501 Not Implemented", "not_implemented_error", "spotlight scoring is not supported by this model architecture");
            },
            error.UnsupportedMediaType,
            error.InvalidDataUri,
            error.UnsupportedImageFormat,
            error.UnsupportedPpm,
            error.TruncatedImage,
            error.InvalidPpmHeader,
            error.InvalidBmp,
            error.UnsupportedBmp,
            error.InvalidPng,
            error.UnsupportedPng,
            error.InvalidJpeg,
            error.UnsupportedJpeg,
            error.InvalidImageDimensions,
            error.InvalidMediaPayload,
            error.UnsupportedAudio,
            error.AudioTooLong,
            error.VisionNotAvailable,
            error.ImageCountMismatch,
            error.ImageTokenCountMismatch,
            error.TooManyImageTokens,
            error.InvalidImageAspect,
            error.ImageTooLarge,
            error.VisionNotSupportedYet,
            error.VisionBudgetExceeded,
            => {
                self.http_err_422 += 1;
                self.logRequestError(&self.conns[idx], 422, err);
                self.sendErrorResponse(idx, "422 Unprocessable Entity", "invalid_media_error", @errorName(err));
            },
            else => {
                self.http_err_500 += 1;
                self.logRequestError(&self.conns[idx], 500, err);
                self.sendErrorResponse(idx, "500 Internal Server Error", "internal_error", @errorName(err));
            },
        }
    }

    fn encodePromptTokens(self: *IoUringHttpServer, prompt: []const u8, images: []const mm.DecodedImage) ![]u32 {
        return self.encodePromptTokensWithOpts(prompt, images, null);
    }

    fn encodePromptTokensWithOpts(self: *IoUringHttpServer, prompt: []const u8, images: []const mm.DecodedImage, add_special_tokens: ?bool) ![]u32 {
        const minfo = self.model_info;
        const is_real = minfo.is_real_weights;
        const add_bos = add_special_tokens orelse false;
        const vocab_mod: u32 = if (minfo.vocab_size > 16) minfo.vocab_size - 8 else minfo.vocab_size;
        if (self.tok) |t| {
            if (is_real and images.len > 0) {
                const markers = [3][]const u8{ "<|content_image|>", "<|content_audio|>", "<|content_audio_seg|>" };
                var ids = std.ArrayList(u32).empty;
                errdefer ids.deinit(self.allocator);
                var cursor: usize = 0;
                var img_idx: usize = 0;
                while (cursor < prompt.len) {
                    var next_pos: usize = prompt.len;
                    var which: usize = 0;
                    for (markers, 0..) |m, mi| {
                        if (std.mem.indexOfPos(u8, prompt, cursor, m)) |p| {
                            if (p < next_pos) {
                                next_pos = p;
                                which = mi;
                            }
                        }
                    }
                    if (next_pos > cursor) {
                        const seg_ids = try t.encode(self.allocator, prompt[cursor..next_pos], add_bos and ids.items.len == 0);
                        defer self.allocator.free(seg_ids);
                        try ids.appendSlice(self.allocator, seg_ids);
                    }
                    if (next_pos < prompt.len) {
                        if (img_idx >= images.len) return error.InvalidMediaPayload;
                        const item = &images[img_idx];
                        img_idx += 1;
                        const is_audio = which >= 1;
                        const is_seg = which == 2;
                        if (is_seg != item.is_seg or (!is_seg and is_audio != (item.audio_f32 != null))) return error.InvalidMediaPayload;
                        var n_cells: usize = undefined;
                        var tok_id: u32 = self.image_token_id;
                        if (is_audio) {
                            const f = minfo.audio_token_count orelse return error.UnsupportedMediaType;
                            n_cells = if (is_seg) item.audio_tokens else f(item.audio_f32.?.len);
                            tok_id = minfo.audio_token_id;
                            if (!is_seg and minfo.vision_start_id != 0) try ids.append(self.allocator, minfo.vision_start_id);
                            for (0..n_cells) |_| try ids.append(self.allocator, tok_id);
                            if (!is_seg and minfo.vision_end_id != 0) try ids.append(self.allocator, minfo.vision_end_id);
                        } else if (minfo.expand_image_tokens) |exp| {
                            try exp(minfo.expand_image_ctx, self.allocator, &ids, item.width, item.height);
                        } else {
                            n_cells = if (minfo.image_token_count) |f| f(item.width, item.height) else item.cellCount();
                            if (!is_seg and minfo.vision_start_id != 0) try ids.append(self.allocator, minfo.vision_start_id);
                            for (0..n_cells) |_| try ids.append(self.allocator, tok_id);
                            if (!is_seg and minfo.vision_end_id != 0) try ids.append(self.allocator, minfo.vision_end_id);
                        }
                        cursor = next_pos + markers[which].len;
                    } else {
                        break;
                    }
                }
                if (ids.items.len > 0) return try ids.toOwnedSlice(self.allocator);
                ids.deinit(self.allocator);
            }
            const raw_ids = try t.encode(self.allocator, prompt, add_bos);
            if (raw_ids.len > 0) {
                if (!is_real) {
                    for (raw_ids) |*id| id.* = (id.* % vocab_mod) + 4;
                }
                return raw_ids;
            }
            self.allocator.free(raw_ids);
        }
        const n = @max(prompt.len, 4);
        const ids = try self.allocator.alloc(u32, n);
        for (0..n) |i| {
            const b: u32 = if (i < prompt.len) prompt[i] else @intCast(i);
            ids[i] = (b % vocab_mod) + 4;
        }
        return ids;
    }

    fn decodeTokenPiece(self: *IoUringHttpServer, c: *ConnState, token_id: u32) ![]u8 {
        if (c.native_protocol) {
            if (self.tok) |t| {
                if (token_id < t.id_is_special.len and t.id_is_special[token_id]) {
                    const raw = t.decodedTokenBytes(token_id, false);
                    if (!tool_calls_mod.isSpecialTokenAllowed(self.chat_template, raw)) {
                        return self.allocator.alloc(u8, 0);
                    }
                }
            }
        }
        if (c.stream_dec) |*sd| {
            return try sd.pushToken(token_id);
        }
        const ch: u8 = @intCast('a' + (token_id % 26));
        return try std.fmt.allocPrint(self.allocator, "{c}", .{ch});
    }

    fn handleCompleteRequest(self: *IoUringHttpServer, idx: usize, parsed: HttpParseResult) !void {
        var c = &self.conns[idx];
        c.route = api.matchRoute(parsed.method, parsed.target);
        var req = try api.parseApiRequestWithOpts(
            self.allocator,
            parsed.method,
            parsed.target,
            parsed.body,
            self.served_model_name,
            .{
                .template = self.chat_template,
                .allow_vcn_defer = self.model_info.has_vcn or self.model_info.has_hw_media,
                .supports_vision = self.model_info.supports_vision,
            },
        );
        defer req.deinit();

        switch (req.route) {
            .health => {
                var pd_caps = self.pd_health_caps;
                if (pd_caps.quant_kind == null) {
                    pd_caps.quant_kind = @backingInt(self.model_info.quant_format);
                }
                if (pd_caps.model_id == null and self.served_model_name.len > 0) {
                    pd_caps.model_id = self.served_model_name;
                }
                if (self.accept_prompt_cache_key) {
                    pd_caps.accept_prompt_cache_key = true;
                }
                if (pd_caps.supports_audio == null) {
                    pd_caps.supports_audio = self.model_info.audio_token_count != null or self.ace_music_pipe != null or self.model_info.is_audio_gen;
                }
                const body = try api.formatHealthJsonWithPdCapabilities(
                    self.allocator,
                    self.model_info.max_seq_len,
                    self.model_info.supports_vision,
                    pd_caps,
                );
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "200 OK", body, parsed.keep_alive);
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                try self.armSend(idx);
            },
            .cors_preflight => {
                const resp = try std.fmt.allocPrint(
                    self.allocator,
                    "HTTP/1.1 204 No Content\r\n{s}Content-Length: 0\r\nConnection: {s}\r\n\r\n",
                    .{ CORS_HEADERS, if (parsed.keep_alive) "keep-alive" else "close" },
                );
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                try self.armSend(idx);
            },
            .models => {
                const body = try formatModelsJsonForServer(
                    self.allocator,
                    self.served_model_name,
                    self.model_info,
                    self.engine.supportsSpotlight(),
                    self.ace_music_pipe != null,
                );
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "200 OK", body, parsed.keep_alive);
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                try self.armSend(idx);
            },
            .metrics => {
                const eng_snap = if (self.worker_active) blk: {
                    self.io_mu.lock();
                    const s = self.metrics_cache;
                    self.io_mu.unlock();
                    break :blk s;
                } else self.engine.snapshotMetrics();
                const gpu_snap: ?telemetry.TelemetrySnapshot = if (self.telemetry_sampler) |sampler| blk_tel: {
                    sampler.notifyScrape();
                    break :blk_tel sampler.snapshot();
                } else null;
                const snap = api.ServerMetricsSnapshot{
                    .engine = eng_snap,
                    .active_connections = self.activeConnectionsCount(),
                    .http_err_400 = self.http_err_400,
                    .http_err_413 = self.http_err_413,
                    .http_err_422 = self.http_err_422,
                    .http_err_500 = self.http_err_500,
                    .gpu_telemetry = gpu_snap,
                };
                const body = try api.formatPrometheusMetrics(self.allocator, snap);
                defer self.allocator.free(body);
                const resp = try formatHttpResponse(
                    self.allocator,
                    "200 OK",
                    "text/plain; version=0.0.4; charset=utf-8",
                    body,
                    parsed.keep_alive,
                );
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                try self.armSend(idx);
            },
            .debug_profile => {
                if (try self.engine.formatProfileJson(self.allocator)) |prof_json| {
                    defer self.allocator.free(prof_json);
                    const resp = try formatHttpJsonResponse(self.allocator, "200 OK", prof_json, parsed.keep_alive);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                    c.close_after_send = !parsed.keep_alive;
                } else {
                    const body = try api.formatApiErrorJson(self.allocator, "profiling_disabled", "profiling disabled; start with --profile <step|phase|full> or " ++ util.env.Names.prof ++ "=step|phase|full");
                    defer self.allocator.free(body);
                    const resp = try formatHttpJsonResponse(self.allocator, "404 Not Found", body, false);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                    c.close_after_send = true;
                }
                try self.armSend(idx);
            },
            .audio_generations => {
                if (self.ace_music_pipe == null) {
                    const out = try buildAudioGenerationsResponse(self.allocator, null, self.served_model_name, parsed.body, parsed.keep_alive);
                    defer self.allocator.free(out.resp);
                    try c.tx_pending.appendSlice(self.allocator, out.resp);
                    c.close_after_send = out.close_conn;
                    try self.armSend(idx);
                } else if (self.worker_active) {
                    const body_copy = try self.allocator.dupe(u8, parsed.body);
                    c.enqueue_pending = true;
                    self.io_mu.lock();
                    self.inbox.append(self.allocator, .{ .audio_generations = .{
                        .conn_idx = idx,
                        .conn_gen = c.gen,
                        .keep_alive = parsed.keep_alive,
                        .body = body_copy,
                    } }) catch |err| {
                        self.io_mu.unlock();
                        c.enqueue_pending = false;
                        self.allocator.free(body_copy);
                        return err;
                    };
                    self.io_mu.unlock();
                    self.worker_event.notify();
                } else {
                    const out = try buildAudioGenerationsResponse(self.allocator, self.ace_music_pipe, self.served_model_name, parsed.body, parsed.keep_alive);
                    defer self.allocator.free(out.resp);
                    if (out.status_code == 400) self.http_err_400 += 1;
                    if (out.status_code == 500) self.http_err_500 += 1;
                    try c.tx_pending.appendSlice(self.allocator, out.resp);
                    c.close_after_send = out.close_conn;
                    try self.armSend(idx);
                }
            },
            .decisions_probe => {
                if (!self.model_info.is_d1) {
                    const body = try api.formatApiErrorJson(self.allocator, "not_implemented_error", "decisions endpoint requires a d1 decision model");
                    defer self.allocator.free(body);
                    const resp = try formatHttpJsonResponse(self.allocator, "501 Not Implemented", body, parsed.keep_alive);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                } else {
                    const resp = try std.fmt.allocPrint(
                        self.allocator,
                        "HTTP/1.1 204 No Content\r\n{s}Content-Length: 0\r\nConnection: {s}\r\n\r\n",
                        .{ CORS_HEADERS, if (parsed.keep_alive) "keep-alive" else "close" },
                    );
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                }
                c.close_after_send = !parsed.keep_alive;
                try self.armSend(idx);
            },
            .decisions => {
                if (!self.model_info.is_d1 or self.engine.vtable.runDecisions == null) {
                    const body = try api.formatApiErrorJson(self.allocator, "not_implemented_error", "decisions endpoint requires a d1 decision model");
                    defer self.allocator.free(body);
                    const resp = try formatHttpJsonResponse(self.allocator, "501 Not Implemented", body, false);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                    c.close_after_send = true;
                    try self.armSend(idx);
                } else if (self.worker_active) {
                    const body_copy = try self.allocator.dupe(u8, parsed.body);
                    c.enqueue_pending = true;
                    self.io_mu.lock();
                    self.inbox.append(self.allocator, .{ .decisions = .{
                        .conn_idx = idx,
                        .conn_gen = c.gen,
                        .keep_alive = parsed.keep_alive,
                        .body = body_copy,
                    } }) catch |err| {
                        self.io_mu.unlock();
                        c.enqueue_pending = false;
                        self.allocator.free(body_copy);
                        return err;
                    };
                    self.io_mu.unlock();
                    self.worker_event.notify();
                } else {
                    const json_body = try self.engine.runDecisions(self.allocator, if (self.tok) |t| @ptrCast(t) else null, parsed.body);
                    defer self.allocator.free(json_body);
                    const resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, parsed.keep_alive);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                    c.close_after_send = !parsed.keep_alive;
                    try self.armSend(idx);
                }
            },
            .not_found => {
                const body = try api.formatApiErrorJson(self.allocator, "not_found_error", "unknown endpoint");
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "404 Not Found", body, false);
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = true;
                try self.armSend(idx);
            },
            .spotlight_probe => {
                if (!self.engine.supportsSpotlight()) {
                    c.route = .spotlight;
                    var req_id_buf: [24]u8 = undefined;
                    const req_id_len = self.nextSpotlightReqId(&req_id_buf);
                    self.handleSpotlightError(idx, error.SpotlightNotSupported, req_id_buf[0..req_id_len]);
                    return;
                }
                const resp = try std.fmt.allocPrint(
                    self.allocator,
                    "HTTP/1.1 204 No Content\r\nStencil-Cost-Usd: 0\r\n{s}Content-Length: 0\r\nConnection: {s}\r\n\r\n",
                    .{ CORS_HEADERS, if (parsed.keep_alive) "keep-alive" else "close" },
                );
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                try self.armSend(idx);
            },
            .spotlight => {
                c.route = .spotlight;
                var req_id_buf: [24]u8 = undefined;
                const req_id_len = self.nextSpotlightReqId(&req_id_buf);
                const req_id = req_id_buf[0..req_id_len];

                if (parsed.body.len > spotlight_mod.MAX_SPOTLIGHT_BODY_BYTES) {
                    self.handleSpotlightError(idx, error.SpotlightPayloadTooLarge, req_id);
                    return;
                }
                if (parsed.content_type.len > 0 and !std.ascii.startsWithIgnoreCase(parsed.content_type, "application/json")) {
                    self.handleSpotlightError(idx, error.UnsupportedMediaType, req_id);
                    return;
                }
                if (!self.engine.supportsSpotlight()) {
                    self.handleSpotlightError(idx, error.SpotlightNotSupported, req_id);
                    return;
                }

                var decoded = spotlight_mod.decodeSpotlightBody(self.allocator, parsed.body, parsed.content_encoding) catch |err| {
                    self.handleSpotlightError(idx, err, req_id);
                    return;
                };
                defer decoded.deinit(self.allocator);

                const max_items = @min(self.model_info.max_seq_len, spotlight_mod.MAX_SPOTLIGHT_ITEMS);
                var sp_req = spotlight_mod.parseSpotlightRequestWithMaxItems(
                    self.allocator,
                    decoded.slice,
                    self.served_model_name,
                    max_items,
                ) catch |err| {
                    self.handleSpotlightError(idx, err, req_id);
                    return;
                };
                var free_sp_req = true;
                defer if (free_sp_req) sp_req.deinit();

                if (self.model_info.arch == .modernbert) {
                    sp_req.use_chat_template = false;
                }

                var built = spotlight_mod.buildSpotlightPromptWithMaxSeqLen(
                    self.allocator,
                    self.tok,
                    &sp_req,
                    spotlight_mod.PromptTemplate.fromAny(self.chat_template),
                    self.model_info.max_seq_len,
                ) catch |err| {
                    self.handleSpotlightError(idx, err, req_id);
                    return;
                };
                var free_built = true;
                defer if (free_built) built.deinit();

                if (self.worker_active) {
                    const pending = try self.allocator.create(spotlight_mod.PendingSpotlight);
                    errdefer self.allocator.destroy(pending);
                    pending.* = .{
                        .allocator = self.allocator,
                        .req = sp_req,
                        .built = built,
                        .keep_alive = parsed.keep_alive,
                        .req_id_str = req_id_buf,
                        .req_id_len = req_id_len,
                    };
                    c.stream = false;
                    c.enqueue_pending = true;
                    self.io_mu.lock();
                    self.inbox.append(self.allocator, .{ .spotlight = .{
                        .conn_idx = idx,
                        .conn_gen = c.gen,
                        .pending = pending,
                    } }) catch |err| {
                        self.io_mu.unlock();
                        c.enqueue_pending = false;
                        return err;
                    };
                    self.io_mu.unlock();
                    self.armDisconnectPoll(idx) catch {};
                    free_sp_req = false;
                    free_built = false;
                    self.worker_event.notify();
                } else {
                    var sp_res = self.engine.spotlightScore(self.allocator, .{
                        .prefix_tokens = built.prefix_ids,
                        .ctx_tok_start = built.ctx_tok_start,
                        .ctx_tok_end = built.ctx_tok_end,
                        .queries = built.query_slices,
                        .heads = sp_req.heads,
                        .thinking = sp_req.thinking,
                        .per_head = sp_req.per_head,
                        .num_lines = built.line_map.num_lines,
                        .line_entries = built.line_map.token_entries,
                        .line_weights = built.line_map.weights,
                    }) catch |err| {
                        self.handleSpotlightError(idx, err, req_id);
                        return;
                    };
                    defer sp_res.deinit(self.allocator);
                    const json_body = try spotlight_mod.formatSpotlightResponseJson(self.allocator, &sp_req, &built, &sp_res);
                    defer self.allocator.free(json_body);
                    const resp = try formatStencilHttpResponse(self.allocator, "200 OK", json_body, parsed.keep_alive, req_id, true);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                    c.close_after_send = !parsed.keep_alive;
                    try self.armSend(idx);
                }
            },
            .completions, .chat_completions, .responses, .anthropic_messages => {
                // Fail closed with HTTP 501 for response_format / constrained tool_choice:
                // EngineBackend.enqueue/step do not yet consume per-request DecodeConstraint
                // logit masks, so accepting them (even with a VocabMaskHook configured)
                // would silently generate unconstrained output.
                c.decode_constraint.deinit();
                c.decode_constraint = .{ .allocator = self.allocator, .enabled = false };
                if (req.hasDecodeConstraint()) {
                    return error.UnsupportedOperation;
                }
                // Fail closed with HTTP 501 when cache_control is set, or when
                // prompt_cache_key is set without an active consumer opted in via
                // ServerConfig.accept_prompt_cache_key.
                if (req.cache_control != null or (req.prompt_cache_key != null and !self.accept_prompt_cache_key)) {
                    return error.UnsupportedOperation;
                }
                // Fail closed with HTTP 501 when logprobs / prompt_logprobs / echo is requested
                // on a backend that does not implement it.
                if (req.requestsLogprobs() and !self.engine.supportsPromptLogprobs()) {
                    return error.UnsupportedOperation;
                }
                const prompt_ids = if (req.prompt_token_ids) |tok_ids| blk: {
                    if (tok_ids.len == 0 or (self.model_info.max_seq_len > 0 and tok_ids.len >= self.model_info.max_seq_len)) {
                        return error.InvalidPromptLength;
                    }
                    if (self.model_info.vocab_size > 0) {
                        for (tok_ids) |tid| {
                            if (tid >= self.model_info.vocab_size) return error.InvalidTokenId;
                        }
                    }
                    const owned = try self.allocator.dupe(u32, tok_ids);
                    break :blk owned;
                } else try self.encodePromptTokensWithOpts(req.prompt_text, req.images, req.add_special_tokens);
                var prompt_ids_transferred = false;
                errdefer if (!prompt_ids_transferred) self.allocator.free(prompt_ids);
                const eos_id = (if (self.tok) |t| t.eos_id else null) orelse self.default_eos_id;

                // Reject streamed prompt_logprobs and streamed echo+logprobs explicitly with HTTP 400.
                if (req.route == .completions and req.sampling.stream and (req.prompt_logprobs != null or (req.echo and req.logprobs))) {
                    return error.InvalidJsonBody;
                }
                // Dedicated synchronous eval path for non-streaming `/v1/completions` with
                // `prompt_logprobs` OR `echo: true` + `logprobs` (so echoed prompt tokens
                // include real prompt logprobs and accurate `text_offset` values).
                // Plain `echo: true` without `prompt_logprobs`/`logprobs` stays on the normal path.
                if (req.route == .completions and !req.sampling.stream and (req.prompt_logprobs != null or (req.echo and req.logprobs))) {
                    const top_k: u16 = req.prompt_logprobs orelse @as(u16, req.sampling.top_logprobs);
                    const want_pl = req.prompt_logprobs != null;
                    const model_owned = req.model_name;
                    req.model_name = &.{};
                    const stops_owned = req.stop_sequences;
                    req.stop_sequences = &.{};
                    const echo_prompt_owned: ?[]u8 = if (req.echo and req.prompt_token_ids == null) blk_ep: {
                        const ep = req.prompt_text;
                        req.prompt_text = &.{};
                        break :blk_ep ep;
                    } else null;
                    c.keep_alive = parsed.keep_alive;
                    c.req_start_ns = prof_mod.nowMonotonicNs();
                    if (echo_prompt_owned == null) {
                        self.allocator.free(req.prompt_text);
                        req.prompt_text = &.{};
                    }
                    for (req.images) |*im| im.deinit();
                    if (req.images.len > 0) self.allocator.free(req.images);
                    req.images = &.{};

                    if (self.worker_active) {
                        c.enqueue_pending = true;
                        self.io_mu.lock();
                        self.inbox.append(self.allocator, .{ .prompt_logprobs = .{
                            .conn_idx = idx,
                            .conn_gen = c.gen,
                            .keep_alive = parsed.keep_alive,
                            .model_name = model_owned,
                            .prompt_ids = prompt_ids,
                            .top_k = top_k,
                            .want_prompt_logprobs = want_pl,
                            .want_completion_logprobs = req.logprobs,
                            .echo = req.echo,
                            .sampling = req.sampling,
                            .eos_id = eos_id,
                            .stop_sequences = stops_owned,
                            .echo_prompt_text = echo_prompt_owned,
                        } }) catch |err| {
                            self.io_mu.unlock();
                            c.enqueue_pending = false;
                            self.allocator.free(model_owned);
                            for (stops_owned) |s| self.allocator.free(s);
                            if (stops_owned.len > 0) self.allocator.free(stops_owned);
                            if (echo_prompt_owned) |ep| self.allocator.free(ep);
                            return err;
                        };
                        self.io_mu.unlock();
                        prompt_ids_transferred = true;
                        self.armDisconnectPoll(idx) catch {};
                        self.worker_event.notify();
                    } else {
                        defer self.allocator.free(model_owned);
                        defer self.allocator.free(prompt_ids);
                        defer {
                            for (stops_owned) |s| self.allocator.free(s);
                            if (stops_owned.len > 0) self.allocator.free(stops_owned);
                            if (echo_prompt_owned) |ep| self.allocator.free(ep);
                        }
                        prompt_ids_transferred = true;
                        const json_body = try self.runPromptLogprobsFormat(
                            model_owned,
                            prompt_ids,
                            top_k,
                            want_pl,
                            req.logprobs,
                            req.echo,
                            req.sampling,
                            eos_id,
                            stops_owned,
                            echo_prompt_owned,
                        );
                        defer self.allocator.free(json_body);
                        const resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, parsed.keep_alive);
                        defer self.allocator.free(resp);
                        try c.tx_pending.appendSlice(self.allocator, resp);
                        c.close_after_send = !parsed.keep_alive;
                        try self.armSend(idx);
                    }
                    return;
                }

                c.route = req.route;
                c.stream = req.sampling.stream;
                c.include_usage = req.include_usage;
                c.keep_alive = parsed.keep_alive;
                c.want_logprobs = req.logprobs;
                for (c.logprobs_acc.items) |*lp| lp.deinit(self.allocator);
                c.logprobs_acc.clearRetainingCapacity();
                c.completion_text_offset = 0;
                c.completion_lp_cursor = 0;
                if (c.escaped_model_owned and c.escaped_model_name.len > 0) self.allocator.free(c.escaped_model_name);
                c.escaped_model_name = &.{};
                c.escaped_model_owned = false;
                if (c.model_name.len > 0) self.allocator.free(c.model_name);
                c.model_name = req.model_name;
                req.model_name = &.{};
                if (std.mem.eql(u8, c.model_name, self.served_model_name)) {
                    c.escaped_model_name = self.escaped_served_model_name;
                } else {
                    c.escaped_model_name = try api.jsonEscapedAlloc(self.allocator, c.model_name);
                    c.escaped_model_owned = true;
                }
                c.prompt_tokens_n = prompt_ids.len;
                c.req_start_ns = prof_mod.nowMonotonicNs();
                c.first_tok_ns = 0;
                c.stream_text_acc.clearRetainingCapacity();
                if (req.route == .completions and req.echo) {
                    if (req.prompt_token_ids) |tids| {
                        for (tids) |tid| {
                            const s = if (self.tok) |t| t.decodedTokenBytes(tid, false) else &[_]u8{@intCast('a' + (tid % 26))};
                            try c.stream_text_acc.appendSlice(self.allocator, s);
                        }
                    } else {
                        try c.stream_text_acc.appendSlice(self.allocator, req.prompt_text);
                    }
                }
                c.audio_acc.clearRetainingCapacity();
                c.native_protocol = (req.route == .chat_completions or req.route == .responses or req.route == .anthropic_messages);
                c.allow_native_tools = c.native_protocol and req.allow_native_tools;
                c.parallel_tool_calls = req.parallel_tool_calls;
                c.emit_anthropic_thinking = (req.route == .anthropic_messages) and req.emit_anthropic_thinking;
                for (c.responses_calls.items) |*rc| rc.deinit(self.allocator);
                c.responses_calls.clearRetainingCapacity();
                c.responses_reasoning_started = false;
                c.responses_reasoning_output_index = 0;
                c.responses_msg_started = false;
                c.responses_msg_output_index = 0;
                c.responses_next_output_index = 0;
                c.responses_seq = 0;
                c.prompt_cache_key_hash = req.promptCacheKeyHash();
                c.cache_ephemeral = false;
                req.sampling.prompt_cache_key_hash = c.prompt_cache_key_hash;
                c.native_stream.deinit(self.allocator);
                c.native_stream = if (c.native_protocol) blk: {
                    var ns = tool_calls_mod.NativeStream.init(self.allocator, self.chat_template, c.allow_native_tools, req.prompt_text, !c.stream);
                    ns.stream_tool_deltas = c.stream and c.allow_native_tools;
                    ns.tool_schemas = req.tool_schemas;
                    req.tool_schemas = &.{};
                    break :blk ns;
                } else .{};
                c.reasoning_acc.clearRetainingCapacity();
                c.stop_matcher.deinit(self.allocator);
                for (c.stop_sequences) |s| self.allocator.free(s);
                if (c.stop_sequences.len > 0) self.allocator.free(c.stop_sequences);
                c.stop_sequences = req.stop_sequences;
                req.stop_sequences = &.{};
                c.stop_matcher = api.StopMatcher.init(@ptrCast(c.stop_sequences));
                c.stop_triggered = false;
                c.streamed_tool_calls = 0;
                c.anth_block_open = .none;
                c.anth_block_index = 0;
                c.anth_any_block_emitted = false;
                // Native reasoning/tool control tokens must remain visible to
                // the active family's parser; completions keep special-token filtering.
                c.stream_dec = if (self.tok) |t| tok_mod.BpeTokenizer.StreamDecoder.init(t, self.allocator, !c.native_protocol) else null;

                const imgs = req.images;
                req.images = &.{};
                self.allocator.free(req.prompt_text);
                req.prompt_text = &.{};

                if (self.worker_active) {
                    c.enqueue_pending = true;
                    self.io_mu.lock();
                    self.inbox.append(self.allocator, .{ .enqueue = .{
                        .conn_idx = idx,
                        .conn_gen = c.gen,
                        .prompt_ids = prompt_ids,
                        .images = imgs,
                        .sampling = req.sampling,
                        .eos_id = eos_id,
                    } }) catch |err| {
                        self.io_mu.unlock();
                        c.enqueue_pending = false;
                        for (imgs) |*im| @constCast(im).deinit();
                        if (imgs.len > 0) self.allocator.free(imgs);
                        return err;
                    };
                    self.io_mu.unlock();
                    prompt_ids_transferred = true;
                    self.armDisconnectPoll(idx) catch {};
                    self.worker_event.notify();
                } else {
                    prompt_ids_transferred = true;
                    defer self.allocator.free(prompt_ids);
                    const rid = self.engine.enqueue(prompt_ids, imgs, req.sampling, eos_id) catch |err| {
                        for (imgs) |*im| im.deinit();
                        self.allocator.free(imgs);
                        return err;
                    };
                    try self.onRequestEnqueued(idx, rid, false);
                }
            },
        }
    }

    fn appendOpenAiChunkedDelta(
        self: *IoUringHttpServer,
        c: *ConnState,
        delta_text: []const u8,
        finish_reason: ?[]const u8,
    ) !void {
        try appendHttpChunkWith(
            self.allocator,
            &c.tx_pending,
            .{ c.route == .chat_completions, c.req_id, c.escaped_model_name, delta_text, finish_reason },
            struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendOpenAiSseDeltaEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4]);
                }
            }.run,
        );
    }

    fn appendOpenAiReasoningChunkedDelta(
        self: *IoUringHttpServer,
        c: *ConnState,
        delta_text: []const u8,
        finish_reason: ?[]const u8,
    ) !void {
        try appendHttpChunkWith(
            self.allocator,
            &c.tx_pending,
            .{ c.req_id, c.escaped_model_name, delta_text, finish_reason },
            struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendOpenAiSseReasoningDeltaEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                }
            }.run,
        );
    }

    fn onRequestEnqueued(self: *IoUringHttpServer, idx: usize, rid: u64, coalesce_send: bool) !void {
        var c = &self.conns[idx];
        c.enqueue_pending = false;
        c.req_id = rid;
        try self.req_to_conn.put(self.allocator, rid, idx);
        try self.armDisconnectPoll(idx);

        if (c.stream) {
            try c.tx_pending.appendSlice(self.allocator, HTTP_SSE_HEADER);
            if (c.route == .anthropic_messages) {
                if (c.native_protocol) {
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ rid, c.escaped_model_name, c.prompt_tokens_n }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendAnthropicSseMessageStartEscaped(alloc, out, ctx[0], ctx[1], ctx[2]);
                        }
                    }.run);
                } else {
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ rid, c.escaped_model_name, c.prompt_tokens_n }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendAnthropicSseStartEscaped(alloc, out, ctx[0], ctx[1], ctx[2]);
                        }
                    }.run);
                }
            } else if (c.route == .responses) {
                const seq = nextResponsesSeq(c);
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ rid, c.escaped_model_name, seq }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendResponsesSseCreatedEscaped(alloc, out, ctx[0], ctx[1], ctx[2]);
                    }
                }.run);
            } else if (c.route == .completions and c.stream_text_acc.items.len > 0) {
                // Emit echoed prompt text as the initial SSE delta (stream+echo+logprobs is rejected above).
                try self.appendOpenAiChunkedDelta(c, c.stream_text_acc.items, null);
                c.completion_text_offset = api.countUtf8CharsLossy(c.stream_text_acc.items);
                c.stream_text_acc.clearRetainingCapacity();
            }
            if (coalesce_send) {
                try self.markDirty(idx);
            } else {
                try self.armSend(idx);
            }
        }
    }

    fn appendAnthropicChunkedDelta(
        self: *IoUringHttpServer,
        c: *ConnState,
        delta_text: []const u8,
    ) !void {
        try appendHttpChunkWith(
            self.allocator,
            &c.tx_pending,
            delta_text,
            struct {
                fn run(txt: []const u8, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendAnthropicSseDelta(alloc, out, txt);
                }
            }.run,
        );
    }

    fn appendNativeToolCallsChunk(
        self: *IoUringHttpServer,
        c: *ConnState,
        calls: []const mistral5_tools.ToolCall,
    ) !void {
        try appendHttpChunkWith(
            self.allocator,
            &c.tx_pending,
            .{ c.req_id, c.escaped_model_name, calls, "tool_calls" },
            struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendOpenAiSseToolCallsEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                }
            }.run,
        );
    }

    fn closeOpenAnthropicBlock(self: *IoUringHttpServer, c: *ConnState) !void {
        if (c.anth_block_open == .none) return;
        try appendHttpChunkWith(self.allocator, &c.tx_pending, c.anth_block_index, struct {
            fn run(index: usize, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                try api.appendAnthropicSseBlockStop(alloc, out, index);
            }
        }.run);
        c.anth_block_open = .none;
        c.anth_block_index += 1;
    }

    fn emitAnthropicStreamSegment(self: *IoUringHttpServer, c: *ConnState, kind: reasoning.SegmentKind, text: []const u8) !void {
        if (text.len == 0) return;
        const target_state: @TypeOf(c.anth_block_open) = if (kind == .reasoning) .thinking else .text;
        if (c.anth_block_open != target_state) {
            try self.closeOpenAnthropicBlock(c);
            const btype: []const u8 = if (kind == .reasoning) "thinking" else "text";
            try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.anth_block_index, btype }, struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendAnthropicSseBlockStart(alloc, out, ctx[0], ctx[1]);
                }
            }.run);
            c.anth_block_open = target_state;
            c.anth_any_block_emitted = true;
        }
        if (kind == .reasoning) {
            try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.anth_block_index, text }, struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendAnthropicSseThinkingDeltaAt(alloc, out, ctx[0], ctx[1]);
                }
            }.run);
        } else {
            try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.anth_block_index, text }, struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendAnthropicSseTextDeltaAt(alloc, out, ctx[0], ctx[1]);
                }
            }.run);
        }
    }

    fn nextResponsesSeq(c: *ConnState) u32 {
        const s = c.responses_seq;
        c.responses_seq += 1;
        return s;
    }

    fn emitNativeSegments(self: *IoUringHttpServer, c: *ConnState, segs: []const reasoning.Segment) !void {
        for (segs) |segment| {
            if (segment.text.len == 0) continue;
            switch (segment.kind) {
                .reasoning => {
                    if (c.route == .anthropic_messages) {
                        if (!c.emit_anthropic_thinking) continue;
                        if (c.stream) {
                            try self.emitAnthropicStreamSegment(c, .reasoning, segment.text);
                        } else {
                            try c.reasoning_acc.appendSlice(self.allocator, segment.text);
                        }
                    } else if (c.route == .responses) {
                        if (c.stream) {
                            if (!c.responses_reasoning_started) {
                                c.responses_reasoning_output_index = c.responses_next_output_index;
                                c.responses_next_output_index += 1;
                                const s_ri = nextResponsesSeq(c);
                                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_reasoning_output_index, s_ri }, struct {
                                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                        try api.appendResponsesSseReasoningItemAdded(alloc, out, ctx[0], ctx[1], ctx[2]);
                                    }
                                }.run);
                                c.responses_reasoning_started = true;
                            }
                            const s_rd = nextResponsesSeq(c);
                            try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_reasoning_output_index, segment.text, s_rd }, struct {
                                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                    try api.appendResponsesSseReasoningSummaryTextDelta(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                                }
                            }.run);
                        }
                        try c.reasoning_acc.appendSlice(self.allocator, segment.text);
                    } else {
                        if (c.stream) {
                            try self.appendOpenAiReasoningChunkedDelta(c, segment.text, null);
                        } else {
                            try c.reasoning_acc.appendSlice(self.allocator, segment.text);
                        }
                    }
                },
                .content => {
                    if (c.stream) {
                        if (c.route == .anthropic_messages) {
                            try self.emitAnthropicStreamSegment(c, .content, segment.text);
                        } else if (c.route == .responses) {
                            if (!c.responses_msg_started) {
                                c.responses_msg_output_index = c.responses_next_output_index;
                                c.responses_next_output_index += 1;
                                const s_item = nextResponsesSeq(c);
                                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_msg_output_index, s_item }, struct {
                                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                        try api.appendResponsesSseMessageItemAdded(alloc, out, ctx[0], ctx[1], ctx[2]);
                                    }
                                }.run);
                                const s_part = nextResponsesSeq(c);
                                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_msg_output_index, s_part }, struct {
                                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                        try api.appendResponsesSseContentPartAdded(alloc, out, ctx[0], ctx[1], ctx[2]);
                                    }
                                }.run);
                                c.responses_msg_started = true;
                            }
                            try c.stream_text_acc.appendSlice(self.allocator, segment.text);
                            const s_delta = nextResponsesSeq(c);
                            try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_msg_output_index, segment.text, s_delta }, struct {
                                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                    try api.appendResponsesSseTextDelta(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                                }
                            }.run);
                        } else {
                            try self.appendOpenAiChunkedDelta(c, segment.text, null);
                        }
                    } else {
                        try c.stream_text_acc.appendSlice(self.allocator, segment.text);
                    }
                },
            }
        }
    }

    fn emitNativeToolDeltas(self: *IoUringHttpServer, c: *ConnState, deltas: []const tool_calls_mod.ToolCallDelta) !void {
        if (!c.stream or !c.allow_native_tools or deltas.len == 0) return;
        for (deltas) |td| {
            // Honor parallel_tool_calls: false by suppressing calls beyond index 0.
            if (!c.parallel_tool_calls and td.index > 0) continue;
            if (td.id.len > 0) c.streamed_tool_calls += 1;
            if (c.route == .anthropic_messages) {
                if (td.id.len > 0) {
                    try self.closeOpenAnthropicBlock(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.anth_block_index, td.id, td.name }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendAnthropicSseToolUseStart(alloc, out, ctx[0], ctx[1], ctx[2]);
                        }
                    }.run);
                    c.anth_block_open = .tool_use;
                    c.anth_any_block_emitted = true;
                }
                if (td.arguments_delta.len > 0) {
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.anth_block_index, td.arguments_delta }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendAnthropicSseInputJsonDelta(alloc, out, ctx[0], ctx[1]);
                        }
                    }.run);
                }
            } else if (c.route == .responses) {
                while (c.responses_calls.items.len <= td.index) {
                    try c.responses_calls.append(self.allocator, .{});
                }
                var rc = &c.responses_calls.items[td.index];
                if (td.id.len > 0) {
                    // Allocate each Responses output_index once persistently so delayed text
                    // or reasoning never shifts indexes already issued to clients.
                    rc.output_index = c.responses_next_output_index;
                    c.responses_next_output_index += 1;
                    if (rc.id.len > 0) self.allocator.free(rc.id);
                    rc.id = try self.allocator.dupe(u8, td.id);
                    if (rc.name.len > 0) self.allocator.free(rc.name);
                    rc.name = try self.allocator.dupe(u8, td.name);
                    const s_added = nextResponsesSeq(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, rc.output_index, rc.id, rc.name, s_added }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendResponsesSseOutputItemAdded(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4]);
                        }
                    }.run);
                }
                if (td.arguments_delta.len > 0) {
                    try rc.args.appendSlice(self.allocator, td.arguments_delta);
                    const s_args = nextResponsesSeq(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, rc.output_index, td.arguments_delta, s_args }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendResponsesSseFunctionArgsDelta(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                        }
                    }.run);
                }
            } else {
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.escaped_model_name, td }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendOpenAiSseToolCallDeltaEscaped(alloc, out, ctx[0], ctx[1], ctx[2]);
                    }
                }.run);
            }
        }
    }

    fn finishNativeStream(
        self: *IoUringHttpServer,
        ci: usize,
        c: *ConnState,
        d: backend_mod.TokenDelta,
        raw_calls: []const mistral5_tools.ToolCall,
    ) !void {
        const calls = if (!c.parallel_tool_calls and raw_calls.len > 1) raw_calls[0..1] else raw_calls;
        const has_calls = c.allow_native_tools and (calls.len > 0 or c.streamed_tool_calls > 0);
        if (c.route == .anthropic_messages) {
            try self.closeOpenAnthropicBlock(c);
            if (has_calls) {
                for (calls) |call| {
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.anth_block_index, call }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendAnthropicSseToolUseBlock(alloc, out, ctx[0], ctx[1]);
                        }
                    }.run);
                    c.anth_block_index += 1;
                    c.anth_any_block_emitted = true;
                }
            }
            if (!c.anth_any_block_emitted) {
                try appendHttpChunkWith(self.allocator, &c.tx_pending, c.anth_block_index, struct {
                    fn run(index: usize, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendAnthropicSseBlockStart(alloc, out, index, "text");
                        try api.appendAnthropicSseBlockStop(alloc, out, index);
                    }
                }.run);
                c.anth_block_index += 1;
                c.anth_any_block_emitted = true;
            }
            const stop_reason: []const u8 = if (has_calls)
                "tool_use"
            else if (c.stop_triggered)
                "stop_sequence"
            else if (std.mem.eql(u8, d.finish_reason, "stop"))
                "end_turn"
            else
                "max_tokens";
            try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ d.completion_tokens, d.cached_prompt_tokens, stop_reason }, struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendAnthropicSseMessageEndWithCache(alloc, out, ctx[0], ctx[1], 0, ctx[2]);
                }
            }.run);
            try c.tx_pending.appendSlice(self.allocator, "0\r\n\r\n");
            c.close_after_send = true;
            self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, stop_reason);
            self.clearConnReq(c);
            self.cancelDisconnectPoll(ci);
            return;
        }
        if (c.route == .responses) {
            const reasoning_content: ?[]const u8 = if (c.reasoning_acc.items.len > 0) c.reasoning_acc.items else null;
            if (c.responses_reasoning_started) {
                const s_r_done = nextResponsesSeq(c);
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_reasoning_output_index, c.reasoning_acc.items, s_r_done }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendResponsesSseReasoningItemDone(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                    }
                }.run);
            }
            if (c.responses_msg_started) {
                const s_cp_done = nextResponsesSeq(c);
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_msg_output_index, c.stream_text_acc.items, s_cp_done }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendResponsesSseContentPartDone(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                    }
                }.run);
                const s_msg_done = nextResponsesSeq(c);
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.responses_msg_output_index, c.stream_text_acc.items, s_msg_done }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendResponsesSseMessageItemDone(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                    }
                }.run);
            }
            var assembled_calls = std.ArrayList(mistral5_tools.ToolCall).empty;
            defer assembled_calls.deinit(self.allocator);
            var fc_indices = std.ArrayList(usize).empty;
            defer fc_indices.deinit(self.allocator);
            if (c.allow_native_tools and c.responses_calls.items.len > 0) {
                const limit = if (!c.parallel_tool_calls) @min(@as(usize, 1), c.responses_calls.items.len) else c.responses_calls.items.len;
                for (c.responses_calls.items[0..limit]) |rc| {
                    if (rc.id.len == 0 or rc.name.len == 0) continue;
                    const s_args_done = nextResponsesSeq(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, rc.output_index, rc.args.items, s_args_done }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendResponsesSseFunctionArgsDone(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                        }
                    }.run);
                    const s_fc_done = nextResponsesSeq(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, rc.output_index, rc.id, rc.name, rc.args.items, s_fc_done }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendResponsesSseFunctionItemDone(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5]);
                        }
                    }.run);
                    try assembled_calls.append(self.allocator, .{
                        .id = rc.id,
                        .name = rc.name,
                        .arguments = rc.args.items,
                    });
                    try fc_indices.append(self.allocator, rc.output_index);
                }
            }
            if (c.allow_native_tools and calls.len > 0) {
                for (calls) |call| {
                    if (!c.parallel_tool_calls and assembled_calls.items.len >= 1) break;
                    var already_emitted = false;
                    for (assembled_calls.items) |existing| {
                        if (call.id.len > 0 and std.mem.eql(u8, existing.id, call.id)) {
                            already_emitted = true;
                            break;
                        }
                    }
                    if (already_emitted) continue;
                    const fc_idx = c.responses_next_output_index;
                    c.responses_next_output_index += 1;
                    const s_added = nextResponsesSeq(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, fc_idx, call.id, call.name, s_added }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendResponsesSseOutputItemAdded(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4]);
                        }
                    }.run);
                    if (call.arguments.len > 0) {
                        const s_args = nextResponsesSeq(c);
                        try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, fc_idx, call.arguments, s_args }, struct {
                            fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                try api.appendResponsesSseFunctionArgsDelta(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                            }
                        }.run);
                    }
                    const s_args_done = nextResponsesSeq(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, fc_idx, call.arguments, s_args_done }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendResponsesSseFunctionArgsDone(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3]);
                        }
                    }.run);
                    const s_fc_done = nextResponsesSeq(c);
                    try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, fc_idx, call.id, call.name, call.arguments, s_fc_done }, struct {
                        fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                            try api.appendResponsesSseFunctionItemDone(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5]);
                        }
                    }.run);
                    try assembled_calls.append(self.allocator, call);
                    try fc_indices.append(self.allocator, fc_idx);
                }
            }
            const resp_calls: []const mistral5_tools.ToolCall = if (c.allow_native_tools) assembled_calls.items else &.{};
            const resp_indices: ?[]const usize = if (fc_indices.items.len > 0) fc_indices.items else null;
            const reasoning_idx: ?usize = if (c.responses_reasoning_started) c.responses_reasoning_output_index else null;
            const msg_idx: ?usize = if (c.responses_msg_started) c.responses_msg_output_index else null;
            const s_completed = nextResponsesSeq(c);
            try appendHttpChunkWith(
                self.allocator,
                &c.tx_pending,
                .{ c.req_id, c.model_name, d.finish_reason, reasoning_content, c.stream_text_acc.items, resp_calls, reasoning_idx, msg_idx, resp_indices, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, s_completed },
                struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendResponsesSseCompletedOrdered(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5], ctx[6], ctx[7], ctx[8], ctx[9], ctx[10], ctx[11], ctx[12]);
                    }
                }.run,
            );
            try c.tx_pending.appendSlice(self.allocator, "0\r\n\r\n");
            c.close_after_send = true;
            const log_status: []const u8 = if (std.mem.eql(u8, d.finish_reason, "length")) "incomplete" else "completed";
            self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, log_status);
            self.clearConnReq(c);
            self.cancelDisconnectPoll(ci);
            return;
        }
        const finish_reason = if (has_calls) "tool_calls" else d.finish_reason;
        if (calls.len > 0 and c.allow_native_tools) {
            try self.appendNativeToolCallsChunk(c, calls);
        } else {
            try self.appendOpenAiChunkedDelta(c, "", finish_reason);
        }
        if (c.include_usage) {
            try appendHttpChunkWith(
                self.allocator,
                &c.tx_pending,
                .{ c.route == .chat_completions, c.req_id, c.escaped_model_name, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens },
                struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendOpenAiSseUsageEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5]);
                    }
                }.run,
            );
        }
        try appendHttpChunk(self.allocator, &c.tx_pending, "data: [DONE]\n\n");
        try c.tx_pending.appendSlice(self.allocator, "0\r\n\r\n");
        c.close_after_send = true;
        self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, finish_reason);
        self.clearConnReq(c);
        self.cancelDisconnectPoll(ci);
    }

    fn finishNativeNonStream(
        self: *IoUringHttpServer,
        ci: usize,
        c: *ConnState,
        d: backend_mod.TokenDelta,
        raw_calls: []const mistral5_tools.ToolCall,
    ) !void {
        const calls = if (!c.parallel_tool_calls and raw_calls.len > 1) raw_calls[0..1] else raw_calls;
        const has_calls = c.allow_native_tools and calls.len > 0;
        const reasoning_content: ?[]const u8 = if (c.reasoning_acc.items.len > 0) c.reasoning_acc.items else null;
        if (c.route == .anthropic_messages) {
            const stop_reason: []const u8 = if (has_calls)
                "tool_use"
            else if (c.stop_triggered)
                "stop_sequence"
            else if (std.mem.eql(u8, d.finish_reason, "stop"))
                "end_turn"
            else
                "max_tokens";
            const json_body = try api.formatAnthropicMessageJsonWithBlocksAndCache(
                self.allocator,
                c.req_id,
                c.model_name,
                if (c.emit_anthropic_thinking) reasoning_content else null,
                c.stream_text_acc.items,
                if (has_calls) calls else &.{},
                d.prompt_tokens,
                d.completion_tokens,
                d.cached_prompt_tokens,
                0,
                stop_reason,
            );
            defer self.allocator.free(json_body);
            const http_resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, c.keep_alive);
            defer self.allocator.free(http_resp);
            try c.tx_pending.appendSlice(self.allocator, http_resp);
            c.close_after_send = !c.keep_alive;
            self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, stop_reason);
            self.clearConnReq(c);
            self.cancelDisconnectPoll(ci);
            return;
        }
        if (c.route == .responses) {
            const json_body = try api.formatResponsesJsonEx(
                self.allocator,
                c.req_id,
                c.model_name,
                d.finish_reason,
                reasoning_content,
                c.stream_text_acc.items,
                if (has_calls) calls else &.{},
                d.prompt_tokens,
                d.completion_tokens,
                d.cached_prompt_tokens,
            );
            defer self.allocator.free(json_body);
            const http_resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, c.keep_alive);
            defer self.allocator.free(http_resp);
            try c.tx_pending.appendSlice(self.allocator, http_resp);
            c.close_after_send = !c.keep_alive;
            const log_status: []const u8 = if (std.mem.eql(u8, d.finish_reason, "length")) "incomplete" else "completed";
            self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, log_status);
            self.clearConnReq(c);
            self.cancelDisconnectPoll(ci);
            return;
        }
        const finish_reason = if (has_calls) "tool_calls" else d.finish_reason;
        const lp_slice_opt: ?[]const api.DecodedTokenLogprob = if (c.want_logprobs and c.logprobs_acc.items.len > 0)
            try self.materializeDecodedLogprobs(c.logprobs_acc.items)
        else
            null;
        defer if (lp_slice_opt) |s| self.freeMaterializedDecodedLogprobs(s);
        const json_body = if (!has_calls and c.audio_acc.items.len > 0)
            try api.formatChatCompletionAudioJsonWithReasoning(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, reasoning_content, c.audio_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, finish_reason)
        else if (c.allow_native_tools)
            try api.formatChatCompletionJsonWithReasoningToolsAndLogprobs(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, reasoning_content, calls, lp_slice_opt, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, finish_reason)
        else
            try api.formatChatCompletionJsonWithReasoningAndLogprobs(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, reasoning_content, lp_slice_opt, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, finish_reason);
        defer self.allocator.free(json_body);
        const http_resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, c.keep_alive);
        defer self.allocator.free(http_resp);
        try c.tx_pending.appendSlice(self.allocator, http_resp);
        c.close_after_send = !c.keep_alive;
        self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, finish_reason);
        self.clearConnReq(c);
        self.cancelDisconnectPoll(ci);
    }

    fn processNativeDelta(
        self: *IoUringHttpServer,
        ci: usize,
        c: *ConnState,
        d: backend_mod.TokenDelta,
        piece: []const u8,
    ) !void {
        if (c.stop_matcher.active()) {
            var stop_hit = false;
            if (piece.len > 0) {
                var segs = try c.native_stream.push(self.allocator, c.req_id, piece);
                defer segs.deinit(self.allocator);
                for (segs.segments) |segment| {
                    if (segment.kind == .content) {
                        var sr = try c.stop_matcher.push(self.allocator, segment.text);
                        defer sr.deinit(self.allocator);
                        if (sr.emit.len > 0) {
                            const tmp_seg = [_]reasoning.Segment{.{ .kind = .content, .text = sr.emit }};
                            try self.emitNativeSegments(c, &tmp_seg);
                        }
                        if (sr.matched) {
                            stop_hit = true;
                            c.stop_triggered = true;
                            break;
                        }
                    } else {
                        const tmp_seg = [_]reasoning.Segment{segment};
                        try self.emitNativeSegments(c, &tmp_seg);
                    }
                }
                if (!stop_hit and !c.stop_triggered) {
                    try self.emitNativeToolDeltas(c, segs.tool_deltas);
                }
            }
            if (stop_hit or d.finished) {
                if (stop_hit and !d.finished) self.postCancel(d.req_id);
                if (!stop_hit) {
                    if (c.stream_dec) |*sd| {
                        const rem = try sd.flush();
                        defer self.allocator.free(rem);
                        if (rem.len > 0) {
                            var rem_segs = try c.native_stream.push(self.allocator, c.req_id, rem);
                            defer rem_segs.deinit(self.allocator);
                            for (rem_segs.segments) |segment| {
                                if (segment.kind == .content) {
                                    var sr = try c.stop_matcher.push(self.allocator, segment.text);
                                    defer sr.deinit(self.allocator);
                                    if (sr.emit.len > 0) {
                                        const tmp_seg = [_]reasoning.Segment{.{ .kind = .content, .text = sr.emit }};
                                        try self.emitNativeSegments(c, &tmp_seg);
                                    }
                                    if (sr.matched) {
                                        c.stop_triggered = true;
                                        break;
                                    }
                                } else {
                                    const tmp_seg = [_]reasoning.Segment{segment};
                                    try self.emitNativeSegments(c, &tmp_seg);
                                }
                            }
                            if (!c.stop_triggered) {
                                try self.emitNativeToolDeltas(c, rem_segs.tool_deltas);
                            }
                        }
                    }
                    var fin = try c.native_stream.finish(self.allocator, c.req_id);
                    defer {
                        fin.segments.deinit(self.allocator);
                        for (fin.calls) |*call| call.deinit(self.allocator);
                        self.allocator.free(fin.calls);
                    }
                    for (fin.segments.segments) |segment| {
                        if (segment.kind == .content and !c.stop_triggered) {
                            var sr = try c.stop_matcher.push(self.allocator, segment.text);
                            defer sr.deinit(self.allocator);
                            if (sr.emit.len > 0) {
                                const tmp_seg = [_]reasoning.Segment{.{ .kind = .content, .text = sr.emit }};
                                try self.emitNativeSegments(c, &tmp_seg);
                            }
                            if (sr.matched) c.stop_triggered = true;
                        } else if (segment.kind == .reasoning) {
                            const tmp_seg = [_]reasoning.Segment{segment};
                            try self.emitNativeSegments(c, &tmp_seg);
                        }
                    }
                    var fl = try c.stop_matcher.flush(self.allocator);
                    defer fl.deinit(self.allocator);
                    if (fl.emit.len > 0) {
                        const tmp_seg = [_]reasoning.Segment{.{ .kind = .content, .text = fl.emit }};
                        try self.emitNativeSegments(c, &tmp_seg);
                    }
                    if (fl.matched) c.stop_triggered = true;
                    if (!c.stop_triggered) {
                        try self.emitNativeToolDeltas(c, fin.segments.tool_deltas);
                    }
                    var dd = d;
                    if (c.stop_triggered) dd.finish_reason = "stop";
                    if (c.stream) {
                        try self.finishNativeStream(ci, c, dd, fin.calls);
                    } else {
                        try self.finishNativeNonStream(ci, c, dd, fin.calls);
                    }
                } else {
                    // Retain already-completed Inkling/Muse calls before finalizing stopped request.
                    const done_calls = try c.native_stream.takeCompletedCalls(self.allocator);
                    defer {
                        for (done_calls) |*call| call.deinit(self.allocator);
                        self.allocator.free(done_calls);
                    }
                    var dd = d;
                    dd.finished = true;
                    dd.finish_reason = "stop";
                    if (c.stream) {
                        try self.finishNativeStream(ci, c, dd, done_calls);
                    } else {
                        try self.finishNativeNonStream(ci, c, dd, done_calls);
                    }
                }
                if (self.prof) |p| p.onSseEnqueue(d.req_id, c.tx_pending.items.len);
                try self.markDirty(ci);
                return;
            }
            if (c.stream) try self.markDirty(ci);
            return;
        }
        if (piece.len > 0) {
            var segs = try c.native_stream.push(self.allocator, c.req_id, piece);
            defer segs.deinit(self.allocator);
            try self.emitNativeSegments(c, segs.segments);
            try self.emitNativeToolDeltas(c, segs.tool_deltas);
        }
        if (!d.finished) {
            if (c.stream) try self.markDirty(ci);
            return;
        }

        if (c.stream_dec) |*sd| {
            const rem = try sd.flush();
            defer self.allocator.free(rem);
            if (rem.len > 0) {
                var rem_segs = try c.native_stream.push(self.allocator, c.req_id, rem);
                defer rem_segs.deinit(self.allocator);
                try self.emitNativeSegments(c, rem_segs.segments);
                try self.emitNativeToolDeltas(c, rem_segs.tool_deltas);
            }
        }
        var fin = try c.native_stream.finish(self.allocator, c.req_id);
        defer {
            fin.segments.deinit(self.allocator);
            for (fin.calls) |*call| call.deinit(self.allocator);
            self.allocator.free(fin.calls);
        }
        try self.emitNativeSegments(c, fin.segments.segments);
        try self.emitNativeToolDeltas(c, fin.segments.tool_deltas);
        if (c.stream) {
            try self.finishNativeStream(ci, c, d, fin.calls);
        } else {
            try self.finishNativeNonStream(ci, c, d, fin.calls);
        }
        if (self.prof) |p| p.onSseEnqueue(d.req_id, c.tx_pending.items.len);
        try self.markDirty(ci);
    }

    fn decodeRawTokenBytesOwned(self: *IoUringHttpServer, token_id: u32) ![]u8 {
        if (self.tok) |t| {
            return try self.allocator.dupe(u8, t.decodedTokenBytes(token_id, false));
        }
        const ch: u8 = @intCast('a' + (token_id % 26));
        return try std.fmt.allocPrint(self.allocator, "{c}", .{ch});
    }

    fn recordDeltaLogprob(self: *IoUringHttpServer, c: *ConnState, d: backend_mod.TokenDelta) !void {
        if (!c.want_logprobs) return;
        const lp_val = d.logprob orelse return;
        const tok_bytes = try self.decodeRawTokenBytesOwned(d.token_id);
        errdefer self.allocator.free(tok_bytes);
        var top_meta: []backend_mod.TopLogprob = &.{};
        var top_toks: [][]u8 = &.{};
        if (d.top_logprobs) |src_top| {
            if (src_top.len > 0) {
                top_meta = try self.allocator.dupe(backend_mod.TopLogprob, src_top);
                errdefer self.allocator.free(top_meta);
                top_toks = try self.allocator.alloc([]u8, src_top.len);
                var built: usize = 0;
                errdefer {
                    for (top_toks[0..built]) |s| self.allocator.free(s);
                    self.allocator.free(top_toks);
                }
                for (src_top, 0..) |st, i| {
                    top_toks[i] = try self.decodeRawTokenBytesOwned(st.token_id);
                    built += 1;
                }
            }
        }
        try c.logprobs_acc.append(self.allocator, .{
            .token_id = d.token_id,
            .token = tok_bytes,
            .logprob = lp_val,
            .rank = 1,
            .top_tokens = top_toks,
            .top_meta = top_meta,
        });
    }

    fn materializeDecodedLogprobs(self: *IoUringHttpServer, acc: []const OwnedLogprobAcc) ![]api.DecodedTokenLogprob {
        const out = try self.allocator.alloc(api.DecodedTokenLogprob, acc.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |e| {
                if (e.top_logprobs.len > 0) self.allocator.free(e.top_logprobs);
            }
            self.allocator.free(out);
        }
        for (acc, 0..) |item, i| {
            const tops: []api.DecodedTopLogprob = if (item.top_meta.len > 0) blk: {
                const tarr = try self.allocator.alloc(api.DecodedTopLogprob, item.top_meta.len);
                for (item.top_meta, item.top_tokens, 0..) |tm, ts, j| {
                    tarr[j] = .{
                        .token_id = tm.token_id,
                        .token = ts,
                        .logprob = tm.logprob,
                        .rank = tm.rank,
                    };
                }
                break :blk tarr;
            } else &.{};
            out[i] = .{
                .token_id = item.token_id,
                .token = item.token,
                .logprob = item.logprob,
                .rank = item.rank,
                .top_logprobs = tops,
            };
            built += 1;
        }
        return out;
    }

    fn freeMaterializedDecodedLogprobs(self: *IoUringHttpServer, items: []const api.DecodedTokenLogprob) void {
        for (items) |e| {
            if (e.top_logprobs.len > 0) self.allocator.free(e.top_logprobs);
        }
        if (items.len > 0) self.allocator.free(items);
    }

    fn appendOpenAiCompletionLogprobsChunkedDelta(
        self: *IoUringHttpServer,
        c: *ConnState,
        delta_text: []const u8,
        finish_reason: ?[]const u8,
    ) !void {
        const start = @min(c.completion_lp_cursor, c.logprobs_acc.items.len);
        const slice = c.logprobs_acc.items[start..];
        if (slice.len == 0) {
            try self.appendOpenAiChunkedDelta(c, delta_text, finish_reason);
            c.completion_text_offset += api.countUtf8CharsLossy(delta_text);
            return;
        }
        const mat = try self.materializeDecodedLogprobs(slice);
        defer self.freeMaterializedDecodedLogprobs(mat);
        const opt_entries = try self.allocator.alloc(?api.DecodedTokenLogprob, mat.len);
        defer self.allocator.free(opt_entries);
        const tok_strs = try self.allocator.alloc([]const u8, mat.len);
        defer self.allocator.free(tok_strs);
        for (mat, 0..) |m, mi| {
            opt_entries[mi] = m;
            tok_strs[mi] = m.token;
        }
        const base_off = c.completion_text_offset;
        try appendHttpChunkWith(
            self.allocator,
            &c.tx_pending,
            .{ c.req_id, c.escaped_model_name, delta_text, opt_entries, tok_strs, base_off, finish_reason },
            struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendOpenAiSseCompletionDeltaWithLogprobsEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5], ctx[6]);
                }
            }.run,
        );
        c.completion_text_offset += api.countUtf8CharsLossy(delta_text);
        c.completion_lp_cursor = c.logprobs_acc.items.len;
    }

    fn runPromptLogprobsFormat(
        self: *IoUringHttpServer,
        model_name: []const u8,
        prompt_ids: []const u32,
        top_k: u16,
        want_prompt_logprobs: bool,
        want_completion_logprobs: bool,
        echo: bool,
        sampling: api.SamplingParams,
        eos_id: ?u32,
        stop_sequences: [][]u8,
        echo_prompt_text: ?[]const u8,
    ) ![]u8 {
        var eff_sampling = sampling;
        if (want_completion_logprobs) eff_sampling.logprobs = true;
        var res = try self.engine.evalPromptLogprobs(self.allocator, prompt_ids, top_k, eff_sampling, eos_id);
        defer res.deinit(self.allocator);

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const decodePos = struct {
            fn f(srv: *IoUringHttpServer, a: std.mem.Allocator, pos_opt: ?backend_mod.PromptLogprobPos) !?api.DecodedTokenLogprob {
                const pos = pos_opt orelse return null;
                const tok_bytes = if (srv.tok) |t|
                    try a.dupe(u8, t.decodedTokenBytes(pos.token_id, false))
                else
                    try std.fmt.allocPrint(a, "{c}", .{@as(u8, @intCast('a' + (pos.token_id % 26)))});
                const tops = try a.alloc(api.DecodedTopLogprob, pos.top.len);
                for (pos.top, 0..) |tp, j| {
                    const tstr = if (srv.tok) |t|
                        try a.dupe(u8, t.decodedTokenBytes(tp.token_id, false))
                    else
                        try std.fmt.allocPrint(a, "{c}", .{@as(u8, @intCast('a' + (tp.token_id % 26)))});
                    tops[j] = .{
                        .token_id = tp.token_id,
                        .token = tstr,
                        .logprob = tp.logprob,
                        .rank = tp.rank,
                    };
                }
                return .{
                    .token_id = pos.token_id,
                    .token = tok_bytes,
                    .logprob = pos.logprob,
                    .rank = pos.rank,
                    .top_logprobs = tops,
                };
            }
        }.f;

        var decoded_prompt_lp: ?[]const ?api.DecodedTokenLogprob = null;
        if (want_prompt_logprobs) {
            const arr = try aa.alloc(?api.DecodedTokenLogprob, res.positions.len);
            for (res.positions, 0..) |po, i| {
                arr[i] = try decodePos(self, aa, po);
            }
            decoded_prompt_lp = arr;
        }

        var text_buf = std.ArrayList(u8).empty;
        if (echo) {
            if (echo_prompt_text) |ep| {
                // Preserve exact supplied prompt text for string prompts (do not decode added special tokens).
                try text_buf.appendSlice(aa, ep);
            } else {
                for (prompt_ids) |tid| {
                    const s = if (self.tok) |t| t.decodedTokenBytes(tid, false) else &[_]u8{@intCast('a' + (tid % 26))};
                    try text_buf.appendSlice(aa, s);
                }
            }
        }
        var kept_comp_n: usize = res.completion_tokens.len;
        var finish_reason: []const u8 = res.finish_reason;
        if (stop_sequences.len > 0 and res.completion_tokens.len > 0) {
            var sm = api.StopMatcher.init(@ptrCast(stop_sequences));
            defer sm.deinit(self.allocator);
            var matched = false;
            for (res.completion_tokens, 0..) |tid, j| {
                const s = if (self.tok) |t| t.decodedTokenBytes(tid, true) else &[_]u8{@intCast('a' + (tid % 26))};
                var sr = try sm.push(self.allocator, s);
                defer sr.deinit(self.allocator);
                if (sr.emit.len > 0) try text_buf.appendSlice(aa, sr.emit);
                kept_comp_n = j + 1;
                if (sr.matched) {
                    finish_reason = "stop";
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                var fl = try sm.flush(self.allocator);
                defer fl.deinit(self.allocator);
                if (fl.emit.len > 0) try text_buf.appendSlice(aa, fl.emit);
                if (fl.matched) finish_reason = "stop";
            }
        } else {
            for (res.completion_tokens) |tid| {
                const s = if (self.tok) |t| t.decodedTokenBytes(tid, true) else &[_]u8{@intCast('a' + (tid % 26))};
                try text_buf.appendSlice(aa, s);
            }
        }

        const comp_toks = res.completion_tokens[0..kept_comp_n];
        var lp_entries_opt: ?[]const ?api.DecodedTokenLogprob = null;
        var lp_tokens_opt: ?[]const []const u8 = null;
        if (want_completion_logprobs) {
            const n_p: usize = if (echo) prompt_ids.len else 0;
            const n_c: usize = comp_toks.len;
            const entries = try aa.alloc(?api.DecodedTokenLogprob, n_p + n_c);
            const toks = try aa.alloc([]const u8, n_p + n_c);
            if (echo) {
                for (prompt_ids, 0..) |tid, i| {
                    toks[i] = if (self.tok) |t|
                        try aa.dupe(u8, t.decodedTokenBytes(tid, false))
                    else
                        try std.fmt.allocPrint(aa, "{c}", .{@as(u8, @intCast('a' + (tid % 26)))});
                    entries[i] = if (i < res.positions.len) try decodePos(self, aa, res.positions[i]) else null;
                }
            }
            for (comp_toks, 0..) |tid, j| {
                toks[n_p + j] = if (self.tok) |t|
                    try aa.dupe(u8, t.decodedTokenBytes(tid, false))
                else
                    try std.fmt.allocPrint(aa, "{c}", .{@as(u8, @intCast('a' + (tid % 26)))});
                entries[n_p + j] = if (j < res.completion_logprobs.len) try decodePos(self, aa, res.completion_logprobs[j]) else null;
            }
            lp_entries_opt = entries;
            lp_tokens_opt = toks;
        }

        const req_id: u64 = @atomicRmw(u64, &self.prompt_lp_req_seq, .Add, 1, .monotonic);
        return try api.formatCompletionJsonWithLogprobs(
            self.allocator,
            req_id,
            model_name,
            text_buf.items,
            prompt_ids.len,
            comp_toks.len,
            0,
            finish_reason,
            lp_entries_opt,
            lp_tokens_opt,
            decoded_prompt_lp,
        );
    }

    fn processSingleDelta(self: *IoUringHttpServer, d: backend_mod.TokenDelta) !void {
        defer {
            if (d.audio) |a| self.allocator.free(a);
            if (d.top_logprobs) |tl| self.allocator.free(tl);
        }
        const ci = self.req_to_conn.get(d.req_id) orelse return;
        var c = &self.conns[ci];
        if (!c.in_use or c.closing or c.req_id != d.req_id) return;
        if (c.first_tok_ns == 0) c.first_tok_ns = prof_mod.nowMonotonicNs();
        if (c.want_logprobs) try self.recordDeltaLogprob(c, d);
        const piece = if (d.emit_text) try self.decodeTokenPiece(c, d.token_id) else try self.allocator.alloc(u8, 0);
        defer self.allocator.free(piece);
        if (d.audio) |pcm| {
            const bytes = std.mem.sliceAsBytes(pcm);
            if (c.stream and c.route == .chat_completions) {
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.escaped_model_name, bytes }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendOpenAiSseAudioEscaped(alloc, out, ctx[0], ctx[1], ctx[2]);
                    }
                }.run);
            } else {
                try c.audio_acc.appendSlice(self.allocator, bytes);
            }
        }

        if (c.native_protocol) {
            if (c.route == .chat_completions and c.stream and c.want_logprobs and d.logprob != null and c.logprobs_acc.items.len > 0) {
                // Emit before processNativeDelta so final tokens emit logprobs prior to finish_reason/[DONE]/chunk terminator.
                const last_lp = c.logprobs_acc.items[c.logprobs_acc.items.len - 1 ..];
                const mat = try self.materializeDecodedLogprobs(last_lp);
                defer self.freeMaterializedDecodedLogprobs(mat);
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.escaped_model_name, mat }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendOpenAiSseDeltaWithLogprobsEscaped(alloc, out, ctx[0], ctx[1], "", ctx[2], null);
                    }
                }.run);
                try self.markDirty(ci);
            }
            try self.processNativeDelta(ci, c, d, piece);
            return;
        }

        if (c.stream) {
            switch (c.route) {
                .completions, .chat_completions => {
                    var stop_hit = false;
                    const emit_comp_lp = (c.route == .completions and c.want_logprobs);
                    if (c.stop_matcher.active()) {
                        var sr = try c.stop_matcher.push(self.allocator, piece);
                        defer sr.deinit(self.allocator);
                        if (sr.emit.len > 0) {
                            if (emit_comp_lp)
                                try self.appendOpenAiCompletionLogprobsChunkedDelta(c, sr.emit, null)
                            else
                                try self.appendOpenAiChunkedDelta(c, sr.emit, null);
                        }
                        if (sr.matched) {
                            stop_hit = true;
                            c.stop_triggered = true;
                        }
                    } else if (piece.len > 0) {
                        if (emit_comp_lp)
                            try self.appendOpenAiCompletionLogprobsChunkedDelta(c, piece, null)
                        else
                            try self.appendOpenAiChunkedDelta(c, piece, null);
                    }
                    if (stop_hit and !d.finished) self.postCancel(d.req_id);
                    if (d.finished or stop_hit) {
                        if (!stop_hit) {
                            if (c.stream_dec) |*sd| {
                                const rem = try sd.flush();
                                defer self.allocator.free(rem);
                                if (c.stop_matcher.active()) {
                                    if (rem.len > 0) {
                                        var sr = try c.stop_matcher.push(self.allocator, rem);
                                        defer sr.deinit(self.allocator);
                                        if (sr.emit.len > 0) {
                                            if (emit_comp_lp)
                                                try self.appendOpenAiCompletionLogprobsChunkedDelta(c, sr.emit, null)
                                            else
                                                try self.appendOpenAiChunkedDelta(c, sr.emit, null);
                                        }
                                        if (sr.matched) c.stop_triggered = true;
                                    }
                                    var fl = try c.stop_matcher.flush(self.allocator);
                                    defer fl.deinit(self.allocator);
                                    if (fl.emit.len > 0) {
                                        if (emit_comp_lp)
                                            try self.appendOpenAiCompletionLogprobsChunkedDelta(c, fl.emit, null)
                                        else
                                            try self.appendOpenAiChunkedDelta(c, fl.emit, null);
                                    }
                                    if (fl.matched) c.stop_triggered = true;
                                } else if (rem.len > 0) {
                                    if (emit_comp_lp)
                                        try self.appendOpenAiCompletionLogprobsChunkedDelta(c, rem, null)
                                    else
                                        try self.appendOpenAiChunkedDelta(c, rem, null);
                                }
                            } else if (c.stop_matcher.active()) {
                                var fl = try c.stop_matcher.flush(self.allocator);
                                defer fl.deinit(self.allocator);
                                if (fl.emit.len > 0) {
                                    if (emit_comp_lp)
                                        try self.appendOpenAiCompletionLogprobsChunkedDelta(c, fl.emit, null)
                                    else
                                        try self.appendOpenAiChunkedDelta(c, fl.emit, null);
                                }
                                if (fl.matched) c.stop_triggered = true;
                            }
                        }
                        const fr: []const u8 = if (c.stop_triggered) "stop" else d.finish_reason;
                        try self.appendOpenAiChunkedDelta(c, "", fr);
                        if (c.include_usage) {
                            try appendHttpChunkWith(
                                self.allocator,
                                &c.tx_pending,
                                .{ c.route == .chat_completions, c.req_id, c.escaped_model_name, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens },
                                struct {
                                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                        try api.appendOpenAiSseUsageEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5]);
                                    }
                                }.run,
                            );
                        }
                        try appendHttpChunk(self.allocator, &c.tx_pending, "data: [DONE]\n\n");
                        try c.tx_pending.appendSlice(self.allocator, "0\r\n\r\n");
                        c.close_after_send = true;
                        self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, fr);
                        self.clearConnReq(c);
                        self.cancelDisconnectPoll(ci);
                    }
                },
                .anthropic_messages => {
                    if (piece.len > 0) {
                        try appendHttpChunkWith(self.allocator, &c.tx_pending, piece, struct {
                            fn run(txt: []const u8, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                try api.appendAnthropicSseDelta(alloc, out, txt);
                            }
                        }.run);
                    }
                    if (d.finished) {
                        const stop_reason: []const u8 = if (std.mem.eql(u8, d.finish_reason, "stop")) "end_turn" else "max_tokens";
                        try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ d.completion_tokens, d.cached_prompt_tokens, stop_reason }, struct {
                            fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                try api.appendAnthropicSseStopWithCache(alloc, out, ctx[0], ctx[1], 0, ctx[2]);
                            }
                        }.run);
                        try c.tx_pending.appendSlice(self.allocator, "0\r\n\r\n");
                        c.close_after_send = true;
                        self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, stop_reason);
                        self.clearConnReq(c);
                        self.cancelDisconnectPoll(ci);
                    }
                },
                else => {},
            }
            if (self.prof) |p| p.onSseEnqueue(d.req_id, c.tx_pending.items.len);
            try self.markDirty(ci);
        } else {
            var stop_hit = false;
            if (c.stop_matcher.active()) {
                var sr = try c.stop_matcher.push(self.allocator, piece);
                defer sr.deinit(self.allocator);
                if (sr.emit.len > 0) try c.stream_text_acc.appendSlice(self.allocator, sr.emit);
                if (sr.matched) {
                    stop_hit = true;
                    c.stop_triggered = true;
                }
                if (stop_hit and !d.finished) self.postCancel(d.req_id);
            } else {
                try c.stream_text_acc.appendSlice(self.allocator, piece);
            }
            if (d.finished or stop_hit) {
                if (!stop_hit) {
                    if (c.stream_dec) |*sd| {
                        const rem = try sd.flush();
                        defer self.allocator.free(rem);
                        if (c.stop_matcher.active()) {
                            if (rem.len > 0) {
                                var sr = try c.stop_matcher.push(self.allocator, rem);
                                defer sr.deinit(self.allocator);
                                if (sr.emit.len > 0) try c.stream_text_acc.appendSlice(self.allocator, sr.emit);
                                if (sr.matched) c.stop_triggered = true;
                            }
                            var fl = try c.stop_matcher.flush(self.allocator);
                            defer fl.deinit(self.allocator);
                            if (fl.emit.len > 0) try c.stream_text_acc.appendSlice(self.allocator, fl.emit);
                            if (fl.matched) c.stop_triggered = true;
                        } else {
                            try c.stream_text_acc.appendSlice(self.allocator, rem);
                        }
                    } else if (c.stop_matcher.active()) {
                        var fl = try c.stop_matcher.flush(self.allocator);
                        defer fl.deinit(self.allocator);
                        if (fl.emit.len > 0) try c.stream_text_acc.appendSlice(self.allocator, fl.emit);
                        if (fl.matched) c.stop_triggered = true;
                    }
                }
                const fr: []const u8 = if (c.stop_triggered) "stop" else d.finish_reason;
                const log_finish: []const u8 = if (c.route == .anthropic_messages)
                    (if (c.stop_triggered) "stop_sequence" else if (std.mem.eql(u8, d.finish_reason, "stop")) "end_turn" else "max_tokens")
                else
                    fr;
                const json_body = switch (c.route) {
                    .completions => blk_c: {
                        if (c.want_logprobs and c.logprobs_acc.items.len > 0) {
                            const mat = try self.materializeDecodedLogprobs(c.logprobs_acc.items);
                            defer self.freeMaterializedDecodedLogprobs(mat);
                            const opt_entries = try self.allocator.alloc(?api.DecodedTokenLogprob, mat.len);
                            defer self.allocator.free(opt_entries);
                            const tok_strs = try self.allocator.alloc([]const u8, mat.len);
                            defer self.allocator.free(tok_strs);
                            for (mat, 0..) |m, mi| {
                                opt_entries[mi] = m;
                                tok_strs[mi] = m.token;
                            }
                            break :blk_c try api.formatCompletionJsonWithLogprobs(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, fr, opt_entries, tok_strs, null);
                        }
                        break :blk_c try api.formatCompletionJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, fr);
                    },
                    .chat_completions => if (c.audio_acc.items.len > 0)
                        try api.formatChatCompletionAudioJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, c.audio_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, fr)
                    else
                        try api.formatChatCompletionJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, fr),
                    .anthropic_messages => try api.formatAnthropicMessageJsonWithCache(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, 0, log_finish),
                    else => return,
                };
                defer self.allocator.free(json_body);
                const http_resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, c.keep_alive);
                defer self.allocator.free(http_resp);
                try c.tx_pending.appendSlice(self.allocator, http_resp);
                c.close_after_send = !c.keep_alive;
                self.logRequestComplete(c, d.prompt_tokens, d.completion_tokens, log_finish);
                self.clearConnReq(c);
                self.cancelDisconnectPoll(ci);
                if (self.prof) |p| p.onSseEnqueue(d.req_id, c.tx_pending.items.len);
                try self.markDirty(ci);
            }
        }
    }

    fn drainEngineEvents(self: *IoUringHttpServer, local_events: *std.ArrayList(EngineEvent)) !void {
        self.io_mu.lock();
        const err_opt = self.worker_err;
        self.worker_err = null;
        std.mem.swap(std.ArrayList(EngineEvent), local_events, &self.outbox);
        self.io_mu.unlock();
        defer local_events.clearRetainingCapacity();

        if (err_opt) |e| return e;
        defer self.flushDirtySends();

        for (local_events.items) |ev| {
            switch (ev) {
                .enqueued => |eq| {
                    if (eq.conn_idx < self.conns.len) {
                        const c = &self.conns[eq.conn_idx];
                        if (c.in_use and !c.closing and c.gen == eq.conn_gen) {
                            self.onRequestEnqueued(eq.conn_idx, eq.req_id, true) catch {
                                self.postCancel(eq.req_id);
                                self.clearConnReq(c);
                                self.beginCloseConn(eq.conn_idx);
                            };
                            continue;
                        }
                    }
                    self.postCancel(eq.req_id);
                },
                .enqueue_err => |ee| {
                    if (ee.conn_idx < self.conns.len) {
                        var c = &self.conns[ee.conn_idx];
                        if (c.in_use and !c.closing and c.gen == ee.conn_gen) {
                            c.enqueue_pending = false;
                            self.cancelDisconnectPoll(ee.conn_idx);
                            self.handleApiError(ee.conn_idx, ee.err);
                        }
                    }
                },
                .decisions_done => |dd| {
                    defer self.allocator.free(dd.json_body);
                    if (dd.conn_idx < self.conns.len) {
                        var c = &self.conns[dd.conn_idx];
                        if (c.in_use and !c.closing and c.gen == dd.conn_gen) {
                            c.enqueue_pending = false;
                            const resp = formatHttpJsonResponse(self.allocator, "200 OK", dd.json_body, dd.keep_alive) catch {
                                self.beginCloseConn(dd.conn_idx);
                                continue;
                            };
                            defer self.allocator.free(resp);
                            c.tx_pending.appendSlice(self.allocator, resp) catch {
                                self.beginCloseConn(dd.conn_idx);
                                continue;
                            };
                            c.close_after_send = !dd.keep_alive;
                            self.markDirty(dd.conn_idx) catch self.beginCloseConn(dd.conn_idx);
                        }
                    }
                },
                .audio_generations_done => |ag| {
                    defer self.allocator.free(ag.resp);
                    if (ag.conn_idx < self.conns.len) {
                        var c = &self.conns[ag.conn_idx];
                        if (c.in_use and !c.closing and c.gen == ag.conn_gen) {
                            c.enqueue_pending = false;
                            if (ag.status_code == 400) self.http_err_400 += 1;
                            if (ag.status_code == 500) self.http_err_500 += 1;
                            c.tx_pending.appendSlice(self.allocator, ag.resp) catch {
                                self.beginCloseConn(ag.conn_idx);
                                continue;
                            };
                            c.close_after_send = ag.close_conn;
                            self.markDirty(ag.conn_idx) catch self.beginCloseConn(ag.conn_idx);
                        }
                    }
                },
                .delta => |d| {
                    try self.processSingleDelta(d);
                },
                .spotlight_done => |sd| {
                    defer self.allocator.free(sd.json_body);
                    if (sd.conn_idx < self.conns.len) {
                        var c = &self.conns[sd.conn_idx];
                        if (c.in_use and !c.closing and c.gen == sd.conn_gen) {
                            c.enqueue_pending = false;
                            self.cancelDisconnectPoll(sd.conn_idx);
                            const req_id = sd.req_id_str[0..sd.req_id_len];
                            const resp = try formatStencilHttpResponse(self.allocator, "200 OK", sd.json_body, sd.keep_alive, req_id, true);
                            defer self.allocator.free(resp);
                            try c.tx_pending.appendSlice(self.allocator, resp);
                            c.close_after_send = !sd.keep_alive;
                            try self.markDirty(sd.conn_idx);
                        }
                    }
                },
                .spotlight_err => |se| {
                    if (se.conn_idx < self.conns.len) {
                        var c = &self.conns[se.conn_idx];
                        if (c.in_use and !c.closing and c.gen == se.conn_gen) {
                            c.enqueue_pending = false;
                            self.cancelDisconnectPoll(se.conn_idx);
                            self.handleSpotlightError(se.conn_idx, se.err, se.req_id_str[0..se.req_id_len]);
                        }
                    }
                },
                .prompt_logprobs_done => |pd| {
                    defer self.allocator.free(pd.json_body);
                    if (pd.conn_idx < self.conns.len) {
                        var c = &self.conns[pd.conn_idx];
                        if (c.in_use and !c.closing and c.gen == pd.conn_gen) {
                            c.enqueue_pending = false;
                            self.cancelDisconnectPoll(pd.conn_idx);
                            const resp = try formatHttpJsonResponse(self.allocator, "200 OK", pd.json_body, pd.keep_alive);
                            defer self.allocator.free(resp);
                            try c.tx_pending.appendSlice(self.allocator, resp);
                            c.close_after_send = !pd.keep_alive;
                            try self.markDirty(pd.conn_idx);
                        }
                    }
                },
                .prompt_logprobs_err => |pe| {
                    if (pe.conn_idx < self.conns.len) {
                        var c = &self.conns[pe.conn_idx];
                        if (c.in_use and !c.closing and c.gen == pe.conn_gen) {
                            c.enqueue_pending = false;
                            self.cancelDisconnectPoll(pe.conn_idx);
                            self.sendErrorResponse(pe.conn_idx, if (pe.err == error.UnsupportedOperation) "501 Not Implemented" else if (pe.err == error.InvalidPromptLength) "400 Bad Request" else "500 Internal Server Error", if (pe.err == error.UnsupportedOperation) "not_implemented_error" else if (pe.err == error.InvalidPromptLength) "invalid_request_error" else "internal_error", @errorName(pe.err));
                        }
                    }
                },
            }
        }
    }

    const EnqueueCmd = @FieldType(EngineCmd, "enqueue");
    const SpotlightCmd = @FieldType(EngineCmd, "spotlight");
    const PromptLogprobsCmd = @FieldType(EngineCmd, "prompt_logprobs");

    fn freePromptLogprobsCmd(self: *IoUringHttpServer, pl: PromptLogprobsCmd) void {
        self.allocator.free(pl.model_name);
        self.allocator.free(pl.prompt_ids);
        for (pl.stop_sequences) |s| self.allocator.free(s);
        if (pl.stop_sequences.len > 0) self.allocator.free(pl.stop_sequences);
        if (pl.echo_prompt_text) |ep| self.allocator.free(ep);
    }

    fn isConnLive(self: *const IoUringHttpServer, conn_idx: usize, conn_gen: u32) bool {
        return conn_idx < self.conn_live_gen.len and self.conn_live_gen[conn_idx].load(.acquire) == conn_gen;
    }

    fn freeEnqueueCmd(self: *IoUringHttpServer, ec: *EnqueueCmd) void {
        self.allocator.free(ec.prompt_ids);
        for (ec.images) |*im| im.deinit();
        if (ec.images.len > 0) self.allocator.free(ec.images);
    }

    fn runEnqueueCmd(
        self: *IoUringHttpServer,
        ec: EnqueueCmd,
        local_events: *std.ArrayList(EngineEvent),
    ) void {
        if (!self.isConnLive(ec.conn_idx, ec.conn_gen)) {
            var ec_mut = ec;
            self.freeEnqueueCmd(&ec_mut);
            return;
        }
        defer self.allocator.free(ec.prompt_ids);
        if (self.engine.enqueue(ec.prompt_ids, ec.images, ec.sampling, ec.eos_id)) |rid| {
            local_events.append(self.allocator, .{ .enqueued = .{
                .conn_idx = ec.conn_idx,
                .conn_gen = ec.conn_gen,
                .req_id = rid,
            } }) catch {};
        } else |err| {
            for (ec.images) |*im| @constCast(im).deinit();
            if (ec.images.len > 0) self.allocator.free(ec.images);
            local_events.append(self.allocator, .{ .enqueue_err = .{
                .conn_idx = ec.conn_idx,
                .conn_gen = ec.conn_gen,
                .err = err,
            } }) catch {};
        }
    }

    fn runSpotlightCmd(
        self: *IoUringHttpServer,
        sp: SpotlightCmd,
        local_events: *std.ArrayList(EngineEvent),
    ) enum { done, busy_retry, fatal } {
        if (!self.isConnLive(sp.conn_idx, sp.conn_gen)) {
            sp.pending.destroy();
            return .done;
        }
        const sp_res_val = self.engine.spotlightScore(self.allocator, .{
            .prefix_tokens = sp.pending.built.prefix_ids,
            .ctx_tok_start = sp.pending.built.ctx_tok_start,
            .ctx_tok_end = sp.pending.built.ctx_tok_end,
            .queries = sp.pending.built.query_slices,
            .heads = sp.pending.req.heads,
            .thinking = sp.pending.req.thinking,
            .per_head = sp.pending.req.per_head,
            .num_lines = sp.pending.built.line_map.num_lines,
            .line_entries = sp.pending.built.line_map.token_entries,
            .line_weights = sp.pending.built.line_map.weights,
        }) catch |err| {
            if (err == error.EngineBusy and self.engine.hasActiveWork()) {
                return .busy_retry;
            }
            defer sp.pending.destroy();
            local_events.append(self.allocator, .{ .spotlight_err = .{
                .conn_idx = sp.conn_idx,
                .conn_gen = sp.conn_gen,
                .err = err,
                .req_id_str = sp.pending.req_id_str,
                .req_id_len = sp.pending.req_id_len,
            } }) catch |append_err| {
                self.io_mu.lock();
                self.worker_err = append_err;
                self.io_mu.unlock();
                self.notifyHttpLoop();
                return .fatal;
            };
            return .done;
        };

        defer sp.pending.destroy();
        var sp_res = sp_res_val;
        defer sp_res.deinit(self.allocator);
        if (spotlight_mod.formatSpotlightResponseJson(
            self.allocator,
            &sp.pending.req,
            &sp.pending.built,
            &sp_res,
        )) |json_body| {
            local_events.append(self.allocator, .{ .spotlight_done = .{
                .conn_idx = sp.conn_idx,
                .conn_gen = sp.conn_gen,
                .json_body = json_body,
                .keep_alive = sp.pending.keep_alive,
                .req_id_str = sp.pending.req_id_str,
                .req_id_len = sp.pending.req_id_len,
            } }) catch |err| {
                self.allocator.free(json_body);
                self.io_mu.lock();
                self.worker_err = err;
                self.io_mu.unlock();
                self.notifyHttpLoop();
                return .fatal;
            };
        } else |err| {
            local_events.append(self.allocator, .{ .spotlight_err = .{
                .conn_idx = sp.conn_idx,
                .conn_gen = sp.conn_gen,
                .err = err,
                .req_id_str = sp.pending.req_id_str,
                .req_id_len = sp.pending.req_id_len,
            } }) catch |append_err| {
                self.io_mu.lock();
                self.worker_err = append_err;
                self.io_mu.unlock();
                self.notifyHttpLoop();
                return .fatal;
            };
        }
        return .done;
    }

    fn runPromptLogprobsCmd(
        self: *IoUringHttpServer,
        pl: PromptLogprobsCmd,
        local_events: *std.ArrayList(EngineEvent),
    ) enum { done, busy_retry, fatal } {
        if (!self.isConnLive(pl.conn_idx, pl.conn_gen)) {
            self.freePromptLogprobsCmd(pl);
            return .done;
        }
        const json_body = self.runPromptLogprobsFormat(
            pl.model_name,
            pl.prompt_ids,
            pl.top_k,
            pl.want_prompt_logprobs,
            pl.want_completion_logprobs,
            pl.echo,
            pl.sampling,
            pl.eos_id,
            pl.stop_sequences,
            pl.echo_prompt_text,
        ) catch |err| {
            if (err == error.EngineBusy and self.engine.hasActiveWork()) {
                return .busy_retry;
            }
            self.freePromptLogprobsCmd(pl);
            local_events.append(self.allocator, .{ .prompt_logprobs_err = .{
                .conn_idx = pl.conn_idx,
                .conn_gen = pl.conn_gen,
                .err = err,
            } }) catch |append_err| {
                self.io_mu.lock();
                self.worker_err = append_err;
                self.io_mu.unlock();
                self.notifyHttpLoop();
                return .fatal;
            };
            return .done;
        };
        self.freePromptLogprobsCmd(pl);
        local_events.append(self.allocator, .{ .prompt_logprobs_done = .{
            .conn_idx = pl.conn_idx,
            .conn_gen = pl.conn_gen,
            .keep_alive = pl.keep_alive,
            .json_body = json_body,
        } }) catch |err| {
            self.allocator.free(json_body);
            self.io_mu.lock();
            self.worker_err = err;
            self.io_mu.unlock();
            self.notifyHttpLoop();
            return .fatal;
        };
        return .done;
    }

    const DeferredSyncPick = enum { spotlight, enqueue };

    fn pickNextDeferredSyncDispatch(
        has_active_work: bool,
        has_deferred_sp: bool,
        has_deferred_eq: bool,
        prefer_deferred_enqueue: bool,
    ) ?DeferredSyncPick {
        if (has_active_work) return null;
        if (!has_deferred_sp and !has_deferred_eq) return null;
        if (!has_deferred_sp) return .enqueue;
        if (!has_deferred_eq) return .spotlight;
        return if (prefer_deferred_enqueue) .enqueue else .spotlight;
    }

    fn engineWorkerFn(self: *IoUringHttpServer, stop_flag: *std.atomic.Value(bool)) void {
        var local_cmds = std.ArrayList(EngineCmd).empty;
        var local_cmds_cursor: usize = 0;
        defer {
            for (local_cmds.items[local_cmds_cursor..]) |*cmd| {
                switch (cmd.*) {
                    .enqueue => |*ec| self.freeEnqueueCmd(ec),
                    .decisions => |dc| self.allocator.free(dc.body),
                    .audio_generations => |ag| self.allocator.free(ag.body),
                    .cancel => {},
                    .spotlight => |sp| sp.pending.destroy(),
                    .prompt_logprobs => |pl| self.freePromptLogprobsCmd(pl),
                }
            }
            local_cmds.deinit(self.allocator);
        }
        var deferred_prompt_lp = std.ArrayList(PromptLogprobsCmd).empty;
        var deferred_pl_head: usize = 0;
        defer {
            for (deferred_prompt_lp.items[deferred_pl_head..]) |pl| {
                self.freePromptLogprobsCmd(pl);
            }
            deferred_prompt_lp.deinit(self.allocator);
        }
        var deferred_spotlights = std.ArrayList(SpotlightCmd).empty;
        var deferred_sp_head: usize = 0;
        defer {
            for (deferred_spotlights.items[deferred_sp_head..]) |sp| sp.pending.destroy();
            deferred_spotlights.deinit(self.allocator);
        }
        var deferred_enqueues = std.ArrayList(EnqueueCmd).empty;
        var deferred_eq_head: usize = 0;
        var prefer_deferred_enqueue = false;
        defer {
            for (deferred_enqueues.items[deferred_eq_head..]) |*ec| self.freeEnqueueCmd(ec);
            deferred_enqueues.deinit(self.allocator);
        }
        var async_spotlights: std.AutoHashMapUnmanaged(u64, SpotlightCmd) = .empty;
        defer {
            var it = async_spotlights.iterator();
            while (it.next()) |entry| {
                _ = self.engine.cancelSpotlight(entry.key_ptr.*);
                entry.value_ptr.pending.destroy();
            }
            async_spotlights.deinit(self.allocator);
        }
        const use_async_spotlight = self.engine.supportsAsyncSpotlight();
        var local_events = std.ArrayList(EngineEvent).empty;
        defer {
            for (local_events.items) |ev| switch (ev) {
                .delta => |d| {
                    if (d.audio) |a| self.allocator.free(a);
                    if (d.top_logprobs) |tl| self.allocator.free(tl);
                },
                .spotlight_done => |sd| self.allocator.free(sd.json_body),
                .decisions_done => |dd| self.allocator.free(dd.json_body),
                .prompt_logprobs_done => |pd| self.allocator.free(pd.json_body),
                else => {},
            };
            local_events.deinit(self.allocator);
        }

        while (!self.worker_stop.load(.acquire) and !stop_flag.load(.acquire)) {
            const ev_seq = self.worker_event.loadSeq();

            self.io_mu.lock();
            std.mem.swap(std.ArrayList(EngineCmd), &local_cmds, &self.inbox);
            self.io_mu.unlock();
            local_cmds_cursor = 0;

            while (local_cmds_cursor < local_cmds.items.len) {
                const cmd = local_cmds.items[local_cmds_cursor];
                local_cmds_cursor += 1;
                switch (cmd) {
                    .cancel => |rid| {
                        _ = self.engine.cancelRequest(rid);
                    },
                    .decisions => |dc| {
                        defer self.allocator.free(dc.body);
                        const tok_ptr: ?*const anyopaque = if (self.tok) |t| @ptrCast(t) else null;
                        if (self.engine.runDecisions(self.allocator, tok_ptr, dc.body)) |json_body| {
                            local_events.append(self.allocator, .{ .decisions_done = .{
                                .conn_idx = dc.conn_idx,
                                .conn_gen = dc.conn_gen,
                                .keep_alive = dc.keep_alive,
                                .json_body = json_body,
                            } }) catch self.allocator.free(json_body);
                        } else |err| {
                            local_events.append(self.allocator, .{ .enqueue_err = .{
                                .conn_idx = dc.conn_idx,
                                .conn_gen = dc.conn_gen,
                                .err = err,
                            } }) catch {};
                        }
                    },
                    .audio_generations => |ag| {
                        defer self.allocator.free(ag.body);
                        const res = buildAudioGenerationsResponse(self.allocator, self.ace_music_pipe, self.served_model_name, ag.body, ag.keep_alive) catch |err| {
                            local_events.append(self.allocator, .{ .enqueue_err = .{
                                .conn_idx = ag.conn_idx,
                                .conn_gen = ag.conn_gen,
                                .err = err,
                            } }) catch {};
                            continue;
                        };
                        local_events.append(self.allocator, .{ .audio_generations_done = .{
                            .conn_idx = ag.conn_idx,
                            .conn_gen = ag.conn_gen,
                            .resp = res.resp,
                            .status_code = res.status_code,
                            .close_conn = res.close_conn,
                        } }) catch self.allocator.free(res.resp);
                    },
                    .enqueue => |ec| {
                        if (deferred_pl_head < deferred_prompt_lp.items.len or deferred_sp_head < deferred_spotlights.items.len or deferred_eq_head < deferred_enqueues.items.len) {
                            var ec_mut = ec;
                            deferred_enqueues.append(self.allocator, ec) catch |err| {
                                self.freeEnqueueCmd(&ec_mut);
                                self.io_mu.lock();
                                self.worker_err = err;
                                self.io_mu.unlock();
                                self.notifyHttpLoop();
                                return;
                            };
                        } else {
                            self.runEnqueueCmd(ec, &local_events);
                        }
                    },
                    .spotlight => |sp| {
                        if (!self.isConnLive(sp.conn_idx, sp.conn_gen)) {
                            sp.pending.destroy();
                            continue;
                        }
                        if (use_async_spotlight) {
                            const jid = self.engine.enqueueSpotlight(.{
                                .prefix_tokens = sp.pending.built.prefix_ids,
                                .ctx_tok_start = sp.pending.built.ctx_tok_start,
                                .ctx_tok_end = sp.pending.built.ctx_tok_end,
                                .queries = sp.pending.built.query_slices,
                                .heads = sp.pending.req.heads,
                                .thinking = sp.pending.req.thinking,
                                .per_head = sp.pending.req.per_head,
                                .num_lines = sp.pending.built.line_map.num_lines,
                                .line_entries = sp.pending.built.line_map.token_entries,
                                .line_weights = sp.pending.built.line_map.weights,
                            }) catch |err| {
                                defer sp.pending.destroy();
                                local_events.append(self.allocator, .{ .spotlight_err = .{
                                    .conn_idx = sp.conn_idx,
                                    .conn_gen = sp.conn_gen,
                                    .err = err,
                                    .req_id_str = sp.pending.req_id_str,
                                    .req_id_len = sp.pending.req_id_len,
                                } }) catch |append_err| {
                                    self.io_mu.lock();
                                    self.worker_err = append_err;
                                    self.io_mu.unlock();
                                    self.notifyHttpLoop();
                                    return;
                                };
                                continue;
                            };
                            async_spotlights.put(self.allocator, jid, sp) catch |err| {
                                _ = self.engine.cancelSpotlight(jid);
                                sp.pending.destroy();
                                self.io_mu.lock();
                                self.worker_err = err;
                                self.io_mu.unlock();
                                self.notifyHttpLoop();
                                return;
                            };
                        } else if (self.engine.hasActiveWork() or deferred_sp_head < deferred_spotlights.items.len or deferred_eq_head < deferred_enqueues.items.len) {
                            deferred_spotlights.append(self.allocator, sp) catch |err| {
                                sp.pending.destroy();
                                self.io_mu.lock();
                                self.worker_err = err;
                                self.io_mu.unlock();
                                self.notifyHttpLoop();
                                return;
                            };
                        } else {
                            switch (self.runSpotlightCmd(sp, &local_events)) {
                                .done => {},
                                .busy_retry => {
                                    deferred_spotlights.append(self.allocator, sp) catch |err| {
                                        sp.pending.destroy();
                                        self.io_mu.lock();
                                        self.worker_err = err;
                                        self.io_mu.unlock();
                                        self.notifyHttpLoop();
                                        return;
                                    };
                                },
                                .fatal => return,
                            }
                        }
                    },
                    .prompt_logprobs => |pl| {
                        if (!self.isConnLive(pl.conn_idx, pl.conn_gen)) {
                            self.freePromptLogprobsCmd(pl);
                            continue;
                        }
                        if (self.engine.hasActiveWork() or deferred_pl_head < deferred_prompt_lp.items.len or deferred_sp_head < deferred_spotlights.items.len or deferred_eq_head < deferred_enqueues.items.len) {
                            deferred_prompt_lp.append(self.allocator, pl) catch |err| {
                                self.freePromptLogprobsCmd(pl);
                                self.io_mu.lock();
                                self.worker_err = err;
                                self.io_mu.unlock();
                                self.notifyHttpLoop();
                                return;
                            };
                        } else {
                            switch (self.runPromptLogprobsCmd(pl, &local_events)) {
                                .done => {},
                                .busy_retry => {
                                    deferred_prompt_lp.append(self.allocator, pl) catch |err| {
                                        self.freePromptLogprobsCmd(pl);
                                        self.io_mu.lock();
                                        self.worker_err = err;
                                        self.io_mu.unlock();
                                        self.notifyHttpLoop();
                                        return;
                                    };
                                },
                                .fatal => return,
                            }
                        }
                    },
                }
            }
            local_cmds.clearRetainingCapacity();
            local_cmds_cursor = 0;

            if (!self.engine.hasActiveWork() and deferred_pl_head < deferred_prompt_lp.items.len) {
                const pl = deferred_prompt_lp.items[deferred_pl_head];
                deferred_pl_head += 1;
                switch (self.runPromptLogprobsCmd(pl, &local_events)) {
                    .done => {
                        if (deferred_pl_head == deferred_prompt_lp.items.len) {
                            deferred_prompt_lp.clearRetainingCapacity();
                            deferred_pl_head = 0;
                        }
                    },
                    .busy_retry => {
                        deferred_pl_head -= 1;
                    },
                    .fatal => return,
                }
            }

            // Alternate deferred Spotlight and deferred .enqueue dispatch when idle so
            // neither sustained Spotlight traffic nor sustained chat traffic can starve the other.
            if (pickNextDeferredSyncDispatch(
                self.engine.hasActiveWork(),
                deferred_sp_head < deferred_spotlights.items.len,
                deferred_eq_head < deferred_enqueues.items.len,
                prefer_deferred_enqueue,
            )) |pick| switch (pick) {
                .spotlight => {
                    const had_eq = deferred_eq_head < deferred_enqueues.items.len;
                    const sp = deferred_spotlights.items[deferred_sp_head];
                    deferred_sp_head += 1;
                    switch (self.runSpotlightCmd(sp, &local_events)) {
                        .done => {
                            if (deferred_sp_head == deferred_spotlights.items.len) {
                                deferred_spotlights.clearRetainingCapacity();
                                deferred_sp_head = 0;
                            }
                            if (had_eq) prefer_deferred_enqueue = true;
                        },
                        .busy_retry => {
                            deferred_sp_head -= 1;
                        },
                        .fatal => return,
                    }
                },
                .enqueue => {
                    const had_sp = deferred_sp_head < deferred_spotlights.items.len;
                    if (had_sp) {
                        const ec = deferred_enqueues.items[deferred_eq_head];
                        deferred_eq_head += 1;
                        self.runEnqueueCmd(ec, &local_events);
                        prefer_deferred_enqueue = false;
                    } else {
                        while (deferred_eq_head < deferred_enqueues.items.len) {
                            const ec = deferred_enqueues.items[deferred_eq_head];
                            deferred_eq_head += 1;
                            self.runEnqueueCmd(ec, &local_events);
                        }
                    }
                    if (deferred_eq_head == deferred_enqueues.items.len) {
                        deferred_enqueues.clearRetainingCapacity();
                        deferred_eq_head = 0;
                    }
                },
            };

            if (use_async_spotlight and async_spotlights.count() > 0) {
                var dead_ids = std.ArrayList(u64).empty;
                defer dead_ids.deinit(self.allocator);
                var it_sp = async_spotlights.iterator();
                while (it_sp.next()) |entry| {
                    if (!self.isConnLive(entry.value_ptr.conn_idx, entry.value_ptr.conn_gen)) {
                        dead_ids.append(self.allocator, entry.key_ptr.*) catch break;
                    }
                }
                for (dead_ids.items) |jid| {
                    if (async_spotlights.fetchRemove(jid)) |kv| {
                        _ = self.engine.cancelSpotlight(jid);
                        kv.value.pending.destroy();
                    }
                }
            }

            if (self.engine.hasActiveWork()) {
                const stepped = self.engine.step() catch |err| {
                    self.io_mu.lock();
                    self.worker_err = err;
                    self.io_mu.unlock();
                    self.notifyHttpLoop();
                    return;
                };
                if (stepped) {
                    if (self.engine.takeDeltas(self.allocator)) |deltas| {
                        defer self.allocator.free(deltas);
                        for (deltas) |d| {
                            local_events.append(self.allocator, .{ .delta = d }) catch {};
                        }
                    } else |err| {
                        self.io_mu.lock();
                        self.worker_err = err;
                        self.io_mu.unlock();
                        self.notifyHttpLoop();
                        return;
                    }
                }
            }

            if (use_async_spotlight and async_spotlights.count() > 0) {
                if (self.engine.takeSpotlightResults(self.allocator)) |comps| {
                    defer self.allocator.free(comps);
                    for (comps) |comp_val| {
                        var comp = comp_val;
                        defer if (comp.result) |*r| r.deinit(self.allocator);
                        const kv = async_spotlights.fetchRemove(comp.job_id) orelse continue;
                        const sp = kv.value;
                        defer sp.pending.destroy();
                        if (!self.isConnLive(sp.conn_idx, sp.conn_gen)) continue;
                        if (comp.err) |cerr| {
                            local_events.append(self.allocator, .{ .spotlight_err = .{
                                .conn_idx = sp.conn_idx,
                                .conn_gen = sp.conn_gen,
                                .err = cerr,
                                .req_id_str = sp.pending.req_id_str,
                                .req_id_len = sp.pending.req_id_len,
                            } }) catch |append_err| {
                                self.io_mu.lock();
                                self.worker_err = append_err;
                                self.io_mu.unlock();
                                self.notifyHttpLoop();
                                return;
                            };
                        } else if (comp.result) |*sp_res| {
                            if (spotlight_mod.formatSpotlightResponseJson(
                                self.allocator,
                                &sp.pending.req,
                                &sp.pending.built,
                                sp_res,
                            )) |json_body| {
                                local_events.append(self.allocator, .{ .spotlight_done = .{
                                    .conn_idx = sp.conn_idx,
                                    .conn_gen = sp.conn_gen,
                                    .json_body = json_body,
                                    .keep_alive = sp.pending.keep_alive,
                                    .req_id_str = sp.pending.req_id_str,
                                    .req_id_len = sp.pending.req_id_len,
                                } }) catch |err| {
                                    self.allocator.free(json_body);
                                    self.io_mu.lock();
                                    self.worker_err = err;
                                    self.io_mu.unlock();
                                    self.notifyHttpLoop();
                                    return;
                                };
                            } else |err| {
                                local_events.append(self.allocator, .{ .spotlight_err = .{
                                    .conn_idx = sp.conn_idx,
                                    .conn_gen = sp.conn_gen,
                                    .err = err,
                                    .req_id_str = sp.pending.req_id_str,
                                    .req_id_len = sp.pending.req_id_len,
                                } }) catch |append_err| {
                                    self.io_mu.lock();
                                    self.worker_err = append_err;
                                    self.io_mu.unlock();
                                    self.notifyHttpLoop();
                                    return;
                                };
                            }
                        }
                    }
                } else |err| {
                    self.io_mu.lock();
                    self.worker_err = err;
                    self.io_mu.unlock();
                    self.notifyHttpLoop();
                    return;
                }
            }

            const snap = self.engine.snapshotMetrics();
            const had_events = local_events.items.len > 0;
            self.io_mu.lock();
            self.metrics_cache = snap;
            if (had_events) {
                self.outbox.appendSlice(self.allocator, local_events.items) catch |err| {
                    for (local_events.items) |ev| switch (ev) {
                        .delta => |d| {
                            if (d.audio) |a| self.allocator.free(a);
                            if (d.top_logprobs) |tl| self.allocator.free(tl);
                        },
                        .spotlight_done => |sd| self.allocator.free(sd.json_body),
                        .decisions_done => |dd| self.allocator.free(dd.json_body),
                        .prompt_logprobs_done => |pd| self.allocator.free(pd.json_body),
                        else => {},
                    };
                    self.worker_err = err;
                    self.io_mu.unlock();
                    self.notifyHttpLoop();
                    return;
                };
            }
            const more_inbox = (self.inbox.items.len > 0);
            self.io_mu.unlock();
            local_events.clearRetainingCapacity();

            if (had_events) {
                self.notifyHttpLoop();
            }

            const has_deferred_sp = (deferred_sp_head < deferred_spotlights.items.len);
            const has_deferred_eq = (deferred_eq_head < deferred_enqueues.items.len);
            const has_deferred_pl = (deferred_pl_head < deferred_prompt_lp.items.len);
            if (!more_inbox and !self.engine.hasActiveWork() and
                !has_deferred_sp and !has_deferred_eq and !has_deferred_pl and async_spotlights.count() == 0 and
                !self.worker_stop.load(.acquire) and !stop_flag.load(.acquire))
            {
                self.worker_event.wait(ev_seq);
            }
        }
    }

    fn acceptNewFd(self: *IoUringHttpServer, cfd: Fd) void {
        if (comptime is_linux) {
            const one: u32 = 1;
            _ = linux.setsockopt(cfd, linux.IPPROTO.TCP, linux.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(u32));
        } else if (comptime is_windows) {
            setFdNonBlockCloexec(cfd);
            const one: i32 = 1;
            _ = ws2.setsockopt(cfd, ws2.IPPROTO_TCP, ws2.TCP_NODELAY, std.mem.asBytes(&one).ptr, @sizeOf(i32));
        } else {
            setFdNonBlockCloexec(cfd);
            const one: c_int = 1;
            _ = std.c.setsockopt(cfd, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&one).ptr, @sizeOf(c_int));
        }

        var slot_opt: ?usize = null;
        for (self.conns, 0..) |c, ci| {
            if (!c.in_use) {
                slot_opt = ci;
                break;
            }
        }
        if (slot_opt) |ci| {
            const rx_mem = self.allocator.alloc(u8, RX_INIT_CAP) catch null;
            if (rx_mem) |buf| {
                const gen = self.next_gen;
                self.next_gen +%= 1;
                if (self.next_gen == 0) self.next_gen = 1;
                self.conns[ci] = .{
                    .in_use = true,
                    .gen = gen,
                    .fd = cfd,
                    .rx_buf = buf,
                };
                self.conn_live_gen[ci].store(gen, .release);
                self.armRecv(ci) catch self.beginCloseConn(ci);
            } else {
                closeSock(cfd);
            }
        } else {
            closeSock(cfd);
        }
    }

    fn processConnRxBytes(self: *IoUringHttpServer, ci: usize, nbytes: usize) void {
        var c = &self.conns[ci];
        c.rx_len += nbytes;

        while (c.in_use and !c.closing and !c.close_after_send and c.req_id == 0 and !c.enqueue_pending and c.rx_len > 0) {
            const pr = parseHttpRequestWithLimits(c.rx_buf[0..c.rx_len], self.max_header_bytes, self.max_body_bytes) catch |err| {
                switch (err) {
                    error.SpotlightPayloadTooLarge => {
                        self.http_err_413 += 1;
                        self.sendSpotlightError(ci, "413 Payload Too Large", "payload_too_large", "spotlight request body exceeds 32 MiB limit", null);
                    },
                    error.PayloadTooLarge => {
                        self.http_err_413 += 1;
                        self.sendErrorResponse(ci, "413 Content Too Large", "payload_too_large", "request body exceeds configured limit");
                    },
                    error.HeadersTooLarge => {
                        self.http_err_400 += 1;
                        self.sendErrorResponse(ci, "400 Bad Request", "invalid_request_error", "HTTP headers exceed configured limit");
                    },
                    error.MalformedHttp => {
                        self.http_err_400 += 1;
                        self.sendErrorResponse(ci, "400 Bad Request", "invalid_request_error", "malformed HTTP request");
                    },
                }
                c.rx_len = 0;
                c.rx_expected_total = 0;
                break;
            };
            if (!pr.complete) {
                c.rx_expected_total = pr.expected_total_bytes;
                break;
            }
            c.rx_expected_total = 0;

            var handle_failed = false;
            self.handleCompleteRequest(ci, pr) catch |err| {
                handle_failed = true;
                self.handleApiError(ci, err);
            };
            if (handle_failed) {
                c.rx_len = 0;
                break;
            }
            if (pr.total_consumed < c.rx_len) {
                const rem = c.rx_len - pr.total_consumed;
                std.mem.copyForwards(u8, c.rx_buf[0..rem], c.rx_buf[pr.total_consumed..c.rx_len]);
                c.rx_len = rem;
            } else {
                c.rx_len = 0;
            }
        }
        if (c.in_use and !c.closing and !c.close_after_send and c.req_id == 0 and !c.enqueue_pending) {
            self.armRecv(ci) catch |err| {
                if (err == error.PayloadTooLarge) {
                    self.http_err_413 += 1;
                    self.sendErrorResponse(ci, "413 Content Too Large", "payload_too_large", "request exceeds receive buffer limit");
                } else {
                    self.beginCloseConn(ci);
                }
            };
        }
    }

    pub fn run(self: *IoUringHttpServer, stop_flag: *std.atomic.Value(bool)) !void {
        try self.armAccept();
        try self.armWake();

        self.io_mu.lock();
        self.metrics_cache = self.engine.snapshotMetrics();
        self.worker_err = null;
        self.io_mu.unlock();
        self.worker_stop.store(false, .release);
        self.worker_active = true;

        const worker_thr = try std.Thread.spawn(.{}, engineWorkerFn, .{ self, stop_flag });
        defer {
            self.worker_stop.store(true, .release);
            self.worker_event.notify();
            worker_thr.join();
            self.worker_active = false;
        }

        var local_events = std.ArrayList(EngineEvent).empty;
        defer {
            for (local_events.items) |ev| switch (ev) {
                .delta => |d| if (d.audio) |a| self.allocator.free(a),
                .audio_generations_done => |ag| self.allocator.free(ag.resp),
                else => {},
            };
            local_events.deinit(self.allocator);
        }

        if (comptime is_linux) {
            var cqes: [64]linux.io_uring_cqe = undefined;
            var idle_ts = linux.kernel_timespec{ .sec = 0, .nsec = 5_000_000 }; // 5 ms wakeup when idle

            while (!stop_flag.load(.acquire)) {
                if (!self.timeout_armed) {
                    _ = self.ring.timeout(SOCK_TAG_TIMEOUT, &idle_ts, 0, 0) catch {};
                    self.timeout_armed = true;
                }
                _ = self.ring.submit() catch |err| switch (err) {
                    error.SignalInterrupt => 0,
                    else => return err,
                };

                const n_cqe = self.ring.copy_cqes(&cqes, 1) catch |err| switch (err) {
                    error.SignalInterrupt => 0,
                    else => return err,
                };

                for (cqes[0..n_cqe]) |cqe| {
                    const tag = cqe.user_data;
                    if (tag == SOCK_TAG_TIMEOUT) {
                        self.timeout_armed = false;
                        continue;
                    } else if (tag == SOCK_TAG_CANCEL_IGNORE) {
                        continue;
                    } else if (tag == SOCK_TAG_WAKE) {
                        self.wake_armed = false;
                        try self.armWake();
                        continue;
                    } else if (tag == SOCK_TAG_ACCEPT) {
                        self.accept_armed = false;
                        if (cqe.res >= 0) {
                            const cfd: Fd = @intCast(cqe.res);
                            self.acceptNewFd(cfd);
                        }
                        try self.armAccept();
                    } else if (tag >= (@as(u64, 1) << 48)) {
                        const op: u8 = @intCast((tag >> 48) & 0xFF);
                        const gen: u32 = @intCast((tag >> 16) & 0xFFFF_FFFF);
                        const ci: usize = @intCast(tag & 0xFFFF);
                        if (ci >= self.conns.len) continue;
                        var c = &self.conns[ci];
                        if (!c.in_use or c.gen != gen) continue;

                        switch (op) {
                            OP_RECV => {
                                c.recv_armed = false;
                                if (c.closing) {
                                    self.tryFinalizeClose(ci);
                                    continue;
                                }
                                if (cqe.res <= 0) {
                                    self.beginCloseConn(ci);
                                    continue;
                                }
                                self.processConnRxBytes(ci, @intCast(cqe.res));
                            },
                            OP_SEND => {
                                c.send_armed = false;
                                if (c.closing) {
                                    self.tryFinalizeClose(ci);
                                    continue;
                                }
                                if (cqe.res <= 0) {
                                    self.beginCloseConn(ci);
                                    continue;
                                }
                                c.tx_off += @intCast(cqe.res);
                                self.armSend(ci) catch self.beginCloseConn(ci);
                            },
                            OP_POLL => {
                                c.poll_armed = false;
                                if (c.closing) {
                                    self.tryFinalizeClose(ci);
                                    continue;
                                }
                                const ecanceled: i32 = -@as(i32, @backingInt(linux.E.CANCELED));
                                if (cqe.res != ecanceled) {
                                    self.beginCloseConn(ci);
                                }
                            },
                            else => {},
                        }
                    }
                }

                try self.drainEngineEvents(&local_events);
            }
        } else if (comptime is_windows) {
            var pfds = try self.allocator.alloc(ws2.WSAPOLLFD, 2 + self.conns.len);
            defer self.allocator.free(pfds);
            var conn_map = try self.allocator.alloc(usize, self.conns.len);
            defer self.allocator.free(conn_map);

            while (!stop_flag.load(.acquire)) {
                pfds[0] = .{ .fd = self.listen_fd, .events = ws2.POLLIN, .revents = 0 };
                pfds[1] = .{ .fd = self.wake_fd, .events = ws2.POLLIN, .revents = 0 };
                var nfds: usize = 2;
                for (self.conns, 0..) |c, ci| {
                    if (!c.in_use or c.closing) continue;
                    var ev: i16 = 0;
                    if (c.recv_armed or c.poll_armed) ev |= ws2.POLLIN;
                    if (c.send_armed) ev |= ws2.POLLOUT;
                    if (ev == 0) continue;
                    conn_map[nfds - 2] = ci;
                    pfds[nfds] = .{ .fd = c.fd, .events = ev, .revents = 0 };
                    nfds += 1;
                }

                const prc = ws2.WSAPoll(pfds.ptr, @intCast(nfds), 5);
                if (prc > 0) {
                    if ((pfds[1].revents & ws2.POLLIN) != 0) {
                        var drain_buf: [64]u8 = undefined;
                        while (ws2.recv(self.wake_fd, &drain_buf, @intCast(drain_buf.len), 0) > 0) {}
                    }
                    if ((pfds[0].revents & ws2.POLLIN) != 0) {
                        while (true) {
                            const arc = ws2.accept(self.listen_fd, null, null);
                            if (arc == ws2.INVALID_SOCKET) break;
                            self.acceptNewFd(arc);
                        }
                    }
                    for (2..nfds) |pi| {
                        const rev = pfds[pi].revents;
                        if (rev == 0) continue;
                        const ci = conn_map[pi - 2];
                        var c = &self.conns[ci];
                        if (!c.in_use or c.closing) continue;

                        if ((rev & ws2.POLLERR) != 0 or ((rev & ws2.POLLHUP) != 0 and (c.poll_armed or (rev & ws2.POLLIN) == 0))) {
                            c.recv_armed = false;
                            c.send_armed = false;
                            c.poll_armed = false;
                            self.beginCloseConn(ci);
                            continue;
                        }
                        if ((rev & ws2.POLLIN) != 0) {
                            if (c.recv_armed) {
                                c.recv_armed = false;
                                const want: i32 = @intCast(@min(c.rx_buf.len - c.rx_len, 0x4000_0000));
                                const rrc = ws2.recv(c.fd, c.rx_buf[c.rx_len..].ptr, want, 0);
                                if (rrc > 0) {
                                    self.processConnRxBytes(ci, @intCast(rrc));
                                } else if (rrc == 0) {
                                    self.beginCloseConn(ci);
                                    continue;
                                } else {
                                    const e = ws2.WSAGetLastError();
                                    if (e != ws2.WSAEWOULDBLOCK and e != ws2.WSAEINTR) {
                                        self.beginCloseConn(ci);
                                        continue;
                                    }
                                    c.recv_armed = true;
                                }
                            } else if (c.poll_armed) {
                                if (c.rx_len < c.rx_buf.len) {
                                    const want: i32 = @intCast(@min(c.rx_buf.len - c.rx_len, 0x4000_0000));
                                    const pr = ws2.recv(c.fd, c.rx_buf[c.rx_len..].ptr, want, 0);
                                    if (pr > 0) {
                                        c.rx_len += @intCast(pr);
                                    } else if (pr == 0) {
                                        c.poll_armed = false;
                                        self.beginCloseConn(ci);
                                        continue;
                                    } else {
                                        const e = ws2.WSAGetLastError();
                                        if (e != ws2.WSAEWOULDBLOCK and e != ws2.WSAEINTR) {
                                            c.poll_armed = false;
                                            self.beginCloseConn(ci);
                                            continue;
                                        }
                                    }
                                } else {
                                    c.poll_armed = false;
                                }
                            }
                        }
                        if (!c.in_use or c.closing) continue;
                        if (c.send_armed and (rev & ws2.POLLOUT) != 0) {
                            c.send_armed = false;
                            const rem = c.tx_sending.items[c.tx_off..];
                            const want: i32 = @intCast(@min(rem.len, 0x4000_0000));
                            const src = ws2.send(c.fd, rem.ptr, want, 0);
                            if (src > 0) {
                                c.tx_off += @intCast(src);
                                self.armSend(ci) catch self.beginCloseConn(ci);
                            } else if (src == ws2.SOCKET_ERROR) {
                                const e = ws2.WSAGetLastError();
                                if (e == ws2.WSAEWOULDBLOCK or e == ws2.WSAEINTR) {
                                    c.send_armed = true;
                                } else {
                                    self.beginCloseConn(ci);
                                }
                            } else {
                                self.beginCloseConn(ci);
                            }
                        }
                    }
                }
                try self.drainEngineEvents(&local_events);
            }
        } else {
            var pfds = try self.allocator.alloc(std.posix.pollfd, 2 + self.conns.len);
            defer self.allocator.free(pfds);
            var conn_map = try self.allocator.alloc(usize, self.conns.len);
            defer self.allocator.free(conn_map);

            while (!stop_flag.load(.acquire)) {
                pfds[0] = .{ .fd = self.listen_fd, .events = std.posix.POLL.IN, .revents = 0 };
                pfds[1] = .{ .fd = self.wake_fd, .events = std.posix.POLL.IN, .revents = 0 };
                var nfds: usize = 2;
                for (self.conns, 0..) |c, ci| {
                    if (!c.in_use or c.closing) continue;
                    var ev: i16 = 0;
                    if (c.recv_armed or c.poll_armed) ev |= std.posix.POLL.IN;
                    if (c.send_armed) ev |= std.posix.POLL.OUT;
                    if (ev == 0) continue;
                    conn_map[nfds - 2] = ci;
                    pfds[nfds] = .{ .fd = c.fd, .events = ev, .revents = 0 };
                    nfds += 1;
                }

                const prc = std.c.poll(pfds.ptr, @intCast(nfds), 5);
                if (prc > 0) {
                    if ((pfds[1].revents & std.posix.POLL.IN) != 0) {
                        var drain_buf: [64]u8 = undefined;
                        while (std.c.read(self.wake_fd, &drain_buf, drain_buf.len) > 0) {}
                    }
                    if ((pfds[0].revents & std.posix.POLL.IN) != 0) {
                        while (true) {
                            const arc = std.c.accept(self.listen_fd, null, null);
                            if (arc < 0) break;
                            self.acceptNewFd(@intCast(arc));
                        }
                    }
                    for (2..nfds) |pi| {
                        const rev = pfds[pi].revents;
                        if (rev == 0) continue;
                        const ci = conn_map[pi - 2];
                        var c = &self.conns[ci];
                        if (!c.in_use or c.closing) continue;

                        if (c.poll_armed and (rev & (std.posix.POLL.HUP | std.posix.POLL.ERR)) != 0) {
                            c.poll_armed = false;
                            self.beginCloseConn(ci);
                            continue;
                        }
                        if ((rev & std.posix.POLL.IN) != 0) {
                            if (c.recv_armed) {
                                c.recv_armed = false;
                                const rrc = std.c.recv(c.fd, c.rx_buf[c.rx_len..].ptr, c.rx_buf.len - c.rx_len, 0);
                                if (rrc > 0) {
                                    self.processConnRxBytes(ci, @intCast(rrc));
                                } else if (rrc == 0) {
                                    self.beginCloseConn(ci);
                                    continue;
                                } else if (std.c.errno(rrc) != .AGAIN and std.c.errno(rrc) != .INTR) {
                                    self.beginCloseConn(ci);
                                    continue;
                                } else {
                                    c.recv_armed = true;
                                }
                            } else if (c.poll_armed) {
                                if (c.rx_len < c.rx_buf.len) {
                                    const pr = std.c.recv(c.fd, c.rx_buf[c.rx_len..].ptr, c.rx_buf.len - c.rx_len, 0);
                                    if (pr > 0) {
                                        c.rx_len += @intCast(pr);
                                    } else if (pr == 0 or (std.c.errno(pr) != .AGAIN and std.c.errno(pr) != .INTR)) {
                                        c.poll_armed = false;
                                        self.beginCloseConn(ci);
                                        continue;
                                    }
                                } else {
                                    // RX buffer is full while request is in flight; disarm POLLIN so poll() won't spin.
                                    // POLLHUP/POLLERR remain reported even with events = 0 when send_armed is false.
                                    c.poll_armed = false;
                                }
                            }
                        }
                        if (!c.in_use or c.closing) continue;
                        if (c.send_armed and (rev & std.posix.POLL.OUT) != 0) {
                            c.send_armed = false;
                            const rem = c.tx_sending.items[c.tx_off..];
                            const src = std.c.send(c.fd, rem.ptr, rem.len, 0);
                            if (src > 0) {
                                c.tx_off += @intCast(src);
                                self.armSend(ci) catch self.beginCloseConn(ci);
                            } else if (src < 0 and (std.c.errno(src) == .AGAIN or std.c.errno(src) == .INTR)) {
                                c.send_armed = true;
                            } else {
                                self.beginCloseConn(ci);
                            }
                        }
                    }
                }
                try self.drainEngineEvents(&local_events);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Live Loopback E2E Server Test Harness (--test-server)
// ---------------------------------------------------------------------------

const ClientTestCtx = struct {
    port: u16,
    stop_flag: *std.atomic.Value(bool),
    has_vcn: bool = false,
    vision_max_images: usize = 16,
    max_body_bytes: usize = MAX_BODY_BYTES,
    served_model_name: []const u8 = "inkling-2-mini",
    default_eos_id: ?u32 = null,
    image_token_id: u32 = DEFAULT_IMAGE_TOKEN_ID,
    err_flag: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    passed_checks: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn connectLoopback(port: u16) !Fd {
    if (comptime is_linux) {
        const s_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
        if (linux.errno(s_rc) != .SUCCESS) return error.SocketFailed;
        const fd: Fd = @intCast(s_rc);
        errdefer closeSock(fd);

        const sa = linux.sockaddr.in{
            .family = linux.AF.INET,
            .port = std.mem.nativeToBig(u16, port),
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (linux.errno(linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;
        return fd;
    } else if (comptime is_windows) {
        try ws2.ensureStartup();
        const fd = ws2.socket(ws2.AF_INET, ws2.SOCK_STREAM, ws2.IPPROTO_TCP);
        if (fd == ws2.INVALID_SOCKET) return error.SocketFailed;
        errdefer closeSock(fd);

        const sa = ws2.sockaddr_in{
            .sin_family = ws2.AF_INET,
            .sin_port = std.mem.nativeToBig(u16, port),
            .sin_addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (ws2.connect(fd, &sa, @sizeOf(ws2.sockaddr_in)) != 0) return error.ConnectFailed;
        return fd;
    } else {
        const s_rc = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, std.posix.IPPROTO.TCP);
        if (s_rc < 0) return error.SocketFailed;
        const fd: Fd = @intCast(s_rc);
        errdefer closeSock(fd);

        const sa = std.posix.sockaddr.in{
            .family = std.posix.AF.INET,
            .port = std.mem.nativeToBig(u16, port),
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (std.c.connect(fd, @ptrCast(&sa), @sizeOf(std.posix.sockaddr.in)) != 0) return error.ConnectFailed;
        return fd;
    }
}

pub fn tcpExchange(allocator: std.mem.Allocator, port: u16, req_bytes: []const u8, expect_substr: []const u8) ![]u8 {
    const fd = try connectLoopback(port);
    defer closeSock(fd);

    try writeAllFd(fd, req_bytes);

    var resp = std.ArrayList(u8).empty;
    errdefer resp.deinit(allocator);
    var tmp: [4096]u8 = undefined;
    var tries: usize = 0;
    while (tries < 4000) : (tries += 1) {
        const rrc = readFdSome(fd, &tmp);
        if (rrc < 0) return error.ReadFailed;
        if (rrc == 0) break;
        const n: usize = @intCast(rrc);
        try resp.appendSlice(allocator, tmp[0..n]);
    }
    if (std.mem.indexOf(u8, resp.items, expect_substr) == null) return error.AssertionFailed;
    return try resp.toOwnedSlice(allocator);
}

fn clientDisconnectMidStream(allocator: std.mem.Allocator, port: u16) !void {
    const fd = try connectLoopback(port);
    const body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Stream cancel check\",\"max_tokens\":64,\"temperature\":0,\"stream\":true}";
    const req = try std.fmt.allocPrint(allocator, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
    defer allocator.free(req);
    try writeAllFd(fd, req);

    var hdr_buf = std.ArrayList(u8).empty;
    defer hdr_buf.deinit(allocator);
    var tmp: [1024]u8 = undefined;
    while (hdr_buf.items.len < 4096) {
        const rrc = readFdSome(fd, &tmp);
        if (rrc <= 0) break;
        const n: usize = @intCast(rrc);
        try hdr_buf.appendSlice(allocator, tmp[0..n]);
        if (std.mem.indexOf(u8, hdr_buf.items, "HTTP/1.1 200 OK") != null) break;
    }
    closeSock(fd);
    if (std.mem.indexOf(u8, hdr_buf.items, "HTTP/1.1 200 OK") == null) return error.AssertionFailed;
}

fn clientTestThreadFn(ctx: *ClientTestCtx) void {
    defer ctx.stop_flag.store(true, .release);
    const alloc = std.heap.page_allocator;

    // 1. GET /health
    const r1 = tcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
        ctx.err_flag.store(1, .release);
        return;
    };
    alloc.free(r1);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 2. GET /v1/models
    const r2 = tcpExchange(alloc, ctx.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", ctx.served_model_name) catch {
        ctx.err_flag.store(2, .release);
        return;
    };
    alloc.free(r2);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 3. POST /v1/completions with >600 KiB body (exercises growable RX buffer past 512 KiB)
    const pad_len: usize = 620 * 1024;
    const c_core = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Hello HIX2\",\"max_tokens\":4,\"temperature\":0,\"stream\":false}";
    const c_body = alloc.alloc(u8, pad_len + c_core.len) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(c_body);
    @memset(c_body[0..pad_len], ' ');
    @memcpy(c_body[pad_len..], c_core);
    const c_req = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ c_body.len, c_body }) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(c_req);
    const r3 = tcpExchange(alloc, ctx.port, c_req, "\"object\":\"text_completion\"") catch {
        ctx.err_flag.store(4, .release);
        return;
    };
    alloc.free(r3);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 4. POST /v1/chat/completions (streaming SSE + multimodal image_url -> Queue 1 ViT)
    const ppm_raw = "P6\n1 1\n255\n\x40\x80\xC0";
    var b64_buf: [64]u8 = undefined;
    const b64 = std.base64.standard.Encoder.encode(&b64_buf, ppm_raw);
    const mm_body = std.fmt.allocPrint(alloc, "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"stream_options\":{{\"include_usage\":true}},\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"See \"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,{s}\"}}}}]}}]}}", .{b64}) catch {
        ctx.err_flag.store(5, .release);
        return;
    };
    defer alloc.free(mm_body);
    const mm_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ mm_body.len, mm_body }) catch {
        ctx.err_flag.store(6, .release);
        return;
    };
    defer alloc.free(mm_req);
    const r4 = tcpExchange(alloc, ctx.port, mm_req, "\"cached_tokens\":") catch {
        ctx.err_flag.store(7, .release);
        return;
    };
    if (std.mem.indexOf(u8, r4, "data: [DONE]") == null) {
        alloc.free(r4);
        ctx.err_flag.store(7, .release);
        return;
    }
    alloc.free(r4);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 5. POST /v1/chat/completions (streaming SSE + video_url 2-frame MJPEG/PPM -> VCN + Queue 1 ViT)
    const vid_body = if (ctx.has_vcn) blk_v: {
        var mjpeg_raw: [vcn.TEST_JPEG_64X64.len * 2]u8 = undefined;
        @memcpy(mjpeg_raw[0..vcn.TEST_JPEG_64X64.len], &vcn.TEST_JPEG_64X64);
        @memcpy(mjpeg_raw[vcn.TEST_JPEG_64X64.len..], &vcn.TEST_JPEG_64X64);
        const enc_len = std.base64.standard.Encoder.calcSize(mjpeg_raw.len);
        const mjpeg_b64 = alloc.alloc(u8, enc_len) catch {
            ctx.err_flag.store(8, .release);
            return;
        };
        defer alloc.free(mjpeg_b64);
        _ = std.base64.standard.Encoder.encode(mjpeg_b64, &mjpeg_raw);
        break :blk_v std.fmt.allocPrint(
            alloc,
            "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"url\":\"data:video/x-motion-jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"Clip\"}}]}}]}}",
            .{mjpeg_b64},
        ) catch {
            ctx.err_flag.store(8, .release);
            return;
        };
    } else std.fmt.allocPrint(
        alloc,
        "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"frames\":[\"data:image/x-portable-pixmap;base64,{s}\",\"data:image/x-portable-pixmap;base64,{s}\"]}}}},{{\"type\":\"text\",\"text\":\"Clip\"}}]}}]}}",
        .{ b64, b64 },
    ) catch {
        ctx.err_flag.store(8, .release);
        return;
    };
    defer alloc.free(vid_body);
    const vid_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ vid_body.len, vid_body }) catch {
        ctx.err_flag.store(9, .release);
        return;
    };
    defer alloc.free(vid_req);
    const r5 = tcpExchange(alloc, ctx.port, vid_req, "data: [DONE]") catch {
        ctx.err_flag.store(10, .release);
        return;
    };
    alloc.free(r5);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 6. POST /v1/messages (Anthropic SSE stream)
    const a_body = "{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"system\":\"Be brief\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    const a_req = std.fmt.allocPrint(alloc, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ a_body.len, a_body }) catch {
        ctx.err_flag.store(11, .release);
        return;
    };
    defer alloc.free(a_req);
    const r6 = tcpExchange(alloc, ctx.port, a_req, "event: message_stop") catch {
        ctx.err_flag.store(12, .release);
        return;
    };
    alloc.free(r6);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 7. Malformed JSON -> HTTP 400
    const bad_json = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\nConnection: close\r\n\r\n{not-json";
    const r7 = tcpExchange(alloc, ctx.port, bad_json, "HTTP/1.1 400 Bad Request") catch {
        ctx.err_flag.store(13, .release);
        return;
    };
    alloc.free(r7);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 8. Oversized Content-Length -> HTTP 413
    const too_big = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{{}}", .{ctx.max_body_bytes + 1024}) catch {
        ctx.err_flag.store(14, .release);
        return;
    };
    defer alloc.free(too_big);
    const r8 = tcpExchange(alloc, ctx.port, too_big, "HTTP/1.1 413 Content Too Large") catch {
        ctx.err_flag.store(14, .release);
        return;
    };
    alloc.free(r8);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 9. Corrupt base64/image -> HTTP 422
    const bad_img_body = "{\"model\":\"inkling-2-mini\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}]}]}";
    const bad_img_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ bad_img_body.len, bad_img_body }) catch {
        ctx.err_flag.store(15, .release);
        return;
    };
    defer alloc.free(bad_img_req);
    const r9 = tcpExchange(alloc, ctx.port, bad_img_req, "HTTP/1.1 422 Unprocessable Entity") catch {
        ctx.err_flag.store(16, .release);
        return;
    };
    alloc.free(r9);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 10. Mid-stream client disconnect cancellation + Prometheus GET /metrics check
    clientDisconnectMidStream(alloc, ctx.port) catch {
        ctx.err_flag.store(17, .release);
        return;
    };
    var cancelled_ok = false;
    var poll_i: usize = 0;
    while (poll_i < 25) : (poll_i += 1) {
        util.common.nanosleepNs(25_000_000);
        const rm = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_requests_cancelled_total") catch continue;
        defer alloc.free(rm);
        const has_cancel = std.mem.indexOf(u8, rm, "hix2_requests_cancelled_total 1") != null;
        const has_400 = std.mem.indexOf(u8, rm, "hix2_http_errors_total{code=\"400\"} 1") != null;
        const has_413 = std.mem.indexOf(u8, rm, "hix2_http_errors_total{code=\"413\"} 1") != null;
        const has_422 = std.mem.indexOf(u8, rm, "hix2_http_errors_total{code=\"422\"} 1") != null;
        const has_vis = std.mem.indexOf(u8, rm, "hix2_vision_calls_total 2") != null;
        const has_vcn_dec = !ctx.has_vcn or std.mem.indexOf(u8, rm, "hix2_vcn_decodes_total 2") != null;
        if (has_cancel and has_400 and has_413 and has_422 and has_vis and has_vcn_dec) {
            cancelled_ok = true;
            break;
        }
    }
    if (!cancelled_ok) {
        ctx.err_flag.store(18, .release);
        return;
    }
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 11. Non-blocking GET /health & GET /metrics while a streaming SSE completion is mid-generation
    {
        const s_fd = connectLoopback(ctx.port) catch {
            ctx.err_flag.store(19, .release);
            return;
        };
        defer closeSock(s_fd);
        const s_body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Async HTTP test\",\"max_tokens\":16,\"temperature\":0,\"stream\":true}";
        const s_req = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ s_body.len, s_body }) catch {
            ctx.err_flag.store(19, .release);
            return;
        };
        defer alloc.free(s_req);
        writeAllFd(s_fd, s_req) catch {
            ctx.err_flag.store(19, .release);
            return;
        };
        var acc = std.ArrayList(u8).empty;
        defer acc.deinit(alloc);
        var tmp_b: [2048]u8 = undefined;
        while (acc.items.len < 8192) {
            const rc = readFdSome(s_fd, &tmp_b);
            if (rc <= 0) break;
            acc.appendSlice(alloc, tmp_b[0..@intCast(rc)]) catch {};
            if (std.mem.indexOf(u8, acc.items, "HTTP/1.1 200 OK") != null) break;
        }
        const rh = tcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
            ctx.err_flag.store(20, .release);
            return;
        };
        alloc.free(rh);
        const rm2 = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_requests_active") catch {
            ctx.err_flag.store(21, .release);
            return;
        };
        alloc.free(rm2);
        while (true) {
            const rc = readFdSome(s_fd, &tmp_b);
            if (rc <= 0) break;
            acc.appendSlice(alloc, tmp_b[0..@intCast(rc)]) catch {};
        }
        if (std.mem.indexOf(u8, acc.items, "data: [DONE]") == null) {
            ctx.err_flag.store(22, .release);
            return;
        }
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 12. Concurrent 2-client overlapping SSE streams
    {
        const fd_c = connectLoopback(ctx.port) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer closeSock(fd_c);
        const fd_d = connectLoopback(ctx.port) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer closeSock(fd_d);

        const ca_body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Concurrent A\",\"max_tokens\":6,\"temperature\":0,\"stream\":true}";
        const cb_body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Concurrent B\",\"max_tokens\":6,\"temperature\":0,\"stream\":true}";
        const req_c = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ ca_body.len, ca_body }) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer alloc.free(req_c);
        const req_d = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ cb_body.len, cb_body }) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer alloc.free(req_d);

        writeAllFd(fd_c, req_c) catch {
            ctx.err_flag.store(24, .release);
            return;
        };
        writeAllFd(fd_d, req_d) catch {
            ctx.err_flag.store(24, .release);
            return;
        };

        var rc_buf = std.ArrayList(u8).empty;
        defer rc_buf.deinit(alloc);
        var rd_buf = std.ArrayList(u8).empty;
        defer rd_buf.deinit(alloc);
        var tmp_s: [2048]u8 = undefined;
        while (true) {
            const n = readFdSome(fd_c, &tmp_s);
            if (n <= 0) break;
            rc_buf.appendSlice(alloc, tmp_s[0..@intCast(n)]) catch {};
        }
        while (true) {
            const n = readFdSome(fd_d, &tmp_s);
            if (n <= 0) break;
            rd_buf.appendSlice(alloc, tmp_s[0..@intCast(n)]) catch {};
        }
        if (std.mem.indexOf(u8, rc_buf.items, "data: [DONE]") == null or std.mem.indexOf(u8, rd_buf.items, "data: [DONE]") == null) {
            ctx.err_flag.store(25, .release);
            return;
        }
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 13. Oversized multimodal count (> vision_max_images) -> HTTP 422 without head-of-line deadlock
    {
        const over_n = ctx.vision_max_images + 1;
        var ob_buf = std.ArrayList(u8).empty;
        defer ob_buf.deinit(alloc);
        ob_buf.appendSlice(alloc, "{\"model\":\"inkling-2-mini\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"frames\":[") catch {
            ctx.err_flag.store(26, .release);
            return;
        };
        for (0..over_n) |fi| {
            if (fi > 0) ob_buf.append(alloc, ',') catch {
                ctx.err_flag.store(26, .release);
                return;
            };
            ob_buf.appendSlice(alloc, "\"data:image/x-portable-pixmap;base64,") catch {
                ctx.err_flag.store(26, .release);
                return;
            };
            ob_buf.appendSlice(alloc, b64) catch {
                ctx.err_flag.store(26, .release);
                return;
            };
            ob_buf.append(alloc, '"') catch {
                ctx.err_flag.store(26, .release);
                return;
            };
        }
        ob_buf.appendSlice(alloc, "]}}]}]}") catch {
            ctx.err_flag.store(26, .release);
            return;
        };
        const over_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ ob_buf.items.len, ob_buf.items }) catch {
            ctx.err_flag.store(26, .release);
            return;
        };
        defer alloc.free(over_req);
        const r13 = tcpExchange(alloc, ctx.port, over_req, "HTTP/1.1 422 Unprocessable Entity") catch {
            ctx.err_flag.store(27, .release);
            return;
        };
        alloc.free(r13);
        const r13_h = tcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
            ctx.err_flag.store(27, .release);
            return;
        };
        alloc.free(r13_h);
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 14. Radix cache isolation for identical-prompt multimodal requests with distinct images
    {
        const rm_pre = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_radix_hits_total") catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(rm_pre);

        var img_a_rgb: [320 * 240 * 3]u8 = undefined;
        var img_b_rgb: [320 * 240 * 3]u8 = undefined;
        @memset(img_a_rgb[0..], 24);
        @memset(img_b_rgb[0..], 220);
        const png_a = mm.encodeStoredRgbPng(alloc, &img_a_rgb, 320, 240) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(png_a);
        const png_b = mm.encodeStoredRgbPng(alloc, &img_b_rgb, 320, 240) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(png_b);

        const pa_b64 = alloc.alloc(u8, std.base64.standard.Encoder.calcSize(png_a.len)) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(pa_b64);
        _ = std.base64.standard.Encoder.encode(pa_b64, png_a);
        const pb_b64 = alloc.alloc(u8, std.base64.standard.Encoder.calcSize(png_b.len)) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(pb_b64);
        _ = std.base64.standard.Encoder.encode(pb_b64, png_b);

        for ([_][]const u8{ pa_b64, pb_b64 }) |b64_img| {
            const body_i = std.fmt.allocPrint(alloc, "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":2,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"Same question about distinct image\"}}]}}]}}", .{b64_img}) catch {
                ctx.err_flag.store(28, .release);
                return;
            };
            defer alloc.free(body_i);
            const req_i = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body_i.len, body_i }) catch {
                ctx.err_flag.store(28, .release);
                return;
            };
            defer alloc.free(req_i);
            const resp_i = tcpExchange(alloc, ctx.port, req_i, "data: [DONE]") catch {
                ctx.err_flag.store(29, .release);
                return;
            };
            alloc.free(resp_i);
        }
        const rm_post = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_radix_hits_total 0") catch {
            ctx.err_flag.store(30, .release);
            return;
        };
        alloc.free(rm_post);
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 15. Back-to-back 4-socket concurrent JPEG + PPM multimodal batch (verifies q1_vis_pending sync + CPU JPEG fallback on --vcn off)
    {
        const j_b64 = alloc.alloc(u8, std.base64.standard.Encoder.calcSize(vcn.TEST_JPEG_64X64.len)) catch {
            ctx.err_flag.store(31, .release);
            return;
        };
        defer alloc.free(j_b64);
        _ = std.base64.standard.Encoder.encode(j_b64, &vcn.TEST_JPEG_64X64);

        const jb = std.fmt.allocPrint(alloc, "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":2,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"Conc jpeg\"}}]}}]}}", .{j_b64}) catch {
            ctx.err_flag.store(31, .release);
            return;
        };
        defer alloc.free(jb);
        const jr = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ jb.len, jb }) catch {
            ctx.err_flag.store(31, .release);
            return;
        };
        defer alloc.free(jr);

        var fds: [4]Fd = undefined;
        var opened: usize = 0;
        defer for (fds[0..opened]) |fd_x| {
            closeSock(fd_x);
        };
        for (0..4) |si| {
            fds[si] = connectLoopback(ctx.port) catch {
                ctx.err_flag.store(31, .release);
                return;
            };
            opened += 1;
            const req_bytes = if ((si & 1) == 0) jr else mm_req;
            writeAllFd(fds[si], req_bytes) catch {
                ctx.err_flag.store(31, .release);
                return;
            };
        }
        var tmp_s: [2048]u8 = undefined;
        for (fds) |fd_s| {
            var rb = std.ArrayList(u8).empty;
            defer rb.deinit(alloc);
            while (true) {
                const n = readFdSome(fd_s, &tmp_s);
                if (n <= 0) break;
                rb.appendSlice(alloc, tmp_s[0..@intCast(n)]) catch {};
            }
            if (std.mem.indexOf(u8, rb.items, "data: [DONE]") == null) {
                ctx.err_flag.store(32, .release);
                return;
            }
        }
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }
}

pub fn runLoopbackChecks(
    allocator: std.mem.Allocator,
    engine_backend: backend_mod.EngineBackend,
    tok: ?*const tok_mod.BpeTokenizer,
    srv_cfg: ServerConfig,
    has_vcn: bool,
    out: anytype,
) !u16 {
    var srv = try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, engine_backend, tok, srv_cfg);
    defer srv.deinit();

    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = ClientTestCtx{
        .port = srv.bound_port,
        .stop_flag = &stop_flag,
        .has_vcn = has_vcn,
        .vision_max_images = if (srv.model_info.vision_max_images > 0) srv.model_info.vision_max_images else 16,
        .max_body_bytes = srv.max_body_bytes,
        .served_model_name = srv_cfg.served_model_name,
    };
    const thr = try std.Thread.spawn(.{}, clientTestThreadFn, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();

    const err_code = ctx.err_flag.load(.acquire);
    const checks = ctx.passed_checks.load(.acquire);
    if (err_code != 0 or checks != 15) {
        try out.print("FAIL io_uring_server loopback: err={d} checks={d}/15\n", .{ err_code, checks });
        return error.VerificationFailed;
    }
    return srv.bound_port;
}

test "HTTP/1.1 parser handles partial, complete, and hardened error Content-Length frames" {
    const partial = try parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nabc");
    try std.testing.expect(!partial.complete);
    try std.testing.expectEqual(@as(usize, 57), partial.expected_total_bytes);

    const full = try parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nhelloextra");
    try std.testing.expect(full.complete);
    try std.testing.expectEqualStrings("POST", full.method);
    try std.testing.expectEqualStrings("/v1/completions", full.target);
    try std.testing.expectEqualStrings("hello", full.body);

    try std.testing.expectError(error.PayloadTooLarge, parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n{}"));
    try std.testing.expectError(error.MalformedHttp, parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: nope\r\n\r\n{}"));

    const huge_hdr: [MAX_HEADER_BYTES + 1]u8 = @splat('A');
    try std.testing.expectError(error.HeadersTooLarge, parseHttpRequest(&huge_hdr));

    try std.testing.expectError(error.HeadersTooLarge, parseHttpRequestWithLimits("GET /health HTTP/1.1\r\nX-Pad: 12345\r\n\r\n", 16, 1024));
    try std.testing.expectError(error.PayloadTooLarge, parseHttpRequestWithLimits("POST /v1/completions HTTP/1.1\r\nContent-Length: 2048\r\n\r\n{}", 4096, 1024));
    const sc = try (ServerConfig{ .max_conns = 64, .max_header_bytes = 8192, .max_body_bytes = 4 * 1024 * 1024 }).validate();
    try std.testing.expectEqual(@as(usize, 8192 + 4 * 1024 * 1024), sc.maxRxBytes());
    try std.testing.expectError(error.InvalidArgs, (ServerConfig{ .max_conns = 0 }).validate());
}

fn initTestServerOrSkip(
    allocator: std.mem.Allocator,
    backend: backend_mod.EngineBackend,
    cfg: ServerConfig,
) !?IoUringHttpServer {
    return IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, cfg) catch |err| {
        const e: anyerror = err;
        if (is_linux and (e == error.PermissionDenied or e == error.SystemOutdated)) return null;
        return err;
    };
}

test "IoUringHttpServer serves GPU telemetry on GET /metrics when sampler is attached" {
    if (comptime @import("builtin").os.tag != .linux) return;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const root_path = try std.fmt.allocPrint(allocator, "/tmp/hix2_http_tel_ut_{d}", .{linux.getpid()});
    defer allocator.free(root_path);
    std.Io.Dir.cwd().deleteTree(io, root_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, root_path) catch {};

    const dev_dir = try std.fmt.allocPrint(allocator, "{s}/renderD128/device", .{root_path});
    defer allocator.free(dev_dir);
    const hw_dir = try std.fmt.allocPrint(allocator, "{s}/hwmon/hwmon7", .{dev_dir});
    defer allocator.free(hw_dir);
    try std.Io.Dir.cwd().createDirPath(io, hw_dir);

    const files = [_]struct { dir: []const u8, name: []const u8, body: []const u8 }{
        .{ .dir = hw_dir, .name = "temp1_label", .body = "edge\n" },
        .{ .dir = hw_dir, .name = "temp1_input", .body = "44000\n" },
        .{ .dir = dev_dir, .name = "mem_info_vram_used", .body = "1073741824\n" },
    };
    for (files) |f| {
        const pz = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ f.dir, f.name }, 0);
        defer allocator.free(pz);
        const rc = linux.open(pz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
        const fd: linux.fd_t = @intCast(rc);
        _ = linux.write(fd, f.body.ptr, f.body.len);
        _ = linux.close(fd);
    }

    const targets = [_]telemetry.GpuTarget{
        .{ .gpu_index = 0, .drm_render_minor = 128 },
    };
    var sampler = try telemetry.GpuTelemetrySampler.initWithSysfsRoot(allocator, &targets, root_path);
    defer sampler.deinit();

    sampler.notifyScrape();
    const direct_snap = sampler.snapshot();
    const direct_body = try api.formatPrometheusMetrics(allocator, .{ .gpu_telemetry = direct_snap });
    defer allocator.free(direct_body);
    try std.testing.expect(std.mem.indexOf(u8, direct_body, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"edge\"} 44.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, direct_body, "hix2_gpu_vram_used_bytes{gpu=\"0\",render=\"renderD128\"} 1073741824") != null);

    const DummyEngine = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return try alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{};
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };
    var dummy = DummyEngine{};
    const backend = backend_mod.EngineBackend.from(DummyEngine, &dummy);

    var srv = (try initTestServerOrSkip(allocator, backend, .{
        .telemetry_sampler = &sampler,
    })) orelse return;
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const resp = tcpExchange(
                std.heap.page_allocator,
                c.port,
                "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"edge\"} 44.000",
            ) catch return;
            defer std.heap.page_allocator.free(resp);
            if (std.mem.indexOf(u8, resp, "hix2_gpu_vram_used_bytes{gpu=\"0\",render=\"renderD128\"} 1073741824") != null) {
                c.ok.store(true, .release);
            }
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
}

test "io_uring http server GET /v1/spotlight 204, Stencil POST, zstd encoding, and 501 fallback" {
    const allocator = std.testing.allocator;
    const MockSpotlightEngine = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml };
        }
        pub fn clearRadixCache(_: *@This()) void {}
        pub fn spotlightScore(_: *@This(), alloc: std.mem.Allocator, req: backend_mod.SpotlightRequest) !backend_mod.SpotlightResult {
            // Brief deterministic delay when probe starts with "~" to verify pipelined HTTP/1.1 serialization.
            if (req.queries.len > 0 and req.queries[0].probe_start < req.queries[0].tokens.len and
                req.queries[0].tokens[req.queries[0].probe_start] == '~')
            {
                util.common.nanosleepNs(20_000_000);
            }
            const n_ctx = req.ctx_tok_end - req.ctx_tok_start;
            const q_scores = try alloc.alloc(backend_mod.SpotlightQueryScores, req.queries.len);
            var q_done: usize = 0;
            errdefer {
                for (q_scores[0..q_done]) |qs| alloc.free(qs.token_scores);
                alloc.free(q_scores);
            }
            for (req.queries, 0..) |q_item, qi| {
                const scores = try alloc.alloc(f32, n_ctx);
                // Look for any byte matching 'X' or 'n' depending on first probe char for test clarity.
                const needle: u8 = if (q_item.probe_start < q_item.tokens.len) @intCast(q_item.tokens[q_item.probe_start] & 0xFF) else 'X';
                for (scores, 0..) |*s, i| {
                    const tok_byte: u8 = @intCast(req.prefix_tokens[req.ctx_tok_start + i] & 0xFF);
                    s.* = if (tok_byte == needle) 0.9 else 0.01;
                }
                q_scores[qi] = .{ .token_scores = scores };
                q_done += 1;
            }
            return .{ .query_scores = q_scores };
        }
    };
    var eng = MockSpotlightEngine{};
    const backend = backend_mod.EngineBackend.from(MockSpotlightEngine, &eng);
    var srv = (try initTestServerOrSkip(allocator, backend, .{
        .served_model_name = "mock-spotlight",
        .chat_template = .chatml,
    })) orelse return;
    defer srv.deinit();

    const ClientCtx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const alloc = std.heap.page_allocator;

            // 1. GET /v1/spotlight -> 204 No Content with Stencil-Cost-Usd: 0 + CORS
            const probe_resp = tcpExchange(alloc, c.port, "GET /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "HTTP/1.1 204 No Content") catch return;
            defer alloc.free(probe_resp);
            if (std.mem.indexOf(u8, probe_resp, "Stencil-Cost-Usd: 0") == null) return;
            if (std.mem.indexOf(u8, probe_resp, "Access-Control-Allow-Origin: *") == null) return;

            // 1b. OPTIONS /v1/spotlight -> 204 No Content with CORS preflight headers
            const opt_resp = tcpExchange(alloc, c.port, "OPTIONS /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "HTTP/1.1 204 No Content") catch return;
            defer alloc.free(opt_resp);
            if (std.mem.indexOf(u8, opt_resp, "Access-Control-Allow-Origin: *") == null) return;
            if (std.mem.indexOf(u8, opt_resp, "content-encoding") == null) return;

            // 1c. /v1/systemone and /alpha/decisions aliases return 501 on non-d1 model (route wired!)
            const sys1_resp = tcpExchange(alloc, c.port, "GET /v1/systemone HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "501 Not Implemented") catch return;
            defer alloc.free(sys1_resp);
            const alpha_resp = tcpExchange(alloc, c.port, "GET /alpha/decisions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "501 Not Implemented") catch return;
            defer alloc.free(alpha_resp);

            // 2. Canonical Stencil POST /v1/spotlight with 2 questions + state + source
            const st_body =
                \\{"model":"whiskers-1.0.0","state":{"task":"t","commands":["rg"],"said":"s","intent":"i"},"source":"f.zig","items":["alpha","X needle","omega"],"questions":{"q1":{"probe":"X"},"q2":{"probe":"alpha"}},"thinking":"low"}
            ;
            const st_req = std.fmt.allocPrint(alloc, "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ st_body.len, st_body }) catch return;
            defer alloc.free(st_req);
            const st_resp = tcpExchange(alloc, c.port, st_req, "\"answers\":{") catch return;
            defer alloc.free(st_resp);
            if (std.mem.indexOf(u8, st_resp, "Stencil-Cost-Usd: 0") == null) return;
            if (std.mem.indexOf(u8, st_resp, "Access-Control-Allow-Origin: *") == null) return;
            if (std.mem.indexOf(u8, st_resp, "X-Request-Id: sp-") == null) return;
            if (std.mem.indexOf(u8, st_resp, "\"q1\":{\"scores\":[") == null) return;
            if (std.mem.indexOf(u8, st_resp, "\"q2\":{\"scores\":[") == null) return;
            if (std.mem.indexOf(u8, st_resp, "\"usage\":{\"input_tokens\":") == null) return;

            // 3. Content-Encoding: zstd Stencil request
            const zstd_payload = [_]u8{
                0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x05, 0x03, 0x00, 0xa2, 0xc6, 0x15, 0x1a, 0x80, 0xc7, 0x19,
                0x03, 0xb3, 0x15, 0x51, 0xac, 0x9b, 0x88, 0x76, 0x64, 0x3c, 0x53, 0x05, 0x4d, 0x64, 0x85, 0xe6,
                0xdf, 0x76, 0x20, 0xc9, 0x40, 0xa6, 0x02, 0xef, 0x86, 0xa5, 0x71, 0xc2, 0xd2, 0x64, 0x29, 0x6a,
                0x9f, 0xf7, 0xc6, 0x73, 0xc0, 0x18, 0x65, 0x87, 0x1b, 0xcb, 0x0e, 0xdf, 0xc5, 0xb4, 0x6d, 0x16,
                0x96, 0x8f, 0x60, 0x95, 0x4d, 0x87, 0x4c, 0x48, 0xe6, 0xfa, 0x7c, 0x20, 0x25, 0x1d, 0x07, 0xf0,
                0x55, 0xd9, 0xf4, 0x73, 0x41, 0x14, 0x84, 0x01, 0x58, 0x26, 0x93, 0x55, 0xd4, 0x8c, 0xa7, 0x44,
                0x98, 0xda, 0x05, 0x01, 0x00, 0x55, 0xcb, 0x54, 0x14, 0x26, 0x05, 0xdb, 0x04,
            };
            const z_req = std.fmt.allocPrint(alloc, "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Encoding: zstd\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ zstd_payload.len, zstd_payload }) catch return;
            defer alloc.free(z_req);
            const z_resp = tcpExchange(alloc, c.port, z_req, "\"q1\":{\"scores\":[") catch return;
            defer alloc.free(z_resp);

            // 4. Keep-alive pipelining: POST /v1/spotlight (delayed 20ms) + GET /health in one write
            // must return the Spotlight 200 OK BEFORE the GET /health 200 OK.
            const pipe_sp_body =
                \\{"model":"whiskers-1.0.0","items":["alpha","~delay target"],"questions":{"q1":{"probe":"~delay"}}}
            ;
            const pipe_req = std.fmt.allocPrint(
                alloc,
                "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                .{ pipe_sp_body.len, pipe_sp_body },
            ) catch return;
            defer alloc.free(pipe_req);
            const pipe_resp = tcpExchange(alloc, c.port, pipe_req, "\"status\":\"ok\"") catch return;
            defer alloc.free(pipe_resp);
            const sp_pos = std.mem.indexOf(u8, pipe_resp, "\"answers\":{") orelse return;
            const health_pos = std.mem.indexOf(u8, pipe_resp, "\"status\":\"ok\"") orelse return;
            if (sp_pos >= health_pos) return;

            // 5. Malformed Stencil JSON -> Stencil 400 error shape
            const bad_req = "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            const bad_resp = tcpExchange(alloc, c.port, bad_req, "{\"error\":\"invalid_request\"") catch return;
            defer alloc.free(bad_resp);

            c.ok.store(true, .release);
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = ClientCtx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, ClientCtx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));

    // Also verify 501 Not Implemented with Stencil error JSON when engine lacks spotlightScore.
    const NoSpotlightEngine = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{};
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };
    var no_eng = NoSpotlightEngine{};
    const no_backend = backend_mod.EngineBackend.from(NoSpotlightEngine, &no_eng);
    var srv2 = (try initTestServerOrSkip(allocator, no_backend, .{})) orelse return;
    defer srv2.deinit();
    const Ctx2 = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const alloc = std.heap.page_allocator;
            const probe_resp = tcpExchange(alloc, c.port, "GET /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "HTTP/1.1 501 Not Implemented") catch return;
            defer alloc.free(probe_resp);
            if (std.mem.indexOf(u8, probe_resp, "{\"error\":\"spotlight_not_supported\"") == null) return;

            const body = "{\"items\":[\"a\"],\"questions\":{\"q0\":{\"probe\":\"x\"}}}";
            const raw = std.fmt.allocPrint(alloc, "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch return;
            defer alloc.free(raw);
            const resp = tcpExchange(alloc, c.port, raw, "{\"error\":\"spotlight_not_supported\"") catch return;
            defer alloc.free(resp);
            c.ok.store(true, .release);
        }
    };
    var stop2 = std.atomic.Value(bool).init(false);
    var ctx2 = Ctx2{ .port = srv2.bound_port, .stop_flag = &stop2 };
    const thr2 = try std.Thread.spawn(.{}, Ctx2.run, .{&ctx2});
    try srv2.run(&stop2);
    thr2.join();
    try std.testing.expect(ctx2.ok.load(.acquire));

    // Verify 501 on GET + POST when engine implements spotlightScore vtable entry
    // but runtime kernels are absent (supportsSpotlight returns false).
    const MissingKernelSpotlightEngine = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{};
        }
        pub fn clearRadixCache(_: *@This()) void {}
        pub fn supportsSpotlight(_: *const @This()) bool {
            return false;
        }
        pub fn spotlightScore(_: *@This(), _: std.mem.Allocator, _: backend_mod.SpotlightRequest) !backend_mod.SpotlightResult {
            return error.SpotlightNotSupported;
        }
    };
    var mk_eng = MissingKernelSpotlightEngine{};
    const mk_backend = backend_mod.EngineBackend.from(MissingKernelSpotlightEngine, &mk_eng);
    var srv3 = (try initTestServerOrSkip(allocator, mk_backend, .{})) orelse return;
    defer srv3.deinit();
    var stop3 = std.atomic.Value(bool).init(false);
    var ctx3 = Ctx2{ .port = srv3.bound_port, .stop_flag = &stop3 };
    const thr3 = try std.Thread.spawn(.{}, Ctx2.run, .{&ctx3});
    try srv3.run(&stop3);
    thr3.join();
    try std.testing.expect(ctx3.ok.load(.acquire));
}

test "io_uring http server defers /v1/spotlight while chat is active without 503 EngineBusy" {
    const allocator = std.testing.allocator;
    const BusyMockEngine = struct {
        next_rid: u64 = 1,
        active_rid: u64 = 0,
        steps_left: std.atomic.Value(u32) = .init(0),
        pending_finish_rid: u64 = 0,
        enqueued_count: std.atomic.Value(u32) = .init(0),
        spotlight_calls: std.atomic.Value(u32) = .init(0),
        spotlight_before_second_chat: std.atomic.Value(bool) = .init(false),

        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_rid;
            self.next_rid += 1;
            self.active_rid = rid;
            self.steps_left.store(6, .release);
            _ = self.enqueued_count.fetchAdd(1, .release);
            return rid;
        }
        pub fn cancelRequest(self: *@This(), rid: u64) bool {
            if (self.active_rid == rid) {
                self.active_rid = 0;
                self.steps_left.store(0, .release);
                return true;
            }
            return false;
        }
        pub fn step(self: *@This()) !bool {
            const rem = self.steps_left.load(.acquire);
            if (rem == 0) return false;
            util.common.nanosleepNs(10_000_000);
            const next = rem - 1;
            self.steps_left.store(next, .release);
            if (next == 0) {
                self.pending_finish_rid = self.active_rid;
                self.active_rid = 0;
                return true;
            }
            return false;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            if (self.pending_finish_rid == 0) return alloc.alloc(backend_mod.TokenDelta, 0);
            const rid = self.pending_finish_rid;
            self.pending_finish_rid = 0;
            const out = try alloc.alloc(backend_mod.TokenDelta, 1);
            out[0] = .{
                .req_id = rid,
                .token_id = 42,
                .finished = true,
                .finish_reason = "stop",
                .prompt_tokens = 1,
                .completion_tokens = 1,
            };
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.steps_left.load(.acquire) > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml };
        }
        pub fn clearRadixCache(_: *@This()) void {}
        pub fn spotlightScore(self: *@This(), alloc: std.mem.Allocator, req: backend_mod.SpotlightRequest) !backend_mod.SpotlightResult {
            if (self.hasActiveWork()) return error.EngineBusy;
            if (self.enqueued_count.load(.acquire) == 1) {
                self.spotlight_before_second_chat.store(true, .release);
            }
            _ = self.spotlight_calls.fetchAdd(1, .release);
            const n_ctx = req.ctx_tok_end - req.ctx_tok_start;
            const q_scores = try alloc.alloc(backend_mod.SpotlightQueryScores, req.queries.len);
            for (req.queries, 0..) |_, qi| {
                const s = try alloc.alloc(f32, n_ctx);
                @memset(s, 0.25);
                q_scores[qi] = .{ .token_scores = s };
            }
            return .{ .query_scores = q_scores };
        }
    };

    var eng = BusyMockEngine{};
    const backend = backend_mod.EngineBackend.from(BusyMockEngine, &eng);
    var srv = (try initTestServerOrSkip(allocator, backend, .{
        .served_model_name = "mock-busy",
        .chat_template = .chatml,
    })) orelse return;
    defer srv.deinit();

    const ReqCtx = struct {
        port: u16,
        req_bytes: []const u8,
        marker: []const u8,
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            const alloc = std.heap.page_allocator;
            const resp = tcpExchange(alloc, c.port, c.req_bytes, c.marker) catch return;
            defer alloc.free(resp);
            if (std.mem.indexOf(u8, resp, "HTTP/1.1 200 OK") == null) return;
            if (std.mem.indexOf(u8, resp, "503") != null) return;
            if (std.mem.indexOf(u8, resp, "engine_busy") != null) return;
            c.ok.store(true, .release);
        }
    };

    const chat_body =
        \\{"model":"mock-busy","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":false}
    ;
    const chat_req = try std.fmt.allocPrint(
        allocator,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ chat_body.len, chat_body },
    );
    defer allocator.free(chat_req);

    const sp_body =
        \\{"model":"mock-busy","items":["alpha","beta needle"],"questions":{"q1":{"probe":"needle"}}}
    ;
    const sp_req = try std.fmt.allocPrint(
        allocator,
        "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ sp_body.len, sp_body },
    );
    defer allocator.free(sp_req);

    const Coordinator = struct {
        port: u16,
        chat_req: []const u8,
        sp_req: []const u8,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            var chat1 = ReqCtx{ .port = c.port, .req_bytes = c.chat_req, .marker = "\"chat.completion\"" };
            var sp1 = ReqCtx{ .port = c.port, .req_bytes = c.sp_req, .marker = "\"answers\":{" };
            var chat2 = ReqCtx{ .port = c.port, .req_bytes = c.chat_req, .marker = "\"chat.completion\"" };

            const t1 = std.Thread.spawn(.{}, ReqCtx.run, .{&chat1}) catch return;
            util.common.nanosleepNs(15_000_000);
            const t2 = std.Thread.spawn(.{}, ReqCtx.run, .{&sp1}) catch {
                t1.join();
                return;
            };
            util.common.nanosleepNs(10_000_000);
            const t3 = std.Thread.spawn(.{}, ReqCtx.run, .{&chat2}) catch {
                t2.join();
                t1.join();
                return;
            };
            t1.join();
            t2.join();
            t3.join();
            c.ok.store(chat1.ok.load(.acquire) and sp1.ok.load(.acquire) and chat2.ok.load(.acquire), .release);
        }
    };

    var stop_flag = std.atomic.Value(bool).init(false);
    var coord = Coordinator{
        .port = srv.bound_port,
        .chat_req = chat_req,
        .sp_req = sp_req,
        .stop_flag = &stop_flag,
    };
    const thr = try std.Thread.spawn(.{}, Coordinator.run, .{&coord});
    try srv.run(&stop_flag);
    thr.join();

    try std.testing.expect(coord.ok.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), eng.spotlight_calls.load(.acquire));
    try std.testing.expect(eng.spotlight_before_second_chat.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), eng.enqueued_count.load(.acquire));
}

test "io_uring http server skips deferred enqueue for disconnected client without ghost generation" {
    const allocator = std.testing.allocator;
    const GhostMockEngine = struct {
        next_rid: u64 = 1,
        active_rid: u64 = 0,
        steps_left: std.atomic.Value(u32) = .init(0),
        pending_finish_rid: u64 = 0,
        enqueued_count: std.atomic.Value(u32) = .init(0),
        spotlight_calls: std.atomic.Value(u32) = .init(0),

        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_rid;
            self.next_rid += 1;
            self.active_rid = rid;
            self.steps_left.store(8, .release);
            _ = self.enqueued_count.fetchAdd(1, .release);
            return rid;
        }
        pub fn cancelRequest(self: *@This(), rid: u64) bool {
            if (self.active_rid == rid) {
                self.active_rid = 0;
                self.steps_left.store(0, .release);
                return true;
            }
            return false;
        }
        pub fn step(self: *@This()) !bool {
            const rem = self.steps_left.load(.acquire);
            if (rem == 0) return false;
            util.common.nanosleepNs(10_000_000);
            const next = rem - 1;
            self.steps_left.store(next, .release);
            if (next == 0) {
                self.pending_finish_rid = self.active_rid;
                self.active_rid = 0;
                return true;
            }
            return false;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            if (self.pending_finish_rid == 0) return alloc.alloc(backend_mod.TokenDelta, 0);
            const rid = self.pending_finish_rid;
            self.pending_finish_rid = 0;
            const out = try alloc.alloc(backend_mod.TokenDelta, 1);
            out[0] = .{
                .req_id = rid,
                .token_id = 42,
                .finished = true,
                .finish_reason = "stop",
                .prompt_tokens = 1,
                .completion_tokens = 1,
            };
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.steps_left.load(.acquire) > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml };
        }
        pub fn clearRadixCache(_: *@This()) void {}
        pub fn spotlightScore(self: *@This(), alloc: std.mem.Allocator, req: backend_mod.SpotlightRequest) !backend_mod.SpotlightResult {
            if (self.hasActiveWork()) return error.EngineBusy;
            // Hold briefly so the deferred chat client's FIN is processed before queue drain.
            util.common.nanosleepNs(40_000_000);
            _ = self.spotlight_calls.fetchAdd(1, .release);
            const n_ctx = req.ctx_tok_end - req.ctx_tok_start;
            const q_scores = try alloc.alloc(backend_mod.SpotlightQueryScores, req.queries.len);
            for (req.queries, 0..) |_, qi| {
                const s = try alloc.alloc(f32, n_ctx);
                @memset(s, 0.25);
                q_scores[qi] = .{ .token_scores = s };
            }
            return .{ .query_scores = q_scores };
        }
    };

    var eng = GhostMockEngine{};
    const backend = backend_mod.EngineBackend.from(GhostMockEngine, &eng);
    var srv = (try initTestServerOrSkip(allocator, backend, .{
        .served_model_name = "mock-ghost",
        .chat_template = .chatml,
    })) orelse return;
    defer srv.deinit();

    const chat_body =
        \\{"model":"mock-ghost","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":false}
    ;
    const chat_req = try std.fmt.allocPrint(
        allocator,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ chat_body.len, chat_body },
    );
    defer allocator.free(chat_req);

    const sp_body =
        \\{"model":"mock-ghost","items":["alpha","beta needle"],"questions":{"q1":{"probe":"needle"}}}
    ;
    const sp_req = try std.fmt.allocPrint(
        allocator,
        "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ sp_body.len, sp_body },
    );
    defer allocator.free(sp_req);

    const ReqCtx = struct {
        port: u16,
        req_bytes: []const u8,
        marker: []const u8,
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            const alloc = std.heap.page_allocator;
            const resp = tcpExchange(alloc, c.port, c.req_bytes, c.marker) catch return;
            defer alloc.free(resp);
            if (std.mem.indexOf(u8, resp, "HTTP/1.1 200 OK") == null) return;
            c.ok.store(true, .release);
        }
    };

    const Coord = struct {
        port: u16,
        chat_req: []const u8,
        sp_req: []const u8,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            var chat1 = ReqCtx{ .port = c.port, .req_bytes = c.chat_req, .marker = "\"chat.completion\"" };
            var sp1 = ReqCtx{ .port = c.port, .req_bytes = c.sp_req, .marker = "\"answers\":{" };
            const t1 = std.Thread.spawn(.{}, ReqCtx.run, .{&chat1}) catch return;
            util.common.nanosleepNs(15_000_000);
            const t2 = std.Thread.spawn(.{}, ReqCtx.run, .{&sp1}) catch {
                t1.join();
                return;
            };
            util.common.nanosleepNs(10_000_000);

            // Send deferred chat2, wait briefly for worker to defer it, then disconnect before drain.
            const fd = connectLoopback(c.port) catch {
                t2.join();
                t1.join();
                return;
            };
            writeAllFd(fd, c.chat_req) catch {
                closeSock(fd);
                t2.join();
                t1.join();
                return;
            };
            util.common.nanosleepNs(10_000_000);
            closeSock(fd);

            t1.join();
            t2.join();
            // Give the worker one brief turn to drain any deferred queue entries before shutdown.
            util.common.nanosleepNs(20_000_000);
            c.ok.store(chat1.ok.load(.acquire) and sp1.ok.load(.acquire), .release);
        }
    };

    var stop_flag = std.atomic.Value(bool).init(false);
    var coord = Coord{
        .port = srv.bound_port,
        .chat_req = chat_req,
        .sp_req = sp_req,
        .stop_flag = &stop_flag,
    };
    const thr = try std.Thread.spawn(.{}, Coord.run, .{&coord});
    try srv.run(&stop_flag);
    thr.join();

    try std.testing.expect(coord.ok.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), eng.spotlight_calls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), eng.enqueued_count.load(.acquire));
}

test "io_uring http server alternates deferred sync Spotlight and chat dispatch" {
    const Pick = IoUringHttpServer.DeferredSyncPick;
    try std.testing.expectEqual(@as(?Pick, null), IoUringHttpServer.pickNextDeferredSyncDispatch(true, true, true, false));
    try std.testing.expectEqual(@as(?Pick, null), IoUringHttpServer.pickNextDeferredSyncDispatch(false, false, false, true));
    try std.testing.expectEqual(@as(?Pick, .spotlight), IoUringHttpServer.pickNextDeferredSyncDispatch(false, true, false, true));
    try std.testing.expectEqual(@as(?Pick, .enqueue), IoUringHttpServer.pickNextDeferredSyncDispatch(false, false, true, false));

    // Under sustained Spotlight arrivals with a deferred chat waiting, Spotlight runs first
    // (prefer_deferred_enqueue=false), then flips so the deferred chat makes progress next.
    var prefer_eq = false;
    var sp_q: usize = 3;
    var eq_q: usize = 1;
    const p1 = IoUringHttpServer.pickNextDeferredSyncDispatch(false, sp_q > 0, eq_q > 0, prefer_eq).?;
    try std.testing.expectEqual(Pick.spotlight, p1);
    sp_q -= 1;
    prefer_eq = true;
    // New Spotlight arrives before the next idle turn; chat must still go next.
    sp_q += 1;
    const p2 = IoUringHttpServer.pickNextDeferredSyncDispatch(false, sp_q > 0, eq_q > 0, prefer_eq).?;
    try std.testing.expectEqual(Pick.enqueue, p2);
    eq_q -= 1;
    prefer_eq = false;
    try std.testing.expectEqual(@as(usize, 0), eq_q);
    try std.testing.expectEqual(@as(?Pick, .spotlight), IoUringHttpServer.pickNextDeferredSyncDispatch(false, sp_q > 0, eq_q > 0, prefer_eq));
}

test "io_uring http server cancels async spotlight when client disconnects" {
    const allocator = std.testing.allocator;
    const CancelMockEngine = struct {
        sp_active: std.atomic.Value(bool) = .init(false),
        enqueued: std.atomic.Value(u32) = .init(0),
        canceled: std.atomic.Value(u32) = .init(0),
        steps_left: u32 = 0,

        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return error.UnsupportedOperation;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn supportsSpotlight(_: *const @This()) bool {
            return true;
        }
        pub fn spotlightScore(_: *@This(), _: std.mem.Allocator, _: backend_mod.SpotlightRequest) !backend_mod.SpotlightResult {
            return error.EngineBusy;
        }
        pub fn enqueueSpotlight(self: *@This(), _: backend_mod.SpotlightRequest) !u64 {
            self.sp_active.store(true, .release);
            self.steps_left = 200;
            _ = self.enqueued.fetchAdd(1, .release);
            return 99;
        }
        pub fn cancelSpotlight(self: *@This(), jid: u64) bool {
            if (jid == 99 and self.sp_active.swap(false, .acq_rel)) {
                self.steps_left = 0;
                _ = self.canceled.fetchAdd(1, .release);
                return true;
            }
            return false;
        }
        pub fn takeSpotlightResults(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.SpotlightCompletion {
            return alloc.alloc(backend_mod.SpotlightCompletion, 0);
        }
        pub fn step(self: *@This()) !bool {
            if (!self.sp_active.load(.acquire) or self.steps_left == 0) return false;
            util.common.nanosleepNs(5_000_000);
            self.steps_left -= 1;
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.sp_active.load(.acquire) and self.steps_left > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml, .max_seq_len = 524_288 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var eng = CancelMockEngine{};
    const backend = backend_mod.EngineBackend.from(CancelMockEngine, &eng);
    var srv = (try initTestServerOrSkip(allocator, backend, .{
        .served_model_name = "mock-sp-cancel",
        .chat_template = .chatml,
    })) orelse return;
    defer srv.deinit();

    const sp_body =
        \\{"model":"mock-sp-cancel","items":["alpha","beta needle"],"questions":{"q1":{"probe":"needle"}}}
    ;
    const sp_req = try std.fmt.allocPrint(
        allocator,
        "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ sp_body.len, sp_body },
    );
    defer allocator.free(sp_req);

    const Coord = struct {
        port: u16,
        req_bytes: []const u8,
        eng: *CancelMockEngine,
        stop_flag: *std.atomic.Value(bool),
        canceled_before_stop: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const fd = connectLoopback(c.port) catch return;
            writeAllFd(fd, c.req_bytes) catch {
                closeSock(fd);
                return;
            };
            // Wait until the worker has queued the async Spotlight job.
            var waited: usize = 0;
            while (c.eng.enqueued.load(.acquire) == 0 and waited < 100) : (waited += 1) {
                util.common.nanosleepNs(5_000_000);
            }
            closeSock(fd);

            // Assert disconnect polling triggers cancelSpotlight before server shutdown.
            waited = 0;
            while (c.eng.canceled.load(.acquire) == 0 and waited < 200) : (waited += 1) {
                util.common.nanosleepNs(5_000_000);
            }
            c.canceled_before_stop.store(c.eng.canceled.load(.acquire) == 1, .release);
        }
    };

    var stop_flag = std.atomic.Value(bool).init(false);
    var coord = Coord{
        .port = srv.bound_port,
        .req_bytes = sp_req,
        .eng = &eng,
        .stop_flag = &stop_flag,
    };
    const thr = try std.Thread.spawn(.{}, Coord.run, .{&coord});
    try srv.run(&stop_flag);
    thr.join();

    try std.testing.expectEqual(@as(u32, 1), eng.enqueued.load(.acquire));
    try std.testing.expect(coord.canceled_before_stop.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), eng.canceled.load(.acquire));
}

test "io_uring http server interleaves async continuous-batching Spotlight + Chat without 503" {
    const allocator = std.testing.allocator;
    const AsyncMockEngine = struct {
        alloc: std.mem.Allocator,
        chat_rid: u64 = 0,
        chat_steps_left: u32 = 0,
        sp_job_id: u64 = 0,
        sp_steps_left: u32 = 0,
        sp_n_ctx: usize = 0,
        sp_n_q: usize = 0,
        pending_deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
        pending_sp: std.ArrayList(backend_mod.SpotlightCompletion) = .empty,
        interleaved_steps: std.atomic.Value(u32) = .init(0),
        sync_spotlight_calls: std.atomic.Value(u32) = .init(0),
        cancels: std.atomic.Value(u32) = .init(0),

        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            self.chat_rid = 1;
            self.chat_steps_left = 4;
            return 1;
        }
        pub fn cancelRequest(self: *@This(), rid: u64) bool {
            if (self.chat_rid == rid) {
                self.chat_rid = 0;
                self.chat_steps_left = 0;
                return true;
            }
            return false;
        }
        pub fn supportsSpotlight(_: *const @This()) bool {
            return true;
        }
        pub fn spotlightScore(self: *@This(), _: std.mem.Allocator, _: backend_mod.SpotlightRequest) !backend_mod.SpotlightResult {
            _ = self.sync_spotlight_calls.fetchAdd(1, .release);
            return error.EngineBusy;
        }
        pub fn enqueueSpotlight(self: *@This(), req: backend_mod.SpotlightRequest) !u64 {
            self.sp_job_id = 77;
            self.sp_steps_left = 2;
            self.sp_n_ctx = req.ctx_tok_end - req.ctx_tok_start;
            self.sp_n_q = req.queries.len;
            return 77;
        }
        pub fn cancelSpotlight(self: *@This(), jid: u64) bool {
            if (self.sp_job_id == jid) {
                self.sp_job_id = 0;
                self.sp_steps_left = 0;
                _ = self.cancels.fetchAdd(1, .release);
                return true;
            }
            return false;
        }
        pub fn takeSpotlightResults(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.SpotlightCompletion {
            const out = try alloc.alloc(backend_mod.SpotlightCompletion, self.pending_sp.items.len);
            @memcpy(out, self.pending_sp.items);
            self.pending_sp.clearRetainingCapacity();
            return out;
        }
        pub fn step(self: *@This()) !bool {
            if (self.chat_steps_left == 0 and self.sp_steps_left == 0) return false;
            if (self.chat_steps_left > 0 and self.sp_steps_left > 0) {
                _ = self.interleaved_steps.fetchAdd(1, .release);
            }
            util.common.nanosleepNs(8_000_000);
            if (self.chat_steps_left > 0) {
                self.chat_steps_left -= 1;
                if (self.chat_steps_left == 0) {
                    try self.pending_deltas.append(self.alloc, .{
                        .req_id = self.chat_rid,
                        .token_id = 10,
                        .finished = true,
                        .finish_reason = "stop",
                        .prompt_tokens = 1,
                        .completion_tokens = 1,
                    });
                    self.chat_rid = 0;
                }
            }
            if (self.sp_steps_left > 0) {
                self.sp_steps_left -= 1;
                if (self.sp_steps_left == 0) {
                    const qs = try self.alloc.alloc(backend_mod.SpotlightQueryScores, self.sp_n_q);
                    for (qs) |*q| {
                        const s = try self.alloc.alloc(f32, self.sp_n_ctx);
                        @memset(s, 0.5);
                        q.* = .{ .token_scores = s };
                    }
                    try self.pending_sp.append(self.alloc, .{
                        .job_id = self.sp_job_id,
                        .result = .{ .query_scores = qs },
                    });
                    self.sp_job_id = 0;
                }
            }
            return true;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.alloc(backend_mod.TokenDelta, self.pending_deltas.items.len);
            @memcpy(out, self.pending_deltas.items);
            self.pending_deltas.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.chat_steps_left > 0 or self.sp_steps_left > 0 or
                self.pending_deltas.items.len > 0 or self.pending_sp.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml, .max_seq_len = 524_288 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var eng = AsyncMockEngine{ .alloc = allocator };
    defer eng.pending_deltas.deinit(allocator);
    defer {
        for (eng.pending_sp.items) |*c| {
            if (c.result) |*r| r.deinit(allocator);
        }
        eng.pending_sp.deinit(allocator);
    }
    const backend = backend_mod.EngineBackend.from(AsyncMockEngine, &eng);
    var srv = (try initTestServerOrSkip(allocator, backend, .{
        .served_model_name = "mock-async",
        .chat_template = .chatml,
    })) orelse return;
    defer srv.deinit();

    const ReqCtx = struct {
        port: u16,
        req_bytes: []const u8,
        marker: []const u8,
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            const alloc = std.heap.page_allocator;
            const resp = tcpExchange(alloc, c.port, c.req_bytes, c.marker) catch return;
            defer alloc.free(resp);
            if (std.mem.indexOf(u8, resp, "HTTP/1.1 200 OK") == null) return;
            if (std.mem.indexOf(u8, resp, "503") != null) return;
            c.ok.store(true, .release);
        }
    };

    const chat_body =
        \\{"model":"mock-async","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":false}
    ;
    const chat_req = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ chat_body.len, chat_body });
    defer allocator.free(chat_req);
    const sp_body =
        \\{"model":"mock-async","items":["alpha","beta needle"],"questions":{"q1":{"probe":"needle"}}}
    ;
    const sp_req = try std.fmt.allocPrint(allocator, "POST /v1/spotlight HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ sp_body.len, sp_body });
    defer allocator.free(sp_req);

    const Coord = struct {
        port: u16,
        chat_req: []const u8,
        sp_req: []const u8,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            var r_chat = ReqCtx{ .port = c.port, .req_bytes = c.chat_req, .marker = "\"chat.completion\"" };
            var r_sp = ReqCtx{ .port = c.port, .req_bytes = c.sp_req, .marker = "\"answers\":{" };
            const t1 = std.Thread.spawn(.{}, ReqCtx.run, .{&r_chat}) catch return;
            util.common.nanosleepNs(5_000_000);
            const t2 = std.Thread.spawn(.{}, ReqCtx.run, .{&r_sp}) catch {
                t1.join();
                return;
            };
            t1.join();
            t2.join();
            c.ok.store(r_chat.ok.load(.acquire) and r_sp.ok.load(.acquire), .release);
        }
    };

    var stop_flag = std.atomic.Value(bool).init(false);
    var coord = Coord{ .port = srv.bound_port, .chat_req = chat_req, .sp_req = sp_req, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Coord.run, .{&coord});
    try srv.run(&stop_flag);
    thr.join();

    try std.testing.expect(coord.ok.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), eng.sync_spotlight_calls.load(.acquire));
    try std.testing.expect(eng.interleaved_steps.load(.acquire) >= 1);
}

test "IoUringHttpServer serves GET/POST /v1/decisions and /decisions/v1/systemone" {
    const allocator = std.testing.allocator;

    const NonD1Dummy = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return try alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .is_d1 = false };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    const D1Dummy = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return try alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .is_d1 = true, .supports_vision = true, .audio_token_count = @import("../model/lfm3/audio.zig").tokenCount };
        }
        pub fn clearRadixCache(_: *@This()) void {}
        pub fn runDecisions(_: *@This(), alloc: std.mem.Allocator, _: ?*const anyopaque, body: []const u8) ![]u8 {
            if (std.mem.indexOf(u8, body, "\"bad_req\"") != null) return error.InvalidJsonBody;
            return try alloc.dupe(u8, "{\"answers\":{\"ok\":{\"type\":\"noul\",\"noul\":0.9}},\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}\n");
        }
    };

    // 1. Non-D1 server returns 501 for both /v1/decisions and /decisions/v1/systemone
    {
        var dummy = NonD1Dummy{};
        const backend = backend_mod.EngineBackend.from(NonD1Dummy, &dummy);
        var srv = if (comptime is_linux)
            (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{}) catch |err| switch (err) {
                error.PermissionDenied, error.SystemOutdated => return,
                else => return err,
            })
        else
            try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{});
        defer srv.deinit();

        const Ctx = struct {
            port: u16,
            stop_flag: *std.atomic.Value(bool),
            ok: std.atomic.Value(bool) = .init(false),
            fn run(c: *@This()) void {
                defer c.stop_flag.store(true, .release);
                const r1 = tcpExchange(std.heap.page_allocator, c.port, "GET /v1/decisions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "501 Not Implemented") catch return;
                defer std.heap.page_allocator.free(r1);
                const r2 = tcpExchange(std.heap.page_allocator, c.port, "GET /decisions/v1/systemone HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "501 Not Implemented") catch return;
                defer std.heap.page_allocator.free(r2);
                const r3 = tcpExchange(std.heap.page_allocator, c.port, "POST /decisions/v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}", "501 Not Implemented") catch return;
                defer std.heap.page_allocator.free(r3);
                c.ok.store(true, .release);
            }
        };
        var stop_flag = std.atomic.Value(bool).init(false);
        var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
        const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        try srv.run(&stop_flag);
        thr.join();
        try std.testing.expect(ctx.ok.load(.acquire));
    }

    // 2. D1-capable server returns 204 on GET probes, 200 on POST routes, and 400 on InvalidJsonBody
    {
        var dummy = D1Dummy{};
        const backend = backend_mod.EngineBackend.from(D1Dummy, &dummy);
        var srv = if (comptime is_linux)
            (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{}) catch |err| switch (err) {
                error.PermissionDenied, error.SystemOutdated => return,
                else => return err,
            })
        else
            try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{});
        defer srv.deinit();

        const Ctx = struct {
            port: u16,
            stop_flag: *std.atomic.Value(bool),
            ok: std.atomic.Value(bool) = .init(false),
            fn run(c: *@This()) void {
                defer c.stop_flag.store(true, .release);
                const p1 = tcpExchange(std.heap.page_allocator, c.port, "GET /v1/decisions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "204 No Content") catch return;
                defer std.heap.page_allocator.free(p1);
                if (std.mem.indexOf(u8, p1, "Access-Control-Allow-Origin: *") == null) return;
                const p2 = tcpExchange(std.heap.page_allocator, c.port, "GET /decisions/v1/systemone HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "204 No Content") catch return;
                defer std.heap.page_allocator.free(p2);
                if (std.mem.indexOf(u8, p2, "Access-Control-Allow-Origin: *") == null) return;
                const p3 = tcpExchange(std.heap.page_allocator, c.port, "GET /v1/systemone HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "204 No Content") catch return;
                defer std.heap.page_allocator.free(p3);
                if (std.mem.indexOf(u8, p3, "Access-Control-Allow-Origin: *") == null) return;
                const p4 = tcpExchange(std.heap.page_allocator, c.port, "GET /alpha/decisions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "204 No Content") catch return;
                defer std.heap.page_allocator.free(p4);
                if (std.mem.indexOf(u8, p4, "Access-Control-Allow-Origin: *") == null) return;
                const d1 = tcpExchange(std.heap.page_allocator, c.port, "POST /v1/decisions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}", "\"output_tokens\":0") catch return;
                defer std.heap.page_allocator.free(d1);
                const d2 = tcpExchange(std.heap.page_allocator, c.port, "POST /decisions/v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}", "\"noul\":0.9") catch return;
                defer std.heap.page_allocator.free(d2);
                const e1 = tcpExchange(std.heap.page_allocator, c.port, "POST /v1/decisions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"bad_req\":1}", "400 Bad Request") catch return;
                defer std.heap.page_allocator.free(e1);
                c.ok.store(true, .release);
            }
        };
        var stop_flag = std.atomic.Value(bool).init(false);
        var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
        var thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        try srv.run(&stop_flag);
        thr.join();
        try std.testing.expect(ctx.ok.load(.acquire));
    }
}

test "IoUringHttpServer serves Mistral5 reasoning, tool calls, and strips THINK on /v1/messages" {
    const allocator = std.testing.allocator;
    const tok_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<unk>", "special": true},
        \\    {"id": 1, "content": "<s>", "special": true},
        \\    {"id": 2, "content": "</s>", "special": true},
        \\    {"id": 3, "content": "[THINK]", "special": true},
        \\    {"id": 4, "content": "[/THINK]", "special": true},
        \\    {"id": 5, "content": "[TOOL_CALLS]", "special": true},
        \\    {"id": 6, "content": "[ARGS]", "special": true},
        \\    {"id": 12, "content": "[CALL_ID]", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "<unk>": 0, "<s>": 1, "</s>": 2, "[THINK]": 3, "[/THINK]": 4, "[TOOL_CALLS]": 5, "[ARGS]": 6,
        \\      "plan": 7, "Check": 8, "get_weather": 9, "{\"city\":\"Paris\"}": 10, "Final": 11,
        \\      "[CALL_ID]": 12, "call_7": 13
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try tok_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();

    const MockMistralEngine = struct {
        next_rid: u64 = 1,
        queue: std.ArrayList(backend_mod.TokenDelta) = .empty,

        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            self.queue.deinit(alloc);
        }

        pub fn enqueue(self: *@This(), prompt_ids: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_rid;
            self.next_rid += 1;
            const seq: []const u32 = switch (rid) {
                // Request 1 & 2 (/v1/chat/completions): [THINK]plan[/THINK]Check[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}
                1, 2 => &.{ 3, 7, 4, 8, 5, 9, 6, 10 },
                // Request 3 & 4 (/v1/messages): [THINK]plan[/THINK]Final
                3, 4 => &.{ 3, 7, 4, 11 },
                // Request 5 & 6 (/v1/chat/completions with special [CALL_ID]): [THINK]plan[/THINK]Check[TOOL_CALLS]get_weather[CALL_ID]call_7[ARGS]{"city":"Paris"}
                else => &.{ 3, 7, 4, 8, 5, 9, 12, 13, 6, 10 },
            };
            const pt = prompt_ids.len;
            for (seq, 0..) |tid, i| {
                const fin = (i + 1 == seq.len);
                try self.queue.append(std.heap.page_allocator, .{
                    .req_id = rid,
                    .token_id = tid,
                    .finished = fin,
                    .finish_reason = if (fin) "stop" else "",
                    .prompt_tokens = pt,
                    .completion_tokens = i + 1,
                    .emit_text = true,
                });
            }
            return rid;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(self: *@This()) !bool {
            return self.queue.items.len > 0;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.dupe(backend_mod.TokenDelta, self.queue.items);
            self.queue.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.queue.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .arch = .mistral5, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var mock = MockMistralEngine{};
    defer mock.deinit(std.heap.page_allocator);
    const backend = backend_mod.EngineBackend.from(MockMistralEngine, &mock);

    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "mistral5",
            .chat_template = .mistral5,
        }) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "mistral5",
            .chat_template = .mistral5,
        });
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const pa = std.heap.page_allocator;

            // 1. /v1/chat/completions non-streaming: reasoning_content + content + tool_calls
            const chat_body = "{\"model\":\"mistral5\",\"stream\":false,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]}";
            const req1 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ chat_body.len, chat_body }) catch return;
            defer pa.free(req1);
            const r1 = tcpExchange(pa, c.port, req1, "\"tool_calls\"") catch return;
            defer pa.free(r1);
            if (std.mem.indexOf(u8, r1, "\"reasoning_content\":\"plan\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"content\":\"Check\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"name\":\"get_weather\"") == null) return;
            if (std.mem.indexOf(u8, r1, "[THINK]") != null) return;

            // 2. /v1/chat/completions streaming: reasoning_content delta + tool_calls chunk + DONE
            const chat_sse_body = "{\"model\":\"mistral5\",\"stream\":true,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]}";
            const req2 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ chat_sse_body.len, chat_sse_body }) catch return;
            defer pa.free(req2);
            const r2 = tcpExchange(pa, c.port, req2, "data: [DONE]") catch return;
            defer pa.free(r2);
            if (std.mem.indexOf(u8, r2, "\"reasoning_content\":\"plan\"") == null) return;
            if (std.mem.indexOf(u8, r2, "\"content\":\"Check\"") == null) return;
            if (std.mem.indexOf(u8, r2, "\"name\":\"get_weather\"") == null) return;
            if (std.mem.indexOf(u8, r2, "[THINK]") != null) return;

            // 3. /v1/messages non-streaming: strips [THINK]...[/THINK] completely
            const msg_body = "{\"model\":\"mistral5\",\"stream\":false,\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            const req3 = std.fmt.allocPrint(pa, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ msg_body.len, msg_body }) catch return;
            defer pa.free(req3);
            const r3 = tcpExchange(pa, c.port, req3, "\"text\":\"Final\"") catch return;
            defer pa.free(r3);
            if (std.mem.indexOf(u8, r3, "[THINK]") != null or std.mem.indexOf(u8, r3, "[/THINK]") != null) return;
            if (std.mem.indexOf(u8, r3, "plan") != null) return;

            // 4. /v1/messages streaming: strips [THINK]...[/THINK] completely
            const msg_sse_body = "{\"model\":\"mistral5\",\"stream\":true,\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            const req4 = std.fmt.allocPrint(pa, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ msg_sse_body.len, msg_sse_body }) catch return;
            defer pa.free(req4);
            const r4 = tcpExchange(pa, c.port, req4, "event: message_stop") catch return;
            defer pa.free(r4);
            if (std.mem.indexOf(u8, r4, "\"text\":\"Final\"") == null) return;
            if (std.mem.indexOf(u8, r4, "[THINK]") != null or std.mem.indexOf(u8, r4, "[/THINK]") != null) return;
            if (std.mem.indexOf(u8, r4, "plan") != null) return;

            // 5. /v1/chat/completions non-streaming with special [CALL_ID] token preserved
            const r5 = tcpExchange(pa, c.port, req1, "\"tool_calls\"") catch return;
            defer pa.free(r5);
            if (std.mem.indexOf(u8, r5, "\"reasoning_content\":\"plan\"") == null) return;
            if (std.mem.indexOf(u8, r5, "\"content\":\"Check\"") == null) return;
            if (std.mem.indexOf(u8, r5, "\"id\":\"call_7\"") == null) return;
            if (std.mem.indexOf(u8, r5, "\"name\":\"get_weather\"") == null) return;
            if (std.mem.indexOf(u8, r5, "[CALL_ID]") != null or std.mem.indexOf(u8, r5, "[ARGS]") != null) return;

            // 6. /v1/chat/completions streaming with special [CALL_ID] token preserved (no marker leakage)
            const r6 = tcpExchange(pa, c.port, req2, "data: [DONE]") catch return;
            defer pa.free(r6);
            if (std.mem.indexOf(u8, r6, "\"reasoning_content\":\"plan\"") == null) return;
            if (std.mem.indexOf(u8, r6, "\"content\":\"Check\"") == null) return;
            if (std.mem.indexOf(u8, r6, "\"id\":\"call_7\"") == null) return;
            if (std.mem.indexOf(u8, r6, "\"name\":\"get_weather\"") == null) return;
            if (std.mem.indexOf(u8, r6, "[CALL_ID]") != null or std.mem.indexOf(u8, r6, "[ARGS]") != null) return;

            c.ok.store(true, .release);
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
}

test "IoUringHttpServer formats concise per-request completion logs without div-by-zero" {
    var buf: [256]u8 = undefined;
    // Normal multi-token generation: ttft=50ms, decode=500ms for (51 - 1) = 50 decode intervals -> 100.0 tok/s
    const normal = IoUringHttpServer.formatRequestLogLine(
        &buf,
        7,
        .chat_completions,
        128,
        51,
        "stop",
        1_000_000_000,
        1_050_000_000,
        1_550_000_000,
    );
    try std.testing.expectEqualStrings(
        "[hix2-serve] req=7 /v1/chat/completions prompt=128 gen=51 finish=stop ttft=50.0ms total=550.0ms dec=100.0tok/s\n",
        normal,
    );

    // Single-token generation & zero elapsed time: dec must be 0.0 (no NaN/Inf)
    const single = IoUringHttpServer.formatRequestLogLine(
        &buf,
        8,
        .anthropic_messages,
        16,
        1,
        "end_turn",
        1_000_000_000,
        1_000_000_000,
        1_000_000_000,
    );
    try std.testing.expectEqualStrings(
        "[hix2-serve] req=8 /v1/messages prompt=16 gen=1 finish=end_turn ttft=0.0ms total=0.0ms dec=0.0tok/s\n",
        single,
    );

    // Zero-token generation (max_tokens=0) & empty finish_reason fallback
    const zero_gen = IoUringHttpServer.formatRequestLogLine(
        &buf,
        9,
        .completions,
        32,
        0,
        "",
        0,
        0,
        0,
    );
    try std.testing.expectEqualStrings(
        "[hix2-serve] req=9 /v1/completions prompt=32 gen=0 finish=stop ttft=0.0ms total=0.0ms dec=0.0tok/s\n",
        zero_gen,
    );
}

test "IoUringHttpServer serves /v1/models capabilities and Qwen4 OpenAI/Anthropic streaming tools" {
    const allocator = std.testing.allocator;
    const tok_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<unk>", "special": true},
        \\    {"id": 1, "content": "<think>", "special": true},
        \\    {"id": 2, "content": "</think>", "special": true},
        \\    {"id": 3, "content": "<tool_call>", "special": true},
        \\    {"id": 4, "content": "</tool_call>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "<unk>": 0, "<think>": 1, "</think>": 2, "<tool_call>": 3, "</tool_call>": 4,
        \\      "check": 5, "Run.": 6, "\n<function=bash>\n": 7,
        \\      "<parameter=command>\n": 8, "uname -a\n": 9, "</parameter>\n</function>\n": 10
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try tok_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();

    const MockQwenEngine = struct {
        next_id: u64 = 1,
        queue: std.ArrayList(backend_mod.TokenDelta) = .empty,
        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            self.queue.deinit(alloc);
        }
        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_id;
            self.next_id += 1;
            const seq = [_]u32{ 1, 5, 2, 6, 3, 7, 8, 9, 10, 4 };
            for (seq, 0..) |tid, i| {
                const fin = i + 1 == seq.len;
                try self.queue.append(std.heap.page_allocator, .{
                    .req_id = rid,
                    .token_id = tid,
                    .finished = fin,
                    .finish_reason = if (fin) "stop" else "",
                    .prompt_tokens = 20,
                    .completion_tokens = i + 1,
                    .cached_prompt_tokens = 8,
                    .emit_text = true,
                });
            }
            return rid;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(self: *@This()) !bool {
            return self.queue.items.len > 0;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.dupe(backend_mod.TokenDelta, self.queue.items);
            self.queue.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.queue.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .arch = .qwen4_moe, .chat_template = .chatml, .max_seq_len = 262_144, .supports_vision = true };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var mock = MockQwenEngine{};
    defer mock.deinit(std.heap.page_allocator);
    const backend = backend_mod.EngineBackend.from(MockQwenEngine, &mock);
    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "qwen4-test",
            .chat_template = .chatml,
        }) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "qwen4-test",
            .chat_template = .chatml,
        });
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const pa = std.heap.page_allocator;

            // 1. GET /v1/models exposes context_window, max_output_tokens, reasoning, tools, capabilities + CORS
            const mr = tcpExchange(pa, c.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"context_window\":262144") catch return;
            defer pa.free(mr);
            if (std.mem.indexOf(u8, mr, "Access-Control-Allow-Origin: *") == null) return;
            if (std.mem.indexOf(u8, mr, "\"max_output_tokens\":262144") == null) return;
            if (std.mem.indexOf(u8, mr, "\"reasoning\":true") == null) return;
            if (std.mem.indexOf(u8, mr, "\"tools\":true") == null) return;
            if (std.mem.indexOf(u8, mr, "\"vision\":true") == null) return;

            // 1b. OPTIONS /v1/messages allows Anthropic browser headers
            const opt_msg = tcpExchange(pa, c.port, "OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "HTTP/1.1 204 No Content") catch return;
            defer pa.free(opt_msg);
            if (std.mem.indexOf(u8, opt_msg, "anthropic-version") == null) return;
            if (std.mem.indexOf(u8, opt_msg, "anthropic-beta") == null) return;
            if (std.mem.indexOf(u8, opt_msg, "x-api-key") == null) return;

            // 2. OpenAI /v1/chat/completions streaming with stream_options.include_usage (FreeHand shape)
            const oai_body = "{\"model\":\"qwen4-test\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}}],\"messages\":[{\"role\":\"user\",\"content\":\"os?\"}]}";
            const req1 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ oai_body.len, oai_body }) catch return;
            defer pa.free(req1);
            const r1 = tcpExchange(pa, c.port, req1, "data: [DONE]") catch return;
            defer pa.free(r1);
            if (std.mem.indexOf(u8, r1, "Access-Control-Allow-Origin: *") == null) return;
            if (std.mem.indexOf(u8, r1, "\"reasoning_content\":\"check\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"content\":\"Run.\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"name\":\"bash\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"finish_reason\":\"tool_calls\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"choices\":[]") == null) return;
            if (std.mem.indexOf(u8, r1, "\"cached_tokens\":8") == null) return;
            if (std.mem.indexOf(u8, r1, "<think>") != null or std.mem.indexOf(u8, r1, "<tool_call>") != null) return;

            // 3. Anthropic /v1/messages streaming with thinking enabled + tool_use
            const anth_sse_body = "{\"model\":\"qwen4-test\",\"stream\":true,\"thinking\":{\"type\":\"enabled\"},\"tools\":[{\"name\":\"bash\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}],\"messages\":[{\"role\":\"user\",\"content\":\"os?\"}]}";
            const req2 = std.fmt.allocPrint(pa, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ anth_sse_body.len, anth_sse_body }) catch return;
            defer pa.free(req2);
            const r2 = tcpExchange(pa, c.port, req2, "event: message_stop") catch return;
            defer pa.free(r2);
            if (std.mem.indexOf(u8, r2, "Access-Control-Allow-Origin: *") == null) return;
            if (std.mem.indexOf(u8, r2, "\"type\":\"thinking_delta\",\"thinking\":\"check\"") == null) return;
            if (std.mem.indexOf(u8, r2, "\"type\":\"text_delta\",\"text\":\"Run.\"") == null) return;
            if (std.mem.indexOf(u8, r2, "\"type\":\"tool_use\"") == null) return;
            if (std.mem.indexOf(u8, r2, "\"type\":\"input_json_delta\"") == null) return;
            if (std.mem.indexOf(u8, r2, "\"stop_reason\":\"tool_use\"") == null) return;

            // 4. Anthropic /v1/messages non-streaming with thinking enabled + tool_use
            const anth_body = "{\"model\":\"qwen4-test\",\"stream\":false,\"thinking\":{\"type\":\"enabled\"},\"tools\":[{\"name\":\"bash\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}],\"messages\":[{\"role\":\"user\",\"content\":\"os?\"}]}";
            const req3 = std.fmt.allocPrint(pa, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ anth_body.len, anth_body }) catch return;
            defer pa.free(req3);
            const r3 = tcpExchange(pa, c.port, req3, "\"stop_reason\":\"tool_use\"") catch return;
            defer pa.free(r3);
            if (std.mem.indexOf(u8, r3, "Access-Control-Allow-Origin: *") == null) return;
            if (std.mem.indexOf(u8, r3, "\"type\":\"thinking\",\"thinking\":\"check\"") == null) return;
            if (std.mem.indexOf(u8, r3, "\"type\":\"text\",\"text\":\"Run.\"") == null) return;
            if (std.mem.indexOf(u8, r3, "\"command\":\"uname -a\"") == null) return;

            // 5. OpenAI /v1/chat/completions response_format fails closed (501 until decode mask wired) and rejects invalid schemas (400)
            const rf_obj = "{\"model\":\"qwen4-test\",\"stream\":false,\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"json\"}]}";
            const req4 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ rf_obj.len, rf_obj }) catch return;
            defer pa.free(req4);
            const r4 = tcpExchange(pa, c.port, req4, "HTTP/1.1 501 Not Implemented") catch return;
            defer pa.free(r4);
            if (std.mem.indexOf(u8, r4, "not_implemented_error") == null) return;

            const rf_schema = "{\"model\":\"qwen4-test\",\"stream\":false,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"ans\",\"schema\":{\"type\":\"object\",\"required\":[\"ok\"],\"additionalProperties\":false,\"properties\":{\"ok\":{\"type\":\"boolean\"}}}}},\"messages\":[{\"role\":\"user\",\"content\":\"bool\"}]}";
            const req5 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ rf_schema.len, rf_schema }) catch return;
            defer pa.free(req5);
            const r5 = tcpExchange(pa, c.port, req5, "HTTP/1.1 501 Not Implemented") catch return;
            defer pa.free(r5);
            if (std.mem.indexOf(u8, r5, "not_implemented_error") == null) return;

            const rf_bad = "{\"model\":\"qwen4-test\",\"stream\":false,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"bad\",\"schema\":{\"type\":\"string\",\"minLength\":3}}},\"messages\":[{\"role\":\"user\",\"content\":\"bad\"}]}";
            const req6 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ rf_bad.len, rf_bad }) catch return;
            defer pa.free(req6);
            const r6 = tcpExchange(pa, c.port, req6, "HTTP/1.1 400 Bad Request") catch return;
            defer pa.free(r6);
            if (std.mem.indexOf(u8, r6, "InvalidSchema") == null) return;

            c.ok.store(true, .release);
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
}

fn buildAudioGenerationsResponse(
    allocator: std.mem.Allocator,
    ace_pipe: ?*const ace_music.pipeline.AceMusicPipeline,
    default_model: []const u8,
    req_body: []const u8,
    keep_alive: bool,
) !struct { resp: []u8, status_code: u16, close_conn: bool } {
    const pipe = ace_pipe orelse {
        const err_body = try api.formatApiErrorJson(allocator, "not_implemented_error", "audio generations endpoint requires an ace_music model (use: hix2 music)");
        defer allocator.free(err_body);
        return .{
            .resp = try formatHttpJsonResponse(allocator, "501 Not Implemented", err_body, false),
            .status_code = 501,
            .close_conn = true,
        };
    };
    var res = audio_api.handleAudioGeneration(allocator, pipe, req_body, default_model) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        audio_api.Error.ModelNotFound => {
            const err_body = try api.formatApiErrorJson(allocator, "model_not_found", "requested audio model is not served by this instance");
            defer allocator.free(err_body);
            return .{
                .resp = try formatHttpJsonResponse(allocator, "404 Not Found", err_body, false),
                .status_code = 404,
                .close_conn = true,
            };
        },
        audio_api.Error.InvalidJsonBody,
        audio_api.Error.InvalidRequestField,
        ace_music.config.Error.InvalidAceMusicConfig,
        ace_music.pipeline.Error.InvalidConfig,
        ace_music.pipeline.Error.BufferSizeMismatch,
        => {
            const err_body = try api.formatApiErrorJson(allocator, "invalid_request_error", @errorName(err));
            defer allocator.free(err_body);
            return .{
                .resp = try formatHttpJsonResponse(allocator, "400 Bad Request", err_body, false),
                .status_code = 400,
                .close_conn = true,
            };
        },
        else => {
            const err_body = try api.formatApiErrorJson(allocator, "server_error", @errorName(err));
            defer allocator.free(err_body);
            return .{
                .resp = try formatHttpJsonResponse(allocator, "500 Internal Server Error", err_body, false),
                .status_code = 500,
                .close_conn = true,
            };
        },
    };
    defer res.deinit(allocator);
    return .{
        .resp = try audio_api.formatHttpWavResponse(allocator, "200 OK", res.wav_bytes, keep_alive),
        .status_code = 200,
        .close_conn = !keep_alive,
    };
}

test "buildAudioGenerationsResponse dispatches loaded ACE pipeline and returns 501/400 otherwise" {
    const allocator = std.testing.allocator;
    const safetensors = @import("../loader/safetensors.zig");

    // 1. No ACE pipeline loaded -> 501 Not Implemented.
    const r501 = try buildAudioGenerationsResponse(allocator, null, "llm-only", "{\"prompt\":\"hi\"}", true);
    defer allocator.free(r501.resp);
    try std.testing.expectEqual(@as(u16, 501), r501.status_code);
    try std.testing.expect(r501.close_conn);
    try std.testing.expect(std.mem.startsWith(u8, r501.resp, "HTTP/1.1 501 Not Implemented\r\n"));

    // 2. Loaded ACE pipeline -> 200 OK with valid PCM16 WAV body.
    const cfg = ace_music.config.AceMusicConfig{
        .sample_rate = 8_000,
        .audio_channels = 2,
        .latent_dim = 4,
        .latent_downsample_factor = 400,
        .hidden_size = 8,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .head_dim = 4,
        .intermediate_size = 8,
        .patch_size = 2,
        .text_embed_dim = 4,
        .max_duration_sec = 2.0,
        .num_inference_steps = 2,
        .qk_norm = true,
        .mlp_swiglu = true,
    };
    const st_bytes = try ace_music.loader.buildSyntheticSafetensorsAlloc(allocator, &cfg, "transformer.", .f16, true, 101);
    defer allocator.free(st_bytes);
    var st = try safetensors.SafetensorsFile.fromSlice(allocator, st_bytes);
    defer st.deinit();
    var weights = try ace_music.loader.loadFromSafetensors(allocator, &st, &cfg);
    defer weights.deinit();
    const pipe = try ace_music.pipeline.AceMusicPipeline.init(cfg, weights.asAceMusicWeights(&cfg));

    const r200 = try buildAudioGenerationsResponse(
        allocator,
        &pipe,
        "ace-music-v1-flash",
        "{\"prompt\":\"warm analog pad\",\"duration_sec\":0.15,\"seed\":7,\"response_format\":\"wav\"}",
        true,
    );
    defer allocator.free(r200.resp);
    try std.testing.expectEqual(@as(u16, 200), r200.status_code);
    try std.testing.expect(!r200.close_conn);
    try std.testing.expect(std.mem.startsWith(u8, r200.resp, "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n"));
    const body_start = std.mem.indexOf(u8, r200.resp, "\r\n\r\n").? + 4;
    const wav_info = try ace_music.wav.parseWav(r200.resp[body_start..]);
    try std.testing.expectEqual(ace_music.wav.SampleFormat.pcm16, wav_info.format);
    try std.testing.expectEqual(@as(usize, 1_200), wav_info.num_frames);

    // 3. Invalid request / duration exceeding max -> 400 Bad Request.
    const r400_bad = try buildAudioGenerationsResponse(allocator, &pipe, "ace-music-v1-flash", "{}", true);
    defer allocator.free(r400_bad.resp);
    try std.testing.expectEqual(@as(u16, 400), r400_bad.status_code);
    try std.testing.expect(std.mem.startsWith(u8, r400_bad.resp, "HTTP/1.1 400 Bad Request\r\n"));

    const r400_dur = try buildAudioGenerationsResponse(allocator, &pipe, "ace-music-v1-flash", "{\"prompt\":\"hi\",\"duration_sec\":99.0}", true);
    defer allocator.free(r400_dur.resp);
    try std.testing.expectEqual(@as(u16, 400), r400_dur.status_code);

    const r404_model = try buildAudioGenerationsResponse(allocator, &pipe, "ace-music-v1-flash", "{\"model\":\"wrong-model\",\"prompt\":\"hi\",\"duration_sec\":0.1}", true);
    defer allocator.free(r404_model.resp);
    try std.testing.expectEqual(@as(u16, 404), r404_model.status_code);
    try std.testing.expect(std.mem.startsWith(u8, r404_model.resp, "HTTP/1.1 404 Not Found\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, r404_model.resp, "model_not_found") != null);

    // Verify /v1/models capability flags advertise audio=true, tools=false, reasoning=false for ACE audio-only servers.
    const ace_models = try formatModelsJsonForServer(allocator, "ace-music-v1-flash", .{ .max_seq_len = 0, .is_audio_gen = true }, false, true);
    defer allocator.free(ace_models);
    try std.testing.expect(std.mem.indexOf(u8, ace_models, "\"audio\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, ace_models, "\"tools\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, ace_models, "\"reasoning\":false") != null);
}

fn formatModelsJsonForServer(
    allocator: std.mem.Allocator,
    served_model_name: []const u8,
    model_info: backend_mod.ModelInfo,
    supports_spotlight: bool,
    has_ace_music: bool,
) ![]u8 {
    const is_gen = !model_info.is_d1 and !model_info.is_audio_gen and model_info.arch != .modernbert;
    return api.formatModelsJsonWithInfo(
        allocator,
        served_model_name,
        model_info.max_seq_len,
        .{
            .tools = is_gen,
            .reasoning = is_gen,
            .vision = model_info.supports_vision,
            .audio = model_info.audio_token_count != null or has_ace_music or model_info.is_audio_gen,
            .spotlight = supports_spotlight,
            .decisions = model_info.is_d1,
            .moe_topk_active = model_info.moe_topk_active,
            .moe_topk_trained = model_info.moe_topk_trained,
            .moe_token_alpha_active = model_info.moe_token_alpha_active,
        },
    );
}

test "IoUringHttpServer dispatches POST /v1/audio/generations asynchronously while serving /health" {
    const allocator = std.testing.allocator;
    const safetensors = @import("../loader/safetensors.zig");
    const cfg = ace_music.config.AceMusicConfig{
        .sample_rate = 8_000,
        .audio_channels = 2,
        .latent_dim = 4,
        .latent_downsample_factor = 400,
        .hidden_size = 8,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .head_dim = 4,
        .intermediate_size = 8,
        .patch_size = 2,
        .text_embed_dim = 4,
        .max_duration_sec = 2.0,
        .num_inference_steps = 2,
        .qk_norm = true,
        .mlp_swiglu = true,
    };
    const st_bytes = try ace_music.loader.buildSyntheticSafetensorsAlloc(allocator, &cfg, "transformer.", .f16, true, 202);
    defer allocator.free(st_bytes);
    var st = try safetensors.SafetensorsFile.fromSlice(allocator, st_bytes);
    defer st.deinit();
    var weights = try ace_music.loader.loadFromSafetensors(allocator, &st, &cfg);
    defer weights.deinit();
    const pipe = try ace_music.pipeline.AceMusicPipeline.init(cfg, weights.asAceMusicWeights(&cfg));

    const Stub = struct {
        fn enqueue(_: *anyopaque, _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) anyerror!u64 {
            return error.UnsupportedModelArchitecture;
        }
        fn cancel(_: *anyopaque, _: u64) bool {
            return false;
        }
        fn step(_: *anyopaque) anyerror!bool {
            return false;
        }
        fn takeDeltas(_: *anyopaque, _: std.mem.Allocator) anyerror![]backend_mod.TokenDelta {
            return &.{};
        }
        fn hasActive(_: *const anyopaque) bool {
            return false;
        }
        fn metrics(_: *const anyopaque) api.EngineMetricsSnapshot {
            return .{};
        }
        fn info(_: *const anyopaque) backend_mod.ModelInfo {
            return .{};
        }
        fn clear(_: *anyopaque) void {}
        const vt = backend_mod.EngineBackend.VTable{
            .enqueue = enqueue,
            .cancelRequest = cancel,
            .step = step,
            .takeDeltas = takeDeltas,
            .hasActiveWork = hasActive,
            .snapshotMetrics = metrics,
            .modelInfo = info,
            .clearRadixCache = clear,
        };
    };
    var stub: u8 = 0;
    const srv_cfg = ServerConfig{
        .served_model_name = "ace-music-v1-flash",
        .ace_music_pipe = &pipe,
        .log_requests = false,
    };
    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(
            allocator,
            .{ 127, 0, 0, 1 },
            0,
            .{ .ptr = &stub, .vtable = &Stub.vt },
            null,
            srv_cfg,
        ) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return error.SkipZigTest,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(
            allocator,
            .{ 127, 0, 0, 1 },
            0,
            .{ .ptr = &stub, .vtable = &Stub.vt },
            null,
            srv_cfg,
        );
    defer srv.deinit();

    const Client = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),

        fn exchangeClose(pa: std.mem.Allocator, port: u16, req: []const u8) ![]u8 {
            const fd = try connectLoopback(port);
            defer closeSock(fd);
            try writeAllFd(fd, req);
            var buf = std.ArrayList(u8).empty;
            errdefer buf.deinit(pa);
            var tmp: [4096]u8 = undefined;
            while (true) {
                const n = readFdSome(fd, &tmp);
                if (n <= 0) break;
                try buf.appendSlice(pa, tmp[0..@intCast(n)]);
            }
            return buf.toOwnedSlice(pa);
        }

        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const pa = std.heap.page_allocator;

            // 1. Async audio generation returns valid 200 OK PCM16 WAV.
            const body = "{\"prompt\":\"analog bass\",\"duration_sec\":0.1,\"seed\":3,\"response_format\":\"wav\"}";
            const req1 = std.fmt.allocPrint(pa, "POST /v1/audio/generations HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch return;
            defer pa.free(req1);
            const r1 = exchangeClose(pa, c.port, req1) catch return;
            defer pa.free(r1);
            if (!std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n")) return;
            const b1 = (std.mem.indexOf(u8, r1, "\r\n\r\n") orelse return) + 4;
            const wi = ace_music.wav.parseWav(r1[b1..]) catch return;
            if (wi.format != .pcm16 or wi.num_frames != 800) return;

            // 2. /health remains responsive.
            const rh = exchangeClose(pa, c.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n") catch return;
            defer pa.free(rh);
            if (!std.mem.startsWith(u8, rh, "HTTP/1.1 200 OK\r\n")) return;

            // 3. Invalid request returns 400 Bad Request via worker path.
            const bad_req = "POST /v1/audio/generations HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            const r400 = exchangeClose(pa, c.port, bad_req) catch return;
            defer pa.free(r400);
            if (!std.mem.startsWith(u8, r400, "HTTP/1.1 400 Bad Request\r\n")) return;

            c.ok.store(true, .release);
        }
    };

    var stop_flag = std.atomic.Value(bool).init(false);
    var client = Client{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Client.run, .{&client});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(client.ok.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), srv.http_err_400);
}

test "IoUringHttpServer fails closed with 501 on DecodeConstraint and cache hints" {
    const allocator = std.testing.allocator;
    const MockEngine = struct {
        next_id: u64 = 1,
        cache_key_hashes: [4]?u64 = .{ null, null, null, null },
        enqueue_calls: usize = 0,
        queue: std.ArrayList(backend_mod.TokenDelta) = .empty,

        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            self.queue.deinit(alloc);
        }
        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, sampling: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_id;
            self.next_id += 1;
            if (self.enqueue_calls < self.cache_key_hashes.len) {
                self.cache_key_hashes[self.enqueue_calls] = sampling.prompt_cache_key_hash;
            }
            self.enqueue_calls += 1;
            try self.queue.append(std.heap.page_allocator, .{
                .req_id = rid,
                .token_id = 0,
                .finished = true,
                .finish_reason = "stop",
                .prompt_tokens = 4,
                .completion_tokens = 1,
            });
            return rid;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return true;
        }
        pub fn step(self: *@This()) !bool {
            return self.queue.items.len > 0;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.dupe(backend_mod.TokenDelta, self.queue.items);
            self.queue.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.queue.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml, .vocab_size = 64, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    const HookState = struct {
        calls: usize = 0,
        saw_enabled_dc: bool = false,
        saw_required_tc: bool = false,
        fn apply(ctx: *anyopaque, dc: *grammar_mask.DecodeConstraint, tc: api.ToolChoiceConstraint) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.calls += 1;
            if (dc.enabled) s.saw_enabled_dc = true;
            if (tc.mode == .required) s.saw_required_tc = true;
        }
    };

    // 1. Without vocab_mask_hook: response_format and tool_choice:required fail closed with 501.
    {
        var mock = MockEngine{};
        defer mock.deinit(std.heap.page_allocator);
        const backend = backend_mod.EngineBackend.from(MockEngine, &mock);
        var srv = if (comptime is_linux)
            (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
            }) catch |err| switch (err) {
                error.PermissionDenied, error.SystemOutdated => return,
                else => return err,
            })
        else
            try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
            });
        defer srv.deinit();

        const Ctx = struct {
            port: u16,
            stop_flag: *std.atomic.Value(bool),
            ok: std.atomic.Value(bool) = .init(false),
            fn run(c: *@This()) void {
                defer c.stop_flag.store(true, .release);
                const pa = std.heap.page_allocator;
                const b1 = "{\"model\":\"test\",\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req1 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b1.len, b1 }) catch return;
                defer pa.free(req1);
                const r1 = tcpExchange(pa, c.port, req1, "not_implemented_error") catch return;
                defer pa.free(r1);
                if (!std.mem.startsWith(u8, r1, "HTTP/1.1 501 Not Implemented\r\n")) return;

                const b2 = "{\"model\":\"test\",\"tool_choice\":\"required\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req2 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b2.len, b2 }) catch return;
                defer pa.free(req2);
                const r2 = tcpExchange(pa, c.port, req2, "not_implemented_error") catch return;
                defer pa.free(r2);
                if (!std.mem.startsWith(u8, r2, "HTTP/1.1 501 Not Implemented\r\n")) return;

                const b3 = "{\"model\":\"test\",\"stream\":false,\"prompt_cache_key\":\"sess-1\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req3 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b3.len, b3 }) catch return;
                defer pa.free(req3);
                const r3 = tcpExchange(pa, c.port, req3, "not_implemented_error") catch return;
                defer pa.free(r3);
                if (!std.mem.startsWith(u8, r3, "HTTP/1.1 501 Not Implemented\r\n")) return;

                const b4 = "{\"model\":\"test\",\"stream\":false,\"cache_control\":{\"type\":\"ephemeral\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req4 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b4.len, b4 }) catch return;
                defer pa.free(req4);
                const r4 = tcpExchange(pa, c.port, req4, "not_implemented_error") catch return;
                defer pa.free(r4);
                if (!std.mem.startsWith(u8, r4, "HTTP/1.1 501 Not Implemented\r\n")) return;
                c.ok.store(true, .release);
            }
        };
        var stop_flag = std.atomic.Value(bool).init(false);
        var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
        const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        try srv.run(&stop_flag);
        thr.join();
        try std.testing.expect(ctx.ok.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), mock.enqueue_calls);
    }

    // 2. With accept_prompt_cache_key = true, prompt_cache_key is hashed and plumbed
    //    into SamplingParams.prompt_cache_key_hash; cache_control remains 501.
    {
        var mock = MockEngine{};
        defer mock.deinit(std.heap.page_allocator);
        const backend = backend_mod.EngineBackend.from(MockEngine, &mock);
        var srv = if (comptime is_linux)
            (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
                .accept_prompt_cache_key = true,
            }) catch |err| switch (err) {
                error.PermissionDenied, error.SystemOutdated => return,
                else => return err,
            })
        else
            try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
                .accept_prompt_cache_key = true,
            });
        defer srv.deinit();

        const Ctx = struct {
            port: u16,
            stop_flag: *std.atomic.Value(bool),
            ok: std.atomic.Value(bool) = .init(false),
            fn run(c: *@This()) void {
                defer c.stop_flag.store(true, .release);
                const pa = std.heap.page_allocator;
                const req_h = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
                const r_h = tcpExchange(pa, c.port, req_h, "\"accept_prompt_cache_key\":true") catch return;
                defer pa.free(r_h);
                if (!std.mem.startsWith(u8, r_h, "HTTP/1.1 200 OK\r\n")) return;

                const b3 = "{\"model\":\"test\",\"stream\":false,\"prompt_cache_key\":\"sess-1\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req3 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b3.len, b3 }) catch return;
                defer pa.free(req3);
                const r3 = tcpExchange(pa, c.port, req3, "\"choices\"") catch return;
                defer pa.free(r3);
                if (!std.mem.startsWith(u8, r3, "HTTP/1.1 200 OK\r\n")) return;

                const b_plain = "{\"model\":\"test\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req_plain = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b_plain.len, b_plain }) catch return;
                defer pa.free(req_plain);
                const r_plain = tcpExchange(pa, c.port, req_plain, "\"choices\"") catch return;
                defer pa.free(r_plain);
                if (!std.mem.startsWith(u8, r_plain, "HTTP/1.1 200 OK\r\n")) return;

                const b4 = "{\"model\":\"test\",\"stream\":false,\"cache_control\":{\"type\":\"ephemeral\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req4 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b4.len, b4 }) catch return;
                defer pa.free(req4);
                const r4 = tcpExchange(pa, c.port, req4, "not_implemented_error") catch return;
                defer pa.free(r4);
                if (!std.mem.startsWith(u8, r4, "HTTP/1.1 501 Not Implemented\r\n")) return;
                c.ok.store(true, .release);
            }
        };
        var stop_flag = std.atomic.Value(bool).init(false);
        var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
        const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        try srv.run(&stop_flag);
        thr.join();
        try std.testing.expect(ctx.ok.load(.acquire));
        try std.testing.expectEqual(@as(usize, 2), mock.enqueue_calls);
        try std.testing.expectEqual(std.hash.Wyhash.hash(0, "sess-1"), mock.cache_key_hashes[0].?);
        try std.testing.expectEqual(@as(?u64, null), mock.cache_key_hashes[1]);
    }

    // 2. Even with vocab_mask_hook configured, fail closed with 501 until EngineBackend
    //    consumes per-request DecodeConstraint logit masks during generation.
    {
        var mock = MockEngine{};
        defer mock.deinit(std.heap.page_allocator);
        var hook_state = HookState{};
        const backend = backend_mod.EngineBackend.from(MockEngine, &mock);
        var srv = if (comptime is_linux)
            (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
                .vocab_mask_hook = .{ .ctx = &hook_state, .applyConstraint = HookState.apply },
            }) catch |err| switch (err) {
                error.PermissionDenied, error.SystemOutdated => return,
                else => return err,
            })
        else
            try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
                .vocab_mask_hook = .{ .ctx = &hook_state, .applyConstraint = HookState.apply },
            });
        defer srv.deinit();

        const Ctx = struct {
            port: u16,
            stop_flag: *std.atomic.Value(bool),
            ok: std.atomic.Value(bool) = .init(false),
            fn run(c: *@This()) void {
                defer c.stop_flag.store(true, .release);
                const pa = std.heap.page_allocator;
                const b1 = "{\"model\":\"test\",\"stream\":false,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"schema\":{\"type\":\"object\",\"required\":[\"ok\"],\"additionalProperties\":false,\"properties\":{\"ok\":{\"type\":\"boolean\"}}}}},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req1 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b1.len, b1 }) catch return;
                defer pa.free(req1);
                const r1 = tcpExchange(pa, c.port, req1, "not_implemented_error") catch return;
                defer pa.free(r1);
                if (!std.mem.startsWith(u8, r1, "HTTP/1.1 501 Not Implemented\r\n")) return;

                const b2 = "{\"model\":\"test\",\"stream\":false,\"tool_choice\":\"required\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
                const req2 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b2.len, b2 }) catch return;
                defer pa.free(req2);
                const r2 = tcpExchange(pa, c.port, req2, "not_implemented_error") catch return;
                defer pa.free(r2);
                if (!std.mem.startsWith(u8, r2, "HTTP/1.1 501 Not Implemented\r\n")) return;
                c.ok.store(true, .release);
            }
        };
        var stop_flag = std.atomic.Value(bool).init(false);
        var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
        const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        try srv.run(&stop_flag);
        thr.join();
        try std.testing.expect(ctx.ok.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), hook_state.calls);
    }
}

test "IoUringHttpServer preserves streamed Responses tool calls and enforces parallel_tool_calls=false" {
    const allocator = std.testing.allocator;
    const tok_json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<think>", "special": true},
        \\    {"id": 1, "content": "</think>", "special": true},
        \\    {"id": 2, "content": "<tool_call>", "special": true},
        \\    {"id": 3, "content": "</tool_call>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "<think>": 0, "</think>": 1, "<tool_call>": 2, "</tool_call>": 3,
        \\      "ok": 4,
        \\      "\n<function=bash>\n<parameter=command>\nuname -a\n</parameter>\n</function>\n": 5,
        \\      "\n<function=read>\n<parameter=path>\nsrc/a.zig\n</parameter>\n</function>\n": 6
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try tok_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();

    const MockParallelEngine = struct {
        next_id: u64 = 1,
        queue: std.ArrayList(backend_mod.TokenDelta) = .empty,

        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            self.queue.deinit(alloc);
        }
        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_id;
            self.next_id += 1;
            const seq = [_]u32{ 4, 2, 5, 3, 2, 6, 3 };
            for (seq, 0..) |tid, i| {
                try self.queue.append(std.heap.page_allocator, .{
                    .req_id = rid,
                    .token_id = tid,
                    .finished = (i + 1 == seq.len),
                    .finish_reason = "stop",
                    .prompt_tokens = 10,
                    .completion_tokens = i + 1,
                    .cached_prompt_tokens = 4,
                });
            }
            return rid;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return true;
        }
        pub fn step(self: *@This()) !bool {
            return self.queue.items.len > 0;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.dupe(backend_mod.TokenDelta, self.queue.items);
            self.queue.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.queue.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .arch = .qwen4_moe, .chat_template = .chatml, .max_seq_len = 65536 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var mock = MockParallelEngine{};
    defer mock.deinit(std.heap.page_allocator);
    const backend = backend_mod.EngineBackend.from(MockParallelEngine, &mock);
    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "qwen4-test",
            .chat_template = .chatml,
        }) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "qwen4-test",
            .chat_template = .chatml,
        });
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const pa = std.heap.page_allocator;

            // 1. Streaming /v1/responses with default parallel_tool_calls=true:
            //    response.output_item.added precedes deltas, and response.completed includes BOTH function_call items.
            const b1 = "{\"model\":\"qwen4-test\",\"stream\":true,\"input\":\"run\",\"tools\":[{\"type\":\"function\",\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}},{\"type\":\"function\",\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}]}";
            const req1 = std.fmt.allocPrint(pa, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b1.len, b1 }) catch return;
            defer pa.free(req1);
            const r1 = tcpExchange(pa, c.port, req1, "event: response.completed") catch return;
            defer pa.free(r1);
            const msg_added_pos = std.mem.indexOf(u8, r1, "\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_hix2_") orelse return;
            const part_added_pos = std.mem.indexOf(u8, r1, "\"type\":\"response.content_part.added\"") orelse return;
            const txt_delta_pos = std.mem.indexOf(u8, r1, "\"type\":\"response.output_text.delta\",\"sequence_number\":") orelse return;
            if (!(msg_added_pos < part_added_pos and part_added_pos < txt_delta_pos)) return;
            if (std.mem.indexOf(u8, r1, "\"type\":\"response.created\",\"sequence_number\":0") == null) return;
            if (std.mem.indexOf(u8, r1, "\"type\":\"response.content_part.done\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"type\":\"response.function_call_arguments.done\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"type\":\"response.output_item.done\"") == null) return;
            const added_pos = std.mem.indexOf(u8, r1, "\"output_index\":1,\"item\":{\"type\":\"function_call\"") orelse return;
            const delta_pos = std.mem.indexOf(u8, r1, "event: response.function_call_arguments.delta") orelse return;
            if (added_pos >= delta_pos) return;
            if (std.mem.indexOf(u8, r1, "\"output_index\":2,\"item\":{\"type\":\"function_call\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"type\":\"response.function_call_arguments.delta\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"output_index\":1,\"delta\":") == null) return;
            if (std.mem.indexOf(u8, r1, "\"output_index\":2,\"delta\":") == null) return;
            if (std.mem.indexOf(u8, r1, "\"name\":\"bash\"") == null) return;
            if (std.mem.indexOf(u8, r1, "\"name\":\"read\"") == null) return;
            const comp_pos = std.mem.indexOf(u8, r1, "event: response.completed\ndata: ") orelse return;
            const comp_tail = r1[comp_pos + "event: response.completed\ndata: ".len ..];
            // Verify persistent fc_hix2_<req>_<output_index> IDs match in response.completed!
            if (std.mem.indexOf(u8, r1, "\"type\":\"response.completed\",\"sequence_number\":") == null) return;
            if (std.mem.indexOf(u8, comp_tail, "_1\",\"call_id\":") == null) return;
            if (std.mem.indexOf(u8, comp_tail, "_2\",\"call_id\":") == null) return;
            if (std.mem.indexOf(u8, comp_tail, "\"type\":\"function_call\"") == null) return;
            if (std.mem.indexOf(u8, comp_tail, "\"name\":\"bash\"") == null) return;
            if (std.mem.indexOf(u8, comp_tail, "\"name\":\"read\"") == null) return;
            if (std.mem.indexOf(u8, comp_tail, "uname -a") == null) return;
            if (std.mem.indexOf(u8, comp_tail, "src/a.zig") == null) return;

            // 2. Streaming /v1/responses with parallel_tool_calls=false: only bash emitted & completed.
            const b2 = "{\"model\":\"qwen4-test\",\"stream\":true,\"parallel_tool_calls\":false,\"input\":\"run\",\"tools\":[{\"type\":\"function\",\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}},{\"type\":\"function\",\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}]}";
            const req2 = std.fmt.allocPrint(pa, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b2.len, b2 }) catch return;
            defer pa.free(req2);
            const r2 = tcpExchange(pa, c.port, req2, "event: response.completed") catch return;
            defer pa.free(r2);
            if (std.mem.indexOf(u8, r2, "\"name\":\"bash\"") == null) return;
            if (std.mem.indexOf(u8, r2, "\"name\":\"read\"") != null) return;
            if (std.mem.indexOf(u8, r2, "src/a.zig") != null) return;

            // 3. Non-streaming /v1/chat/completions with parallel_tool_calls=false: max 1 tool call.
            const b3 = "{\"model\":\"qwen4-test\",\"stream\":false,\"parallel_tool_calls\":false,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}},{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"run\"}]}";
            const req3 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b3.len, b3 }) catch return;
            defer pa.free(req3);
            const r3 = tcpExchange(pa, c.port, req3, "\"tool_calls\"") catch return;
            defer pa.free(r3);
            if (std.mem.indexOf(u8, r3, "\"name\":\"bash\"") == null) return;
            if (std.mem.indexOf(u8, r3, "\"name\":\"read\"") != null) return;

            // 4. Streaming /v1/chat/completions with parallel_tool_calls=false: only index 0 streamed.
            const b4 = "{\"model\":\"qwen4-test\",\"stream\":true,\"parallel_tool_calls\":false,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}},{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"run\"}]}";
            const req4 = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b4.len, b4 }) catch return;
            defer pa.free(req4);
            const r4 = tcpExchange(pa, c.port, req4, "data: [DONE]") catch return;
            defer pa.free(r4);
            if (std.mem.indexOf(u8, r4, "\"name\":\"bash\"") == null) return;
            if (std.mem.indexOf(u8, r4, "\"name\":\"read\"") != null) return;
            if (std.mem.indexOf(u8, r4, "\"index\":1") != null) return;

            c.ok.store(true, .release);
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
}

test "IoUringHttpServer cancels non-stream /v1/completions immediately on stop sequence match" {
    const allocator = std.testing.allocator;
    const tok_json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": { "hello ": 0, "END": 1, " tail": 2 },
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try tok_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();

    const MockStopEngine = struct {
        next_id: u64 = 1,
        cancel_count: std.atomic.Value(usize) = .init(0),
        queue: std.ArrayList(backend_mod.TokenDelta) = .empty,

        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            self.queue.deinit(alloc);
        }
        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_id;
            self.next_id += 1;
            const seq = [_]u32{ 0, 1, 2 };
            for (seq, 0..) |tid, i| {
                try self.queue.append(std.heap.page_allocator, .{
                    .req_id = rid,
                    .token_id = tid,
                    // Intentionally NOT finished at stop token 1 ("END") to prove server cancels early.
                    .finished = (i + 1 == seq.len),
                    .finish_reason = "length",
                    .prompt_tokens = 3,
                    .completion_tokens = i + 1,
                });
            }
            return rid;
        }
        pub fn cancelRequest(self: *@This(), _: u64) bool {
            _ = self.cancel_count.fetchAdd(1, .monotonic);
            return true;
        }
        pub fn step(self: *@This()) !bool {
            return self.queue.items.len > 0;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.dupe(backend_mod.TokenDelta, self.queue.items);
            self.queue.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.queue.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var mock = MockStopEngine{};
    defer mock.deinit(std.heap.page_allocator);
    const backend = backend_mod.EngineBackend.from(MockStopEngine, &mock);
    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "test",
            .chat_template = .chatml,
        }) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "test",
            .chat_template = .chatml,
        });
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const pa = std.heap.page_allocator;
            const body = "{\"model\":\"test\",\"stream\":false,\"prompt\":\"hi\",\"stop\":[\"END\"]}";
            const req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch return;
            defer pa.free(req);
            const resp = tcpExchange(pa, c.port, req, "\"finish_reason\":\"stop\"") catch return;
            defer pa.free(resp);
            const hdr_end = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return;
            const json_body = resp[hdr_end + 4 ..];
            if (std.mem.indexOf(u8, json_body, "\"text\":\"hello \"") == null) return;
            if (std.mem.indexOf(u8, json_body, "\"completion_tokens\":2") == null) return;
            if (std.mem.indexOf(u8, json_body, "END") != null) return;
            if (std.mem.indexOf(u8, json_body, " tail") != null) return;
            c.ok.store(true, .release);
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
    try std.testing.expect(mock.cancel_count.load(.acquire) >= 1);
}

test "IoUringHttpServer reserves output_index 0 for reasoning on streamed /v1/responses" {
    const allocator = std.testing.allocator;
    const tok_json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [
        \\    {"id": 0, "content": "<think>", "special": true},
        \\    {"id": 1, "content": "</think>", "special": true},
        \\    {"id": 2, "content": "<tool_call>", "special": true},
        \\    {"id": 3, "content": "</tool_call>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "<think>": 0, "</think>": 1, "<tool_call>": 2, "</tool_call>": 3,
        \\      "plan": 4, "hi": 5,
        \\      "\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n": 6
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try tok_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();

    const MockReasoningEngine = struct {
        next_id: u64 = 1,
        queue: std.ArrayList(backend_mod.TokenDelta) = .empty,

        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            self.queue.deinit(alloc);
        }
        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_id;
            self.next_id += 1;
            const seq = [_]u32{ 0, 4, 1, 5, 2, 6, 3 };
            for (seq, 0..) |tid, i| {
                try self.queue.append(std.heap.page_allocator, .{
                    .req_id = rid,
                    .token_id = tid,
                    .finished = (i + 1 == seq.len),
                    .finish_reason = "stop",
                    .prompt_tokens = 4,
                    .completion_tokens = i + 1,
                });
            }
            return rid;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return true;
        }
        pub fn step(self: *@This()) !bool {
            return self.queue.items.len > 0;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.dupe(backend_mod.TokenDelta, self.queue.items);
            self.queue.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.queue.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .arch = .qwen4_moe, .chat_template = .chatml, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var mock = MockReasoningEngine{};
    defer mock.deinit(std.heap.page_allocator);
    const backend = backend_mod.EngineBackend.from(MockReasoningEngine, &mock);
    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "test",
            .chat_template = .chatml,
        }) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "test",
            .chat_template = .chatml,
        });
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const pa = std.heap.page_allocator;
            const body = "{\"model\":\"test\",\"stream\":true,\"input\":\"go\",\"tools\":[{\"type\":\"function\",\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}]}";
            const req = std.fmt.allocPrint(pa, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch return;
            defer pa.free(req);
            const resp = tcpExchange(pa, c.port, req, "event: response.completed") catch return;
            defer pa.free(resp);
            // Reasoning lifecycle emitted at output_index 0 -> message is 1, function_call is 2.
            if (std.mem.indexOf(u8, resp, "\"output_index\":0,\"item\":{\"type\":\"reasoning\"") == null) return;
            if (std.mem.indexOf(u8, resp, "\"type\":\"response.reasoning_summary_text.delta\"") == null) return;
            if (std.mem.indexOf(u8, resp, "\"delta\":\"plan\"") == null) return;
            if (std.mem.indexOf(u8, resp, "\"output_index\":1,\"item\":{\"type\":\"message\"") == null) return;
            if (std.mem.indexOf(u8, resp, "\"output_index\":2,\"item\":{\"type\":\"function_call\"") == null) return;
            c.ok.store(true, .release);
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
}

test "IoUringHttpServer preserves output order when a tool call precedes text on streamed /v1/responses" {
    const allocator = std.testing.allocator;
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    const id = try allocator.dupe(u8, "call_1");
    defer allocator.free(id);
    const name = try allocator.dupe(u8, "bash");
    defer allocator.free(name);
    const args = try allocator.dupe(u8, "{\"cmd\":\"ls\"}");
    defer allocator.free(args);
    const calls = [_]mistral5_tools.ToolCall{.{ .id = id, .name = name, .arguments = args }};
    const fc_idxs = [_]usize{0};
    try api.appendResponsesSseCompletedOrdered(allocator, &out, 7, "qwen4", "stop", null, "done", &calls, null, 1, &fc_idxs, 5, 3, 0, 9);
    const data_start = (std.mem.indexOf(u8, out.items, "data: ") orelse return error.TestUnexpectedResult) + 6;
    const json_slice = std.mem.trimEnd(u8, out.items[data_start..], "\r\n");
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_slice, .{});
    defer parsed.deinit();
    const output = parsed.value.object.get("response").?.object.get("output").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), output.len);
    try std.testing.expectEqualStrings("function_call", output[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("fc_hix2_7_0", output[0].object.get("id").?.string);
    try std.testing.expectEqualStrings("message", output[1].object.get("type").?.string);
    try std.testing.expectEqualStrings("done", output[1].object.get("content").?.array.items[0].object.get("text").?.string);
}

test "IoUringHttpServer emits full lifecycle events for buffered .hy41 Responses tool calls" {
    const allocator = std.testing.allocator;
    const tok_json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "<tool_calls:opensource>": 0,
        \\      "<tool_call:opensource>bash": 1,
        \\      "<arg_key:opensource>cmd</arg_key:opensource>": 2,
        \\      "<arg_value:opensource>ls</arg_value:opensource>": 3,
        \\      "</tool_call:opensource></tool_calls:opensource>": 4
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try tok_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();

    const MockHy41Engine = struct {
        next_id: u64 = 1,
        queue: std.ArrayList(backend_mod.TokenDelta) = .empty,

        pub fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            self.queue.deinit(alloc);
        }
        pub fn enqueue(self: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            const rid = self.next_id;
            self.next_id += 1;
            const seq = [_]u32{ 0, 1, 2, 3, 4 };
            for (seq, 0..) |tid, i| {
                try self.queue.append(std.heap.page_allocator, .{
                    .req_id = rid,
                    .token_id = tid,
                    .finished = (i + 1 == seq.len),
                    .finish_reason = "stop",
                    .prompt_tokens = 3,
                    .completion_tokens = i + 1,
                });
            }
            return rid;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return true;
        }
        pub fn step(self: *@This()) !bool {
            return self.queue.items.len > 0;
        }
        pub fn takeDeltas(self: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            const out = try alloc.dupe(backend_mod.TokenDelta, self.queue.items);
            self.queue.clearRetainingCapacity();
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.queue.items.len > 0;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .arch = .hy41, .chat_template = .hy41, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var mock = MockHy41Engine{};
    defer mock.deinit(std.heap.page_allocator);
    const backend = backend_mod.EngineBackend.from(MockHy41Engine, &mock);
    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "hy41-test",
            .chat_template = .hy41,
        }) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, &tok, .{
            .served_model_name = "hy41-test",
            .chat_template = .hy41,
        });
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const pa = std.heap.page_allocator;
            const body = "{\"model\":\"hy41-test\",\"stream\":true,\"input\":\"run\",\"tools\":[{\"type\":\"function\",\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}]}";
            const req = std.fmt.allocPrint(pa, "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch return;
            defer pa.free(req);
            const resp = tcpExchange(pa, c.port, req, "event: response.completed") catch return;
            defer pa.free(resp);
            const added_pos = std.mem.indexOf(u8, resp, "event: response.output_item.added") orelse return;
            const delta_pos = std.mem.indexOf(u8, resp, "event: response.function_call_arguments.delta") orelse return;
            const args_done_pos = std.mem.indexOf(u8, resp, "event: response.function_call_arguments.done") orelse return;
            const item_done_pos = std.mem.indexOf(u8, resp, "event: response.output_item.done") orelse return;
            const comp_pos = std.mem.indexOf(u8, resp, "event: response.completed") orelse return;
            if (!(added_pos < delta_pos and delta_pos < args_done_pos and args_done_pos < item_done_pos and item_done_pos < comp_pos)) return;
            if (std.mem.indexOf(u8, resp, "\"output_index\":0,\"item\":{\"type\":\"function_call\"") == null) return;
            if (std.mem.indexOf(u8, resp, "\"name\":\"bash\"") == null) return;
            if (std.mem.indexOf(u8, resp[comp_pos..], "\"type\":\"function_call\"") == null) return;
            c.ok.store(true, .release);
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
}

test "IoUringHttpServer does not double-free prompt_ids when synchronous enqueue fails" {
    const allocator = std.testing.allocator;
    const MockFailEnqueueEngine = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return error.OutOfMemory;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return true;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return try alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml, .vocab_size = 64, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };

    var mock = MockFailEnqueueEngine{};
    const backend = backend_mod.EngineBackend.from(MockFailEnqueueEngine, &mock);
    var srv = if (comptime is_linux)
        (IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
            .served_model_name = "test",
            .chat_template = .chatml,
        }) catch |err| switch (err) {
            error.PermissionDenied, error.SystemOutdated => return,
            else => return err,
        })
    else
        try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
            .served_model_name = "test",
            .chat_template = .chatml,
        });
    defer srv.deinit();

    // Force synchronous enqueue inside handleCompleteRequest so errdefer + defer
    // would double-free prompt_ids without the prompt_ids_transferred guard.
    srv.worker_active = false;
    const body = "{\"model\":\"test\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const req = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
    defer allocator.free(req);
    const pr = try parseHttpRequestWithLimits(req, srv.max_header_bytes, srv.max_body_bytes);
    srv.conns[0].in_use = true;
    try std.testing.expectError(error.OutOfMemory, srv.handleCompleteRequest(0, pr));
}

test "loopback HTTP: chat_template_kwargs.enable_thinking, prompt_logprobs, echo, chat logprobs, and 501 fail-closed" {
    const alloc = std.testing.allocator;

    // 1. Unimplemented backend (no evalPromptLogprobs) fails closed with HTTP 501.
    const NoLogprobsEngine = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), a: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return a.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml, .vocab_size = 256, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };
    {
        var no_lp = NoLogprobsEngine{};
        const b = backend_mod.EngineBackend.from(NoLogprobsEngine, &no_lp);
        try std.testing.expect(!b.supportsPromptLogprobs());
        var srv = if (comptime is_linux)
            (IoUringHttpServer.initWithConfig(alloc, .{ 127, 0, 0, 1 }, 0, b, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
            }) catch |err| switch (err) {
                error.PermissionDenied, error.SystemOutdated => return,
                else => return err,
            })
        else
            try IoUringHttpServer.initWithConfig(alloc, .{ 127, 0, 0, 1 }, 0, b, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
            });
        defer srv.deinit();

        const stop = try alloc.create(std.atomic.Value(bool));
        defer alloc.destroy(stop);
        stop.* = std.atomic.Value(bool).init(false);
        const ClientCtx = struct {
            port: u16,
            stop: *std.atomic.Value(bool),
            ok: bool = false,
            fn run(ctx: *@This()) void {
                defer ctx.stop.store(true, .release);
                const pa = std.heap.page_allocator;
                const cases = [_][]const u8{
                    "{\"model\":\"test\",\"prompt\":[1,2,3],\"max_tokens\":1,\"prompt_logprobs\":64}",
                    "{\"model\":\"test\",\"prompt\":\"hi\",\"max_tokens\":1,\"logprobs\":3}",
                };
                for (cases) |body| {
                    const req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch return;
                    defer pa.free(req);
                    const resp = tcpExchange(pa, ctx.port, req, "HTTP/1.1 501 Not Implemented") catch return;
                    defer pa.free(resp);
                }
                // Out-of-vocabulary token IDs must fail closed with HTTP 400.
                const oov_body = "{\"model\":\"test\",\"prompt\":[1,256,3],\"max_tokens\":1}";
                const oov_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ oov_body.len, oov_body }) catch return;
                defer pa.free(oov_req);
                const oov_resp = tcpExchange(pa, ctx.port, oov_req, "HTTP/1.1 400 Bad Request") catch return;
                defer pa.free(oov_resp);
                const cbody = "{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":5}";
                const creq = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ cbody.len, cbody }) catch return;
                defer pa.free(creq);
                const cresp = tcpExchange(pa, ctx.port, creq, "HTTP/1.1 501 Not Implemented") catch return;
                defer pa.free(cresp);
                ctx.ok = true;
            }
        };
        var cctx = ClientCtx{ .port = srv.bound_port, .stop = stop };
        const th = try std.Thread.spawn(.{}, ClientCtx.run, .{&cctx});
        try srv.run(stop);
        th.join();
        try std.testing.expect(cctx.ok);
    }

    // 2. Implemented backend serves prompt_logprobs=64, echo=true, chat logprobs (sync + SSE), and chat_template_kwargs.
    const LogprobsMockEngine = struct {
        next_id: u64 = 1,
        active: bool = false,
        last_req_id: u64 = 0,
        last_sampling: api.SamplingParams = .{},
        last_prompt_len: usize = 0,
        last_pl_tokens: [16]u32 = @splat(0),
        last_pl_len: usize = 0,
        last_pl_topk: u32 = 0,
        emitted: bool = false,

        pub fn enqueue(self: *@This(), prompt: []const u32, _: []mm.DecodedImage, sampling: api.SamplingParams, _: ?u32) !u64 {
            const id = self.next_id;
            self.next_id += 1;
            self.active = true;
            self.emitted = false;
            self.last_req_id = id;
            self.last_sampling = sampling;
            self.last_prompt_len = prompt.len;
            return id;
        }
        pub fn cancelRequest(self: *@This(), _: u64) bool {
            self.active = false;
            return true;
        }
        pub fn step(self: *@This()) !bool {
            if (!self.active or self.emitted) return false;
            self.emitted = true;
            self.active = false;
            return true;
        }
        pub fn takeDeltas(self: *@This(), a: std.mem.Allocator) ![]backend_mod.TokenDelta {
            if (!self.emitted) return a.alloc(backend_mod.TokenDelta, 0);
            self.emitted = false;
            const out = try a.alloc(backend_mod.TokenDelta, 1);
            var tops: ?[]backend_mod.TopLogprob = null;
            if (self.last_sampling.logprobs and self.last_sampling.top_logprobs > 0) {
                const t = try a.alloc(backend_mod.TopLogprob, 2);
                t[0] = .{ .token_id = 5, .logprob = -0.2, .rank = 1 };
                t[1] = .{ .token_id = 6, .logprob = -1.7, .rank = 2 };
                tops = t;
            }
            out[0] = .{
                .req_id = self.last_req_id,
                .token_id = 5,
                .finished = true,
                .finish_reason = "stop",
                .prompt_tokens = self.last_prompt_len,
                .completion_tokens = 1,
                .logprob = if (self.last_sampling.logprobs) -0.2 else null,
                .top_logprobs = tops,
            };
            return out;
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.active;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{ .chat_template = .chatml, .vocab_size = 256, .max_seq_len = 8192 };
        }
        pub fn clearRadixCache(_: *@This()) void {}
        pub fn evalPromptLogprobs(
            self: *@This(),
            a: std.mem.Allocator,
            prompt_tokens: []const u32,
            top_k: u32,
            sampling: api.SamplingParams,
            _: ?u32,
        ) !backend_mod.PromptLogprobsResult {
            self.last_pl_len = @min(prompt_tokens.len, self.last_pl_tokens.len);
            @memcpy(self.last_pl_tokens[0..self.last_pl_len], prompt_tokens[0..self.last_pl_len]);
            self.last_pl_topk = top_k;
            const pos = try a.alloc(?backend_mod.PromptLogprobPos, prompt_tokens.len);
            @memset(pos, null);
            for (1..prompt_tokens.len) |i| {
                const tops = try a.alloc(backend_mod.TopLogprob, 2);
                tops[0] = .{ .token_id = 10, .logprob = -0.3, .rank = 1 };
                tops[1] = .{ .token_id = 11, .logprob = -1.2, .rank = 2 };
                pos[i] = .{
                    .token_id = prompt_tokens[i],
                    .logprob = -3.5,
                    .rank = 99,
                    .top = tops,
                };
            }
            var comp_toks: []u32 = &.{};
            var comp_lps: []?backend_mod.PromptLogprobPos = &.{};
            if (sampling.max_tokens > 0) {
                comp_toks = try a.alloc(u32, 1);
                comp_toks[0] = 7;
                if (sampling.logprobs) {
                    comp_lps = try a.alloc(?backend_mod.PromptLogprobPos, 1);
                    const ctops = try a.alloc(backend_mod.TopLogprob, 1);
                    ctops[0] = .{ .token_id = 7, .logprob = -0.1, .rank = 1 };
                    comp_lps[0] = .{ .token_id = 7, .logprob = -0.1, .rank = 1, .top = ctops };
                }
            }
            return .{
                .positions = pos,
                .completion_tokens = comp_toks,
                .completion_logprobs = comp_lps,
                .finish_reason = "length",
            };
        }
    };
    {
        var mock = LogprobsMockEngine{};
        const b = backend_mod.EngineBackend.from(LogprobsMockEngine, &mock);
        try std.testing.expect(b.supportsPromptLogprobs());
        var srv = if (comptime is_linux)
            (IoUringHttpServer.initWithConfig(alloc, .{ 127, 0, 0, 1 }, 0, b, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
            }) catch |err| switch (err) {
                error.PermissionDenied, error.SystemOutdated => return,
                else => return err,
            })
        else
            try IoUringHttpServer.initWithConfig(alloc, .{ 127, 0, 0, 1 }, 0, b, null, .{
                .served_model_name = "test",
                .chat_template = .chatml,
            });
        defer srv.deinit();

        const stop = try alloc.create(std.atomic.Value(bool));
        defer alloc.destroy(stop);
        stop.* = std.atomic.Value(bool).init(false);
        const ClientCtx = struct {
            port: u16,
            stop: *std.atomic.Value(bool),
            ok: bool = false,
            stage: []const u8 = "init",
            fn run(ctx: *@This()) void {
                defer ctx.stop.store(true, .release);
                const pa = std.heap.page_allocator;
                // (a) /v1/completions prompt_logprobs=64 with token-id array + echo=true (without `logprobs` -> must NOT emit `logprobs`)
                ctx.stage = "a_exchange";
                const p_body = "{\"model\":\"test\",\"prompt\":[1,2,3],\"max_tokens\":1,\"temperature\":0,\"prompt_logprobs\":64,\"add_special_tokens\":false,\"echo\":true}";
                const p_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ p_body.len, p_body }) catch return;
                defer pa.free(p_req);
                const p_resp = tcpExchange(pa, ctx.port, p_req, "\"prompt_logprobs\":[null,") catch return;
                defer pa.free(p_resp);
                ctx.stage = "a_target";
                if (std.mem.indexOf(u8, p_resp, "\"2\":{\"logprob\":-3.5,\"rank\":99") == null) return;
                ctx.stage = "a_top";
                if (std.mem.indexOf(u8, p_resp, "\"10\":{\"logprob\":-0.3,\"rank\":1") == null) return;
                ctx.stage = "a_no_logprobs";
                if (std.mem.indexOf(u8, p_resp, "\"logprobs\":") != null) return;

                // (a2) /v1/completions prompt_logprobs=64 + logprobs=5 + echo=true -> emits both
                ctx.stage = "a2_exchange";
                const p2_body = "{\"model\":\"test\",\"prompt\":[1,2,3],\"max_tokens\":1,\"temperature\":0,\"prompt_logprobs\":64,\"logprobs\":5,\"add_special_tokens\":false,\"echo\":true}";
                const p2_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ p2_body.len, p2_body }) catch return;
                defer pa.free(p2_req);
                const p2_resp = tcpExchange(pa, ctx.port, p2_req, "\"prompt_logprobs\":[null,") catch return;
                defer pa.free(p2_resp);
                ctx.stage = "a2_logprobs";
                if (std.mem.indexOf(u8, p2_resp, "\"logprobs\":{\"text_offset\":[") == null) return;

                // (b) /v1/chat/completions non-stream with logprobs=true, top_logprobs=5, chat_template_kwargs.enable_thinking=false
                ctx.stage = "b_exchange";
                const c_body = "{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"temperature\":0.0,\"logprobs\":true,\"top_logprobs\":5,\"chat_template_kwargs\":{\"enable_thinking\":false}}";
                const c_req = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ c_body.len, c_body }) catch return;
                defer pa.free(c_req);
                const c_resp = tcpExchange(pa, ctx.port, c_req, "\"logprobs\":{\"content\":[") catch return;
                defer pa.free(c_resp);
                ctx.stage = "b_top";
                if (std.mem.indexOf(u8, c_resp, "\"top_logprobs\":[") == null) return;

                // (c) /v1/chat/completions streaming SSE with logprobs=true, top_logprobs=5
                ctx.stage = "c_exchange";
                const s_body = "{\"model\":\"test\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"temperature\":0.0,\"logprobs\":true,\"top_logprobs\":5}";
                const s_req = std.fmt.allocPrint(pa, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ s_body.len, s_body }) catch return;
                defer pa.free(s_req);
                const s_resp = tcpExchange(pa, ctx.port, s_req, "\"logprobs\":{\"content\":[") catch return;
                defer pa.free(s_resp);
                ctx.stage = "c_done";
                if (std.mem.indexOf(u8, s_resp, "data: [DONE]") == null) return;

                // (d) /v1/completions streaming SSE with echo=true (no logprobs) emits initial prompt delta
                ctx.stage = "d_exchange";
                const e_body = "{\"model\":\"test\",\"stream\":true,\"prompt\":\"echoed:\",\"max_tokens\":1,\"echo\":true}";
                const e_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ e_body.len, e_body }) catch return;
                defer pa.free(e_req);
                const e_resp = tcpExchange(pa, ctx.port, e_req, "\"text\":\"echoed:\"") catch return;
                defer pa.free(e_resp);
                ctx.stage = "d_no_logprobs";
                if (std.mem.indexOf(u8, e_resp, "\"logprobs\":") != null) return;
                ctx.stage = "d_done";
                if (std.mem.indexOf(u8, e_resp, "data: [DONE]") == null) return;

                // (e) /v1/completions prompt_logprobs=64 + stream=true -> HTTP 400
                ctx.stage = "e_exchange";
                const st_pl_body = "{\"model\":\"test\",\"stream\":true,\"prompt\":[1,2,3],\"max_tokens\":1,\"prompt_logprobs\":64}";
                const st_pl_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ st_pl_body.len, st_pl_body }) catch return;
                defer pa.free(st_pl_req);
                const st_pl_resp = tcpExchange(pa, ctx.port, st_pl_req, "400 Bad Request") catch return;
                defer pa.free(st_pl_resp);

                // (f) /v1/completions prompt_logprobs=64 + stop=["h"] stops mock token 7 ('h') with finish_reason="stop"
                ctx.stage = "f_exchange";
                const sp_body = "{\"model\":\"test\",\"prompt\":[1,2,3],\"max_tokens\":4,\"temperature\":0,\"prompt_logprobs\":64,\"stop\":[\"h\"]}";
                const sp_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ sp_body.len, sp_body }) catch return;
                defer pa.free(sp_req);
                const sp_resp = tcpExchange(pa, ctx.port, sp_req, "\"finish_reason\":\"stop\"") catch return;
                defer pa.free(sp_resp);

                // (g) /v1/completions echo=true + logprobs=5 (no prompt_logprobs) prepends prompt tokens & shifts text_offset
                ctx.stage = "g_exchange";
                const el_body = "{\"model\":\"test\",\"prompt\":[1,2,3],\"max_tokens\":1,\"temperature\":0,\"echo\":true,\"logprobs\":5}";
                const el_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ el_body.len, el_body }) catch return;
                defer pa.free(el_req);
                const el_resp = tcpExchange(pa, ctx.port, el_req, "\"text_offset\":[0,1,2,3]") catch return;
                defer pa.free(el_resp);
                ctx.stage = "g_no_prompt_lp";
                if (std.mem.indexOf(u8, el_resp, "\"prompt_logprobs\":") != null) return;
                ctx.stage = "g_tokens";
                if (std.mem.indexOf(u8, el_resp, "\"tokens\":[\"b\",\"c\",\"d\",\"h\"]") == null) return;

                // (h) /v1/completions stream=true + logprobs=5 emits legacy completion logprobs on SSE chunks
                ctx.stage = "h_exchange";
                const sl_body = "{\"model\":\"test\",\"stream\":true,\"prompt\":\"hi\",\"max_tokens\":1,\"temperature\":0,\"logprobs\":5}";
                const sl_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ sl_body.len, sl_body }) catch return;
                defer pa.free(sl_req);
                const sl_resp = tcpExchange(pa, ctx.port, sl_req, "\"logprobs\":{\"text_offset\":[0],\"token_logprobs\":[-0.2]") catch return;
                defer pa.free(sl_resp);
                ctx.stage = "h_done";
                if (std.mem.indexOf(u8, sl_resp, "data: [DONE]") == null) return;

                // (i) /v1/completions stream=true + echo=true + logprobs=5 -> HTTP 400
                ctx.stage = "i_exchange";
                const sel_body = "{\"model\":\"test\",\"stream\":true,\"prompt\":\"hi\",\"max_tokens\":1,\"echo\":true,\"logprobs\":5}";
                const sel_req = std.fmt.allocPrint(pa, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ sel_body.len, sel_body }) catch return;
                defer pa.free(sel_req);
                const sel_resp = tcpExchange(pa, ctx.port, sel_req, "400 Bad Request") catch return;
                defer pa.free(sel_resp);
                ctx.stage = "ok";
                ctx.ok = true;
            }
        };
        var cctx = ClientCtx{ .port = srv.bound_port, .stop = stop };
        const th = try std.Thread.spawn(.{}, ClientCtx.run, .{&cctx});
        try srv.run(stop);
        th.join();
        if (!cctx.ok) std.debug.print("loopback failed at stage={s}\n", .{cctx.stage});
        try std.testing.expect(cctx.ok);
        try std.testing.expectEqual(@as(usize, 3), mock.last_pl_len);
        try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, mock.last_pl_tokens[0..3]);
        try std.testing.expectEqual(@as(u32, 5), mock.last_pl_topk);
    }
}
