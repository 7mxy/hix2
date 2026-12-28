//! Opt-in direct-storage async/batched NVMe cold-expert reader foundation (§10B).
//!
//! Complements `src/mem/vpage.zig` (`DirectIoRing`) and `src/mem/ssd_expert_store.zig`
//! (`SsdExpertStore`) without altering default `MoeExpertPager` runtime behavior:
//!   - Page-aligned (`4096 B`) contiguous `AlignedBouncePool` with pin-protected LRU
//!     eviction and zero heap allocations on the hot path.
//!   - Pluggable `BlockIoBackend` interface:
//!       * Linux: `IoUringDirectBackend` (`QD=64..128`, `SINGLE_ISSUER | DEFER_TASKRUN`,
//!         optional `SQPOLL`, `IORING_REGISTER_BUFFERS` / `read_fixed`), degrading cleanly
//!         to `PosixPreadvBackend` (`O_DIRECT` + batched scatter/gather `preadv(2)`) if the
//!         kernel rejects newer setup flags.
//!       * macOS / non-Linux: portable `PosixPreadvBackend` (`F_NOCACHE` + `preadv(2)`).
//!   - Compact 4-bit saturating `ColdHitTable` admission hysteresis (`cold_hits >= 2`
//!     default) so one-off cold misses never thrash warm RAM or hot VRAM.
//!   - `NvmeExpertSlotRing` tying bounce pool, admission filter, bounded in-flight queue
//!     (`MAX_QUEUE_DEPTH = 128`), and `2..4 MiB` sequential scan chunking (`is_scan=true`).

const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");
const vpage = @import("vpage.zig");
const ssd_expert_store = @import("ssd_expert_store.zig");

const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else void;
const IoUringType = if (is_linux) linux.IoUring else void;

pub const DISK_ALIGN: usize = vpage.DISK_ALIGN;
pub const DEFAULT_QUEUE_DEPTH: u16 = 64;
pub const MAX_QUEUE_DEPTH: u16 = 128;
pub const MAX_PREADV_IOV: usize = 64;
pub const FIXED_CHUNK_BYTES: usize = 1024 * 1024 * 1024;
pub const SCAN_CHUNK_BYTES_MIN: usize = 2 * 1024 * 1024;
pub const SCAN_CHUNK_BYTES_MAX: usize = 4 * 1024 * 1024;
pub const COLD_HITS_ADMIT_DEFAULT: u4 = 2;
pub const COLD_HITS_MAX: u4 = 15;

comptime {
    if (DISK_ALIGN != 4096) @compileError("nvme_pager requires 4096 B DISK_ALIGN");
}

pub const BackendKind = enum {
    io_uring_direct,
    io_uring_buffered,
    posix_preadv_direct,
    posix_preadv_buffered,
};

pub const IoUringSetupOpts = struct {
    queue_depth: u16 = DEFAULT_QUEUE_DEPTH,
    single_issuer: bool = true,
    defer_taskrun: bool = true,
    sqpoll: bool = false,
    sqpoll_idle_ms: u32 = 2000,
    prefer_io_uring: bool = true,
};

pub const ExpertKey = struct {
    layer_idx: u16,
    expert_idx: u16,

    pub fn eql(a: ExpertKey, b: ExpertKey) bool {
        return a.layer_idx == b.layer_idx and a.expert_idx == b.expert_idx;
    }
};

pub const ReadReq = struct {
    offset: u64,
    dst: []align(DISK_ALIGN) u8,
    is_scan: bool = false,
    tag: u64 = 0,
};

pub const ReadCompletion = struct {
    tag: u64,
    bytes_read: usize,
    err: ?anyerror = null,
};

pub const BackendStats = struct {
    batches_submitted: u64 = 0,
    reqs_submitted: u64 = 0,
    reqs_completed: u64 = 0,
    bytes_read: u64 = 0,
    preadv_syscalls: u64 = 0,
    uring_fixed_ops: u64 = 0,
    uring_plain_ops: u64 = 0,
    errors: u64 = 0,
};

pub const Error = error{
    UnalignedBuffer,
    UnalignedLength,
    UnalignedOffset,
    BatchTooLarge,
    QueueFull,
    BatchAlreadyInFlight,
    InvalidQueueDepth,
    InvalidSlotConfig,
    AllSlotsPinned,
    SlotOutOfRange,
    SlotInFlight,
    InvalidReadRange,
    UnexpectedEof,
    ReadFailed,
    ShortRead,
};

pub fn validateAlignedRead(ptr: [*]const u8, len: usize, offset: u64) Error!void {
    if ((@intFromPtr(ptr) & (DISK_ALIGN - 1)) != 0) return error.UnalignedBuffer;
    if ((len & (DISK_ALIGN - 1)) != 0) return error.UnalignedLength;
    if ((offset & (DISK_ALIGN - 1)) != 0) return error.UnalignedOffset;
}

pub fn normalizeQueueDepth(requested: u16) Error!u16 {
    if (requested == 0 or requested > MAX_QUEUE_DEPTH) return error.InvalidQueueDepth;
    if (!std.math.isPowerOfTwo(requested)) return error.InvalidQueueDepth;
    return requested;
}

// ---------------------------------------------------------------------------
// Portable Direct / Coalesced `preadv(2)` Scatter-Gather Helper
// ---------------------------------------------------------------------------
fn callPreadvOnce(fd: util.common.Fd, iovs: []const std.posix.iovec, offset: u64) error{ Retry, ReadFailed }!usize {
    if (offset > std.math.maxInt(i64)) return error.ReadFailed;
    if (comptime is_linux) {
        const rc = linux.preadv(fd, iovs.ptr, iovs.len, @intCast(offset));
        return switch (linux.errno(rc)) {
            .SUCCESS => rc,
            .INTR, .AGAIN => error.Retry,
            else => error.ReadFailed,
        };
    } else {
        const rc = std.c.preadv(fd, iovs.ptr, @intCast(iovs.len), @intCast(offset));
        if (rc >= 0) return @intCast(rc);
        return switch (std.c.errno(rc)) {
            .INTR, .AGAIN => error.Retry,
            else => error.ReadFailed,
        };
    }
}

/// Reads the exact total byte span described by `iovs` starting at `base_offset`
/// using batched `preadv(2)` calls, transparently handling `EINTR`, `MAX_PREADV_IOV`
/// chunking, partial reads, and returning `error.UnexpectedEof` on premature EOF.
pub fn preadvExactFd(fd: util.common.Fd, iovs: []const std.posix.iovec, base_offset: u64) !usize {
    if (iovs.len == 0) return 0;

    var cur_off: u64 = base_offset;
    var total_read: usize = 0;
    var iov_idx: usize = 0;
    var within_off: usize = 0;
    var scratch: [MAX_PREADV_IOV]std.posix.iovec = undefined;

    while (iov_idx < iovs.len) {
        var n_vec: usize = 0;
        var expected: usize = 0;
        var scan_idx = iov_idx;
        var scan_off = within_off;
        while (scan_idx < iovs.len and n_vec < MAX_PREADV_IOV) : (scan_idx += 1) {
            const orig = iovs[scan_idx];
            if (orig.len <= scan_off) {
                scan_off = 0;
                continue;
            }
            const rem_len = orig.len - scan_off;
            scratch[n_vec] = .{
                .base = orig.base + scan_off,
                .len = rem_len,
            };
            expected += rem_len;
            n_vec += 1;
            scan_off = 0;
        }
        if (n_vec == 0) break;

        const got = callPreadvOnce(fd, scratch[0..n_vec], cur_off) catch |err| switch (err) {
            error.Retry => continue,
            error.ReadFailed => return error.ReadFailed,
        };
        if (got == 0) return error.UnexpectedEof;

        total_read += got;
        cur_off += got;
        var advance = got;
        while (advance > 0 and iov_idx < iovs.len) {
            const avail = iovs[iov_idx].len - within_off;
            if (advance < avail) {
                within_off += advance;
                advance = 0;
            } else {
                advance -= avail;
                within_off = 0;
                iov_idx += 1;
            }
        }
        if (got == expected and iov_idx >= iovs.len) break;
    }
    return total_read;
}

// ---------------------------------------------------------------------------
// Pluggable Direct-Storage Backend Interface
// ---------------------------------------------------------------------------
pub const BlockIoBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        kind: *const fn (ctx: *anyopaque) BackendKind,
        queueDepth: *const fn (ctx: *anyopaque) u16,
        registerBuffer: *const fn (ctx: *anyopaque, base: [*]u8, total_len: usize) void,
        submitBatch: *const fn (ctx: *anyopaque, fd: util.common.Fd, reqs: []const ReadReq) anyerror!usize,
        waitBatch: *const fn (ctx: *anyopaque, fd: util.common.Fd, reqs: []const ReadReq, pending_count: usize, out: []ReadCompletion) anyerror!usize,
        stats: *const fn (ctx: *anyopaque) BackendStats,
        deinit: *const fn (ctx: *anyopaque) void,
    };

    pub fn kind(self: BlockIoBackend) BackendKind {
        return self.vtable.kind(self.ptr);
    }

    pub fn queueDepth(self: BlockIoBackend) u16 {
        return self.vtable.queueDepth(self.ptr);
    }

    pub fn registerBuffer(self: BlockIoBackend, base: [*]u8, total_len: usize) void {
        self.vtable.registerBuffer(self.ptr, base, total_len);
    }

    pub fn submitBatch(self: BlockIoBackend, fd: util.common.Fd, reqs: []const ReadReq) !usize {
        return self.vtable.submitBatch(self.ptr, fd, reqs);
    }

    pub fn waitBatch(self: BlockIoBackend, fd: util.common.Fd, reqs: []const ReadReq, pending_count: usize, out: []ReadCompletion) !usize {
        return self.vtable.waitBatch(self.ptr, fd, reqs, pending_count, out);
    }

    pub fn stats(self: BlockIoBackend) BackendStats {
        return self.vtable.stats(self.ptr);
    }

    pub fn deinit(self: BlockIoBackend) void {
        self.vtable.deinit(self.ptr);
    }
};

/// Portable `preadv(2)` backend coalescing contiguous aligned `ReadReq` spans into
/// a single scatter/gather syscall (with `O_DIRECT` on Linux / `F_NOCACHE` on macOS).
pub const PosixPreadvBackend = struct {
    direct_io: bool,
    queue_depth: u16,
    strict_alignment: bool,
    completed_buf: [MAX_QUEUE_DEPTH]ReadCompletion = undefined,
    completed_len: usize = 0,
    stats_val: BackendStats = .{},

    pub fn init(direct_io: bool, queue_depth: u16) Error!PosixPreadvBackend {
        const qd = try normalizeQueueDepth(queue_depth);
        return .{
            .direct_io = direct_io,
            .queue_depth = qd,
            .strict_alignment = true,
        };
    }

    pub fn backend(self: *PosixPreadvBackend) BlockIoBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn executeCoalesced(self: *PosixPreadvBackend, fd: util.common.Fd, reqs: []const ReadReq) !usize {
        if (reqs.len == 0) return 0;
        if (reqs.len > self.queue_depth) return error.BatchTooLarge;

        // Validate the entire batch before mutating state or issuing any reads so a
        // rejected request never leaves partial completions retained.
        if (self.strict_alignment) {
            for (reqs) |req| {
                try validateAlignedRead(req.dst.ptr, req.dst.len, req.offset);
            }
        }

        self.completed_len = 0;
        self.stats_val.batches_submitted += 1;
        self.stats_val.reqs_submitted += reqs.len;

        var i: usize = 0;
        var iovs: [MAX_PREADV_IOV]std.posix.iovec = undefined;
        while (i < reqs.len) {
            const run_start_off = reqs[i].offset;
            var expected_end = run_start_off + reqs[i].dst.len;
            var n_vec: usize = 1;
            iovs[0] = .{ .base = reqs[i].dst.ptr, .len = reqs[i].dst.len };

            var j = i + 1;
            while (j < reqs.len and n_vec < MAX_PREADV_IOV) : (j += 1) {
                if (reqs[j].offset != expected_end) break;
                iovs[n_vec] = .{ .base = reqs[j].dst.ptr, .len = reqs[j].dst.len };
                expected_end += reqs[j].dst.len;
                n_vec += 1;
            }

            self.stats_val.preadv_syscalls += 1;
            const run_err: ?anyerror = blk: {
                _ = preadvExactFd(fd, iovs[0..n_vec], run_start_off) catch |err| break :blk err;
                break :blk null;
            };

            for (reqs[i..j]) |r| {
                self.completed_buf[self.completed_len] = .{
                    .tag = r.tag,
                    .bytes_read = if (run_err == null) r.dst.len else 0,
                    .err = run_err,
                };
                self.completed_len += 1;
                if (run_err == null) {
                    self.stats_val.bytes_read += r.dst.len;
                } else {
                    self.stats_val.errors += 1;
                }
            }
            i = j;
        }
        return self.completed_len;
    }

    fn vtKind(ctx: *anyopaque) BackendKind {
        const self: *const PosixPreadvBackend = @ptrCast(@alignCast(ctx));
        return if (self.direct_io) .posix_preadv_direct else .posix_preadv_buffered;
    }

    fn vtQueueDepth(ctx: *anyopaque) u16 {
        const self: *const PosixPreadvBackend = @ptrCast(@alignCast(ctx));
        return self.queue_depth;
    }

    fn vtRegisterBuffer(_: *anyopaque, _: [*]u8, _: usize) void {}

    fn vtSubmitBatch(ctx: *anyopaque, fd: util.common.Fd, reqs: []const ReadReq) anyerror!usize {
        const self: *PosixPreadvBackend = @ptrCast(@alignCast(ctx));
        if (self.completed_len != 0) return error.BatchAlreadyInFlight;
        return self.executeCoalesced(fd, reqs);
    }

    fn vtWaitBatch(ctx: *anyopaque, _: util.common.Fd, _: []const ReadReq, pending_count: usize, out: []ReadCompletion) anyerror!usize {
        const self: *PosixPreadvBackend = @ptrCast(@alignCast(ctx));
        const n = @min(self.completed_len, @min(pending_count, out.len));
        @memcpy(out[0..n], self.completed_buf[0..n]);
        self.stats_val.reqs_completed += n;
        if (n < self.completed_len) {
            const rem = self.completed_len - n;
            std.mem.copyForwards(ReadCompletion, self.completed_buf[0..rem], self.completed_buf[n..self.completed_len]);
            self.completed_len = rem;
        } else {
            self.completed_len = 0;
        }
        return n;
    }

    fn vtStats(ctx: *anyopaque) BackendStats {
        const self: *const PosixPreadvBackend = @ptrCast(@alignCast(ctx));
        return self.stats_val;
    }

    fn vtDeinit(_: *anyopaque) void {}

    const vtable = BlockIoBackend.VTable{
        .kind = vtKind,
        .queueDepth = vtQueueDepth,
        .registerBuffer = vtRegisterBuffer,
        .submitBatch = vtSubmitBatch,
        .waitBatch = vtWaitBatch,
        .stats = vtStats,
        .deinit = vtDeinit,
    };
};

/// Linux `io_uring` `QD=64..128` backend configured with `IORING_SETUP_SINGLE_ISSUER |
/// IORING_SETUP_DEFER_TASKRUN` (and optional `IORING_SETUP_SQPOLL`), automatically
/// falling back to `PosixPreadvBackend` on older kernels or non-Linux platforms.
pub const DirectAsyncBackend = struct {
    allocator: std.mem.Allocator,
    direct_io: bool,
    queue_depth: u16,
    using_io_uring: bool = false,
    ring_flags: u32 = 0,
    ring: ?IoUringType = null,
    reg_iovecs: []std.posix.iovec = &.{},
    buffers_registered: bool = false,
    fallback: PosixPreadvBackend,
    pending_in_flight: usize = 0,
    stats_val: BackendStats = .{},

    pub fn init(allocator: std.mem.Allocator, direct_io: bool, opts: IoUringSetupOpts) Error!DirectAsyncBackend {
        const qd = try normalizeQueueDepth(opts.queue_depth);
        const fb = try PosixPreadvBackend.init(direct_io, qd);
        var self = DirectAsyncBackend{
            .allocator = allocator,
            .direct_io = direct_io,
            .queue_depth = qd,
            .fallback = fb,
        };
        if (comptime is_linux) {
            if (opts.prefer_io_uring) {
                self.tryInitRing(qd, opts);
            }
        }
        return self;
    }

    fn tryInitRing(self: *DirectAsyncBackend, qd: u16, opts: IoUringSetupOpts) void {
        if (comptime !is_linux) return;
        var no_sqpoll: u32 = 0;
        if (opts.single_issuer) no_sqpoll |= linux.IORING_SETUP_SINGLE_ISSUER;
        if (opts.defer_taskrun) no_sqpoll |= linux.IORING_SETUP_DEFER_TASKRUN;
        var modern: u32 = 0;
        if (opts.single_issuer) modern |= linux.IORING_SETUP_SINGLE_ISSUER;
        if (opts.sqpoll) {
            modern |= linux.IORING_SETUP_SQPOLL;
        } else if (opts.defer_taskrun) {
            modern |= linux.IORING_SETUP_DEFER_TASKRUN;
        }
        const candidates = [_]u32{ modern, no_sqpoll, 0 };
        for (candidates) |flags| {
            var params = std.mem.zeroInit(linux.io_uring_params, .{
                .flags = flags,
                .sq_thread_idle = opts.sqpoll_idle_ms,
            });
            if (linux.IoUring.init_params(qd, &params)) |r| {
                self.ring = r;
                self.ring_flags = flags;
                self.using_io_uring = true;
                return;
            } else |_| {}
        }
    }

    pub fn deinit(self: *DirectAsyncBackend) void {
        if (comptime is_linux) {
            if (self.ring) |*r| {
                if (self.buffers_registered) {
                    r.unregister_buffers() catch {};
                    self.buffers_registered = false;
                }
                r.deinit();
                self.ring = null;
            }
        }
        if (self.reg_iovecs.len > 0) {
            self.allocator.free(self.reg_iovecs);
            self.reg_iovecs = &.{};
        }
        self.using_io_uring = false;
    }

    pub fn backend(self: *DirectAsyncBackend) BlockIoBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub fn registerBuffer(self: *DirectAsyncBackend, base: [*]u8, total_len: usize) void {
        if (comptime !is_linux) return;
        const r = &(self.ring orelse return);
        if (total_len == 0 or ((@intFromPtr(base) | total_len) & (DISK_ALIGN - 1)) != 0) return;

        if (self.buffers_registered) {
            r.unregister_buffers() catch {};
            self.buffers_registered = false;
        }
        if (self.reg_iovecs.len > 0) {
            self.allocator.free(self.reg_iovecs);
            self.reg_iovecs = &.{};
        }

        const n_chunks = (total_len + FIXED_CHUNK_BYTES - 1) / FIXED_CHUNK_BYTES;
        const iovs = self.allocator.alloc(std.posix.iovec, n_chunks) catch return;
        var pos: usize = 0;
        for (0..n_chunks) |i| {
            const take = @min(total_len - pos, FIXED_CHUNK_BYTES);
            iovs[i] = .{ .base = base + pos, .len = take };
            pos += take;
        }
        r.register_buffers(iovs) catch {
            self.allocator.free(iovs);
            return;
        };
        self.reg_iovecs = iovs;
        self.buffers_registered = true;
    }

    fn findRegisteredChunk(self: *const DirectAsyncBackend, ptr: [*]const u8, len: usize) ?u16 {
        if (!self.buffers_registered or len == 0) return null;
        const addr = @intFromPtr(ptr);
        const end = addr +% len;
        if (end < addr) return null;
        for (self.reg_iovecs, 0..) |iov, idx| {
            const c_start = @intFromPtr(iov.base);
            const c_end = c_start + iov.len;
            if (addr >= c_start and end <= c_end) return @intCast(idx);
        }
        return null;
    }

    fn vtKind(ctx: *anyopaque) BackendKind {
        const self: *const DirectAsyncBackend = @ptrCast(@alignCast(ctx));
        if (self.using_io_uring) {
            return if (self.direct_io) .io_uring_direct else .io_uring_buffered;
        }
        return if (self.direct_io) .posix_preadv_direct else .posix_preadv_buffered;
    }

    fn vtQueueDepth(ctx: *anyopaque) u16 {
        const self: *const DirectAsyncBackend = @ptrCast(@alignCast(ctx));
        return self.queue_depth;
    }

    fn vtRegisterBuffer(ctx: *anyopaque, base: [*]u8, total_len: usize) void {
        const self: *DirectAsyncBackend = @ptrCast(@alignCast(ctx));
        self.registerBuffer(base, total_len);
    }

    fn vtSubmitBatch(ctx: *anyopaque, fd: util.common.Fd, reqs: []const ReadReq) anyerror!usize {
        const self: *DirectAsyncBackend = @ptrCast(@alignCast(ctx));
        if (reqs.len == 0) return 0;
        if (reqs.len > self.queue_depth) return error.BatchTooLarge;
        if (comptime !is_linux) {
            return self.fallback.executeCoalesced(fd, reqs);
        } else {
            const r = &(self.ring orelse return self.fallback.executeCoalesced(fd, reqs));
            if (self.pending_in_flight != 0) return error.BatchAlreadyInFlight;
            for (reqs) |req| {
                try validateAlignedRead(req.dst.ptr, req.dst.len, req.offset);
            }
            for (reqs, 0..) |req, idx| {
                if (self.findRegisteredChunk(req.dst.ptr, req.dst.len)) |buf_idx| {
                    var iov = std.posix.iovec{ .base = req.dst.ptr, .len = req.dst.len };
                    _ = try r.read_fixed(@intCast(idx), fd, &iov, req.offset, buf_idx);
                    self.stats_val.uring_fixed_ops += 1;
                } else {
                    _ = try r.read(@intCast(idx), fd, .{ .buffer = req.dst }, req.offset);
                    self.stats_val.uring_plain_ops += 1;
                }
            }
            _ = try r.submit();
            self.pending_in_flight = reqs.len;
            self.stats_val.batches_submitted += 1;
            self.stats_val.reqs_submitted += reqs.len;
            return reqs.len;
        }
    }

    fn vtWaitBatch(ctx: *anyopaque, fd: util.common.Fd, reqs: []const ReadReq, pending_count: usize, out: []ReadCompletion) anyerror!usize {
        const self: *DirectAsyncBackend = @ptrCast(@alignCast(ctx));
        if (pending_count == 0) return 0;
        if (comptime !is_linux) {
            return PosixPreadvBackend.vtWaitBatch(&self.fallback, fd, reqs, pending_count, out);
        } else {
            const r = &(self.ring orelse return PosixPreadvBackend.vtWaitBatch(&self.fallback, fd, reqs, pending_count, out));
            var cqes: [MAX_QUEUE_DEPTH]linux.io_uring_cqe = undefined;
            var done: usize = 0;
            while (done < pending_count and done < out.len) {
                const want = @min(pending_count - done, out.len - done);
                const n = try r.copy_cqes(cqes[0..@min(want, MAX_QUEUE_DEPTH)], 1);
                for (cqes[0..n]) |cqe| {
                    const idx: usize = @intCast(cqe.user_data);
                    const req = reqs[idx];
                    if (cqe.res < 0) {
                        const e: linux.E = @fromBackingInt(@intCast(@as(u16, @intCast(-cqe.res))));
                        if (e == .INTR or e == .AGAIN) {
                            util.common.preadExactFd(fd, req.dst, req.offset) catch |err| {
                                self.stats_val.errors += 1;
                                out[done] = .{ .tag = req.tag, .bytes_read = 0, .err = err };
                                done += 1;
                                continue;
                            };
                            self.stats_val.bytes_read += req.dst.len;
                            out[done] = .{ .tag = req.tag, .bytes_read = req.dst.len, .err = null };
                        } else {
                            self.stats_val.errors += 1;
                            out[done] = .{ .tag = req.tag, .bytes_read = 0, .err = error.ReadFailed };
                        }
                    } else {
                        const got: usize = @intCast(cqe.res);
                        if (got == 0 and req.dst.len > 0) {
                            self.stats_val.errors += 1;
                            out[done] = .{ .tag = req.tag, .bytes_read = 0, .err = error.UnexpectedEof };
                        } else if (got < req.dst.len) {
                            util.common.preadExactFd(fd, req.dst[got..], req.offset + got) catch |err| {
                                self.stats_val.errors += 1;
                                out[done] = .{ .tag = req.tag, .bytes_read = got, .err = err };
                                done += 1;
                                continue;
                            };
                            self.stats_val.bytes_read += req.dst.len;
                            out[done] = .{ .tag = req.tag, .bytes_read = req.dst.len, .err = null };
                        } else {
                            self.stats_val.bytes_read += got;
                            out[done] = .{ .tag = req.tag, .bytes_read = got, .err = null };
                        }
                    }
                    done += 1;
                }
            }
            self.pending_in_flight -|= done;
            self.stats_val.reqs_completed += done;
            return done;
        }
    }

    fn vtStats(ctx: *anyopaque) BackendStats {
        const self: *const DirectAsyncBackend = @ptrCast(@alignCast(ctx));
        return if (self.using_io_uring) self.stats_val else self.fallback.stats_val;
    }

    fn vtDeinit(ctx: *anyopaque) void {
        const self: *DirectAsyncBackend = @ptrCast(@alignCast(ctx));
        self.deinit();
    }

    const vtable = BlockIoBackend.VTable{
        .kind = vtKind,
        .queueDepth = vtQueueDepth,
        .registerBuffer = vtRegisterBuffer,
        .submitBatch = vtSubmitBatch,
        .waitBatch = vtWaitBatch,
        .stats = vtStats,
        .deinit = vtDeinit,
    };
};

// ---------------------------------------------------------------------------
// Page-Aligned Bounce Buffer Pool with Pin-Protected Deterministic LRU
// ---------------------------------------------------------------------------
pub const BouncePoolStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    pinned_rejections: u64 = 0,
    bytes_allocated: usize = 0,
};

pub const AlignedBouncePool = struct {
    pub const SlotMeta = struct {
        valid: bool = false,
        in_flight: bool = false,
        pin_count: u32 = 0,
        key: ExpertKey = .{ .layer_idx = 0, .expert_idx = 0 },
        storage_id: u64 = 0,
        offset: u64 = 0,
        lru_tick: u64 = 0,
    };

    pub const AcquireResult = struct {
        slot_idx: u32,
        hit: bool,
        in_flight: bool = false,
        buf: []align(DISK_ALIGN) u8,
    };

    allocator: std.mem.Allocator,
    backing: []align(DISK_ALIGN) u8,
    slots: []SlotMeta,
    slot_bytes: usize,
    tick: u64 = 0,
    stats: BouncePoolStats = .{},

    pub fn init(allocator: std.mem.Allocator, num_slots: usize, raw_slot_bytes: usize) !AlignedBouncePool {
        if (num_slots == 0 or raw_slot_bytes == 0) return error.InvalidSlotConfig;
        const slot_bytes = vpage.alignDiskSize(raw_slot_bytes);
        const total = std.math.mul(usize, num_slots, slot_bytes) catch return error.InvalidSlotConfig;
        const backing = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), total);
        errdefer allocator.free(backing);
        const slots = try allocator.alloc(SlotMeta, num_slots);
        @memset(slots, .{});
        return .{
            .allocator = allocator,
            .backing = backing,
            .slots = slots,
            .slot_bytes = slot_bytes,
            .stats = .{ .bytes_allocated = total },
        };
    }

    pub fn deinit(self: *AlignedBouncePool) void {
        if (self.backing.len > 0) self.allocator.free(self.backing);
        if (self.slots.len > 0) self.allocator.free(self.slots);
        self.* = .{
            .allocator = self.allocator,
            .backing = &.{},
            .slots = &.{},
            .slot_bytes = 0,
        };
    }

    pub fn slotSlice(self: *AlignedBouncePool, slot_idx: u32) Error![]align(DISK_ALIGN) u8 {
        if (slot_idx >= self.slots.len) return error.SlotOutOfRange;
        const off = @as(usize, slot_idx) * self.slot_bytes;
        return @alignCast(self.backing[off .. off + self.slot_bytes]);
    }

    /// Acquires a bounce slot for `key` under default storage/offset `(0, 0)`.
    pub fn acquireForRead(self: *AlignedBouncePool, key: ExpertKey, is_scan: bool) Error!AcquireResult {
        return self.acquireForReadAt(key, 0, 0, is_scan);
    }

    /// Acquires a bounce slot keyed by `(key, storage_id, offset)`.
    /// Matches valid ready entries (`hit=true`) as well as already in-flight entries
    /// (`hit=false, in_flight=true`) so duplicate requests in a batch coalesce onto one
    /// slot and one disk read. On miss, evicts the least-recently-used unpinned idle slot.
    pub fn acquireForReadAt(
        self: *AlignedBouncePool,
        key: ExpertKey,
        storage_id: u64,
        offset: u64,
        is_scan: bool,
    ) Error!AcquireResult {
        for (self.slots, 0..) |*s, idx| {
            if ((s.valid or s.in_flight) and s.key.eql(key) and s.storage_id == storage_id and s.offset == offset) {
                if (s.valid) self.stats.hits += 1;
                if (!is_scan) {
                    self.tick += 1;
                    s.lru_tick = self.tick;
                }
                s.pin_count += 1;
                return .{
                    .slot_idx = @intCast(idx),
                    .hit = s.valid,
                    .in_flight = s.in_flight,
                    .buf = try self.slotSlice(@intCast(idx)),
                };
            }
        }

        // Prefer an empty slot first; otherwise pick the oldest unpinned, idle slot.
        var victim: ?usize = null;
        var oldest_tick: u64 = std.math.maxInt(u64);
        for (self.slots, 0..) |s, idx| {
            if (!s.valid and !s.in_flight and s.pin_count == 0) {
                victim = idx;
                break;
            }
            if (s.pin_count == 0 and !s.in_flight and s.lru_tick < oldest_tick) {
                oldest_tick = s.lru_tick;
                victim = idx;
            }
        }
        const vi = victim orelse {
            self.stats.pinned_rejections += 1;
            return error.AllSlotsPinned;
        };
        const slot = &self.slots[vi];
        if (slot.valid) self.stats.evictions += 1;
        self.stats.misses += 1;
        self.tick += 1;
        slot.* = .{
            .valid = false,
            .in_flight = true,
            .pin_count = 1,
            .key = key,
            .storage_id = storage_id,
            .offset = offset,
            .lru_tick = if (is_scan) 0 else self.tick,
        };
        return .{
            .slot_idx = @intCast(vi),
            .hit = false,
            .in_flight = false,
            .buf = try self.slotSlice(@intCast(vi)),
        };
    }

    pub fn markReady(self: *AlignedBouncePool, slot_idx: u32) Error!void {
        if (slot_idx >= self.slots.len) return error.SlotOutOfRange;
        self.slots[slot_idx].in_flight = false;
        self.slots[slot_idx].valid = true;
    }

    pub fn markFailed(self: *AlignedBouncePool, slot_idx: u32) Error!void {
        if (slot_idx >= self.slots.len) return error.SlotOutOfRange;
        self.slots[slot_idx].in_flight = false;
        self.slots[slot_idx].valid = false;
    }

    pub fn unpin(self: *AlignedBouncePool, slot_idx: u32) Error!void {
        if (slot_idx >= self.slots.len) return error.SlotOutOfRange;
        if (self.slots[slot_idx].pin_count > 0) self.slots[slot_idx].pin_count -= 1;
    }

    pub fn invalidate(self: *AlignedBouncePool, slot_idx: u32) Error!void {
        if (slot_idx >= self.slots.len) return error.SlotOutOfRange;
        if (self.slots[slot_idx].in_flight) return error.SlotInFlight;
        // Preserve active pin_count so callers still holding this buffer cannot have it
        // evicted/overwritten until every pin is released.
        self.slots[slot_idx].valid = false;
        self.slots[slot_idx].lru_tick = 0;
    }

    /// Invalidates all non-in-flight entries while preserving any active pins.
    pub fn invalidateAllIdle(self: *AlignedBouncePool) void {
        for (self.slots) |*s| {
            if (!s.in_flight) {
                s.valid = false;
                s.lru_tick = 0;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 4-Bit Saturating Cold-Hit Admission Hysteresis (§10B Phase 2)
// ---------------------------------------------------------------------------
pub const ColdHitTable = struct {
    allocator: std.mem.Allocator,
    nibbles: []u8,
    num_layers: usize,
    num_experts: usize,
    admit_threshold: u4,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize, num_experts: usize, admit_threshold: u4) !ColdHitTable {
        if (num_layers == 0 or num_experts == 0) return error.InvalidSlotConfig;
        const count = std.math.mul(usize, num_layers, num_experts) catch return error.InvalidSlotConfig;
        const bytes = (count + 1) / 2;
        const nibbles = try allocator.alloc(u8, bytes);
        @memset(nibbles, 0);
        return .{
            .allocator = allocator,
            .nibbles = nibbles,
            .num_layers = num_layers,
            .num_experts = num_experts,
            .admit_threshold = @max(@as(u4, 1), admit_threshold),
        };
    }

    pub fn deinit(self: *ColdHitTable) void {
        if (self.nibbles.len > 0) self.allocator.free(self.nibbles);
        self.* = .{
            .allocator = self.allocator,
            .nibbles = &.{},
            .num_layers = 0,
            .num_experts = 0,
            .admit_threshold = COLD_HITS_ADMIT_DEFAULT,
        };
    }

    fn flatIdx(self: *const ColdHitTable, key: ExpertKey) ?usize {
        if (key.layer_idx >= self.num_layers or key.expert_idx >= self.num_experts) return null;
        return @as(usize, key.layer_idx) * self.num_experts + @as(usize, key.expert_idx);
    }

    pub fn get(self: *const ColdHitTable, key: ExpertKey) u4 {
        const idx = self.flatIdx(key) orelse return 0;
        const byte = self.nibbles[idx >> 1];
        return if ((idx & 1) == 0) @truncate(byte & 0x0F) else @truncate(byte >> 4);
    }

    fn set(self: *ColdHitTable, key: ExpertKey, val: u4) void {
        const idx = self.flatIdx(key) orelse return;
        const b = &self.nibbles[idx >> 1];
        if ((idx & 1) == 0) {
            b.* = (b.* & 0xF0) | @as(u8, val);
        } else {
            b.* = (b.* & 0x0F) | (@as(u8, val) << 4);
        }
    }

    /// Records a cold SSD miss and returns `true` iff the saturating 4-bit counter
    /// meets or exceeds `admit_threshold` (preventing 1-hit scan thrashing).
    pub fn recordMiss(self: *ColdHitTable, key: ExpertKey) bool {
        if (self.flatIdx(key) == null) return false;
        const cur = self.get(key);
        const next: u4 = if (cur < COLD_HITS_MAX) cur + 1 else COLD_HITS_MAX;
        self.set(key, next);
        return next >= self.admit_threshold;
    }

    pub fn reset(self: *ColdHitTable, key: ExpertKey) void {
        self.set(key, 0);
    }

    /// Halves all 4-bit counters in place to adapt to workload phase shifts.
    pub fn decayAll(self: *ColdHitTable) void {
        for (self.nibbles) |*b| {
            const lo = (b.* & 0x0F) >> 1;
            const hi = ((b.* >> 4) & 0x0F) >> 1;
            b.* = lo | (hi << 4);
        }
    }
};

// ---------------------------------------------------------------------------
// Sequential Bulk Scan Chunking (§10B Phase 3, 2–4 MiB Aligned Spans)
// ---------------------------------------------------------------------------
pub const ScanSpan = struct {
    offset: u64,
    len: usize,
};

/// Splits a sequential bulk read into 4 KiB-aligned streaming spans clamped to
/// `[SCAN_CHUNK_BYTES_MIN, SCAN_CHUNK_BYTES_MAX]` (or the remaining tail length).
pub fn planSequentialScan(base_offset: u64, total_bytes: usize, chunk_bytes: usize, out: []ScanSpan) Error!usize {
    if ((base_offset & (DISK_ALIGN - 1)) != 0) return error.UnalignedOffset;
    if ((total_bytes & (DISK_ALIGN - 1)) != 0) return error.UnalignedLength;
    if (total_bytes == 0) return 0;
    const clamped = std.math.clamp(
        vpage.alignDiskSize(chunk_bytes),
        SCAN_CHUNK_BYTES_MIN,
        SCAN_CHUNK_BYTES_MAX,
    );
    var pos: usize = 0;
    var count: usize = 0;
    while (pos < total_bytes) {
        if (count >= out.len) return error.QueueFull;
        const take = @min(total_bytes - pos, clamped);
        out[count] = .{ .offset = base_offset + pos, .len = take };
        pos += take;
        count += 1;
    }
    return count;
}

// ---------------------------------------------------------------------------
// High-Level Cold-Expert Slot Ring (Pluggable Backend + Bounce Pool + Hysteresis)
// ---------------------------------------------------------------------------
pub const ExpertLoadReq = struct {
    key: ExpertKey,
    offset: u64,
    is_scan: bool = false,
};

pub const ExpertLoadEvent = struct {
    key: ExpertKey,
    slot_idx: u32,
    hit: bool,
    admit_recommended: bool,
    bytes_read: usize,
    err: ?anyerror = null,
};

pub const NvmeExpertSlotRing = struct {
    const PendingWaiter = struct {
        req_idx: u16,
        admit: bool,
    };

    backend: BlockIoBackend,
    pool: AlignedBouncePool,
    cold_hits: ColdHitTable,
    pending_reqs: [MAX_QUEUE_DEPTH]ReadReq = undefined,
    pending_slots: [MAX_QUEUE_DEPTH]u32 = undefined,
    pending_keys: [MAX_QUEUE_DEPTH]ExpertKey = undefined,
    pending_admit: [MAX_QUEUE_DEPTH]bool = undefined,
    pending_waiters: [MAX_QUEUE_DEPTH]PendingWaiter = undefined,
    pending_count: usize = 0,
    pending_waiter_count: usize = 0,
    backend_pending: usize = 0,
    bound_fd: ?util.common.Fd = null,
    mapping_epoch: u64 = 1,
    cache_hits: u64 = 0,
    disk_reads: u64 = 0,
    coalesced_dups: u64 = 0,

    pub fn init(
        io_backend: BlockIoBackend,
        pool: AlignedBouncePool,
        cold_hits: ColdHitTable,
    ) NvmeExpertSlotRing {
        io_backend.registerBuffer(pool.backing.ptr, pool.backing.len);
        return .{
            .backend = io_backend,
            .pool = pool,
            .cold_hits = cold_hits,
        };
    }

    pub fn deinit(self: *NvmeExpertSlotRing) void {
        self.backend.deinit();
        self.pool.deinit();
        self.cold_hits.deinit();
    }

    /// Rotates the ring's storage mapping identity (call when reopening a backing file
    /// that might reuse the same OS `fd` integer) and invalidates idle cached slots.
    pub fn rebindMapping(self: *NvmeExpertSlotRing) void {
        self.mapping_epoch +%= 1;
        if (self.mapping_epoch == 0) self.mapping_epoch = 1;
        self.bound_fd = null;
        self.pool.invalidateAllIdle();
    }

    fn currentStorageId(self: *NvmeExpertSlotRing, fd: util.common.Fd) u64 {
        if (self.bound_fd == null or self.bound_fd.? != fd) {
            if (self.bound_fd != null) {
                self.mapping_epoch +%= 1;
                if (self.mapping_epoch == 0) self.mapping_epoch = 1;
                self.pool.invalidateAllIdle();
            }
            self.bound_fd = fd;
        }
        const fd_bits: u64 = @bitCast(@as(i64, fd));
        return util.common.splitmix64Mix(self.mapping_epoch ^ (fd_bits *% 0x9E37_79B9_7F4A_7C15));
    }

    /// Acquires bounce slots for `reqs`, emits immediate cache-hit events into `out_hits`,
    /// coalesces duplicate in-flight `(key, storage_id, offset)` misses onto a single disk
    /// read, and submits all unique misses in one batched backend call. Returns `{ hits, submitted }`.
    pub fn submitLoads(
        self: *NvmeExpertSlotRing,
        fd: util.common.Fd,
        reqs: []const ExpertLoadReq,
        out_hits: []ExpertLoadEvent,
    ) !struct { hits: usize, submitted: usize } {
        if (self.pending_count != 0) return error.BatchAlreadyInFlight;
        if (reqs.len > self.backend.queueDepth()) return error.BatchTooLarge;

        // Pre-validate every offset before mutating pool/mapping state.
        for (reqs) |r| {
            if ((r.offset & (DISK_ALIGN - 1)) != 0) return error.UnalignedOffset;
        }

        const storage_id = self.currentStorageId(fd);

        var hit_count: usize = 0;
        var miss_count: usize = 0;
        var waiter_count: usize = 0;
        errdefer {
            for (0..waiter_count) |wi| {
                const req_idx = self.pending_waiters[wi].req_idx;
                self.pool.unpin(self.pending_slots[req_idx]) catch {};
            }
            for (0..miss_count) |k| {
                self.pool.markFailed(self.pending_slots[k]) catch {};
            }
            for (0..hit_count) |k| {
                self.pool.unpin(out_hits[k].slot_idx) catch {};
            }
        }

        for (reqs) |r| {
            const acq = try self.pool.acquireForReadAt(r.key, storage_id, r.offset, r.is_scan);
            if (acq.hit) {
                if (hit_count >= out_hits.len) {
                    try self.pool.unpin(acq.slot_idx);
                    return error.QueueFull;
                }
                self.cache_hits += 1;
                out_hits[hit_count] = .{
                    .key = r.key,
                    .slot_idx = acq.slot_idx,
                    .hit = true,
                    .admit_recommended = true,
                    .bytes_read = self.pool.slot_bytes,
                };
                hit_count += 1;
            } else if (acq.in_flight) {
                // Coalesce duplicate in-flight key onto the already-queued backend read.
                var found_idx: ?usize = null;
                for (0..miss_count) |mi| {
                    if (self.pending_slots[mi] == acq.slot_idx) {
                        found_idx = mi;
                        break;
                    }
                }
                const mi = found_idx orelse {
                    try self.pool.unpin(acq.slot_idx);
                    return error.SlotInFlight;
                };
                if (waiter_count >= self.pending_waiters.len) {
                    try self.pool.unpin(acq.slot_idx);
                    return error.QueueFull;
                }
                self.coalesced_dups += 1;
                self.pending_waiters[waiter_count] = .{
                    .req_idx = @intCast(mi),
                    .admit = self.pending_admit[mi],
                };
                waiter_count += 1;
            } else {
                if (waiter_count >= self.pending_waiters.len) {
                    try self.pool.markFailed(acq.slot_idx);
                    try self.pool.unpin(acq.slot_idx);
                    return error.QueueFull;
                }
                const admit = self.cold_hits.recordMiss(r.key);
                self.pending_reqs[miss_count] = .{
                    .offset = r.offset,
                    .dst = acq.buf,
                    .is_scan = r.is_scan,
                    .tag = @intCast(miss_count),
                };
                self.pending_slots[miss_count] = acq.slot_idx;
                self.pending_keys[miss_count] = r.key;
                self.pending_admit[miss_count] = admit;
                self.pending_waiters[waiter_count] = .{
                    .req_idx = @intCast(miss_count),
                    .admit = admit,
                };
                miss_count += 1;
                waiter_count += 1;
            }
        }

        if (miss_count > 0) {
            const pend = try self.backend.submitBatch(fd, self.pending_reqs[0..miss_count]);
            self.pending_count = miss_count;
            self.pending_waiter_count = waiter_count;
            self.backend_pending = pend;
            self.disk_reads += miss_count;
        }
        return .{ .hits = hit_count, .submitted = miss_count };
    }

    /// Reaps all pending miss completions and transitions bounce slots to ready/failed,
    /// emitting one event per waiter (including coalesced duplicate keys in the batch).
    /// Callers must call `pool.unpin(ev.slot_idx)` after consuming each event's buffer.
    pub fn reapLoads(self: *NvmeExpertSlotRing, fd: util.common.Fd, out_events: []ExpertLoadEvent) !usize {
        if (self.pending_count == 0) return 0;
        if (out_events.len < self.pending_waiter_count) return error.QueueFull;

        var comps: [MAX_QUEUE_DEPTH]ReadCompletion = undefined;
        const done = try self.backend.waitBatch(
            fd,
            self.pending_reqs[0..self.pending_count],
            self.backend_pending,
            comps[0..self.pending_count],
        );
        var out_n: usize = 0;
        for (comps[0..done]) |c| {
            const idx: usize = @intCast(c.tag);
            const slot_idx = self.pending_slots[idx];
            if (c.err == null) {
                try self.pool.markReady(slot_idx);
            } else {
                try self.pool.markFailed(slot_idx);
            }
            for (self.pending_waiters[0..self.pending_waiter_count]) |w| {
                if (w.req_idx != idx) continue;
                out_events[out_n] = .{
                    .key = self.pending_keys[idx],
                    .slot_idx = slot_idx,
                    .hit = false,
                    .admit_recommended = w.admit,
                    .bytes_read = c.bytes_read,
                    .err = c.err,
                };
                out_n += 1;
            }
        }
        self.pending_count = 0;
        self.pending_waiter_count = 0;
        self.backend_pending = 0;
        return out_n;
    }
};

// ---------------------------------------------------------------------------
// 3-Tier VRAM -> RAM -> NVMe Offload Planning & CLI Dir Resolution (§10B)
// ---------------------------------------------------------------------------
pub const TieredOffloadConfig = struct {
    nvme_dir: []const u8,
    total_experts: usize,
    expert_bytes: usize,
    vram_budget_bytes: usize,
    ram_budget_bytes: usize,
    bounce_slots: usize = 8,
    queue_depth: u16 = DEFAULT_QUEUE_DEPTH,
    admit_threshold: u4 = COLD_HITS_ADMIT_DEFAULT,
    scan_chunk_bytes: usize = SCAN_CHUNK_BYTES_MIN,
};

pub const TieredOffloadPlan = struct {
    nvme_dir: []const u8,
    slot_bytes: usize,
    vram_slots: usize,
    ram_slots: usize,
    nvme_cold_experts: usize,
    nvme_bounce_slots: usize,
    bounce_bytes: usize,
    queue_depth: u16,
    admit_threshold: u4,
    scan_chunk_bytes: usize,

    pub fn usesNvmeTier(self: TieredOffloadPlan) bool {
        return self.nvme_cold_experts > 0;
    }
};

/// Reconciles legacy `--moe-ssd-cache` and `--nvme-offload` into a single NVMe
/// cold-expert directory. Returns `null` when both are unset (zero behavior change).
pub fn resolveNvmeDir(
    moe_ssd_cache: ?[]const u8,
    nvme_offload_dir: ?[]const u8,
) error{ InvalidArgs, ConflictingNvmeOffloadDirs }!?[]const u8 {
    if (moe_ssd_cache == null and nvme_offload_dir == null) return null;
    const norm = struct {
        fn clean(raw: []const u8) error{InvalidArgs}![]const u8 {
            if (raw.len == 0) return error.InvalidArgs;
            const trimmed = std.mem.trimEnd(u8, raw, "/");
            return if (trimmed.len > 0) trimmed else "/";
        }
    }.clean;
    const a = if (moe_ssd_cache) |s| try norm(s) else null;
    const b = if (nvme_offload_dir) |s| try norm(s) else null;
    if (a != null and b != null) {
        if (!std.mem.eql(u8, a.?, b.?)) return error.ConflictingNvmeOffloadDirs;
        return a;
    }
    return a orelse b;
}

/// Computes a deterministic 3-tier `VRAM -> RAM -> NVMe` expert capacity plan with
/// 4 KiB-aligned slab sizing, bounded bounce ring, and validated queue depth.
pub fn planThreeTierOffload(cfg: TieredOffloadConfig) (Error || error{InvalidArgs})!TieredOffloadPlan {
    if (cfg.nvme_dir.len == 0 or cfg.total_experts == 0 or cfg.expert_bytes == 0 or cfg.bounce_slots == 0) {
        return error.InvalidArgs;
    }
    const qd = try normalizeQueueDepth(cfg.queue_depth);
    const slot_bytes = vpage.alignDiskSize(cfg.expert_bytes);
    const vram_slots = @min(cfg.total_experts, cfg.vram_budget_bytes / slot_bytes);
    const rem_after_vram = cfg.total_experts - vram_slots;
    const ram_slots = @min(rem_after_vram, cfg.ram_budget_bytes / slot_bytes);
    const nvme_cold = rem_after_vram - ram_slots;
    const bounce_bytes = std.math.mul(usize, cfg.bounce_slots, slot_bytes) catch return error.InvalidSlotConfig;
    const scan_chunk = std.math.clamp(
        vpage.alignDiskSize(cfg.scan_chunk_bytes),
        SCAN_CHUNK_BYTES_MIN,
        SCAN_CHUNK_BYTES_MAX,
    );
    return .{
        .nvme_dir = cfg.nvme_dir,
        .slot_bytes = slot_bytes,
        .vram_slots = vram_slots,
        .ram_slots = ram_slots,
        .nvme_cold_experts = nvme_cold,
        .nvme_bounce_slots = cfg.bounce_slots,
        .bounce_bytes = bounce_bytes,
        .queue_depth = qd,
        .admit_threshold = @max(@as(u4, 1), cfg.admit_threshold),
        .scan_chunk_bytes = scan_chunk,
    };
}

// ---------------------------------------------------------------------------
// Host Unit Tests (portable macOS/Linux, leak-free std.testing.allocator)
// ---------------------------------------------------------------------------
fn writeTestFile(allocator: std.mem.Allocator, prefix: []const u8, payload: []const u8) !struct {
    dir: []u8,
    path_z: [:0]u8,
    fd: util.common.Fd,
    direct: bool,
} {
    const dir = try util.common.createPrivateTmpDir(allocator, prefix);
    errdefer {
        const dz = allocator.dupeSentinel(u8, dir, 0) catch null;
        if (dz) |z| {
            defer allocator.free(z);
            util.common.rmdirZ(z.ptr);
        }
        allocator.free(dir);
    }
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/experts.bin", .{dir}, 0);
    errdefer allocator.free(path_z);

    const wf = try vpage.openDirectOrBuffered(path_z.ptr);
    try util.common.pwriteExactFd(wf.fd, payload, 0);
    util.common.closeFd(wf.fd);

    const rf = try ssd_expert_store.openSlabReadOnlyDirectOrBuffered(path_z.ptr);
    return .{ .dir = dir, .path_z = path_z, .fd = rf.fd, .direct = rf.direct };
}

fn cleanupTestFile(allocator: std.mem.Allocator, dir: []u8, path_z: [:0]u8, fd: util.common.Fd) void {
    util.common.closeFd(fd);
    util.common.unlinkZ(path_z.ptr);
    allocator.free(path_z);
    if (allocator.dupeSentinel(u8, dir, 0)) |dz| {
        defer allocator.free(dz);
        util.common.rmdirZ(dz.ptr);
    } else |_| {}
    allocator.free(dir);
}

test "PosixPreadvBackend coalesces contiguous aligned reads and handles EOF/alignment errors" {
    const allocator = std.testing.allocator;
    const slot_sz = DISK_ALIGN * 2; // 8 KiB
    const n_experts = 4;
    const file_buf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz * n_experts);
    defer allocator.free(file_buf);
    for (0..n_experts) |e| {
        @memset(file_buf[e * slot_sz .. (e + 1) * slot_sz], @intCast(0x20 + e));
    }

    const tf = try writeTestFile(allocator, "hix2_nvme_preadv", file_buf);
    defer cleanupTestFile(allocator, tf.dir, tf.path_z, tf.fd);

    var p_be = try PosixPreadvBackend.init(tf.direct, 64);
    const be = p_be.backend();

    const b0 = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz);
    defer allocator.free(b0);
    const b1 = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz);
    defer allocator.free(b1);
    const b3 = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz);
    defer allocator.free(b3);

    // Experts 0+1 are contiguous (1 preadv), expert 3 is disjoint (2nd preadv).
    const reqs = [_]ReadReq{
        .{ .offset = 0, .dst = b0, .tag = 10 },
        .{ .offset = slot_sz, .dst = b1, .tag = 11 },
        .{ .offset = 3 * slot_sz, .dst = b3, .tag = 13 },
    };
    const pend = try be.submitBatch(tf.fd, &reqs);
    var comps: [3]ReadCompletion = undefined;
    const done = try be.waitBatch(tf.fd, &reqs, pend, &comps);
    try std.testing.expectEqual(@as(usize, 3), done);
    try std.testing.expectEqual(@as(u64, 2), be.stats().preadv_syscalls);
    for (comps) |c| {
        try std.testing.expect(c.err == null);
        try std.testing.expectEqual(slot_sz, c.bytes_read);
    }
    try std.testing.expectEqualSlices(u8, file_buf[0..slot_sz], b0);
    try std.testing.expectEqualSlices(u8, file_buf[slot_sz .. 2 * slot_sz], b1);
    try std.testing.expectEqualSlices(u8, file_buf[3 * slot_sz .. 4 * slot_sz], b3);

    // Unaligned offset rejected cleanly.
    const bad_off = [_]ReadReq{.{ .offset = 128, .dst = b0, .tag = 99 }};
    try std.testing.expectError(error.UnalignedOffset, be.submitBatch(tf.fd, &bad_off));

    // Past-EOF read reports error.UnexpectedEof without corrupting stats.
    const eof_req = [_]ReadReq{.{ .offset = 8 * slot_sz, .dst = b0, .tag = 77 }};
    const eof_pend = try be.submitBatch(tf.fd, &eof_req);
    var eof_comp: [1]ReadCompletion = undefined;
    _ = try be.waitBatch(tf.fd, &eof_req, eof_pend, &eof_comp);
    try std.testing.expectEqual(error.UnexpectedEof, eof_comp[0].err.?);
}

test "AlignedBouncePool enforces LRU eviction, pin protection, and zero scan pollution" {
    const allocator = std.testing.allocator;
    var pool = try AlignedBouncePool.init(allocator, 2, 5000); // rounds up to 8 KiB
    defer pool.deinit();
    try std.testing.expectEqual(@as(usize, 8192), pool.slot_bytes);
    try std.testing.expect((@intFromPtr(pool.backing.ptr) & (DISK_ALIGN - 1)) == 0);

    const k0 = ExpertKey{ .layer_idx = 0, .expert_idx = 0 };
    const k1 = ExpertKey{ .layer_idx = 0, .expert_idx = 1 };
    const k2 = ExpertKey{ .layer_idx = 0, .expert_idx = 2 };

    const a0 = try pool.acquireForRead(k0, false);
    try std.testing.expect(!a0.hit);
    try pool.markReady(a0.slot_idx);
    try pool.unpin(a0.slot_idx);

    const a1 = try pool.acquireForRead(k1, false);
    try std.testing.expect(!a1.hit);
    try pool.markReady(a1.slot_idx);
    try pool.unpin(a1.slot_idx);

    // Touch k0 so k1 becomes oldest.
    const h0 = try pool.acquireForRead(k0, false);
    try std.testing.expect(h0.hit);
    try std.testing.expectEqual(a0.slot_idx, h0.slot_idx);

    // Pin k1 with is_scan=true so pinning works without bumping k1's LRU tick above k0.
    const h1 = try pool.acquireForRead(k1, true);
    try std.testing.expect(h1.hit);
    try std.testing.expectError(error.AllSlotsPinned, pool.acquireForRead(k2, false));
    try std.testing.expectEqual(@as(u64, 1), pool.stats.pinned_rejections);

    // Unpin both; k2 must evict k1 (oldest LRU tick — scan touch did not pollute LRU).
    try pool.unpin(h0.slot_idx);
    try pool.unpin(h1.slot_idx);
    const a2 = try pool.acquireForRead(k2, false);
    try std.testing.expect(!a2.hit);
    try std.testing.expectEqual(h1.slot_idx, a2.slot_idx);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions);
    try pool.markReady(a2.slot_idx);
    try pool.unpin(a2.slot_idx);
}

test "ColdHitTable 4-bit hysteresis rejects 1-hit scans, admits >= 2, saturates at 15, and decays" {
    const allocator = std.testing.allocator;
    var tbl = try ColdHitTable.init(allocator, 4, 8, COLD_HITS_ADMIT_DEFAULT);
    defer tbl.deinit();

    const k_hot = ExpertKey{ .layer_idx = 2, .expert_idx = 5 };
    const k_scan = ExpertKey{ .layer_idx = 1, .expert_idx = 3 };

    try std.testing.expect(!tbl.recordMiss(k_scan));
    try std.testing.expectEqual(@as(u4, 1), tbl.get(k_scan));

    try std.testing.expect(!tbl.recordMiss(k_hot));
    try std.testing.expect(tbl.recordMiss(k_hot));
    try std.testing.expectEqual(@as(u4, 2), tbl.get(k_hot));

    // Verify 4-bit saturation at 15 and no nibble bleed into neighbor.
    for (0..20) |_| _ = tbl.recordMiss(k_hot);
    try std.testing.expectEqual(@as(u4, 15), tbl.get(k_hot));
    try std.testing.expectEqual(@as(u4, 0), tbl.get(.{ .layer_idx = 2, .expert_idx = 4 }));
    try std.testing.expectEqual(@as(u4, 0), tbl.get(.{ .layer_idx = 2, .expert_idx = 6 }));

    tbl.decayAll();
    try std.testing.expectEqual(@as(u4, 7), tbl.get(k_hot));
    try std.testing.expectEqual(@as(u4, 0), tbl.get(k_scan));
    tbl.reset(k_hot);
    try std.testing.expectEqual(@as(u4, 0), tbl.get(k_hot));
}

test "NvmeExpertSlotRing end-to-end DirectAsyncBackend round-trip + cache hit + sequential scan plan" {
    const allocator = std.testing.allocator;
    const slot_sz = DISK_ALIGN;
    const n_experts = 6;
    const file_buf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz * n_experts);
    defer allocator.free(file_buf);
    for (0..n_experts) |e| {
        @memset(file_buf[e * slot_sz .. (e + 1) * slot_sz], @intCast(0xA0 + e));
    }

    const tf = try writeTestFile(allocator, "hix2_nvme_ring", file_buf);
    defer cleanupTestFile(allocator, tf.dir, tf.path_z, tf.fd);

    var async_be = try DirectAsyncBackend.init(allocator, tf.direct, .{ .queue_depth = 64 });
    const pool = try AlignedBouncePool.init(allocator, 4, slot_sz);
    const hits_tbl = try ColdHitTable.init(allocator, 1, n_experts, 2);
    var ring = NvmeExpertSlotRing.init(async_be.backend(), pool, hits_tbl);
    defer ring.deinit();

    // First wave: 2 misses (cold_hits=1 -> admit_recommended=false).
    const reqs1 = [_]ExpertLoadReq{
        .{ .key = .{ .layer_idx = 0, .expert_idx = 0 }, .offset = 0 },
        .{ .key = .{ .layer_idx = 0, .expert_idx = 1 }, .offset = slot_sz },
    };
    var hit_ev: [4]ExpertLoadEvent = undefined;
    var miss_ev: [4]ExpertLoadEvent = undefined;
    const s1 = try ring.submitLoads(tf.fd, &reqs1, &hit_ev);
    try std.testing.expectEqual(@as(usize, 0), s1.hits);
    try std.testing.expectEqual(@as(usize, 2), s1.submitted);
    const r1 = try ring.reapLoads(tf.fd, &miss_ev);
    try std.testing.expectEqual(@as(usize, 2), r1);
    for (miss_ev[0..r1]) |ev| {
        try std.testing.expect(ev.err == null);
        try std.testing.expect(!ev.admit_recommended);
        const data = try ring.pool.slotSlice(ev.slot_idx);
        try std.testing.expectEqual(@as(u8, @intCast(0xA0 + ev.key.expert_idx)), data[0]);
        try ring.pool.unpin(ev.slot_idx);
    }

    // Second wave: expert 0 hits bounce pool, expert 2 misses.
    const reqs2 = [_]ExpertLoadReq{
        .{ .key = .{ .layer_idx = 0, .expert_idx = 0 }, .offset = 0 },
        .{ .key = .{ .layer_idx = 0, .expert_idx = 2 }, .offset = 2 * slot_sz },
    };
    const s2 = try ring.submitLoads(tf.fd, &reqs2, &hit_ev);
    try std.testing.expectEqual(@as(usize, 1), s2.hits);
    try std.testing.expectEqual(@as(usize, 1), s2.submitted);
    try std.testing.expect(hit_ev[0].hit);
    try ring.pool.unpin(hit_ev[0].slot_idx);
    const r2 = try ring.reapLoads(tf.fd, &miss_ev);
    try std.testing.expectEqual(@as(usize, 1), r2);
    try std.testing.expect(miss_ev[0].err == null);
    try ring.pool.unpin(miss_ev[0].slot_idx);

    // Sequential scan plan clamps chunks into [2 MiB, 4 MiB] and covers exact byte span.
    var spans: [8]ScanSpan = undefined;
    const n_spans = try planSequentialScan(0, 9 * 1024 * 1024, 3 * 1024 * 1024, &spans);
    try std.testing.expectEqual(@as(usize, 3), n_spans);
    try std.testing.expectEqual(@as(u64, 0), spans[0].offset);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), spans[0].len);
    try std.testing.expectEqual(@as(u64, 6 * 1024 * 1024), spans[2].offset);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), spans[2].len);

    // Invalid queue depth rejected.
    try std.testing.expectError(error.InvalidQueueDepth, normalizeQueueDepth(0));
    try std.testing.expectError(error.InvalidQueueDepth, normalizeQueueDepth(48));
    try std.testing.expectError(error.InvalidQueueDepth, normalizeQueueDepth(256));
}

test "PosixPreadvBackend validates complete batch before issuing reads" {
    const allocator = std.testing.allocator;
    const slot_sz = DISK_ALIGN;
    const file_buf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz * 4);
    defer allocator.free(file_buf);
    @memset(file_buf, 0x5A);

    const tf = try writeTestFile(allocator, "hix2_nvme_atomic_val", file_buf);
    defer cleanupTestFile(allocator, tf.dir, tf.path_z, tf.fd);

    var p_be = try PosixPreadvBackend.init(tf.direct, 16);
    const be = p_be.backend();

    const b0 = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz);
    defer allocator.free(b0);
    const b1 = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz);
    defer allocator.free(b1);
    const b2 = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz);
    defer allocator.free(b2);

    const bad_batch = [_]ReadReq{
        .{ .offset = 0, .dst = b0, .tag = 1 },
        .{ .offset = 2 * slot_sz, .dst = b1, .tag = 2 },
        .{ .offset = 3 * slot_sz + 1, .dst = b2, .tag = 3 }, // unaligned third entry
    };
    try std.testing.expectError(error.UnalignedOffset, be.submitBatch(tf.fd, &bad_batch));
    try std.testing.expectEqual(@as(u64, 0), be.stats().preadv_syscalls);
    try std.testing.expectEqual(@as(usize, 0), p_be.completed_len);

    // Corrected retry succeeds immediately without BatchAlreadyInFlight.
    const good_batch = [_]ReadReq{
        .{ .offset = 0, .dst = b0, .tag = 1 },
        .{ .offset = 2 * slot_sz, .dst = b1, .tag = 2 },
        .{ .offset = 3 * slot_sz, .dst = b2, .tag = 3 },
    };
    const pend = try be.submitBatch(tf.fd, &good_batch);
    var comps: [3]ReadCompletion = undefined;
    try std.testing.expectEqual(@as(usize, 3), try be.waitBatch(tf.fd, &good_batch, pend, &comps));
    for (comps) |c| try std.testing.expect(c.err == null);
}

test "AlignedBouncePool invalidate preserves active pins until holders unpin" {
    const allocator = std.testing.allocator;
    var pool = try AlignedBouncePool.init(allocator, 1, DISK_ALIGN);
    defer pool.deinit();

    const ka = ExpertKey{ .layer_idx = 0, .expert_idx = 0 };
    const kb = ExpertKey{ .layer_idx = 0, .expert_idx = 1 };

    const a = try pool.acquireForRead(ka, false);
    try pool.markReady(a.slot_idx);
    try pool.invalidate(a.slot_idx);
    try std.testing.expect(!pool.slots[a.slot_idx].valid);
    try std.testing.expectEqual(@as(u32, 1), pool.slots[a.slot_idx].pin_count);

    // Slot must remain unavailable until caller releases its active pin.
    try std.testing.expectError(error.AllSlotsPinned, pool.acquireForRead(kb, false));
    try pool.unpin(a.slot_idx);
    const b = try pool.acquireForRead(kb, false);
    try std.testing.expectEqual(a.slot_idx, b.slot_idx);
    try pool.markReady(b.slot_idx);
    try pool.unpin(b.slot_idx);
}

test "NvmeExpertSlotRing isolates backing mappings and coalesces duplicate in-flight keys" {
    const allocator = std.testing.allocator;
    const slot_sz = DISK_ALIGN;
    const buf_a = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz * 2);
    defer allocator.free(buf_a);
    @memset(buf_a[0..slot_sz], 0x11);
    @memset(buf_a[slot_sz .. 2 * slot_sz], 0x22);

    const buf_b = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), slot_sz * 2);
    defer allocator.free(buf_b);
    @memset(buf_b[0..slot_sz], 0x88);
    @memset(buf_b[slot_sz .. 2 * slot_sz], 0x99);

    const tf_a = try writeTestFile(allocator, "hix2_nvme_map_a", buf_a);
    defer cleanupTestFile(allocator, tf_a.dir, tf_a.path_z, tf_a.fd);
    const tf_b = try writeTestFile(allocator, "hix2_nvme_map_b", buf_b);
    defer cleanupTestFile(allocator, tf_b.dir, tf_b.path_z, tf_b.fd);

    // 1-slot pool proves duplicate in-flight key coalescing does not trigger AllSlotsPinned.
    var p_be = try PosixPreadvBackend.init(tf_a.direct, 16);
    const pool = try AlignedBouncePool.init(allocator, 1, slot_sz);
    const hits_tbl = try ColdHitTable.init(allocator, 1, 4, 2);
    var ring = NvmeExpertSlotRing.init(p_be.backend(), pool, hits_tbl);
    defer ring.deinit();

    const k0 = ExpertKey{ .layer_idx = 0, .expert_idx = 0 };
    const dup_reqs = [_]ExpertLoadReq{
        .{ .key = k0, .offset = 0 },
        .{ .key = k0, .offset = 0 },
    };
    var hit_ev: [4]ExpertLoadEvent = undefined;
    var miss_ev: [4]ExpertLoadEvent = undefined;
    const sub_dup = try ring.submitLoads(tf_a.fd, &dup_reqs, &hit_ev);
    try std.testing.expectEqual(@as(usize, 0), sub_dup.hits);
    try std.testing.expectEqual(@as(usize, 1), sub_dup.submitted);
    try std.testing.expectEqual(@as(u64, 1), ring.coalesced_dups);
    const reap_dup = try ring.reapLoads(tf_a.fd, &miss_ev);
    try std.testing.expectEqual(@as(usize, 2), reap_dup);
    try std.testing.expectEqual(@as(u32, 2), ring.pool.slots[miss_ev[0].slot_idx].pin_count);
    for (miss_ev[0..reap_dup]) |ev| {
        try std.testing.expect(ev.err == null);
        try std.testing.expectEqual(@as(u8, 0x11), (try ring.pool.slotSlice(ev.slot_idx))[0]);
        try ring.pool.unpin(ev.slot_idx);
    }

    // Same ExpertKey at a different offset must NOT hit the cached offset-0 bytes.
    const off_req = [_]ExpertLoadReq{.{ .key = k0, .offset = slot_sz }};
    const sub_off = try ring.submitLoads(tf_a.fd, &off_req, &hit_ev);
    try std.testing.expectEqual(@as(usize, 0), sub_off.hits);
    try std.testing.expectEqual(@as(usize, 1), sub_off.submitted);
    const reap_off = try ring.reapLoads(tf_a.fd, &miss_ev);
    try std.testing.expectEqual(@as(usize, 1), reap_off);
    try std.testing.expectEqual(@as(u8, 0x22), (try ring.pool.slotSlice(miss_ev[0].slot_idx))[0]);
    try ring.pool.unpin(miss_ev[0].slot_idx);

    // Switching backing fd must invalidate/miss instead of returning tf_a's bytes.
    const fd_req = [_]ExpertLoadReq{.{ .key = k0, .offset = slot_sz }};
    const sub_b = try ring.submitLoads(tf_b.fd, &fd_req, &hit_ev);
    try std.testing.expectEqual(@as(usize, 0), sub_b.hits);
    try std.testing.expectEqual(@as(usize, 1), sub_b.submitted);
    const reap_b = try ring.reapLoads(tf_b.fd, &miss_ev);
    try std.testing.expectEqual(@as(usize, 1), reap_b);
    try std.testing.expectEqual(@as(u8, 0x99), (try ring.pool.slotSlice(miss_ev[0].slot_idx))[0]);
    try ring.pool.unpin(miss_ev[0].slot_idx);

    // Explicit rebindMapping forces miss even when reusing the same fd integer.
    ring.rebindMapping();
    const sub_rebind = try ring.submitLoads(tf_b.fd, &fd_req, &hit_ev);
    try std.testing.expectEqual(@as(usize, 0), sub_rebind.hits);
    try std.testing.expectEqual(@as(usize, 1), sub_rebind.submitted);
    const reap_rebind = try ring.reapLoads(tf_b.fd, &miss_ev);
    try std.testing.expectEqual(@as(usize, 1), reap_rebind);
    try ring.pool.unpin(miss_ev[0].slot_idx);
}

test "resolveNvmeDir and planThreeTierOffload split VRAM -> RAM -> NVMe cleanly" {
    try std.testing.expect((try resolveNvmeDir(null, null)) == null);
    try std.testing.expectEqualStrings("/mnt/nvme", (try resolveNvmeDir(null, "/mnt/nvme/")).?);
    try std.testing.expectEqualStrings("/mnt/nvme", (try resolveNvmeDir("/mnt/nvme", "/mnt/nvme/")).?);
    try std.testing.expectError(error.ConflictingNvmeOffloadDirs, resolveNvmeDir("/mnt/a", "/mnt/b"));
    try std.testing.expectError(error.InvalidArgs, resolveNvmeDir(null, ""));

    const plan = try planThreeTierOffload(.{
        .nvme_dir = "/mnt/nvme",
        .total_experts = 32,
        .expert_bytes = 5000, // aligns to 8192 B
        .vram_budget_bytes = 10 * 8192,
        .ram_budget_bytes = 6 * 8192,
        .bounce_slots = 4,
        .queue_depth = 64,
    });
    try std.testing.expectEqual(@as(usize, 8192), plan.slot_bytes);
    try std.testing.expectEqual(@as(usize, 10), plan.vram_slots);
    try std.testing.expectEqual(@as(usize, 6), plan.ram_slots);
    try std.testing.expectEqual(@as(usize, 16), plan.nvme_cold_experts);
    try std.testing.expect(plan.usesNvmeTier());
    try std.testing.expectEqual(@as(usize, 4 * 8192), plan.bounce_bytes);

    // Zero-RAM direct NVMe tier.
    const direct_plan = try planThreeTierOffload(.{
        .nvme_dir = "/mnt/nvme",
        .total_experts = 8,
        .expert_bytes = 4096,
        .vram_budget_bytes = 2 * 4096,
        .ram_budget_bytes = 0,
        .bounce_slots = 2,
    });
    try std.testing.expectEqual(@as(usize, 2), direct_plan.vram_slots);
    try std.testing.expectEqual(@as(usize, 0), direct_plan.ram_slots);
    try std.testing.expectEqual(@as(usize, 6), direct_plan.nvme_cold_experts);
}
