//! Zero-dependency `O_DIRECT` `io_uring` batch-read ring specification and runner (`Wave C1 / M7 P2`).
//!
//! Complements `src/mem/nvme_pager.zig` (`DirectAsyncBackend`, `AlignedBouncePool`,
//! `ColdHitTable`) without modifying existing runtime paths or adding `HIX2_*` env vars:
//!   - Clamps queue depth to power-of-two `[64, 128]` (`MIN_QUEUE_DEPTH..MAX_QUEUE_DEPTH`).
//!   - Validates 4096-byte `O_DIRECT` alignment on buffer pointer, length, and file offset
//!     (plus non-zero length and `i64` offset overflow protection).
//!   - Tracks rolling SQ/CQ FIFO rings with generational `user_data` handles, exact slot
//!     accounting, and full-ring backpressure (`error.QueueFull`) without dropping requests.
//!   - Tracks bounded partial/short-read and transient (`EINTR`/`EAGAIN`) retries, advancing
//!     `(cur_ptr, cur_offset, rem_len)` in place until complete or `error.RetriesExhausted`.
//!   - Uses Linux `std.os.linux.IoUring` (`SINGLE_ISSUER | DEFER_TASKRUN`, optional `SQPOLL`,
//!     clean flag downgrade) and falls back gracefully to `std.c.pread` on non-Linux hosts.

const std = @import("std");
const builtin = @import("builtin");

const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const IoUringType = if (is_linux) linux.IoUring else void;

pub const PAGE_SIZE: usize = 4096;
pub const MIN_QUEUE_DEPTH: u16 = 64;
pub const MAX_QUEUE_DEPTH: u16 = 128;
pub const DEFAULT_MAX_SHORT_READ_RETRIES: u8 = 4;

// Portable Linux errno values used inside `DirectReadRing.recordCqe` so unit tests
// can exercise transient-error retry logic identically on macOS and Linux.
pub const ERRNO_EAGAIN: i32 = 11;
pub const ERRNO_EINTR: i32 = 4;

comptime {
    if (PAGE_SIZE != 4096) @compileError("nvme_uring_ring requires 4096-byte O_DIRECT alignment");
    if (MIN_QUEUE_DEPTH != 64 or MAX_QUEUE_DEPTH != 128) @compileError("QD range must be 64..128");
    if (!std.math.isPowerOfTwo(MIN_QUEUE_DEPTH) or !std.math.isPowerOfTwo(MAX_QUEUE_DEPTH)) {
        @compileError("QD bounds must be powers of two");
    }
}

pub const ValidationError = error{
    ZeroLength,
    UnalignedBuffer,
    UnalignedLength,
    UnalignedOffset,
    OffsetOverflow,
};

pub const EnqueueError = ValidationError || error{
    QueueFull,
};

pub const ReadError = error{
    UnexpectedEof,
    ReadFailed,
    RetriesExhausted,
    UnalignedShortRead,
    InvalidResult,
};

pub const BackendKind = enum {
    io_uring_linux,
    posix_pread_fallback,
};

pub const RingConfig = struct {
    queue_depth: u16 = MIN_QUEUE_DEPTH,
    direct_io: bool = true,
    max_short_read_retries: u8 = DEFAULT_MAX_SHORT_READ_RETRIES,
    single_issuer: bool = true,
    defer_taskrun: bool = true,
    sqpoll: bool = false,
    sqpoll_idle_ms: u32 = 2000,
    prefer_io_uring: bool = true,

    pub fn normalized(self: RingConfig) RingConfig {
        var out = self;
        out.queue_depth = clampQueueDepth(self.queue_depth);
        return out;
    }
};

/// Clamps any requested queue depth into a valid power-of-two `io_uring` depth in `[64, 128]`.
/// Values `<= 64` return `64`, values `>= 128` return `128`, and `(64, 128)` rounds up to `128`.
pub fn clampQueueDepth(requested: u16) u16 {
    if (requested <= MIN_QUEUE_DEPTH) return MIN_QUEUE_DEPTH;
    if (requested >= MAX_QUEUE_DEPTH) return MAX_QUEUE_DEPTH;
    return std.math.ceilPowerOfTwo(u16, requested) catch MAX_QUEUE_DEPTH;
}

/// Validates 4096-byte `O_DIRECT` alignment, non-zero length, and `i64` offset bounds.
pub fn validateDirectRead(ptr: [*]const u8, len: usize, offset: u64) ValidationError!void {
    if (len == 0) return error.ZeroLength;
    if ((@intFromPtr(ptr) & (PAGE_SIZE - 1)) != 0) return error.UnalignedBuffer;
    if ((len & (PAGE_SIZE - 1)) != 0) return error.UnalignedLength;
    if ((offset & (PAGE_SIZE - 1)) != 0) return error.UnalignedOffset;
    const max_i64: u64 = @intCast(std.math.maxInt(i64));
    if (offset > max_i64) return error.OffsetOverflow;
    const end = std.math.add(u64, offset, @intCast(len)) catch return error.OffsetOverflow;
    if (end > max_i64) return error.OffsetOverflow;
}

pub fn isDirectAligned(ptr: [*]const u8, len: usize, offset: u64) bool {
    validateDirectRead(ptr, len, offset) catch return false;
    return true;
}

pub const DirectReadReq = struct {
    offset: u64,
    dst: []u8,
    tag: u64 = 0,
};

pub const SlotHandle = struct {
    slot_idx: u16,
    generation: u32,
    user_data: u64,
};

pub const SqEntry = struct {
    slot_idx: u16,
    generation: u32,
    user_data: u64,
    ptr: [*]u8,
    len: usize,
    offset: u64,
    retry_attempt: u8,
};

pub const Completion = struct {
    tag: u64,
    offset: u64,
    requested_len: usize,
    bytes_read: usize,
    retries_used: u8,
    err: ?ReadError,
};

pub const CqeAction = enum {
    ignored_stale,
    completed,
    retry_queued,
};

pub const EnqueueBatchResult = struct {
    enqueued: usize,
    backpressured: usize,
};

pub const RingStats = struct {
    enqueued_ops: u64 = 0,
    submitted_ops: u64 = 0,
    completed_ok: u64 = 0,
    drained_ops: u64 = 0,
    bytes_read: u64 = 0,
    backpressure_events: u64 = 0,
    partial_submits: u64 = 0,
    short_read_retries: u64 = 0,
    transient_retries: u64 = 0,
    retry_exhausted: u64 = 0,
    stale_cqes: u64 = 0,
    errors: u64 = 0,
    in_flight_peak: usize = 0,
};

const SlotState = enum(u8) {
    free,
    queued,
    staged,
    in_flight,
    retry_pending,
    completed,
};

const Slot = struct {
    state: SlotState = .free,
    generation: u32 = 1,
    tag: u64 = 0,
    base_offset: u64 = 0,
    total_len: usize = 0,
    cur_ptr: [*]u8 = undefined,
    cur_offset: u64 = 0,
    rem_len: usize = 0,
    bytes_done: usize = 0,
    retries_used: u8 = 0,
    err: ?ReadError = null,
};

fn encodeUserData(generation: u32, slot_idx: u16) u64 {
    return (@as(u64, generation) << 16) | @as(u64, slot_idx);
}

fn decodeUserData(user_data: u64) struct { generation: u32, slot_idx: u16 } {
    return .{
        .slot_idx = @truncate(user_data & 0xFFFF),
        .generation = @truncate(user_data >> 16),
    };
}

/// Fixed-capacity (`64..128`) SQ/CQ batch-read state machine with zero heap allocations.
pub const DirectReadRing = struct {
    capacity: u16,
    direct_io: bool,
    max_short_read_retries: u8,
    slots: [MAX_QUEUE_DEPTH]Slot = @splat(.{}),

    // FIFO index ring of slots awaiting submission (`.queued` or `.retry_pending`).
    sq_ring: [MAX_QUEUE_DEPTH]u16 = @splat(0),
    sq_head: usize = 0,
    sq_tail: usize = 0,
    sq_len: usize = 0,

    // FIFO index ring of slots already written into the shared kernel SQ ring
    // (`.staged`) whose consumption has not yet been confirmed by `IoUring.submit()`.
    staged_ring: [MAX_QUEUE_DEPTH]u16 = @splat(0),
    staged_head: usize = 0,
    staged_tail: usize = 0,
    staged_len: usize = 0,

    // FIFO index ring of completed slots awaiting caller drain (`.completed`).
    cq_ring: [MAX_QUEUE_DEPTH]u16 = @splat(0),
    cq_head: usize = 0,
    cq_tail: usize = 0,
    cq_len: usize = 0,

    // LIFO free list of unused slot indices within `0..capacity`.
    free_stack: [MAX_QUEUE_DEPTH]u16 = @splat(0),
    free_len: usize = 0,

    in_flight: usize = 0,
    stats: RingStats = .{},

    pub fn init(cfg: RingConfig) DirectReadRing {
        const cap = clampQueueDepth(cfg.queue_depth);
        var self = DirectReadRing{
            .capacity = cap,
            .direct_io = cfg.direct_io,
            .max_short_read_retries = cfg.max_short_read_retries,
            .free_len = cap,
        };
        for (0..cap) |i| {
            self.free_stack[i] = @intCast(cap - 1 - i);
        }
        return self;
    }

    pub fn freeSlots(self: *const DirectReadRing) usize {
        return self.free_len;
    }

    pub fn sqPending(self: *const DirectReadRing) usize {
        return self.sq_len;
    }

    pub fn sqStaged(self: *const DirectReadRing) usize {
        return self.staged_len;
    }

    pub fn totalPendingSubmit(self: *const DirectReadRing) usize {
        return self.sq_len + self.staged_len;
    }

    pub fn cqReady(self: *const DirectReadRing) usize {
        return self.cq_len;
    }

    pub fn activeSlots(self: *const DirectReadRing) usize {
        return self.sq_len + self.staged_len + self.in_flight + self.cq_len;
    }

    fn pushStaged(self: *DirectReadRing, slot_idx: u16) void {
        self.staged_ring[self.staged_tail] = slot_idx;
        self.staged_tail = (self.staged_tail + 1) % self.capacity;
        self.staged_len += 1;
    }

    fn popStaged(self: *DirectReadRing) ?u16 {
        if (self.staged_len == 0) return null;
        const idx = self.staged_ring[self.staged_head];
        self.staged_head = (self.staged_head + 1) % self.capacity;
        self.staged_len -= 1;
        return idx;
    }

    fn pushSq(self: *DirectReadRing, slot_idx: u16) void {
        self.sq_ring[self.sq_tail] = slot_idx;
        self.sq_tail = (self.sq_tail + 1) % self.capacity;
        self.sq_len += 1;
    }

    fn peekSq(self: *const DirectReadRing) ?u16 {
        if (self.sq_len == 0) return null;
        return self.sq_ring[self.sq_head];
    }

    fn popSq(self: *DirectReadRing) ?u16 {
        if (self.sq_len == 0) return null;
        const idx = self.sq_ring[self.sq_head];
        self.sq_head = (self.sq_head + 1) % self.capacity;
        self.sq_len -= 1;
        return idx;
    }

    fn pushCq(self: *DirectReadRing, slot_idx: u16) void {
        self.cq_ring[self.cq_tail] = slot_idx;
        self.cq_tail = (self.cq_tail + 1) % self.capacity;
        self.cq_len += 1;
    }

    fn popCq(self: *DirectReadRing) ?u16 {
        if (self.cq_len == 0) return null;
        const idx = self.cq_ring[self.cq_head];
        self.cq_head = (self.cq_head + 1) % self.capacity;
        self.cq_len -= 1;
        return idx;
    }

    fn validateReq(self: *const DirectReadRing, req: DirectReadReq) ValidationError!void {
        if (self.direct_io) {
            try validateDirectRead(req.dst.ptr, req.dst.len, req.offset);
        } else {
            if (req.dst.len == 0) return error.ZeroLength;
            const max_i64: u64 = @intCast(std.math.maxInt(i64));
            if (req.offset > max_i64) return error.OffsetOverflow;
            const end = std.math.add(u64, req.offset, @intCast(req.dst.len)) catch return error.OffsetOverflow;
            if (end > max_i64) return error.OffsetOverflow;
        }
    }

    /// Validates `O_DIRECT` alignment before acquiring a slot. On full ring, increments
    /// `backpressure_events` and returns `error.QueueFull` without mutating any slot.
    pub fn enqueue(self: *DirectReadRing, req: DirectReadReq) EnqueueError!SlotHandle {
        try self.validateReq(req);
        if (self.free_len == 0) {
            self.stats.backpressure_events += 1;
            return error.QueueFull;
        }
        self.free_len -= 1;
        const idx = self.free_stack[self.free_len];
        const s = &self.slots[idx];
        const gen = s.generation;
        s.* = .{
            .state = .queued,
            .generation = gen,
            .tag = req.tag,
            .base_offset = req.offset,
            .total_len = req.dst.len,
            .cur_ptr = req.dst.ptr,
            .cur_offset = req.offset,
            .rem_len = req.dst.len,
            .bytes_done = 0,
            .retries_used = 0,
            .err = null,
        };
        self.pushSq(idx);
        self.stats.enqueued_ops += 1;
        return .{
            .slot_idx = idx,
            .generation = gen,
            .user_data = encodeUserData(gen, idx),
        };
    }

    /// Validates the entire batch before mutating the ring, then enqueues as many
    /// requests as fit without losing the remaining backpressured tail.
    pub fn enqueueBatch(
        self: *DirectReadRing,
        reqs: []const DirectReadReq,
        out_handles: ?[]SlotHandle,
    ) ValidationError!EnqueueBatchResult {
        for (reqs) |req| try self.validateReq(req);

        var enqueued: usize = 0;
        for (reqs) |req| {
            const h = self.enqueue(req) catch |err| switch (err) {
                error.QueueFull => {
                    return .{
                        .enqueued = enqueued,
                        .backpressured = reqs.len - enqueued,
                    };
                },
                else => |ve| return ve,
            };
            if (out_handles) |hs| {
                if (enqueued < hs.len) hs[enqueued] = h;
            }
            enqueued += 1;
        }
        return .{ .enqueued = enqueued, .backpressured = 0 };
    }

    /// Peeks the next pending SQ entry without removing it (safe under kernel SQ backpressure).
    pub fn peekNextSqe(self: *const DirectReadRing) ?SqEntry {
        const idx = self.peekSq() orelse return null;
        const s = &self.slots[idx];
        return .{
            .slot_idx = idx,
            .generation = s.generation,
            .user_data = encodeUserData(s.generation, idx),
            .ptr = s.cur_ptr,
            .len = s.rem_len,
            .offset = s.cur_offset,
            .retry_attempt = s.retries_used,
        };
    }

    /// Moves the peeked head SQ entry from `sq_ring` into `staged_ring` without
    /// counting it as in-flight yet. Call `confirmSubmitted(consumed)` with the
    /// count returned by `IoUring.submit()` so unconsumed SQEs stay tracked.
    pub fn stageNextSqe(self: *DirectReadRing) ?SqEntry {
        const idx = self.popSq() orelse return null;
        const s = &self.slots[idx];
        s.state = .staged;
        self.pushStaged(idx);
        return .{
            .slot_idx = idx,
            .generation = s.generation,
            .user_data = encodeUserData(s.generation, idx),
            .ptr = s.cur_ptr,
            .len = s.rem_len,
            .offset = s.cur_offset,
            .retry_attempt = s.retries_used,
        };
    }

    /// Confirms that up to `count` FIFO-ordered staged SQEs were consumed by the
    /// kernel and transitions them from `.staged` to `.in_flight`.
    pub fn confirmSubmitted(self: *DirectReadRing, count: usize) usize {
        const n = @min(count, self.staged_len);
        for (0..n) |_| {
            const idx = self.popStaged() orelse break;
            const s = &self.slots[idx];
            s.state = .in_flight;
            self.in_flight += 1;
            self.stats.submitted_ops += 1;
            if (self.in_flight > self.stats.in_flight_peak) {
                self.stats.in_flight_peak = self.in_flight;
            }
        }
        return n;
    }

    /// Marks the peeked head SQ entry as submitted/in-flight and advances `sq_head`.
    pub fn commitNextSqe(self: *DirectReadRing) ?SqEntry {
        const idx = self.popSq() orelse return null;
        const s = &self.slots[idx];
        s.state = .in_flight;
        self.in_flight += 1;
        self.stats.submitted_ops += 1;
        if (self.in_flight > self.stats.in_flight_peak) {
            self.stats.in_flight_peak = self.in_flight;
        }
        return .{
            .slot_idx = idx,
            .generation = s.generation,
            .user_data = encodeUserData(s.generation, idx),
            .ptr = s.cur_ptr,
            .len = s.rem_len,
            .offset = s.cur_offset,
            .retry_attempt = s.retries_used,
        };
    }

    fn finishSlot(self: *DirectReadRing, idx: u16, err: ?ReadError) CqeAction {
        const s = &self.slots[idx];
        s.state = .completed;
        s.err = err;
        if (err == null) {
            self.stats.completed_ok += 1;
            self.stats.bytes_read += s.bytes_done;
        } else if (err.? == error.RetriesExhausted) {
            self.stats.retry_exhausted += 1;
            self.stats.errors += 1;
        } else {
            self.stats.errors += 1;
        }
        self.pushCq(idx);
        return .completed;
    }

    /// Applies one completion event `(user_data, res)` (same semantics as Linux `io_uring_cqe`).
    /// Short reads and transient `EINTR`/`EAGAIN` re-queue onto the SQ FIFO up to
    /// `max_short_read_retries`, preserving exact remaining `(cur_ptr, cur_offset, rem_len)`.
    pub fn recordCqe(self: *DirectReadRing, user_data: u64, res: i32) CqeAction {
        const decoded = decodeUserData(user_data);
        if (decoded.slot_idx >= self.capacity) {
            self.stats.stale_cqes += 1;
            return .ignored_stale;
        }
        const s = &self.slots[decoded.slot_idx];
        if (s.state != .in_flight or s.generation != decoded.generation) {
            self.stats.stale_cqes += 1;
            return .ignored_stale;
        }
        self.in_flight -= 1;

        if (res < 0) {
            const code: i32 = if (res == std.math.minInt(i32)) std.math.maxInt(i32) else -res;
            if (code == ERRNO_EINTR or code == ERRNO_EAGAIN) {
                if (s.retries_used < self.max_short_read_retries) {
                    s.retries_used += 1;
                    self.stats.transient_retries += 1;
                    s.state = .retry_pending;
                    self.pushSq(decoded.slot_idx);
                    return .retry_queued;
                }
                return self.finishSlot(decoded.slot_idx, error.RetriesExhausted);
            }
            return self.finishSlot(decoded.slot_idx, error.ReadFailed);
        }

        if (res == 0) {
            return self.finishSlot(decoded.slot_idx, error.UnexpectedEof);
        }

        const got: usize = @intCast(res);
        if (got > s.rem_len) {
            return self.finishSlot(decoded.slot_idx, error.InvalidResult);
        }

        s.bytes_done += got;
        s.cur_ptr += got;
        s.cur_offset += got;
        s.rem_len -= got;

        if (s.rem_len == 0) {
            return self.finishSlot(decoded.slot_idx, null);
        }

        // Partial / short read.
        if (self.direct_io and !isDirectAligned(s.cur_ptr, s.rem_len, s.cur_offset)) {
            return self.finishSlot(decoded.slot_idx, error.UnalignedShortRead);
        }
        if (s.retries_used < self.max_short_read_retries) {
            s.retries_used += 1;
            self.stats.short_read_retries += 1;
            s.state = .retry_pending;
            self.pushSq(decoded.slot_idx);
            return .retry_queued;
        }
        return self.finishSlot(decoded.slot_idx, error.RetriesExhausted);
    }

    /// Drains ready completions in FIFO CQ order and releases their slots back to the free list.
    pub fn drainCompletions(self: *DirectReadRing, out: []Completion) usize {
        var n: usize = 0;
        while (n < out.len) {
            const idx = self.popCq() orelse break;
            const s = &self.slots[idx];
            out[n] = .{
                .tag = s.tag,
                .offset = s.base_offset,
                .requested_len = s.total_len,
                .bytes_read = s.bytes_done,
                .retries_used = s.retries_used,
                .err = s.err,
            };
            s.state = .free;
            s.generation +%= 1;
            if (s.generation == 0) s.generation = 1;
            self.free_stack[self.free_len] = idx;
            self.free_len += 1;
            n += 1;
        }
        self.stats.drained_ops += n;
        return n;
    }
};

// ---------------------------------------------------------------------------
// OS-Facing Runner: Linux `io_uring` + Portable Non-Linux `pread` Fallback
// ---------------------------------------------------------------------------
pub const Fd = if (is_linux) linux.fd_t else std.c.fd_t;

fn posixPreadRes(fd: Fd, ptr: [*]u8, len: usize, offset: u64) i32 {
    if (comptime is_linux) {
        const rc = linux.pread(fd, ptr, len, @intCast(offset));
        const e = linux.errno(rc);
        if (e == .SUCCESS) return @intCast(@min(rc, @as(usize, std.math.maxInt(i32))));
        return -@as(i32, @intCast(@intFromEnum(e)));
    } else {
        const rc = std.c.pread(fd, ptr, len, @intCast(offset));
        if (rc >= 0) return @intCast(@min(@as(usize, @intCast(rc)), @as(usize, std.math.maxInt(i32))));
        const e = std.c.errno(rc);
        if (e == .INTR) return -ERRNO_EINTR;
        if (e == .AGAIN) return -ERRNO_EAGAIN;
        return -@as(i32, @intCast(@intFromEnum(e)));
    }
}

/// Cross-platform `O_DIRECT` batch-read ring runner wrapping `DirectReadRing`.
/// On Linux, uses `std.os.linux.IoUring` (`SINGLE_ISSUER | DEFER_TASKRUN`, optional `SQPOLL`)
/// with automatic downgrade if newer flags are rejected. On non-Linux hosts (macOS), runs
/// portable `std.c.pread` through the exact same `recordCqe` retry/accounting state machine.
pub const NvmeUringRunner = struct {
    state: DirectReadRing,
    ring: ?IoUringType = null,
    using_io_uring: bool = false,
    ring_flags: u32 = 0,

    pub fn init(cfg: RingConfig) NvmeUringRunner {
        const norm = cfg.normalized();
        var self = NvmeUringRunner{
            .state = DirectReadRing.init(norm),
        };
        if (comptime is_linux) {
            if (norm.prefer_io_uring) self.tryInitLinuxRing(norm);
        }
        return self;
    }

    fn tryInitLinuxRing(self: *NvmeUringRunner, cfg: RingConfig) void {
        if (comptime !is_linux) return;
        var base: u32 = 0;
        if (cfg.single_issuer) base |= linux.IORING_SETUP_SINGLE_ISSUER;
        if (cfg.defer_taskrun) base |= linux.IORING_SETUP_DEFER_TASKRUN;
        var modern: u32 = 0;
        if (cfg.single_issuer) modern |= linux.IORING_SETUP_SINGLE_ISSUER;
        if (cfg.sqpoll) {
            modern |= linux.IORING_SETUP_SQPOLL;
        } else if (cfg.defer_taskrun) {
            modern |= linux.IORING_SETUP_DEFER_TASKRUN;
        }
        const candidates = [_]u32{ modern, base, 0 };
        for (candidates) |flags| {
            var params = std.mem.zeroInit(linux.io_uring_params, .{
                .flags = flags,
                .sq_thread_idle = cfg.sqpoll_idle_ms,
            });
            if (linux.IoUring.init_params(cfg.queue_depth, &params)) |r| {
                self.ring = r;
                self.ring_flags = flags;
                self.using_io_uring = true;
                return;
            } else |_| {}
        }
    }

    pub fn deinit(self: *NvmeUringRunner) void {
        if (comptime is_linux) {
            if (self.ring) |*r| {
                r.deinit();
                self.ring = null;
            }
        }
        self.using_io_uring = false;
    }

    pub fn backendKind(self: *const NvmeUringRunner) BackendKind {
        return if (self.using_io_uring) .io_uring_linux else .posix_pread_fallback;
    }

    pub fn enqueue(self: *NvmeUringRunner, req: DirectReadReq) EnqueueError!SlotHandle {
        return self.state.enqueue(req);
    }

    pub fn enqueueBatch(
        self: *NvmeUringRunner,
        reqs: []const DirectReadReq,
        out_handles: ?[]SlotHandle,
    ) ValidationError!EnqueueBatchResult {
        return self.state.enqueueBatch(reqs, out_handles);
    }

    /// Submits queued and retry-pending SQ entries for `fd`.
    /// Leaves entries queued if the kernel `io_uring` SQ reports `SubmissionQueueFull`,
    /// and preserves any unconsumed tail returned by non-SQPOLL `IoUring.submit()` in
    /// `state.staged_ring` so it is resubmitted on the next call before being treated
    /// as in flight (never re-queuing duplicate SQEs).
    pub fn submit(self: *NvmeUringRunner, fd: Fd) !usize {
        if (comptime is_linux) {
            if (self.ring) |*r| {
                const is_sqpoll = (self.ring_flags & linux.IORING_SETUP_SQPOLL) != 0;
                var total_confirmed: usize = 0;

                // Flush any unconsumed tail already sitting in the shared kernel SQ ring
                // before staging additional entries so we never duplicate SQEs.
                if (self.state.sqStaged() > 0) {
                    const consumed = try r.submit();
                    const confirm_n = if (is_sqpoll) self.state.sqStaged() else consumed;
                    total_confirmed += self.state.confirmSubmitted(confirm_n);
                    if (self.state.sqStaged() > 0) {
                        self.state.stats.partial_submits += 1;
                        return total_confirmed;
                    }
                }

                var staged_now: usize = 0;
                while (self.state.peekNextSqe()) |sqe| {
                    _ = r.read(sqe.user_data, fd, .{ .buffer = sqe.ptr[0..sqe.len] }, sqe.offset) catch |err| switch (err) {
                        error.SubmissionQueueFull => {
                            self.state.stats.backpressure_events += 1;
                            break;
                        },
                    };
                    _ = self.state.stageNextSqe();
                    staged_now += 1;
                }
                if (staged_now > 0) {
                    const consumed = try r.submit();
                    const confirm_n = if (is_sqpoll) self.state.sqStaged() else consumed;
                    total_confirmed += self.state.confirmSubmitted(confirm_n);
                    if (self.state.sqStaged() > 0) {
                        self.state.stats.partial_submits += 1;
                    }
                }
                return total_confirmed;
            }
        }
        var executed: usize = 0;
        while (self.state.commitNextSqe()) |sqe| {
            const res = posixPreadRes(fd, sqe.ptr, sqe.len, sqe.offset);
            _ = self.state.recordCqe(sqe.user_data, res);
            executed += 1;
        }
        return executed;
    }

    /// Polls/reaps completions from `io_uring` (no-op on synchronous fallback).
    pub fn reap(self: *NvmeUringRunner, min_complete: u32) !usize {
        if (comptime is_linux) {
            if (self.ring) |*r| {
                if (self.state.in_flight == 0) return 0;
                var cqes: [MAX_QUEUE_DEPTH]linux.io_uring_cqe = undefined;
                const want: u32 = @intCast(@min(self.state.in_flight, @as(usize, min_complete)));
                const n = try r.copy_cqes(&cqes, want);
                for (cqes[0..n]) |cqe| {
                    _ = self.state.recordCqe(cqe.user_data, cqe.res);
                }
                return n;
            }
        }
        return 0;
    }

    pub fn drainCompletions(self: *NvmeUringRunner, out: []Completion) usize {
        return self.state.drainCompletions(out);
    }

    /// Drives all currently queued reads (including unconsumed SQ tails and bounded
    /// retries) to completion without waiting in `reap()` on unsubmitted SQEs.
    pub fn runToCompletion(self: *NvmeUringRunner, fd: Fd, out: []Completion) !usize {
        var total: usize = 0;
        while (self.state.totalPendingSubmit() > 0 or self.state.in_flight > 0 or self.state.cqReady() > 0) {
            if (self.state.totalPendingSubmit() > 0) {
                const submitted = try self.submit(fd);
                if (submitted == 0 and self.state.in_flight == 0 and self.state.cqReady() == 0 and self.state.sqStaged() > 0) {
                    return error.SubmitStalled;
                }
            }
            if (self.state.in_flight > 0) {
                _ = try self.reap(1);
            }
            if (self.state.cqReady() > 0 and total < out.len) {
                total += self.drainCompletions(out[total..]);
            } else if (self.state.cqReady() > 0 and total >= out.len) {
                break;
            }
        }
        return total;
    }
};

// ---------------------------------------------------------------------------
// Portable Unit Tests (macOS + Linux)
// ---------------------------------------------------------------------------

test "clampQueueDepth enforces power-of-two QD in 64..128" {
    try std.testing.expectEqual(@as(u16, 64), clampQueueDepth(0));
    try std.testing.expectEqual(@as(u16, 64), clampQueueDepth(1));
    try std.testing.expectEqual(@as(u16, 64), clampQueueDepth(32));
    try std.testing.expectEqual(@as(u16, 64), clampQueueDepth(63));
    try std.testing.expectEqual(@as(u16, 64), clampQueueDepth(64));
    try std.testing.expectEqual(@as(u16, 128), clampQueueDepth(65));
    try std.testing.expectEqual(@as(u16, 128), clampQueueDepth(96));
    try std.testing.expectEqual(@as(u16, 128), clampQueueDepth(127));
    try std.testing.expectEqual(@as(u16, 128), clampQueueDepth(128));
    try std.testing.expectEqual(@as(u16, 128), clampQueueDepth(256));
    try std.testing.expectEqual(@as(u16, 128), clampQueueDepth(std.math.maxInt(u16)));

    const cfg = (RingConfig{ .queue_depth = 16 }).normalized();
    try std.testing.expectEqual(@as(u16, 64), cfg.queue_depth);
}

test "validateDirectRead enforces 4096-byte O_DIRECT alignment and bounds" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), PAGE_SIZE * 4);
    defer allocator.free(buf);

    try validateDirectRead(buf.ptr, PAGE_SIZE * 2, 0);
    try validateDirectRead(buf.ptr + PAGE_SIZE, PAGE_SIZE, PAGE_SIZE * 8);
    try std.testing.expect(isDirectAligned(buf.ptr, PAGE_SIZE, PAGE_SIZE));

    try std.testing.expectError(error.ZeroLength, validateDirectRead(buf.ptr, 0, 0));
    try std.testing.expectError(error.UnalignedBuffer, validateDirectRead(buf.ptr + 1, PAGE_SIZE, 0));
    try std.testing.expectError(error.UnalignedBuffer, validateDirectRead(buf.ptr + 512, PAGE_SIZE, 0));
    try std.testing.expectError(error.UnalignedLength, validateDirectRead(buf.ptr, PAGE_SIZE + 1, 0));
    try std.testing.expectError(error.UnalignedLength, validateDirectRead(buf.ptr, 512, 0));
    try std.testing.expectError(error.UnalignedOffset, validateDirectRead(buf.ptr, PAGE_SIZE, 1));
    try std.testing.expectError(error.UnalignedOffset, validateDirectRead(buf.ptr, PAGE_SIZE, PAGE_SIZE + 512));

    const max_i64: u64 = @intCast(std.math.maxInt(i64));
    try std.testing.expectError(error.OffsetOverflow, validateDirectRead(buf.ptr, PAGE_SIZE, max_i64 + 1));
    try std.testing.expectError(error.OffsetOverflow, validateDirectRead(buf.ptr, PAGE_SIZE, std.mem.alignBackward(u64, max_i64, PAGE_SIZE)));

    // Enqueue must reject unaligned requests without consuming a slot.
    var ring = DirectReadRing.init(.{ .queue_depth = 64 });
    try std.testing.expectError(error.UnalignedOffset, ring.enqueue(.{
        .offset = 512,
        .dst = buf[0..PAGE_SIZE],
        .tag = 7,
    }));
    try std.testing.expectEqual(@as(usize, 64), ring.freeSlots());
    try std.testing.expectEqual(@as(usize, 0), ring.sqPending());

    // enqueueBatch must validate the entire batch before enqueueing any prefix.
    const mixed_batch = [_]DirectReadReq{
        .{ .offset = 0, .dst = buf[0..PAGE_SIZE], .tag = 1 },
        .{ .offset = PAGE_SIZE, .dst = buf[PAGE_SIZE .. PAGE_SIZE * 2], .tag = 2 },
        .{ .offset = PAGE_SIZE * 2 + 512, .dst = buf[PAGE_SIZE * 2 .. PAGE_SIZE * 3], .tag = 3 },
    };
    try std.testing.expectError(error.UnalignedOffset, ring.enqueueBatch(&mixed_batch, null));
    try std.testing.expectEqual(@as(usize, 64), ring.freeSlots());
    try std.testing.expectEqual(@as(usize, 0), ring.sqPending());
    try std.testing.expectEqual(@as(usize, 0), ring.activeSlots());
    try std.testing.expectEqual(@as(u64, 0), ring.stats.enqueued_ops);

    // Also verify zero-length invalid tail in buffered mode leaves ring untouched.
    var buf_ring = DirectReadRing.init(.{ .queue_depth = 64, .direct_io = false });
    const zero_tail = [_]DirectReadReq{
        .{ .offset = 0, .dst = buf[0..PAGE_SIZE], .tag = 1 },
        .{ .offset = PAGE_SIZE, .dst = buf[0..0], .tag = 2 },
    };
    try std.testing.expectError(error.ZeroLength, buf_ring.enqueueBatch(&zero_tail, null));
    try std.testing.expectEqual(@as(usize, 64), buf_ring.freeSlots());
    try std.testing.expectEqual(@as(usize, 0), buf_ring.sqPending());
    try std.testing.expectEqual(@as(u64, 0), buf_ring.stats.enqueued_ops);
}

test "DirectReadRing SQ/CQ accounting, FIFO drain, and stale CQE rejection" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), PAGE_SIZE * 4);
    defer allocator.free(buf);

    var ring = DirectReadRing.init(.{ .queue_depth = 32 }); // clamped to 64
    try std.testing.expectEqual(@as(u16, 64), ring.capacity);

    const h0 = try ring.enqueue(.{ .offset = 0, .dst = buf[0..PAGE_SIZE], .tag = 10 });
    const h1 = try ring.enqueue(.{ .offset = PAGE_SIZE, .dst = buf[PAGE_SIZE .. PAGE_SIZE * 2], .tag = 20 });
    const h2 = try ring.enqueue(.{ .offset = PAGE_SIZE * 2, .dst = buf[PAGE_SIZE * 2 .. PAGE_SIZE * 3], .tag = 30 });
    try std.testing.expectEqual(@as(usize, 61), ring.freeSlots());
    try std.testing.expectEqual(@as(usize, 3), ring.sqPending());

    _ = ring.commitNextSqe().?;
    _ = ring.commitNextSqe().?;
    _ = ring.commitNextSqe().?;
    try std.testing.expectEqual(@as(usize, 0), ring.sqPending());
    try std.testing.expectEqual(@as(usize, 3), ring.in_flight);
    try std.testing.expectEqual(@as(usize, 3), ring.stats.in_flight_peak);

    // Out-of-order completion preserves CQ FIFO completion order.
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(h2.user_data, PAGE_SIZE));
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(h0.user_data, PAGE_SIZE));
    // Duplicate/stale completion is ignored.
    try std.testing.expectEqual(CqeAction.ignored_stale, ring.recordCqe(h0.user_data, PAGE_SIZE));
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(h1.user_data, PAGE_SIZE));
    try std.testing.expectEqual(@as(u64, 1), ring.stats.stale_cqes);

    var out: [4]Completion = undefined;
    const n = ring.drainCompletions(&out);
    try std.testing.expectEqual(@as(usize, 3), n);
    try std.testing.expectEqual(@as(u64, 30), out[0].tag);
    try std.testing.expectEqual(@as(u64, 10), out[1].tag);
    try std.testing.expectEqual(@as(u64, 20), out[2].tag);
    for (out[0..n]) |c| {
        try std.testing.expect(c.err == null);
        try std.testing.expectEqual(PAGE_SIZE, c.bytes_read);
    }

    // Reusing slots increments generation so old handles stay rejected.
    try std.testing.expectEqual(@as(usize, 64), ring.freeSlots());
    try std.testing.expectEqual(@as(usize, 0), ring.activeSlots());
    const h3 = try ring.enqueue(.{ .offset = 0, .dst = buf[0..PAGE_SIZE], .tag = 40 });
    _ = ring.commitNextSqe().?;
    try std.testing.expectEqual(CqeAction.ignored_stale, ring.recordCqe(h1.user_data, PAGE_SIZE));
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(h3.user_data, PAGE_SIZE));
    try std.testing.expectEqual(@as(usize, 1), ring.drainCompletions(&out));
    try std.testing.expectEqual(@as(u64, 4), ring.stats.submitted_ops);
    try std.testing.expectEqual(@as(u64, 4), ring.stats.completed_ok);
    try std.testing.expectEqual(@as(u64, 4), ring.stats.drained_ops);
    try std.testing.expectEqual(@as(u64, PAGE_SIZE * 4), ring.stats.bytes_read);
}

test "DirectReadRing handles aligned short reads, retry bounds, transient errors, and EOF" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), PAGE_SIZE * 4);
    defer allocator.free(buf);

    // 1. Multi-chunk aligned short read succeeds within max_short_read_retries=3.
    var ring = DirectReadRing.init(.{ .queue_depth = 64, .max_short_read_retries = 3 });
    const h_ok = try ring.enqueue(.{ .offset = PAGE_SIZE * 2, .dst = buf, .tag = 1 });
    var sqe = ring.commitNextSqe().?;
    try std.testing.expectEqual(@as(u64, PAGE_SIZE * 2), sqe.offset);
    try std.testing.expectEqual(PAGE_SIZE * 4, sqe.len);

    // Chunk 1: 4096 B
    try std.testing.expectEqual(CqeAction.retry_queued, ring.recordCqe(h_ok.user_data, PAGE_SIZE));
    sqe = ring.commitNextSqe().?;
    try std.testing.expectEqual(@as(u64, PAGE_SIZE * 3), sqe.offset);
    try std.testing.expectEqual(PAGE_SIZE * 3, sqe.len);
    try std.testing.expectEqual(@as(u8, 1), sqe.retry_attempt);

    // Transient EINTR does not advance offset/ptr.
    try std.testing.expectEqual(CqeAction.retry_queued, ring.recordCqe(h_ok.user_data, -ERRNO_EINTR));
    sqe = ring.commitNextSqe().?;
    try std.testing.expectEqual(@as(u64, PAGE_SIZE * 3), sqe.offset);
    try std.testing.expectEqual(PAGE_SIZE * 3, sqe.len);
    try std.testing.expectEqual(@as(u8, 2), sqe.retry_attempt);

    // Chunk 2: 8192 B, then final 4096 B.
    try std.testing.expectEqual(CqeAction.retry_queued, ring.recordCqe(h_ok.user_data, PAGE_SIZE * 2));
    sqe = ring.commitNextSqe().?;
    try std.testing.expectEqual(@as(u64, PAGE_SIZE * 5), sqe.offset);
    try std.testing.expectEqual(PAGE_SIZE, sqe.len);
    try std.testing.expectEqual(@as(u8, 3), sqe.retry_attempt);
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(h_ok.user_data, PAGE_SIZE));

    var out: [4]Completion = undefined;
    try std.testing.expectEqual(@as(usize, 1), ring.drainCompletions(&out));
    try std.testing.expect(out[0].err == null);
    try std.testing.expectEqual(PAGE_SIZE * 4, out[0].bytes_read);
    try std.testing.expectEqual(@as(u8, 3), out[0].retries_used);
    try std.testing.expectEqual(@as(u64, 2), ring.stats.short_read_retries);
    try std.testing.expectEqual(@as(u64, 1), ring.stats.transient_retries);

    // 2. Retry bound exhaustion preserves partial bytes_read.
    var ring_tight = DirectReadRing.init(.{ .queue_depth = 64, .max_short_read_retries = 2 });
    const h_ex = try ring_tight.enqueue(.{ .offset = 0, .dst = buf, .tag = 2 });
    _ = ring_tight.commitNextSqe().?;
    try std.testing.expectEqual(CqeAction.retry_queued, ring_tight.recordCqe(h_ex.user_data, PAGE_SIZE));
    _ = ring_tight.commitNextSqe().?;
    try std.testing.expectEqual(CqeAction.retry_queued, ring_tight.recordCqe(h_ex.user_data, PAGE_SIZE));
    _ = ring_tight.commitNextSqe().?;
    try std.testing.expectEqual(CqeAction.completed, ring_tight.recordCqe(h_ex.user_data, PAGE_SIZE));
    try std.testing.expectEqual(@as(usize, 1), ring_tight.drainCompletions(&out));
    try std.testing.expectEqual(ReadError.RetriesExhausted, out[0].err.?);
    try std.testing.expectEqual(PAGE_SIZE * 3, out[0].bytes_read);
    try std.testing.expectEqual(@as(u64, 1), ring_tight.stats.retry_exhausted);

    // 3. Unaligned short read on O_DIRECT fails cleanly with UnalignedShortRead.
    const h_un = try ring_tight.enqueue(.{ .offset = 0, .dst = buf[0 .. PAGE_SIZE * 2], .tag = 3 });
    _ = ring_tight.commitNextSqe().?;
    try std.testing.expectEqual(CqeAction.completed, ring_tight.recordCqe(h_un.user_data, 1234));
    try std.testing.expectEqual(@as(usize, 1), ring_tight.drainCompletions(&out));
    try std.testing.expectEqual(ReadError.UnalignedShortRead, out[0].err.?);
    try std.testing.expectEqual(@as(usize, 1234), out[0].bytes_read);

    // 4. EOF, oversized result, and hard error.
    const h_eof = try ring_tight.enqueue(.{ .offset = 0, .dst = buf[0..PAGE_SIZE], .tag = 4 });
    const h_big = try ring_tight.enqueue(.{ .offset = 0, .dst = buf[0..PAGE_SIZE], .tag = 5 });
    const h_err = try ring_tight.enqueue(.{ .offset = 0, .dst = buf[0..PAGE_SIZE], .tag = 6 });
    _ = ring_tight.commitNextSqe().?;
    _ = ring_tight.commitNextSqe().?;
    _ = ring_tight.commitNextSqe().?;
    try std.testing.expectEqual(CqeAction.completed, ring_tight.recordCqe(h_eof.user_data, 0));
    try std.testing.expectEqual(CqeAction.completed, ring_tight.recordCqe(h_big.user_data, PAGE_SIZE + 1));
    try std.testing.expectEqual(CqeAction.completed, ring_tight.recordCqe(h_err.user_data, -5)); // EIO
    try std.testing.expectEqual(@as(usize, 3), ring_tight.drainCompletions(&out));
    try std.testing.expectEqual(ReadError.UnexpectedEof, out[0].err.?);
    try std.testing.expectEqual(ReadError.InvalidResult, out[1].err.?);
    try std.testing.expectEqual(ReadError.ReadFailed, out[2].err.?);
}

test "DirectReadRing full-ring backpressure drops zero requests across QD=64 and QD=128" {
    const allocator = std.testing.allocator;
    const total_reqs: usize = 200;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), PAGE_SIZE * total_reqs);
    defer allocator.free(buf);

    inline for ([_]u16{ 64, 128 }) |qd| {
        var ring = DirectReadRing.init(.{ .queue_depth = qd });
        var reqs: [total_reqs]DirectReadReq = undefined;
        for (&reqs, 0..) |*r, i| {
            r.* = .{
                .offset = @intCast(i * PAGE_SIZE),
                .dst = buf[i * PAGE_SIZE .. (i + 1) * PAGE_SIZE],
                .tag = @intCast(i + 1),
            };
        }

        // Initial batch saturates the ring and backpressures the exact remainder.
        var handles: [total_reqs]SlotHandle = undefined;
        const first = try ring.enqueueBatch(&reqs, &handles);
        try std.testing.expectEqual(@as(usize, qd), first.enqueued);
        try std.testing.expectEqual(total_reqs - qd, first.backpressured);
        try std.testing.expectEqual(@as(usize, 0), ring.freeSlots());
        try std.testing.expectEqual(@as(u64, 1), ring.stats.backpressure_events);

        // Extra single enqueue fails cleanly with QueueFull without disturbing existing slots.
        try std.testing.expectError(error.QueueFull, ring.enqueue(reqs[first.enqueued]));
        try std.testing.expectEqual(@as(usize, qd), ring.activeSlots());
        try std.testing.expectEqual(@as(u64, 2), ring.stats.backpressure_events);

        // Drain waves and submit remaining tail until every request completes exactly once.
        var next_idx: usize = first.enqueued;
        var seen: [total_reqs]bool = @splat(false);
        var completed_total: usize = 0;
        var out: [MAX_QUEUE_DEPTH]Completion = undefined;
        while (completed_total < total_reqs) {
            var active_handles: [MAX_QUEUE_DEPTH]u64 = undefined;
            var n_sub: usize = 0;
            while (ring.commitNextSqe()) |sqe| {
                active_handles[n_sub] = sqe.user_data;
                n_sub += 1;
            }
            for (active_handles[0..n_sub]) |ud| {
                try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(ud, PAGE_SIZE));
            }
            const drained = ring.drainCompletions(&out);
            for (out[0..drained]) |c| {
                try std.testing.expect(c.err == null);
                const idx: usize = @intCast(c.tag - 1);
                try std.testing.expect(!seen[idx]);
                seen[idx] = true;
                completed_total += 1;
            }
            if (next_idx < total_reqs) {
                const more = try ring.enqueueBatch(reqs[next_idx..], null);
                next_idx += more.enqueued;
            }
        }
        try std.testing.expectEqual(total_reqs, completed_total);
        try std.testing.expectEqual(@as(usize, qd), ring.freeSlots());
        try std.testing.expectEqual(@as(usize, 0), ring.activeSlots());
    }
}

test "NvmeUringRunner end-to-end aligned read round-trip with backpressure" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const n_pages: usize = 80; // > QD=64 so backpressure path runs end-to-end

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/nvme_uring.bin", .{path_buf[0..dir_len]}, 0);
    defer allocator.free(path_z);

    const src = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), n_pages * PAGE_SIZE);
    defer allocator.free(src);
    const dst = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), n_pages * PAGE_SIZE);
    defer allocator.free(dst);
    @memset(dst, 0);
    for (0..n_pages) |p| {
        @memset(src[p * PAGE_SIZE .. (p + 1) * PAGE_SIZE], @intCast((p * 7 + 3) & 0xFF));
    }

    const wfd = blk: {
        if (comptime is_linux) {
            const flags: linux.O = .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true };
            const rc = linux.open(path_z.ptr, flags, 0o600);
            if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
            break :blk @as(Fd, @intCast(rc));
        } else {
            const rc = std.c.open(path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o600));
            if (rc < 0) return error.OpenFailed;
            break :blk @as(Fd, @intCast(rc));
        }
    };
    defer {
        if (comptime is_linux) _ = linux.close(wfd) else _ = std.c.close(wfd);
    }

    // Write fixture sequentially.
    var written: usize = 0;
    while (written < src.len) {
        const rc = if (comptime is_linux)
            linux.write(wfd, src.ptr + written, src.len - written)
        else
            std.c.write(wfd, src.ptr + written, src.len - written);
        if (comptime is_linux) {
            if (linux.errno(rc) != .SUCCESS) return error.WriteFailed;
            written += rc;
        } else {
            if (rc <= 0) return error.WriteFailed;
            written += @intCast(rc);
        }
    }

    // Reopen read-only (best-effort O_DIRECT on Linux, buffered fallback if tmpfs rejects it).
    const rfd = blk: {
        if (comptime is_linux) {
            const direct_flags: linux.O = .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true };
            const rc_d = linux.open(path_z.ptr, direct_flags, 0);
            if (linux.errno(rc_d) == .SUCCESS) break :blk @as(Fd, @intCast(rc_d));
            const buf_flags: linux.O = .{ .ACCMODE = .RDONLY, .CLOEXEC = true };
            const rc_b = linux.open(path_z.ptr, buf_flags, 0);
            if (linux.errno(rc_b) != .SUCCESS) return error.OpenFailed;
            break :blk @as(Fd, @intCast(rc_b));
        } else {
            const rc = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
            if (rc < 0) return error.OpenFailed;
            break :blk @as(Fd, @intCast(rc));
        }
    };
    defer {
        if (comptime is_linux) _ = linux.close(rfd) else _ = std.c.close(rfd);
    }

    var runner = NvmeUringRunner.init(.{ .queue_depth = 64, .direct_io = true });
    defer runner.deinit();

    var reqs: [n_pages]DirectReadReq = undefined;
    for (&reqs, 0..) |*r, p| {
        r.* = .{
            .offset = @intCast(p * PAGE_SIZE),
            .dst = dst[p * PAGE_SIZE .. (p + 1) * PAGE_SIZE],
            .tag = @intCast(p),
        };
    }

    var next_req: usize = 0;
    var comps: [n_pages]Completion = undefined;
    var done_total: usize = 0;
    while (done_total < n_pages) {
        if (next_req < n_pages) {
            const res = try runner.enqueueBatch(reqs[next_req..], null);
            next_req += res.enqueued;
        }
        const got = try runner.runToCompletion(rfd, comps[done_total..]);
        done_total += got;
    }

    try std.testing.expectEqual(n_pages, done_total);
    for (comps) |c| {
        try std.testing.expect(c.err == null);
        try std.testing.expectEqual(PAGE_SIZE, c.bytes_read);
    }
    try std.testing.expectEqualSlices(u8, src, dst);
    try std.testing.expectEqual(@as(u64, n_pages), runner.state.stats.completed_ok);
    try std.testing.expectEqual(@as(u64, n_pages), runner.state.stats.drained_ops);
    try std.testing.expect(runner.state.stats.backpressure_events >= 1);
}

test "DirectReadRing partial submit preserves unconsumed tail before in-flight" {
    const allocator = std.testing.allocator;
    const n_reqs: usize = 5;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), PAGE_SIZE * n_reqs);
    defer allocator.free(buf);

    var ring = DirectReadRing.init(.{ .queue_depth = 64 });
    var handles: [n_reqs]SlotHandle = undefined;
    for (0..n_reqs) |i| {
        handles[i] = try ring.enqueue(.{
            .offset = @intCast(i * PAGE_SIZE),
            .dst = buf[i * PAGE_SIZE .. (i + 1) * PAGE_SIZE],
            .tag = @intCast(100 + i),
        });
    }
    try std.testing.expectEqual(@as(usize, 5), ring.sqPending());
    try std.testing.expectEqual(@as(usize, 0), ring.sqStaged());
    try std.testing.expectEqual(@as(usize, 0), ring.in_flight);

    // Stage all 5 SQEs (modeling r.read() calls before r.submit()).
    var staged_count: usize = 0;
    while (ring.stageNextSqe()) |_| staged_count += 1;
    try std.testing.expectEqual(@as(usize, 5), staged_count);
    try std.testing.expectEqual(@as(usize, 0), ring.sqPending());
    try std.testing.expectEqual(@as(usize, 5), ring.sqStaged());
    try std.testing.expectEqual(@as(usize, 5), ring.totalPendingSubmit());
    try std.testing.expectEqual(@as(usize, 0), ring.in_flight);
    try std.testing.expectEqual(@as(usize, 5), ring.activeSlots());
    try std.testing.expectEqual(@as(usize, 59), ring.freeSlots());

    // Premature CQE for a staged (unsubmitted) slot is ignored.
    try std.testing.expectEqual(CqeAction.ignored_stale, ring.recordCqe(handles[0].user_data, PAGE_SIZE));

    // Wave 1: kernel consumes only 2 of 5 SQEs -> 2 in flight, 3 stay staged.
    try std.testing.expectEqual(@as(usize, 2), ring.confirmSubmitted(2));
    try std.testing.expectEqual(@as(usize, 2), ring.in_flight);
    try std.testing.expectEqual(@as(usize, 3), ring.sqStaged());
    try std.testing.expectEqual(@as(u64, 2), ring.stats.submitted_ops);
    // Slot 2 is still staged, not in flight.
    try std.testing.expectEqual(CqeAction.ignored_stale, ring.recordCqe(handles[2].user_data, PAGE_SIZE));

    // Complete first 2 while tail remains staged.
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(handles[0].user_data, PAGE_SIZE));
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(handles[1].user_data, PAGE_SIZE));
    try std.testing.expectEqual(@as(usize, 0), ring.in_flight);
    try std.testing.expectEqual(@as(usize, 3), ring.sqStaged());
    try std.testing.expectEqual(@as(usize, 2), ring.cqReady());

    // Wave 2: resubmitting unconsumed tail consumes 1 of 3 -> 1 in flight, 2 remain.
    try std.testing.expectEqual(@as(usize, 1), ring.confirmSubmitted(1));
    try std.testing.expectEqual(@as(usize, 1), ring.in_flight);
    try std.testing.expectEqual(@as(usize, 2), ring.sqStaged());
    try std.testing.expectEqual(@as(u64, 3), ring.stats.submitted_ops);
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(handles[2].user_data, PAGE_SIZE));

    // Wave 3: final resubmit consumes remaining 2 (clamping oversized kernel return cleanly).
    try std.testing.expectEqual(@as(usize, 2), ring.confirmSubmitted(9));
    try std.testing.expectEqual(@as(usize, 2), ring.in_flight);
    try std.testing.expectEqual(@as(usize, 0), ring.sqStaged());
    try std.testing.expectEqual(@as(usize, 0), ring.totalPendingSubmit());
    try std.testing.expectEqual(@as(u64, 5), ring.stats.submitted_ops);
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(handles[3].user_data, PAGE_SIZE));
    try std.testing.expectEqual(CqeAction.completed, ring.recordCqe(handles[4].user_data, PAGE_SIZE));

    var out: [n_reqs]Completion = undefined;
    try std.testing.expectEqual(n_reqs, ring.drainCompletions(&out));
    for (out, 0..) |c, i| {
        try std.testing.expect(c.err == null);
        try std.testing.expectEqual(@as(u64, 100 + i), c.tag);
        try std.testing.expectEqual(PAGE_SIZE, c.bytes_read);
    }
    try std.testing.expectEqual(@as(usize, 0), ring.activeSlots());
    try std.testing.expectEqual(@as(usize, 64), ring.freeSlots());
    try std.testing.expectEqual(@as(u64, 5), ring.stats.completed_ok);
    try std.testing.expectEqual(@as(u64, 5), ring.stats.drained_ops);
}
