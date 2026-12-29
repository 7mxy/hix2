const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const sdma = @import("../hal/sdma.zig");

pub const PageId = u32;
pub const NONE: u32 = std.math.maxInt(u32);

pub const Tier = enum(u8) {
    none,
    vram,
    ram,
    disk,
};

pub const TransferKind = enum(u8) {
    idle,
    h2d,
    d2h,
};

pub const SlruSeg = enum(u8) {
    none,
    probationary,
    protected,
};

pub const PageEntry = struct {
    tier: Tier = .none,
    transfer: TransferKind = .idle,
    dirty: bool = false,
    has_disk: bool = false,
    disk_loading: bool = false,
    pin_count: u16 = 0,
    freq: u8 = 0,
    cold_hits: u8 = 0,
    vram_slot: u32 = NONE,
    ram_slot: u32 = NONE,
    disk_offset: u64 = 0,
    inflight_sig: ?hal.Signal = null,
    inflight_batch_id: u32 = NONE,
};

pub const VramSlotMeta = struct {
    page_id: u32 = NONE,
    seg: SlruSeg = .none,
    prev: u32 = NONE,
    next: u32 = NONE,
};

pub const Stats = struct {
    hits_vram: u64 = 0,
    demand_misses: u64 = 0,
    misses_h2d: u64 = 0,
    prefetches_issued: u64 = 0,
    evictions_clean: u64 = 0,
    evictions_dirty_d2h: u64 = 0,
    evictions_demote_d2h: u64 = 0,
    evictions_disk: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_d2h: u64 = 0,
    bytes_disk_read: u64 = 0,
    bytes_disk_write: u64 = 0,
    sdma_transfers: u64 = 0,
    ram_slabs_released: u64 = 0,
};

pub const DiskReadVerifyFn = *const fn (ctx: *anyopaque, page_id: PageId, disk_offset: u64, buf: []const u8) anyerror!void;

pub const PoolConfig = struct {
    dev_idx: u32 = 0,
    page_bytes: usize,
    num_pages: usize,
    num_vram_slots: usize,
    max_vram_slots: usize = 0,
    num_ram_slots: usize,
    protected_ratio_pct: u8 = 25,
    promote_threshold: u8 = 2,
    aging_interval: u32 = 2048,
    disk_fd: ?util.common.Fd = null,
    disk_read_verify_ctx: ?*anyopaque = null,
    disk_read_verify_fn: ?DiskReadVerifyFn = null,
    vram_kind: hal.MemKind = .device_cached,
    external_vram: bool = false,
    initial_slot_vas: ?[]const u64 = null,
    sdma_lane: hal.SdmaLane = .bulk,
    non_inclusive: bool = false,
};

pub const RDNA1_SDMA_MIN_BYTES: usize = 4 * 1024 * 1024;

/// When `--sdma` is enabled on RDNA1 (`gfx101x`), route sub-4 MiB H2D transfers
/// (e.g. single-expert decode misses) through `q_copy` compute blit while keeping
/// `>= 4 MiB` batches (prefill stages) on SDMA.
pub fn shouldUseSdmaForH2d(
    dev: hal.DeviceHAL,
    dev_idx: u32,
    lane: hal.SdmaLane,
    total_bytes: usize,
    has_q_copy: bool,
) bool {
    if (!dev.sdmaSupported(dev_idx, lane)) return false;
    const tgt = dev.gfxTarget(dev_idx);
    const is_rdna1 = (tgt >= 100100 and tgt < 100300);
    if (is_rdna1 and has_q_copy and total_bytes < RDNA1_SDMA_MIN_BYTES) return false;
    return true;
}

pub const DISK_ALIGN: usize = 4096;

pub fn alignDiskSize(n: usize) usize {
    return std.mem.alignForward(usize, n, DISK_ALIGN);
}

pub fn isDiskAligned(ptr: [*]const u8, len: usize, offset: u64) bool {
    return ((@intFromPtr(ptr) | len | @as(usize, @truncate(offset))) & (DISK_ALIGN - 1)) == 0;
}

pub const OpenedDiskFile = struct {
    fd: util.common.Fd,
    direct: bool,
};

pub fn openDirectOrBuffered(path_z: [*:0]const u8) !OpenedDiskFile {
    if (comptime is_linux) {
        const fd_rc = linux.open(
            path_z,
            .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true },
            0o600,
        );
        if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
        const fd: util.common.Fd = @intCast(fd_rc);

        const get_rc = linux.fcntl(fd, linux.F.GETFL, 0);
        if (linux.errno(get_rc) == .SUCCESS) {
            const direct_flag: u32 = @bitCast(linux.O{ .DIRECT = true });
            const set_rc = linux.fcntl(fd, linux.F.SETFL, get_rc | @as(usize, direct_flag));
            if (linux.errno(set_rc) == .SUCCESS) {
                return .{ .fd = fd, .direct = true };
            }
        }
        return .{ .fd = fd, .direct = false };
    } else if (comptime builtin.os.tag == .windows) {
        const fd = try util.common.openFd(path_z, .rdwr_creat_excl_nofollow, 0o600);
        return .{ .fd = fd, .direct = false };
    } else {
        const rc = std.c.open(
            path_z,
            .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true },
            @as(std.c.mode_t, 0o600),
        );
        if (rc < 0) return error.OpenFailed;
        return .{ .fd = @intCast(rc), .direct = false };
    }
}

pub fn preadExactFd(fd: util.common.Fd, dst: []u8, offset: u64) !void {
    return util.common.preadExactFd(fd, dst, offset);
}

pub const pwriteExactFd = util.common.pwriteExactFd;

const IoUringType = if (is_linux) linux.IoUring else void;

/// Reusable `io_uring` helper (`QD=32..64`) with `IORING_REGISTER_BUFFERS` fixed-buffer support
/// in <= 1 GiB chunks and automatic fallback to `pread`/`pwrite` if `IoUring.init` fails.
pub const DirectIoRing = struct {
    pub const RING_ENTRIES: u16 = 64;
    pub const WAVE_QD: usize = 32;
    pub const MAX_BATCH_QD: usize = 64;
    pub const FIXED_CHUNK_BYTES: usize = 1024 * 1024 * 1024;

    pub const OpKind = enum { read, write };
    pub const IoOp = struct {
        op: OpKind,
        buf: [*]u8,
        len: usize,
        offset: u64,
    };

    allocator: std.mem.Allocator,
    ring: ?IoUringType = null,
    reg_iovecs: []util.common.IoVec = &.{},
    buffers_registered: bool = false,

    pub fn init(allocator: std.mem.Allocator) DirectIoRing {
        const ring_opt: ?IoUringType = if (comptime is_linux)
            (linux.IoUring.init(RING_ENTRIES, 0) catch null)
        else
            null;
        return .{
            .allocator = allocator,
            .ring = ring_opt,
        };
    }

    pub fn deinit(self: *DirectIoRing) void {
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
    }

    pub fn registerBuffer(self: *DirectIoRing, base: [*]u8, total_len: usize) void {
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
        const iovs = self.allocator.alloc(util.common.IoVec, n_chunks) catch return;
        var pos: usize = 0;
        for (0..n_chunks) |i| {
            const chunk_len = @min(total_len - pos, FIXED_CHUNK_BYTES);
            iovs[i] = .{
                .base = base + pos,
                .len = chunk_len,
            };
            pos += chunk_len;
        }
        r.register_buffers(iovs) catch {
            self.allocator.free(iovs);
            return;
        };
        self.reg_iovecs = iovs;
        self.buffers_registered = true;
    }

    fn findRegisteredChunk(self: *const DirectIoRing, ptr: [*]const u8, len: usize) ?u16 {
        if (!self.buffers_registered or len == 0) return null;
        const addr = @intFromPtr(ptr);
        const end = addr +% len;
        if (end < addr) return null;
        for (self.reg_iovecs, 0..) |iov, idx| {
            const c_start = @intFromPtr(iov.base);
            const c_end = c_start + iov.len;
            if (addr >= c_start and end <= c_end) {
                return @intCast(idx);
            }
        }
        return null;
    }

    fn execFallbackOp(fd: util.common.Fd, io_op: IoOp) !void {
        switch (io_op.op) {
            .read => try preadExactFd(fd, io_op.buf[0..io_op.len], io_op.offset),
            .write => try pwriteExactFd(fd, io_op.buf[0..io_op.len], io_op.offset),
        }
    }

    /// Submits up to `RING_ENTRIES` ops asynchronously into `io_uring`.
    /// Returns the number of pending CQEs for `waitBatch` (0 when synchronous fallback ran).
    pub fn submitBatchAsync(self: *DirectIoRing, fd: util.common.Fd, ops: []const IoOp) !usize {
        if (ops.len == 0) return 0;
        if (comptime !is_linux) {
            for (ops) |op| try execFallbackOp(fd, op);
            return 0;
        } else {
            const r = &(self.ring orelse {
                for (ops) |op| try execFallbackOp(fd, op);
                return 0;
            });
            if (ops.len > RING_ENTRIES) return error.BatchTooLarge;

            for (ops, 0..) |op, idx| {
                if (self.findRegisteredChunk(op.buf, op.len)) |buf_idx| {
                    var iov = util.common.IoVec{ .base = op.buf, .len = op.len };
                    _ = switch (op.op) {
                        .read => try r.read_fixed(@intCast(idx), fd, &iov, op.offset, buf_idx),
                        .write => try r.write_fixed(@intCast(idx), fd, &iov, op.offset, buf_idx),
                    };
                } else {
                    _ = switch (op.op) {
                        .read => try r.read(@intCast(idx), fd, .{ .buffer = op.buf[0..op.len] }, op.offset),
                        .write => try r.write(@intCast(idx), fd, op.buf[0..op.len], op.offset),
                    };
                }
            }
            _ = try r.submit();
            return ops.len;
        }
    }

    pub fn waitBatch(self: *DirectIoRing, fd: util.common.Fd, ops: []const IoOp, pending_count: usize) !void {
        if (pending_count == 0) return;
        if (comptime !is_linux) return;
        const r = &(self.ring orelse return);

        var cqes: [RING_ENTRIES]linux.io_uring_cqe = undefined;
        var done: usize = 0;
        var first_err: ?anyerror = null;
        while (done < pending_count) {
            const n = r.copy_cqes(&cqes, 1) catch |err| {
                if (first_err == null) first_err = err;
                break;
            };
            for (cqes[0..n]) |cqe| {
                done += 1;
                const idx: usize = @intCast(cqe.user_data);
                const op = ops[idx];
                if (cqe.res < 0) {
                    const neg_err: linux.E = @fromBackingInt(@intCast(@as(u16, @intCast(-cqe.res))));
                    if (neg_err == .INTR or neg_err == .AGAIN) {
                        execFallbackOp(fd, op) catch |err| {
                            if (first_err == null) first_err = err;
                        };
                    } else if (first_err == null) {
                        first_err = if (op.op == .read) error.ReadFailed else error.WriteFailed;
                    }
                } else {
                    const got: usize = @intCast(cqe.res);
                    if (got < op.len) {
                        if (got == 0) {
                            if (first_err == null) {
                                first_err = if (op.op == .read) error.UnexpectedEof else error.WriteFailed;
                            }
                        } else {
                            const rem = IoOp{
                                .op = op.op,
                                .buf = op.buf + got,
                                .len = op.len - got,
                                .offset = op.offset + got,
                            };
                            execFallbackOp(fd, rem) catch |err| {
                                if (first_err == null) first_err = err;
                            };
                        }
                    }
                }
            }
        }
        if (first_err) |err| return err;
    }

    pub fn submitAndWaitBatch(self: *DirectIoRing, fd: util.common.Fd, ops: []const IoOp) !void {
        var pos: usize = 0;
        while (pos < ops.len) {
            const take = @min(ops.len - pos, MAX_BATCH_QD);
            const chunk = ops[pos .. pos + take];
            const pending = try self.submitBatchAsync(fd, chunk);
            try self.waitBatch(fd, chunk, pending);
            pos += take;
        }
    }
};

/// Shared 3-tier virtual page pool (VRAM <-> Pinned Host RAM <-> Disk) with scan-resistant
/// SLRU eviction, AQL/HIP signal pin-guards, and cross-queue async DMA overlap.
/// Supports both KV blocks and MoE expert slabs without touching compute kernels.
pub const VirtualPagePool = struct {
    pub const BLIT_DESC_RING_CAP: usize = 4096;

    const InflightBatch = struct {
        sig: hal.Signal,
        page_start: usize,
        page_count: usize,
        desc_start: usize,
        desc_count: usize,
        seq: u64,
    };

    const PendingSwap = struct {
        promote_pid: PageId,
        victim_pid: PageId,
        rslot: u32,
        was_dirty: bool,
    };

    const AsyncDiskPrefetch = struct {
        thread: std.Thread = undefined,
        fd: util.common.Fd,
        verify_ctx: ?*anyopaque,
        verify_fn: ?DiskReadVerifyFn,
        pids: []PageId,
        ops: []DirectIoRing.IoOp,
        worker_count: usize,
        first_err: ?anyerror = null,

        fn run(self: *@This()) void {
            runDiskVerifyAndReadWorkers(
                self.fd,
                self.pids,
                self.ops,
                self.verify_ctx,
                self.verify_fn,
                true,
                self.worker_count,
            ) catch |err| {
                self.first_err = err;
            };
        }
    };

    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    cfg: PoolConfig,
    active_vram_slots: usize,
    max_vram_slots: usize,
    prot_cap: usize,

    vram_buf: ?hal.GpuBuf = null,
    ram_buf: ?hal.GpuBuf = null,
    blit_desc_buf: ?hal.GpuBuf = null,
    blit_desc_pos: usize = 0,
    io_ring: ?DirectIoRing = null,
    host_vram_emu: ?[]u8 = null,
    host_ram_emu: ?[]align(DISK_ALIGN) u8 = null,
    swap_buf: ?hal.GpuBuf = null,
    swap_emu: ?[]u8 = null,
    swap_sig: ?hal.Signal = null,
    swap_pending: ?PendingSwap = null,
    async_disk_job: ?*AsyncDiskPrefetch = null,

    entries: []PageEntry,
    page_copy_bytes: ?[]u32 = null,
    vram_slots: []VramSlotMeta,
    slot_vas: []u64,
    vram_free: []u32,
    vram_free_len: usize,
    vram_unused: []u32,
    vram_unused_len: usize,
    ram_free: []u32,
    ram_free_len: usize,
    access_clock: u32 = 0,
    inflight_pages: std.ArrayList(u32) = .empty,
    inflight_batches: std.ArrayList(InflightBatch) = .empty,
    inflight_batch_pages: std.ArrayList(u32) = .empty,
    next_batch_seq: u64 = 1,
    scratch_ops: std.ArrayList(DirectIoRing.IoOp) = .empty,
    scratch_staged_pids: std.ArrayList(PageId) = .empty,
    scratch_miss_pids: std.ArrayList(PageId) = .empty,
    scratch_miss_descs: std.ArrayList(abi.Hix2BlitDesc) = .empty,
    scratch_wait_sigs: std.ArrayList(hal.Signal) = .empty,
    scratch_sdma_segs: std.ArrayList(hal.SdmaCopySeg) = .empty,

    prob_head: u32 = NONE,
    prob_tail: u32 = NONE,
    prob_len: usize = 0,
    prot_head: u32 = NONE,
    prot_tail: u32 = NONE,
    prot_len: usize = 0,

    stats: Stats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        cfg: PoolConfig,
    ) !VirtualPagePool {
        if (cfg.page_bytes == 0 or (cfg.page_bytes & 255) != 0) return error.InvalidAlignment;
        if (cfg.num_pages == 0 or cfg.num_vram_slots == 0) return error.InvalidArgs;
        const max_vram_slots = if (cfg.max_vram_slots > 0)
            @max(cfg.max_vram_slots, cfg.num_vram_slots)
        else
            cfg.num_vram_slots;
        if (cfg.external_vram) {
            const init_vas = cfg.initial_slot_vas orelse return error.InvalidArgs;
            if (init_vas.len < cfg.num_vram_slots) return error.InvalidArgs;
        }

        const prot_cap = computeProtCap(cfg.num_vram_slots, cfg.protected_ratio_pct);

        const entries = try allocator.alloc(PageEntry, cfg.num_pages);
        errdefer allocator.free(entries);
        const vram_slots = try allocator.alloc(VramSlotMeta, max_vram_slots);
        errdefer allocator.free(vram_slots);
        const slot_vas = try allocator.alloc(u64, max_vram_slots);
        errdefer allocator.free(slot_vas);
        const vram_free = try allocator.alloc(u32, max_vram_slots);
        errdefer allocator.free(vram_free);
        const vram_unused = try allocator.alloc(u32, max_vram_slots);
        errdefer allocator.free(vram_unused);
        const ram_free = try allocator.alloc(u32, cfg.num_ram_slots);
        errdefer allocator.free(ram_free);

        var self = VirtualPagePool{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .cfg = cfg,
            .active_vram_slots = cfg.num_vram_slots,
            .max_vram_slots = max_vram_slots,
            .prot_cap = prot_cap,
            .entries = entries,
            .vram_slots = vram_slots,
            .slot_vas = slot_vas,
            .vram_free = vram_free,
            .vram_free_len = cfg.num_vram_slots,
            .vram_unused = vram_unused,
            .vram_unused_len = max_vram_slots - cfg.num_vram_slots,
            .ram_free = ram_free,
            .ram_free_len = cfg.num_ram_slots,
        };

        @memset(self.entries, .{});
        @memset(self.vram_slots, .{});
        @memset(self.slot_vas, 0);
        for (0..cfg.num_vram_slots) |s| {
            self.vram_free[s] = @intCast(cfg.num_vram_slots - 1 - s);
        }
        for (cfg.num_vram_slots..max_vram_slots, 0..) |s, idx| {
            self.vram_unused[idx] = @intCast(max_vram_slots - 1 - (s - cfg.num_vram_slots));
        }
        for (0..cfg.num_ram_slots) |s| {
            self.ram_free[s] = @intCast(cfg.num_ram_slots - 1 - s);
        }

        const vram_bytes = cfg.num_vram_slots * cfg.page_bytes;
        const ram_bytes = cfg.num_ram_slots * cfg.page_bytes;
        if (cfg.external_vram) {
            const init_vas = cfg.initial_slot_vas.?;
            @memcpy(self.slot_vas[0..cfg.num_vram_slots], init_vas[0..cfg.num_vram_slots]);
            if (device) |dev| {
                if (ram_bytes > 0) {
                    self.ram_buf = try dev.allocMem(cfg.dev_idx, ram_bytes, .host_pinned);
                }
                errdefer if (self.ram_buf) |rb| dev.freeMem(rb);
                self.blit_desc_buf = try dev.allocMem(cfg.dev_idx, BLIT_DESC_RING_CAP * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
            } else if (ram_bytes > 0) {
                const hre = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), ram_bytes);
                @memset(hre, 0);
                self.host_ram_emu = hre;
            }
        } else if (device) |dev| {
            self.vram_buf = try dev.allocMem(cfg.dev_idx, vram_bytes, cfg.vram_kind);
            errdefer if (self.vram_buf) |vb| dev.freeMem(vb);
            for (0..cfg.num_vram_slots) |s| {
                self.slot_vas[s] = self.vram_buf.?.va + @as(u64, s) * cfg.page_bytes;
            }
            if (ram_bytes > 0) {
                self.ram_buf = try dev.allocMem(cfg.dev_idx, ram_bytes, .host_pinned);
            }
            errdefer if (self.ram_buf) |rb| dev.freeMem(rb);
            self.blit_desc_buf = try dev.allocMem(cfg.dev_idx, BLIT_DESC_RING_CAP * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        } else {
            self.host_vram_emu = try allocator.alloc(u8, vram_bytes);
            errdefer if (self.host_vram_emu) |hv| allocator.free(hv);
            @memset(self.host_vram_emu.?, 0);
            const emu_base = @intFromPtr(self.host_vram_emu.?.ptr);
            for (0..cfg.num_vram_slots) |s| {
                self.slot_vas[s] = emu_base + @as(u64, s) * cfg.page_bytes;
            }
            if (ram_bytes > 0) {
                const hre = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), ram_bytes);
                @memset(hre, 0);
                self.host_ram_emu = hre;
            }
        }
        if (cfg.disk_fd != null) {
            var ring = DirectIoRing.init(allocator);
            const reg_base: ?[*]u8 = if (self.ram_buf) |rb| rb.host_ptr else if (self.host_ram_emu) |hr| hr.ptr else null;
            if (reg_base) |base| {
                ring.registerBuffer(base, ram_bytes);
            }
            self.io_ring = ring;
        }
        return self;
    }

    pub fn deinit(self: *VirtualPagePool) void {
        self.drainAll() catch {};
        if (self.device) |dev| {
            if (self.swap_sig) |sig| {
                dev.freeSignal(self.cfg.dev_idx, sig);
                self.swap_sig = null;
            }
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].inflight_sig) |sig| {
                    dev.freeSignal(self.cfg.dev_idx, sig);
                    self.entries[pid].inflight_sig = null;
                }
            }
            for (self.inflight_batches.items) |b| {
                dev.freeSignal(self.cfg.dev_idx, b.sig);
            }
        }
        if (self.io_ring) |*ir| ir.deinit();
        self.inflight_pages.deinit(self.allocator);
        self.inflight_batches.deinit(self.allocator);
        self.inflight_batch_pages.deinit(self.allocator);
        self.scratch_ops.deinit(self.allocator);
        self.scratch_staged_pids.deinit(self.allocator);
        self.scratch_miss_pids.deinit(self.allocator);
        self.scratch_miss_descs.deinit(self.allocator);
        self.scratch_wait_sigs.deinit(self.allocator);
        self.scratch_sdma_segs.deinit(self.allocator);
        if (self.device) |dev| {
            if (self.swap_buf) |sb| dev.freeMem(sb);
            if (self.blit_desc_buf) |db| dev.freeMem(db);
            if (self.ram_buf) |rb| dev.freeMem(rb);
            if (self.vram_buf) |vb| dev.freeMem(vb);
        } else {
            if (self.swap_emu) |se| self.allocator.free(se);
            if (self.host_ram_emu) |hr| self.allocator.free(hr);
            if (self.host_vram_emu) |hv| self.allocator.free(hv);
        }
        self.allocator.free(self.entries);
        if (self.page_copy_bytes) |pcb| self.allocator.free(pcb);
        self.allocator.free(self.vram_slots);
        self.allocator.free(self.slot_vas);
        self.allocator.free(self.vram_free);
        self.allocator.free(self.vram_unused);
        self.allocator.free(self.ram_free);
    }

    fn computeProtCap(active_slots: usize, ratio_pct: u8) usize {
        if (active_slots < 2) return 0;
        return @min(active_slots - 1, @max(@as(usize, 1), (active_slots * ratio_pct) / 100));
    }

    fn recomputeProtCap(self: *VirtualPagePool) void {
        self.prot_cap = computeProtCap(self.active_vram_slots, self.cfg.protected_ratio_pct);
        while (self.prot_len > self.prot_cap) {
            const demote = self.findDemoteCandidateInProt() orelse self.prot_tail;
            if (demote == NONE) break;
            self.slruUnlink(demote);
            self.slruInsertHead(demote, .probationary);
        }
    }

    pub fn activeVramSlots(self: *const VirtualPagePool) usize {
        return self.active_vram_slots;
    }

    pub fn vramSlotVa(self: *const VirtualPagePool, slot: u32) u64 {
        std.debug.assert(slot < self.max_vram_slots);
        std.debug.assert(self.slot_vas[slot] != 0);
        return self.slot_vas[slot];
    }

    pub fn ramSlotVa(self: *const VirtualPagePool, slot: u32) u64 {
        std.debug.assert(slot < self.cfg.num_ram_slots);
        const off = @as(u64, slot) * self.cfg.page_bytes;
        if (self.ram_buf) |rb| return rb.va + off;
        return @intFromPtr(self.host_ram_emu.?.ptr) + off;
    }

    pub fn ramSlotSlice(self: *VirtualPagePool, slot: u32) ?[]u8 {
        if (slot >= self.cfg.num_ram_slots) return null;
        const off = @as(usize, slot) * self.cfg.page_bytes;
        if (self.ram_buf) |rb| {
            const hp = rb.host_ptr orelse return null;
            return hp[off .. off + self.cfg.page_bytes];
        }
        if (self.host_ram_emu) |hr| return hr[off .. off + self.cfg.page_bytes];
        return null;
    }

    pub fn vramSlotEmuSlice(self: *VirtualPagePool, slot: u32) ?[]u8 {
        if (self.device != null or slot >= self.max_vram_slots) return null;
        const va = self.slot_vas[slot];
        if (va == 0) return null;
        return @as([*]u8, @ptrFromInt(va))[0..self.cfg.page_bytes];
    }

    pub fn isResidentInVram(self: *const VirtualPagePool, page_id: PageId) bool {
        if (page_id >= self.cfg.num_pages) return false;
        const e = self.entries[page_id];
        return e.tier == .vram and e.transfer == .idle;
    }

    pub fn hasHostRamSlab(self: *const VirtualPagePool, page_id: PageId) bool {
        if (page_id >= self.cfg.num_pages) return false;
        const e = self.entries[page_id];
        return e.ram_slot != NONE and e.transfer == .idle and !e.disk_loading;
    }

    pub fn ramSlabSliceForPage(self: *VirtualPagePool, page_id: PageId) ?[]u8 {
        if (page_id >= self.cfg.num_pages) return null;
        const e = self.entries[page_id];
        if (e.ram_slot == NONE or e.transfer != .idle or e.disk_loading) return null;
        return self.ramSlotSlice(e.ram_slot);
    }

    pub fn ramSlabVaForPage(self: *const VirtualPagePool, page_id: PageId) u64 {
        if (page_id >= self.cfg.num_pages) return 0;
        const e = self.entries[page_id];
        if (e.ram_slot == NONE or e.transfer != .idle or e.disk_loading) return 0;
        return self.ramSlotVa(e.ram_slot);
    }

    pub fn allocFreeVramSlot(self: *VirtualPagePool) !u32 {
        if (self.vram_free_len == 0) return error.OutOfMemory;
        self.vram_free_len -= 1;
        return self.vram_free[self.vram_free_len];
    }

    pub fn freeVramSlotRaw(self: *VirtualPagePool, slot: u32) void {
        if (slot == NONE or slot >= self.max_vram_slots) return;
        self.slruUnlink(slot);
        self.vram_slots[slot] = .{};
        std.debug.assert(self.vram_free_len < self.max_vram_slots);
        self.vram_free[self.vram_free_len] = slot;
        self.vram_free_len += 1;
    }

    pub fn bindVramPage(self: *VirtualPagePool, page_id: PageId, vram_slot: u32) void {
        std.debug.assert(page_id < self.cfg.num_pages and vram_slot < self.max_vram_slots);
        const e = &self.entries[page_id];
        e.tier = .vram;
        e.transfer = .idle;
        e.dirty = false;
        e.vram_slot = vram_slot;
        self.vram_slots[vram_slot].page_id = page_id;
        if (self.vram_slots[vram_slot].seg == .none) {
            self.slruInsertProbHead(vram_slot);
        }
    }

    pub fn allocRamSlot(self: *VirtualPagePool) !u32 {
        if (self.ram_free_len == 0) return error.OutOfMemory;
        self.ram_free_len -= 1;
        return self.ram_free[self.ram_free_len];
    }

    pub fn freeRamSlot(self: *VirtualPagePool, slot: u32) void {
        if (slot == NONE or slot >= self.cfg.num_ram_slots) return;
        std.debug.assert(self.ram_free_len < self.cfg.num_ram_slots);
        self.ram_free[self.ram_free_len] = slot;
        self.ram_free_len += 1;
    }

    pub fn bindRamPage(self: *VirtualPagePool, page_id: PageId, ram_slot: u32, dirty: bool) void {
        std.debug.assert(page_id < self.cfg.num_pages and ram_slot < self.cfg.num_ram_slots);
        const e = &self.entries[page_id];
        e.tier = .ram;
        e.transfer = .idle;
        e.dirty = dirty;
        e.ram_slot = ram_slot;
    }

    pub fn bindDiskPage(self: *VirtualPagePool, page_id: PageId, disk_offset: u64) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const e = &self.entries[page_id];
        e.tier = .disk;
        e.transfer = .idle;
        e.dirty = false;
        e.has_disk = true;
        e.disk_offset = disk_offset;
    }

    pub fn markDirty(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].dirty = true;
    }

    pub fn pin(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].pin_count +|= 1;
    }

    pub fn unpin(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        if (self.entries[page_id].pin_count > 0) {
            self.entries[page_id].pin_count -= 1;
        }
    }

    // -----------------------------------------------------------------------
    // O(1) Intrusive SLRU (Probationary + Protected queues over vram_slots)
    // -----------------------------------------------------------------------

    fn slruUnlink(self: *VirtualPagePool, slot: u32) void {
        const m = &self.vram_slots[slot];
        if (m.seg == .none) return;
        const head: *u32 = if (m.seg == .probationary) &self.prob_head else &self.prot_head;
        const tail: *u32 = if (m.seg == .probationary) &self.prob_tail else &self.prot_tail;
        const len_p: *usize = if (m.seg == .probationary) &self.prob_len else &self.prot_len;

        if (m.prev != NONE) {
            self.vram_slots[m.prev].next = m.next;
        } else {
            head.* = m.next;
        }
        if (m.next != NONE) {
            self.vram_slots[m.next].prev = m.prev;
        } else {
            tail.* = m.prev;
        }
        m.prev = NONE;
        m.next = NONE;
        m.seg = .none;
        len_p.* -= 1;
    }

    fn slruInsertHead(self: *VirtualPagePool, slot: u32, seg: SlruSeg) void {
        std.debug.assert(seg != .none);
        const m = &self.vram_slots[slot];
        std.debug.assert(m.seg == .none);
        const head: *u32 = if (seg == .probationary) &self.prob_head else &self.prot_head;
        const tail: *u32 = if (seg == .probationary) &self.prob_tail else &self.prot_tail;
        const len_p: *usize = if (seg == .probationary) &self.prob_len else &self.prot_len;

        m.seg = seg;
        m.prev = NONE;
        m.next = head.*;
        if (head.* != NONE) {
            self.vram_slots[head.*].prev = slot;
        } else {
            tail.* = slot;
        }
        head.* = slot;
        len_p.* += 1;
    }

    fn slruInsertProbHead(self: *VirtualPagePool, slot: u32) void {
        self.slruInsertHead(slot, .probationary);
    }

    fn bumpFrequency(self: *VirtualPagePool, page_id: PageId) void {
        self.entries[page_id].freq +|= 1;
        self.entries[page_id].cold_hits = 0;
        if (self.cfg.aging_interval > 0) {
            self.access_clock += 1;
            if (self.access_clock >= self.cfg.aging_interval) {
                self.access_clock = 0;
                for (self.entries) |*ent| {
                    ent.freq >>= 1;
                }
            }
        }
    }

    /// Frequency-guarded promotion and recency update.
    /// When `is_scan` is true (e.g. bursty prefill sweeps), pages stay in their
    /// segment and do not inflate `freq` or evict hot protected entries.
    pub fn touchEx(self: *VirtualPagePool, page_id: PageId, is_scan: bool) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const slot = self.entries[page_id].vram_slot;
        if (slot == NONE) return;
        if (!is_scan) {
            self.bumpFrequency(page_id);
        }
        const seg = self.vram_slots[slot].seg;
        if (seg == .protected) {
            if (!is_scan and self.prot_head != slot) {
                self.slruUnlink(slot);
                self.slruInsertHead(slot, .protected);
            }
            return;
        }
        if (seg == .probationary and !is_scan and self.prot_cap > 0 and self.entries[page_id].freq >= self.cfg.promote_threshold) {
            self.slruUnlink(slot);
            self.slruInsertHead(slot, .protected);
            if (self.prot_len > self.prot_cap) {
                const demote = self.findDemoteCandidateInProt() orelse self.prot_tail;
                if (demote != NONE) {
                    self.slruUnlink(demote);
                    self.slruInsertHead(demote, .probationary);
                }
            }
            return;
        }
        if (seg == .probationary and self.prob_head != slot) {
            self.slruUnlink(slot);
            self.slruInsertHead(slot, .probationary);
        }
    }

    /// Promotes hits in probationary -> protected (subject to `promote_threshold`),
    /// and moves protected hits to protected head.
    pub fn touch(self: *VirtualPagePool, page_id: PageId) void {
        self.touchEx(page_id, false);
    }

    // -----------------------------------------------------------------------
    // Async Transfer Tracking & Completion
    // -----------------------------------------------------------------------

    fn releaseRamSlabOnPromote(self: *VirtualPagePool, e: *PageEntry) void {
        if (!self.cfg.non_inclusive or e.ram_slot == NONE) return;
        self.freeRamSlot(e.ram_slot);
        e.ram_slot = NONE;
        self.stats.ram_slabs_released += 1;
    }

    fn finishH2dPage(self: *VirtualPagePool, page_id: PageId) void {
        const e = &self.entries[page_id];
        e.transfer = .idle;
        e.tier = .vram;
        if (e.vram_slot != NONE and self.vram_slots[e.vram_slot].seg == .none) {
            self.slruInsertProbHead(e.vram_slot);
        }
        if (self.swap_pending) |sp| {
            if (sp.promote_pid == page_id) {
                const sb_slice = self.swap_buf.?.host_ptr.?[0..self.cfg.page_bytes];
                @memcpy(self.ramSlotSlice(sp.rslot).?, sb_slice);
                e.ram_slot = NONE;
                const ve = &self.entries[sp.victim_pid];
                ve.vram_slot = NONE;
                ve.ram_slot = sp.rslot;
                ve.tier = .ram;
                ve.transfer = .idle;
                ve.dirty = false;
                if (sp.was_dirty) {
                    self.stats.evictions_dirty_d2h += 1;
                } else {
                    self.stats.evictions_clean += 1;
                    self.stats.evictions_demote_d2h += 1;
                }
                self.stats.bytes_d2h += self.cfg.page_bytes;
                self.stats.misses_h2d += 1;
                self.stats.bytes_h2d += self.cfg.page_bytes;
                self.stats.ram_slabs_released += 1;
                self.swap_pending = null;
                return;
            }
        }
        self.releaseRamSlabOnPromote(e);
    }

    fn completeTransfer(self: *VirtualPagePool, page_id: PageId) void {
        const e = &self.entries[page_id];
        if (e.inflight_sig) |sig| {
            if (self.device) |dev| dev.freeSignal(self.cfg.dev_idx, sig);
            e.inflight_sig = null;
        }
        switch (e.transfer) {
            .h2d => self.finishH2dPage(page_id),
            .d2h => {
                e.transfer = .idle;
                const slot = e.vram_slot;
                if (slot != NONE) {
                    self.slruUnlink(slot);
                    self.vram_slots[slot] = .{};
                    self.vram_free[self.vram_free_len] = slot;
                    self.vram_free_len += 1;
                    e.vram_slot = NONE;
                }
                e.tier = if (e.ram_slot != NONE) .ram else if (e.has_disk) .disk else .none;
            },
            .idle => {},
        }
    }

    fn completeBatch(self: *VirtualPagePool, batch_idx: usize) void {
        const b = self.inflight_batches.items[batch_idx];
        if (self.device) |dev| dev.freeSignal(self.cfg.dev_idx, b.sig);
        const pages = self.inflight_batch_pages.items[b.page_start .. b.page_start + b.page_count];
        for (pages) |pid| {
            const e = &self.entries[pid];
            e.inflight_sig = null;
            e.inflight_batch_id = NONE;
            if (e.transfer == .h2d) {
                self.finishH2dPage(pid);
            }
        }
        if (b.page_count > 0) {
            const total_len = self.inflight_batch_pages.items.len;
            const rm_end = b.page_start + b.page_count;
            if (rm_end < total_len) {
                std.mem.copyForwards(
                    u32,
                    self.inflight_batch_pages.items[b.page_start .. total_len - b.page_count],
                    self.inflight_batch_pages.items[rm_end..total_len],
                );
            }
            self.inflight_batch_pages.items.len = total_len - b.page_count;
            for (self.inflight_batches.items, 0..) |*ib, bi| {
                if (bi != batch_idx and ib.page_start > b.page_start) {
                    ib.page_start -= b.page_count;
                }
            }
        }
        _ = self.inflight_batches.swapRemove(batch_idx);
        if (batch_idx < self.inflight_batches.items.len) {
            const moved = self.inflight_batches.items[batch_idx];
            const moved_pages = self.inflight_batch_pages.items[moved.page_start .. moved.page_start + moved.page_count];
            for (moved_pages) |pid| {
                if (self.entries[pid].inflight_batch_id != NONE) {
                    self.entries[pid].inflight_batch_id = @intCast(batch_idx);
                }
            }
        }
        if (self.inflight_batches.items.len == 0) {
            self.inflight_batch_pages.clearRetainingCapacity();
        }
    }

    fn waitQueueHandle(self: *const VirtualPagePool, _: hal.DeviceHAL) hal.QueueHandle {
        if (self.q_copy) |q| return q;
        return .{ .dev_idx = self.cfg.dev_idx, .idx = std.math.maxInt(usize) };
    }

    fn waitBatchTransfer(self: *VirtualPagePool, batch_idx: usize) hal.Error!void {
        if (self.device) |dev| {
            const q = self.waitQueueHandle(dev);
            var sig = self.inflight_batches.items[batch_idx].sig;
            try dev.waitSignal(q, &sig, 30_000_000_000);
        }
        self.completeBatch(batch_idx);
    }

    fn findOverlappingBatch(self: *const VirtualPagePool, start: usize, count: usize) ?usize {
        const end = start + count;
        var best_bi: ?usize = null;
        var best_seq: u64 = std.math.maxInt(u64);
        for (self.inflight_batches.items, 0..) |b, bi| {
            const b_end = b.desc_start + b.desc_count;
            if (b.desc_start < end and start < b_end and b.seq < best_seq) {
                best_seq = b.seq;
                best_bi = bi;
            }
        }
        return best_bi;
    }

    /// Reaps any finished async H2D/D2H transfers without blocking.
    pub fn pollCompletions(self: *VirtualPagePool) void {
        const dev = self.device orelse return;
        if (self.swap_sig) |*sig| {
            if (dev.pollSignal(sig)) {
                dev.freeSignal(self.cfg.dev_idx, sig.*);
                self.swap_sig = null;
            }
        }
        var i: usize = 0;
        while (i < self.inflight_pages.items.len) {
            const pid = self.inflight_pages.items[i];
            const e = &self.entries[pid];
            if (e.transfer == .idle) {
                _ = self.inflight_pages.swapRemove(i);
                continue;
            }
            const done = if (e.inflight_sig) |*sig| dev.pollSignal(sig) else true;
            if (done) {
                self.completeTransfer(pid);
                _ = self.inflight_pages.swapRemove(i);
            } else {
                i += 1;
            }
        }
        var bi: usize = 0;
        while (bi < self.inflight_batches.items.len) {
            var sig = self.inflight_batches.items[bi].sig;
            if (dev.pollSignal(&sig)) {
                self.completeBatch(bi);
            } else {
                bi += 1;
            }
        }
    }

    fn flushPendingSwapIfVictim(self: *VirtualPagePool, pid: PageId) hal.Error!void {
        if (self.swap_pending) |sp| {
            if (sp.victim_pid == pid) {
                try self.waitPageTransfer(sp.promote_pid);
            }
        }
    }

    fn waitPageTransfer(self: *VirtualPagePool, page_id: PageId) hal.Error!void {
        try self.flushPendingSwapIfVictim(page_id);
        const e = &self.entries[page_id];
        if (e.transfer == .idle) return;
        if (e.inflight_sig == null and e.inflight_batch_id != NONE) {
            try self.waitBatchTransfer(e.inflight_batch_id);
            return;
        }
        if (self.device) |dev| {
            if (e.inflight_sig) |*sig| {
                const q = self.waitQueueHandle(dev);
                try dev.waitSignal(q, sig, 30_000_000_000);
            }
        }
        self.completeTransfer(page_id);
        for (self.inflight_pages.items, 0..) |pid, idx| {
            if (pid == page_id) {
                _ = self.inflight_pages.swapRemove(idx);
                break;
            }
        }
    }

    pub fn drainAll(self: *VirtualPagePool) !void {
        // Always drain background SSD->RAM staging first before touching RAM slots or disk_fd.
        var disk_err: ?anyerror = null;
        self.joinAsyncDiskPrefetch() catch |err| {
            disk_err = err;
        };
        if (self.swap_sig) |*sig| {
            if (self.device) |dev| {
                const q = self.waitQueueHandle(dev);
                try dev.waitSignal(q, sig, 30_000_000_000);
                dev.freeSignal(self.cfg.dev_idx, sig.*);
            }
            self.swap_sig = null;
        }
        while (self.inflight_pages.items.len > 0) {
            const pid = self.inflight_pages.items[self.inflight_pages.items.len - 1];
            try self.waitPageTransfer(pid);
        }
        while (self.inflight_batches.items.len > 0) {
            try self.waitBatchTransfer(self.inflight_batches.items.len - 1);
        }
        if (disk_err) |err| return err;
    }

    // -----------------------------------------------------------------------
    // Eviction & Allocation
    // -----------------------------------------------------------------------

    const EVICT_PROBE_WINDOW: usize = 8;

    fn findDemoteCandidateInProt(self: *const VirtualPagePool) ?u32 {
        var cur = self.prot_tail;
        var best: ?u32 = null;
        var best_freq: u8 = 255;
        var probed: usize = 0;
        while (cur != NONE and probed < 4) : (probed += 1) {
            const m = self.vram_slots[cur];
            const pid = m.page_id;
            if (pid != NONE) {
                const f = self.entries[pid].freq;
                if (best == null or f < best_freq) {
                    best = cur;
                    best_freq = f;
                    if (f <= 1) break;
                }
            }
            cur = m.prev;
        }
        return best;
    }

    fn findEvictCandidateInSeg(self: *const VirtualPagePool, tail: u32) ?u32 {
        var cur = tail;
        var best: ?u32 = null;
        var best_freq: u8 = 255;
        var probed: usize = 0;
        while (cur != NONE and probed < EVICT_PROBE_WINDOW) {
            const m = self.vram_slots[cur];
            const pid = m.page_id;
            if (pid != NONE) {
                const e = self.entries[pid];
                if (e.pin_count == 0 and e.transfer == .idle) {
                    probed += 1;
                    if (best == null or e.freq < best_freq) {
                        best = cur;
                        best_freq = e.freq;
                        if (e.freq == 0) break;
                    }
                }
            }
            cur = m.prev;
        }
        if (best != null) return best;
        // Fallback past probe window if leading slots were all pinned/inflight.
        while (cur != NONE) {
            const m = self.vram_slots[cur];
            const pid = m.page_id;
            if (pid != NONE) {
                const e = self.entries[pid];
                if (e.pin_count == 0 and e.transfer == .idle) return cur;
            }
            cur = m.prev;
        }
        return null;
    }

    fn waitOneInflightH2d(self: *VirtualPagePool) !bool {
        for (self.inflight_pages.items) |pid| {
            if (self.entries[pid].transfer == .h2d) {
                try self.waitPageTransfer(pid);
                return true;
            }
        }
        if (self.inflight_batches.items.len > 0) {
            try self.waitBatchTransfer(0);
            return true;
        }
        return false;
    }

    fn canReclaimSlotInNonInclusive(self: *const VirtualPagePool, e: PageEntry) bool {
        if (e.ram_slot != NONE) return true;
        if (e.has_disk and self.cfg.disk_fd != null) return true;
        return self.cfg.non_inclusive and (self.ram_free_len > 0 or self.cfg.disk_fd != null);
    }

    /// Reclaims one clean unpinned VRAM slot VA so a shared slab allocator can transfer
    /// capacity to a hotter layer. Returns `null` if reclaiming would breach pins/dirty/min floor.
    pub fn reclaimOneCleanSlot(self: *VirtualPagePool) !?u64 {
        self.pollCompletions();
        if (self.active_vram_slots <= 1 or self.vram_unused_len >= self.max_vram_slots) return null;

        if (self.vram_free_len == 0) {
            // Find a clean unpinned idle slot without triggering dirty D2H or sync stalls.
            var cand: ?u32 = null;
            for ([2]u32{ self.prob_tail, self.prot_tail }) |tail| {
                var cur = tail;
                var probed: usize = 0;
                var best_freq: u8 = 255;
                while (cur != NONE and probed < EVICT_PROBE_WINDOW) {
                    const m = self.vram_slots[cur];
                    const pid = m.page_id;
                    if (pid != NONE) {
                        const e = self.entries[pid];
                        if (e.pin_count == 0 and e.transfer == .idle and !e.dirty and self.canReclaimSlotInNonInclusive(e)) {
                            probed += 1;
                            if (cand == null or e.freq < best_freq) {
                                cand = cur;
                                best_freq = e.freq;
                                if (e.freq == 0) break;
                            }
                        }
                    }
                    cur = m.prev;
                }
                if (cand != null) break;
            }
            const cslot = cand orelse return null;
            const victim_pid = self.vram_slots[cslot].page_id;
            const need_sync = self.cfg.non_inclusive and self.entries[victim_pid].ram_slot == NONE;
            self.evictSpecificPageToLowerTierEx(victim_pid, need_sync, &.{}) catch |err| {
                if (err == error.OutOfMemory) return null;
                return err;
            };
            if (self.vram_free_len == 0) return null;
        }

        self.vram_free_len -= 1;
        const vslot = self.vram_free[self.vram_free_len];
        const va = self.slot_vas[vslot];
        self.slot_vas[vslot] = 0;
        self.vram_slots[vslot] = .{};
        self.vram_unused[self.vram_unused_len] = vslot;
        self.vram_unused_len += 1;
        self.active_vram_slots -= 1;
        self.recomputeProtCap();
        return va;
    }

    /// Grants an external physical VRAM slot VA to this pool, growing `active_vram_slots` by 1.
    pub fn grantSlotVa(self: *VirtualPagePool, va: u64) !void {
        if (va == 0 or self.vram_unused_len == 0 or self.active_vram_slots >= self.max_vram_slots) {
            return error.NoUnusedVramSlots;
        }
        self.vram_unused_len -= 1;
        const vslot = self.vram_unused[self.vram_unused_len];
        self.slot_vas[vslot] = va;
        self.vram_slots[vslot] = .{};
        self.vram_free[self.vram_free_len] = vslot;
        self.vram_free_len += 1;
        self.active_vram_slots += 1;
        self.recomputeProtCap();
    }

    fn findOrDrainEvictCandidate(self: *VirtualPagePool) !u32 {
        return self.findEvictCandidateInSeg(self.prob_tail) orelse
            self.findEvictCandidateInSeg(self.prot_tail) orelse blk: {
            // Drain an idle-able in-flight H2D transfer if all remaining pages are busy/pinned.
            var waited = false;
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].transfer == .h2d and self.entries[pid].pin_count == 0) {
                    try self.waitPageTransfer(pid);
                    waited = true;
                    break;
                }
            }
            if (!waited and self.inflight_batches.items.len > 0) {
                try self.waitBatchTransfer(0);
            }
            break :blk self.findEvictCandidateInSeg(self.prob_tail) orelse
                self.findEvictCandidateInSeg(self.prot_tail) orelse
                return error.AllSlotsPinned;
        };
    }

    pub fn evictOneVramSlot(self: *VirtualPagePool) !u32 {
        return self.evictOneVramSlotExcluding(&.{});
    }

    fn evictOneVramSlotExcluding(self: *VirtualPagePool, exclude_pids: []const PageId) !u32 {
        self.pollCompletions();

        // Wait on an in-flight D2H if one is about to free a slot before evicting another page.
        if (self.vram_free_len == 0) {
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].transfer == .d2h) {
                    try self.waitPageTransfer(pid);
                    break;
                }
            }
        }
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return self.vram_free[self.vram_free_len];
        }

        const cand = try self.findOrDrainEvictCandidate();
        const victim_pid = self.vram_slots[cand].page_id;
        try self.evictSpecificPageToLowerTierEx(victim_pid, true, exclude_pids);
        if (self.vram_free_len == 0) return error.OutOfMemory;
        self.vram_free_len -= 1;
        return self.vram_free[self.vram_free_len];
    }

    const AllocOrSwapResult = struct {
        vslot: u32,
        swapped: bool,
    };

    pub fn setPageCopyBytes(self: *VirtualPagePool, copy_bytes: []const usize) !void {
        if (copy_bytes.len != self.cfg.num_pages) return error.LengthMismatch;
        const dst = self.page_copy_bytes orelse blk: {
            const alloc = try self.allocator.alloc(u32, self.cfg.num_pages);
            self.page_copy_bytes = alloc;
            break :blk alloc;
        };
        for (copy_bytes, 0..) |cb, i| {
            const aligned = std.mem.alignForward(usize, @max(@as(usize, 256), cb), 256);
            dst[i] = @intCast(@min(self.cfg.page_bytes, aligned));
        }
    }

    inline fn pageCopyBytes(self: *const VirtualPagePool, pid: PageId) usize {
        if (self.page_copy_bytes) |pcb| {
            const b: usize = @intCast(pcb[pid]);
            if (b > 0 and b < self.cfg.page_bytes) return b;
        }
        return self.cfg.page_bytes;
    }

    fn submitSingleCopy(self: *VirtualPagePool, dev: hal.DeviceHAL, dst_va: u64, src_va: u64, nbytes: usize, sig: *hal.Signal) !void {
        var sent_sdma = false;
        if (shouldUseSdmaForH2d(dev, self.cfg.dev_idx, self.cfg.sdma_lane, nbytes, self.q_copy != null)) {
            if (dev.submitSdmaCopy(
                self.cfg.dev_idx,
                dst_va,
                src_va,
                nbytes,
                &.{},
                sig,
                .{ .lane = self.cfg.sdma_lane, .yield_on_gate = true },
            )) {
                sent_sdma = true;
                self.stats.sdma_transfers += 1;
            } else |err| {
                if (err != error.Unsupported) return err;
            }
        }
        if (!sent_sdma) {
            const q = self.q_copy orelse return error.InvalidGpu;
            try dev.submitCopyAsync(q, dst_va, src_va, nbytes, sig);
        }
    }

    fn ensureSwapBounce(self: *VirtualPagePool) !void {
        if (self.device) |dev| {
            if (self.swap_sig) |*sig| {
                const q = self.waitQueueHandle(dev);
                try dev.waitSignal(q, sig, 30_000_000_000);
                dev.freeSignal(self.cfg.dev_idx, sig.*);
                self.swap_sig = null;
            }
            if (self.swap_pending) |sp| {
                try self.waitPageTransfer(sp.promote_pid);
            }
            if (self.swap_buf == null) {
                self.swap_buf = try dev.allocMem(self.cfg.dev_idx, self.cfg.page_bytes, .host_pinned);
            }
        } else {
            if (self.swap_emu == null) {
                self.swap_emu = try self.allocator.alloc(u8, self.cfg.page_bytes);
            }
        }
    }

    /// Exact-fit non-inclusive swap when `ram_free_len == 0` and `disk_fd == null`:
    /// exchanges `promote_pid` (in `rslot`) with `victim_vslot` via a 1-page bounce slab
    /// without allocating any extra persistent RAM slots.
    fn swapPromoteWithEvict(self: *VirtualPagePool, promote_pid: PageId, victim_vslot: u32) !void {
        try self.ensureSwapBounce();

        const victim_pid = self.vram_slots[victim_vslot].page_id;
        std.debug.assert(victim_pid != NONE and victim_pid != promote_pid);
        const ve = &self.entries[victim_pid];
        const pe = &self.entries[promote_pid];
        std.debug.assert(ve.pin_count == 0 and ve.transfer == .idle);
        std.debug.assert(pe.ram_slot != NONE and pe.transfer == .idle);
        const rslot = pe.ram_slot;

        if (self.device) |dev| {
            const sb = self.swap_buf.?;
            _ = sb.host_ptr orelse return error.Unsupported;
            const q_wait = self.waitQueueHandle(dev);
            try self.inflight_pages.ensureUnusedCapacity(self.allocator, 1);

            // Copy 1 only reads `victim_vslot` into the bounce slab, so leave SLRU and
            // page metadata intact until Copy 2 begins; if waitSignal fails after submit,
            // keep `swap_sig` tracked on `self` instead of freeing an in-flight signal.
            var sig = try dev.allocSignal(self.cfg.dev_idx);
            self.submitSingleCopy(dev, sb.va, self.vramSlotVa(victim_vslot), self.pageCopyBytes(victim_pid), &sig) catch |err| {
                dev.freeSignal(self.cfg.dev_idx, sig);
                return err;
            };
            self.swap_sig = sig;
            try dev.waitSignal(q_wait, &self.swap_sig.?, 30_000_000_000);
            dev.freeSignal(self.cfg.dev_idx, self.swap_sig.?);
            self.swap_sig = null;

            // Copy 2 overwrites `victim_vslot` from `rslot`. Track it as an in-flight H2D
            // on `promote_pid` with `swap_pending` so a wait failure neither leaks `sig2`
            // nor exposes stale victim metadata in `victim_vslot`.
            var sig2 = try dev.allocSignal(self.cfg.dev_idx);
            self.submitSingleCopy(dev, self.vramSlotVa(victim_vslot), self.ramSlotVa(rslot), self.pageCopyBytes(promote_pid), &sig2) catch |err| {
                dev.freeSignal(self.cfg.dev_idx, sig2);
                return err;
            };

            const was_dirty = ve.dirty;
            self.slruUnlink(victim_vslot);
            ve.vram_slot = NONE;
            ve.tier = if (ve.has_disk) .disk else .none;
            ve.transfer = .idle;

            pe.vram_slot = victim_vslot;
            pe.transfer = .h2d;
            pe.inflight_sig = sig2;
            self.vram_slots[victim_vslot] = .{ .page_id = promote_pid };
            self.inflight_pages.appendAssumeCapacity(promote_pid);
            self.swap_pending = .{
                .promote_pid = promote_pid,
                .victim_pid = victim_pid,
                .rslot = rslot,
                .was_dirty = was_dirty,
            };

            try self.waitPageTransfer(promote_pid);
        } else {
            self.slruUnlink(victim_vslot);
            const se = self.swap_emu.?;
            @memcpy(se, self.vramSlotEmuSlice(victim_vslot).?);
            @memcpy(self.vramSlotEmuSlice(victim_vslot).?, self.ramSlotSlice(rslot).?);
            @memcpy(self.ramSlotSlice(rslot).?, se);

            const was_dirty = ve.dirty;
            ve.vram_slot = NONE;
            ve.ram_slot = rslot;
            ve.tier = .ram;
            ve.transfer = .idle;
            ve.dirty = false;

            pe.ram_slot = NONE;
            pe.vram_slot = victim_vslot;
            pe.tier = .vram;
            pe.transfer = .idle;

            self.vram_slots[victim_vslot] = .{ .page_id = promote_pid };
            self.slruInsertProbHead(victim_vslot);

            if (was_dirty) {
                self.stats.evictions_dirty_d2h += 1;
            } else {
                self.stats.evictions_clean += 1;
                self.stats.evictions_demote_d2h += 1;
            }
            self.stats.bytes_d2h += self.cfg.page_bytes;
            self.stats.misses_h2d += 1;
            self.stats.bytes_h2d += self.cfg.page_bytes;
            self.stats.ram_slabs_released += 1;
        }
    }

    fn allocOrSwapVramSlotForPage(
        self: *VirtualPagePool,
        promote_pid: PageId,
        exclude_pids: []const PageId,
    ) !AllocOrSwapResult {
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return .{ .vslot = self.vram_free[self.vram_free_len], .swapped = false };
        }
        self.pollCompletions();
        if (self.vram_free_len == 0) {
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].transfer == .d2h) {
                    try self.waitPageTransfer(pid);
                    break;
                }
            }
        }
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return .{ .vslot = self.vram_free[self.vram_free_len], .swapped = false };
        }

        if (self.cfg.non_inclusive and self.ram_free_len == 0) {
            _ = try self.waitOneInflightH2d();
            if (self.vram_free_len > 0) {
                self.vram_free_len -= 1;
                return .{ .vslot = self.vram_free[self.vram_free_len], .swapped = false };
            }
        }

        const cand = try self.findOrDrainEvictCandidate();
        const victim_pid = self.vram_slots[cand].page_id;
        const ve = &self.entries[victim_pid];

        if (self.cfg.non_inclusive and self.ram_free_len == 0) {
            const pe = &self.entries[promote_pid];
            if (ve.ram_slot == NONE and pe.ram_slot != NONE and pe.transfer == .idle) {
                try self.swapPromoteWithEvict(promote_pid, cand);
                return .{ .vslot = cand, .swapped = true };
            }
            if (self.cfg.disk_fd != null) {
                try self.reclaimCleanRamSlotExcluding(exclude_pids);
            }
        }

        try self.evictSpecificPageToLowerTierEx(victim_pid, true, exclude_pids);
        if (self.vram_free_len == 0) return error.OutOfMemory;
        self.vram_free_len -= 1;
        return .{ .vslot = self.vram_free[self.vram_free_len], .swapped = false };
    }

    fn allocOrEvictVramSlot(self: *VirtualPagePool) !u32 {
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return self.vram_free[self.vram_free_len];
        }
        return self.evictOneVramSlot();
    }

    fn dropCleanVramToLowerTier(self: *VirtualPagePool, page_id: PageId, vslot: u32, next_tier: Tier) void {
        const e = &self.entries[page_id];
        self.slruUnlink(vslot);
        self.vram_slots[vslot] = .{};
        self.vram_free[self.vram_free_len] = vslot;
        self.vram_free_len += 1;
        e.vram_slot = NONE;
        e.tier = next_tier;
        self.stats.evictions_clean += 1;
    }

    fn startD2hDemote(
        self: *VirtualPagePool,
        page_id: PageId,
        vslot: u32,
        rslot: u32,
        owns_new_rslot: bool,
        sync_wait: bool,
        is_dirty_evict: bool,
    ) !void {
        const e = &self.entries[page_id];

        if (self.device) |dev| {
            var committed = false;
            errdefer if (!committed and owns_new_rslot) self.freeRamSlot(rslot);

            var sig = try dev.allocSignal(self.cfg.dev_idx);
            errdefer if (!committed) dev.freeSignal(self.cfg.dev_idx, sig);

            try self.inflight_pages.ensureUnusedCapacity(self.allocator, 1);
            try self.submitSingleCopy(dev, self.ramSlotVa(rslot), self.vramSlotVa(vslot), self.pageCopyBytes(page_id), &sig);

            // Once submitSingleCopy succeeds the D2H write into `rslot` is in
            // flight; keep `rslot` and `sig` attached to `e` even if a later
            // wait fails so deinit/drain can clean up without UAF.
            committed = true;
            e.ram_slot = rslot;
            e.dirty = false;
            e.transfer = .d2h;
            e.inflight_sig = sig;
            self.inflight_pages.appendAssumeCapacity(page_id);
            if (is_dirty_evict) {
                self.stats.evictions_dirty_d2h += 1;
            } else {
                self.stats.evictions_clean += 1;
                self.stats.evictions_demote_d2h += 1;
            }
            self.stats.bytes_d2h += self.cfg.page_bytes;
            if (sync_wait) try self.waitPageTransfer(page_id);
        } else {
            e.ram_slot = rslot;
            e.dirty = false;
            if (is_dirty_evict) {
                self.stats.evictions_dirty_d2h += 1;
            } else {
                self.stats.evictions_clean += 1;
                self.stats.evictions_demote_d2h += 1;
            }
            self.stats.bytes_d2h += self.cfg.page_bytes;

            const src = self.vramSlotEmuSlice(vslot).?;
            const dst = self.ramSlotSlice(rslot).?;
            @memcpy(dst, src);
            self.slruUnlink(vslot);
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
            e.vram_slot = NONE;
            e.tier = .ram;
        }
    }

    fn evictSpecificPageToLowerTier(self: *VirtualPagePool, page_id: PageId, sync_wait: bool) !void {
        return self.evictSpecificPageToLowerTierEx(page_id, sync_wait, &.{});
    }

    fn evictSpecificPageToLowerTierEx(
        self: *VirtualPagePool,
        page_id: PageId,
        sync_wait: bool,
        exclude_pids: []const PageId,
    ) !void {
        try self.flushPendingSwapIfVictim(page_id);
        const e = &self.entries[page_id];
        if (e.pin_count > 0) return error.PagePinned;
        if (e.transfer != .idle) try self.waitPageTransfer(page_id);
        if (e.tier != .vram or e.vram_slot == NONE) return;

        const vslot = e.vram_slot;
        if (!e.dirty and e.ram_slot != NONE) {
            self.dropCleanVramToLowerTier(page_id, vslot, .ram);
            return;
        }

        if (self.cfg.non_inclusive) {
            if (self.ram_free_len == 0) {
                self.pollCompletions();
                if (self.ram_free_len == 0 and self.cfg.disk_fd != null) {
                    try self.reclaimCleanRamSlotExcluding(exclude_pids);
                }
                if (self.ram_free_len == 0) {
                    _ = try self.waitOneInflightH2d();
                }
            }
            if (self.ram_free_len > 0) {
                const rslot = try self.allocRamSlot();
                try self.startD2hDemote(page_id, vslot, rslot, true, sync_wait, e.dirty);
                return;
            }
            if (!e.dirty and e.has_disk and self.cfg.disk_fd != null) {
                self.dropCleanVramToLowerTier(page_id, vslot, .disk);
                return;
            }
            return error.OutOfMemory;
        }

        if (!e.dirty and e.has_disk and self.cfg.disk_fd != null) {
            if (self.ram_free_len > 0) {
                const rslot = try self.allocRamSlot();
                try self.startD2hDemote(page_id, vslot, rslot, true, sync_wait, false);
                return;
            }
            self.dropCleanVramToLowerTier(page_id, vslot, .disk);
            return;
        }

        const owns_new_rslot = (e.ram_slot == NONE);
        const rslot = if (!owns_new_rslot) e.ram_slot else try self.allocRamSlot();
        try self.startD2hDemote(page_id, vslot, rslot, owns_new_rslot, sync_wait, true);
    }

    pub fn demoteToRam(self: *VirtualPagePool, page_id: PageId) !void {
        std.debug.assert(page_id < self.cfg.num_pages);
        try self.evictSpecificPageToLowerTier(page_id, false);
    }

    pub fn demoteRamToDisk(self: *VirtualPagePool, page_id: PageId, disk_offset: ?u64) !void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const fd = self.cfg.disk_fd orelse return error.Unsupported;
        try self.flushPendingSwapIfVictim(page_id);
        const e = &self.entries[page_id];
        if (e.transfer != .idle) try self.waitPageTransfer(page_id);
        if (e.ram_slot == NONE) return error.InvalidArgs;

        const off = disk_offset orelse if (e.has_disk) e.disk_offset else @as(u64, page_id) * self.cfg.page_bytes;
        const rslice = self.ramSlotSlice(e.ram_slot) orelse return error.Unsupported;
        try pwriteExactFd(fd, rslice, off);
        self.stats.evictions_disk += 1;
        self.stats.bytes_disk_write += self.cfg.page_bytes;

        self.freeRamSlot(e.ram_slot);
        e.ram_slot = NONE;
        e.has_disk = true;
        e.disk_offset = off;
        e.dirty = false;
        if (e.tier == .ram) e.tier = .disk;
    }

    fn containsPageId(ids: []const PageId, needle: PageId) bool {
        for (ids) |id| {
            if (id == needle) return true;
        }
        return false;
    }

    fn reclaimCleanRamSlotExcluding(self: *VirtualPagePool, exclude_pids: []const PageId) !void {
        self.pollCompletions();
        if (self.ram_free_len > 0) return;

        for (0..2) |attempt| {
            var picked: ?usize = null;
            for (self.entries, 0..) |cand, pid| {
                const pid_u32: PageId = @intCast(pid);
                if (containsPageId(exclude_pids, pid_u32)) continue;
                if (!cand.dirty and !cand.disk_loading and cand.has_disk and cand.ram_slot != NONE and cand.transfer == .idle) {
                    if (cand.tier == .ram and cand.pin_count == 0) {
                        picked = pid;
                        break;
                    }
                    if (picked == null and cand.tier == .vram) picked = pid;
                }
            }
            if (picked) |pid| {
                const cand = &self.entries[pid];
                self.freeRamSlot(cand.ram_slot);
                cand.ram_slot = NONE;
                if (cand.tier == .ram) cand.tier = .disk;
                return;
            }
            if (attempt == 0) {
                var waited = false;
                if (self.inflight_batches.items.len > 0) {
                    try self.waitBatchTransfer(0);
                    waited = true;
                } else {
                    for (self.inflight_pages.items) |ipid| {
                        if (self.entries[ipid].transfer == .h2d) {
                            try self.waitPageTransfer(ipid);
                            waited = true;
                            break;
                        }
                    }
                }
                if (!waited) break;
            }
        }
    }

    fn diskWorkerCount(op_count: usize) usize {
        if (op_count <= 1) return 1;
        const cpus = std.Thread.getCpuCount() catch 4;
        return @min(op_count, @max(@as(usize, 1), @min(cpus, 8)));
    }

    fn runDiskVerifyAndReadWorkers(
        fd: util.common.Fd,
        pids: []const PageId,
        ops: []const DirectIoRing.IoOp,
        verify_ctx: ?*anyopaque,
        verify_fn: ?DiskReadVerifyFn,
        do_pread: bool,
        worker_count: usize,
    ) !void {
        if (ops.len == 0) return;
        const n_workers = @max(@as(usize, 1), @min(worker_count, ops.len));
        const Shared = struct {
            fd: util.common.Fd,
            pids: []const PageId,
            ops: []const DirectIoRing.IoOp,
            verify_ctx: ?*anyopaque,
            verify_fn: ?DiskReadVerifyFn,
            do_pread: bool,
            next_idx: std.atomic.Value(usize) = .init(0),
            has_err: std.atomic.Value(bool) = .init(false),
            err_mu: util.common.FutexMutex = .{},
            first_err: ?anyerror = null,

            fn recordErr(s: *@This(), err: anyerror) void {
                s.err_mu.lock();
                defer s.err_mu.unlock();
                if (s.first_err == null) {
                    s.first_err = err;
                    s.has_err.store(true, .release);
                }
            }

            fn work(s: *@This()) void {
                while (true) {
                    if (s.has_err.load(.acquire)) return;
                    const idx = s.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= s.ops.len) return;
                    const op = s.ops[idx];
                    if (s.do_pread) {
                        preadExactFd(s.fd, op.buf[0..op.len], op.offset) catch |err| {
                            s.recordErr(err);
                            return;
                        };
                    }
                    if (s.verify_fn) |vfn| {
                        vfn(s.verify_ctx.?, s.pids[idx], op.offset, op.buf[0..op.len]) catch |err| {
                            s.recordErr(err);
                            return;
                        };
                    }
                }
            }
        };

        var shared = Shared{
            .fd = fd,
            .pids = pids,
            .ops = ops,
            .verify_ctx = verify_ctx,
            .verify_fn = verify_fn,
            .do_pread = do_pread,
        };
        if (n_workers == 1) {
            shared.work();
        } else {
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            while (spawned + 1 < n_workers) : (spawned += 1) {
                threads[spawned] = std.Thread.spawn(.{}, Shared.work, .{&shared}) catch break;
            }
            shared.work();
            for (0..spawned) |ti| threads[ti].join();
        }
        if (shared.first_err) |err| return err;
    }

    pub fn joinAsyncDiskPrefetch(self: *VirtualPagePool) !void {
        const job = self.async_disk_job orelse return;
        self.async_disk_job = null;
        job.thread.join();
        defer {
            self.allocator.free(job.pids);
            self.allocator.free(job.ops);
            self.allocator.destroy(job);
        }
        for (job.pids) |pid| {
            self.entries[pid].disk_loading = false;
        }
        if (job.first_err) |err| {
            for (job.pids) |pid| {
                const e = &self.entries[pid];
                if (e.ram_slot != NONE) {
                    self.freeRamSlot(e.ram_slot);
                    e.ram_slot = NONE;
                    if (e.tier == .ram) e.tier = .disk;
                }
            }
            return err;
        }
        for (job.pids) |pid| {
            if (self.entries[pid].tier == .disk) self.entries[pid].tier = .ram;
        }
        self.stats.bytes_disk_read += job.ops.len * self.cfg.page_bytes;
    }

    fn hasDiskLoadingPage(self: *const VirtualPagePool, page_ids: []const PageId) bool {
        if (self.async_disk_job == null) return false;
        for (page_ids) |pid| {
            if (self.entries[pid].disk_loading) return true;
        }
        return false;
    }

    fn stageDiskToRam(self: *VirtualPagePool, page_id: PageId) !void {
        const single = [_]PageId{page_id};
        try self.stageManyDiskToRam(&single, false);
    }

    // -----------------------------------------------------------------------
    // H2D Prefetch & Residency Guarantee (Cross-Queue Barrier Overlap)
    // -----------------------------------------------------------------------

    /// Issues a non-blocking H2D promotion for a RAM/Disk page. Returns true if an H2D transfer started.
    pub fn prefetchH2D(self: *VirtualPagePool, page_id: PageId) !bool {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.pollCompletions();
        try self.flushPendingSwapIfVictim(page_id);
        const e = &self.entries[page_id];
        if (e.tier == .vram and e.transfer == .idle) return false;
        if (e.transfer == .h2d) return false;
        if (e.transfer == .d2h) try self.waitPageTransfer(page_id);
        if (e.tier == .vram and e.transfer == .idle) return false;

        if (self.entries[page_id].disk_loading) {
            try self.joinAsyncDiskPrefetch();
        }
        if (self.entries[page_id].ram_slot == NONE) {
            try self.stageDiskToRam(page_id);
        }

        const alloc_res = try self.allocOrSwapVramSlotForPage(page_id, &.{page_id});
        if (alloc_res.swapped) {
            self.stats.prefetches_issued += 1;
            return true;
        }
        const vslot = alloc_res.vslot;
        errdefer {
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
        }

        const nbytes = self.pageCopyBytes(page_id);
        e.vram_slot = vslot;
        self.vram_slots[vslot].page_id = page_id;
        self.stats.misses_h2d += 1;
        self.stats.prefetches_issued += 1;
        self.stats.bytes_h2d += nbytes;

        if (self.device) |dev| {
            var sig = try dev.allocSignal(self.cfg.dev_idx);
            errdefer dev.freeSignal(self.cfg.dev_idx, sig);
            try self.submitSingleCopy(dev, self.vramSlotVa(vslot), self.ramSlotVa(e.ram_slot), nbytes, &sig);
            e.transfer = .h2d;
            e.inflight_sig = sig;
            try self.inflight_pages.append(self.allocator, page_id);
        } else {
            @memcpy(self.vramSlotEmuSlice(vslot).?[0..nbytes], self.ramSlotSlice(e.ram_slot).?[0..nbytes]);
            self.finishH2dPage(page_id);
        }
        return true;
    }

    /// Guarantees `page_id` is mapped in VRAM and visible to kernels on `q_compute`, inserting
    /// a hardware AQL/HIP barrier on `q_compute` if its async H2D copy is still in flight.
    pub fn ensureResident(self: *VirtualPagePool, page_id: PageId, q_compute: ?hal.QueueHandle) !u64 {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.pollCompletions();
        try self.flushPendingSwapIfVictim(page_id);
        const e = &self.entries[page_id];

        if (e.disk_loading) {
            try self.joinAsyncDiskPrefetch();
        }
        if (e.transfer == .d2h) {
            try self.waitPageTransfer(page_id);
        }

        if (e.tier == .vram and e.transfer == .idle) {
            self.stats.hits_vram += 1;
            self.touch(page_id);
            return self.vramSlotVa(e.vram_slot);
        }
        self.stats.demand_misses += 1;

        if (e.transfer != .h2d) {
            _ = try self.prefetchH2D(page_id);
        } else {
            // Re-poll once in case prefetch completed cleanly right before demand.
            self.pollCompletions();
        }

        if (e.transfer == .h2d) {
            if (self.device) |dev| {
                const sig = e.inflight_sig orelse return error.InvalidGpu;
                const qc = q_compute orelse return error.InvalidGpu;
                try dev.submitBarrier(qc, &.{sig}, null);
                // First residency enters probationary; subsequent hits promote to protected.
                if (!self.entries[page_id].dirty) {}
                self.bumpFrequency(page_id);
                if (self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
            }
        } else {
            self.bumpFrequency(page_id);
        }

        return self.vramSlotVa(e.vram_slot);
    }

    fn stageMissingFromDiskBatch(self: *VirtualPagePool, page_ids: []const PageId, allow_partial: bool) !void {
        return self.stageManyDiskToRam(page_ids, allow_partial);
    }

    /// Collects all missing disk-backed pages in `page_ids`, allocates their RAM slots
    /// strictly on the caller thread, then executes all reads concurrently (`io_uring`
    /// `QD=64` on Linux or bounded multi-threaded `pread`) with parallel CRC verification.
    pub fn stageManyDiskToRam(self: *VirtualPagePool, page_ids: []const PageId, allow_partial: bool) !void {
        const fd = self.cfg.disk_fd orelse return;
        if (self.hasDiskLoadingPage(page_ids)) {
            try self.joinAsyncDiskPrefetch();
        }
        self.scratch_ops.clearRetainingCapacity();
        self.scratch_staged_pids.clearRetainingCapacity();

        errdefer {
            for (self.scratch_staged_pids.items) |spid| {
                const se = &self.entries[spid];
                if (se.ram_slot != NONE) {
                    self.freeRamSlot(se.ram_slot);
                    se.ram_slot = NONE;
                    if (se.tier == .ram) se.tier = .disk;
                }
            }
        }

        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.tier == .vram or e.transfer != .idle or e.ram_slot != NONE or e.disk_loading) continue;
            if (!e.has_disk) return error.InvalidArgs;
            if (self.ram_free_len == 0) try self.reclaimCleanRamSlotExcluding(page_ids);
            if (self.ram_free_len == 0) {
                if (allow_partial) break;
                return error.OutOfMemory;
            }
            const rslot = try self.allocRamSlot();
            var rslot_owned = true;
            errdefer if (rslot_owned) self.freeRamSlot(rslot);
            const dst = self.ramSlotSlice(rslot) orelse return error.Unsupported;
            try self.scratch_staged_pids.append(self.allocator, pid);
            try self.scratch_ops.append(self.allocator, .{
                .op = .read,
                .buf = dst.ptr,
                .len = dst.len,
                .offset = e.disk_offset,
            });
            rslot_owned = false;
            e.ram_slot = rslot;
            if (e.tier == .disk) e.tier = .ram;
        }
        if (self.scratch_ops.items.len == 0) return;

        const n_ops = self.scratch_ops.items.len;
        const workers = diskWorkerCount(n_ops);
        if (self.io_ring) |*ir| {
            try ir.submitAndWaitBatch(fd, self.scratch_ops.items);
            if (self.cfg.disk_read_verify_fn != null) {
                try runDiskVerifyAndReadWorkers(
                    fd,
                    self.scratch_staged_pids.items,
                    self.scratch_ops.items,
                    self.cfg.disk_read_verify_ctx,
                    self.cfg.disk_read_verify_fn,
                    false,
                    workers,
                );
            }
        } else {
            try runDiskVerifyAndReadWorkers(
                fd,
                self.scratch_staged_pids.items,
                self.scratch_ops.items,
                self.cfg.disk_read_verify_ctx,
                self.cfg.disk_read_verify_fn,
                true,
                workers,
            );
        }
        self.stats.bytes_disk_read += n_ops * self.cfg.page_bytes;
    }

    /// Launches a non-blocking background SSD->RAM + CRC verification job for missing
    /// disk-only pages in `page_ids`. RAM slots are allocated strictly on the caller
    /// thread up front; the job is joined lazily on demand or unconditionally in `drainAll`/`deinit`.
    fn launchAsyncDiskPrefetch(self: *VirtualPagePool, page_ids: []const PageId) !usize {
        const fd = self.cfg.disk_fd orelse return 0;
        if (self.async_disk_job != null) {
            try self.joinAsyncDiskPrefetch();
        }
        self.scratch_ops.clearRetainingCapacity();
        self.scratch_staged_pids.clearRetainingCapacity();

        var rollback_needed = true;
        errdefer if (rollback_needed) {
            for (self.scratch_staged_pids.items) |spid| {
                const se = &self.entries[spid];
                se.disk_loading = false;
                if (se.ram_slot != NONE) {
                    self.freeRamSlot(se.ram_slot);
                    se.ram_slot = NONE;
                    if (se.tier == .ram) se.tier = .disk;
                }
            }
        };

        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.tier == .vram or e.transfer != .idle or e.ram_slot != NONE or e.disk_loading or !e.has_disk) continue;
            if (self.ram_free_len == 0) try self.reclaimCleanRamSlotExcluding(page_ids);
            if (self.ram_free_len == 0) break;
            const rslot = try self.allocRamSlot();
            var rslot_owned = true;
            errdefer if (rslot_owned) self.freeRamSlot(rslot);
            const dst = self.ramSlotSlice(rslot) orelse return error.Unsupported;
            try self.scratch_staged_pids.append(self.allocator, pid);
            try self.scratch_ops.append(self.allocator, .{
                .op = .read,
                .buf = dst.ptr,
                .len = dst.len,
                .offset = e.disk_offset,
            });
            rslot_owned = false;
            e.ram_slot = rslot;
            e.disk_loading = true;
            // Keep e.tier == .disk until joinAsyncDiskPrefetch completes so cold routes never read partial bytes.
        }
        const n_ops = self.scratch_ops.items.len;
        if (n_ops == 0) {
            rollback_needed = false;
            return 0;
        }

        const pids_copy = try self.allocator.dupe(PageId, self.scratch_staged_pids.items);
        var pids_owned = true;
        errdefer if (pids_owned) self.allocator.free(pids_copy);
        const ops_copy = try self.allocator.dupe(DirectIoRing.IoOp, self.scratch_ops.items);
        var ops_owned = true;
        errdefer if (ops_owned) self.allocator.free(ops_copy);
        const job = try self.allocator.create(AsyncDiskPrefetch);
        var job_owned = true;
        errdefer if (job_owned) self.allocator.destroy(job);
        job.* = .{
            .fd = fd,
            .verify_ctx = self.cfg.disk_read_verify_ctx,
            .verify_fn = self.cfg.disk_read_verify_fn,
            .pids = pids_copy,
            .ops = ops_copy,
            .worker_count = diskWorkerCount(n_ops),
        };
        if (std.Thread.spawn(.{}, AsyncDiskPrefetch.run, .{job})) |thr| {
            job.thread = thr;
            self.async_disk_job = job;
            pids_owned = false;
            ops_owned = false;
            job_owned = false;
            rollback_needed = false;
            return n_ops;
        } else |_| {
            // Disarm errdefers before freeing fallback buffers so a read/CRC error never double-frees.
            job_owned = false;
            ops_owned = false;
            pids_owned = false;
            self.allocator.destroy(job);
            self.allocator.free(ops_copy);
            self.allocator.free(pids_copy);
            for (self.scratch_staged_pids.items) |spid| self.entries[spid].disk_loading = false;
            try runDiskVerifyAndReadWorkers(
                fd,
                self.scratch_staged_pids.items,
                self.scratch_ops.items,
                self.cfg.disk_read_verify_ctx,
                self.cfg.disk_read_verify_fn,
                true,
                diskWorkerCount(n_ops),
            );
            for (self.scratch_staged_pids.items) |spid| {
                if (self.entries[spid].tier == .disk) self.entries[spid].tier = .ram;
            }
            self.stats.bytes_disk_read += n_ops * self.cfg.page_bytes;
            rollback_needed = false;
            return n_ops;
        }
    }

    fn rollbackPendingH2dSlots(self: *VirtualPagePool, pids: []const PageId) void {
        for (pids) |pid| {
            const e = &self.entries[pid];
            if (e.vram_slot != NONE and e.tier != .vram and e.transfer == .idle) {
                const vslot = e.vram_slot;
                self.slruUnlink(vslot);
                self.vram_slots[vslot] = .{};
                self.vram_free[self.vram_free_len] = vslot;
                self.vram_free_len += 1;
                e.vram_slot = NONE;
            }
        }
    }

    fn submitBatchedH2dDescs(
        self: *VirtualPagePool,
        pids: []const PageId,
        descs: []const abi.Hix2BlitDesc,
        out_sigs: ?*std.ArrayList(hal.Signal),
    ) !void {
        if (descs.len == 0) return;
        const dev = self.device orelse return;
        var total_bytes: usize = 0;
        for (descs) |d| total_bytes +|= @intCast(d.nbytes);

        if (shouldUseSdmaForH2d(
            dev,
            self.cfg.dev_idx,
            self.cfg.sdma_lane,
            total_bytes,
            self.q_copy != null and self.blit_desc_buf != null,
        )) {
            self.scratch_sdma_segs.clearRetainingCapacity();
            for (descs) |d| {
                try sdma.appendCoalescedSeg(&self.scratch_sdma_segs, self.allocator, d.dst_va, d.src_va, d.nbytes);
            }
            var sig = try dev.allocSignal(self.cfg.dev_idx);
            var sig_owned = true;
            errdefer if (sig_owned) dev.freeSignal(self.cfg.dev_idx, sig);

            if (dev.submitSdmaCopyList(
                self.cfg.dev_idx,
                self.scratch_sdma_segs.items,
                &.{},
                &sig,
                .{ .lane = self.cfg.sdma_lane, .yield_on_gate = true },
            )) {
                const b_start = self.inflight_batch_pages.items.len;
                try self.inflight_batch_pages.appendSlice(self.allocator, pids);
                errdefer self.inflight_batch_pages.shrinkRetainingCapacity(b_start);
                const batch_idx = self.inflight_batches.items.len;
                const seq = self.next_batch_seq;
                self.next_batch_seq += 1;
                try self.inflight_batches.append(self.allocator, .{
                    .sig = sig,
                    .page_start = b_start,
                    .page_count = pids.len,
                    .desc_start = 0,
                    .desc_count = 0,
                    .seq = seq,
                });
                sig_owned = false;
                for (pids) |pid| {
                    const e = &self.entries[pid];
                    e.transfer = .h2d;
                    e.inflight_sig = null;
                    e.inflight_batch_id = @intCast(batch_idx);
                }
                if (out_sigs) |ws| {
                    try ws.append(self.allocator, sig);
                }
                self.stats.sdma_transfers += 1;
                return;
            } else |err| {
                dev.freeSignal(self.cfg.dev_idx, sig);
                sig_owned = false;
                if (err != error.Unsupported) return err;
            }
        }

        const q = self.q_copy orelse return error.InvalidGpu;
        const desc_buf = self.blit_desc_buf orelse return error.OutOfMemory;
        const hp = desc_buf.host_ptr orelse return error.Unsupported;
        const ring: [*]abi.Hix2BlitDesc = @ptrCast(@alignCast(hp));

        var pos: usize = 0;
        while (pos < descs.len) {
            const take = @min(descs.len - pos, BLIT_DESC_RING_CAP);
            if (self.blit_desc_pos + take > BLIT_DESC_RING_CAP) {
                self.blit_desc_pos = 0;
            }
            const start = self.blit_desc_pos;
            self.pollCompletions();
            while (self.findOverlappingBatch(start, take)) |bi| {
                try self.waitBatchTransfer(bi);
            }
            @memcpy(ring[start .. start + take], descs[pos .. pos + take]);
            if (comptime builtin.cpu.arch == .x86_64) {
                asm volatile ("sfence" ::: .{ .memory = true });
            }
            const descs_va = desc_buf.va + @as(u64, start) * @sizeOf(abi.Hix2BlitDesc);
            self.blit_desc_pos = start + take;

            var sig = try dev.allocSignal(self.cfg.dev_idx);
            errdefer dev.freeSignal(self.cfg.dev_idx, sig);
            try dev.submitCopyBatchAsync(q, descs_va, 0, @intCast(take), &sig);

            const b_start = self.inflight_batch_pages.items.len;
            try self.inflight_batch_pages.appendSlice(self.allocator, pids[pos .. pos + take]);
            const batch_idx = self.inflight_batches.items.len;
            const seq = self.next_batch_seq;
            self.next_batch_seq += 1;
            try self.inflight_batches.append(self.allocator, .{
                .sig = sig,
                .page_start = b_start,
                .page_count = take,
                .desc_start = start,
                .desc_count = take,
                .seq = seq,
            });
            for (pids[pos .. pos + take]) |pid| {
                const e = &self.entries[pid];
                e.transfer = .h2d;
                e.inflight_sig = null;
                e.inflight_batch_id = @intCast(batch_idx);
            }
            if (out_sigs) |ws| {
                try ws.append(self.allocator, sig);
            }
            pos += take;
        }
    }

    fn appendUniqueSig(self: *VirtualPagePool, wait_sigs: *std.ArrayList(hal.Signal), sig: hal.Signal) !void {
        for (wait_sigs.items) |s| {
            if (s.handle_va == sig.handle_va) return;
        }
        try wait_sigs.append(self.allocator, sig);
    }

    /// Guarantees every page in `page_ids` is mapped in VRAM and visible to `q_compute`,
    /// batching Tier-3 disk reads via `DirectIoRing`, H2D copies into 1 `submitCopyBatchAsync`,
    /// and emitting 1 hardware barrier on `q_compute`. Writes each page's VRAM VA into `out_vas`.
    pub fn ensureManyResident(
        self: *VirtualPagePool,
        page_ids: []const PageId,
        q_compute: ?hal.QueueHandle,
        out_vas: []u64,
    ) !void {
        return self.ensureManyResidentEx(page_ids, q_compute, out_vas, false);
    }

    pub fn ensureManyResidentEx(
        self: *VirtualPagePool,
        page_ids: []const PageId,
        q_compute: ?hal.QueueHandle,
        out_vas: []u64,
        is_scan: bool,
    ) !void {
        std.debug.assert(page_ids.len == out_vas.len);
        if (page_ids.len == 0) return;

        // When dynamic rebalancing grows active VRAM slots past per-layer RAM slots, load
        // requested VRAM/RAM/in-flight pages first and drain so their clean RAM slots become
        // reclaimable, then stage disk-only pages in RAM-bounded waves.
        if (self.cfg.disk_fd != null and self.cfg.num_ram_slots > 0 and page_ids.len > self.cfg.num_ram_slots) {
            self.pollCompletions();
            for (page_ids) |pid| {
                std.debug.assert(pid < self.cfg.num_pages);
                try self.flushPendingSwapIfVictim(pid);
                if (self.entries[pid].transfer == .d2h) {
                    try self.waitPageTransfer(pid);
                }
            }

            const n = page_ids.len;
            const non_disk_orig = try self.allocator.alloc(usize, n);
            defer self.allocator.free(non_disk_orig);
            const non_disk_pids = try self.allocator.alloc(PageId, n);
            defer self.allocator.free(non_disk_pids);
            const non_disk_vas = try self.allocator.alloc(u64, n);
            defer self.allocator.free(non_disk_vas);
            const disk_orig = try self.allocator.alloc(usize, n);
            defer self.allocator.free(disk_orig);
            const disk_pids = try self.allocator.alloc(PageId, n);
            defer self.allocator.free(disk_pids);

            var n_non_disk: usize = 0;
            var n_disk: usize = 0;
            for (page_ids, 0..) |pid, i| {
                const e = self.entries[pid];
                if (e.tier == .vram or e.transfer == .h2d or e.ram_slot != NONE) {
                    non_disk_orig[n_non_disk] = i;
                    non_disk_pids[n_non_disk] = pid;
                    n_non_disk += 1;
                } else {
                    disk_orig[n_disk] = i;
                    disk_pids[n_disk] = pid;
                    n_disk += 1;
                }
            }

            if (n_non_disk > 0) {
                try self.ensureManyResidentChunk(non_disk_pids[0..n_non_disk], q_compute, non_disk_vas[0..n_non_disk], is_scan);
                for (0..n_non_disk) |k| {
                    out_vas[non_disk_orig[k]] = non_disk_vas[k];
                }
                if (n_disk > 0) try self.drainAll();
            }

            if (n_disk > 0) {
                const wave_cap = self.cfg.num_ram_slots;
                const wave_vas = try self.allocator.alloc(u64, @min(wave_cap, n_disk));
                defer self.allocator.free(wave_vas);
                var pos: usize = 0;
                while (pos < n_disk) {
                    const take = @min(wave_cap, n_disk - pos);
                    try self.ensureManyResidentChunk(disk_pids[pos .. pos + take], q_compute, wave_vas[0..take], is_scan);
                    for (0..take) |k| {
                        out_vas[disk_orig[pos + k]] = wave_vas[k];
                    }
                    pos += take;
                    if (pos < n_disk) try self.drainAll();
                }
            }
            return;
        }

        return self.ensureManyResidentChunk(page_ids, q_compute, out_vas, is_scan);
    }

    fn ensureManyResidentChunk(
        self: *VirtualPagePool,
        page_ids: []const PageId,
        q_compute: ?hal.QueueHandle,
        out_vas: []u64,
        is_scan: bool,
    ) !void {
        std.debug.assert(page_ids.len == out_vas.len);
        if (page_ids.len == 0) return;

        self.pollCompletions();
        for (page_ids) |pid| {
            std.debug.assert(pid < self.cfg.num_pages);
            try self.flushPendingSwapIfVictim(pid);
            if (self.entries[pid].transfer == .d2h) {
                try self.waitPageTransfer(pid);
            }
        }

        try self.stageMissingFromDiskBatch(page_ids, false);

        self.scratch_miss_pids.clearRetainingCapacity();
        self.scratch_miss_descs.clearRetainingCapacity();
        self.scratch_wait_sigs.clearRetainingCapacity();
        errdefer self.rollbackPendingH2dSlots(self.scratch_miss_pids.items);

        for (page_ids, 0..) |pid, i| {
            const e = &self.entries[pid];
            if (e.tier == .vram and e.transfer == .idle) {
                self.stats.hits_vram += 1;
                self.touchEx(pid, is_scan);
                out_vas[i] = self.vramSlotVa(e.vram_slot);
                continue;
            }
            if (e.transfer == .h2d) {
                self.stats.demand_misses += 1;
                if (!is_scan) self.bumpFrequency(pid);
                if (self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
                out_vas[i] = self.vramSlotVa(e.vram_slot);
                continue;
            }
            // Already staged into miss_pids by an earlier duplicate entry in `page_ids`.
            if (e.vram_slot != NONE) {
                if (self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
                out_vas[i] = self.vramSlotVa(e.vram_slot);
                continue;
            }
            if (e.ram_slot == NONE) return error.InvalidArgs;

            const alloc_res = try self.allocOrSwapVramSlotForPage(pid, page_ids);
            if (alloc_res.swapped) {
                if (!is_scan) {
                    self.bumpFrequency(pid);
                }
                self.stats.demand_misses += 1;
                out_vas[i] = self.vramSlotVa(alloc_res.vslot);
                continue;
            }
            const vslot = alloc_res.vslot;
            const nbytes = self.pageCopyBytes(pid);
            if (self.device != null) {
                errdefer {
                    self.vram_slots[vslot] = .{};
                    self.vram_free[self.vram_free_len] = vslot;
                    self.vram_free_len += 1;
                }
                try self.scratch_miss_descs.ensureUnusedCapacity(self.allocator, 1);
                try self.scratch_miss_pids.append(self.allocator, pid);
                self.scratch_miss_descs.appendAssumeCapacity(.{
                    .dst_va = self.vramSlotVa(vslot),
                    .src_va = self.ramSlotVa(e.ram_slot),
                    .nbytes = nbytes,
                    .flags = 0,
                });
                e.vram_slot = vslot;
                self.vram_slots[vslot].page_id = pid;
            } else {
                @memcpy(self.vramSlotEmuSlice(vslot).?[0..nbytes], self.ramSlotSlice(e.ram_slot).?[0..nbytes]);
                e.vram_slot = vslot;
                self.vram_slots[vslot].page_id = pid;
                self.finishH2dPage(pid);
            }
            if (!is_scan) {
                self.bumpFrequency(pid);
            }
            self.stats.demand_misses += 1;
            self.stats.misses_h2d += 1;
            self.stats.bytes_h2d += nbytes;
            out_vas[i] = self.vramSlotVa(vslot);
        }

        if (self.scratch_miss_descs.items.len > 0) {
            try self.submitBatchedH2dDescs(self.scratch_miss_pids.items, self.scratch_miss_descs.items, null);
            for (self.scratch_miss_pids.items) |pid| {
                const vslot = self.entries[pid].vram_slot;
                if (vslot != NONE and self.vram_slots[vslot].seg == .none) {
                    self.slruInsertProbHead(vslot);
                }
            }
        }

        try self.collectWaitSignals(page_ids, q_compute);
    }

    /// Gathers unique in-flight H2D wait signals for `page_ids` and submits compute-queue barriers.
    pub fn collectWaitSignals(
        self: *VirtualPagePool,
        page_ids: []const PageId,
        q_compute: ?hal.QueueHandle,
    ) !void {
        self.scratch_wait_sigs.clearRetainingCapacity();
        // Gather wait signals AFTER all allocOrEvictVramSlot/pollCompletions calls so none can be recycled mid-loop.
        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.transfer == .h2d) {
                if (e.inflight_sig) |sig| {
                    try self.appendUniqueSig(&self.scratch_wait_sigs, sig);
                } else if (e.inflight_batch_id != NONE) {
                    try self.appendUniqueSig(&self.scratch_wait_sigs, self.inflight_batches.items[e.inflight_batch_id].sig);
                }
            }
        }

        if (self.scratch_wait_sigs.items.len > 0) {
            if (self.device) |dev| {
                if (q_compute) |qc| {
                    var pos: usize = 0;
                    while (pos < self.scratch_wait_sigs.items.len) {
                        const take = @min(self.scratch_wait_sigs.items.len - pos, 5);
                        try dev.submitBarrier(qc, self.scratch_wait_sigs.items[pos .. pos + take], null);
                        pos += take;
                    }
                }
            }
        }
    }

    /// Batched non-blocking H2D prefetch for `page_ids`. Returns the number of newly launched H2D pages.
    pub fn prefetchManyH2D(self: *VirtualPagePool, page_ids: []const PageId) !usize {
        return self.prefetchManyH2DEx(page_ids, true);
    }

    pub fn prefetchManyH2DEx(self: *VirtualPagePool, page_ids: []const PageId, allow_disk_stage: bool) !usize {
        if (page_ids.len == 0) return 0;
        self.pollCompletions();

        for (page_ids) |pid| {
            std.debug.assert(pid < self.cfg.num_pages);
            try self.flushPendingSwapIfVictim(pid);
            if (self.entries[pid].transfer == .d2h) {
                try self.waitPageTransfer(pid);
            }
        }
        var disk_kicked: usize = 0;
        if (allow_disk_stage) {
            disk_kicked = try self.launchAsyncDiskPrefetch(page_ids);
        }

        self.scratch_miss_pids.clearRetainingCapacity();
        self.scratch_miss_descs.clearRetainingCapacity();
        errdefer self.rollbackPendingH2dSlots(self.scratch_miss_pids.items);
        var direct_started: usize = 0;

        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.tier == .vram and e.transfer == .idle) continue;
            if (e.transfer == .h2d) continue;
            if (e.disk_loading) continue;
            if (e.vram_slot != NONE) continue;
            if (e.ram_slot == NONE) continue;

            const alloc_res = try self.allocOrSwapVramSlotForPage(pid, page_ids);
            if (alloc_res.swapped) {
                self.stats.prefetches_issued += 1;
                direct_started += 1;
                continue;
            }
            const vslot = alloc_res.vslot;
            const nbytes = self.pageCopyBytes(pid);
            if (self.device != null) {
                errdefer {
                    self.vram_slots[vslot] = .{};
                    self.vram_free[self.vram_free_len] = vslot;
                    self.vram_free_len += 1;
                }
                try self.scratch_miss_descs.ensureUnusedCapacity(self.allocator, 1);
                try self.scratch_miss_pids.append(self.allocator, pid);
                self.scratch_miss_descs.appendAssumeCapacity(.{
                    .dst_va = self.vramSlotVa(vslot),
                    .src_va = self.ramSlotVa(e.ram_slot),
                    .nbytes = nbytes,
                    .flags = 0,
                });
                e.vram_slot = vslot;
                self.vram_slots[vslot].page_id = pid;
            } else {
                @memcpy(self.vramSlotEmuSlice(vslot).?[0..nbytes], self.ramSlotSlice(e.ram_slot).?[0..nbytes]);
                e.vram_slot = vslot;
                self.vram_slots[vslot].page_id = pid;
                self.finishH2dPage(pid);
            }
            self.stats.misses_h2d += 1;
            self.stats.prefetches_issued += 1;
            self.stats.bytes_h2d += nbytes;
        }

        if (self.scratch_miss_descs.items.len > 0) {
            try self.submitBatchedH2dDescs(self.scratch_miss_pids.items, self.scratch_miss_descs.items, null);
            for (self.scratch_miss_pids.items) |pid| {
                const vslot = self.entries[pid].vram_slot;
                if (vslot != NONE and self.vram_slots[vslot].seg == .none) {
                    self.slruInsertProbHead(vslot);
                }
            }
        }
        return self.scratch_miss_pids.items.len + direct_started + disk_kicked;
    }
};

/// Non-uniform knapsack slot partitioner: distributes `total_slots` across layers
/// proportionally to `weights`, clamped to `max_per_layer`.
pub fn allocateLayerSlots(
    total_slots: usize,
    weights: []const f32,
    max_per_layer: []const usize,
    out_slots: []usize,
) void {
    std.debug.assert(weights.len == max_per_layer.len and weights.len == out_slots.len);
    const n = weights.len;
    @memset(out_slots, 0);
    if (n == 0 or total_slots == 0) return;

    var max_sum: usize = 0;
    for (max_per_layer) |m| max_sum +|= m;
    var remaining: usize = @min(total_slots, max_sum);
    if (remaining == 0) return;

    while (remaining > 0) {
        var w_sum: f64 = 0.0;
        var uncapped_count: usize = 0;
        for (0..n) |i| {
            if (out_slots[i] < max_per_layer[i]) {
                uncapped_count += 1;
                w_sum += @max(@as(f64, weights[i]), 0.0);
            }
        }
        if (uncapped_count == 0) break;

        var added_any: usize = 0;
        if (w_sum <= 0.0) {
            const per = @max(@as(usize, 1), remaining / uncapped_count);
            for (0..n) |i| {
                if (remaining == 0) break;
                if (out_slots[i] < max_per_layer[i]) {
                    const give = @min(remaining, @min(per, max_per_layer[i] - out_slots[i]));
                    out_slots[i] += give;
                    remaining -= give;
                    added_any += give;
                }
            }
        } else {
            const budget = remaining;
            for (0..n) |i| {
                if (out_slots[i] >= max_per_layer[i]) continue;
                const w = @max(@as(f64, weights[i]), 0.0);
                const ideal: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(budget)) * (w / w_sum)));
                const give = @min(remaining, @min(ideal, max_per_layer[i] - out_slots[i]));
                if (give > 0) {
                    out_slots[i] += give;
                    remaining -= give;
                    added_any += give;
                }
            }
            if (remaining > 0 and added_any == 0) {
                // Largest-weight uncapped remainder distribution when floor rounded all to 0.
                while (remaining > 0) {
                    var best_i: ?usize = null;
                    var best_w: f64 = -1.0;
                    for (0..n) |i| {
                        if (out_slots[i] < max_per_layer[i]) {
                            const w = @max(@as(f64, weights[i]), 0.0);
                            if (w > best_w) {
                                best_w = w;
                                best_i = i;
                            }
                        }
                    }
                    const bi = best_i orelse break;
                    out_slots[bi] += 1;
                    remaining -= 1;
                }
            }
        }
    }
}

test "VirtualPagePool SLRU protects hot working set under scan churn" {
    const allocator = std.testing.allocator;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 16,
        .num_vram_slots = 4, // prot_cap = 3, prob = 1
        .num_ram_slots = 16,
        .protected_ratio_pct = 75,
    });
    defer pool.deinit();

    // Populate 16 pages in RAM with distinct byte markers
    for (0..16) |pid| {
        const rs = try pool.allocRamSlot();
        pool.bindRamPage(@intCast(pid), rs, false);
        @memset(pool.ramSlotSlice(rs).?, @as(u8, @intCast(pid + 1)));
    }

    // Touch hot pages {0, 1} twice so they promote to SLRU protected segment
    for (0..2) |_| {
        const va0 = try pool.ensureResident(0, null);
        const va1 = try pool.ensureResident(1, null);
        try std.testing.expect(va0 != 0 and va1 != 0);
    }

    // Stream 14 cold scan pages {2..15} once each -> should cycle in probationary without evicting hot {0, 1}
    for (2..16) |pid| {
        const va = try pool.ensureResident(@intCast(pid), null);
        try std.testing.expectEqual(@as(u8, @intCast(pid + 1)), @as([*]const u8, @ptrFromInt(va))[0]);
    }

    // Both hot pages {0, 1} must still hit in VRAM
    const hits_before = pool.stats.hits_vram;
    _ = try pool.ensureResident(0, null);
    _ = try pool.ensureResident(1, null);
    try std.testing.expectEqual(hits_before + 2, pool.stats.hits_vram);
}

test "VirtualPagePool pin guard prevents eviction and tracks clean vs dirty evictions" {
    const allocator = std.testing.allocator;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 4,
        .num_vram_slots = 2,
        .num_ram_slots = 4,
    });
    defer pool.deinit();

    for (0..4) |pid| {
        const rs = try pool.allocRamSlot();
        pool.bindRamPage(@intCast(pid), rs, false);
        @memset(pool.ramSlotSlice(rs).?, @as(u8, @intCast(0x40 + pid)));
    }

    // Load page 0 (dirty) and page 1 (clean), pin both -> page 2 must fail AllSlotsPinned
    _ = try pool.ensureResident(0, null);
    pool.markDirty(0);
    pool.pin(0);
    _ = try pool.ensureResident(1, null);
    pool.pin(1);
    try std.testing.expectError(error.AllSlotsPinned, pool.ensureResident(2, null));

    // Unpin page 1 (clean) -> evicting it must increment evictions_clean, keeping page 0 pinned
    pool.unpin(1);
    _ = try pool.ensureResident(2, null);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions_clean);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);

    // Unpin page 0 (dirty), ensure page 3 -> must spill dirty D2H to RAM and increment evictions_dirty_d2h
    pool.unpin(0);
    pool.markDirty(2);
    const slot0 = pool.entries[0].vram_slot;
    @memset(pool.vramSlotEmuSlice(slot0).?, 0xAB);
    _ = try pool.ensureResident(3, null);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions_dirty_d2h);
    try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
    try std.testing.expectEqual(@as(u8, 0xAB), pool.ramSlotSlice(pool.entries[0].ram_slot).?[17]);
}

test "allocateLayerSlots handles skewed weights, clamping, and exact totals" {
    const weights = [_]f32{ 10.0, 4.0, 2.0, 0.0 };
    const caps = [_]usize{ 6, 20, 20, 4 };
    var out: [4]usize = undefined;

    allocateLayerSlots(20, &weights, &caps, &out);
    try std.testing.expectEqual(@as(usize, 6), out[0]); // clamped
    try std.testing.expect(out[1] > out[2]);
    try std.testing.expectEqual(@as(usize, 20), out[0] + out[1] + out[2] + out[3]);

    // Total exceeding capacity sum clamps cleanly
    allocateLayerSlots(100, &weights, &caps, &out);
    try std.testing.expectEqualSlices(usize, &caps, &out);
}

test "VirtualPagePool 3-tier read-only oversubscribed RAM reclaims clean disk-backed RAM slots" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_ro3_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/ro_spill.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd = try util.common.openFd(disk_path.ptr, .rdwr_creat_trunc, 0o600);
    defer util.common.closeFd(fd);

    const page_bytes: usize = 256;
    const num_pages: usize = 16;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = 4,
        .num_ram_slots = 6,
        .disk_fd = fd,
    });
    defer pool.deinit();

    var page_buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        @memset(&page_buf, @as(u8, @intCast(0x20 + pid)));
        const off = @as(u64, pid) * page_bytes;
        try pwriteExactFd(fd, &page_buf, off);
        pool.bindDiskPage(@intCast(pid), off);
        if (pid < 6) {
            const rs = try pool.allocRamSlot();
            @memcpy(pool.ramSlotSlice(rs).?, &page_buf);
            pool.bindRamPage(@intCast(pid), rs, false);
        }
    }

    for (0..2) |_| {
        for (0..num_pages) |pid| {
            const va = try pool.ensureResident(@intCast(pid), null);
            try std.testing.expectEqual(@as(u8, @intCast(0x20 + pid)), @as([*]const u8, @ptrFromInt(va))[0]);
        }
    }
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);
    try std.testing.expect(pool.stats.bytes_disk_read > 0);
}

test "VirtualPagePool keeps clean disk-backed VRAM victims in RAM and swaps without disk reads" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_noswap_thrash");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/slab.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd = try util.common.openFd(disk_path.ptr, .rdwr_creat_trunc, 0o600);
    defer util.common.closeFd(fd);

    const page_bytes: usize = 256;
    var page0: [page_bytes]u8 = undefined;
    var page1: [page_bytes]u8 = undefined;
    @memset(&page0, 0x31);
    @memset(&page1, 0x42);
    try pwriteExactFd(fd, &page0, 0);
    try pwriteExactFd(fd, &page1, page_bytes);

    // 1. Inclusive mode with free RAM slot demotes clean has_disk victim to .ram (0 disk reads).
    {
        var pool = try VirtualPagePool.init(allocator, null, null, .{
            .page_bytes = page_bytes,
            .num_pages = 2,
            .num_vram_slots = 1,
            .num_ram_slots = 2,
            .disk_fd = fd,
            .non_inclusive = false,
        });
        defer pool.deinit();

        pool.bindDiskPage(0, 0);
        pool.bindDiskPage(1, page_bytes);
        const vs0 = try pool.allocFreeVramSlot();
        @memcpy(pool.vramSlotEmuSlice(vs0).?, &page0);
        pool.bindVramPage(0, vs0);
        const rs1 = try pool.allocRamSlot();
        @memcpy(pool.ramSlotSlice(rs1).?, &page1);
        pool.bindRamPage(1, rs1, false);

        const va1 = try pool.ensureResident(1, null);
        try std.testing.expectEqual(@as(u8, 0x42), @as([*]const u8, @ptrFromInt(va1))[0]);
        try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
        try std.testing.expect(pool.entries[0].ram_slot != NONE);
        try std.testing.expectEqual(@as(u64, 0), pool.stats.bytes_disk_read);
        try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);

        const va0 = try pool.ensureResident(0, null);
        try std.testing.expectEqual(@as(u8, 0x31), @as([*]const u8, @ptrFromInt(va0))[0]);
        try std.testing.expectEqual(@as(u64, 0), pool.stats.bytes_disk_read);
    }

    // 2. Non-inclusive mode with ram_free_len == 0 swaps RAM<->VRAM instead of dropping to .disk.
    {
        var pool = try VirtualPagePool.init(allocator, null, null, .{
            .page_bytes = page_bytes,
            .num_pages = 2,
            .num_vram_slots = 1,
            .num_ram_slots = 1,
            .disk_fd = fd,
            .non_inclusive = true,
        });
        defer pool.deinit();

        pool.bindDiskPage(0, 0);
        pool.bindDiskPage(1, page_bytes);
        const vs0 = try pool.allocFreeVramSlot();
        @memcpy(pool.vramSlotEmuSlice(vs0).?, &page0);
        pool.bindVramPage(0, vs0);
        const rs1 = try pool.allocRamSlot();
        @memcpy(pool.ramSlotSlice(rs1).?, &page1);
        pool.bindRamPage(1, rs1, false);

        const va1 = try pool.ensureResident(1, null);
        try std.testing.expectEqual(@as(u8, 0x42), @as([*]const u8, @ptrFromInt(va1))[0]);
        try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
        try std.testing.expect(pool.entries[0].ram_slot != NONE);
        try std.testing.expect(pool.entries[0].has_disk);
        try std.testing.expectEqual(@as(u64, 0), pool.stats.bytes_disk_read);

        const va0 = try pool.ensureResident(0, null);
        try std.testing.expectEqual(@as(u8, 0x31), @as([*]const u8, @ptrFromInt(va0))[0]);
        try std.testing.expectEqual(@as(u64, 0), pool.stats.bytes_disk_read);
    }
}

test "DirectIoRing 4KiB O_DIRECT fallback and batched QD=32 write/read round-trip" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 4096), alignDiskSize(1));
    try std.testing.expectEqual(@as(usize, 4096), alignDiskSize(4096));
    try std.testing.expectEqual(@as(usize, 8192), alignDiskSize(4097));

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_direct_io_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/direct_batch.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(disk_path.ptr);
        allocator.free(disk_path);
    }
    const opened = try openDirectOrBuffered(disk_path.ptr);
    defer util.common.closeFd(opened.fd);

    const n_slots: usize = 36;
    const slot_bytes: usize = DISK_ALIGN;
    const wbuf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), n_slots * slot_bytes);
    defer allocator.free(wbuf);
    const rbuf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), n_slots * slot_bytes);
    defer allocator.free(rbuf);
    @memset(rbuf, 0);

    try std.testing.expect(isDiskAligned(wbuf.ptr, slot_bytes, 0));
    try std.testing.expect(isDiskAligned(rbuf.ptr, slot_bytes, slot_bytes));

    for (0..n_slots) |i| {
        const sl = wbuf[i * slot_bytes ..][0..slot_bytes];
        for (sl, 0..) |*b, j| {
            b.* = @truncate((i * 37) +% (j * 13) +% 0x5A);
        }
    }

    var io_ring = DirectIoRing.init(allocator);
    defer io_ring.deinit();
    io_ring.registerBuffer(wbuf.ptr, wbuf.len);

    var w_ops: [n_slots]DirectIoRing.IoOp = undefined;
    var r_ops: [n_slots]DirectIoRing.IoOp = undefined;
    for (0..n_slots) |i| {
        const off = @as(u64, i) * slot_bytes;
        w_ops[i] = .{ .op = .write, .buf = wbuf[i * slot_bytes ..].ptr, .len = slot_bytes, .offset = off };
        r_ops[i] = .{ .op = .read, .buf = rbuf[i * slot_bytes ..].ptr, .len = slot_bytes, .offset = off };
    }
    try io_ring.submitAndWaitBatch(opened.fd, &w_ops);

    io_ring.registerBuffer(rbuf.ptr, rbuf.len);
    const pending = try io_ring.submitBatchAsync(opened.fd, &r_ops);
    try io_ring.waitBatch(opened.fd, &r_ops, pending);

    try std.testing.expectEqualSlices(u8, wbuf, rbuf);
}

test "vpage 3-tier batched disk staging does not steal active batch RAM slots" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_3tier_batch_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/spill.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd = try util.common.openFd(disk_path.ptr, .rdwr_creat_trunc, 0o600);
    defer util.common.closeFd(fd);

    const page_bytes: usize = 4096;
    const num_pages: usize = 24;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = 10,
        .num_ram_slots = 12,
        .disk_fd = fd,
    });
    defer pool.deinit();

    var page_buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        for (&page_buf, 0..) |*b, off| {
            b.* = @truncate(pid *% 17 +% off);
        }
        const disk_off = @as(u64, pid) * page_bytes;
        try pwriteExactFd(fd, &page_buf, disk_off);
        pool.bindDiskPage(@intCast(pid), disk_off);
        if (pid < 12) {
            const rs = try pool.allocRamSlot();
            @memcpy(pool.ramSlotSlice(rs).?, &page_buf);
            pool.bindRamPage(@intCast(pid), rs, false);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), pool.ram_free_len);

    const req = [_]PageId{ 12, 13, 14, 15, 16, 17, 18, 19 };
    _ = try pool.prefetchManyH2D(&req);
    var vas: [req.len]u64 = undefined;
    try pool.ensureManyResident(&req, null, &vas);

    for (req) |pid| {
        const vslot = pool.entries[pid].vram_slot;
        try std.testing.expect(vslot != NONE);
        const got = pool.vramSlotEmuSlice(vslot).?;
        for (got, 0..) |b, off| {
            const exp: u8 = @truncate(@as(usize, pid) *% 17 +% off);
            try std.testing.expectEqual(exp, b);
        }
    }
}

test "openDirectOrBuffered rejects existing files and symlinks without truncation" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_open_excl_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }

    const target_path = try std.fmt.allocPrintSentinel(allocator, "{s}/target.txt", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(target_path.ptr);
        allocator.free(target_path);
    }
    const wr_fd = try util.common.openFd(target_path.ptr, .write_excl, 0o600);
    try util.common.writeAllFd(wr_fd, "keep");
    util.common.closeFd(wr_fd);

    // Existing regular file must be rejected
    try std.testing.expectError(error.OpenFailed, openDirectOrBuffered(target_path.ptr));

    // Symlink pointing to target file must be rejected and target preserved
    const link_path = try std.fmt.allocPrintSentinel(allocator, "{s}/spill_link.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(link_path.ptr);
        allocator.free(link_path);
    }
    try std.Io.Dir.cwd().symLink(std.testing.io, target_path, link_path, .{});
    try std.testing.expectError(error.OpenFailed, openDirectOrBuffered(link_path.ptr));

    var check_buf: [4]u8 = undefined;
    const rd_fd = try util.common.openFd(target_path.ptr, .read, 0);
    defer util.common.closeFd(rd_fd);
    try util.common.preadExactFd(rd_fd, &check_buf, 0);
    try std.testing.expectEqualStrings("keep", &check_buf);
}

test "VirtualPagePool frequency-aware SLRU scan guard and dynamic slot rebalance" {
    const allocator = std.testing.allocator;
    const slab = try allocator.alloc(u8, 6 * 256);
    defer allocator.free(slab);
    @memset(slab, 0);
    const base = @intFromPtr(slab.ptr);
    const vas_a = [_]u64{ base + 0 * 256, base + 1 * 256, base + 2 * 256 };
    const vas_b = [_]u64{ base + 3 * 256, base + 4 * 256, base + 5 * 256 };

    var pool_a = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 8,
        .num_vram_slots = 3,
        .max_vram_slots = 6,
        .num_ram_slots = 8,
        .promote_threshold = 2,
        .external_vram = true,
        .initial_slot_vas = &vas_a,
    });
    defer pool_a.deinit();

    var pool_b = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 8,
        .num_vram_slots = 3,
        .max_vram_slots = 6,
        .num_ram_slots = 8,
        .promote_threshold = 2,
        .external_vram = true,
        .initial_slot_vas = &vas_b,
    });
    defer pool_b.deinit();

    for (0..8) |pid| {
        const ra = try pool_a.allocRamSlot();
        pool_a.bindRamPage(@intCast(pid), ra, false);
        @memset(pool_a.ramSlotSlice(ra).?, @as(u8, @intCast(pid + 0x10)));

        const rb = try pool_b.allocRamSlot();
        pool_b.bindRamPage(@intCast(pid), rb, false);
        @memset(pool_b.ramSlotSlice(rb).?, @as(u8, @intCast(pid + 0x20)));
    }

    // Build frequency on pages 0, 1 in pool_a; sweep pages 2..7 with is_scan=true -> 0, 1 remain resident.
    const hot = [_]PageId{ 0, 1 };
    var out_hot: [2]u64 = undefined;
    try pool_a.ensureManyResidentEx(&hot, null, &out_hot, false);
    try pool_a.ensureManyResidentEx(&hot, null, &out_hot, false);
    const scan_pages = [_]PageId{ 2, 3, 4, 5, 6, 7 };
    for (scan_pages) |sp| {
        var single_va: [1]u64 = undefined;
        try pool_a.ensureManyResidentEx(&.{sp}, null, &single_va, true);
    }
    try std.testing.expectEqual(Tier.vram, pool_a.entries[0].tier);
    try std.testing.expectEqual(Tier.vram, pool_a.entries[1].tier);
    try std.testing.expect(pool_a.entries[0].freq >= 2);

    // Reclaim 1 clean slot from pool_a and grant it to pool_b dynamically.
    const donated_va = (try pool_a.reclaimOneCleanSlot()) orelse return error.ExpectedCleanSlot;
    try pool_b.grantSlotVa(donated_va);
    try std.testing.expectEqual(@as(usize, 2), pool_a.activeVramSlots());
    try std.testing.expectEqual(@as(usize, 4), pool_b.activeVramSlots());
    try std.testing.expect(pool_a.entries[0].tier == .vram);
}

test "VirtualPagePool ensureManyResidentEx waves disk staging when batch exceeds num_ram_slots" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_wave_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/spill.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(disk_path.ptr);
        allocator.free(disk_path);
    }
    const opened = try openDirectOrBuffered(disk_path.ptr);
    defer util.common.closeFd(opened.fd);

    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 4096,
        .num_pages = 6,
        .num_vram_slots = 4,
        .num_ram_slots = 2,
        .disk_fd = opened.fd,
    });
    defer pool.deinit();

    const page_buf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), 4096);
    defer allocator.free(page_buf);
    for (0..6) |pid| {
        @memset(page_buf, @intCast(pid + 0x41));
        const off = @as(u64, pid) * 4096;
        try pwriteExactFd(opened.fd, page_buf, off);
        pool.bindDiskPage(@intCast(pid), off);
    }

    const req = [_]PageId{ 0, 1, 2, 3 };
    for (req) |pid| pool.pin(pid);
    defer for (req) |pid| pool.unpin(pid);
    var out_vas: [4]u64 = undefined;
    try pool.ensureManyResidentEx(&req, null, &out_vas, false);
    for (req, 0..) |pid, i| {
        try std.testing.expectEqual(Tier.vram, pool.entries[pid].tier);
        try std.testing.expect(out_vas[i] != 0);
        const bytes: [*]const u8 = @ptrFromInt(out_vas[i]);
        try std.testing.expectEqual(@as(u8, @intCast(pid + 0x41)), bytes[0]);
    }
}

test "VirtualPagePool ensureManyResidentEx loads RAM-only pages before disk-staging waves" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_rebal_wave_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/spill.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(disk_path.ptr);
        allocator.free(disk_path);
    }
    const opened = try openDirectOrBuffered(disk_path.ptr);
    defer util.common.closeFd(opened.fd);

    const pb: usize = 4096;
    const ext_slab = try allocator.alloc(u8, 11 * pb);
    defer allocator.free(ext_slab);
    @memset(ext_slab, 0);
    var init_vas: [10]u64 = undefined;
    for (0..10) |s| init_vas[s] = @intFromPtr(ext_slab.ptr) + s * pb;

    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = pb,
        .num_pages = 32,
        .num_vram_slots = 10,
        .max_vram_slots = 11,
        .num_ram_slots = 10,
        .disk_fd = opened.fd,
        .external_vram = true,
        .initial_slot_vas = &init_vas,
    });
    defer pool.deinit();

    const page_buf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), pb);
    defer allocator.free(page_buf);
    for (0..32) |pid| {
        @memset(page_buf, @intCast(pid + 1));
        const off = @as(u64, pid) * pb;
        try pwriteExactFd(opened.fd, page_buf, off);
        pool.bindDiskPage(@intCast(pid), off);
        if (pid >= 6 and pid < 16) {
            const rs = try pool.allocRamSlot();
            @memcpy(pool.ramSlotSlice(rs).?, page_buf);
            pool.bindRamPage(@intCast(pid), rs, false);
        }
    }

    // Simulate rebalancing growth from 10 to 11 active VRAM slots (> 10 RAM slots).
    try pool.grantSlotVa(@intFromPtr(ext_slab.ptr) + 10 * pb);
    try std.testing.expectEqual(@as(usize, 11), pool.activeVramSlots());

    // Place 10 disk-only pages BEFORE 1 RAM-only page (6); all 11 pinned > 10 RAM slots.
    const req = [_]PageId{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 6 };
    for (req) |pid| pool.pin(pid);
    defer for (req) |pid| pool.unpin(pid);

    var out_vas: [11]u64 = undefined;
    try pool.ensureManyResidentEx(&req, null, &out_vas, false);
    for (req, 0..) |pid, i| {
        try std.testing.expectEqual(Tier.vram, pool.entries[pid].tier);
        try std.testing.expect(out_vas[i] != 0);
        const bytes: [*]const u8 = @ptrFromInt(out_vas[i]);
        try std.testing.expectEqual(@as(u8, @intCast(pid + 1)), bytes[0]);
    }
}

test "VirtualPagePool non-inclusive exact-fit swap conserves slots and byte integrity" {
    const allocator = std.testing.allocator;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 8,
        .num_vram_slots = 3,
        .num_ram_slots = 5,
        .non_inclusive = true,
    });
    defer pool.deinit();

    for (0..3) |pid| {
        const vs = try pool.allocFreeVramSlot();
        @memset(pool.vramSlotEmuSlice(vs).?, @as(u8, @intCast(0xA0 + pid)));
        pool.bindVramPage(@intCast(pid), vs);
    }
    for (3..8) |pid| {
        const rs = try pool.allocRamSlot();
        @memset(pool.ramSlotSlice(rs).?, @as(u8, @intCast(0xA0 + pid)));
        pool.bindRamPage(@intCast(pid), rs, false);
    }
    try std.testing.expectEqual(@as(usize, 0), pool.vram_free_len);
    try std.testing.expectEqual(@as(usize, 0), pool.ram_free_len);

    const batches = [_][3]PageId{
        .{ 3, 4, 5 },
        .{ 6, 7, 0 },
        .{ 1, 2, 4 },
    };
    var out_vas: [3]u64 = undefined;
    for (batches) |b| {
        for (b) |pid| pool.pin(pid);
        try pool.ensureManyResident(&b, null, &out_vas);
        for (b, 0..) |pid, i| {
            try std.testing.expectEqual(Tier.vram, pool.entries[pid].tier);
            try std.testing.expectEqual(NONE, pool.entries[pid].ram_slot);
            try std.testing.expectEqual(@as(u8, @intCast(0xA0 + pid)), @as([*]const u8, @ptrFromInt(out_vas[i]))[0]);
            pool.unpin(pid);
        }
        try std.testing.expectEqual(@as(usize, 0), pool.vram_free_len);
        try std.testing.expectEqual(@as(usize, 0), pool.ram_free_len);
    }
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);
    try std.testing.expect(pool.stats.evictions_demote_d2h >= 9);
    try std.testing.expect(pool.stats.ram_slabs_released >= 9);
}

test "VirtualPagePool D2H demote failure rolls back pre-submit and keeps post-submit slot" {
    const allocator = std.testing.allocator;

    const MockHal = struct {
        alloc_ctx: std.mem.Allocator,
        fail_alloc_sig: bool = false,
        fail_copy: bool = false,
        fail_wait: bool = false,
        sigs_allocated: usize = 0,
        sigs_freed: usize = 0,
        sig_vals: [16]i64 = @splat(0),

        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            const buf = st.alloc_ctx.alloc(u8, bytes) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = bytes,
                .handle = bytes,
                .host_ptr = buf.ptr,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (buf.host_ptr) |p| st.alloc_ctx.free(p[0..@intCast(buf.size)]);
        }
        fn enablePeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            unreachable;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 0 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSignal(ctx: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (st.fail_wait) return error.Timeout;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(ctx: *anyopaque, _: hal.QueueHandle, dst: u64, src: u64, nbytes: usize, sig: ?*hal.Signal) hal.Error!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (st.fail_copy) return error.HipError;
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..nbytes], @as([*]const u8, @ptrFromInt(src))[0..nbytes]);
            if (sig) |s| {
                if (s.host_ptr) |hp| hp.* = 0;
            }
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSignal(ctx: *anyopaque, _: u32) hal.Error!hal.Signal {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (st.fail_alloc_sig) return error.OutOfMemory;
            const slot = st.sigs_allocated % st.sig_vals.len;
            st.sigs_allocated += 1;
            st.sig_vals[slot] = 1;
            return .{ .handle_va = 0, .host_ptr = @ptrCast(&st.sig_vals[slot]) };
        }
        fn freeSignal(ctx: *anyopaque, _: u32, _: hal.Signal) void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.sigs_freed += 1;
        }
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}

        const vt = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeer,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraphCapture,
            .endGraphCapture = endGraphCapture,
            .replayGraph = replayGraph,
        };
    };

    var mock = MockHal{ .alloc_ctx = allocator };
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vt };
    var pool = try VirtualPagePool.init(allocator, dev, .{ .dev_idx = 0, .idx = 0 }, .{
        .page_bytes = 256,
        .num_pages = 2,
        .num_vram_slots = 1,
        .num_ram_slots = 1,
        .non_inclusive = true,
    });
    defer {
        mock.fail_wait = false;
        mock.fail_copy = false;
        pool.deinit();
    }

    const vs = try pool.allocFreeVramSlot();
    @memset(@as([*]u8, @ptrFromInt(pool.vramSlotVa(vs)))[0..256], 0x5A);
    pool.bindVramPage(0, vs);

    // 1. Pre-submit failure on allocSignal restores rslot and keeps dirty=false untouched.
    mock.fail_alloc_sig = true;
    try std.testing.expectError(error.OutOfMemory, pool.evictSpecificPageToLowerTier(0, false));
    try std.testing.expectEqual(NONE, pool.entries[0].ram_slot);
    try std.testing.expectEqual(Tier.vram, pool.entries[0].tier);
    try std.testing.expect(!pool.entries[0].dirty);
    try std.testing.expectEqual(TransferKind.idle, pool.entries[0].transfer);
    try std.testing.expectEqual(@as(usize, 1), pool.ram_free_len);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_demote_d2h);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.bytes_d2h);
    mock.fail_alloc_sig = false;

    // 2. Pre-submit failure on submitCopyAsync frees signal and rslot, preserving dirty=true.
    pool.entries[0].dirty = true;
    mock.fail_copy = true;
    try std.testing.expectError(error.HipError, pool.evictSpecificPageToLowerTier(0, true));
    try std.testing.expectEqual(NONE, pool.entries[0].ram_slot);
    try std.testing.expectEqual(Tier.vram, pool.entries[0].tier);
    try std.testing.expect(pool.entries[0].dirty);
    try std.testing.expectEqual(TransferKind.idle, pool.entries[0].transfer);
    try std.testing.expectEqual(@as(usize, 1), pool.ram_free_len);
    try std.testing.expectEqual(@as(usize, 1), mock.sigs_allocated);
    try std.testing.expectEqual(@as(usize, 1), mock.sigs_freed);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.bytes_d2h);
    mock.fail_copy = false;

    // 3. Post-submit wait failure keeps rslot attached so in-flight DMA never UAFs.
    mock.fail_wait = true;
    try std.testing.expectError(error.Timeout, pool.evictSpecificPageToLowerTier(0, true));
    try std.testing.expect(pool.entries[0].ram_slot != NONE);
    try std.testing.expectEqual(TransferKind.d2h, pool.entries[0].transfer);
    try std.testing.expectEqual(@as(usize, 0), pool.ram_free_len);
    try std.testing.expectEqual(@as(usize, 1), pool.inflight_pages.items.len);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions_dirty_d2h);

    // Clearing fail_wait completes the in-flight D2H cleanly.
    mock.fail_wait = false;
    try pool.waitPageTransfer(0);
    try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
    try std.testing.expectEqual(NONE, pool.entries[0].vram_slot);
    try std.testing.expect(pool.entries[0].ram_slot != NONE);
    try std.testing.expectEqual(@as(u8, 0x5A), pool.ramSlotSlice(pool.entries[0].ram_slot).?[0]);
}

test "VirtualPagePool swapPromoteWithEvict tracks in-flight signals on waitSignal failure" {
    const allocator = std.testing.allocator;

    const SwapMockHal = struct {
        alloc_ctx: std.mem.Allocator,
        fail_copy_at: usize = 0, // 1-based copy index to fail
        fail_wait_at: usize = 0, // 1-based wait index to fail
        copy_calls: usize = 0,
        wait_calls: usize = 0,
        sigs_allocated: usize = 0,
        sigs_freed: usize = 0,
        sig_vals: [16]i64 = @splat(0),

        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            const buf = st.alloc_ctx.alloc(u8, bytes) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = bytes,
                .handle = bytes,
                .host_ptr = buf.ptr,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (buf.host_ptr) |p| st.alloc_ctx.free(p[0..@intCast(buf.size)]);
        }
        fn enablePeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            unreachable;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 0 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSignal(ctx: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.wait_calls += 1;
            if (st.fail_wait_at == st.wait_calls) return error.Timeout;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(ctx: *anyopaque, _: hal.QueueHandle, dst: u64, src: u64, nbytes: usize, sig: ?*hal.Signal) hal.Error!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.copy_calls += 1;
            if (st.fail_copy_at == st.copy_calls) return error.HipError;
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..nbytes], @as([*]const u8, @ptrFromInt(src))[0..nbytes]);
            if (sig) |s| {
                if (s.host_ptr) |hp| hp.* = 0;
            }
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSignal(ctx: *anyopaque, _: u32) hal.Error!hal.Signal {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            const slot = st.sigs_allocated % st.sig_vals.len;
            st.sigs_allocated += 1;
            st.sig_vals[slot] = 1;
            return .{ .handle_va = 0, .host_ptr = @ptrCast(&st.sig_vals[slot]) };
        }
        fn freeSignal(ctx: *anyopaque, _: u32, _: hal.Signal) void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.sigs_freed += 1;
        }
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}

        const vt = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeer,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraphCapture,
            .endGraphCapture = endGraphCapture,
            .replayGraph = replayGraph,
        };
    };

    var mock = SwapMockHal{ .alloc_ctx = allocator };
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &SwapMockHal.vt };
    var pool = try VirtualPagePool.init(allocator, dev, .{ .dev_idx = 0, .idx = 0 }, .{
        .page_bytes = 256,
        .num_pages = 2,
        .num_vram_slots = 1,
        .num_ram_slots = 1,
        .non_inclusive = true,
    });
    defer {
        mock.fail_copy_at = 0;
        mock.fail_wait_at = 0;
        pool.deinit();
    }

    const vs = try pool.allocFreeVramSlot();
    @memset(@as([*]u8, @ptrFromInt(pool.vramSlotVa(vs)))[0..256], 0xAA);
    pool.bindVramPage(0, vs);

    const rs = try pool.allocRamSlot();
    @memset(pool.ramSlotSlice(rs).?, 0xBB);
    pool.bindRamPage(1, rs, false);

    // 1. Copy 1 waitSignal timeout retains swap_sig and leaves SLRU/victim untouched.
    mock.fail_wait_at = 1;
    try std.testing.expectError(error.Timeout, pool.swapPromoteWithEvict(1, vs));
    try std.testing.expect(pool.swap_sig != null);
    try std.testing.expect(pool.swap_pending == null);
    try std.testing.expectEqual(@as(usize, 1), mock.sigs_allocated);
    try std.testing.expectEqual(@as(usize, 0), mock.sigs_freed);
    try std.testing.expectEqual(Tier.vram, pool.entries[0].tier);
    try std.testing.expectEqual(vs, pool.entries[0].vram_slot);
    try std.testing.expectEqual(Tier.ram, pool.entries[1].tier);
    try std.testing.expectEqual(rs, pool.entries[1].ram_slot);
    try std.testing.expect(pool.vram_slots[vs].seg != .none);

    // 2. Copy 2 pre-submit copy failure frees its signal (and reaps prior swap_sig via ensureSwapBounce) cleanly.
    mock.fail_wait_at = 0;
    mock.fail_copy_at = 3;
    try std.testing.expectError(error.HipError, pool.swapPromoteWithEvict(1, vs));
    try std.testing.expect(pool.swap_sig == null);
    try std.testing.expect(pool.swap_pending == null);
    try std.testing.expectEqual(@as(usize, 3), mock.sigs_allocated);
    try std.testing.expectEqual(@as(usize, 3), mock.sigs_freed);
    try std.testing.expectEqual(@as(PageId, 0), pool.vram_slots[vs].page_id);
    try std.testing.expect(pool.vram_slots[vs].seg != .none);

    // 3. Copy 2 post-submit waitSignal timeout tracks pending swap on `promote_pid` without freeing `sig2`
    //    or leaving `victim_pid` pointing at `vs`.
    mock.fail_copy_at = 0;
    mock.wait_calls = 0;
    mock.fail_wait_at = 2;
    try std.testing.expectError(error.Timeout, pool.swapPromoteWithEvict(1, vs));
    try std.testing.expect(pool.swap_pending != null);
    try std.testing.expectEqual(@as(PageId, 1), pool.vram_slots[vs].page_id);
    try std.testing.expectEqual(NONE, pool.entries[0].vram_slot);
    try std.testing.expectEqual(NONE, pool.entries[0].ram_slot);
    try std.testing.expectEqual(TransferKind.h2d, pool.entries[1].transfer);
    try std.testing.expect(pool.entries[1].inflight_sig != null);
    try std.testing.expectEqual(@as(usize, 1), pool.inflight_pages.items.len);
    try std.testing.expectEqual(@as(usize, 5), mock.sigs_allocated);
    try std.testing.expectEqual(@as(usize, 4), mock.sigs_freed);

    // 4. Demanding the evicted victim (`page 0`) waits on Copy 2 completion, moves victim data (`0xAA`)
    //    into `rslot`, puts victim in `.ram`, and frees `sig2` with zero leaks.
    mock.fail_wait_at = 0;
    try pool.waitPageTransfer(0);
    try std.testing.expect(pool.swap_pending == null);
    try std.testing.expectEqual(@as(usize, 0), pool.inflight_pages.items.len);
    try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
    try std.testing.expectEqual(rs, pool.entries[0].ram_slot);
    try std.testing.expectEqual(@as(u8, 0xAA), pool.ramSlotSlice(rs).?[0]);
    try std.testing.expectEqual(Tier.vram, pool.entries[1].tier);
    try std.testing.expectEqual(vs, pool.entries[1].vram_slot);
    try std.testing.expectEqual(NONE, pool.entries[1].ram_slot);
    try std.testing.expectEqual(@as(u8, 0xBB), @as([*]const u8, @ptrFromInt(pool.vramSlotVa(vs)))[0]);
    try std.testing.expectEqual(mock.sigs_allocated, mock.sigs_freed);
}

test "VirtualPagePool batched parallel stageManyDiskToRam CRC rollback and async prefetch join/deinit" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_fast_spill");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/fast_spill.bin", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd = try util.common.openFd(disk_path.ptr, .rdwr_creat_trunc, 0o600);
    defer util.common.closeFd(fd);

    const page_bytes: usize = 4096;
    const num_pages: usize = 12;
    var page_buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        @memset(&page_buf, @as(u8, @intCast(0x50 + pid)));
        try pwriteExactFd(fd, &page_buf, @as(u64, pid) * page_bytes);
    }

    const VerifyCtx = struct {
        fail_pid: PageId = NONE,
        calls: std.atomic.Value(usize) = .init(0),
        fn verify(ctx: *anyopaque, pid: PageId, _: u64, buf: []const u8) anyerror!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            _ = st.calls.fetchAdd(1, .monotonic);
            if (pid == st.fail_pid) return error.SlabCrcMismatch;
            const exp: u8 = @intCast(0x50 + pid);
            if (buf[0] != exp or buf[buf.len - 1] != exp) return error.SlabCrcMismatch;
        }
    };
    var vctx = VerifyCtx{};

    // 1. Batched stageManyDiskToRam loads all pages concurrently + verifies all in parallel.
    {
        var pool = try VirtualPagePool.init(allocator, null, null, .{
            .page_bytes = page_bytes,
            .num_pages = num_pages,
            .num_vram_slots = 4,
            .num_ram_slots = 8,
            .disk_fd = fd,
            .disk_read_verify_ctx = &vctx,
            .disk_read_verify_fn = VerifyCtx.verify,
        });
        defer pool.deinit();
        for (0..num_pages) |pid| pool.bindDiskPage(@intCast(pid), @as(u64, pid) * page_bytes);

        const batch = [_]PageId{ 0, 1, 2, 3, 4, 5, 6, 7 };
        try pool.stageManyDiskToRam(&batch, false);
        try std.testing.expectEqual(@as(usize, 8), vctx.calls.load(.monotonic));
        try std.testing.expectEqual(@as(usize, 0), pool.ram_free_len);
        for (batch) |pid| {
            try std.testing.expectEqual(Tier.ram, pool.entries[pid].tier);
            try std.testing.expectEqual(@as(u8, @intCast(0x50 + pid)), pool.ramSlotSlice(pool.entries[pid].ram_slot).?[0]);
        }

        // 2. CRC failure on one page in a parallel batch rolls back all newly staged slots cleanly.
        vctx.fail_pid = 10;
        const bad_batch = [_]PageId{ 8, 9, 10, 11 };
        try std.testing.expectError(error.SlabCrcMismatch, pool.stageManyDiskToRam(&bad_batch, false));
        for (bad_batch) |pid| {
            try std.testing.expectEqual(Tier.disk, pool.entries[pid].tier);
            try std.testing.expectEqual(NONE, pool.entries[pid].ram_slot);
            try std.testing.expect(!pool.entries[pid].disk_loading);
        }
        var used_ram: usize = 0;
        for (pool.entries) |ent| {
            if (ent.ram_slot != NONE) used_ram += 1;
        }
        try std.testing.expectEqual(pool.cfg.num_ram_slots, used_ram + pool.ram_free_len);
    }

    // 3. Async background prefetch joins cleanly on demand and in deinit (zero UAF/leak).
    {
        vctx.fail_pid = NONE;
        vctx.calls.store(0, .monotonic);
        var pool = try VirtualPagePool.init(allocator, null, null, .{
            .page_bytes = page_bytes,
            .num_pages = num_pages,
            .num_vram_slots = 4,
            .num_ram_slots = 8,
            .disk_fd = fd,
            .disk_read_verify_ctx = &vctx,
            .disk_read_verify_fn = VerifyCtx.verify,
        });
        defer pool.deinit();
        for (0..num_pages) |pid| pool.bindDiskPage(@intCast(pid), @as(u64, pid) * page_bytes);

        const pf_ids = [_]PageId{ 0, 1, 2, 3 };
        const kicked = try pool.prefetchManyH2DEx(&pf_ids, true);
        try std.testing.expectEqual(@as(usize, 4), kicked);
        // While disk_loading is set, cold-route RAM slab accessors must hide the partial slot.
        if (pool.async_disk_job != null) {
            try std.testing.expect(pool.entries[0].disk_loading);
            try std.testing.expectEqual(Tier.disk, pool.entries[0].tier);
            try std.testing.expect(!pool.hasHostRamSlab(0));
            try std.testing.expectEqual(@as(?[]u8, null), pool.ramSlabSliceForPage(0));
            try std.testing.expectEqual(@as(u64, 0), pool.ramSlabVaForPage(0));
        }
        try pool.joinAsyncDiskPrefetch();
        try std.testing.expect(!pool.entries[0].disk_loading);
        try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
        try std.testing.expect(pool.hasHostRamSlab(0));
        var vas: [4]u64 = undefined;
        try pool.ensureManyResident(&pf_ids, null, &vas);
        try std.testing.expectEqual(@as(usize, 4), vctx.calls.load(.monotonic));
        for (pf_ids, vas) |pid, va| {
            try std.testing.expect(!pool.entries[pid].disk_loading);
            try std.testing.expectEqual(@as(u8, @intCast(0x50 + pid)), @as([*]const u8, @ptrFromInt(va))[0]);
        }

        // Fire-and-forget async prefetch drained purely by deinit().
        const d_ids = [_]PageId{ 4, 5, 6, 7 };
        _ = try pool.prefetchManyH2DEx(&d_ids, true);
    }
    try std.testing.expectEqual(@as(usize, 8), vctx.calls.load(.monotonic));
}

test "VirtualPagePool routes RDNA1 < 4 MiB H2D via q_copy blit and >= 4 MiB via SDMA" {
    const allocator = std.testing.allocator;
    const MockHal = struct {
        alloc_ctx: std.mem.Allocator,
        gfx_target: u32 = 100101,
        sdma_ok: bool = true,
        single_blit_calls: usize = 0,
        batch_blit_calls: usize = 0,
        sdma_list_calls: usize = 0,
        sig_vals: [16]i64 = @splat(0),
        next_sig: usize = 0,
        allocs: std.ArrayList([]align(4096) u8) = .empty,

        fn deinit(self: *@This()) void {
            for (self.allocs.items) |buf| self.alloc_ctx.free(buf);
            self.allocs.deinit(self.alloc_ctx);
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, size: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const buf = self.alloc_ctx.alignedAlloc(u8, .fromByteUnits(4096), @max(size, 4096)) catch return error.OutOfMemory;
            @memset(buf, 0);
            self.allocs.append(self.alloc_ctx, buf) catch {
                self.alloc_ctx.free(buf);
                return error.OutOfMemory;
            };
            return .{ .va = @intFromPtr(buf.ptr), .size = size, .handle = size, .kind = kind, .dev_idx = dev, .host_ptr = buf.ptr };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return 0;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: []const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 1 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| {
                if (s.host_ptr) |hp| hp.* = 0;
            }
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(ctx: *anyopaque, _: hal.QueueHandle, dst: u64, src: u64, nbytes: usize, sig: ?*hal.Signal) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.single_blit_calls += 1;
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..nbytes], @as([*]const u8, @ptrFromInt(src))[0..nbytes]);
            if (sig) |s| {
                if (s.host_ptr) |hp| hp.* = 0;
            }
        }
        fn submitCopyBatchAsync(ctx: *anyopaque, _: hal.QueueHandle, descs_va: u64, _: u64, count: u32, sig: ?*hal.Signal) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.batch_blit_calls += 1;
            const ds: [*]const abi.Hix2BlitDesc = @ptrFromInt(descs_va);
            for (ds[0..count]) |d| {
                @memcpy(@as([*]u8, @ptrFromInt(d.dst_va))[0..d.nbytes], @as([*]const u8, @ptrFromInt(d.src_va))[0..d.nbytes]);
            }
            if (sig) |s| {
                if (s.host_ptr) |hp| hp.* = 0;
            }
        }
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSignal(ctx: *anyopaque, _: u32) hal.Error!hal.Signal {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.next_sig % self.sig_vals.len;
            self.next_sig += 1;
            self.sig_vals[idx] = 1;
            return .{ .handle_va = 0, .host_ptr = @ptrCast(&self.sig_vals[idx]) };
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 72;
        }
        fn gfxTarget(ctx: *anyopaque, _: u32) u32 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.gfx_target;
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
        fn sdmaSupported(ctx: *anyopaque, _: u32, lane: hal.SdmaLane) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.sdma_ok and (lane == .prefetch or lane == .bulk);
        }
        fn submitSdmaCopyList(ctx: *anyopaque, _: u32, segs: []const hal.SdmaCopySeg, _: []const hal.Signal, sig: ?*hal.Signal, _: hal.SdmaCopyOpts) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.sdma_list_calls += 1;
            for (segs) |sg| {
                @memcpy(@as([*]u8, @ptrFromInt(sg.dst_va))[0..@intCast(sg.nbytes)], @as([*]const u8, @ptrFromInt(sg.src_va))[0..@intCast(sg.nbytes)]);
            }
            if (sig) |s| {
                if (s.host_ptr) |hp| hp.* = 0;
            }
        }
        const vt = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeer,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraphCapture,
            .endGraphCapture = endGraphCapture,
            .replayGraph = replayGraph,
            .sdmaSupported = sdmaSupported,
            .submitSdmaCopyList = submitSdmaCopyList,
        };
    };

    var mock = MockHal{ .alloc_ctx = allocator };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vt };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    // Threshold helper checks: RDNA1 (< 4 MiB -> false with q_copy, >= 4 MiB -> true), RDNA2 (< 4 MiB -> true).
    try std.testing.expect(!shouldUseSdmaForH2d(dev, 0, .bulk, 791 * 1024, true));
    try std.testing.expect(shouldUseSdmaForH2d(dev, 0, .bulk, RDNA1_SDMA_MIN_BYTES, true));
    try std.testing.expect(shouldUseSdmaForH2d(dev, 0, .bulk, 791 * 1024, false));

    // Pool with 1 MiB pages: 1-page decode miss (< 4 MiB) uses q_copy blit on RDNA1;
    // 4-page batch (4 MiB >= 4 MiB) uses SDMA on RDNA1.
    const page_bytes: usize = 1024 * 1024;
    var pool = try VirtualPagePool.init(allocator, dev, q, .{
        .page_bytes = page_bytes,
        .num_pages = 8,
        .num_vram_slots = 4,
        .num_ram_slots = 8,
        .non_inclusive = false,
        .sdma_lane = .prefetch,
    });
    defer pool.deinit();
    for (0..8) |pid| {
        const rs = try pool.allocRamSlot();
        @memset(pool.ramSlotSlice(rs).?, @intCast(0x20 + pid));
        pool.bindRamPage(@intCast(pid), rs, false);
    }

    var vas1: [1]u64 = undefined;
    try pool.ensureManyResident(&.{0}, null, &vas1);
    try std.testing.expectEqual(@as(usize, 1), mock.batch_blit_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.sdma_list_calls);

    var vas4: [4]u64 = undefined;
    try pool.ensureManyResident(&.{ 1, 2, 3, 4 }, null, &vas4);
    try std.testing.expectEqual(@as(usize, 1), mock.batch_blit_calls);
    try std.testing.expectEqual(@as(usize, 1), mock.sdma_list_calls);

    // On RDNA2 (100300), sub-4 MiB transfers continue using SDMA directly.
    mock.gfx_target = 100300;
    try std.testing.expect(shouldUseSdmaForH2d(dev, 0, .bulk, 791 * 1024, true));
    var vas_r2: [1]u64 = undefined;
    try pool.ensureManyResident(&.{5}, null, &vas_r2);
    try std.testing.expectEqual(@as(usize, 2), mock.sdma_list_calls);
    try std.testing.expectEqual(@as(usize, 1), mock.batch_blit_calls);
}
