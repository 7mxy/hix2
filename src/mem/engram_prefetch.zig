//! Rank-sharded asynchronous NVMe Engram table row-prefetch worker for DeepSeek-V4.1.
//!
//! DeepSeek-V4.1 consults large (~100 GiB) Engram embedding tables at sparse layers
//! (e.g. layers 1 and 14). To keep the hot decode step non-blocking and avoid
//! cross-rank kernel page-lock contention under TP:
//!   1. Each table is rank-sharded into disjoint contiguous row slices `[i0, i1)`.
//!   2. Lookup row indices are translated to page-aligned byte runs, sorted,
//!      deduplicated, and coalesced into contiguous `PageRun` spans.
//!   3. On Linux, resident pages are skipped via `mincore()` when mmap-backed, and
//!      misses are prefetched asynchronously on a worker thread via `io_uring`
//!      (batched `READ` / `MADVISE`), falling back cleanly to `pread` / `madvise`.

const std = @import("std");
const builtin = @import("builtin");
const linux = if (builtin.os.tag == .linux) std.os.linux else void;

pub const DEFAULT_PAGE_SIZE: usize = 4096;
pub const MAX_TABLES: usize = 16;
pub const MAX_LOOKAHEAD_LAYERS: u8 = 4;

pub const IoUringStrategy = enum(u8) {
    read = 0,
    madvise = 1,
};

pub const LayerLookaheadReq = struct {
    table_idx: u16,
    layer_idx: u16,
    global_rows: []const u64,
};

pub const EngramPrefetchConfig = struct {
    enabled: bool = false,
    use_io_uring: bool = true,
    page_size: usize = DEFAULT_PAGE_SIZE,
    max_runs_per_batch: usize = 256,
    tp_rank: u32 = 0,
    tp_world: u32 = 1,
    /// Multi-layer lookahead depth (`1..4`, LayerScope / PreScope arXiv:2509.23638).
    lookahead_layers: u8 = 1,
    /// Optional NUMA node hint matching rank-local placement (zero extra env vars).
    preferred_numa_node: ?u16 = null,
    /// Host memory pressure (%) threshold switching mmap `io_uring` strategy from READ to MADVISE.
    memory_pressure_madvise_pct: u8 = 80,
    /// Optional live pressure override (0..100) for telemetry integration / deterministic testing.
    host_memory_pressure_override_pct: ?u8 = null,
};

pub inline fn clampLookaheadLayers(depth: u8) u8 {
    return std.math.clamp(depth, 1, MAX_LOOKAHEAD_LAYERS);
}

pub fn selectIoUringStrategy(pressure_pct: u8, threshold_pct: u8, has_mmap: bool) IoUringStrategy {
    if (has_mmap and pressure_pct >= threshold_pct) return .madvise;
    return .read;
}

pub fn readHostMemoryPressurePct() ?u8 {
    if (comptime builtin.os.tag != .linux) return null;
    const path: [*:0]const u8 = "/proc/meminfo";
    const rc = linux.open(path, .{ .ACCMODE = .RDONLY }, 0);
    const s_rc: isize = @bitCast(rc);
    if (s_rc < 0) return null;
    const fd: linux.fd_t = @intCast(s_rc);
    defer _ = linux.close(fd);

    var buf: [4096]u8 = undefined;
    const r_rc = linux.read(fd, &buf, buf.len);
    const r_s: isize = @bitCast(r_rc);
    if (r_s <= 0) return null;
    const content = buf[0..@intCast(r_s)];

    var mem_total: ?u64 = null;
    var mem_avail: ?u64 = null;
    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |line| {
        const is_total = std.mem.startsWith(u8, line, "MemTotal:");
        const is_avail = std.mem.startsWith(u8, line, "MemAvailable:");
        if (!is_total and !is_avail) continue;
        const prefix_len = if (is_total) "MemTotal:".len else "MemAvailable:".len;
        const rest = std.mem.trimStart(u8, line[prefix_len..], " \t");
        var it = std.mem.tokenizeAny(u8, rest, " \t");
        const num_s = it.next() orelse continue;
        const kb = std.fmt.parseInt(u64, num_s, 10) catch continue;
        if (is_total) mem_total = kb else mem_avail = kb;
    }
    const total = mem_total orelse return null;
    const avail = mem_avail orelse return null;
    if (total == 0) return null;
    const used = total -| avail;
    return @intCast(@min(@as(u64, 100), (used * 100) / total));
}

pub const EngramTableDesc = struct {
    fd: std.posix.fd_t,
    base_file_offset: u64 = 0,
    total_rows: u64,
    row_bytes: u64,
    /// Optional mmap base covering `[local_byte_offset .. local_byte_offset + local_byte_len)`.
    mapped_ptr: ?[*]u8 = null,
    /// Optional staging cache buffer for direct NVMe/file reads (used when `mapped_ptr == null`).
    staging_buf: ?[]u8 = null,
    staging_stride: usize = 0,
};

pub const RankShardDesc = struct {
    desc: EngramTableDesc,
    row_start: u64,
    row_count: u64,
    local_file_offset: u64,
    local_byte_len: u64,
};

pub const PageRun = struct {
    table_idx: u16,
    /// Offset relative to the shard start (`local_file_offset` + `local_offset`).
    local_offset: u64,
    byte_len: usize,
    staging_slot: u32 = 0,
};

pub const PrefetchStats = struct {
    batches_submitted: u64 = 0,
    batches_completed: u64 = 0,
    batches_dropped_busy: u64 = 0,
    runs_executed: u64 = 0,
    bytes_prefetched: u64 = 0,
    bytes_advised: u64 = 0,
    pages_skipped_resident: u64 = 0,
    io_uring_batches: u64 = 0,
    io_uring_read_ops: u64 = 0,
    io_uring_madvise_ops: u64 = 0,
    lookahead_coalesced_spans: u64 = 0,
    pread_ops: u64 = 0,
    numa_node_hint: ?u16 = null,
};

const Lock = struct {
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,

    fn lock(self: *Lock, io: std.Io) void {
        self.mu.lockUncancelable(io);
    }

    fn unlock(self: *Lock, io: std.Io) void {
        self.mu.unlock(io);
    }

    fn wait(self: *Lock, io: std.Io) void {
        self.cv.waitUncancelable(io, &self.mu);
    }

    fn signal(self: *Lock, io: std.Io) void {
        self.cv.signal(io);
    }

    fn broadcast(self: *Lock, io: std.Io) void {
        self.cv.broadcast(io);
    }
};

pub fn computeRankRange(total_rows: u64, tp_rank: u32, tp_world: u32) struct { start: u64, count: u64 } {
    if (tp_world <= 1) return .{ .start = 0, .count = total_rows };
    const r = @min(tp_rank, tp_world - 1);
    const base = total_rows / tp_world;
    const rem = total_rows % tp_world;
    const start = @as(u64, r) * base + @min(@as(u64, r), rem);
    const count = base + @as(u64, if (r < rem) 1 else 0);
    return .{ .start = start, .count = count };
}

fn pageRunLess(_: void, a: PageRun, b: PageRun) bool {
    if (a.table_idx != b.table_idx) return a.table_idx < b.table_idx;
    return a.local_offset < b.local_offset;
}

/// Convert global row indices for `table_idx` into sorted, deduplicated, coalesced
/// page-aligned `PageRun`s owned by this `RankShardDesc`. Rows belonging to peer TP ranks
/// are skipped cleanly.
pub fn planPageRuns(
    allocator: std.mem.Allocator,
    table_idx: u16,
    shard: *const RankShardDesc,
    global_rows: []const u64,
    page_size: usize,
    max_runs: usize,
) ![]PageRun {
    const ps: u64 = @intCast(@max(@as(usize, 512), page_size));
    if (shard.row_count == 0 or shard.desc.row_bytes == 0 or max_runs == 0) {
        return try allocator.alloc(PageRun, 0);
    }

    var raw = std.ArrayList(PageRun).empty;
    defer raw.deinit(allocator);

    const row_end = shard.row_start + shard.row_count;
    for (global_rows) |g_row| {
        if (g_row < shard.row_start or g_row >= row_end) continue;
        const local_idx = g_row - shard.row_start;
        const byte_start = local_idx * shard.desc.row_bytes;
        const byte_end = byte_start + shard.desc.row_bytes;
        const aligned_start = (byte_start / ps) * ps;
        const aligned_end = @min(
            shard.local_byte_len,
            std.mem.alignForward(u64, byte_end, ps),
        );
        if (aligned_end <= aligned_start) continue;
        try raw.append(allocator, .{
            .table_idx = table_idx,
            .local_offset = aligned_start,
            .byte_len = @intCast(aligned_end - aligned_start),
        });
    }

    if (raw.items.len == 0) return try allocator.alloc(PageRun, 0);

    std.mem.sort(PageRun, raw.items, {}, pageRunLess);

    var merged = std.ArrayList(PageRun).empty;
    errdefer merged.deinit(allocator);

    var cur = raw.items[0];
    for (raw.items[1..]) |next| {
        const cur_end = cur.local_offset + cur.byte_len;
        if (next.table_idx == cur.table_idx and next.local_offset <= cur_end) {
            const next_end = next.local_offset + next.byte_len;
            if (next_end > cur_end) {
                cur.byte_len = @intCast(next_end - cur.local_offset);
            }
        } else {
            if (merged.items.len < max_runs) try merged.append(allocator, cur);
            cur = next;
        }
    }
    if (merged.items.len < max_runs) try merged.append(allocator, cur);

    return try merged.toOwnedSlice(allocator);
}

/// Coalesces contiguous `PageRun` spans across up to `clampLookaheadLayers(lookahead_layers)`
/// sparse Engram layers (LayerScope / PreScope, arXiv:2509.23638), returning both the merged
/// runs and the number of cross-entry spans collapsed.
pub fn planMultiLayerPageRunsWithStats(
    allocator: std.mem.Allocator,
    shards: []const ?RankShardDesc,
    reqs: []const LayerLookaheadReq,
    lookahead_layers: u8,
    page_size: usize,
    max_runs: usize,
) !struct { runs: []PageRun, coalesced_spans: u64 } {
    const ps: u64 = @intCast(@max(@as(usize, 512), page_size));
    const depth = clampLookaheadLayers(lookahead_layers);
    const take = @min(@as(usize, depth), reqs.len);
    if (take == 0 or max_runs == 0) {
        return .{ .runs = try allocator.alloc(PageRun, 0), .coalesced_spans = 0 };
    }

    var raw = std.ArrayList(PageRun).empty;
    defer raw.deinit(allocator);

    for (reqs[0..take]) |req| {
        if (req.table_idx >= shards.len) continue;
        const shard = shards[req.table_idx] orelse continue;
        if (shard.row_count == 0 or shard.desc.row_bytes == 0) continue;
        const row_end = shard.row_start + shard.row_count;
        for (req.global_rows) |g_row| {
            if (g_row < shard.row_start or g_row >= row_end) continue;
            const local_idx = g_row - shard.row_start;
            const byte_start = local_idx * shard.desc.row_bytes;
            const byte_end = byte_start + shard.desc.row_bytes;
            const aligned_start = (byte_start / ps) * ps;
            const aligned_end = @min(
                shard.local_byte_len,
                std.mem.alignForward(u64, byte_end, ps),
            );
            if (aligned_end <= aligned_start) continue;
            try raw.append(allocator, .{
                .table_idx = req.table_idx,
                .local_offset = aligned_start,
                .byte_len = @intCast(aligned_end - aligned_start),
            });
        }
    }

    if (raw.items.len == 0) {
        return .{ .runs = try allocator.alloc(PageRun, 0), .coalesced_spans = 0 };
    }

    std.mem.sort(PageRun, raw.items, {}, pageRunLess);

    var merged = std.ArrayList(PageRun).empty;
    errdefer merged.deinit(allocator);
    var coalesced: u64 = 0;

    var cur = raw.items[0];
    for (raw.items[1..]) |next| {
        const cur_end = cur.local_offset + cur.byte_len;
        if (next.table_idx == cur.table_idx and next.local_offset <= cur_end) {
            const next_end = next.local_offset + next.byte_len;
            if (next_end > cur_end) {
                cur.byte_len = @intCast(next_end - cur.local_offset);
            }
            coalesced += 1;
        } else {
            if (merged.items.len < max_runs) try merged.append(allocator, cur);
            cur = next;
        }
    }
    if (merged.items.len < max_runs) try merged.append(allocator, cur);

    return .{
        .runs = try merged.toOwnedSlice(allocator),
        .coalesced_spans = coalesced,
    };
}

pub fn planMultiLayerPageRuns(
    allocator: std.mem.Allocator,
    shards: []const ?RankShardDesc,
    reqs: []const LayerLookaheadReq,
    lookahead_layers: u8,
    page_size: usize,
    max_runs: usize,
) ![]PageRun {
    const res = try planMultiLayerPageRunsWithStats(allocator, shards, reqs, lookahead_layers, page_size, max_runs);
    return res.runs;
}

fn preadAllCompat(fd: std.posix.fd_t, dst: []u8, file_off: u64) usize {
    var done: usize = 0;
    while (done < dst.len) {
        if (comptime builtin.os.tag == .linux) {
            const rc = linux.pread(fd, dst[done..].ptr, dst.len - done, @intCast(file_off + done));
            const err = linux.errno(rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS or rc == 0) break;
            done += rc;
        } else {
            const rc = std.posix.system.pread(fd, dst[done..].ptr, dst.len - done, @intCast(file_off + done));
            if (rc <= 0) break;
            done += @intCast(rc);
        }
    }
    return done;
}

fn checkPagesResidentLinux(ptr: [*]const u8, len: usize, page_size: usize) bool {
    if (comptime builtin.os.tag != .linux) return false;
    const n_pages = (len + page_size - 1) / page_size;
    if (n_pages == 0 or n_pages > 256) return false;
    var vec: [256]u8 = undefined;
    const rc = linux.syscall3(
        .mincore,
        @intFromPtr(ptr),
        len,
        @intFromPtr(&vec[0]),
    );
    if (linux.errno(rc) != .SUCCESS) return false;
    for (vec[0..n_pages]) |b| {
        if ((b & 1) == 0) return false;
    }
    return true;
}

const F_RDADVISE: c_int = 44;

const Radvisory = extern struct {
    ra_offset: i64,
    ra_count: c_int,
};

fn madviseWillNeedCompat(ptr: [*]u8, len: usize) void {
    if (comptime builtin.os.tag == .linux) {
        _ = linux.madvise(ptr, len, linux.MADV.WILLNEED);
    } else if (comptime builtin.os.tag == .macos) {
        const MADV_WILLNEED: c_int = 3;
        const page = @max(std.heap.page_size_min, std.heap.pageSize());
        const addr = @intFromPtr(ptr);
        const aligned_addr = addr & ~(@as(usize, page) - 1);
        const aligned_len = (addr + len) - aligned_addr;
        const aligned_ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(aligned_addr);
        _ = std.c.madvise(@ptrCast(aligned_ptr), aligned_len, MADV_WILLNEED);
    }
}

fn adviseFdReadMacos(fd: std.posix.fd_t, file_off: u64, byte_len: usize) void {
    if (comptime builtin.os.tag != .macos) return;
    if (byte_len == 0) return;
    var radv = Radvisory{
        .ra_offset = @intCast(file_off),
        .ra_count = @intCast(@min(byte_len, @as(usize, std.math.maxInt(c_int)))),
    };
    _ = std.c.fcntl(fd, F_RDADVISE, &radv);
}

/// Persistent non-blocking background NVMe Engram prefetch worker.
pub const EngramPrefetchWorker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    cfg: EngramPrefetchConfig,
    shards: [MAX_TABLES]?RankShardDesc = @splat(null),
    num_tables: u16 = 0,

    // Worker coordination
    sync: Lock = .{},
    stop_flag: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    inflight: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    pending_runs: std.ArrayList(PageRun) = .empty,
    thread: ?std.Thread = null,
    scratch: []u8 = &.{},

    // Metrics
    stats: PrefetchStats = .{},

    pub fn init(allocator: std.mem.Allocator, io: std.Io, cfg: EngramPrefetchConfig) !*EngramPrefetchWorker {
        const self = try allocator.create(EngramPrefetchWorker);
        errdefer allocator.destroy(self);
        const scratch_len = @max(DEFAULT_PAGE_SIZE * 16, cfg.page_size * 16);
        const scratch = try allocator.alloc(u8, scratch_len);
        errdefer allocator.free(scratch);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .cfg = cfg,
            .scratch = scratch,
            .stats = .{ .numa_node_hint = cfg.preferred_numa_node },
        };
        return self;
    }

    pub fn preferredNumaNode(self: *const EngramPrefetchWorker) ?u16 {
        return self.cfg.preferred_numa_node;
    }

    pub fn activeIoUringStrategy(self: *const EngramPrefetchWorker, has_mmap: bool) IoUringStrategy {
        const pressure = self.cfg.host_memory_pressure_override_pct orelse
            readHostMemoryPressurePct() orelse 0;
        return selectIoUringStrategy(pressure, self.cfg.memory_pressure_madvise_pct, has_mmap);
    }

    pub fn start(self: *EngramPrefetchWorker) !void {
        if (!self.cfg.enabled) return;
        if (self.thread != null) return;
        self.stop_flag.store(0, .release);
        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
    }

    pub fn deinit(self: *EngramPrefetchWorker) void {
        self.stop();
        self.pending_runs.deinit(self.allocator);
        if (self.scratch.len > 0) self.allocator.free(self.scratch);
        self.allocator.destroy(self);
    }

    pub fn stop(self: *EngramPrefetchWorker) void {
        if (self.thread) |th| {
            self.sync.lock(self.io);
            self.stop_flag.store(1, .release);
            self.sync.broadcast(self.io);
            self.sync.unlock(self.io);
            th.join();
            self.thread = null;
        }
    }

    pub fn registerTable(self: *EngramPrefetchWorker, desc: EngramTableDesc) !u16 {
        if (self.num_tables >= MAX_TABLES) return error.TooManyEngramTables;
        const r = computeRankRange(desc.total_rows, self.cfg.tp_rank, self.cfg.tp_world);
        const idx = self.num_tables;
        self.shards[idx] = .{
            .desc = desc,
            .row_start = r.start,
            .row_count = r.count,
            .local_file_offset = desc.base_file_offset + r.start * desc.row_bytes,
            .local_byte_len = r.count * desc.row_bytes,
        };
        self.num_tables += 1;
        return idx;
    }

    /// Submit a non-blocking prefetch request for `global_rows` in table `table_idx`.
    /// Returns `true` if queued to background worker, `false` if disabled, empty,
    /// or worker still busy with the previous batch (never stalls decode).
    pub fn submitAsync(
        self: *EngramPrefetchWorker,
        table_idx: u16,
        global_rows: []const u64,
    ) !bool {
        if (!self.cfg.enabled) return false;
        if (table_idx >= self.num_tables) return error.InvalidTableIndex;
        const shard = &(self.shards[table_idx] orelse return error.InvalidTableIndex);

        // Non-blocking: if worker has an active or queued batch, do not block decode.
        if (self.inflight.load(.acquire) != 0) {
            self.sync.lock(self.io);
            self.stats.batches_dropped_busy += 1;
            self.sync.unlock(self.io);
            return false;
        }

        const runs = try planPageRuns(
            self.allocator,
            table_idx,
            shard,
            global_rows,
            self.cfg.page_size,
            self.cfg.max_runs_per_batch,
        );
        defer self.allocator.free(runs);
        if (runs.len == 0) return false;

        self.sync.lock(self.io);
        defer self.sync.unlock(self.io);
        if (self.inflight.load(.acquire) != 0) {
            self.stats.batches_dropped_busy += 1;
            return false;
        }
        self.pending_runs.clearRetainingCapacity();
        try self.pending_runs.appendSlice(self.allocator, runs);
        self.stats.batches_submitted += 1;
        self.inflight.store(1, .release);
        self.sync.signal(self.io);
        return true;
    }

    /// Submit a non-blocking multi-layer lookahead prefetch across up to
    /// `clampLookaheadLayers(self.cfg.lookahead_layers)` sparse Engram layers,
    /// coalescing contiguous `PageRun` spans before enqueueing.
    pub fn submitLookaheadAsync(
        self: *EngramPrefetchWorker,
        reqs: []const LayerLookaheadReq,
    ) !bool {
        if (!self.cfg.enabled or reqs.len == 0) return false;
        if (self.inflight.load(.acquire) != 0) {
            self.sync.lock(self.io);
            self.stats.batches_dropped_busy += 1;
            self.sync.unlock(self.io);
            return false;
        }
        const planned = try planMultiLayerPageRunsWithStats(
            self.allocator,
            self.shards[0..self.num_tables],
            reqs,
            self.cfg.lookahead_layers,
            self.cfg.page_size,
            self.cfg.max_runs_per_batch,
        );
        defer self.allocator.free(planned.runs);
        if (planned.runs.len == 0) return false;

        self.sync.lock(self.io);
        defer self.sync.unlock(self.io);
        if (self.inflight.load(.acquire) != 0) {
            self.stats.batches_dropped_busy += 1;
            return false;
        }
        self.pending_runs.clearRetainingCapacity();
        try self.pending_runs.appendSlice(self.allocator, planned.runs);
        self.stats.batches_submitted += 1;
        self.stats.lookahead_coalesced_spans += planned.coalesced_spans;
        self.inflight.store(1, .release);
        self.sync.signal(self.io);
        return true;
    }

    pub fn isBusy(self: *const EngramPrefetchWorker) bool {
        return self.inflight.load(.acquire) != 0;
    }

    pub fn waitIdle(self: *EngramPrefetchWorker) void {
        self.sync.lock(self.io);
        defer self.sync.unlock(self.io);
        while (self.inflight.load(.acquire) != 0) {
            self.sync.wait(self.io);
        }
    }

    pub fn snapshotStats(self: *EngramPrefetchWorker) PrefetchStats {
        self.sync.lock(self.io);
        defer self.sync.unlock(self.io);
        return self.stats;
    }

    fn executeBatch(self: *EngramPrefetchWorker, runs: []const PageRun) void {
        var used_uring = false;
        var batch_bytes: u64 = 0;
        var advised_bytes: u64 = 0;
        var skipped_pages: u64 = 0;
        var pread_count: u64 = 0;
        var executed_runs: u64 = 0;
        var uring_read_ops: u64 = 0;
        var uring_madvise_ops: u64 = 0;

        if (comptime builtin.os.tag == .linux) {
            if (self.cfg.use_io_uring and runs.len > 0) {
                if (self.tryIoUringBatchLinux(runs, &batch_bytes, &advised_bytes, &skipped_pages, &executed_runs, &uring_read_ops, &uring_madvise_ops)) {
                    used_uring = true;
                }
            }
        }

        if (!used_uring) {
            if (comptime builtin.os.tag == .macos) {
                for (runs) |run| {
                    const shard = &(self.shards[run.table_idx] orelse continue);
                    if (shard.desc.mapped_ptr == null) {
                        adviseFdReadMacos(shard.desc.fd, shard.local_file_offset + run.local_offset, run.byte_len);
                    }
                }
            }
            for (runs) |run| {
                const shard = &(self.shards[run.table_idx] orelse continue);
                if (shard.desc.mapped_ptr) |base| {
                    const ptr = base + run.local_offset;
                    if (checkPagesResidentLinux(ptr, run.byte_len, self.cfg.page_size)) {
                        skipped_pages += (run.byte_len + self.cfg.page_size - 1) / self.cfg.page_size;
                        continue;
                    }
                    madviseWillNeedCompat(ptr, run.byte_len);
                    batch_bytes += run.byte_len;
                    executed_runs += 1;
                } else {
                    const file_off = shard.local_file_offset + run.local_offset;
                    if (shard.desc.staging_buf) |sb| {
                        if (run.local_offset + run.byte_len <= sb.len) {
                            const dst = sb[run.local_offset .. run.local_offset + run.byte_len];
                            const got = preadAllCompat(shard.desc.fd, dst, file_off);
                            batch_bytes += got;
                            pread_count += 1;
                            executed_runs += 1;
                            continue;
                        }
                    }
                    var off: usize = 0;
                    while (off < run.byte_len) {
                        const chunk_len = @min(self.scratch.len, run.byte_len - off);
                        const dst = self.scratch[0..chunk_len];
                        const got = preadAllCompat(shard.desc.fd, dst, file_off + off);
                        batch_bytes += got;
                        pread_count += 1;
                        if (got < chunk_len) break;
                        off += got;
                    }
                    executed_runs += 1;
                }
            }
        }

        self.sync.lock(self.io);
        self.stats.batches_completed += 1;
        self.stats.runs_executed += executed_runs;
        self.stats.bytes_prefetched += batch_bytes;
        self.stats.bytes_advised += advised_bytes;
        self.stats.pages_skipped_resident += skipped_pages;
        self.stats.pread_ops += pread_count;
        self.stats.io_uring_read_ops += uring_read_ops;
        self.stats.io_uring_madvise_ops += uring_madvise_ops;
        if (used_uring) self.stats.io_uring_batches += 1;
        self.sync.unlock(self.io);
    }

    fn flushIoUringSqesLinux(
        ring: *linux.IoUring,
        inflight_sqes: *u32,
        local_bytes: *u64,
    ) bool {
        if (comptime builtin.os.tag != .linux) return false;
        if (inflight_sqes.* == 0) return true;
        const target = inflight_sqes.*;
        _ = ring.submit_and_wait(target) catch return false;
        var cqes: [64]linux.io_uring_cqe = undefined;
        var reaped: u32 = 0;
        while (reaped < target) {
            const want = @min(@as(usize, 64), target - reaped);
            const got = ring.copy_cqes(cqes[0..want], 1) catch return false;
            for (cqes[0..got]) |cqe| {
                if (cqe.res < 0) return false;
                local_bytes.* += @intCast(cqe.res);
            }
            reaped += got;
        }
        inflight_sqes.* = 0;
        return true;
    }

    fn tryIoUringBatchLinux(
        self: *EngramPrefetchWorker,
        runs: []const PageRun,
        batch_bytes: *u64,
        advised_bytes: *u64,
        skipped_pages: *u64,
        executed_runs: *u64,
        read_ops: *u64,
        madvise_ops: *u64,
    ) bool {
        if (comptime builtin.os.tag != .linux) return false;
        if (self.scratch.len == 0) return false;
        for (runs) |run| {
            const shard = &(self.shards[run.table_idx] orelse continue);
            if (shard.desc.mapped_ptr == null) {
                const sb = shard.desc.staging_buf orelse return false;
                if (run.local_offset + run.byte_len > sb.len) return false;
            }
        }
        const qd: u16 = 64;
        var ring = linux.IoUring.init(qd, 0) catch return false;
        defer ring.deinit();

        var local_bytes: u64 = 0;
        var local_advised: u64 = 0;
        var local_skipped: u64 = 0;
        var local_executed: u64 = 0;
        var local_reads: u64 = 0;
        var local_madvises: u64 = 0;
        var inflight_sqes: u32 = 0;
        var scratch_cursor: usize = 0;

        for (runs, 0..) |run, run_idx| {
            const shard = &(self.shards[run.table_idx] orelse continue);
            if (run.byte_len == 0) continue;
            if (shard.desc.mapped_ptr) |base| {
                const ptr = base + run.local_offset;
                if (checkPagesResidentLinux(ptr, run.byte_len, self.cfg.page_size)) {
                    local_skipped += (run.byte_len + self.cfg.page_size - 1) / self.cfg.page_size;
                    continue;
                }
                const page_align = @max(self.cfg.page_size, DEFAULT_PAGE_SIZE);
                const ptr_page_aligned = (@intFromPtr(ptr) & (page_align - 1)) == 0;
                if (ptr_page_aligned and self.activeIoUringStrategy(true) == .madvise) {
                    const max_madvise_chunk: usize = std.math.maxInt(u32) & ~(page_align - 1);
                    var moff: usize = 0;
                    while (moff < run.byte_len) {
                        if (inflight_sqes >= qd) {
                            if (!flushIoUringSqesLinux(&ring, &inflight_sqes, &local_bytes)) return false;
                        }
                        const chunk_len = @min(run.byte_len - moff, max_madvise_chunk);
                        const sqe = ring.get_sqe() catch return false;
                        sqe.prep_rw(.MADVISE, -1, @intFromPtr(ptr + moff), @intCast(chunk_len), 0);
                        sqe.rw_flags = linux.MADV.WILLNEED;
                        sqe.user_data = @intCast(run_idx);
                        inflight_sqes += 1;
                        local_advised += chunk_len;
                        local_madvises += 1;
                        moff += chunk_len;
                    }
                    local_executed += 1;
                    continue;
                }
                var off: usize = 0;
                while (off < run.byte_len) {
                    if (inflight_sqes >= qd or scratch_cursor >= self.scratch.len) {
                        if (!flushIoUringSqesLinux(&ring, &inflight_sqes, &local_bytes)) return false;
                        scratch_cursor = 0;
                    }
                    const avail = self.scratch.len - scratch_cursor;
                    const chunk_len = @min(avail, run.byte_len - off);
                    const dst = self.scratch[scratch_cursor .. scratch_cursor + chunk_len];
                    _ = ring.read(
                        @intCast(run_idx),
                        shard.desc.fd,
                        .{ .buffer = dst },
                        shard.local_file_offset + run.local_offset + off,
                    ) catch return false;
                    scratch_cursor += chunk_len;
                    inflight_sqes += 1;
                    local_reads += 1;
                    off += chunk_len;
                }
                local_executed += 1;
            } else if (shard.desc.staging_buf) |sb| {
                if (inflight_sqes >= qd) {
                    if (!flushIoUringSqesLinux(&ring, &inflight_sqes, &local_bytes)) return false;
                    scratch_cursor = 0;
                }
                const dst = sb[run.local_offset .. run.local_offset + run.byte_len];
                _ = ring.read(
                    @intCast(run_idx),
                    shard.desc.fd,
                    .{ .buffer = dst },
                    shard.local_file_offset + run.local_offset,
                ) catch return false;
                inflight_sqes += 1;
                local_reads += 1;
                local_executed += 1;
            }
        }
        if (!flushIoUringSqesLinux(&ring, &inflight_sqes, &local_bytes)) return false;
        batch_bytes.* += local_bytes;
        advised_bytes.* += local_advised;
        skipped_pages.* += local_skipped;
        executed_runs.* += local_executed;
        read_ops.* += local_reads;
        madvise_ops.* += local_madvises;
        return true;
    }

    fn workerMain(self: *EngramPrefetchWorker) void {
        var local_runs = std.ArrayList(PageRun).empty;
        defer local_runs.deinit(self.allocator);

        while (true) {
            self.sync.lock(self.io);
            while (self.pending_runs.items.len == 0 and self.stop_flag.load(.acquire) == 0) {
                if (self.inflight.load(.acquire) != 0) {
                    self.inflight.store(0, .release);
                    self.sync.broadcast(self.io);
                }
                self.sync.wait(self.io);
            }
            if (self.stop_flag.load(.acquire) != 0) {
                self.inflight.store(0, .release);
                self.sync.broadcast(self.io);
                self.sync.unlock(self.io);
                break;
            }
            local_runs.clearRetainingCapacity();
            std.mem.swap(std.ArrayList(PageRun), &local_runs, &self.pending_runs);
            self.sync.unlock(self.io);

            if (local_runs.items.len > 0) {
                self.executeBatch(local_runs.items);
            }

            self.sync.lock(self.io);
            self.inflight.store(0, .release);
            self.sync.broadcast(self.io);
            self.sync.unlock(self.io);
        }
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "planPageRuns filters to rank shard, sorts, deduplicates, and coalesces adjacent pages" {
    const desc: EngramTableDesc = .{
        .fd = 0,
        .total_rows = 100,
        .row_bytes = 2048,
    };
    // Rank 1 of 4 owns rows [25..50) -> 25 rows * 2048B = 51200B -> file offset 51200.
    const rr = computeRankRange(desc.total_rows, 1, 4);
    try std.testing.expectEqual(@as(u64, 25), rr.start);
    try std.testing.expectEqual(@as(u64, 25), rr.count);

    const shard: RankShardDesc = .{
        .desc = desc,
        .row_start = rr.start,
        .row_count = rr.count,
        .local_file_offset = rr.start * desc.row_bytes,
        .local_byte_len = rr.count * desc.row_bytes,
    };

    // Row 5 -> rank 0 (ignored); Row 75 -> rank 3 (ignored);
    // Rows 29, 25, 29, 26 -> local byte offsets [8192..10240), [0..2048), [2048..4096)
    // With page_size=4096: [0..4096) and [8192..12288)
    const rows = [_]u64{ 5, 29, 75, 25, 29, 26 };
    const runs = try planPageRuns(std.testing.allocator, 0, &shard, &rows, 4096, 64);
    defer std.testing.allocator.free(runs);

    try std.testing.expectEqual(@as(usize, 2), runs.len);
    try std.testing.expectEqual(@as(u64, 0), runs[0].local_offset);
    try std.testing.expectEqual(@as(usize, 4096), runs[0].byte_len);
    try std.testing.expectEqual(@as(u64, 8192), runs[1].local_offset);
    try std.testing.expectEqual(@as(usize, 4096), runs[1].byte_len);
}

test "EngramPrefetchWorker asynchronously prefetches rank-sharded NVMe file rows without blocking" {
    var tmp_buf: [65536]u8 = undefined;
    for (&tmp_buf, 0..) |*b, i| {
        b.* = @truncate((i * 131 + 17) & 0xFF);
    }

    const tmp_path = "/tmp/hix2_engram_prefetch_test.bin";
    {
        var f = try std.Io.Dir.cwd().createFile(std.testing.io, tmp_path, .{ .truncate = true });
        defer f.close(std.testing.io);
        try f.writeStreamingAll(std.testing.io, &tmp_buf);
    }
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, tmp_path) catch {};

    var rf = try std.Io.Dir.cwd().openFile(std.testing.io, tmp_path, .{ .mode = .read_only });
    defer rf.close(std.testing.io);
    const rfd = rf.handle;

    // 32 rows x 2048 bytes = 65536 bytes; TP=2, Rank 1 owns rows [16..32) = bytes [32768..65536).
    var staging = try std.testing.allocator.alloc(u8, 32768);
    defer std.testing.allocator.free(staging);
    @memset(staging, 0);

    const w = try EngramPrefetchWorker.init(std.testing.allocator, std.testing.io, .{
        .enabled = true,
        .use_io_uring = true,
        .page_size = 4096,
        .tp_rank = 1,
        .tp_world = 2,
    });
    defer w.deinit();

    const tbl = try w.registerTable(.{
        .fd = rfd,
        .total_rows = 32,
        .row_bytes = 2048,
        .staging_buf = staging,
    });
    try w.start();

    // Row 2 belongs to Rank 0 (ignored); rows 16 and 20 belong to Rank 1.
    const lookup_rows = [_]u64{ 2, 16, 20 };
    const queued = try w.submitAsync(tbl, &lookup_rows);
    try std.testing.expect(queued);

    w.waitIdle();
    const st = w.snapshotStats();
    try std.testing.expectEqual(@as(u64, 1), st.batches_submitted);
    try std.testing.expectEqual(@as(u64, 1), st.batches_completed);
    try std.testing.expect(st.bytes_prefetched >= 8192);

    // Verify exact prefetched contents match file offsets for row 16 (local 0) and row 20 (local 8192).
    try std.testing.expectEqualSlices(u8, tmp_buf[16 * 2048 ..][0..2048], staging[0..2048]);
    try std.testing.expectEqualSlices(u8, tmp_buf[20 * 2048 ..][0..2048], staging[4 * 2048 ..][0..2048]);
    // Unrequested row in middle should remain untouched zero.
    try std.testing.expectEqual(@as(u8, 0), staging[2 * 2048]);
}

test "EngramPrefetchWorker falls back to pread scratch when mapped_ptr and staging_buf are null" {
    var tmp_buf: [65536]u8 = undefined;
    for (&tmp_buf, 0..) |*b, i| {
        b.* = @truncate((i * 73 + 5) & 0xFF);
    }

    const tmp_path = "/tmp/hix2_engram_prefetch_scratch_test.bin";
    {
        var f = try std.Io.Dir.cwd().createFile(std.testing.io, tmp_path, .{ .truncate = true });
        defer f.close(std.testing.io);
        try f.writeStreamingAll(std.testing.io, &tmp_buf);
    }
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, tmp_path) catch {};

    var rf = try std.Io.Dir.cwd().openFile(std.testing.io, tmp_path, .{ .mode = .read_only });
    defer rf.close(std.testing.io);

    const w = try EngramPrefetchWorker.init(std.testing.allocator, std.testing.io, .{
        .enabled = true,
        .use_io_uring = true,
        .page_size = 4096,
        .tp_rank = 0,
        .tp_world = 1,
    });
    defer w.deinit();

    const tbl = try w.registerTable(.{
        .fd = rf.handle,
        .total_rows = 32,
        .row_bytes = 2048,
        .mapped_ptr = null,
        .staging_buf = null,
    });
    try w.start();

    const lookup_rows = [_]u64{ 0, 12 };
    const queued = try w.submitAsync(tbl, &lookup_rows);
    try std.testing.expect(queued);

    w.waitIdle();
    const st = w.snapshotStats();
    try std.testing.expectEqual(@as(u64, 1), st.batches_submitted);
    try std.testing.expectEqual(@as(u64, 1), st.batches_completed);
    try std.testing.expect(st.runs_executed >= 2);
    try std.testing.expect(st.pread_ops >= 2);
    try std.testing.expect(st.bytes_prefetched >= 8192);
}

test "EngramPrefetchWorker prefetches full mapped and scratch runs larger than scratch buffer" {
    const table_bytes = 131072; // 128 KiB > 64 KiB default scratch.len
    const tmp_buf = try std.testing.allocator.alloc(u8, table_bytes);
    defer std.testing.allocator.free(tmp_buf);
    for (tmp_buf, 0..) |*b, i| {
        b.* = @truncate((i * 19 + 3) & 0xFF);
    }

    const tmp_path = "/tmp/hix2_engram_prefetch_large_test.bin";
    {
        var f = try std.Io.Dir.cwd().createFile(std.testing.io, tmp_path, .{ .truncate = true });
        defer f.close(std.testing.io);
        try f.writeStreamingAll(std.testing.io, tmp_buf);
    }
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, tmp_path) catch {};

    var rf = try std.Io.Dir.cwd().openFile(std.testing.io, tmp_path, .{ .mode = .read_only });
    defer rf.close(std.testing.io);

    // 64 rows x 2048 bytes = 128 KiB; requesting rows 0..63 coalesces into a single 128 KiB PageRun.
    var lookup_rows: [64]u64 = undefined;
    for (&lookup_rows, 0..) |*r, idx| r.* = @intCast(idx);

    // Case 1: mapped_ptr != null (unaligned base so mincore treats it as non-resident -> full 128 KiB prefetched).
    const dummy_map = try std.testing.allocator.alloc(u8, table_bytes + 64);
    defer std.testing.allocator.free(dummy_map);
    {
        const w = try EngramPrefetchWorker.init(std.testing.allocator, std.testing.io, .{
            .enabled = true,
            .use_io_uring = true,
            .page_size = 4096,
            .tp_rank = 0,
            .tp_world = 1,
        });
        defer w.deinit();

        const tbl = try w.registerTable(.{
            .fd = rf.handle,
            .total_rows = 64,
            .row_bytes = 2048,
            .mapped_ptr = dummy_map.ptr + 1,
            .staging_buf = null,
        });
        try w.start();
        try std.testing.expect(try w.submitAsync(tbl, &lookup_rows));
        w.waitIdle();
        const st = w.snapshotStats();
        try std.testing.expectEqual(@as(u64, 1), st.runs_executed);
        try std.testing.expectEqual(@as(u64, table_bytes), st.bytes_prefetched);
    }

    // Case 2: mapped_ptr == null, staging_buf == null -> pread scratch chunked across full 128 KiB.
    {
        const w = try EngramPrefetchWorker.init(std.testing.allocator, std.testing.io, .{
            .enabled = true,
            .use_io_uring = true,
            .page_size = 4096,
            .tp_rank = 0,
            .tp_world = 1,
        });
        defer w.deinit();

        const tbl = try w.registerTable(.{
            .fd = rf.handle,
            .total_rows = 64,
            .row_bytes = 2048,
            .mapped_ptr = null,
            .staging_buf = null,
        });
        try w.start();
        try std.testing.expect(try w.submitAsync(tbl, &lookup_rows));
        w.waitIdle();
        const st = w.snapshotStats();
        try std.testing.expectEqual(@as(u64, 1), st.runs_executed);
        try std.testing.expectEqual(@as(u64, table_bytes), st.bytes_prefetched);
        try std.testing.expect(st.pread_ops >= 2);
    }
}

test "EngramPrefetchWorker submitAsync unlocks sync on OutOfMemory" {
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const alloc = fa.allocator();
    const w = try EngramPrefetchWorker.init(alloc, std.testing.io, .{
        .enabled = true,
        .use_io_uring = false,
        .page_size = 4096,
        .tp_rank = 0,
        .tp_world = 1,
    });
    defer w.deinit();

    const tbl = try w.registerTable(.{
        .fd = 0,
        .total_rows = 64,
        .row_bytes = 2048,
    });
    try w.start();

    const rows = [_]u64{ 0, 8, 16 };
    // Arm failure on the appendSlice allocation inside submitAsync (after planPageRuns allocs).
    fa.fail_index = fa.alloc_index + 2;
    try std.testing.expectError(error.OutOfMemory, w.submitAsync(tbl, &rows));

    // Restore budget; worker, stats, and teardown must not deadlock on sync.
    fa.fail_index = std.math.maxInt(usize);
    const st = w.snapshotStats();
    try std.testing.expectEqual(@as(u64, 0), st.batches_submitted);
}
