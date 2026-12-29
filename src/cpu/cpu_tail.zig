const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi");
const isa = @import("isa.zig");
const pool_mod = @import("pool.zig");
const moe_expert = @import("moe_expert.zig");
const cold_expert_v7 = @import("cold_expert_v7.zig");
const hybrid_deque = @import("hybrid_deque.zig");
const codebooks = @import("kernels_isa.zig").codebooks;

pub const ThreadPool = pool_mod.ThreadPool;
pub const KernelVTable = isa.KernelVTable;
pub const Hi2V7ExpertJob = cold_expert_v7.Hi2V7ExpertJob;
pub const Fitq2ExpertJob = cold_expert_v7.Fitq2ExpertJob;
pub const HybridExpertDeque = hybrid_deque.DefaultHybridDeque;
pub const TpEarlyReducePlan = hybrid_deque.TpEarlyReducePlan;

pub const RING_SLOTS: usize = 4;
pub const DEFAULT_MAX_M: u32 = 16;
pub const HARD_MAX_M: u32 = 32;
pub const DEFAULT_WATCHDOG_MS: u32 = 2000;
pub const DEFAULT_MAX_TIMEOUTS: u32 = 3;
pub const MAX_WORKERS_CAP: usize = 64;

/// Configuration parsed from `HIX2_CPU_TAIL*` environment variables.
pub const Hix2CpuTailConfig = struct {
    enabled: bool = false,
    threads: u32 = 0, // 0 => auto core-budgeted selection
    max_m: u32 = DEFAULT_MAX_M,
    watchdog_ms: u32 = DEFAULT_WATCHDOG_MS,
    max_timeouts: u32 = DEFAULT_MAX_TIMEOUTS,
    isa_override: ?isa.CpuIsa = null,
    cpu0: ?u32 = null,
    reserved_cores: u32 = 2,
    test_stall_ms: u32 = 0,
    test_stall_layer: i32 = -1,

    /// Parses runtime config from `HIX2_CPU_TAIL*` process environment variables.
    pub fn fromEnv(ep_world: u32) Hix2CpuTailConfig {
        var cfg = Hix2CpuTailConfig{
            .reserved_cores = @max(@as(u32, 2), ep_world + 1),
        };
        if (std.c.getenv("HIX2_CPU_TAIL")) |v| {
            const s = std.mem.span(v);
            cfg.enabled = std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
        }
        if (parseEnvU32("HIX2_CPU_TAIL_THREADS")) |t| cfg.threads = t;
        if (parseEnvU32("HIX2_CPU_TAIL_MAX_M")) |m| {
            cfg.max_m = std.math.clamp(m, 1, HARD_MAX_M);
        }
        if (parseEnvU32("HIX2_CPU_TAIL_WATCHDOG_MS")) |w| cfg.watchdog_ms = w;
        if (parseEnvU32("HIX2_CPU_TAIL_MAX_TIMEOUTS")) |mt| cfg.max_timeouts = @max(@as(u32, 1), mt);
        if (parseEnvU32("HIX2_CPU_TAIL_CPU0")) |c0| cfg.cpu0 = c0;
        if (parseEnvU32("HIX2_CPU_TAIL_TEST_STALL_MS")) |sm| cfg.test_stall_ms = sm;
        if (std.c.getenv("HIX2_CPU_TAIL_TEST_STALL_LAYER")) |v| {
            cfg.test_stall_layer = std.fmt.parseInt(i32, std.mem.span(v), 10) catch -1;
        }
        if (std.c.getenv("HIX2_CPU_TAIL_ISA")) |v| {
            const s = std.mem.span(v);
            if (std.ascii.eqlIgnoreCase(s, "avx512")) {
                cfg.isa_override = .avx512;
            } else if (std.ascii.eqlIgnoreCase(s, "avx2")) {
                cfg.isa_override = .avx2;
            } else if (std.ascii.eqlIgnoreCase(s, "scalar")) {
                cfg.isa_override = .scalar;
            }
        }
        return cfg;
    }

    fn parseEnvU32(name: [*:0]const u8) ?u32 {
        const ptr = std.c.getenv(name) orelse return null;
        return std.fmt.parseInt(u32, std.mem.span(ptr), 10) catch null;
    }
};

/// Result of computing a core-budgeted worker pinning plan that leaves cores uncontested
/// for engine AQL polling, HTTP server I/O, and PLE prefetch threads.
pub const CoreBudgetPlan = struct {
    worker_count: usize,
    cpu_ids: [MAX_WORKERS_CAP]u32,
    total_physical_cores: usize,
    reserved_cores: usize,

    pub fn slice(self: *const CoreBudgetPlan) []const u32 {
        return self.cpu_ids[0..self.worker_count];
    }
};

/// Computes pinned worker CPU IDs from an enumerated set of physical-core logical CPU IDs.
/// Reserves `[0 .. reserved_cores)` (unless overridden via `cpu0`) so AQL/HTTP/PLE threads are
/// never starved when the CPU tail pool runs hot.
pub fn planWorkerCoreBudget(
    physical_cpus: []const u32,
    requested_threads: u32,
    reserved_cores: u32,
    cpu0_override: ?u32,
) CoreBudgetPlan {
    var plan = CoreBudgetPlan{
        .worker_count = 0,
        .cpu_ids = @splat(0),
        .total_physical_cores = physical_cpus.len,
        .reserved_cores = reserved_cores,
    };
    if (physical_cpus.len == 0) {
        plan.worker_count = if (requested_threads > 0) @min(@as(usize, requested_threads), MAX_WORKERS_CAP) else 1;
        for (0..plan.worker_count) |i| plan.cpu_ids[i] = @intCast(i);
        return plan;
    }

    var start_idx: usize = 0;
    if (cpu0_override) |c0| {
        for (physical_cpus, 0..) |cid, idx| {
            if (cid >= c0) {
                start_idx = idx;
                break;
            }
        }
    } else if (physical_cpus.len > reserved_cores) {
        start_idx = reserved_cores;
    } else if (physical_cpus.len > 1) {
        // Reserve at least core 0 for forward/AQL loop when physical core count is very small.
        start_idx = 1;
    }

    const avail = physical_cpus.len - start_idx;
    const auto_cap = @max(@as(usize, 1), @min(avail, @as(usize, 16)));
    const want = if (requested_threads > 0)
        @min(@as(usize, requested_threads), @min(avail, MAX_WORKERS_CAP))
    else
        auto_cap;

    plan.worker_count = @max(@as(usize, 1), want);
    for (0..plan.worker_count) |i| {
        plan.cpu_ids[i] = physical_cpus[(start_idx + i) % physical_cpus.len];
    }
    return plan;
}

/// Discovers one logical CPU ID per unique physical `(package_id, core_id)` from Linux sysfs,
/// falling back to `0..cpu_count` when topology sysfs is unavailable.
pub fn discoverPhysicalCoreCpus(allocator: std.mem.Allocator) ![]u32 {
    const cpu_count = std.Thread.getCpuCount() catch 4;
    if (builtin.os.tag != .linux) {
        const out = try allocator.alloc(u32, cpu_count);
        for (0..cpu_count) |i| out[i] = @intCast(i);
        return out;
    }

    const Pair = struct { pkg: i32, core: i32 };
    var seen: std.ArrayList(Pair) = .empty;
    defer seen.deinit(allocator);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);

    var path_buf: [128]u8 = undefined;
    var val_buf: [32]u8 = undefined;
    for (0..cpu_count) |cpu| {
        const core_s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/sys/devices/system/cpu/cpu{d}/topology/core_id", .{cpu}) catch continue;
        path_buf[core_s.len] = 0;
        const core_id = readSysfsI32(@ptrCast(core_s.ptr), &val_buf) orelse {
            try out.append(allocator, @intCast(cpu));
            continue;
        };
        const pkg_s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/sys/devices/system/cpu/cpu{d}/topology/physical_package_id", .{cpu}) catch continue;
        path_buf[pkg_s.len] = 0;
        const pkg_id = readSysfsI32(@ptrCast(pkg_s.ptr), &val_buf) orelse 0;

        var dup = false;
        for (seen.items) |p| {
            if (p.pkg == pkg_id and p.core == core_id) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            try seen.append(allocator, .{ .pkg = pkg_id, .core = core_id });
            try out.append(allocator, @intCast(cpu));
        }
    }
    if (out.items.len == 0) {
        for (0..cpu_count) |i| try out.append(allocator, @intCast(i));
    }
    return out.toOwnedSlice(allocator);
}

fn readSysfsI32(path_z: [*:0]const u8, buf: []u8) ?i32 {
    if (builtin.os.tag != .linux) return null;
    const linux = std.os.linux;
    const fd_rc = linux.open(path_z, .{ .ACCMODE = .RDONLY }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc = linux.read(fd, buf.ptr, buf.len);
    if (linux.errno(n_rc) != .SUCCESS) return null;
    const n: usize = @intCast(n_rc);
    const trimmed = std.mem.trim(u8, buf[0..n], " \t\r\n");
    return std.fmt.parseInt(i32, trimmed, 10) catch null;
}

/// Pins calling thread to a specific Linux logical CPU core (`sched_setaffinity`).
pub fn pinCurrentThreadToCpu(cpu_id: u32) void {
    if (builtin.os.tag != .linux) return;
    if (cpu_id >= 1024) return;
    var set: std.os.linux.cpu_set_t = @splat(0);
    const word_idx: usize = cpu_id / @bitSizeOf(usize);
    const bit_idx: std.math.Log2Int(usize) = @intCast(cpu_id % @bitSizeOf(usize));
    set[word_idx] |= @as(usize, 1) << bit_idx;
    _ = std.os.linux.sched_setaffinity(0, &set) catch {};
}

/// Partition output mapping active routed MoE pairs `(0 .. total_pairs - 1)` between GPU VRAM and host CPU tail.
pub const PartitionItem = struct {
    orig_pid: u32,
    eid: u32,
    token_idx: u32,
};

pub const PartitionResult = struct {
    total_pairs: usize,
    vram_pairs: usize,
    cold_pairs: usize,
    need_paging_fallback: bool,
};

/// Splits `host_rids[0..pairs]` into GPU-executable slots (`gpu_rids_out`) and host-RAM cold slots (`cold_out`).
/// Host-resident cold pairs rewrite `gpu_rids_out[p] = HIX2_MOE_SKIP_EID` (`0xFFFFFFFFu`) and `cold_rids_out[p] = c`,
/// while GPU-resident pairs keep `gpu_rids_out[p] = host_rids[p]` and `cold_rids_out[p] = HIX2_MOE_SKIP_EID`.
pub fn partitionMoEPairs(
    host_rids: []const u32,
    top_k: u32,
    expert_mod: u32,
    ep_world: u32,
    ep_rank: u32,
    ctx: anytype,
    comptime isVramResidentFn: fn (@TypeOf(ctx), u32) bool,
    comptime isHostRamResidentFn: fn (@TypeOf(ctx), u32) bool,
    gpu_rids_out: []u32,
    cold_rids_out: []u32,
    cold_out: []PartitionItem,
) PartitionResult {
    const pairs = host_rids.len;
    std.debug.assert(gpu_rids_out.len >= pairs and cold_rids_out.len >= pairs and cold_out.len >= pairs);

    var res = PartitionResult{
        .total_pairs = pairs,
        .vram_pairs = 0,
        .cold_pairs = 0,
        .need_paging_fallback = false,
    };

    for (host_rids, 0..) |raw_rid, p| {
        if (raw_rid == abi.HIX2_MOE_SKIP_EID) {
            gpu_rids_out[p] = abi.HIX2_MOE_SKIP_EID;
            cold_rids_out[p] = abi.HIX2_MOE_SKIP_EID;
            continue;
        }
        const geid = raw_rid % expert_mod;
        if (ep_world > 1 and (geid % ep_world) != ep_rank) {
            // Owned by a peer EP rank: keep GPU rid untouched (GPU skips peer ranks) and skip on CPU.
            gpu_rids_out[p] = raw_rid;
            cold_rids_out[p] = abi.HIX2_MOE_SKIP_EID;
            continue;
        }
        const eid = if (ep_world > 1) (geid / ep_world) else geid;
        if (isVramResidentFn(ctx, eid)) {
            gpu_rids_out[p] = raw_rid;
            cold_rids_out[p] = abi.HIX2_MOE_SKIP_EID;
            res.vram_pairs += 1;
        } else if (isHostRamResidentFn(ctx, eid)) {
            const c_idx: u32 = @intCast(res.cold_pairs);
            gpu_rids_out[p] = abi.HIX2_MOE_SKIP_EID;
            cold_rids_out[p] = c_idx;
            cold_out[res.cold_pairs] = .{
                .orig_pid = @intCast(p),
                .eid = eid,
                .token_idx = @intCast(p / top_k),
            };
            res.cold_pairs += 1;
        } else {
            // Unpaged/missing host slab: do not drop, mark for standard GPU paging fallback.
            gpu_rids_out[p] = raw_rid;
            cold_rids_out[p] = abi.HIX2_MOE_SKIP_EID;
            res.vram_pairs += 1;
            res.need_paging_fallback = true;
        }
    }
    return res;
}

/// View into one ring slot inside pinned coherent host/GPU memory (`Hix2CpuTailMailbox`).
pub const MailboxSlotView = struct {
    hdr: *abi.Hix2CpuTailSlotHdr,
    hdr_va: u64,
    x_f16: []u16,
    x_va: u64,
    out_f16: []u16,
    out_va: u64,
    cold_pids: []u32,
    cold_pids_va: u64,
    cold_rids: []u32,
    cold_rids_va: u64,
    descs_w13_bytes: []u8,
    descs_w13_va: u64,
    descs_w2_bytes: []u8,
    descs_w2_va: u64,
};

const SLOT_DESC_STRIDE: usize = @max(@sizeOf(abi.Hix2Hi2V5Desc), @sizeOf(abi.Hix2Hi2V6Desc));

fn alignUp64(v: usize) usize {
    return std.mem.alignForward(usize, v, 64);
}

/// 4-slot pinned coherent mailbox laid out inside a single `.host_pinned` GTT buffer so host CPU
/// workers and GPU AQL kernels share inputs, outputs, descriptors, and watchdog atomics directly.
pub const Hix2CpuTailMailbox = struct {
    backing: []u8,
    base_va: u64,
    max_m: usize,
    max_pairs: usize,
    hidden: usize,
    slots: [RING_SLOTS]MailboxSlotView,
    next_seq: u64 = 1,

    pub fn slotByteSize(max_m: usize, max_pairs: usize, hidden: usize) usize {
        var sz: usize = alignUp64(@sizeOf(abi.Hix2CpuTailSlotHdr));
        sz += alignUp64(max_m * hidden * @sizeOf(u16)); // x_f16
        sz += alignUp64(max_pairs * hidden * @sizeOf(u16)); // cold_out_f16
        sz += alignUp64(max_pairs * @sizeOf(u32)); // cold_pids
        sz += alignUp64(max_pairs * @sizeOf(u32)); // cold_rids
        sz += alignUp64(max_pairs * SLOT_DESC_STRIDE); // descs_w13
        sz += alignUp64(max_pairs * SLOT_DESC_STRIDE); // descs_w2
        return sz;
    }

    pub fn requiredBytes(max_m: usize, max_pairs: usize, hidden: usize) usize {
        return RING_SLOTS * slotByteSize(max_m, max_pairs, hidden);
    }

    pub fn initFromBuffer(backing: []u8, base_va: u64, max_m: usize, max_pairs: usize, hidden: usize) !Hix2CpuTailMailbox {
        const req = requiredBytes(max_m, max_pairs, hidden);
        if (backing.len < req) return error.MailboxBufferTooSmall;
        @memset(backing[0..req], 0);

        const s_bytes = slotByteSize(max_m, max_pairs, hidden);
        var slots: [RING_SLOTS]MailboxSlotView = undefined;
        for (0..RING_SLOTS) |i| {
            var cur: usize = i * s_bytes;
            const hdr_off = cur;
            cur += alignUp64(@sizeOf(abi.Hix2CpuTailSlotHdr));
            const x_off = cur;
            cur += alignUp64(max_m * hidden * @sizeOf(u16));
            const out_off = cur;
            cur += alignUp64(max_pairs * hidden * @sizeOf(u16));
            const pids_off = cur;
            cur += alignUp64(max_pairs * @sizeOf(u32));
            const rids_off = cur;
            cur += alignUp64(max_pairs * @sizeOf(u32));
            const w13_off = cur;
            cur += alignUp64(max_pairs * SLOT_DESC_STRIDE);
            const w2_off = cur;

            const hdr: *abi.Hix2CpuTailSlotHdr = @ptrCast(@alignCast(backing.ptr + hdr_off));
            hdr.x_va = base_va + x_off;
            hdr.out_va = base_va + out_off;
            hdr.cold_pids_va = base_va + pids_off;
            hdr.descs_w13_va = base_va + w13_off;
            hdr.descs_w2_va = base_va + w2_off;
            hdr.cold_rids_va = base_va + rids_off;
            hdr.status = abi.HIX2_CPU_TAIL_STATUS_IDLE;

            slots[i] = .{
                .hdr = hdr,
                .hdr_va = base_va + hdr_off,
                .x_f16 = @as([*]u16, @ptrCast(@alignCast(backing.ptr + x_off)))[0 .. max_m * hidden],
                .x_va = base_va + x_off,
                .out_f16 = @as([*]u16, @ptrCast(@alignCast(backing.ptr + out_off)))[0 .. max_pairs * hidden],
                .out_va = base_va + out_off,
                .cold_pids = @as([*]u32, @ptrCast(@alignCast(backing.ptr + pids_off)))[0..max_pairs],
                .cold_pids_va = base_va + pids_off,
                .cold_rids = @as([*]u32, @ptrCast(@alignCast(backing.ptr + rids_off)))[0..max_pairs],
                .cold_rids_va = base_va + rids_off,
                .descs_w13_bytes = backing[w13_off .. w13_off + max_pairs * SLOT_DESC_STRIDE],
                .descs_w13_va = base_va + w13_off,
                .descs_w2_bytes = backing[w2_off .. w2_off + max_pairs * SLOT_DESC_STRIDE],
                .descs_w2_va = base_va + w2_off,
            };
        }

        return .{
            .backing = backing,
            .base_va = base_va,
            .max_m = max_m,
            .max_pairs = max_pairs,
            .hidden = hidden,
            .slots = slots,
            .next_seq = 1,
        };
    }

    pub fn acquireNextSlot(self: *Hix2CpuTailMailbox) struct { seq: u64, slot: *MailboxSlotView } {
        const seq = self.next_seq;
        self.next_seq += 1;
        const slot = &self.slots[seq % RING_SLOTS];
        return .{ .seq = seq, .slot = slot };
    }

    pub fn sumTimeoutEvents(self: *const Hix2CpuTailMailbox) u64 {
        var total: u64 = 0;
        for (&self.slots) |*s| {
            total += @atomicLoad(u32, &s.hdr.timeout_events, .acquire);
        }
        return total;
    }
};

/// Tracks GPU watchdog timeouts across slots and automatically disables CPU tail for the rest of
/// the process run once consecutive/total timeouts exceed `max_timeouts`.
pub const Hix2CpuTailWatchdog = struct {
    max_timeouts: u32,
    seen_timeout_events: u64 = 0,
    last_rank_events: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    disabled_by_watchdog: bool = false,

    pub fn init(max_timeouts: u32) Hix2CpuTailWatchdog {
        return .{ .max_timeouts = @max(@as(u32, 1), max_timeouts) };
    }

    /// Samples cumulative timeout counter from `rank`'s mailbox slots and aggregates deltas
    /// across all TP ranks; returns true if this observation trips disablement.
    pub fn observeRankMailbox(self: *Hix2CpuTailWatchdog, rank: usize, mailbox: *const Hix2CpuTailMailbox) bool {
        const r = if (rank < abi.HIX2_TP_MAX_WORLD) rank else 0;
        const cur = mailbox.sumTimeoutEvents();
        if (cur > self.last_rank_events[r]) {
            const delta = cur - self.last_rank_events[r];
            self.last_rank_events[r] = cur;
            self.seen_timeout_events += delta;
            if (self.seen_timeout_events >= self.max_timeouts and !self.disabled_by_watchdog) {
                self.disabled_by_watchdog = true;
                return true;
            }
        }
        return false;
    }

    /// Samples cumulative timeout counter from mailbox slots; returns true if just tripped disablement.
    pub fn observeMailbox(self: *Hix2CpuTailWatchdog, mailbox: *const Hix2CpuTailMailbox) bool {
        return self.observeRankMailbox(0, mailbox);
    }

    pub fn isDisabled(self: *const Hix2CpuTailWatchdog) bool {
        return self.disabled_by_watchdog;
    }
};

pub const CpuTailJobKind = union(enum) {
    v5_kfirst: []const moe_expert.Hi2V5KFirstExpertJob,
    v6: []const moe_expert.Hi2V6ExpertJob,
    v7: []const cold_expert_v7.Hi2V7ExpertJob,
    fitq2: []const cold_expert_v7.Fitq2ExpertJob,
};

pub const CpuTailSubmission = struct {
    slot: *MailboxSlotView,
    seq: u64,
    layer_idx: u32,
    m_tokens: u32,
    cold_pairs: u32,
    hidden: usize,
    inter: usize,
    kind: CpuTailJobKind,
    /// Optional non-default *Apto* hybrid deque hook for cancellable tail racing.
    hybrid_deque: ?*hybrid_deque.DefaultHybridDeque = null,
    /// Optional slot index corresponding to `hybrid_deque` claims (one per pair).
    hybrid_slots: [256]usize = undefined,
    hybrid_slot_count: u16 = 0,
    // Fixed inline storage for up to 256 pairs so async coordinator never touches forward stack frames.
    v5_jobs_buf: [256]moe_expert.Hi2V5KFirstExpertJob = undefined,
    v6_jobs_buf: [256]moe_expert.Hi2V6ExpertJob = undefined,
    v7_jobs_buf: [256]cold_expert_v7.Hi2V7ExpertJob = undefined,
    fitq2_jobs_buf: [256]cold_expert_v7.Fitq2ExpertJob = undefined,
};

/// Persistent non-blocking async CPU tail execution pool backed by a core-pinned coordinator
/// thread + `ThreadPool` worker threads and pre-allocated `CpuTailWorkspace`.
pub const Hix2CpuTailPool = struct {
    allocator: std.mem.Allocator,
    config: Hix2CpuTailConfig,
    core_plan: CoreBudgetPlan,
    vtable: *const KernelVTable,
    active_isa: isa.CpuIsa,
    workers: *ThreadPool,
    workspace: moe_expert.CpuTailWorkspace,
    v7_workspace: cold_expert_v7.ColdExpertV7Workspace,
    coord_thread: ?std.Thread = null,
    io_inst: std.Io.Threaded,

    // Bounded queue (capacity HIX2_TP_MAX_WORLD) protected by mutex; host forward thread never blocks on waitIdle.
    stop_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    busy_flag: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    inflight_done_seq: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    queue: [abi.HIX2_TP_MAX_WORLD]CpuTailSubmission = undefined,
    active_sub: CpuTailSubmission = undefined,
    q_head: usize = 0,
    q_tail: usize = 0,
    q_count: usize = 0,
    executing: bool = false,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    idle_cond: std.Io.Condition = .init,

    // Telemetry counters
    jobs_completed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    jobs_failed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    total_cold_pairs: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    last_error: ?anyerror = null,

    pub fn init(
        allocator: std.mem.Allocator,
        config: Hix2CpuTailConfig,
        max_pairs: usize,
        hidden: usize,
        inter: usize,
    ) !*Hix2CpuTailPool {
        const phys = try discoverPhysicalCoreCpus(allocator);
        defer allocator.free(phys);
        const core_plan = planWorkerCoreBudget(phys, config.threads, config.reserved_cores, config.cpu0);
        const active_isa = try isa.resolveIsa(config.isa_override);
        const vtable = isa.vtableFor(active_isa);

        const workers = try ThreadPool.init(allocator, core_plan.worker_count);
        errdefer workers.deinit();

        // Pin only spawned worker threads to core budget on Linux; leave the caller thread unpinned
        // and reserve the last slot (`workers.workers.len`) for `coordinatorMain`.
        if (builtin.os.tag == .linux and workers.workers.len > 0) {
            const cpus = core_plan.slice();
            const PinCtx = struct { cpus: []const u32, n_spawned: usize };
            workers.parallelForStatic(workers.num_threads, PinCtx{
                .cpus = cpus,
                .n_spawned = workers.workers.len,
            }, struct {
                fn run(ctx: PinCtx, lo: usize, _: usize) void {
                    if (lo < ctx.n_spawned) {
                        pinCurrentThreadToCpu(ctx.cpus[lo % ctx.cpus.len]);
                    }
                }
            }.run);
        }

        const self = try allocator.create(Hix2CpuTailPool);
        errdefer allocator.destroy(self);
        var ws_v56 = try moe_expert.CpuTailWorkspace.init(allocator, config.max_m, max_pairs, hidden, inter);
        errdefer ws_v56.deinit();
        var ws_v7 = try cold_expert_v7.ColdExpertV7Workspace.init(allocator, config.max_m, max_pairs, hidden, inter);
        errdefer ws_v7.deinit();
        self.* = .{
            .allocator = allocator,
            .config = config,
            .core_plan = core_plan,
            .vtable = vtable,
            .active_isa = active_isa,
            .workers = workers,
            .workspace = ws_v56,
            .v7_workspace = ws_v7,
            .io_inst = std.Io.Threaded.init(allocator, .{ .environ = .empty }),
        };
        self.coord_thread = try std.Thread.spawn(.{}, coordinatorMain, .{self});
        return self;
    }

    pub fn deinit(self: *Hix2CpuTailPool) void {
        self.waitIdle();
        const io = self.io_inst.io();
        self.mu.lockUncancelable(io);
        self.stop_flag.store(true, .release);
        self.cond.signal(io);
        self.mu.unlock(io);
        if (self.coord_thread) |t| t.join();
        self.v7_workspace.deinit();
        self.workspace.deinit();
        self.workers.deinit();
        self.io_inst.deinit();
        self.allocator.destroy(self);
    }

    pub fn isBusy(self: *const Hix2CpuTailPool) bool {
        return self.busy_flag.load(.acquire) != 0;
    }

    pub fn jobsFailed(self: *const Hix2CpuTailPool) u64 {
        return self.jobs_failed.load(.acquire);
    }

    fn copySubJobsInline(dst: *CpuTailSubmission, src: *const CpuTailSubmission) void {
        switch (src.kind) {
            .v5_kfirst => |s| {
                @memcpy(dst.v5_jobs_buf[0..s.len], s);
                dst.kind = .{ .v5_kfirst = dst.v5_jobs_buf[0..s.len] };
            },
            .v6 => |s| {
                @memcpy(dst.v6_jobs_buf[0..s.len], s);
                dst.kind = .{ .v6 = dst.v6_jobs_buf[0..s.len] };
            },
            .v7 => |s| {
                @memcpy(dst.v7_jobs_buf[0..s.len], s);
                dst.kind = .{ .v7 = dst.v7_jobs_buf[0..s.len] };
            },
            .fitq2 => |s| {
                @memcpy(dst.fitq2_jobs_buf[0..s.len], s);
                dst.kind = .{ .fitq2 = dst.fitq2_jobs_buf[0..s.len] };
            },
        }
    }

    /// Non-blocking submission from GPU forward thread: enqueues `sub` if queue capacity allows,
    /// publishes `slot.hdr.seq` + `PENDING`, and wakes coordinator thread immediately.
    /// Returns `false` immediately without blocking if the queue is full.
    pub fn trySubmitAsync(self: *Hix2CpuTailPool, sub: CpuTailSubmission) bool {
        std.debug.assert(sub.cold_pairs > 0 and sub.cold_pairs <= 256);
        const io = self.io_inst.io();
        self.mu.lockUncancelable(io);
        if (self.q_count >= abi.HIX2_TP_MAX_WORLD) {
            self.mu.unlock(io);
            return false;
        }

        @atomicStore(u32, &sub.slot.hdr.cold_pairs, sub.cold_pairs, .monotonic);
        @atomicStore(u32, &sub.slot.hdr.hidden_size, @intCast(sub.hidden), .monotonic);
        @atomicStore(u32, &sub.slot.hdr.moe_inter_size, @intCast(sub.inter), .monotonic);
        @atomicStore(u32, &sub.slot.hdr.layer_idx, sub.layer_idx, .monotonic);
        @atomicStore(u32, &sub.slot.hdr.m_tokens, sub.m_tokens, .monotonic);
        @atomicStore(u32, &sub.slot.hdr.status, abi.HIX2_CPU_TAIL_STATUS_PENDING, .release);
        @atomicStore(u64, &sub.slot.hdr.seq, sub.seq, .release);

        const dst = &self.queue[self.q_tail];
        dst.* = sub;
        copySubJobsInline(dst, &sub);
        self.q_tail = (self.q_tail + 1) % abi.HIX2_TP_MAX_WORLD;
        self.q_count += 1;
        self.busy_flag.store(1, .release);
        self.cond.signal(io);
        self.mu.unlock(io);
        return true;
    }

    /// Blocks only if queued/executing CPU-tail jobs have not finished yet.
    pub fn waitIdle(self: *Hix2CpuTailPool) void {
        if (self.busy_flag.load(.acquire) == 0) return;
        const io = self.io_inst.io();
        self.mu.lockUncancelable(io);
        while (self.q_count > 0 or self.executing) {
            self.idle_cond.waitUncancelable(io, &self.mu);
        }
        self.mu.unlock(io);
    }

    fn coordinatorMain(self: *Hix2CpuTailPool) void {
        if (builtin.os.tag == .linux and self.core_plan.worker_count > 0) {
            const slot = self.workers.workers.len;
            const cpus = self.core_plan.slice();
            pinCurrentThreadToCpu(cpus[slot % cpus.len]);
        }
        const io = self.io_inst.io();
        while (true) {
            // Bounded spin with pause/yield for bursty layer-to-layer transitions before sleeping.
            var spin: u32 = 0;
            while (spin < 512) : (spin += 1) {
                if (self.busy_flag.load(.acquire) != 0) break;
                if (self.stop_flag.load(.acquire)) return;
                cpuRelax();
            }

            self.mu.lockUncancelable(io);
            while (self.q_count == 0 and !self.stop_flag.load(.acquire)) {
                self.cond.waitUncancelable(io, &self.mu);
            }
            if (self.q_count == 0 and self.stop_flag.load(.acquire)) {
                self.mu.unlock(io);
                return;
            }
            const src = &self.queue[self.q_head];
            self.active_sub = src.*;
            copySubJobsInline(&self.active_sub, src);
            self.q_head = (self.q_head + 1) % abi.HIX2_TP_MAX_WORLD;
            self.q_count -= 1;
            self.executing = true;
            self.busy_flag.store(1, .release);
            self.mu.unlock(io);

            self.executePendingJob();

            const io2 = self.io_inst.io();
            self.mu.lockUncancelable(io2);
            self.executing = false;
            if (self.q_count == 0) {
                self.busy_flag.store(0, .release);
                self.idle_cond.broadcast(io2);
            }
            const done_and_stopping = (self.q_count == 0) and self.stop_flag.load(.acquire);
            self.mu.unlock(io2);

            if (done_and_stopping) return;
        }
    }

    fn executePendingJob(self: *Hix2CpuTailPool) void {
        const sub = &self.active_sub;
        // Optional synthetic stall for watchdog timeout verification.
        if (self.config.test_stall_ms > 0) {
            const match_layer = (self.config.test_stall_layer < 0) or
                (@as(i32, @intCast(sub.layer_idx)) == self.config.test_stall_layer);
            if (match_layer) {
                std.Io.sleep(self.io_inst.io(), .fromMilliseconds(@intCast(self.config.test_stall_ms)), .awake) catch {};
            }
        }

        var exec_err: ?anyerror = null;
        switch (sub.kind) {
            .v5_kfirst => |jobs| moe_expert.computeColdExpertsHi2V5KFirstBatch(
                self.workers,
                self.vtable,
                &self.workspace,
                sub.slot.x_f16.ptr,
                sub.hidden,
                jobs,
                sub.slot.out_f16.ptr,
                sub.hidden,
                sub.hidden,
                sub.inter,
            ),
            .v6 => |jobs| moe_expert.computeColdExpertsHi2V6Batch(
                self.workers,
                self.vtable,
                &self.workspace,
                sub.slot.x_f16.ptr,
                sub.hidden,
                jobs,
                sub.slot.out_f16.ptr,
                sub.hidden,
                sub.hidden,
                sub.inter,
            ),
            .v7 => |jobs| cold_expert_v7.computeColdExpertsHi2V7Batch(
                self.workers,
                self.vtable,
                self.active_isa,
                &self.v7_workspace,
                sub.slot.x_f16.ptr,
                sub.hidden,
                jobs,
                sub.slot.out_f16.ptr,
                sub.hidden,
                sub.hidden,
                sub.inter,
            ) catch |e| {
                exec_err = e;
            },
            .fitq2 => |jobs| cold_expert_v7.computeColdExpertsFitq2Batch(
                self.workers,
                self.vtable,
                self.active_isa,
                &self.v7_workspace,
                sub.slot.x_f16.ptr,
                sub.hidden,
                jobs,
                sub.slot.out_f16.ptr,
                sub.hidden,
                sub.hidden,
                sub.inter,
            ),
        }

        if (exec_err) |e| {
            // Do not publish DONE on incomplete/failed output: cancel deque slots and signal TIMEOUT
            // so the GPU watchdog/fallback path safely recomputes instead of reading unwritten memory.
            if (sub.hybrid_deque) |dq| {
                const n_slots: usize = sub.hybrid_slot_count;
                for (0..n_slots) |i| {
                    _ = dq.cancel(sub.hybrid_slots[i]);
                }
            }
            const io = self.io_inst.io();
            self.mu.lockUncancelable(io);
            self.last_error = e;
            self.mu.unlock(io);
            @atomicStore(u32, &sub.slot.hdr.status, abi.HIX2_CPU_TAIL_STATUS_TIMEOUT, .release);
            _ = @atomicRmw(u32, &sub.slot.hdr.timeout_events, .Add, 1, .acq_rel);
            _ = self.jobs_failed.fetchAdd(1, .monotonic);
            return;
        }

        // Optional non-default HybridExpertDeque completion hook for cancellable tail racing.
        if (sub.hybrid_deque) |dq| {
            const n_slots: usize = sub.hybrid_slot_count;
            for (0..n_slots) |i| {
                const s_idx = sub.hybrid_slots[i];
                if (!dq.shouldCancel(s_idx, .cpu)) {
                    _ = dq.tryComplete(s_idx, .cpu);
                }
            }
        }

        // Only publish DONE if GPU watchdog has not already timed out this slot.
        const cur_status = @atomicLoad(u32, &sub.slot.hdr.status, .acquire);
        if (cur_status != abi.HIX2_CPU_TAIL_STATUS_TIMEOUT) {
            @atomicStore(u32, &sub.slot.hdr.status, abi.HIX2_CPU_TAIL_STATUS_DONE, .release);
            @atomicStore(u64, &sub.slot.hdr.done_seq, sub.seq, .release);
        }
        self.inflight_done_seq.store(sub.seq, .release);
        _ = self.jobs_completed.fetchAdd(1, .monotonic);
        _ = self.total_cold_pairs.fetchAdd(sub.cold_pairs, .monotonic);
    }

    inline fn cpuRelax() void {
        if (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .x86) {
            asm volatile ("pause");
        } else if (builtin.cpu.arch == .aarch64) {
            asm volatile ("yield");
        } else {
            std.atomic.spinLoopHint();
        }
    }
};

// ---------------------------------------------------------------------------
// Unit Tests: Core Budget, Partitioning, Mailbox Ring, Async Merge & Watchdog
// ---------------------------------------------------------------------------

test "planWorkerCoreBudget reserves AQL/HTTP/PLE cores and respects overrides" {
    const cpus = [_]u32{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22 };
    const auto_plan = planWorkerCoreBudget(&cpus, 0, 3, null);
    try std.testing.expectEqual(@as(usize, 9), auto_plan.worker_count);
    try std.testing.expectEqual(@as(u32, 6), auto_plan.slice()[0]);

    const cap_plan = planWorkerCoreBudget(&cpus, 4, 2, 8);
    try std.testing.expectEqual(@as(usize, 4), cap_plan.worker_count);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 8, 10, 12, 14 }, cap_plan.slice());

    const tiny = [_]u32{ 0, 1 };
    const tiny_plan = planWorkerCoreBudget(&tiny, 0, 4, null);
    try std.testing.expectEqual(@as(usize, 1), tiny_plan.worker_count);
    try std.testing.expectEqual(@as(u32, 1), tiny_plan.slice()[0]);
}

test "partitionMoEPairs handles VRAM, host cold, missing paging, and EP rank ownership" {
    const residency = [_]u8{
        2, // eid 0: VRAM
        1, // eid 1: host RAM cold
        1, // eid 2: host RAM cold
        0, // eid 3: missing -> fallback paging
        2, // eid 4: VRAM
    };
    const Lookup = struct {
        flags: []const u8,
        fn inVram(self: @This(), eid: u32) bool {
            return self.flags[eid] == 2;
        }
        fn inHost(self: @This(), eid: u32) bool {
            return self.flags[eid] == 1;
        }
    };
    const ctx = Lookup{ .flags = &residency };

    // EP world = 1, 2 tokens * top_k=2 => 4 pairs
    const host_rids = [_]u32{ 0, 1, 3, 2 };
    var gpu_rids: [4]u32 = undefined;
    var cold_rids: [4]u32 = undefined;
    var cold_items: [4]PartitionItem = undefined;

    const r1 = partitionMoEPairs(&host_rids, 2, 5, 1, 0, ctx, Lookup.inVram, Lookup.inHost, &gpu_rids, &cold_rids, &cold_items);
    try std.testing.expectEqual(@as(usize, 2), r1.vram_pairs);
    try std.testing.expectEqual(@as(usize, 2), r1.cold_pairs);
    try std.testing.expect(r1.need_paging_fallback);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, abi.HIX2_MOE_SKIP_EID, 3, abi.HIX2_MOE_SKIP_EID }, &gpu_rids);
    try std.testing.expectEqualSlices(u32, &[_]u32{ abi.HIX2_MOE_SKIP_EID, 0, abi.HIX2_MOE_SKIP_EID, 1 }, &cold_rids);
    try std.testing.expectEqual(@as(u32, 1), cold_items[0].orig_pid);
    try std.testing.expectEqual(@as(u32, 0), cold_items[0].token_idx);
    try std.testing.expectEqual(@as(u32, 3), cold_items[1].orig_pid);
    try std.testing.expectEqual(@as(u32, 1), cold_items[1].token_idx);

    // EP world = 2, ep_rank = 1: global eid 3 => local 1 (cold), global eid 2 => peer rank (skip on CPU, keep GPU)
    const ep_rids = [_]u32{ 2, 3 };
    const r2 = partitionMoEPairs(&ep_rids, 2, 10, 2, 1, ctx, Lookup.inVram, Lookup.inHost, &gpu_rids, &cold_rids, &cold_items);
    try std.testing.expectEqual(@as(usize, 0), r2.vram_pairs);
    try std.testing.expectEqual(@as(usize, 1), r2.cold_pairs);
    try std.testing.expectEqual(@as(u32, 2), gpu_rids[0]);
    try std.testing.expectEqual(abi.HIX2_MOE_SKIP_EID, gpu_rids[1]);
    try std.testing.expectEqual(@as(u32, 0), cold_rids[1]);
}

test "Hix2CpuTailMailbox + async pool concurrency, merge invariance, and watchdog auto-disable" {
    const allocator = std.testing.allocator;
    const hidden: usize = 128;
    const inter: usize = 128;
    const max_m: usize = 4;
    const max_pairs: usize = 8;

    const req = Hix2CpuTailMailbox.requiredBytes(max_m, max_pairs, hidden);
    const backing = try allocator.alignedAlloc(u8, .fromByteUnits(64), req);
    defer allocator.free(backing);
    var mbox = try Hix2CpuTailMailbox.initFromBuffer(backing, @intFromPtr(backing.ptr), max_m, max_pairs, hidden);

    // Plain8 HI2v6 identity-like small weights
    const n_rt_w13 = (2 * inter) / 16;
    const n_kt = hidden / 16;
    const w13_soa = try allocator.alloc(u32, n_rt_w13 * 64 * n_kt);
    defer allocator.free(w13_soa);
    @memset(w13_soa, 0x01010101);
    const w13_rs = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(w13_rs);
    @memset(w13_rs, 0.01);

    const w2_soa = try allocator.alloc(u32, (hidden / 16) * 64 * (inter / 16));
    defer allocator.free(w2_soa);
    @memset(w2_soa, 0x01010101);
    const w2_rs = try allocator.alloc(f32, hidden);
    defer allocator.free(w2_rs);
    @memset(w2_rs, 0.02);

    var cfg = Hix2CpuTailConfig{
        .enabled = true,
        .threads = 2,
        .max_m = max_m,
        .watchdog_ms = 2000,
        .max_timeouts = 2,
        .test_stall_ms = 0,
    };
    const pool = try Hix2CpuTailPool.init(allocator, cfg, max_pairs, hidden, inter);
    defer pool.deinit();

    const acq = mbox.acquireNextSlot();
    for (0..hidden) |i| acq.slot.x_f16[i] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25)));
    acq.slot.cold_pids[0] = 2;

    const job = moe_expert.Hi2V6ExpertJob{
        .w13_codes = w13_soa.ptr,
        .w13_tile_off = null,
        .w13_tile_cid = null,
        .w13_row_scale = w13_rs.ptr,
        .w13_blk_scale = null,
        .w13_cb3_a_words = .{ 0, 0 },
        .w13_cb3_b_words = .{ 0, 0 },
        .w13_uniform_cid = codebooks.PLAIN8_CODE_ID,
        .w13_n_words = 64,
        .w13_rot_in = 128,
        .w13_rot_out = 1,
        .w13_flags = 1 | 8,
        .w13_col_off = 0,
        .w13_row_off = 0,
        .w13_col_seed = moe_expert.SEED_COL,
        .w13_row_seed = moe_expert.SEED_ROW,
        .w13_blk_k = 0,
        .w2_codes = w2_soa.ptr,
        .w2_tile_off = null,
        .w2_tile_cid = null,
        .w2_row_scale = w2_rs.ptr,
        .w2_blk_scale = null,
        .w2_cb3_a_words = .{ 0, 0 },
        .w2_cb3_b_words = .{ 0, 0 },
        .w2_uniform_cid = codebooks.PLAIN8_CODE_ID,
        .w2_n_words = 64,
        .w2_rot_in = 128,
        .w2_rot_out = 1,
        .w2_flags = 1 | 8,
        .w2_col_off = 0,
        .w2_row_off = 0,
        .w2_col_seed = moe_expert.SEED_COL,
        .w2_row_seed = moe_expert.SEED_ROW,
        .w2_blk_k = 0,
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    };
    const jobs = [_]moe_expert.Hi2V6ExpertJob{job};
    try std.testing.expect(pool.trySubmitAsync(.{
        .slot = acq.slot,
        .seq = acq.seq,
        .layer_idx = 0,
        .m_tokens = 2,
        .cold_pairs = 1,
        .hidden = hidden,
        .inter = inter,
        .kind = .{ .v6 = &jobs },
    }));
    pool.waitIdle();
    try std.testing.expect(!pool.isBusy());
    try std.testing.expectEqual(@as(u64, acq.seq), @atomicLoad(u64, &acq.slot.hdr.done_seq, .acquire));
    try std.testing.expectEqual(@as(u32, abi.HIX2_CPU_TAIL_STATUS_DONE), @atomicLoad(u32, &acq.slot.hdr.status, .acquire));

    // Merge invariance: simulated GPU VRAM buffer only overwrites cold_pids[0] (= 2) and preserves VRAM slots.
    var r_out = try allocator.alloc(u16, 4 * hidden);
    defer allocator.free(r_out);
    for (0..(4 * hidden)) |idx| r_out[idx] = @intCast((idx % 97) + 1);
    const vram_snap_slot1 = try allocator.dupe(u16, r_out[hidden .. 2 * hidden]);
    defer allocator.free(vram_snap_slot1);
    for (0..acq.slot.hdr.cold_pairs) |c| {
        const pid = acq.slot.cold_pids[c];
        @memcpy(r_out[pid * hidden ..][0..hidden], acq.slot.out_f16[c * hidden ..][0..hidden]);
    }
    try std.testing.expectEqualSlices(u16, vram_snap_slot1, r_out[hidden .. 2 * hidden]);
    try std.testing.expectEqualSlices(u16, acq.slot.out_f16[0..hidden], r_out[2 * hidden .. 3 * hidden]);

    // Watchdog auto-disable after 2 simulated timeouts.
    var wd = Hix2CpuTailWatchdog.init(cfg.max_timeouts);
    try std.testing.expect(!wd.observeMailbox(&mbox));
    _ = @atomicRmw(u32, &mbox.slots[0].hdr.timeout_events, .Add, 1, .acq_rel);
    try std.testing.expect(!wd.observeMailbox(&mbox));
    try std.testing.expect(!wd.isDisabled());
    _ = @atomicRmw(u32, &mbox.slots[1].hdr.timeout_events, .Add, 1, .acq_rel);
    try std.testing.expect(wd.observeMailbox(&mbox));
    try std.testing.expect(wd.isDisabled());

    // Multi-rank watchdog aggregates timeouts across distinct rank mailboxes.
    const mbytes2 = Hix2CpuTailMailbox.requiredBytes(1, 4, hidden);
    const buf_r0 = try allocator.alignedAlloc(u8, .fromByteUnits(64), mbytes2);
    defer allocator.free(buf_r0);
    const buf_r1 = try allocator.alignedAlloc(u8, .fromByteUnits(64), mbytes2);
    defer allocator.free(buf_r1);
    var mbox_r0 = try Hix2CpuTailMailbox.initFromBuffer(buf_r0, @intFromPtr(buf_r0.ptr), 1, 4, hidden);
    var mbox_r1 = try Hix2CpuTailMailbox.initFromBuffer(buf_r1, @intFromPtr(buf_r1.ptr), 1, 4, hidden);
    var wd_multi = Hix2CpuTailWatchdog.init(2);
    _ = @atomicRmw(u32, &mbox_r0.slots[0].hdr.timeout_events, .Add, 1, .acq_rel);
    _ = @atomicRmw(u32, &mbox_r1.slots[0].hdr.timeout_events, .Add, 1, .acq_rel);
    try std.testing.expect(!wd_multi.observeRankMailbox(0, &mbox_r0));
    try std.testing.expect(wd_multi.observeRankMailbox(1, &mbox_r1));
    try std.testing.expect(wd_multi.isDisabled());

    // Non-blocking queue backpressure: when pool is stalled/full, trySubmitAsync returns false immediately.
    var stall_cfg = cfg;
    stall_cfg.test_stall_ms = 60;
    const stall_pool = try Hix2CpuTailPool.init(allocator, stall_cfg, 4, hidden, inter);
    defer stall_pool.deinit();
    const acq_st = mbox.acquireNextSlot();
    try std.testing.expect(stall_pool.trySubmitAsync(.{
        .slot = acq_st.slot,
        .seq = acq_st.seq,
        .layer_idx = 0,
        .m_tokens = 2,
        .cold_pairs = 1,
        .hidden = hidden,
        .inter = inter,
        .kind = .{ .v6 = &jobs },
    }));
    try std.testing.expect(stall_pool.isBusy());
    var accepted_extra: usize = 0;
    for (0..8) |_| {
        if (stall_pool.trySubmitAsync(.{
            .slot = acq_st.slot,
            .seq = acq_st.seq,
            .layer_idx = 0,
            .m_tokens = 2,
            .cold_pairs = 1,
            .hidden = hidden,
            .inter = inter,
            .kind = .{ .v6 = &jobs },
        })) {
            accepted_extra += 1;
        } else break;
    }
    try std.testing.expect(accepted_extra <= abi.HIX2_TP_MAX_WORLD);
    stall_pool.waitIdle();
    try std.testing.expect(!stall_pool.isBusy());
    _ = &cfg;
}

test "Hix2CpuTailPool dispatches .v7, .fitq2, and optional hybrid_deque hook" {
    const allocator = std.testing.allocator;
    const hidden: usize = 128;
    const inter: usize = 128;
    const max_m: usize = 4;
    const max_pairs: usize = 4;

    const req = Hix2CpuTailMailbox.requiredBytes(max_m, max_pairs, hidden);
    const backing = try allocator.alignedAlloc(u8, .fromByteUnits(64), req);
    defer allocator.free(backing);
    var mbox = try Hix2CpuTailMailbox.initFromBuffer(backing, @intFromPtr(backing.ptr), max_m, max_pairs, hidden);

    const cfg = Hix2CpuTailConfig{
        .enabled = true,
        .threads = 2,
        .max_m = max_m,
        .watchdog_ms = 2000,
        .max_timeouts = 2,
    };
    const pool = try Hix2CpuTailPool.init(allocator, cfg, max_pairs, hidden, inter);
    defer pool.deinit();

    const rs_w13 = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(rs_w13);
    @memset(rs_w13, 0.01);
    const rs_w2 = try allocator.alloc(f32, hidden);
    defer allocator.free(rs_w2);
    @memset(rs_w2, 0.02);

    // 1. HI2 v7 (.v7) async submission with optional HybridExpertDeque claim/complete hook.
    const w13_v7 = try allocator.alloc(u32, ((2 * inter) / 16) * (hidden / 16) * 64);
    defer allocator.free(w13_v7);
    @memset(w13_v7, 0x01010101);
    const w2_v7 = try allocator.alloc(u32, (hidden / 16) * (inter / 16) * 64);
    defer allocator.free(w2_v7);
    @memset(w2_v7, 0x01010101);

    var dq = HybridExpertDeque.init(true);
    try dq.submitBatch(&[_]hybrid_deque.ExpertWorkItem{
        .{ .pair_idx = 0, .orig_pid = 0, .eid = 7, .m_count = 1, .gate_weight = 0.2, .vram_resident = false, .host_resident = true },
    });
    const claim = dq.tryClaimTail().?;

    const acq_v7 = mbox.acquireNextSlot();
    for (0..hidden) |i| acq_v7.slot.x_f16[i] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.25)));
    const v7_jobs = [_]Hi2V7ExpertJob{.{
        .w13 = .{ .cid = cold_expert_v7.V7_PLAIN8_CODE_ID, .codes = w13_v7.ptr, .row_scale = rs_w13.ptr, .rows = 2 * inter, .cols = hidden },
        .w2 = .{ .cid = cold_expert_v7.V7_PLAIN8_CODE_ID, .codes = w2_v7.ptr, .row_scale = rs_w2.ptr, .rows = hidden, .cols = inter },
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    }};
    var sub_v7 = CpuTailSubmission{
        .slot = acq_v7.slot,
        .seq = acq_v7.seq,
        .layer_idx = 1,
        .m_tokens = 1,
        .cold_pairs = 1,
        .hidden = hidden,
        .inter = inter,
        .kind = .{ .v7 = &v7_jobs },
        .hybrid_deque = &dq,
        .hybrid_slot_count = 1,
    };
    sub_v7.hybrid_slots[0] = claim.slot_idx;
    try std.testing.expect(pool.trySubmitAsync(sub_v7));
    pool.waitIdle();
    try std.testing.expectEqual(@as(u32, abi.HIX2_CPU_TAIL_STATUS_DONE), @atomicLoad(u32, &acq_v7.slot.hdr.status, .acquire));
    try std.testing.expectEqual(hybrid_deque.ClaimState.completed_cpu, dq.getState(claim.slot_idx));

    // 2. FITQ 2.0 (.fitq2) async submission.
    const fq4_w = cold_expert_v7.Fitq2Code.fq4.spec().W;
    const w13_f2 = try allocator.alloc(u8, ((2 * inter) / 16) * (hidden / 16) * @as(usize, fq4_w) * 4);
    defer allocator.free(w13_f2);
    @memset(w13_f2, 0x44);
    const w2_f2 = try allocator.alloc(u8, (hidden / 16) * (inter / 16) * @as(usize, fq4_w) * 4);
    defer allocator.free(w2_f2);
    @memset(w2_f2, 0x22);

    const acq_f2 = mbox.acquireNextSlot();
    for (0..hidden) |i| acq_f2.slot.x_f16[i] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25)));
    const f2_jobs = [_]Fitq2ExpertJob{.{
        .w13 = .{ .code = .fq4, .qdata = w13_f2.ptr, .s_row = rs_w13.ptr, .rows = 2 * inter, .cols = hidden },
        .w2 = .{ .code = .fq4, .qdata = w2_f2.ptr, .s_row = rs_w2.ptr, .rows = hidden, .cols = inter },
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    }};
    try std.testing.expect(pool.trySubmitAsync(.{
        .slot = acq_f2.slot,
        .seq = acq_f2.seq,
        .layer_idx = 2,
        .m_tokens = 1,
        .cold_pairs = 1,
        .hidden = hidden,
        .inter = inter,
        .kind = .{ .fitq2 = &f2_jobs },
    }));
    pool.waitIdle();
    try std.testing.expectEqual(@as(u32, abi.HIX2_CPU_TAIL_STATUS_DONE), @atomicLoad(u32, &acq_f2.slot.hdr.status, .acquire));

    // 3. Cross-check cold_expert_v7.hashSign against normative moe_expert.colSign.
    const seeds = [_]u32{ 0, moe_expert.SEED_COL, moe_expert.SEED_ROW, 0x13579BDF };
    for (seeds) |s| {
        for (0..64) |idx| {
            try std.testing.expectEqual(moe_expert.colSign(s, @intCast(idx)), cold_expert_v7.hashSign(s, @intCast(idx)));
        }
    }

    // 4. HI2 v7 error propagation: removed codec must NOT publish DONE or done_seq, must cancel deque
    //    slot, record jobsFailed, and increment timeout_events.
    const completed_before = pool.jobs_completed.load(.acquire);
    var dq_err = HybridExpertDeque.init(true);
    try dq_err.submitBatch(&[_]hybrid_deque.ExpertWorkItem{
        .{ .pair_idx = 0, .orig_pid = 0, .eid = 9, .m_count = 1, .gate_weight = 0.2, .vram_resident = false, .host_resident = true },
    });
    const claim_err = dq_err.tryClaimTail().?;
    const acq_err = mbox.acquireNextSlot();
    acq_err.slot.hdr.done_seq = 0;
    const bad_v7_jobs = [_]Hi2V7ExpertJob{.{
        .w13 = .{ .cid = codebooks.PLAIN6_CODE_ID, .codes = w13_v7.ptr, .row_scale = rs_w13.ptr, .rows = 2 * inter, .cols = hidden },
        .w2 = .{ .cid = cold_expert_v7.V7_PLAIN8_CODE_ID, .codes = w2_v7.ptr, .row_scale = rs_w2.ptr, .rows = hidden, .cols = inter },
        .row_off_gate = 0,
        .row_off_up = inter,
        .token_idx = 0,
    }};
    var sub_err = CpuTailSubmission{
        .slot = acq_err.slot,
        .seq = acq_err.seq,
        .layer_idx = 3,
        .m_tokens = 1,
        .cold_pairs = 1,
        .hidden = hidden,
        .inter = inter,
        .kind = .{ .v7 = &bad_v7_jobs },
        .hybrid_deque = &dq_err,
        .hybrid_slot_count = 1,
    };
    sub_err.hybrid_slots[0] = claim_err.slot_idx;
    try std.testing.expect(pool.trySubmitAsync(sub_err));
    pool.waitIdle();
    try std.testing.expectEqual(@as(u32, abi.HIX2_CPU_TAIL_STATUS_TIMEOUT), @atomicLoad(u32, &acq_err.slot.hdr.status, .acquire));
    try std.testing.expectEqual(@as(u64, 0), @atomicLoad(u64, &acq_err.slot.hdr.done_seq, .acquire));
    try std.testing.expectEqual(hybrid_deque.ClaimState.cancelled, dq_err.getState(claim_err.slot_idx));
    try std.testing.expectEqual(@as(u64, 1), pool.jobsFailed());
    try std.testing.expectEqual(completed_before, pool.jobs_completed.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &acq_err.slot.hdr.timeout_events, .acquire));
    try std.testing.expectEqual(@as(?anyerror, error.RemovedPlainCodec), pool.last_error);
}
