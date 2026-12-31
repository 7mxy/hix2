//! Shared host-mirror (`.host_gpu_cached`) + VRAM CLOCK ring allocator and
//! statistics tracker generalized for heterogeneous per-owner capacities.
//!
//! Designed to back sparse KV streaming pools across model families:
//!   - Homogeneous per-layer pools (`qsa_kvstream`, `dsa_kvstream`) where every
//!     owner uses the same `(n_host_blocks, n_ring_slots, block_bytes)`.
//!   - Heterogeneous per-owner pools (DeepSeek-V4.1 `mla_kvstream`) where KV
//!     owners have differing compression ratios such as `[cap/2, cap/2, cap/2, cap/1]`.
//!
//! Memory layout of per-owner `ctl` (`int32_t[CTL_LEN]`) matches
//! `kernels/hip/common/hix2_kv_ring.h` verbatim:
//!   ctl[0] = epoch (starts at 0; wraps to 1 if signed overflow occurs)
//!   ctl[1] = CLOCK hand
//!   ctl[2] = placed misses in latest epoch
//!   ctl[3] = overflow latch (0 or 1)
//!   ctl[4] = cumulative raw probe lookups
//!   ctl[5] = cumulative deduplicated hits
//!   ctl[6] = cumulative deduplicated misses (claims)
//!   ctl[7] = peak working set (max(hits + claims))
//!   ctl[8] = cumulative placed misses

const std = @import("std");
const builtin = @import("builtin");
const hal = @import("../hal/hal.zig");
const arch_spec = @import("../gpu/arch_spec.zig");

pub const CTL_LEN: usize = 16;
pub const VEC_ALIGN_BYTES: usize = @sizeOf(u32) * 4;
pub const GPU_PAGE_BYTES: usize = 4096;
pub const ECHO_DEFAULT_SLOTS: usize = 128;
pub const CENTROID_MAGIC: u32 = 0x5254_494E; // "RTIN"

// ===========================================================================
// ECHO (OSDI'26) Lossless Sparse KV Prefetch Queue
// Graph-compatible fixed-slot descriptors (zero heap allocation).
// ===========================================================================

pub const EchoScope = enum(u8) {
    intra_query = 0,
    inter_query = 1,
};

pub const EchoSlotState = enum(u8) {
    empty = 0,
    queued = 1,
    inflight = 2,
    ready = 3,
};

pub const EchoPrefetchDesc = extern struct {
    owner_idx: u16 = 0,
    layer_idx: u16 = 0,
    scope: u8 = @intFromEnum(EchoScope.intra_query),
    state: u8 = @intFromEnum(EchoSlotState.empty),
    lossless_required: u8 = 1,
    flags: u8 = 0,
    host_block_id: u32 = 0,
    ring_slot_id: u32 = 0,
    query_id: u64 = 0,
    byte_len: u32 = 0,
    epoch: u32 = 0,
};

comptime {
    if (@sizeOf(EchoPrefetchDesc) != 32) @compileError("EchoPrefetchDesc must be 32 bytes");
}

pub fn EchoSparsePrefetchQueueType(comptime capacity: usize) type {
    comptime {
        if (capacity == 0 or capacity > @as(usize, std.math.maxInt(u16)) + 1) {
            @compileError("EchoSparsePrefetchQueueType capacity must be in 1..65536");
        }
    }
    return struct {
        const Self = @This();

        slots: [capacity]EchoPrefetchDesc = @splat(.{}),
        fifo: [capacity]u16 = @splat(0),
        head: usize = 0,
        tail: usize = 0,
        count: usize = 0,
        enqueued_total: u64 = 0,
        completed_total: u64 = 0,
        dedup_hits: u64 = 0,

        pub fn init() Self {
            return .{};
        }

        pub fn reset(self: *Self) void {
            self.* = .{};
        }

        pub fn pendingCount(self: *const Self) usize {
            return self.count;
        }

        pub fn readyCount(self: *const Self) usize {
            var n: usize = 0;
            for (0..self.count) |i| {
                const slot = self.fifo[(self.head + i) % capacity];
                if (self.slots[slot].state == @intFromEnum(EchoSlotState.ready)) n += 1;
            }
            return n;
        }

        pub fn peekSlot(self: *const Self, slot_idx: u16) ?EchoPrefetchDesc {
            if (slot_idx >= capacity) return null;
            const d = self.slots[slot_idx];
            if (d.state == @intFromEnum(EchoSlotState.empty)) return null;
            return d;
        }

        /// Enqueues a lossless sparse prefetch request in a graph-stable fixed slot.
        /// Deduplicates identical active `(owner_idx, layer_idx, host_block_id)` requests
        /// and refuses to silently drop distinct requests when saturated (`error.QueueFull`).
        pub fn enqueue(self: *Self, desc_in: EchoPrefetchDesc) !u16 {
            if (desc_in.byte_len == 0) return error.InvalidArgs;
            if (desc_in.lossless_required == 0) return error.LosslessPrefetchRequired;
            for (0..self.count) |i| {
                const s = self.fifo[(self.head + i) % capacity];
                const cur = self.slots[s];
                if (cur.owner_idx == desc_in.owner_idx and
                    cur.layer_idx == desc_in.layer_idx and
                    cur.host_block_id == desc_in.host_block_id and
                    cur.state != @intFromEnum(EchoSlotState.empty))
                {
                    self.dedup_hits +%= 1;
                    return s;
                }
            }
            if (self.count >= capacity) return error.QueueFull;
            // Find first empty fixed slot deterministically so graph descriptors remain stable.
            var free_slot: ?u16 = null;
            for (0..capacity) |idx| {
                if (self.slots[idx].state == @intFromEnum(EchoSlotState.empty)) {
                    free_slot = @intCast(idx);
                    break;
                }
            }
            const slot_idx = free_slot orelse return error.QueueFull;
            var d = desc_in;
            d.state = @intFromEnum(EchoSlotState.queued);
            self.slots[slot_idx] = d;
            self.fifo[self.tail] = slot_idx;
            self.tail = (self.tail + 1) % capacity;
            self.count += 1;
            self.enqueued_total +%= 1;
            return slot_idx;
        }

        pub fn markInflight(self: *Self, slot_idx: u16, ring_slot_id: u32) !void {
            if (slot_idx >= capacity) return error.InvalidSlot;
            if (self.slots[slot_idx].state != @intFromEnum(EchoSlotState.queued)) return error.InvalidState;
            self.slots[slot_idx].ring_slot_id = ring_slot_id;
            self.slots[slot_idx].state = @intFromEnum(EchoSlotState.inflight);
        }

        pub fn markReady(self: *Self, slot_idx: u16) !void {
            if (slot_idx >= capacity) return error.InvalidSlot;
            const st = self.slots[slot_idx].state;
            if (st != @intFromEnum(EchoSlotState.queued) and st != @intFromEnum(EchoSlotState.inflight)) {
                return error.InvalidState;
            }
            self.slots[slot_idx].state = @intFromEnum(EchoSlotState.ready);
        }

        pub fn popReady(self: *Self) ?EchoPrefetchDesc {
            if (self.count == 0) return null;
            const slot_idx = self.fifo[self.head];
            if (self.slots[slot_idx].state != @intFromEnum(EchoSlotState.ready)) return null;
            const out = self.slots[slot_idx];
            self.slots[slot_idx] = .{};
            self.head = (self.head + 1) % capacity;
            self.count -= 1;
            self.completed_total +%= 1;
            return out;
        }
    };
}

pub const EchoSparsePrefetchQueue = EchoSparsePrefetchQueueType(ECHO_DEFAULT_SLOTS);

// ===========================================================================
// RetroInfer (PVLDB'26) / RetrievalAttention (NeurIPS'25) Centroid Index Meta
// ===========================================================================

pub const CentroidSlotDesc = extern struct {
    cluster_id: u32 = 0,
    block_start: u32 = 0,
    block_count: u32 = 0,
    wave_group: u16 = 0,
    flags: u16 = 0,
    centroid_byte_offset: u64 = 0,
    last_score_f32_bits: u32 = 0,
    access_count: u32 = 0,
};

comptime {
    if (@sizeOf(CentroidSlotDesc) != 32) @compileError("CentroidSlotDesc must be 32 bytes");
}

pub const CentroidIndexMeta = struct {
    magic: u32 = CENTROID_MAGIC,
    owner_idx: u16 = 0,
    centroid_dim: u16 = 0,
    elem_bytes: u8 = 2,
    blocks_per_cluster: u16 = 16,
    wave_buffer_slots: u16 = 64,
    gpu_cache_clusters: u32 = 0,
    total_clusters: u32 = 0,
    align_bytes: usize = VEC_ALIGN_BYTES,

    pub fn validate(self: CentroidIndexMeta) !void {
        if (self.magic != CENTROID_MAGIC) return error.InvalidHeader;
        if (self.centroid_dim == 0 or self.elem_bytes == 0) return error.InvalidArgs;
        if (self.blocks_per_cluster == 0 or self.wave_buffer_slots == 0) return error.InvalidArgs;
        if (self.align_bytes < VEC_ALIGN_BYTES or !std.math.isPowerOfTwo(self.align_bytes)) {
            return error.InvalidAlignment;
        }
    }

    pub fn centroidVecBytes(self: CentroidIndexMeta) usize {
        const raw = @as(usize, self.centroid_dim) * @as(usize, self.elem_bytes);
        const mask = self.align_bytes - 1;
        return (raw + mask) & ~mask;
    }

    pub fn totalIndexBytes(self: CentroidIndexMeta) !u64 {
        try self.validate();
        const vec_b: u64 = @intCast(self.centroidVecBytes());
        return std.math.mul(u64, vec_b, @as(u64, self.total_clusters)) catch error.Overflow;
    }

    pub fn clusterByteOffset(self: CentroidIndexMeta, cluster_id: u32) !u64 {
        try self.validate();
        if (cluster_id >= self.total_clusters) return error.OutOfBounds;
        const vec_b: u64 = @intCast(self.centroidVecBytes());
        return std.math.mul(u64, vec_b, @as(u64, cluster_id)) catch error.Overflow;
    }

    pub fn clusterFitsGpuCache(self: CentroidIndexMeta, rank_in_score_order: u32) bool {
        return rank_in_score_order < self.gpu_cache_clusters;
    }

    pub fn waveBufferCount(self: CentroidIndexMeta) u32 {
        if (self.total_clusters == 0 or self.wave_buffer_slots == 0) return 0;
        return 1 + (self.total_clusters - 1) / @as(u32, self.wave_buffer_slots);
    }
};

pub fn scoreCentroidDot(centroid: []const f32, query: []const f32) f32 {
    const n = @min(centroid.len, query.len);
    var acc: f32 = 0;
    for (0..n) |i| {
        acc += centroid[i] * query[i];
    }
    return acc;
}

// ===========================================================================
// DirectKV (OSDI'26, arXiv:2507.03153) L3-Aware Zero-Copy Gate
// ===========================================================================

pub const DirectZeroCopyPolicy = struct {
    /// Without L3 Infinity Cache (RDNA1 gfx1011, APUs), only tiny cold non-reused reads bypass staging.
    no_l3_max_cold_bytes: u64 = 16 * 1024,
    /// With L3 Infinity Cache (RDNA3 96 MiB, RDNA2 128 MiB), allow small cold bypasses without staging.
    l3_max_cold_bytes: u64 = 64 * 1024,
    /// With L3 + line reuse, cap direct zero-copy working set to `l3Bytes * num / den` (default 25%).
    l3_reuse_num: u64 = 1,
    l3_reuse_den: u64 = 4,
};

pub fn shouldUseDirectZeroCopyEx(
    spec: arch_spec.ArchSpec,
    transfer_bytes: usize,
    has_reuse: bool,
    policy: DirectZeroCopyPolicy,
) bool {
    if (transfer_bytes == 0 or policy.l3_reuse_den == 0) return false;
    const tb: u64 = @intCast(transfer_bytes);
    if (spec.l3_infinity_cache_mb == 0) {
        // RDNA1 / zero-L3 targets: avoid repeated PCIe hits on reused lines and large transfers.
        if (has_reuse) return false;
        return tb <= policy.no_l3_max_cold_bytes;
    }
    if (has_reuse) {
        const budget = (@as(u128, spec.l3Bytes()) * @as(u128, policy.l3_reuse_num)) / @as(u128, policy.l3_reuse_den);
        return @as(u128, tb) <= budget;
    }
    return tb <= policy.l3_max_cold_bytes;
}

/// Gate DirectKV zero-copy access on `ArchSpec.l3_infinity_cache_mb`:
/// - RDNA1 (`l3 == 0`): selective tiny cold reads only (`<= 16 KiB`, no reuse thrash).
/// - RDNA3 (`96 MiB` L3): exploits L3 reuse up to 25% of L3 (`24 MiB`).
pub fn shouldUseDirectZeroCopy(
    spec: arch_spec.ArchSpec,
    transfer_bytes: usize,
    has_reuse: bool,
) bool {
    return shouldUseDirectZeroCopyEx(spec, transfer_bytes, has_reuse, .{});
}

/// Derive metadata array alignment from HIX2-KIR `ArchSpec.cache_line_bytes`
/// (2 cache lines = 256 B across RDNA1/2/3/4).
pub inline fn mapAlignForArch(spec: arch_spec.ArchSpec) usize {
    return @max(@as(usize, spec.cache_line_bytes) * 2, VEC_ALIGN_BYTES);
}

/// Derive copy-miss CTA count dynamically from HIX2-KIR `ArchSpec` and live CU count
/// (1 wave per row for `B=1` burst copies, `copy_threads / wave_size` waves per CTA).
pub fn defaultCopyCtas(spec: arch_spec.ArchSpec, live_num_cus: u32, n_slots: usize) u32 {
    const cus: u32 = @max(if (live_num_cus > 0) live_num_cus else spec.default_cus, 1);
    const wave_sz: u32 = @max(spec.wave_size, 1);
    const waves_per_cta: u32 = @max((wave_sz * 8) / wave_sz, 1);
    const slots_u32: u32 = @intCast(@min(@max(n_slots, 1), std.math.maxInt(u32)));
    const ctas_needed: u32 = (slots_u32 + waves_per_cta - 1) / waves_per_cta;
    return @max(@as(u32, 1), @min(ctas_needed, cus));
}

/// Derive resolve CTA thread count from HIX2-KIR `ArchSpec`, capped to 1024 as
/// required by `kernels/hip/common/hix2_kv_ring.h`.
pub fn defaultResolveThreads(spec: arch_spec.ArchSpec) u32 {
    const wave_sz: u32 = @max(spec.wave_size, 1);
    const max_cu_threads = spec.simds_per_cu * spec.max_waves_per_simd * wave_sz;
    const capped = @min(@as(u32, 1024), max_cu_threads);
    return @max(wave_sz, (capped / wave_sz) * wave_sz);
}

pub const Error = error{
    InvalidSparseKvRingConfig,
    InvalidOwnerIndex,
    UnsupportedOnUnifiedMemory,
    HostMemoryLimitExceeded,
    Overflow,
    OutOfMemory,
};

pub const OwnerSpec = struct {
    /// Total addressable entries (blocks or B=1 rows) in the pinned host mirror.
    n_host_blocks: usize,
    /// Resident entries (slots) in this owner's VRAM CLOCK ring.
    n_ring_slots: usize,
    /// Byte size per entry (must be > 0 and 16-byte aligned for `uint4` copies).
    block_bytes: usize,
    /// Optional compression ratio metadata (e.g. 2 for cap/2 owners, 1 for cap/1).
    ratio: u32 = 1,
};

pub const OwnerLayout = struct {
    n_host_blocks: usize,
    n_ring_slots: usize,
    block_bytes: usize,
    ratio: u32,
    host_off: usize,
    host_stride_bytes: usize,
    ring_off: usize,
    ring_stride_bytes: usize,
    res_off: usize,
    res_stride_bytes: usize,
    slot_block_off: usize,
    sb_stride_bytes: usize,
    slot_state_off: usize,
    ss_stride_bytes: usize,
    ctl_off: usize,
    ctl_stride_bytes: usize,
    miss_block_off: usize,
    mb_stride_bytes: usize,
    miss_slot_off: usize,
    ms_stride_bytes: usize,
};

pub const PoolSizes = struct {
    host_total_bytes: u64,
    vram_ring_bytes: u64,
    vram_maps_bytes: u64,
    vram_total_bytes: u64,
};

pub const Config = struct {
    dev_idx: u32 = 0,
    vram_kind: hal.MemKind = .device_cached,
    /// Optional HIX2-KIR architecture override for CPU emulation (`device == null`).
    /// When `device != null`, `arch_spec.specForGfxTarget(device.gfxTarget(dev_idx))` is used.
    arch: arch_spec.ArchSpec = arch_spec.specFor(.gfx1030),
    /// Minimum Linux MemAvailable headroom left unpinned after the host mirror.
    host_headroom_bytes: u64 = 8 * 1024 * 1024 * 1024,
    skip_mem_available_check: bool = false,
    /// Fail closed on unified-memory GPUs (Metal) where host-mirror streaming adds overhead.
    reject_unified_memory: bool = true,
};

pub const Stats = struct {
    total_lookups: u64 = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_placed: u64 = 0,
    any_overflow: bool = false,
    max_working_set_blocks: u32 = 0,

    pub fn hitRate(self: Stats) f64 {
        // Both total_hits and total_misses count deduplicated per-epoch entries;
        // total_lookups counts raw probes prior to per-epoch deduplication.
        const distinct = self.total_hits + self.total_misses;
        if (distinct == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_hits)) / @as(f64, @floatFromInt(distinct));
    }
};

pub const OwnerMapsSlice = struct {
    res: []i32,
    slot_block: []i32,
    slot_state: []i32,
    ctl: []i32,
    miss_block: []i32,
    miss_slot: []i32,
};

pub fn pow2Ceil(n: usize) usize {
    var p: usize = 1;
    while (p < n and p < (@as(usize, 1) << 30)) : (p <<= 1) {}
    return p;
}

pub fn readLinuxMemAvailableBytes() ?u64 {
    if (comptime builtin.os.tag != .linux) return null;

    const path: [*:0]const u8 = "/proc/meminfo";
    const rc = std.os.linux.open(path, .{ .ACCMODE = .RDONLY }, 0);
    const s_rc: isize = @bitCast(rc);
    if (s_rc < 0) return null;
    const fd: std.os.linux.fd_t = @intCast(s_rc);
    defer _ = std.os.linux.close(fd);

    var buf: [4096]u8 = undefined;
    const r_rc = std.os.linux.read(fd, &buf, buf.len);
    const r_s: isize = @bitCast(r_rc);
    if (r_s <= 0) return null;
    const content = buf[0..@intCast(r_s)];

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            const rest = std.mem.trimStart(u8, line["MemAvailable:".len..], " \t");
            var it = std.mem.tokenizeAny(u8, rest, " \t");
            const num_s = it.next() orelse return null;
            const kb = std.fmt.parseInt(u64, num_s, 10) catch return null;
            return kb * 1024;
        }
    }
    return null;
}

fn alignForwardChecked(val: usize, alignment: usize) Error!usize {
    const mask = alignment - 1;
    const bumped = std.math.add(usize, val, mask) catch return error.Overflow;
    return bumped & ~mask;
}

fn validateOwnerSpec(spec: OwnerSpec) Error!void {
    if (spec.n_host_blocks == 0 or spec.n_ring_slots == 0 or spec.block_bytes == 0) {
        return error.InvalidSparseKvRingConfig;
    }
    if ((spec.block_bytes & (VEC_ALIGN_BYTES - 1)) != 0) {
        return error.InvalidSparseKvRingConfig;
    }
    if (spec.n_ring_slots > (@as(usize, 1) << 30)) {
        return error.InvalidSparseKvRingConfig;
    }
}

fn computeOwnerLayoutAt(
    spec: OwnerSpec,
    map_align: usize,
    data_align: usize,
    host_cur: usize,
    ring_cur: usize,
    maps_cur: usize,
) Error!struct { layout: OwnerLayout, next_host: usize, next_ring: usize, next_maps: usize } {
    try validateOwnerSpec(spec);

    const host_raw = std.math.mul(usize, spec.n_host_blocks, spec.block_bytes) catch return error.Overflow;
    const host_stride = try alignForwardChecked(host_raw, data_align);
    const ring_raw = std.math.mul(usize, spec.n_ring_slots, spec.block_bytes) catch return error.Overflow;
    const ring_stride = try alignForwardChecked(ring_raw, data_align);

    const res_raw = std.math.mul(usize, spec.n_host_blocks, @sizeOf(i32)) catch return error.Overflow;
    const res_stride = try alignForwardChecked(res_raw, map_align);
    const sb_raw = std.math.mul(usize, spec.n_ring_slots, @sizeOf(i32)) catch return error.Overflow;
    const sb_stride = try alignForwardChecked(sb_raw, map_align);
    const ss_elems = std.math.mul(usize, spec.n_ring_slots, 2) catch return error.Overflow;
    const ss_raw = std.math.mul(usize, ss_elems, @sizeOf(i32)) catch return error.Overflow;
    const ss_stride = try alignForwardChecked(ss_raw, map_align);
    const ctl_stride = try alignForwardChecked(CTL_LEN * @sizeOf(i32), map_align);
    // Size miss_block to pow2Ceil(n_ring_slots) so bitonic sort in hix2_kv_ring.h
    // stays strictly in-bounds even for non-power-of-two ring capacities.
    const mb_raw = std.math.mul(usize, pow2Ceil(spec.n_ring_slots), @sizeOf(i32)) catch return error.Overflow;
    const mb_stride = try alignForwardChecked(mb_raw, map_align);
    const ms_stride = sb_stride;

    const sb_off = std.math.add(usize, maps_cur, res_stride) catch return error.Overflow;
    const ss_off = std.math.add(usize, sb_off, sb_stride) catch return error.Overflow;
    const ctl_off = std.math.add(usize, ss_off, ss_stride) catch return error.Overflow;
    const mb_off = std.math.add(usize, ctl_off, ctl_stride) catch return error.Overflow;
    const ms_off = std.math.add(usize, mb_off, mb_stride) catch return error.Overflow;
    const next_maps = std.math.add(usize, ms_off, ms_stride) catch return error.Overflow;
    const next_host = std.math.add(usize, host_cur, host_stride) catch return error.Overflow;
    const next_ring = std.math.add(usize, ring_cur, ring_stride) catch return error.Overflow;

    return .{
        .layout = .{
            .n_host_blocks = spec.n_host_blocks,
            .n_ring_slots = spec.n_ring_slots,
            .block_bytes = spec.block_bytes,
            .ratio = @max(spec.ratio, 1),
            .host_off = host_cur,
            .host_stride_bytes = host_stride,
            .ring_off = ring_cur,
            .ring_stride_bytes = ring_stride,
            .res_off = maps_cur,
            .res_stride_bytes = res_stride,
            .slot_block_off = sb_off,
            .sb_stride_bytes = sb_stride,
            .slot_state_off = ss_off,
            .ss_stride_bytes = ss_stride,
            .ctl_off = ctl_off,
            .ctl_stride_bytes = ctl_stride,
            .miss_block_off = mb_off,
            .mb_stride_bytes = mb_stride,
            .miss_slot_off = ms_off,
            .ms_stride_bytes = ms_stride,
        },
        .next_host = next_host,
        .next_ring = next_ring,
        .next_maps = next_maps,
    };
}

pub fn computePoolSizesForArch(owners: []const OwnerSpec, spec: arch_spec.ArchSpec) Error!PoolSizes {
    if (owners.len == 0) return error.InvalidSparseKvRingConfig;
    const map_align = mapAlignForArch(spec);
    var host_cur: usize = 0;
    var ring_cur: usize = 0;
    var maps_cur: usize = 0;
    for (owners) |os| {
        const step = try computeOwnerLayoutAt(os, map_align, GPU_PAGE_BYTES, host_cur, ring_cur, maps_cur);
        host_cur = step.next_host;
        ring_cur = step.next_ring;
        maps_cur = step.next_maps;
    }
    const host_total = try alignForwardChecked(host_cur, GPU_PAGE_BYTES);
    const ring_total = try alignForwardChecked(ring_cur, GPU_PAGE_BYTES);
    const maps_total = try alignForwardChecked(maps_cur, GPU_PAGE_BYTES);
    const vram_total = std.math.add(u64, ring_total, maps_total) catch return error.Overflow;
    return .{
        .host_total_bytes = host_total,
        .vram_ring_bytes = ring_total,
        .vram_maps_bytes = maps_total,
        .vram_total_bytes = vram_total,
    };
}

pub fn computePoolSizes(owners: []const OwnerSpec) Error!PoolSizes {
    return computePoolSizesForArch(owners, arch_spec.specFor(.gfx1030));
}

pub const BuiltLayouts = struct {
    layouts: []OwnerLayout,
    sizes: PoolSizes,
};

pub fn buildOwnerLayoutsForArch(
    allocator: std.mem.Allocator,
    owners: []const OwnerSpec,
    spec: arch_spec.ArchSpec,
) Error!BuiltLayouts {
    if (owners.len == 0) return error.InvalidSparseKvRingConfig;
    const map_align = mapAlignForArch(spec);
    const layouts = try allocator.alloc(OwnerLayout, owners.len);
    errdefer allocator.free(layouts);

    var host_cur: usize = 0;
    var ring_cur: usize = 0;
    var maps_cur: usize = 0;
    for (owners, 0..) |os, i| {
        const step = try computeOwnerLayoutAt(os, map_align, GPU_PAGE_BYTES, host_cur, ring_cur, maps_cur);
        layouts[i] = step.layout;
        host_cur = step.next_host;
        ring_cur = step.next_ring;
        maps_cur = step.next_maps;
    }
    const host_total = try alignForwardChecked(host_cur, GPU_PAGE_BYTES);
    const ring_total = try alignForwardChecked(ring_cur, GPU_PAGE_BYTES);
    const maps_total = try alignForwardChecked(maps_cur, GPU_PAGE_BYTES);
    const vram_total = std.math.add(u64, ring_total, maps_total) catch return error.Overflow;
    return .{
        .layouts = layouts,
        .sizes = .{
            .host_total_bytes = host_total,
            .vram_ring_bytes = ring_total,
            .vram_maps_bytes = maps_total,
            .vram_total_bytes = vram_total,
        },
    };
}

pub fn buildOwnerLayouts(
    allocator: std.mem.Allocator,
    owners: []const OwnerSpec,
) Error!BuiltLayouts {
    return buildOwnerLayoutsForArch(allocator, owners, arch_spec.specFor(.gfx1030));
}

pub const SparseKvRing = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    cfg: Config,
    layouts: []OwnerLayout,
    sizes: PoolSizes,

    vram_buf: ?hal.GpuBuf = null,
    host_mirror_buf: ?hal.GpuBuf = null,
    maps_vram_buf: ?hal.GpuBuf = null,

    // Host emulation buffers when `device == null` (unit tests / offline simulation).
    emu_host_mirror: ?[]u8 = null,
    emu_vram_ring: ?[]u8 = null,
    emu_maps: ?[]u8 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        owners: []const OwnerSpec,
        cfg: Config,
    ) !SparseKvRing {
        var eff_arch = cfg.arch;
        if (device) |dev| {
            const gfx = dev.gfxTarget(cfg.dev_idx);
            if (cfg.reject_unified_memory and gfx == hal.METAL_GFX_TARGET) {
                return error.UnsupportedOnUnifiedMemory;
            }
            if (gfx != hal.METAL_GFX_TARGET and gfx != hal.CPU_GFX_TARGET) {
                eff_arch = arch_spec.specForGfxTarget(gfx);
            }
        }

        const built = try buildOwnerLayoutsForArch(allocator, owners, eff_arch);
        const layouts = built.layouts;
        errdefer allocator.free(layouts);
        const sizes = built.sizes;

        if (device != null and !cfg.skip_mem_available_check) {
            if (readLinuxMemAvailableBytes()) |avail| {
                const need = sizes.host_total_bytes +| cfg.host_headroom_bytes;
                if (avail < need) {
                    return error.HostMemoryLimitExceeded;
                }
            }
        }

        const host_total_u: usize = @intCast(sizes.host_total_bytes);
        const ring_total_u: usize = @intCast(sizes.vram_ring_bytes);
        const maps_total_u: usize = @intCast(sizes.vram_maps_bytes);

        var vram_buf_opt: ?hal.GpuBuf = null;
        var host_mirror_opt: ?hal.GpuBuf = null;
        var maps_buf_opt: ?hal.GpuBuf = null;
        var emu_host_opt: ?[]u8 = null;
        var emu_ring_opt: ?[]u8 = null;
        var emu_maps_opt: ?[]u8 = null;

        errdefer {
            if (device) |dev| {
                if (maps_buf_opt) |b| dev.freeMem(b);
                if (host_mirror_opt) |b| dev.freeMem(b);
                if (vram_buf_opt) |b| dev.freeMem(b);
            } else {
                if (emu_maps_opt) |b| allocator.free(b);
                if (emu_ring_opt) |b| allocator.free(b);
                if (emu_host_opt) |b| allocator.free(b);
            }
        }

        if (device) |dev| {
            vram_buf_opt = try dev.allocMem(cfg.dev_idx, ring_total_u, cfg.vram_kind);
            host_mirror_opt = try dev.allocMem(cfg.dev_idx, host_total_u, .host_gpu_cached);
            maps_buf_opt = try dev.allocMem(cfg.dev_idx, maps_total_u, cfg.vram_kind);
        } else {
            const hm = try allocator.alloc(u8, host_total_u);
            @memset(hm, 0);
            emu_host_opt = hm;
            const vr = try allocator.alloc(u8, ring_total_u);
            @memset(vr, 0);
            emu_ring_opt = vr;
            const mp = try allocator.alloc(u8, maps_total_u);
            @memset(mp, 0);
            emu_maps_opt = mp;
        }

        var self = SparseKvRing{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .layouts = layouts,
            .sizes = sizes,
            .vram_buf = vram_buf_opt,
            .host_mirror_buf = host_mirror_opt,
            .maps_vram_buf = maps_buf_opt,
            .emu_host_mirror = emu_host_opt,
            .emu_vram_ring = emu_ring_opt,
            .emu_maps = emu_maps_opt,
        };
        try self.resetAll();
        return self;
    }

    pub fn deinit(self: *SparseKvRing) void {
        if (self.device) |dev| {
            if (self.maps_vram_buf) |b| dev.freeMem(b);
            if (self.host_mirror_buf) |b| dev.freeMem(b);
            if (self.vram_buf) |b| dev.freeMem(b);
        } else {
            if (self.emu_maps) |b| self.allocator.free(b);
            if (self.emu_vram_ring) |b| self.allocator.free(b);
            if (self.emu_host_mirror) |b| self.allocator.free(b);
        }
        self.allocator.free(self.layouts);
    }

    pub inline fn ownerCount(self: *const SparseKvRing) usize {
        return self.layouts.len;
    }

    pub inline fn ownerLayout(self: *const SparseKvRing, owner_idx: usize) OwnerLayout {
        return self.layouts[owner_idx];
    }

    pub fn initLayerMapsBytes(
        dst: []u8,
        res_off: usize,
        res_stride: usize,
        n_host_blocks: usize,
        sb_off: usize,
        sb_stride: usize,
        n_ring_slots: usize,
    ) void {
        const res_i32: []i32 = @ptrCast(@alignCast(dst[res_off..][0..res_stride]));
        @memset(res_i32[0..n_host_blocks], -1);
        const sb_i32: []i32 = @ptrCast(@alignCast(dst[sb_off..][0..sb_stride]));
        @memset(sb_i32[0..n_ring_slots], -1);
    }

    pub fn initOwnerMapsBytes(lo: OwnerLayout, owner_maps: []u8) void {
        @memset(owner_maps, 0);
        initLayerMapsBytes(
            owner_maps,
            0,
            lo.res_stride_bytes,
            lo.n_host_blocks,
            lo.slot_block_off - lo.res_off,
            lo.sb_stride_bytes,
            lo.n_ring_slots,
        );
    }

    pub fn ownerMapsTotalBytes(lo: OwnerLayout) usize {
        return (lo.miss_slot_off + lo.ms_stride_bytes) - lo.res_off;
    }

    pub fn resetOwner(self: *SparseKvRing, owner_idx: usize) !void {
        if (owner_idx >= self.layouts.len) return error.InvalidOwnerIndex;
        const lo = self.layouts[owner_idx];
        const span = ownerMapsTotalBytes(lo);
        if (self.device) |dev| {
            const buf = try self.allocator.alloc(u8, span);
            defer self.allocator.free(buf);
            initOwnerMapsBytes(lo, buf);
            try dev.copyH2D(self.maps_vram_buf.?, lo.res_off, buf);
        } else {
            initOwnerMapsBytes(lo, self.emu_maps.?[lo.res_off..][0..span]);
        }
    }

    pub fn resetAll(self: *SparseKvRing) !void {
        const maps_total: usize = @intCast(self.sizes.vram_maps_bytes);
        if (self.device) |dev| {
            const buf = try self.allocator.alloc(u8, maps_total);
            defer self.allocator.free(buf);
            @memset(buf, 0);
            for (self.layouts) |lo| {
                const span = ownerMapsTotalBytes(lo);
                initOwnerMapsBytes(lo, buf[lo.res_off..][0..span]);
            }
            try dev.copyH2D(self.maps_vram_buf.?, 0, buf);
        } else {
            const mp = self.emu_maps.?;
            @memset(mp, 0);
            for (self.layouts) |lo| {
                const span = ownerMapsTotalBytes(lo);
                initOwnerMapsBytes(lo, mp[lo.res_off..][0..span]);
            }
        }
    }

    /// Warm-seed an owner's ring maps with identity mapping `0..prefix_count`
    /// after direct in-ring prefill, advancing the CLOCK hand past the prefix.
    pub fn seedOwnerIdentity(self: *SparseKvRing, owner_idx: usize, prefix_count: usize) !void {
        if (owner_idx >= self.layouts.len) return error.InvalidOwnerIndex;
        const lo = self.layouts[owner_idx];
        const count = @min(prefix_count, @min(lo.n_host_blocks, lo.n_ring_slots));
        const span = ownerMapsTotalBytes(lo);

        const apply = struct {
            fn fill(layout: OwnerLayout, n: usize, dst: []u8) void {
                initOwnerMapsBytes(layout, dst);
                const res_i32: []i32 = @ptrCast(@alignCast(dst[0..layout.res_stride_bytes]));
                const sb_rel = layout.slot_block_off - layout.res_off;
                const sb_i32: []i32 = @ptrCast(@alignCast(dst[sb_rel..][0..layout.sb_stride_bytes]));
                const ctl_rel = layout.ctl_off - layout.res_off;
                const ctl_i32: []i32 = @ptrCast(@alignCast(dst[ctl_rel..][0..layout.ctl_stride_bytes]));
                for (0..n) |i| {
                    res_i32[i] = @intCast(i);
                    sb_i32[i] = @intCast(i);
                }
                ctl_i32[1] = if (n < layout.n_ring_slots) @intCast(n) else 0;
            }
        }.fill;

        if (self.device) |dev| {
            const buf = try self.allocator.alloc(u8, span);
            defer self.allocator.free(buf);
            apply(lo, count, buf);
            try dev.copyH2D(self.maps_vram_buf.?, lo.res_off, buf);
        } else {
            apply(lo, count, self.emu_maps.?[lo.res_off..][0..span]);
        }
    }

    /// Accumulate a single owner/layer `ctl[0..CTL_LEN]` snapshot into `st`.
    /// Matches `kernels/hip/common/hix2_kv_ring.h` verbatim.
    pub fn accumulateCtlStats(st: *Stats, buf: []const i32) void {
        std.debug.assert(buf.len >= 9);
        if (buf[3] != 0) st.any_overflow = true;
        st.total_lookups +|= @intCast(@max(0, buf[4]));
        st.total_hits +|= @intCast(@max(0, buf[5]));
        st.total_misses +|= @intCast(@max(0, buf[6]));
        const u_sz: u32 = @intCast(@max(0, buf[7]));
        if (u_sz > st.max_working_set_blocks) st.max_working_set_blocks = u_sz;
        st.total_placed +|= @intCast(@max(0, buf[8]));
    }

    pub fn snapshotOwnerStats(self: *const SparseKvRing, owner_idx: usize) !Stats {
        if (owner_idx >= self.layouts.len) return error.InvalidOwnerIndex;
        const lo = self.layouts[owner_idx];
        var buf: [CTL_LEN]i32 = @splat(0);
        if (self.device) |dev| {
            try dev.copyD2H(std.mem.sliceAsBytes(&buf), self.maps_vram_buf.?, lo.ctl_off);
        } else {
            const src: []const i32 = @ptrCast(@alignCast(self.emu_maps.?[lo.ctl_off..][0 .. CTL_LEN * @sizeOf(i32)]));
            @memcpy(&buf, src);
        }
        var st = Stats{};
        accumulateCtlStats(&st, &buf);
        return st;
    }

    pub fn snapshotStats(self: *const SparseKvRing) !Stats {
        var st = Stats{};
        for (0..self.layouts.len) |oi| {
            const o = try self.snapshotOwnerStats(oi);
            st.total_lookups +|= o.total_lookups;
            st.total_hits +|= o.total_hits;
            st.total_misses +|= o.total_misses;
            st.total_placed +|= o.total_placed;
            if (o.any_overflow) st.any_overflow = true;
            if (o.max_working_set_blocks > st.max_working_set_blocks) {
                st.max_working_set_blocks = o.max_working_set_blocks;
            }
        }
        return st;
    }

    pub fn hostMirrorBytes(self: *const SparseKvRing) u64 {
        return self.sizes.host_total_bytes;
    }

    pub fn vramRingBytes(self: *const SparseKvRing) u64 {
        return self.sizes.vram_ring_bytes;
    }

    pub fn vramMapsBytes(self: *const SparseKvRing) u64 {
        return self.sizes.vram_maps_bytes;
    }

    pub fn vramTotalBytes(self: *const SparseKvRing) u64 {
        return self.sizes.vram_total_bytes;
    }

    fn hostBaseVa(self: *const SparseKvRing) u64 {
        return if (self.host_mirror_buf) |b| b.va else @intFromPtr(self.emu_host_mirror.?.ptr);
    }

    fn ringBaseVa(self: *const SparseKvRing) u64 {
        return if (self.vram_buf) |b| b.va else @intFromPtr(self.emu_vram_ring.?.ptr);
    }

    fn mapsBaseVa(self: *const SparseKvRing) u64 {
        return if (self.maps_vram_buf) |b| b.va else @intFromPtr(self.emu_maps.?.ptr);
    }

    pub fn hostOwnerVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.hostBaseVa() + @as(u64, self.layouts[owner_idx].host_off);
    }

    pub fn ringOwnerVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.ringBaseVa() + @as(u64, self.layouts[owner_idx].ring_off);
    }

    pub fn resVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layouts[owner_idx].res_off);
    }

    pub fn slotBlockVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layouts[owner_idx].slot_block_off);
    }

    pub fn slotStateVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layouts[owner_idx].slot_state_off);
    }

    pub fn ctlVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layouts[owner_idx].ctl_off);
    }

    pub fn missBlockVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layouts[owner_idx].miss_block_off);
    }

    pub fn missSlotVa(self: *const SparseKvRing, owner_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layouts[owner_idx].miss_slot_off);
    }

    pub fn hostOwnerSlice(self: *SparseKvRing, owner_idx: usize) ?[]u8 {
        const lo = self.layouts[owner_idx];
        const byte_len = lo.n_host_blocks * lo.block_bytes;
        if (self.host_mirror_buf) |hb| {
            if (hb.host_ptr) |hp| return (hp + lo.host_off)[0..byte_len];
            return null;
        }
        return self.emu_host_mirror.?[lo.host_off..][0..byte_len];
    }

    pub fn emuOwnerMaps(self: *SparseKvRing, owner_idx: usize) ?OwnerMapsSlice {
        const mp = self.emu_maps orelse return null;
        const lo = self.layouts[owner_idx];
        return .{
            .res = (@as([*]i32, @ptrCast(@alignCast(mp.ptr + lo.res_off))))[0..lo.n_host_blocks],
            .slot_block = (@as([*]i32, @ptrCast(@alignCast(mp.ptr + lo.slot_block_off))))[0..lo.n_ring_slots],
            .slot_state = (@as([*]i32, @ptrCast(@alignCast(mp.ptr + lo.slot_state_off))))[0 .. lo.n_ring_slots * 2],
            .ctl = (@as([*]i32, @ptrCast(@alignCast(mp.ptr + lo.ctl_off))))[0..CTL_LEN],
            .miss_block = (@as([*]i32, @ptrCast(@alignCast(mp.ptr + lo.miss_block_off))))[0..pow2Ceil(lo.n_ring_slots)],
            .miss_slot = (@as([*]i32, @ptrCast(@alignCast(mp.ptr + lo.miss_slot_off))))[0..lo.n_ring_slots],
        };
    }

    pub fn emuOwnerRingSlice(self: *SparseKvRing, owner_idx: usize) ?[]u8 {
        const vr = self.emu_vram_ring orelse return null;
        const lo = self.layouts[owner_idx];
        return vr[lo.ring_off..][0 .. lo.n_ring_slots * lo.block_bytes];
    }
};

// ===========================================================================
// Pure-Zig Deterministic Serial CLOCK Oracle
// Matches `kernels/hip/common/hix2_kv_ring.h` bit-for-bit.
// ===========================================================================

pub inline fn heatUp(h: i32) i32 {
    return if (h < 0) 1 else if (h < 3) h + 1 else 3;
}

pub inline fn heatDown(h: i32) i32 {
    return if (h > 0) (h >> 1) else 0;
}

pub fn resolveSerialRef(
    allocator: std.mem.Allocator,
    entry_ids_in: []const i32,
    res: []i32,
    slot_block: []i32,
    slot_state: []i32,
    ctl: []i32,
    miss_block: []i32,
    miss_slot: []i32,
) !void {
    const blocks: usize = res.len;
    const slots: usize = slot_block.len;
    std.debug.assert(slot_state.len >= slots * 2);
    std.debug.assert(ctl.len >= CTL_LEN);
    std.debug.assert(miss_block.len >= slots);
    std.debug.assert(miss_slot.len >= slots);

    const raw_epoch: i32 = ctl[0] +% 1;
    const epoch: i32 = if (raw_epoch <= 0) 1 else raw_epoch;
    var hand: usize = if (ctl[1] >= 0 and @as(usize, @intCast(ctl[1])) < slots)
        @intCast(ctl[1])
    else
        0;
    ctl[2] = 0;

    var claims_list = std.ArrayList(i32).empty;
    defer claims_list.deinit(allocator);

    var lookups: i32 = 0;
    var hits: i32 = 0;

    for (entry_ids_in) |b_raw| {
        if (b_raw < 0 or @as(usize, @intCast(b_raw)) >= blocks) continue;
        const b: usize = @intCast(b_raw);
        lookups += 1;
        const s = res[b];
        if (s >= 0 and @as(usize, @intCast(s)) < slots) {
            const su: usize = @intCast(s);
            if (slot_state[su * 2] != epoch) {
                slot_state[su * 2] = epoch;
                slot_state[su * 2 + 1] = heatUp(slot_state[su * 2 + 1]);
                hits += 1;
            }
        } else if (s == -1) {
            res[b] = -2;
            try claims_list.append(allocator, b_raw);
        }
    }

    const claims: usize = claims_list.items.len;
    const want: usize = @min(claims, slots);
    ctl[0] = epoch;
    ctl[4] +|= lookups;
    ctl[5] +|= hits;
    ctl[6] +|= @intCast(claims);
    const u_sz: i32 = hits +| @as(i32, @intCast(claims));
    if (u_sz > ctl[7]) ctl[7] = u_sz;

    if (claims == 0) return;

    std.sort.heap(i32, claims_list.items, {}, std.sort.asc(i32));
    for (0..want) |i| {
        miss_block[i] = claims_list.items[i];
        miss_slot[i] = -1;
    }
    var overflow = false;
    if (claims > want) {
        for (want..claims) |i| {
            const b: usize = @intCast(claims_list.items[i]);
            if (res[b] == -2) res[b] = -1;
        }
        overflow = true;
    }

    var free_left: usize = 0;
    for (0..slots) |s| {
        if (slot_block[s] < 0 and slot_state[s * 2] != epoch) free_left += 1;
    }

    var placed: usize = 0;
    var k: usize = 0;

    // Pass A: identity slot fill when free
    if (free_left > 0 and miss_block[0] < @as(i32, @intCast(slots))) {
        while (k < want and miss_block[k] < @as(i32, @intCast(slots))) : (k += 1) {
            const b_i = miss_block[k];
            const b: usize = @intCast(b_i);
            var victim: ?usize = null;
            if (slot_state[b * 2] != epoch and (slot_block[b] < 0 or slot_block[b] == b_i)) {
                victim = b;
            }
            if (victim == null and free_left > 0) {
                var h = hand;
                for (0..slots) |_| {
                    const s = h;
                    h = if (h + 1 == slots) 0 else h + 1;
                    if (slot_state[s * 2] == epoch) continue;
                    if (slot_block[s] >= 0) continue;
                    victim = s;
                    hand = h;
                    break;
                }
                if (victim == null) free_left = 0;
            }
            if (victim == null) {
                for (0..3 * slots) |_| {
                    const s = hand;
                    hand = if (hand + 1 == slots) 0 else hand + 1;
                    if (slot_state[s * 2] == epoch) continue;
                    const old = slot_block[s];
                    if (old >= 0 and @as(usize, @intCast(old)) < blocks and slot_state[s * 2 + 1] > 0) {
                        slot_state[s * 2 + 1] = heatDown(slot_state[s * 2 + 1]);
                        continue;
                    }
                    victim = s;
                    break;
                }
            }
            const s = victim orelse {
                overflow = true;
                break;
            };
            const old = slot_block[s];
            if (old < 0 and free_left > 0) free_left -= 1;
            if (old >= 0 and @as(usize, @intCast(old)) < blocks) res[@intCast(old)] = -1;
            slot_block[s] = b_i;
            slot_state[s * 2] = epoch;
            slot_state[s * 2 + 1] = heatUp(slot_state[s * 2 + 1]);
            res[b] = @intCast(s);
            miss_slot[k] = @intCast(s);
            placed += 1;
        }
    }

    // Pass B + C: free slots first in hand order, then CLOCK sweep halving heat
    if (!overflow or placed == k) {
        while (k < want) : (k += 1) {
            const b_i = miss_block[k];
            const b: usize = @intCast(b_i);
            var victim: ?usize = null;
            if (free_left > 0) {
                for (0..slots) |_| {
                    const s = hand;
                    hand = if (hand + 1 == slots) 0 else hand + 1;
                    if (slot_state[s * 2] != epoch and slot_block[s] < 0) {
                        victim = s;
                        free_left -= 1;
                        break;
                    }
                }
                if (victim == null) free_left = 0;
            }
            if (victim == null) {
                for (0..3 * slots) |_| {
                    const s = hand;
                    hand = if (hand + 1 == slots) 0 else hand + 1;
                    if (slot_state[s * 2] == epoch) continue;
                    const old = slot_block[s];
                    if (old >= 0 and @as(usize, @intCast(old)) < blocks and slot_state[s * 2 + 1] > 0) {
                        slot_state[s * 2 + 1] = heatDown(slot_state[s * 2 + 1]);
                        continue;
                    }
                    victim = s;
                    break;
                }
            }
            const s = victim orelse {
                overflow = true;
                break;
            };
            const old = slot_block[s];
            if (old >= 0 and @as(usize, @intCast(old)) < blocks) res[@intCast(old)] = -1;
            slot_block[s] = b_i;
            slot_state[s * 2] = epoch;
            slot_state[s * 2 + 1] = heatUp(slot_state[s * 2 + 1]);
            res[b] = @intCast(s);
            miss_slot[k] = @intCast(s);
            placed += 1;
        }
    }

    if (overflow or placed < claims) {
        for (placed..want) |ki| {
            const b_i = miss_block[ki];
            if (b_i >= 0 and @as(usize, @intCast(b_i)) < blocks) {
                const bu: usize = @intCast(b_i);
                if (res[bu] == -2) res[bu] = -1;
            }
        }
        ctl[3] = 1;
    }
    ctl[1] = @intCast(hand);
    ctl[2] = @intCast(placed);
    ctl[8] +|= @intCast(placed);
}

// ===========================================================================
// Unit Tests
// ===========================================================================

test "sparse_kv_ring heterogeneous [cap/2, cap/2, cap/2, cap/1] layout and alignment" {
    const alloc = std.testing.allocator;
    const owners = [_]OwnerSpec{
        .{ .n_host_blocks = 131_080, .n_ring_slots = 2048, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 131_080, .n_ring_slots = 2048, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 131_080, .n_ring_slots = 2048, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 262_152, .n_ring_slots = 4096, .block_bytes = 1024, .ratio = 1 },
    };

    const built = try buildOwnerLayouts(alloc, &owners);
    defer alloc.free(built.layouts);

    try std.testing.expectEqual(@as(usize, 4), built.layouts.len);
    try std.testing.expect(built.sizes.host_total_bytes > built.sizes.vram_total_bytes);

    for (built.layouts, 0..) |lo, i| {
        try std.testing.expectEqual(@as(usize, 0), lo.host_off % 4096);
        try std.testing.expectEqual(@as(usize, 0), lo.ring_off % 4096);
        try std.testing.expectEqual(@as(usize, 0), lo.res_off % 256);
        try std.testing.expectEqual(@as(usize, 0), lo.slot_block_off % 256);
        try std.testing.expectEqual(@as(usize, 0), lo.slot_state_off % 256);
        try std.testing.expectEqual(@as(usize, 0), lo.ctl_off % 256);
        try std.testing.expectEqual(@as(usize, 0), lo.miss_block_off % 256);
        try std.testing.expectEqual(@as(usize, 0), lo.miss_slot_off % 256);
        if (i > 0) {
            const prev = built.layouts[i - 1];
            try std.testing.expect(lo.host_off >= prev.host_off + prev.host_stride_bytes);
            try std.testing.expect(lo.ring_off >= prev.ring_off + prev.ring_stride_bytes);
            try std.testing.expect(lo.res_off >= prev.miss_slot_off + prev.ms_stride_bytes);
        }
    }
    // Owner 3 has roughly 2x the host & ring bytes of owner 0.
    try std.testing.expect(built.layouts[3].host_stride_bytes > built.layouts[0].host_stride_bytes);
    try std.testing.expectEqual(built.layouts[0].ring_stride_bytes * 2, built.layouts[3].ring_stride_bytes);

    const sizes = try computePoolSizes(&owners);
    try std.testing.expectEqual(built.sizes, sizes);
}

test "sparse_kv_ring rejects invalid specs and non-16B block alignment" {
    try std.testing.expectError(error.InvalidSparseKvRingConfig, computePoolSizes(&.{}));
    try std.testing.expectError(error.InvalidSparseKvRingConfig, computePoolSizes(&.{
        .{ .n_host_blocks = 0, .n_ring_slots = 8, .block_bytes = 1024 },
    }));
    try std.testing.expectError(error.InvalidSparseKvRingConfig, computePoolSizes(&.{
        .{ .n_host_blocks = 16, .n_ring_slots = 0, .block_bytes = 1024 },
    }));
    try std.testing.expectError(error.InvalidSparseKvRingConfig, computePoolSizes(&.{
        .{ .n_host_blocks = 16, .n_ring_slots = 8, .block_bytes = 1030 },
    }));
}

test "sparse_kv_ring rejects Metal unified memory target" {
    const MockMetal = struct {
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, b: hal.GpuBuf) hal.Error!u64 {
            return b.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.Unsupported;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.Unsupported;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 32;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return hal.METAL_GFX_TARGET;
        }
        fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}

        const vtable = hal.DeviceHAL.VTable{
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
            .beginGraphCapture = beginGraph,
            .endGraphCapture = endGraph,
            .replayGraph = replayGraph,
        };
    };

    var dummy: u8 = 0;
    const dev = hal.DeviceHAL{ .ctx = &dummy, .vtable = &MockMetal.vtable };
    const res = SparseKvRing.init(std.testing.allocator, dev, &.{
        .{ .n_host_blocks = 32, .n_ring_slots = 8, .block_bytes = 1024 },
    }, .{ .skip_mem_available_check = true });
    try std.testing.expectError(error.UnsupportedOnUnifiedMemory, res);
}

test "sparse_kv_ring host-emulated heterogeneous owners, isolation, seeding, and stats" {
    const alloc = std.testing.allocator;
    const owners = [_]OwnerSpec{
        .{ .n_host_blocks = 32, .n_ring_slots = 6, .block_bytes = 1024, .ratio = 2 }, // non-pow2 ring
        .{ .n_host_blocks = 64, .n_ring_slots = 12, .block_bytes = 1024, .ratio = 1 },
    };
    var ring = try SparseKvRing.init(alloc, null, &owners, .{});
    defer ring.deinit();

    try std.testing.expectEqual(@as(usize, 2), ring.ownerCount());
    // miss_block must cover pow2Ceil(n_ring_slots)
    try std.testing.expectEqual(@as(usize, 8), ring.emuOwnerMaps(0).?.miss_block.len);
    try std.testing.expectEqual(@as(usize, 16), ring.emuOwnerMaps(1).?.miss_block.len);

    // Seed owner 0 prefix (0..4) and resolve -> 100% hits, 0 misses.
    try ring.seedOwnerIdentity(0, 4);
    const m0 = ring.emuOwnerMaps(0).?;
    try std.testing.expectEqual(@as(i32, 4), m0.ctl[1]);
    try resolveSerialRef(alloc, &.{ 0, 1, 2, 3, 2, 0 }, m0.res, m0.slot_block, m0.slot_state, m0.ctl, m0.miss_block, m0.miss_slot);
    try std.testing.expectEqual(@as(i32, 4), m0.ctl[5]);
    try std.testing.expectEqual(@as(i32, 0), m0.ctl[6]);
    try std.testing.expectEqual(@as(i32, 6), m0.ctl[4]);

    // Resolve misses on owner 1 -> must not perturb owner 0.
    const m1 = ring.emuOwnerMaps(1).?;
    try resolveSerialRef(alloc, &.{ 10, 20, 30, 10 }, m1.res, m1.slot_block, m1.slot_state, m1.ctl, m1.miss_block, m1.miss_slot);
    try std.testing.expectEqual(@as(i32, 3), m1.ctl[2]);
    try std.testing.expectEqual(@as(i32, 0), m1.ctl[5]);
    try std.testing.expectEqual(@as(i32, 3), m1.ctl[6]);

    // Resetting owner 1 leaves owner 0 intact.
    try ring.resetOwner(1);
    const st0 = try ring.snapshotOwnerStats(0);
    const st1 = try ring.snapshotOwnerStats(1);
    const tot = try ring.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st0.total_hits);
    try std.testing.expectEqual(@as(u64, 0), st1.total_misses);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), tot.hitRate(), 1e-12);
    try std.testing.expect(!tot.any_overflow);
}

test "sparse_kv_ring CLOCK serial oracle: identity, heat decay, overflow, wraparound" {
    const alloc = std.testing.allocator;
    const n_blocks: usize = 64;
    const n_slots: usize = 6; // non-pow2 stress test

    const res = try alloc.alloc(i32, n_blocks);
    defer alloc.free(res);
    @memset(res, -1);
    const sb = try alloc.alloc(i32, n_slots);
    defer alloc.free(sb);
    @memset(sb, -1);
    const ss = try alloc.alloc(i32, n_slots * 2);
    defer alloc.free(ss);
    @memset(ss, 0);
    var ctl: [CTL_LEN]i32 = @splat(0);
    const mb = try alloc.alloc(i32, pow2Ceil(n_slots));
    defer alloc.free(mb);
    const ms = try alloc.alloc(i32, n_slots);
    defer alloc.free(ms);

    // Epoch 1: Pass A identity fill for {0, 3, 5}; ignore OOB/negative entries.
    try resolveSerialRef(alloc, &.{ -1, 5, 64, 0, 3, 5, 999 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 3), ctl[2]);
    try std.testing.expectEqual(@as(i32, 0), res[0]);
    try std.testing.expectEqual(@as(i32, 3), res[3]);
    try std.testing.expectEqual(@as(i32, 5), res[5]);
    try std.testing.expectEqual(@as(i32, 4), ctl[4]); // 4 in-bounds probes
    try std.testing.expectEqual(@as(i32, 0), ctl[3]);

    // Epoch 2: Fill remaining 3 free slots with {10, 11, 12} while heating 0 twice.
    try resolveSerialRef(alloc, &.{ 0, 0, 10, 11, 12 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 3), ctl[2]);
    try std.testing.expectEqual(@as(i32, 0), res[0]);
    try std.testing.expectEqual(@as(i32, 2), ss[0 * 2 + 1]); // deduplicated to 1 heatUp
    try std.testing.expectEqual(@as(i32, 1), ctl[5]); // 1 deduplicated hit
    try std.testing.expectEqual(@as(i32, 0), ctl[3]);

    // Epoch 3: Saturate heat on slot 0 to 3.
    try resolveSerialRef(alloc, &.{0}, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 3), ss[0 * 2 + 1]);
    try std.testing.expectEqual(@as(i32, 0), ctl[2]);

    // Epoch 4: Evict 1 slot while 0 is stamped in epoch 4 (protected) and other slots have heat 1.
    try resolveSerialRef(alloc, &.{ 0, 20 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 1), ctl[2]);
    try std.testing.expectEqual(@as(i32, 0), res[0]);
    try std.testing.expect(res[20] >= 0);
    try std.testing.expectEqual(@as(i32, 0), ctl[3]);

    // Check heatDown contract: 3 -> 1 -> 0.
    try std.testing.expectEqual(@as(i32, 1), heatDown(3));
    try std.testing.expectEqual(@as(i32, 0), heatDown(1));
    try std.testing.expectEqual(@as(i32, 3), heatUp(3));
    try std.testing.expectEqual(@as(i32, 1), heatUp(-5));

    // Epoch 5: Overflow (> n_slots distinct misses) latches ctl[3] = 1 and leaves zero -2 entries.
    try resolveSerialRef(alloc, &.{ 30, 31, 32, 33, 34, 35, 36 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 1), ctl[3]);
    for (res) |rv| try std.testing.expect(rv != -2);

    // Epoch wraparound: maxInt(i32) -> wraps cleanly to 1 (never negative).
    ctl[0] = std.math.maxInt(i32);
    try resolveSerialRef(alloc, &.{30}, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 1), ctl[0]);
}

test "sparse_kv_ring accumulateCtlStats and initLayerMapsBytes" {
    var st = Stats{};
    const c1 = [_]i32{ 1, 2, 3, 0, 10, 6, 4, 10, 4, 0, 0, 0, 0, 0, 0, 0 };
    const c2 = [_]i32{ 2, 0, 1, 1, -5, 3, 2, 14, 1, 0, 0, 0, 0, 0, 0, 0 };
    SparseKvRing.accumulateCtlStats(&st, &c1);
    SparseKvRing.accumulateCtlStats(&st, &c2);
    try std.testing.expectEqual(@as(u64, 10), st.total_lookups);
    try std.testing.expectEqual(@as(u64, 9), st.total_hits);
    try std.testing.expectEqual(@as(u64, 6), st.total_misses);
    try std.testing.expectEqual(@as(u64, 5), st.total_placed);
    try std.testing.expectEqual(@as(u32, 14), st.max_working_set_blocks);
    try std.testing.expect(st.any_overflow);
    try std.testing.expectApproxEqAbs(@as(f64, 9.0 / 15.0), st.hitRate(), 1e-12);

    var buf: [512]u8 align(4) = @splat(0);
    SparseKvRing.initLayerMapsBytes(&buf, 0, 256, 5, 256, 256, 3);
    const res: []const i32 = @ptrCast(@alignCast(buf[0..256]));
    const sb: []const i32 = @ptrCast(@alignCast(buf[256..512]));
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, -1, -1, -1 }, res[0..5]);
    try std.testing.expectEqual(@as(i32, 0), res[5]);
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, -1 }, sb[0..3]);
    try std.testing.expectEqual(@as(i32, 0), sb[3]);
}
