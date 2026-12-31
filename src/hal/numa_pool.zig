//! Linux NUMA-aware hugepage host-RAM expert-slab allocator.
//!
//! Backs large offloaded MoE expert pools on dual-socket hosts (e.g., slot A on
//! NUMA node 0, slot B on NUMA node 1) using:
//!   1. `mmap(MAP_ANONYMOUS | MAP_PRIVATE | MAP_HUGETLB)` (2 MiB hugepages)
//!   2. Graceful fallback to `mmap` + `madvise(MADV_HUGEPAGE)` (THP 2 MiB)
//!   3. Graceful fallback to 4 KiB anonymous `mmap`
//!   4. Raw Linux `mbind(2)` syscall (`MPOL_BIND` targeting `preferred_node`,
//!      with automatic `MPOL_INTERLEAVE` fallback when free bytes < request
//!      or when strict binding fails).
//!
//! On macOS / non-Linux targets, provides a portable page-aligned allocation
//! stub returning `.portable_aligned` so host unit tests run everywhere.
//!
//! Consumes plain `(preferred_node: ?u16, fallback_interleave: bool, bytes: usize)`
//! matching PR #510's `RamPoolLocalityPlan` contract without importing
//! `src/mem/moe_prefetch_policy.zig`. Zero new `HIX2_*` env vars.

const std = @import("std");
const builtin = @import("builtin");

const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else void;

pub const PAGE_4K_BYTES: usize = 4096;
pub const HUGEPAGE_2M_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_NUMA_NODES: usize = 64;

/// Linux `mempolicy.h` constants for raw `mbind(2)` syscalls.
pub const MPOL_DEFAULT: c_int = 0;
pub const MPOL_PREFERRED: c_int = 1;
pub const MPOL_BIND: c_int = 2;
pub const MPOL_INTERLEAVE: c_int = 3;
pub const MPOL_MF_MOVE: c_uint = 1 << 1;

pub const BackingTier = enum(u8) {
    /// Explicit Linux `MAP_HUGETLB` (2 MiB) anonymous mapping.
    hugetlb_2m,
    /// Anonymous mapping with `MADV_HUGEPAGE` transparent hugepage hint.
    thp_madvise_2m,
    /// Standard 4 KiB anonymous `mmap` fallback.
    page_4k,
    /// Portable aligned heap allocation on non-Linux hosts.
    portable_aligned,
};

pub const BindPolicy = enum(u8) {
    /// No NUMA policy applied (single-node / non-Linux / unspecified node).
    none,
    /// Bound strictly to `preferred_node` via `MPOL_BIND`.
    bind_node,
    /// Explicitly interleaved across nodes via `MPOL_INTERLEAVE`.
    interleave_all,
    /// Fell back from `MPOL_BIND` to `MPOL_INTERLEAVE` due to capacity or kernel rejection.
    interleave_fallback,
};

pub const AllocationPlan = struct {
    preferred_node: ?u16,
    requested_bytes: usize,
    mapped_bytes_2m: usize,
    mapped_bytes_4k: usize,
    try_hugetlb: bool,
    desired_policy: BindPolicy,
    interleaved_due_to_pressure: bool,
};

pub const AllocOpts = struct {
    try_hugetlb: bool = true,
    /// Optional probed free bytes on `preferred_node`. When smaller than the
    /// rounded allocation size and `fallback_interleave` is true, skips strict
    /// `MPOL_BIND` and plans `MPOL_INTERLEAVE` directly (preventing OOM/thrash).
    node_free_bytes: ?u64 = null,
    /// Bitmask of nodes for `MPOL_INTERLEAVE` (`0` => all online nodes / kernel default).
    interleave_nodemask: u64 = 0,
    /// Number of bits valid in `interleave_nodemask` / `preferred_node` mask (1..64).
    max_nodes: u16 = MAX_NUMA_NODES,
    /// Attempt exact-range `mlock(2)` on non-hugetlb Linux mappings so reclaim/compaction
    /// cannot trigger KFD queue eviction bursts. Fails gracefully (`mlocked = false`) when
    /// `RLIMIT_MEMLOCK` or seccomp denies locking.
    try_mlock: bool = true,
};

pub const Error = error{
    InvalidSize,
    InvalidNumaNode,
    SizeOverflow,
    MappingFailed,
    OutOfMemory,
};

pub const NumaSlab = struct {
    ptr: [*]align(PAGE_4K_BYTES) u8,
    /// Requested usable length in bytes (`<= mapped_len`).
    len: usize,
    /// Actual rounded length of the underlying mapping/allocation.
    mapped_len: usize,
    backing: BackingTier,
    bind_policy: BindPolicy,
    bound_node: ?u16,
    /// True iff `mlock(2)` succeeded on `[ptr, ptr + mapped_len)` (or always false on non-Linux / hugetlb).
    mlocked: bool = false,
    /// Non-null only for `.portable_aligned` allocations backed by a Zig allocator.
    allocator: ?std.mem.Allocator = null,

    pub fn slice(self: *NumaSlab) []align(PAGE_4K_BYTES) u8 {
        return self.ptr[0..self.len];
    }

    pub fn constSlice(self: *const NumaSlab) []align(PAGE_4K_BYTES) const u8 {
        return self.ptr[0..self.len];
    }

    pub fn mappedSlice(self: *NumaSlab) []align(PAGE_4K_BYTES) u8 {
        return self.ptr[0..self.mapped_len];
    }

    pub fn isHugepageBacked(self: *const NumaSlab) bool {
        return self.backing == .hugetlb_2m or self.backing == .thp_madvise_2m;
    }

    pub fn deinit(self: *NumaSlab) void {
        if (self.mapped_len == 0) return;
        if (self.allocator) |a| {
            a.free(self.ptr[0..self.mapped_len]);
        } else if (comptime is_linux) {
            if (self.mlocked) tryMunlockRange(self.ptr, self.mapped_len);
            _ = linux.munmap(self.ptr, self.mapped_len);
        }
        self.len = 0;
        self.mapped_len = 0;
        self.mlocked = false;
        self.allocator = null;
    }
};

pub const MlockStatus = enum {
    locked,
    skipped_null,
    skipped_empty,
    skipped_overflow,
    skipped_unsupported,
    denied_limit_or_perm,
    failed_errno,
};

pub const MlockSpan = struct {
    start: usize,
    len: usize,
};

pub const MlockResult = struct {
    ok: bool = false,
    status: MlockStatus = .skipped_unsupported,
    locked_bytes: usize = 0,
    err_code: u16 = 0,
};

/// Overflow-safe page-aligned `[start, start + len)` covering `[addr, addr + len)`.
/// Returns `null` for null/empty ranges, non-power-of-two page sizes, or address overflow.
pub fn pageAlignedMlockSpan(addr: usize, len: usize, page_size: usize) ?MlockSpan {
    if (addr == 0 or len == 0 or page_size == 0 or !std.math.isPowerOfTwo(page_size)) return null;
    const mask = page_size - 1;
    const start = addr & ~mask;
    const raw_end = std.math.add(usize, addr, len) catch return null;
    const end = std.math.add(usize, raw_end, mask) catch return null;
    const aligned_end = end & ~mask;
    if (aligned_end <= start) return null;
    return .{ .start = start, .len = aligned_end - start };
}

/// Canonical targeted `mlock(2)` helper for pinned host PLE, Engram, host_embed, and KV mirrors.
/// Gracefully reports `RLIMIT_MEMLOCK` / permission / unsupported-OS status without failing startup.
pub fn tryMlockRegion(ptr: ?*const anyopaque, len: usize) MlockResult {
    const addr = if (ptr) |p| @intFromPtr(p) else return .{ .status = .skipped_null };
    if (len == 0) return .{ .status = .skipped_empty };
    const span = pageAlignedMlockSpan(addr, len, PAGE_4K_BYTES) orelse return .{ .status = .skipped_overflow };
    if (comptime !is_linux) return .{ .status = .skipped_unsupported };
    const rc = linux.syscall2(.mlock, span.start, span.len);
    const e = linux.errno(rc);
    if (e == .SUCCESS) {
        return .{ .ok = true, .status = .locked, .locked_bytes = span.len };
    }
    const status: MlockStatus = switch (e) {
        .PERM, .NOMEM => .denied_limit_or_perm,
        else => .failed_errno,
    };
    return .{ .status = status, .err_code = @intCast(@backingInt(e)) };
}

/// Releases a region previously locked with `tryMlockRegion`.
pub fn tryMunlockRegion(ptr: ?*const anyopaque, len: usize) void {
    const addr = if (ptr) |p| @intFromPtr(p) else return;
    const span = pageAlignedMlockSpan(addr, len, PAGE_4K_BYTES) orelse return;
    if (comptime !is_linux) return;
    _ = linux.syscall2(.munlock, span.start, span.len);
}

/// Formats a concise graceful warning when `tryMlockRegion` could not pin a host region.
pub fn formatMlockWarning(buf: []u8, label: []const u8, res: MlockResult, rlimit_cur: u64) []const u8 {
    if (res.ok) return "";
    if (rlimit_cur == std.math.maxInt(u64)) {
        return std.fmt.bufPrint(buf, "[WARN] {s} mlock skipped ({s}, errno={d}, RLIMIT_MEMLOCK=unlimited)", .{
            label, @tagName(res.status), res.err_code,
        }) catch "[WARN] mlock skipped";
    }
    return std.fmt.bufPrint(buf, "[WARN] {s} mlock skipped ({s}, errno={d}, RLIMIT_MEMLOCK={d}B)", .{
        label, @tagName(res.status), res.err_code, rlimit_cur,
    }) catch "[WARN] mlock skipped";
}

/// Attempts Linux `mlock(2)` on the exact page-aligned range `[ptr, ptr + len)`.
/// Thin wrapper over `tryMlockRegion`; returns `false` on non-Linux or when denied.
pub fn tryMlockRange(ptr: [*]align(PAGE_4K_BYTES) u8, len: usize) bool {
    return tryMlockRegion(ptr, len).ok;
}

/// Releases a range previously locked with `tryMlockRange`.
pub fn tryMunlockRange(ptr: [*]align(PAGE_4K_BYTES) u8, len: usize) void {
    tryMunlockRegion(ptr, len);
}

pub fn alignUp(bytes: usize, alignment: usize) Error!usize {
    if (bytes == 0) return error.InvalidSize;
    std.debug.assert(std.math.isPowerOfTwo(alignment));
    const rem = bytes & (alignment - 1);
    if (rem == 0) return bytes;
    const add = alignment - rem;
    return std.math.add(usize, bytes, add) catch return error.SizeOverflow;
}

/// Pure planning function matching the `(preferred_node, fallback_interleave, bytes)`
/// contract so NUMA binding and hugepage rounding can be verified on every host OS.
pub fn planAllocation(
    preferred_node: ?u16,
    fallback_interleave: bool,
    bytes: usize,
    opts: AllocOpts,
) Error!AllocationPlan {
    if (bytes == 0) return error.InvalidSize;
    if (preferred_node) |nid| {
        if (nid >= MAX_NUMA_NODES) return error.InvalidNumaNode;
    }
    const mapped_2m = try alignUp(bytes, HUGEPAGE_2M_BYTES);
    const mapped_4k = try alignUp(bytes, PAGE_4K_BYTES);

    var desired: BindPolicy = .none;
    var pressure = false;

    if (preferred_node) |_| {
        const needed: u64 = if (opts.try_hugetlb) mapped_2m else mapped_4k;
        if (opts.node_free_bytes) |free_b| {
            if (free_b < needed) {
                if (fallback_interleave) {
                    desired = .interleave_fallback;
                    pressure = true;
                } else {
                    desired = .bind_node;
                }
            } else {
                desired = .bind_node;
            }
        } else {
            desired = .bind_node;
        }
    } else if (fallback_interleave and opts.interleave_nodemask != 0) {
        desired = .interleave_all;
    }

    return .{
        .preferred_node = preferred_node,
        .requested_bytes = bytes,
        .mapped_bytes_2m = mapped_2m,
        .mapped_bytes_4k = mapped_4k,
        .try_hugetlb = opts.try_hugetlb,
        .desired_policy = desired,
        .interleaved_due_to_pressure = pressure,
    };
}

/// Allocates a host-RAM expert slab honoring `(preferred_node, fallback_interleave, bytes)`.
/// Matches PR #510's `RamPoolLocalityPlan` fields directly with zero cross-module dependency.
pub fn alloc(
    allocator: std.mem.Allocator,
    preferred_node: ?u16,
    fallback_interleave: bool,
    bytes: usize,
) Error!NumaSlab {
    return allocWithOpts(allocator, preferred_node, fallback_interleave, bytes, .{});
}

pub fn allocWithOpts(
    allocator: std.mem.Allocator,
    preferred_node: ?u16,
    fallback_interleave: bool,
    bytes: usize,
    opts: AllocOpts,
) Error!NumaSlab {
    const plan = try planAllocation(preferred_node, fallback_interleave, bytes, opts);

    if (comptime !is_linux) {
        const buf = allocator.alignedAlloc(u8, .fromByteUnits(PAGE_4K_BYTES), plan.mapped_bytes_4k) catch {
            return error.OutOfMemory;
        };
        return .{
            .ptr = buf.ptr,
            .len = plan.requested_bytes,
            .mapped_len = plan.mapped_bytes_4k,
            .backing = .portable_aligned,
            .bind_policy = if (plan.interleaved_due_to_pressure) .interleave_fallback else .none,
            .bound_node = if (plan.desired_policy == .bind_node) plan.preferred_node else null,
            .allocator = allocator,
        };
    } else {
        // 1. Explicit MAP_HUGETLB (2 MiB) when requested.
        var backing: BackingTier = .page_4k;
        var mapped_len: usize = plan.mapped_bytes_4k;
        var raw_ptr: ?[*]align(PAGE_4K_BYTES) u8 = null;

        if (plan.try_hugetlb) {
            const flags: linux.MAP = .{
                .TYPE = .PRIVATE,
                .ANONYMOUS = true,
                .HUGETLB = true,
            };
            const rc = linux.mmap(null, plan.mapped_bytes_2m, .{ .READ = true, .WRITE = true }, flags, -1, 0);
            if (linux.errno(rc) == .SUCCESS) {
                raw_ptr = @ptrFromInt(rc);
                mapped_len = plan.mapped_bytes_2m;
                backing = .hugetlb_2m;
            }
        }

        // 2. Fallback: anonymous mapping + MADV_HUGEPAGE (THP 2 MiB), else plain 4 KiB.
        if (raw_ptr == null) {
            const flags: linux.MAP = .{
                .TYPE = .PRIVATE,
                .ANONYMOUS = true,
            };
            const rc = linux.mmap(null, plan.mapped_bytes_4k, .{ .READ = true, .WRITE = true }, flags, -1, 0);
            if (linux.errno(rc) != .SUCCESS) {
                return error.MappingFailed;
            }
            const p: [*]align(PAGE_4K_BYTES) u8 = @ptrFromInt(rc);
            raw_ptr = p;
            mapped_len = plan.mapped_bytes_4k;
            const adv_rc = linux.madvise(p, mapped_len, linux.MADV.HUGEPAGE);
            backing = if (linux.errno(adv_rc) == .SUCCESS) .thp_madvise_2m else .page_4k;
        }

        const ptr = raw_ptr.?;
        errdefer _ = linux.munmap(ptr, mapped_len);

        const bind_res = applyLinuxNumaBind(ptr, mapped_len, plan, fallback_interleave, opts);
        // `MAP_HUGETLB` pages are already unswappable/uncompactable; lock exact range on THP/4K slabs.
        const mlocked = opts.try_mlock and backing != .hugetlb_2m and tryMlockRange(ptr, mapped_len);

        return .{
            .ptr = ptr,
            .len = plan.requested_bytes,
            .mapped_len = mapped_len,
            .backing = backing,
            .bind_policy = bind_res.policy,
            .bound_node = bind_res.bound_node,
            .mlocked = mlocked,
            .allocator = null,
        };
    }
}

const BindResult = struct {
    policy: BindPolicy,
    bound_node: ?u16,
};

const BITS_PER_ULONG: usize = @bitSizeOf(c_ulong);
/// Backing word count for `mbind(2)` nodemasks with one trailing zero sentinel word
/// so `maxnode = max_n + 1` (up to `MAX_NUMA_NODES + 1`) is always strictly within
/// the initialized bit capacity of the buffer on both 32-bit and 64-bit Linux.
const NODEMASK_WORDS: usize = (MAX_NUMA_NODES / BITS_PER_ULONG) + 1;

const NodeMaskBuf = struct {
    words: [NODEMASK_WORDS]c_ulong = @splat(0),
    maxnode: c_ulong,
};

fn buildNodeMaskBuf(max_nodes: u16, raw_mask: u64) NodeMaskBuf {
    const max_n: u16 = @min(@max(max_nodes, 1), MAX_NUMA_NODES);
    const valid_mask: u64 = if (max_n >= 64) raw_mask else raw_mask & ((@as(u64, 1) << @intCast(max_n)) - 1);
    var buf = NodeMaskBuf{
        .words = @splat(0),
        // Linux `mbind` defines `maxnode` as `highest_bit + 1` (up to 65 for nodes 0..63).
        // `NODEMASK_WORDS * BITS_PER_ULONG` is strictly >= `max_n + 1`, with zeroed tail bits.
        .maxnode = @intCast(@as(usize, max_n) + 1),
    };
    comptime std.debug.assert(NODEMASK_WORDS * BITS_PER_ULONG >= MAX_NUMA_NODES + 1);
    if (comptime BITS_PER_ULONG >= 64) {
        buf.words[0] = @intCast(valid_mask);
    } else {
        var rem = valid_mask;
        for (0..NODEMASK_WORDS) |i| {
            buf.words[i] = @truncate(rem);
            rem >>= BITS_PER_ULONG;
        }
    }
    return buf;
}

fn rawMbind(
    addr: usize,
    len: usize,
    mode: c_int,
    nodemask_ptr: ?*const c_ulong,
    maxnode: c_ulong,
    flags: c_uint,
) usize {
    if (comptime !is_linux) return 0;
    const nm_arg: usize = if (nodemask_ptr) |p| @intFromPtr(p) else 0;
    return linux.syscall6(
        .mbind,
        addr,
        len,
        @bitCast(@as(isize, mode)),
        nm_arg,
        @intCast(maxnode),
        @intCast(flags),
    );
}

fn applyLinuxNumaBind(
    ptr: [*]align(PAGE_4K_BYTES) u8,
    mapped_len: usize,
    plan: AllocationPlan,
    fallback_interleave: bool,
    opts: AllocOpts,
) BindResult {
    if (comptime !is_linux) return .{ .policy = .none, .bound_node = null };
    const addr = @intFromPtr(ptr);
    const il_bits: u64 = if (opts.interleave_nodemask != 0)
        opts.interleave_nodemask
    else
        std.math.maxInt(u64);

    switch (plan.desired_policy) {
        .none => return .{ .policy = .none, .bound_node = null },
        .bind_node => {
            const nid = plan.preferred_node orelse return .{ .policy = .none, .bound_node = null };
            const node_mask = buildNodeMaskBuf(opts.max_nodes, @as(u64, 1) << @intCast(nid));
            const rc = rawMbind(addr, mapped_len, MPOL_BIND, &node_mask.words[0], node_mask.maxnode, 0);
            if (linux.errno(rc) == .SUCCESS) {
                return .{ .policy = .bind_node, .bound_node = nid };
            }
            if (fallback_interleave) {
                const il_mask = buildNodeMaskBuf(opts.max_nodes, il_bits);
                const rc2 = rawMbind(addr, mapped_len, MPOL_INTERLEAVE, &il_mask.words[0], il_mask.maxnode, 0);
                if (linux.errno(rc2) == .SUCCESS) {
                    return .{ .policy = .interleave_fallback, .bound_node = null };
                }
            }
            return .{ .policy = .none, .bound_node = null };
        },
        .interleave_all, .interleave_fallback => {
            const il_mask = buildNodeMaskBuf(opts.max_nodes, il_bits);
            const rc = rawMbind(addr, mapped_len, MPOL_INTERLEAVE, &il_mask.words[0], il_mask.maxnode, 0);
            if (linux.errno(rc) == .SUCCESS) {
                return .{
                    .policy = plan.desired_policy,
                    .bound_node = null,
                };
            }
            return .{ .policy = .none, .bound_node = null };
        },
    }
}

// ===========================================================================
// Host Unit Tests
// ===========================================================================

test "planAllocation handles node binding, interleave fallback on capacity pressure, and validation" {
    try std.testing.expectError(error.InvalidSize, planAllocation(0, true, 0, .{}));
    try std.testing.expectError(error.InvalidNumaNode, planAllocation(MAX_NUMA_NODES, true, 4096, .{}));

    // Fits comfortably on node 1 -> strict MPOL_BIND planned.
    const p_bind = try planAllocation(1, true, 3 * 1024 * 1024, .{
        .try_hugetlb = true,
        .node_free_bytes = 64 * 1024 * 1024,
    });
    try std.testing.expectEqual(@as(?u16, 1), p_bind.preferred_node);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), p_bind.mapped_bytes_2m);
    try std.testing.expectEqual(BindPolicy.bind_node, p_bind.desired_policy);
    try std.testing.expect(!p_bind.interleaved_due_to_pressure);

    // Node 0 free bytes < rounded 2 MiB request -> automatic MPOL_INTERLEAVE fallback.
    const p_fb = try planAllocation(0, true, 3 * 1024 * 1024, .{
        .try_hugetlb = true,
        .node_free_bytes = 2 * 1024 * 1024,
    });
    try std.testing.expectEqual(BindPolicy.interleave_fallback, p_fb.desired_policy);
    try std.testing.expect(p_fb.interleaved_due_to_pressure);

    // No fallback allowed -> stays bind_node.
    const p_strict = try planAllocation(0, false, 3 * 1024 * 1024, .{
        .try_hugetlb = true,
        .node_free_bytes = 1 * 1024 * 1024,
    });
    try std.testing.expectEqual(BindPolicy.bind_node, p_strict.desired_policy);
    try std.testing.expect(!p_strict.interleaved_due_to_pressure);

    // Unspecified node + explicit interleave mask -> interleave_all.
    const p_il = try planAllocation(null, true, 8192, .{
        .interleave_nodemask = 0b11,
    });
    try std.testing.expectEqual(BindPolicy.interleave_all, p_il.desired_policy);
}

test "numa_pool alloc/deinit aligns to 4 KiB and preserves requested slice bounds" {
    const allocator = std.testing.allocator;
    var slab = try alloc(allocator, 0, true, 5000);
    defer slab.deinit();

    try std.testing.expect((@intFromPtr(slab.ptr) & (PAGE_4K_BYTES - 1)) == 0);
    try std.testing.expectEqual(@as(usize, 5000), slab.len);
    try std.testing.expect(slab.mapped_len >= 5000);

    @memset(slab.slice(), 0x5A);
    try std.testing.expectEqual(@as(u8, 0x5A), slab.constSlice()[0]);
    try std.testing.expectEqual(@as(u8, 0x5A), slab.constSlice()[4999]);

    // Second deinit is a safe no-op.
    slab.deinit();
    slab.deinit();
}

test "numa_pool allocWithOpts marks interleave fallback under tight node_free_bytes" {
    const allocator = std.testing.allocator;
    const opts = AllocOpts{
        .try_hugetlb = true,
        .node_free_bytes = 1024 * 1024,
    };
    const plan = try planAllocation(0, true, 4 * 1024 * 1024, opts);
    try std.testing.expectEqual(BindPolicy.interleave_fallback, plan.desired_policy);
    try std.testing.expect(plan.interleaved_due_to_pressure);

    var slab = try allocWithOpts(allocator, 0, true, 4 * 1024 * 1024, opts);
    defer slab.deinit();

    // On Linux containers where seccomp blocks mbind(2) (EPERM/ENOSYS),
    // applyLinuxNumaBind intentionally degrades to `.none`.
    if (comptime is_linux) {
        try std.testing.expect(slab.bind_policy == .interleave_fallback or slab.bind_policy == .none);
    } else {
        try std.testing.expectEqual(BindPolicy.interleave_fallback, slab.bind_policy);
    }
    try std.testing.expect(slab.bound_node == null);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), slab.len);
}

test "buildNodeMaskBuf sizes backing words to cover maxnode without out-of-bounds reads" {
    const full = buildNodeMaskBuf(MAX_NUMA_NODES, @as(u64, 1) << 63);
    try std.testing.expectEqual(@as(c_ulong, MAX_NUMA_NODES + 1), full.maxnode);
    try std.testing.expect(full.maxnode <= @as(c_ulong, NODEMASK_WORDS * BITS_PER_ULONG));
    // Highest node bit is preserved and trailing sentinel word is zeroed.
    if (comptime BITS_PER_ULONG >= 64) {
        try std.testing.expectEqual(@as(c_ulong, @as(u64, 1) << 63), full.words[0]);
        try std.testing.expectEqual(@as(c_ulong, 0), full.words[NODEMASK_WORDS - 1]);
    } else {
        try std.testing.expectEqual(@as(c_ulong, 0), full.words[0]);
        try std.testing.expectEqual(@as(c_ulong, 1) << 31, full.words[1]);
        try std.testing.expectEqual(@as(c_ulong, 0), full.words[NODEMASK_WORDS - 1]);
    }

    // Sub-64 max_nodes masks off bits >= max_nodes.
    const clipped = buildNodeMaskBuf(2, 0b1111);
    try std.testing.expectEqual(@as(c_ulong, 3), clipped.maxnode);
    try std.testing.expectEqual(@as(c_ulong, 0b0011), clipped.words[0]);
    try std.testing.expectEqual(@as(c_ulong, 0), clipped.words[NODEMASK_WORDS - 1]);
}

test "tryMlockRange respects try_mlock flag and cleans up safely" {
    var slab_no_lock = try allocWithOpts(std.testing.allocator, null, false, 64 * 1024, .{
        .try_hugetlb = false,
        .try_mlock = false,
    });
    defer slab_no_lock.deinit();
    try std.testing.expect(!slab_no_lock.mlocked);
    try std.testing.expect(!tryMlockRange(slab_no_lock.ptr, 0));

    var slab_try_lock = try allocWithOpts(std.testing.allocator, null, false, 64 * 1024, .{
        .try_hugetlb = false,
        .try_mlock = true,
    });
    defer slab_try_lock.deinit();
    if (comptime !is_linux) {
        try std.testing.expect(!slab_try_lock.mlocked);
    }
    tryMunlockRange(slab_try_lock.ptr, 0);
}

test "pageAlignedMlockSpan and tryMlockRegion handle unaligned, overflow, and warning formatting" {
    const t = std.testing;
    // Unaligned interior range rounds down to page boundary and up to end page.
    const sp = pageAlignedMlockSpan(0x1234, 0x2000, PAGE_4K_BYTES).?;
    try t.expectEqual(@as(usize, 0x1000), sp.start);
    try t.expectEqual(@as(usize, 0x3000), sp.len);

    // Reject null, empty, non-power-of-two page sizes, and address overflow.
    try t.expectEqual(@as(?MlockSpan, null), pageAlignedMlockSpan(0, 4096, PAGE_4K_BYTES));
    try t.expectEqual(@as(?MlockSpan, null), pageAlignedMlockSpan(4096, 0, PAGE_4K_BYTES));
    try t.expectEqual(@as(?MlockSpan, null), pageAlignedMlockSpan(4096, 4096, 3000));
    try t.expectEqual(@as(?MlockSpan, null), pageAlignedMlockSpan(std.math.maxInt(usize) - 10, 4096, PAGE_4K_BYTES));
    try t.expectEqual(@as(?MlockSpan, null), pageAlignedMlockSpan(std.math.maxInt(usize) - 4095, 4096, PAGE_4K_BYTES));

    // tryMlockRegion fails cleanly without crashing on null/empty/non-Linux.
    try t.expectEqual(MlockStatus.skipped_null, tryMlockRegion(null, 4096).status);
    var byte: u8 = 0;
    try t.expectEqual(MlockStatus.skipped_empty, tryMlockRegion(&byte, 0).status);
    tryMunlockRegion(null, 4096);
    tryMunlockRegion(&byte, 0);

    var wbuf: [160]u8 = undefined;
    try t.expectEqualStrings("", formatMlockWarning(&wbuf, "ple", .{ .ok = true, .status = .locked }, 0));
    const msg = formatMlockWarning(&wbuf, "engram", .{ .status = .denied_limit_or_perm, .err_code = 12 }, 65536);
    try t.expect(std.mem.indexOf(u8, msg, "engram") != null);
    try t.expect(std.mem.indexOf(u8, msg, "denied_limit_or_perm") != null);
    try t.expect(std.mem.indexOf(u8, msg, "RLIMIT_MEMLOCK=65536B") != null);
    const unl = formatMlockWarning(&wbuf, "kv_mirror", .{ .status = .skipped_unsupported }, std.math.maxInt(u64));
    try t.expect(std.mem.indexOf(u8, unl, "RLIMIT_MEMLOCK=unlimited") != null);
}
