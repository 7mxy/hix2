//! 4 KiB `O_DIRECT`-aligned NVMe/SSD cold-expert slab store with async `io_uring` batch reads
//! and a Linux PCIe `P2PDMA` / `dmabuf` / KFD BAR1 capability probe.
//!
//! File layout (`HX2SSD01` container):
//!   - Offset `0..4096`: `SlabFileHeader` (magic, version, geometry, index/header CRC32).
//!   - Offset `4096..payload_offset`: `SlabEntry[num_layers * num_experts]` padded to 4 KiB.
//!   - Offset `payload_offset..EOF`: contiguous `slot_stride_bytes` (multiple of 4 KiB) expert slabs.
//!
//! Linux uses `O_DIRECT` + `vpage.DirectIoRing` (`io_uring` QD=64 with `pread`/`pwrite` fallback);
//! macOS enables best-effort `F_NOCACHE` and runs the portable `pread`/`pwrite` fallback.

const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");
const vpage = @import("vpage.zig");

const is_linux = builtin.os.tag == .linux;
const is_macos = builtin.os.tag == .macos;
const linux = if (is_linux) std.os.linux else struct {};

pub const DISK_ALIGN: usize = vpage.DISK_ALIGN;
pub const SLAB_MAGIC: [8]u8 = .{ 'H', 'X', '2', 'S', 'S', 'D', '0', '1' };
pub const SLAB_VERSION: u32 = 1;
pub const HEADER_FLAG_CRC32C: u32 = 1 << 0;
pub const KNOWN_HEADER_FLAGS: u32 = HEADER_FLAG_CRC32C;
pub const ENTRY_FLAG_VALID: u32 = 1;
pub const KNOWN_ENTRY_FLAGS: u32 = ENTRY_FLAG_VALID;
pub const MAX_BATCH_OPS: usize = vpage.DirectIoRing.RING_ENTRIES;
pub const LARGE_BAR_MIN_BYTES: u64 = 1024 * 1024 * 1024;
pub const DEFAULT_SYSFS_PCI_ROOT: []const u8 = "/sys/bus/pci/devices";
pub const DEFAULT_KFD_NODES_ROOT: []const u8 = "/sys/class/kfd/kfd/topology/nodes";
pub const DEFAULT_DMABUF_ROOT: []const u8 = "/sys/kernel/dmabuf";
pub const DEFAULT_DMA_HEAP_ROOT: []const u8 = "/dev/dma_heap";

comptime {
    if (DISK_ALIGN != 4096) @compileError("ssd_expert_store requires 4096 B DISK_ALIGN");
}

pub const SlabFileHeader = extern struct {
    magic: [8]u8 = SLAB_MAGIC,
    version: u32 = SLAB_VERSION,
    flags: u32 = 0,
    num_layers: u32,
    num_experts: u32,
    slot_stride_bytes: u64,
    payload_offset: u64,
    entry_count: u64,
    index_crc32: u32 = 0,
    header_crc32: u32 = 0,
    reserved: [2]u32 = .{ 0, 0 },
};

pub const SlabEntry = extern struct {
    layer_idx: u16 = 0,
    expert_idx: u16 = 0,
    flags: u32 = 0,
    file_offset: u64 = 0,
    payload_len: u32 = 0,
    padded_len: u32 = 0,
    crc32: u32 = 0,
    reserved: u32 = 0,
};

comptime {
    if (@sizeOf(SlabFileHeader) != 64) @compileError("SlabFileHeader must be 64 bytes");
    if (@sizeOf(SlabEntry) != 32) @compileError("SlabEntry must be 32 bytes");
}

pub fn alignSlabSize(n: usize) usize {
    return std.mem.alignForward(usize, n, DISK_ALIGN);
}

pub fn checkedAlignSlabSize(n: usize) !usize {
    const rem = n & (DISK_ALIGN - 1);
    if (rem == 0) return n;
    return std.math.add(usize, n, DISK_ALIGN - rem) catch error.Overflow;
}

pub fn alignSlabOffset(off: u64) u64 {
    return std.mem.alignForward(u64, off, DISK_ALIGN);
}

pub fn isDirectAligned(ptr: [*]const u8, len: usize, offset: u64) bool {
    return vpage.isDiskAligned(ptr, len, offset);
}

/// Overflow-checked 4096-byte aligned container geometry for `HX2SSD01` slab files.
pub const SlabLayout = struct {
    num_layers: u32,
    num_experts: u32,
    entry_count: usize,
    slot_stride_bytes: usize,
    raw_index_bytes: usize,
    padded_index_bytes: usize,
    payload_offset: u64,
    total_file_bytes: u64,

    pub fn compute(num_layers: usize, num_experts: usize, raw_slot_stride_bytes: usize) !SlabLayout {
        if (num_layers == 0 or num_experts == 0 or raw_slot_stride_bytes == 0) return error.InvalidArgs;
        if (num_layers > std.math.maxInt(u16) or num_experts > std.math.maxInt(u16)) return error.InvalidArgs;

        const entry_count = std.math.mul(usize, num_layers, num_experts) catch return error.Overflow;
        const slot_stride_bytes = try checkedAlignSlabSize(raw_slot_stride_bytes);
        const raw_index_bytes = std.math.mul(usize, entry_count, @sizeOf(SlabEntry)) catch return error.Overflow;
        const padded_index_bytes = try checkedAlignSlabSize(raw_index_bytes);
        const payload_offset_usize = std.math.add(usize, DISK_ALIGN, padded_index_bytes) catch return error.Overflow;
        const payload_offset: u64 = @intCast(payload_offset_usize);
        const data_bytes = std.math.mul(u64, @intCast(entry_count), @intCast(slot_stride_bytes)) catch return error.Overflow;
        const total_file_bytes = std.math.add(u64, payload_offset, data_bytes) catch return error.Overflow;

        return .{
            .num_layers = @intCast(num_layers),
            .num_experts = @intCast(num_experts),
            .entry_count = entry_count,
            .slot_stride_bytes = slot_stride_bytes,
            .raw_index_bytes = raw_index_bytes,
            .padded_index_bytes = padded_index_bytes,
            .payload_offset = payload_offset,
            .total_file_bytes = total_file_bytes,
        };
    }

    pub fn entryIndex(self: SlabLayout, layer_idx: usize, expert_idx: usize) !usize {
        if (layer_idx >= self.num_layers or expert_idx >= self.num_experts) return error.OutOfBounds;
        return layer_idx * self.num_experts + expert_idx;
    }

    pub fn offsetFor(self: SlabLayout, layer_idx: usize, expert_idx: usize) !u64 {
        const idx = try self.entryIndex(layer_idx, expert_idx);
        return self.offsetForIndex(idx);
    }

    pub fn offsetForIndex(self: SlabLayout, idx: usize) !u64 {
        if (idx >= self.entry_count) return error.OutOfBounds;
        const rel = std.math.mul(u64, @intCast(idx), @intCast(self.slot_stride_bytes)) catch return error.Overflow;
        return std.math.add(u64, self.payload_offset, rel) catch return error.Overflow;
    }
};

pub fn allocAlignedSlab(allocator: std.mem.Allocator, bytes: usize) ![]align(DISK_ALIGN) u8 {
    const padded = @max(DISK_ALIGN, alignSlabSize(bytes));
    return allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), padded);
}

pub fn computeCrc32(bytes: []const u8) u32 {
    var crc = std.hash.Crc32.init();
    crc.update(bytes);
    return crc.final();
}

const CRC32C_POLY: u32 = 0x82f63b78;
const Crc32cRef = std.hash.crc.@"CRC-32/ISCSI";

fn gf2MatrixTimes(mat: *const [32]u32, vec_in: u32) u32 {
    var sum: u32 = 0;
    var vec = vec_in;
    var i: usize = 0;
    while (vec != 0) : (i += 1) {
        if ((vec & 1) != 0) sum ^= mat[i];
        vec >>= 1;
    }
    return sum;
}

fn gf2MatrixSquare(square: *[32]u32, mat: *const [32]u32) void {
    for (0..32) |n| square[n] = gf2MatrixTimes(mat, mat[n]);
}

/// Exact GF(2) combination of two finalized CRC32C (Castagnoli) digests where `crc2` spans `len2` bytes.
pub fn crc32cCombine(crc1: u32, crc2: u32, len2: usize) u32 {
    if (len2 == 0) return crc1;
    var odd: [32]u32 = undefined;
    var even: [32]u32 = undefined;
    odd[0] = CRC32C_POLY;
    var row: u32 = 1;
    for (1..32) |n| {
        odd[n] = row;
        row <<= 1;
    }
    gf2MatrixSquare(&even, &odd);
    gf2MatrixSquare(&odd, &even);
    var c1 = crc1;
    var l = len2;
    while (true) {
        gf2MatrixSquare(&even, &odd);
        if ((l & 1) != 0) c1 = gf2MatrixTimes(&even, c1);
        l >>= 1;
        if (l == 0) break;
        gf2MatrixSquare(&odd, &even);
        if ((l & 1) != 0) c1 = gf2MatrixTimes(&odd, c1);
        l >>= 1;
        if (l == 0) break;
    }
    return c1 ^ crc2;
}

fn crc32cByteTail(state: u32, bytes: []const u8) u32 {
    var c = state;
    for (bytes) |b| {
        c ^= b;
        inline for (0..8) |_| {
            const mask = 0 -% (c & 1);
            c = (c >> 1) ^ (CRC32C_POLY & mask);
        }
    }
    return c;
}

var x86_sse42_state: std.atomic.Value(u8) = .init(0); // 0=unknown, 1=absent, 2=present

fn hasX86Sse42() bool {
    if (comptime builtin.cpu.arch != .x86_64) return false;
    const cached = x86_sse42_state.load(.monotonic);
    if (cached != 0) return cached == 2;
    var ecx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={ecx}" (ecx),
        : [_] "{eax}" (@as(u32, 1)),
          [_] "{ecx}" (@as(u32, 0)),
        : .{ .eax = true, .ebx = true, .edx = true });
    const ok = (ecx & (1 << 20)) != 0;
    x86_sse42_state.store(if (ok) 2 else 1, .monotonic);
    return ok;
}

fn crc32cHwStepU64(state: u64, val: u64) u64 {
    if (comptime builtin.cpu.arch == .x86_64) {
        var c = state;
        asm ("crc32q %[v], %[c]"
            : [c] "+r" (c),
            : [v] "r" (val),
        );
        return c;
    } else if (comptime builtin.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.cpu.features, .crc)) {
        var out: u32 = undefined;
        asm ("crc32cx %[out:w], %[in:w], %[v:x]"
            : [out] "=r" (out),
            : [in] "r" (@as(u32, @truncate(state))),
              [v] "r" (val),
        );
        return out;
    } else {
        unreachable;
    }
}

fn computeCrc32cHw(bytes: []const u8) u32 {
    var pos: usize = 0;
    var state: u64 = 0xFFFF_FFFF;

    // 3-way ILP unrolled loop hides the 3-cycle crc32q/crc32cx latency on large slabs.
    if (bytes.len >= 4096) {
        const chunk_len: usize = (bytes.len / 3) & ~@as(usize, 7);
        if (chunk_len >= 64) {
            var c0: u64 = 0xFFFF_FFFF;
            var c1: u64 = 0xFFFF_FFFF;
            var c2: u64 = 0xFFFF_FFFF;
            const p0 = bytes.ptr;
            const p1 = bytes.ptr + chunk_len;
            const p2 = bytes.ptr + 2 * chunk_len;
            var off: usize = 0;
            while (off + 8 <= chunk_len) : (off += 8) {
                const v0 = std.mem.readInt(u64, p0[off..][0..8], .little);
                const v1 = std.mem.readInt(u64, p1[off..][0..8], .little);
                const v2 = std.mem.readInt(u64, p2[off..][0..8], .little);
                c0 = crc32cHwStepU64(c0, v0);
                c1 = crc32cHwStepU64(c1, v1);
                c2 = crc32cHwStepU64(c2, v2);
            }
            const m01 = crc32cCombine(~@as(u32, @truncate(c0)), ~@as(u32, @truncate(c1)), chunk_len);
            const m012 = crc32cCombine(m01, ~@as(u32, @truncate(c2)), chunk_len);
            state = ~m012;
            pos = 3 * chunk_len;
        }
    }

    while (pos + 8 <= bytes.len) : (pos += 8) {
        const v = std.mem.readInt(u64, bytes[pos..][0..8], .little);
        state = crc32cHwStepU64(state, v);
    }
    return ~crc32cByteTail(@truncate(state), bytes[pos..]);
}

pub fn hasHardwareCrc32c() bool {
    if (comptime builtin.cpu.arch == .x86_64) return hasX86Sse42();
    if (comptime builtin.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.cpu.features, .crc)) return true;
    return false;
}

/// Hardware-accelerated CRC32C (Castagnoli) with automatic runtime fallback to `std.hash.crc.Crc32Iscsi`.
pub fn computeCrc32c(bytes: []const u8) u32 {
    if (comptime builtin.cpu.arch == .x86_64) {
        if (hasX86Sse42()) return computeCrc32cHw(bytes);
    } else if (comptime builtin.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.cpu.features, .crc)) {
        return computeCrc32cHw(bytes);
    }
    return Crc32cRef.hash(bytes);
}

pub fn computeChecksum(use_crc32c: bool, bytes: []const u8) u32 {
    return if (use_crc32c) computeCrc32c(bytes) else computeCrc32(bytes);
}

pub fn computeHeaderCrc32(hdr: SlabFileHeader) u32 {
    var copy = hdr;
    copy.header_crc32 = 0;
    const use_crc32c = (hdr.flags & HEADER_FLAG_CRC32C) != 0;
    return computeChecksum(use_crc32c, std.mem.asBytes(&copy));
}

pub fn encodeHeader(hdr: SlabFileHeader) SlabFileHeader {
    var out = hdr;
    out.magic = SLAB_MAGIC;
    out.version = SLAB_VERSION;
    out.header_crc32 = computeHeaderCrc32(out);
    return out;
}

/// Validates magic, format version, known flags, header CRC32/CRC32C, and aligned slab geometry.
pub fn validateSlabHeader(hdr: SlabFileHeader) !SlabLayout {
    if (!std.mem.eql(u8, &hdr.magic, &SLAB_MAGIC)) return error.InvalidSlabMagic;
    if (hdr.version != SLAB_VERSION) return error.UnsupportedSlabVersion;
    if ((hdr.flags & ~KNOWN_HEADER_FLAGS) != 0) return error.UnsupportedSlabFlags;
    if (hdr.header_crc32 != computeHeaderCrc32(hdr)) return error.SlabHeaderCorrupt;
    if (hdr.num_layers == 0 or hdr.num_experts == 0) return error.InvalidSlabHeader;
    if (hdr.num_layers > std.math.maxInt(u16) or hdr.num_experts > std.math.maxInt(u16)) return error.InvalidSlabHeader;

    const expected_entries = std.math.mul(u64, hdr.num_layers, hdr.num_experts) catch return error.InvalidSlabHeader;
    if (hdr.entry_count != expected_entries) return error.InvalidSlabHeader;
    if (hdr.slot_stride_bytes == 0 or (hdr.slot_stride_bytes & (DISK_ALIGN - 1)) != 0) return error.UnalignedSlabStride;

    const stride_usize = std.math.cast(usize, hdr.slot_stride_bytes) orelse return error.InvalidSlabHeader;
    const layout = SlabLayout.compute(hdr.num_layers, hdr.num_experts, stride_usize) catch |err| switch (err) {
        error.Overflow => return error.Overflow,
        else => return error.InvalidSlabHeader,
    };
    if (hdr.payload_offset < layout.payload_offset or (hdr.payload_offset & (DISK_ALIGN - 1)) != 0) {
        return error.InvalidSlabHeader;
    }
    if (hdr.payload_offset != layout.payload_offset) {
        const extra = hdr.payload_offset - layout.payload_offset;
        const total = std.math.add(u64, layout.total_file_bytes, extra) catch return error.Overflow;
        return .{
            .num_layers = layout.num_layers,
            .num_experts = layout.num_experts,
            .entry_count = layout.entry_count,
            .slot_stride_bytes = layout.slot_stride_bytes,
            .raw_index_bytes = layout.raw_index_bytes,
            .padded_index_bytes = std.math.cast(usize, hdr.payload_offset - DISK_ALIGN) orelse return error.InvalidSlabHeader,
            .payload_offset = hdr.payload_offset,
            .total_file_bytes = total,
        };
    }
    return layout;
}

/// Validates a single index entry against its expected grid position, 4 KiB alignment, and optional EOF size.
pub fn validateSlabEntry(
    en: SlabEntry,
    expected_layer: u16,
    expected_expert: u16,
    expected_offset: u64,
    slot_stride: usize,
    file_size: ?u64,
) !void {
    if ((en.flags & ~KNOWN_ENTRY_FLAGS) != 0) return error.InvalidSlabEntry;
    if (en.layer_idx != expected_layer or en.expert_idx != expected_expert) return error.InvalidSlabEntry;
    if (en.file_offset != expected_offset or (en.file_offset & (DISK_ALIGN - 1)) != 0) return error.InvalidSlabEntry;

    if ((en.flags & ENTRY_FLAG_VALID) != 0) {
        if (en.padded_len == 0 or (en.padded_len & (DISK_ALIGN - 1)) != 0) return error.InvalidSlabEntry;
        if (en.payload_len > en.padded_len or en.padded_len > slot_stride) return error.InvalidSlabEntry;
        const min_padded = checkedAlignSlabSize(en.payload_len) catch return error.InvalidSlabEntry;
        if (en.padded_len < min_padded) return error.InvalidSlabEntry;
        const end_off = std.math.add(u64, en.file_offset, en.padded_len) catch return error.InvalidSlabEntry;
        if (file_size) |fsz| {
            if (end_off > fsz) return error.SlabFileTruncated;
        }
    }
}

pub fn computeIndexCrc32(entries: []const SlabEntry) u32 {
    return computeCrc32(std.mem.sliceAsBytes(entries));
}

pub fn computeIndexChecksum(use_crc32c: bool, entries: []const SlabEntry) u32 {
    return computeChecksum(use_crc32c, std.mem.sliceAsBytes(entries));
}

pub const OpenedSlabFile = struct {
    fd: util.common.Fd,
    direct: bool,
    nocache: bool,
};

fn enableMacNoCache(fd: util.common.Fd) bool {
    if (comptime !is_macos) return false;
    const f_nocache: c_int = if (@hasDecl(std.c.F, "NOCACHE")) std.c.F.NOCACHE else 48;
    return std.c.fcntl(fd, f_nocache, @as(c_int, 1)) >= 0;
}

pub fn openSlabCreateDirectOrBuffered(path_z: [*:0]const u8) !OpenedSlabFile {
    const opened = try vpage.openDirectOrBuffered(path_z);
    const nocache = if (comptime is_macos) enableMacNoCache(opened.fd) else false;
    return .{ .fd = opened.fd, .direct = opened.direct, .nocache = nocache };
}

pub fn openSlabReadOnlyDirectOrBuffered(path_z: [*:0]const u8) !OpenedSlabFile {
    if (comptime is_linux) {
        const fd_rc = linux.open(
            path_z,
            .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true },
            0,
        );
        if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
        const fd: util.common.Fd = @intCast(fd_rc);
        const get_rc = linux.fcntl(fd, linux.F.GETFL, 0);
        if (linux.errno(get_rc) == .SUCCESS) {
            const direct_flag: u32 = @bitCast(linux.O{ .DIRECT = true });
            const set_rc = linux.fcntl(fd, linux.F.SETFL, get_rc | @as(usize, direct_flag));
            if (linux.errno(set_rc) == .SUCCESS) {
                return .{ .fd = fd, .direct = true, .nocache = false };
            }
        }
        return .{ .fd = fd, .direct = false, .nocache = false };
    } else if (comptime builtin.os.tag == .windows) {
        const fd = try util.common.openReadNoFollowFd(path_z);
        return .{ .fd = fd, .direct = false, .nocache = false };
    } else {
        const rc = std.c.open(
            path_z,
            .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true },
            @as(std.c.mode_t, 0),
        );
        if (rc < 0) return error.OpenFailed;
        const fd: util.common.Fd = @intCast(rc);
        const nocache = if (comptime is_macos) enableMacNoCache(fd) else false;
        return .{ .fd = fd, .direct = false, .nocache = nocache };
    }
}

pub const StoreStats = struct {
    writes_issued: u64 = 0,
    reads_issued: u64 = 0,
    bytes_written: u64 = 0,
    bytes_read: u64 = 0,
    crc_checks: u64 = 0,
    crc_failures: u64 = 0,
    uring_batches: u64 = 0,
    fallback_batches: u64 = 0,
};

pub const ReadReq = struct {
    layer_idx: u16,
    expert_idx: u16,
    dst: []align(DISK_ALIGN) u8,
    verify_crc: bool = true,
};

pub const PendingBatch = struct {
    ops: []vpage.DirectIoRing.IoOp,
    entries: []SlabEntry,
    reqs: []ReadReq,
    pending_cqes: usize,

    pub fn deinit(self: *PendingBatch, allocator: std.mem.Allocator) void {
        allocator.free(self.ops);
        allocator.free(self.entries);
        allocator.free(self.reqs);
        self.* = .{ .ops = &.{}, .entries = &.{}, .reqs = &.{}, .pending_cqes = 0 };
    }
};

var slab_tmp_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

pub const SsdExpertStore = struct {
    allocator: std.mem.Allocator,
    fd: util.common.Fd,
    path_z: [:0]u8,
    unlink_on_deinit: bool,
    unlinked_on_open: bool = false,
    read_only: bool,
    direct_io: bool,
    nocache: bool,
    use_crc32c: bool = true,
    num_layers: u32,
    num_experts: u32,
    slot_stride_bytes: usize,
    payload_offset: u64,
    entries: []SlabEntry,
    io_ring: vpage.DirectIoRing,
    io_buf: []align(DISK_ALIGN) u8,
    batch_in_flight: bool = false,
    stats: StoreStats = .{},
    p2p_report: ?P2pDmaReport = null,

    pub const CreateOpts = struct {
        dir: []const u8,
        filename: ?[]const u8 = null,
        num_layers: usize,
        num_experts: usize,
        slot_stride_bytes: usize,
        unlink_on_deinit: bool = true,
        probe_p2pdma: bool = true,
    };

    pub fn create(allocator: std.mem.Allocator, opts: CreateOpts) !SsdExpertStore {
        if (opts.num_layers == 0 or opts.num_experts == 0 or opts.slot_stride_bytes == 0) return error.InvalidArgs;
        if (opts.num_layers > std.math.maxInt(u16) or opts.num_experts > std.math.maxInt(u16)) return error.InvalidArgs;

        const clean_dir = std.mem.trimEnd(u8, opts.dir, "/");
        const base_dir = if (clean_dir.len > 0) clean_dir else "/";
        const path_z = if (opts.filename) |fname|
            try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ base_dir, fname }, 0)
        else blk: {
            const pid = util.common.getPid();
            const seq = slab_tmp_seq.fetchAdd(1, .monotonic);
            break :blk try std.fmt.allocPrintSentinel(allocator, "{s}/hix2_ssd_experts_{d}_{d}.slab", .{ base_dir, pid, seq }, 0);
        };
        errdefer allocator.free(path_z);

        const opened = try openSlabCreateDirectOrBuffered(path_z.ptr);
        var unlinked_on_open = false;
        errdefer {
            util.common.closeFd(opened.fd);
            if (opts.unlink_on_deinit and !unlinked_on_open) util.common.unlinkZ(path_z.ptr);
        }
        // Unlink ephemeral slabs immediately so abnormal exit / SIGKILL reclaims 100% of SSD space.
        if (opts.unlink_on_deinit) {
            util.common.unlinkZ(path_z.ptr);
            unlinked_on_open = true;
        }

        const layout = try SlabLayout.compute(opts.num_layers, opts.num_experts, opts.slot_stride_bytes);
        const slot_stride = layout.slot_stride_bytes;
        const payload_offset = layout.payload_offset;

        const entries = try allocator.alloc(SlabEntry, layout.entry_count);
        errdefer allocator.free(entries);
        for (0..opts.num_layers) |l| {
            for (0..opts.num_experts) |e| {
                const idx = l * opts.num_experts + e;
                entries[idx] = .{
                    .layer_idx = @intCast(l),
                    .expert_idx = @intCast(e),
                    .flags = 0,
                    .file_offset = try layout.offsetForIndex(idx),
                    .payload_len = 0,
                    .padded_len = 0,
                    .crc32 = 0,
                };
            }
        }

        const io_buf_len = @max(@as(usize, @intCast(payload_offset)), slot_stride);
        const io_buf = try allocAlignedSlab(allocator, io_buf_len);
        errdefer allocator.free(io_buf);
        @memset(io_buf, 0);

        var io_ring = vpage.DirectIoRing.init(allocator);
        errdefer io_ring.deinit();

        var p2p_report: ?P2pDmaReport = if (opts.probe_p2pdma)
            (probeP2pDma(allocator) catch null)
        else
            null;
        errdefer if (p2p_report) |*rep| rep.deinit(allocator);

        var self = SsdExpertStore{
            .allocator = allocator,
            .fd = opened.fd,
            .path_z = path_z,
            .unlink_on_deinit = opts.unlink_on_deinit,
            .unlinked_on_open = unlinked_on_open,
            .read_only = false,
            .direct_io = opened.direct,
            .nocache = opened.nocache,
            .use_crc32c = true,
            .num_layers = @intCast(opts.num_layers),
            .num_experts = @intCast(opts.num_experts),
            .slot_stride_bytes = slot_stride,
            .payload_offset = payload_offset,
            .entries = entries,
            .io_ring = io_ring,
            .io_buf = io_buf,
            .p2p_report = p2p_report,
        };
        try self.flushHeaderAndIndex();
        return self;
    }

    pub fn openExistingReadOnly(allocator: std.mem.Allocator, path: []const u8, probe_p2pdma: bool) !SsdExpertStore {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        errdefer allocator.free(path_z);
        @memcpy(path_z, path);

        const opened = try openSlabReadOnlyDirectOrBuffered(path_z.ptr);
        errdefer util.common.closeFd(opened.fd);

        const hdr_sector = try allocAlignedSlab(allocator, DISK_ALIGN);
        defer allocator.free(hdr_sector);
        try util.common.preadExactFd(opened.fd, hdr_sector, 0);

        const hdr = std.mem.bytesToValue(SlabFileHeader, hdr_sector[0..@sizeOf(SlabFileHeader)]);
        const layout = try validateSlabHeader(hdr);
        const file_size: ?u64 = util.common.lseekEnd(opened.fd) catch null;
        if (file_size) |fsz| {
            if (fsz < layout.payload_offset) return error.SlabFileTruncated;
        }

        const idx_padded_len = layout.padded_index_bytes;
        const idx_buf = try allocAlignedSlab(allocator, idx_padded_len);
        defer allocator.free(idx_buf);
        try util.common.preadExactFd(opened.fd, idx_buf[0..idx_padded_len], DISK_ALIGN);

        const use_crc32c = (hdr.flags & HEADER_FLAG_CRC32C) != 0;
        const entries = try allocator.alloc(SlabEntry, layout.entry_count);
        errdefer allocator.free(entries);
        @memcpy(std.mem.sliceAsBytes(entries), idx_buf[0..layout.raw_index_bytes]);
        if (hdr.index_crc32 != computeIndexChecksum(use_crc32c, entries)) return error.SlabIndexCorrupt;

        const slot_stride = layout.slot_stride_bytes;
        for (entries, 0..) |en, idx| {
            const exp_layer: u16 = @intCast(idx / layout.num_experts);
            const exp_expert: u16 = @intCast(idx % layout.num_experts);
            const exp_offset = try layout.offsetForIndex(idx);
            try validateSlabEntry(en, exp_layer, exp_expert, exp_offset, slot_stride, file_size);
        }

        const io_buf = try allocAlignedSlab(allocator, slot_stride);
        errdefer allocator.free(io_buf);

        var io_ring = vpage.DirectIoRing.init(allocator);
        errdefer io_ring.deinit();

        var p2p_report: ?P2pDmaReport = if (probe_p2pdma)
            (probeP2pDma(allocator) catch null)
        else
            null;
        errdefer if (p2p_report) |*rep| rep.deinit(allocator);

        return .{
            .allocator = allocator,
            .fd = opened.fd,
            .path_z = path_z,
            .unlink_on_deinit = false,
            .read_only = true,
            .direct_io = opened.direct,
            .nocache = opened.nocache,
            .use_crc32c = use_crc32c,
            .num_layers = hdr.num_layers,
            .num_experts = hdr.num_experts,
            .slot_stride_bytes = slot_stride,
            .payload_offset = hdr.payload_offset,
            .entries = entries,
            .io_ring = io_ring,
            .io_buf = io_buf,
            .p2p_report = p2p_report,
        };
    }

    pub fn deinit(self: *SsdExpertStore) void {
        if (self.p2p_report) |*rep| rep.deinit(self.allocator);
        self.io_ring.deinit();
        self.allocator.free(self.io_buf);
        self.allocator.free(self.entries);
        util.common.closeFd(self.fd);
        if (self.unlink_on_deinit and !self.unlinked_on_open) {
            util.common.unlinkZ(self.path_z.ptr);
        }
        self.allocator.free(self.path_z);
    }

    pub fn filePath(self: *const SsdExpertStore) []const u8 {
        return self.path_z[0..self.path_z.len];
    }

    pub fn entryIndex(self: *const SsdExpertStore, layer_idx: usize, expert_idx: usize) !usize {
        if (layer_idx >= self.num_layers or expert_idx >= self.num_experts) return error.OutOfBounds;
        return layer_idx * self.num_experts + expert_idx;
    }

    pub fn slotOffset(self: *const SsdExpertStore, layer_idx: usize, expert_idx: usize) !u64 {
        const idx = try self.entryIndex(layer_idx, expert_idx);
        return self.entries[idx].file_offset;
    }

    pub fn getEntry(self: *const SsdExpertStore, layer_idx: usize, expert_idx: usize) !SlabEntry {
        const idx = try self.entryIndex(layer_idx, expert_idx);
        return self.entries[idx];
    }

    pub fn flushHeaderAndIndex(self: *SsdExpertStore) !void {
        if (self.read_only) return error.ReadOnly;
        const meta_bytes: usize = @intCast(self.payload_offset);
        if (meta_bytes > self.io_buf.len) return error.BufferTooSmall;
        @memset(self.io_buf[0..meta_bytes], 0);

        const raw_idx = std.mem.sliceAsBytes(self.entries);
        @memcpy(self.io_buf[DISK_ALIGN .. DISK_ALIGN + raw_idx.len], raw_idx);

        const hdr = encodeHeader(.{
            .flags = if (self.use_crc32c) HEADER_FLAG_CRC32C else 0,
            .num_layers = self.num_layers,
            .num_experts = self.num_experts,
            .slot_stride_bytes = self.slot_stride_bytes,
            .payload_offset = self.payload_offset,
            .entry_count = self.entries.len,
            .index_crc32 = computeIndexChecksum(self.use_crc32c, self.entries),
        });
        @memcpy(self.io_buf[0..@sizeOf(SlabFileHeader)], std.mem.asBytes(&hdr));

        try util.common.pwriteExactFd(self.fd, self.io_buf[0..meta_bytes], 0);
    }

    /// Write one expert slab to its 4 KiB-aligned file slot and record its exact length + CRC32.
    /// Returns the 4 KiB-aligned file offset for `VirtualPagePool.bindDiskPage`.
    pub fn writeExpert(
        self: *SsdExpertStore,
        layer_idx: usize,
        expert_idx: usize,
        payload: []const u8,
    ) !u64 {
        if (self.read_only) return error.ReadOnly;
        if (payload.len > self.slot_stride_bytes) return error.SlabTooLarge;
        const idx = try self.entryIndex(layer_idx, expert_idx);
        const off = self.entries[idx].file_offset;
        const padded_len = self.slot_stride_bytes;
        if (padded_len == 0 or (padded_len & (DISK_ALIGN - 1)) != 0 or padded_len > self.io_buf.len) {
            return error.SlabTooLarge;
        }

        @memcpy(self.io_buf[0..payload.len], payload);
        if (padded_len > payload.len) @memset(self.io_buf[payload.len..padded_len], 0);

        if (self.direct_io and !isDirectAligned(self.io_buf.ptr, padded_len, off)) {
            return error.UnalignedDirectIo;
        }
        try util.common.pwriteExactFd(self.fd, self.io_buf[0..padded_len], off);

        self.entries[idx] = .{
            .layer_idx = @intCast(layer_idx),
            .expert_idx = @intCast(expert_idx),
            .flags = ENTRY_FLAG_VALID,
            .file_offset = off,
            .payload_len = @intCast(payload.len),
            .padded_len = @intCast(padded_len),
            .crc32 = computeChecksum(self.use_crc32c, payload),
        };
        self.stats.writes_issued += 1;
        self.stats.bytes_written += padded_len;
        return off;
    }

    fn validateReadReq(self: *const SsdExpertStore, req: ReadReq) !struct { entry: SlabEntry, padded_len: usize } {
        const idx = try self.entryIndex(req.layer_idx, req.expert_idx);
        const en = self.entries[idx];
        if ((en.flags & ENTRY_FLAG_VALID) == 0) return error.SlabNotPresent;
        const padded_len: usize = @intCast(en.padded_len);
        if (padded_len == 0 or padded_len > self.slot_stride_bytes) return error.InvalidSlabEntry;
        if (en.payload_len > padded_len or en.file_offset < self.payload_offset) return error.InvalidSlabEntry;
        if (req.dst.len < padded_len) return error.BufferTooSmall;
        if ((padded_len & (DISK_ALIGN - 1)) != 0 or (en.file_offset & (DISK_ALIGN - 1)) != 0) {
            return error.UnalignedDirectIo;
        }
        if (self.direct_io and !isDirectAligned(req.dst.ptr, padded_len, en.file_offset)) {
            return error.UnalignedDirectIo;
        }
        return .{ .entry = en, .padded_len = padded_len };
    }

    /// Submit up to `MAX_BATCH_OPS` (64) aligned expert reads asynchronously via `io_uring`
    /// (falls back to synchronous `pread` on macOS or when `io_uring` is unavailable).
    /// Only one asynchronous `io_uring` batch may be outstanding per store so per-batch
    /// CQE indices cannot collide (`error.BatchInFlight` is returned otherwise).
    pub fn submitReadBatch(self: *SsdExpertStore, reqs: []const ReadReq) !PendingBatch {
        if (self.batch_in_flight) return error.BatchInFlight;
        if (reqs.len == 0) return .{ .ops = &.{}, .entries = &.{}, .reqs = &.{}, .pending_cqes = 0 };
        if (reqs.len > MAX_BATCH_OPS) return error.BatchTooLarge;

        const ops = try self.allocator.alloc(vpage.DirectIoRing.IoOp, reqs.len);
        errdefer self.allocator.free(ops);
        const entries = try self.allocator.alloc(SlabEntry, reqs.len);
        errdefer self.allocator.free(entries);
        const reqs_copy = try self.allocator.alloc(ReadReq, reqs.len);
        errdefer self.allocator.free(reqs_copy);

        for (reqs, 0..) |req, i| {
            const v = try self.validateReadReq(req);
            entries[i] = v.entry;
            reqs_copy[i] = req;
            ops[i] = .{
                .op = .read,
                .buf = req.dst.ptr,
                .len = v.padded_len,
                .offset = v.entry.file_offset,
            };
        }

        const pending = try self.io_ring.submitBatchAsync(self.fd, ops);
        if (pending > 0) {
            self.batch_in_flight = true;
            self.stats.uring_batches += 1;
        } else {
            self.stats.fallback_batches += 1;
        }
        self.stats.reads_issued += reqs.len;
        return .{
            .ops = ops,
            .entries = entries,
            .reqs = reqs_copy,
            .pending_cqes = pending,
        };
    }

    pub fn waitReadBatch(self: *SsdExpertStore, batch: *PendingBatch) !void {
        defer {
            if (batch.pending_cqes > 0) self.batch_in_flight = false;
            batch.deinit(self.allocator);
        }
        if (batch.ops.len == 0) return;
        try self.io_ring.waitBatch(self.fd, batch.ops, batch.pending_cqes);

        for (batch.reqs, batch.entries, batch.ops) |req, en, op| {
            self.stats.bytes_read += op.len;
            if (req.verify_crc) {
                _ = @atomicRmw(u64, &self.stats.crc_checks, .Add, 1, .monotonic);
                const got_crc = computeChecksum(self.use_crc32c, req.dst[0..en.payload_len]);
                if (got_crc != en.crc32) {
                    _ = @atomicRmw(u64, &self.stats.crc_failures, .Add, 1, .monotonic);
                    return error.SlabCrcMismatch;
                }
            }
        }
    }

    /// Read any number of expert slabs in `MAX_BATCH_OPS` (64) waves via `io_uring` / `pread` fallback.
    pub fn readExpertBatchSync(self: *SsdExpertStore, reqs: []const ReadReq) !void {
        var pos: usize = 0;
        while (pos < reqs.len) {
            const take = @min(MAX_BATCH_OPS, reqs.len - pos);
            var batch = try self.submitReadBatch(reqs[pos .. pos + take]);
            try self.waitReadBatch(&batch);
            pos += take;
        }
    }

    pub fn readExpertVerified(
        self: *SsdExpertStore,
        layer_idx: usize,
        expert_idx: usize,
        dst: []align(DISK_ALIGN) u8,
    ) ![]const u8 {
        const req = [_]ReadReq{.{
            .layer_idx = @intCast(layer_idx),
            .expert_idx = @intCast(expert_idx),
            .dst = dst,
            .verify_crc = true,
        }};
        try self.readExpertBatchSync(&req);
        const en = try self.getEntry(layer_idx, expert_idx);
        return dst[0..en.payload_len];
    }

    /// O(1) CRC32 and bounds verification for a slab read directly at `file_offset`
    /// (used as `vpage.PoolConfig.disk_read_verify_fn` on every SSD->RAM promotion).
    pub fn verifyBufferForOffset(self: *SsdExpertStore, file_offset: u64, buf: []const u8) !void {
        if (file_offset < self.payload_offset) return error.InvalidSlabEntry;
        const rel = file_offset - self.payload_offset;
        const stride: u64 = @intCast(self.slot_stride_bytes);
        if (stride == 0 or (rel % stride) != 0) return error.InvalidSlabEntry;
        const idx_u64 = rel / stride;
        if (idx_u64 >= self.entries.len) return error.OutOfBounds;
        const en = self.entries[@intCast(idx_u64)];
        if ((en.flags & ENTRY_FLAG_VALID) == 0) return error.SlabNotPresent;
        if (buf.len < en.payload_len) return error.BufferTooSmall;
        _ = @atomicRmw(u64, &self.stats.crc_checks, .Add, 1, .monotonic);
        const got_crc = computeChecksum(self.use_crc32c, buf[0..en.payload_len]);
        if (got_crc != en.crc32) {
            _ = @atomicRmw(u64, &self.stats.crc_failures, .Add, 1, .monotonic);
            return error.SlabCrcMismatch;
        }
    }

    pub fn verifyDiskReadCallback(ctx: *anyopaque, _: vpage.PageId, disk_offset: u64, buf: []const u8) anyerror!void {
        const self: *SsdExpertStore = @ptrCast(@alignCast(ctx));
        return self.verifyBufferForOffset(disk_offset, buf);
    }
};

// ---------------------------------------------------------------------------
// Linux PCIe P2PDMA / dmabuf / KFD BAR1 Capability Probe
// ---------------------------------------------------------------------------

pub const P2pTransport = enum {
    p2pdma_direct,
    dmabuf_bar1_bounce,
    pinned_ram_bounce,

    pub fn label(self: P2pTransport) []const u8 {
        return switch (self) {
            .p2pdma_direct => "p2pdma_direct",
            .dmabuf_bar1_bounce => "dmabuf_bar1_bounce",
            .pinned_ram_bounce => "pinned_ram_bounce",
        };
    }
};

pub const PciDeviceInfo = struct {
    bdf: []u8,
    class_hex: u32,
    vendor_hex: u32 = 0,
    is_nvme: bool,
    is_amd_gpu: bool,
    has_p2pdma_attr: bool = false,
    p2pdma_mem_bytes: u64 = 0,
    bar_size_bytes: u64 = 0,
    pcie_switch_prefix: []u8 = &.{},
    numa_node: i32 = -1,

    pub fn deinit(self: *PciDeviceInfo, allocator: std.mem.Allocator) void {
        if (self.bdf.len > 0) allocator.free(self.bdf);
        if (self.pcie_switch_prefix.len > 0) allocator.free(self.pcie_switch_prefix);
        self.* = undefined;
    }
};

pub const P2pDmaReport = struct {
    os_supported: bool = is_linux,
    nvme_count: usize = 0,
    amd_gpu_count: usize = 0,
    nvme_with_p2pdma: usize = 0,
    gpu_with_p2pdma: usize = 0,
    gpu_with_large_bar: bool = false,
    max_gpu_bar_bytes: u64 = 0,
    same_root_or_switch_pair: bool = false,
    has_dmabuf: bool = false,
    has_kfd_topology: bool = false,
    recommended: P2pTransport = .pinned_ram_bounce,
    reason: []u8 = &.{},

    pub fn deinit(self: *P2pDmaReport, allocator: std.mem.Allocator) void {
        if (self.reason.len > 0) allocator.free(self.reason);
        self.reason = &.{};
    }

    pub fn formatDiagnostic(self: *const P2pDmaReport, out: anytype) !void {
        try out.print(
            "[ssd-moe-p2pdma] transport={s} linux={} nvme={d} amd_gpu={d} nvme_p2pdma={d} gpu_p2pdma={d} large_bar={} max_bar_mib={d} shared_pcie_root={} dmabuf={} kfd_topo={} reason=\"{s}\"\n",
            .{
                self.recommended.label(),
                self.os_supported,
                self.nvme_count,
                self.amd_gpu_count,
                self.nvme_with_p2pdma,
                self.gpu_with_p2pdma,
                self.gpu_with_large_bar,
                self.max_gpu_bar_bytes / (1024 * 1024),
                self.same_root_or_switch_pair,
                self.has_dmabuf,
                self.has_kfd_topology,
                self.reason,
            },
        );
    }
};

pub fn parseHexU32(raw: []const u8) ?u32 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const no_prefix = if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X"))
        trimmed[2..]
    else
        trimmed;
    if (no_prefix.len == 0) return null;
    return std.fmt.parseInt(u32, no_prefix, 16) catch null;
}

/// Parse Linux PCI sysfs `resource` file lines (`start end flags`) and return the largest
/// prefetchable or regular BAR span in bytes (BAR0/BAR2 on AMD GPUs expose VRAM aperture size).
pub fn parseMaxPciBarBytes(resource_text: []const u8) u64 {
    var best: u64 = 0;
    var lines = std.mem.splitScalar(u8, resource_text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        var toks = std.mem.tokenizeAny(u8, trimmed, " \t");
        const start_s = toks.next() orelse continue;
        const end_s = toks.next() orelse continue;
        const start_no = if (std.mem.startsWith(u8, start_s, "0x")) start_s[2..] else start_s;
        const end_no = if (std.mem.startsWith(u8, end_s, "0x")) end_s[2..] else end_s;
        const start = std.fmt.parseInt(u64, start_no, 16) catch continue;
        const end = std.fmt.parseInt(u64, end_no, 16) catch continue;
        if (end > start) {
            const span = (end - start) +| 1;
            if (span > best) best = span;
        }
    }
    return best;
}

/// Parse `p2pdma/size` or `p2pdma/available` decimal/hex byte counts (supports `K`/`M`/`G` suffixes).
pub fn parseP2pDmaSizeBytes(raw: []const u8) u64 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0) return 0;
    if (std.mem.startsWith(u8, t, "0x") or std.mem.startsWith(u8, t, "0X")) {
        return std.fmt.parseInt(u64, t[2..], 16) catch 0;
    }
    var mult: u64 = 1;
    var digits = t;
    const last = t[t.len - 1];
    switch (last) {
        'K', 'k' => {
            mult = 1024;
            digits = t[0 .. t.len - 1];
        },
        'M', 'm' => {
            mult = 1024 * 1024;
            digits = t[0 .. t.len - 1];
        },
        'G', 'g' => {
            mult = 1024 * 1024 * 1024;
            digits = t[0 .. t.len - 1];
        },
        else => {},
    }
    const base = std.fmt.parseInt(u64, std.mem.trim(u8, digits, " \t"), 10) catch return 0;
    return base *| mult;
}

/// Extract the PCIe root-complex / upstream switch prefix from a sysfs device realpath,
/// e.g. `.../pci0000:c0/0000:c0:01.1/0000:c1:00.0/0000:c2:00.0` -> `pci0000:c0`.
pub fn extractPcieRootPrefix(sysfs_link: []const u8) []const u8 {
    var parts = std.mem.splitScalar(u8, sysfs_link, '/');
    while (parts.next()) |seg| {
        if (std.mem.startsWith(u8, seg, "pci") and seg.len > 4) return seg;
    }
    return "";
}

pub fn classifyP2pDma(
    allocator: std.mem.Allocator,
    os_supported: bool,
    nvme_devs: []const PciDeviceInfo,
    gpu_devs: []const PciDeviceInfo,
    has_dmabuf: bool,
    has_kfd_topology: bool,
) !P2pDmaReport {
    var rep = P2pDmaReport{
        .os_supported = os_supported,
        .nvme_count = nvme_devs.len,
        .amd_gpu_count = gpu_devs.len,
        .has_dmabuf = has_dmabuf,
        .has_kfd_topology = has_kfd_topology,
    };

    for (nvme_devs) |nd| {
        if (nd.has_p2pdma_attr and nd.p2pdma_mem_bytes > 0) rep.nvme_with_p2pdma += 1;
    }
    for (gpu_devs) |gd| {
        if (gd.has_p2pdma_attr and gd.p2pdma_mem_bytes > 0) rep.gpu_with_p2pdma += 1;
        if (gd.bar_size_bytes > rep.max_gpu_bar_bytes) rep.max_gpu_bar_bytes = gd.bar_size_bytes;
        if (gd.bar_size_bytes >= LARGE_BAR_MIN_BYTES) rep.gpu_with_large_bar = true;
    }
    outer: for (nvme_devs) |nd| {
        if (nd.pcie_switch_prefix.len == 0) continue;
        for (gpu_devs) |gd| {
            if (gd.pcie_switch_prefix.len > 0 and std.mem.eql(u8, nd.pcie_switch_prefix, gd.pcie_switch_prefix)) {
                rep.same_root_or_switch_pair = true;
                break :outer;
            }
        }
    }

    if (!os_supported) {
        rep.recommended = .pinned_ram_bounce;
        rep.reason = try allocator.dupe(u8, "non-linux host; using aligned no-cache pread/pwrite bounce");
        return rep;
    }
    if (rep.nvme_count == 0 or rep.amd_gpu_count == 0) {
        rep.recommended = .pinned_ram_bounce;
        rep.reason = try allocator.dupe(u8, "missing NVMe or AMD GPU PCI device in sysfs");
        return rep;
    }
    if ((rep.nvme_with_p2pdma > 0 or rep.gpu_with_p2pdma > 0) and rep.same_root_or_switch_pair and rep.has_kfd_topology) {
        rep.recommended = .p2pdma_direct;
        rep.reason = try allocator.dupe(u8, "sysfs p2pdma aperture and shared PCIe root detected (requires runtime pci_p2pdma/dmabuf grant)");
        return rep;
    }
    if (rep.gpu_with_large_bar and rep.has_dmabuf and rep.has_kfd_topology) {
        rep.recommended = .dmabuf_bar1_bounce;
        rep.reason = try allocator.dupe(u8, "no p2pdma aperture; large KFD BAR1 + dmabuf available");
        return rep;
    }
    rep.recommended = .pinned_ram_bounce;
    rep.reason = try allocator.dupe(u8, "no p2pdma/large-BAR dmabuf path; using O_DIRECT io_uring pinned-RAM bounce");
    return rep;
}

fn readSmallFileAlloc(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8) ?[]u8 {
    return dir.readFileAlloc(io, sub_path, allocator, .limited(64 * 1024)) catch null;
}

fn pathExistsDir(io: std.Io, abs_path: []const u8) bool {
    var d = std.Io.Dir.openDirAbsolute(io, abs_path, .{}) catch return false;
    d.close(io);
    return true;
}

pub fn probeP2pDmaAt(
    allocator: std.mem.Allocator,
    io: std.Io,
    os_supported: bool,
    sysfs_pci_root: []const u8,
    kfd_nodes_root: []const u8,
    dmabuf_root: []const u8,
    dma_heap_root: []const u8,
) !P2pDmaReport {
    var nvme_devs: std.ArrayList(PciDeviceInfo) = .empty;
    defer {
        for (nvme_devs.items) |*d| d.deinit(allocator);
        nvme_devs.deinit(allocator);
    }
    var gpu_devs: std.ArrayList(PciDeviceInfo) = .empty;
    defer {
        for (gpu_devs.items) |*d| d.deinit(allocator);
        gpu_devs.deinit(allocator);
    }

    const has_kfd = pathExistsDir(io, kfd_nodes_root);
    const has_dmabuf = pathExistsDir(io, dmabuf_root) or pathExistsDir(io, dma_heap_root);

    if (std.Io.Dir.openDirAbsolute(io, sysfs_pci_root, .{ .iterate = true })) |pci_dir_val| {
        var pci_dir = pci_dir_val;
        defer pci_dir.close(io);

        var it = pci_dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.name.len == 0 or entry.name[0] == '.') continue;
            var dev_dir = pci_dir.openDir(io, entry.name, .{}) catch continue;
            defer dev_dir.close(io);

            const class_txt = readSmallFileAlloc(allocator, io, dev_dir, "class") orelse continue;
            defer allocator.free(class_txt);
            const class_hex = parseHexU32(class_txt) orelse continue;

            const vendor_txt = readSmallFileAlloc(allocator, io, dev_dir, "vendor");
            defer if (vendor_txt) |v| allocator.free(v);
            const vendor_hex: u32 = if (vendor_txt) |v| (parseHexU32(v) orelse 0) else 0;

            const is_nvme = ((class_hex >> 8) == 0x0108);
            const is_amd_gpu = (vendor_hex == 0x1002 and ((class_hex >> 16) == 0x03));
            if (!is_nvme and !is_amd_gpu) continue;

            var has_p2p = false;
            var p2p_bytes: u64 = 0;
            if (dev_dir.openDir(io, "p2pdma", .{})) |p2p_dir_val| {
                var p2p_dir = p2p_dir_val;
                defer p2p_dir.close(io);
                has_p2p = true;
                if (readSmallFileAlloc(allocator, io, p2p_dir, "size") orelse readSmallFileAlloc(allocator, io, p2p_dir, "available")) |sz_txt| {
                    defer allocator.free(sz_txt);
                    p2p_bytes = parseP2pDmaSizeBytes(sz_txt);
                }
            } else |_| {}

            var bar_bytes: u64 = 0;
            if (readSmallFileAlloc(allocator, io, dev_dir, "resource")) |res_txt| {
                defer allocator.free(res_txt);
                bar_bytes = parseMaxPciBarBytes(res_txt);
            }

            var numa_node: i32 = -1;
            if (readSmallFileAlloc(allocator, io, dev_dir, "numa_node")) |nn_txt| {
                defer allocator.free(nn_txt);
                numa_node = std.fmt.parseInt(i32, std.mem.trim(u8, nn_txt, " \t\r\n"), 10) catch -1;
            }

            var prefix_buf: [64]u8 = undefined;
            var prefix_slice: []const u8 = "";
            if (readSmallFileAlloc(allocator, io, dev_dir, "pcie_root")) |pr_txt| {
                defer allocator.free(pr_txt);
                const t = std.mem.trim(u8, pr_txt, " \t\r\n");
                if (t.len > 0 and t.len <= prefix_buf.len) {
                    @memcpy(prefix_buf[0..t.len], t);
                    prefix_slice = prefix_buf[0..t.len];
                }
            } else {
                var link_buf: [std.fs.max_path_bytes]u8 = undefined;
                if (pci_dir.readLink(io, entry.name, &link_buf)) |ln| {
                    const ext = extractPcieRootPrefix(link_buf[0..ln]);
                    if (ext.len > 0 and ext.len <= prefix_buf.len) {
                        @memcpy(prefix_buf[0..ext.len], ext);
                        prefix_slice = prefix_buf[0..ext.len];
                    }
                } else |_| {}
            }

            const info = PciDeviceInfo{
                .bdf = try allocator.dupe(u8, entry.name),
                .class_hex = class_hex,
                .vendor_hex = vendor_hex,
                .is_nvme = is_nvme,
                .is_amd_gpu = is_amd_gpu,
                .has_p2pdma_attr = has_p2p,
                .p2pdma_mem_bytes = p2p_bytes,
                .bar_size_bytes = bar_bytes,
                .pcie_switch_prefix = try allocator.dupe(u8, prefix_slice),
                .numa_node = numa_node,
            };
            if (is_nvme) {
                try nvme_devs.append(allocator, info);
            } else {
                try gpu_devs.append(allocator, info);
            }
        }
    } else |_| {}

    return classifyP2pDma(allocator, os_supported, nvme_devs.items, gpu_devs.items, has_dmabuf, has_kfd);
}

pub fn probeP2pDma(allocator: std.mem.Allocator) !P2pDmaReport {
    if (comptime !is_linux) {
        return classifyP2pDma(allocator, false, &.{}, &.{}, false, false);
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    return probeP2pDmaAt(
        allocator,
        io,
        true,
        DEFAULT_SYSFS_PCI_ROOT,
        DEFAULT_KFD_NODES_ROOT,
        DEFAULT_DMABUF_ROOT,
        DEFAULT_DMA_HEAP_ROOT,
    );
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------

test "SsdExpertStore 4KiB alignment, CRC/bounds validation, reopen, and async batch reads" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(@as(usize, 4096), alignSlabSize(1));
    try std.testing.expectEqual(@as(usize, 4096), alignSlabSize(4096));
    try std.testing.expectEqual(@as(usize, 8192), alignSlabSize(4097));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir = path_buf[0..dir_len];

    // Write 2 layers x 36 experts (>1 wave if batched >64) with unpadded payload size 5123 B.
    const n_layers: usize = 2;
    const n_exp: usize = 36;
    const payload_len: usize = 5123;
    var store = try SsdExpertStore.create(allocator, .{
        .dir = dir,
        .filename = "unit_experts.slab",
        .num_layers = n_layers,
        .num_experts = n_exp,
        .slot_stride_bytes = payload_len,
        .unlink_on_deinit = false,
        .probe_p2pdma = true,
    });
    const slab_path = try allocator.dupe(u8, store.filePath());
    defer {
        if (allocator.allocSentinel(u8, slab_path.len, 0)) |pz| {
            @memcpy(pz, slab_path);
            util.common.unlinkZ(pz.ptr);
            allocator.free(pz);
        } else |_| {}
        allocator.free(slab_path);
    }

    try std.testing.expectEqual(@as(usize, 8192), store.slot_stride_bytes);
    try std.testing.expectEqual(@as(u64, 0), store.payload_offset & (DISK_ALIGN - 1));
    try std.testing.expect(store.p2p_report != null);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try store.p2p_report.?.formatDiagnostic(&aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "[ssd-moe-p2pdma]") != null);

    const tmp_payload = try allocator.alloc(u8, payload_len);
    defer allocator.free(tmp_payload);
    for (0..n_layers) |l| {
        for (0..n_exp) |e| {
            for (0..payload_len) |i| {
                tmp_payload[i] = @truncate((l * 131 + e * 17 + i * 7) ^ 0xA5);
            }
            const off = try store.writeExpert(l, e, tmp_payload);
            try std.testing.expectEqual(@as(u64, 0), off & (DISK_ALIGN - 1));
        }
    }
    try store.flushHeaderAndIndex();
    store.deinit();

    // Reopen read-only and verify header/index/CRC + multi-wave async batch reads (72 > 64).
    var ro_store = try SsdExpertStore.openExistingReadOnly(allocator, slab_path, false);
    defer ro_store.deinit();

    const total = n_layers * n_exp;
    const dsts = try allocator.alloc([]align(DISK_ALIGN) u8, total);
    defer {
        for (dsts) |b| allocator.free(b);
        allocator.free(dsts);
    }
    const reqs = try allocator.alloc(ReadReq, total);
    defer allocator.free(reqs);
    for (0..n_layers) |l| {
        for (0..n_exp) |e| {
            const idx = l * n_exp + e;
            dsts[idx] = try allocAlignedSlab(allocator, payload_len);
            reqs[idx] = .{
                .layer_idx = @intCast(l),
                .expert_idx = @intCast(e),
                .dst = dsts[idx],
                .verify_crc = true,
            };
        }
    }
    try ro_store.readExpertBatchSync(reqs);
    try std.testing.expectEqual(@as(u64, total), ro_store.stats.crc_checks);
    try std.testing.expectEqual(@as(u64, 0), ro_store.stats.crc_failures);
    for (0..n_layers) |l| {
        for (0..n_exp) |e| {
            const idx = l * n_exp + e;
            for (0..payload_len) |i| {
                const want: u8 = @truncate((l * 131 + e * 17 + i * 7) ^ 0xA5);
                try std.testing.expectEqual(want, dsts[idx][i]);
            }
        }
    }

    // Async single-wave submit + wait API.
    var pend = try ro_store.submitReadBatch(reqs[0..4]);
    try ro_store.waitReadBatch(&pend);

    // Out-of-bounds, too-small buffer, and corrupted CRC must be rejected.
    try std.testing.expectError(error.OutOfBounds, ro_store.slotOffset(n_layers, 0));
    const tiny = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), DISK_ALIGN);
    defer allocator.free(tiny);
    try std.testing.expectError(error.BufferTooSmall, ro_store.readExpertVerified(0, 0, tiny));

    // Corrupt one payload byte on disk and verify CRC mismatch detection.
    const slab_z = try allocator.allocSentinel(u8, slab_path.len, 0);
    defer allocator.free(slab_z);
    @memcpy(slab_z, slab_path);
    const rw_fd = try util.common.openFd(slab_z.ptr, .rdwr_creat, 0o600);
    defer util.common.closeFd(rw_fd);
    const off0 = try ro_store.slotOffset(0, 0);
    var bad_byte: [1]u8 = .{0};
    try util.common.preadExactFd(rw_fd, &bad_byte, off0 + 13);
    bad_byte[0] ^= 0xFF;
    try util.common.pwriteExactFd(rw_fd, &bad_byte, off0 + 13);
    try std.testing.expectError(error.SlabCrcMismatch, ro_store.readExpertVerified(0, 0, dsts[0]));

    // Smaller-layer payload written into a larger shared slot stride must zero-pad to full stride
    // so full-stride pool reads on the final slot never hit short-read EOF.
    var shared_store = try SsdExpertStore.create(allocator, .{
        .dir = dir,
        .filename = "shared_stride.slab",
        .num_layers = 2,
        .num_experts = 1,
        .slot_stride_bytes = 12288,
        .unlink_on_deinit = true,
        .probe_p2pdma = false,
    });
    defer shared_store.deinit();
    // Ephemeral slab (unlink_on_deinit=true) must already be unlinked on open so SIGKILL leaves zero orphans.
    try std.testing.expect(shared_store.unlinked_on_open);
    {
        const reopened = openSlabReadOnlyDirectOrBuffered(shared_store.path_z.ptr);
        try std.testing.expectError(error.OpenFailed, reopened);
    }
    var small_payload: [1000]u8 = undefined;
    for (&small_payload, 0..) |*b, i| b.* = @truncate(i ^ 0x5A);
    const last_off = try shared_store.writeExpert(1, 0, &small_payload);
    const last_en = try shared_store.getEntry(1, 0);
    try std.testing.expectEqual(@as(u32, 1000), last_en.payload_len);
    try std.testing.expectEqual(@as(u32, 12288), last_en.padded_len);
    const full_dst = try allocAlignedSlab(allocator, 12288);
    defer allocator.free(full_dst);
    try util.common.preadExactFd(shared_store.fd, full_dst, last_off);
    try shared_store.verifyBufferForOffset(last_off, full_dst);
    try std.testing.expectEqualSlices(u8, &small_payload, full_dst[0..1000]);
    for (full_dst[1000..]) |z| try std.testing.expectEqual(@as(u8, 0), z);
}

test "P2PDMA probe parser classifies p2pdma_direct, dmabuf_bar1_bounce, and pinned_ram_bounce" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(@as(?u32, 0x010802), parseHexU32("0x010802\n"));
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024 * 1024), parseMaxPciBarBytes(
        \\0x00000000f0000000 0x00000000f00fffff 0x00040200
        \\0x0000008000000000 0x00000087ffffffff 0x0014220c
    ));
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024), parseP2pDmaSizeBytes("16M\n"));
    try std.testing.expectEqualStrings("pci0000:c0", extractPcieRootPrefix("../../../devices/pci0000:c0/0000:c0:01.1/0000:c1:00.0"));

    // Build synthetic sysfs trees inside tmpDir for full end-to-end scanner coverage.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    try tmp.dir.createDirPath(io, "pci/0000:c1:00.0/p2pdma");
    try tmp.dir.writeFile(io, .{ .sub_path = "pci/0000:c1:00.0/class", .data = "0x010802\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pci/0000:c1:00.0/vendor", .data = "0x144d\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pci/0000:c1:00.0/pcie_root", .data = "pci0000:c0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pci/0000:c1:00.0/p2pdma/size", .data = "64M\n" });

    try tmp.dir.createDirPath(io, "pci/0000:c2:00.0");
    try tmp.dir.writeFile(io, .{ .sub_path = "pci/0000:c2:00.0/class", .data = "0x038000\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pci/0000:c2:00.0/vendor", .data = "0x1002\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pci/0000:c2:00.0/pcie_root", .data = "pci0000:c0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "pci/0000:c2:00.0/resource",
        .data = "0x0000008000000000 0x00000087ffffffff 0x0014220c\n",
    });

    try tmp.dir.createDirPath(io, "kfd/nodes");
    try tmp.dir.createDirPath(io, "dmabuf");

    const pci_p = try std.fmt.allocPrint(allocator, "{s}/pci", .{root});
    defer allocator.free(pci_p);
    const kfd_p = try std.fmt.allocPrint(allocator, "{s}/kfd/nodes", .{root});
    defer allocator.free(kfd_p);
    const dmabuf_p = try std.fmt.allocPrint(allocator, "{s}/dmabuf", .{root});
    defer allocator.free(dmabuf_p);
    const missing_p = try std.fmt.allocPrint(allocator, "{s}/missing", .{root});
    defer allocator.free(missing_p);

    // 1. p2pdma_direct when NVMe exposes p2pdma on shared root + KFD present.
    var r_p2p = try probeP2pDmaAt(allocator, io, true, pci_p, kfd_p, dmabuf_p, missing_p);
    defer r_p2p.deinit(allocator);
    try std.testing.expectEqual(P2pTransport.p2pdma_direct, r_p2p.recommended);
    try std.testing.expect(r_p2p.same_root_or_switch_pair);
    try std.testing.expectEqual(@as(usize, 1), r_p2p.nvme_with_p2pdma);

    // 2. non-linux always selects pinned_ram_bounce.
    var r_mac = try probeP2pDmaAt(allocator, io, false, pci_p, kfd_p, dmabuf_p, missing_p);
    defer r_mac.deinit(allocator);
    try std.testing.expectEqual(P2pTransport.pinned_ram_bounce, r_mac.recommended);

    // 3. No p2pdma dir + large BAR + dmabuf + KFD -> dmabuf_bar1_bounce.
    try tmp.dir.deleteTree(io, "pci/0000:c1:00.0/p2pdma");
    var r_bar = try probeP2pDmaAt(allocator, io, true, pci_p, kfd_p, dmabuf_p, missing_p);
    defer r_bar.deinit(allocator);
    try std.testing.expectEqual(P2pTransport.dmabuf_bar1_bounce, r_bar.recommended);
    try std.testing.expect(r_bar.gpu_with_large_bar);

    // 4. Without dmabuf/KFD -> pinned_ram_bounce.
    var r_ram = try probeP2pDmaAt(allocator, io, true, pci_p, missing_p, missing_p, missing_p);
    defer r_ram.deinit(allocator);
    try std.testing.expectEqual(P2pTransport.pinned_ram_bounce, r_ram.recommended);
}

test "SsdExpertStore rejects overlapping async read batches until waited" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    var store = try SsdExpertStore.create(allocator, .{
        .dir = dir,
        .num_layers = 1,
        .num_experts = 2,
        .slot_stride_bytes = DISK_ALIGN,
        .probe_p2pdma = false,
    });
    defer store.deinit();

    const payload = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), DISK_ALIGN);
    defer allocator.free(payload);
    @memset(payload, 0xA5);
    _ = try store.writeExpert(0, 0, payload);
    try store.flushHeaderAndIndex();

    const dst = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), DISK_ALIGN);
    defer allocator.free(dst);
    const reqs = [_]ReadReq{.{ .layer_idx = 0, .expert_idx = 0, .dst = dst, .verify_crc = true }};

    // Simulate an outstanding async io_uring batch; second submit must fail closed.
    store.batch_in_flight = true;
    try std.testing.expectError(error.BatchInFlight, store.submitReadBatch(&reqs));

    // Also test waitReadBatch on an empty/drained flight slot resets the guard.
    var empty_ops = try allocator.alloc(vpage.DirectIoRing.IoOp, 1);
    const empty_entries = try allocator.alloc(SlabEntry, 1);
    const empty_reqs = try allocator.alloc(ReadReq, 1);
    empty_ops[0] = .{ .op = .read, .buf = dst.ptr, .len = DISK_ALIGN, .offset = store.entries[0].file_offset };
    empty_entries[0] = store.entries[0];
    empty_reqs[0] = reqs[0];
    var synth = PendingBatch{
        .ops = empty_ops,
        .entries = empty_entries,
        .reqs = empty_reqs,
        .pending_cqes = 1,
    };
    if (comptime !is_linux) {
        // On non-Linux, io_ring.waitBatch returns immediately; read synchronously first so CRC matches.
        try util.common.preadExactFd(store.fd, dst, store.entries[0].file_offset);
        try store.waitReadBatch(&synth);
        try std.testing.expect(!store.batch_in_flight);
    } else {
        synth.deinit(allocator);
        store.batch_in_flight = false;
    }

    // Real sequential batch submission works cleanly (and rejects a second concurrent submit on io_uring).
    var b1 = try store.submitReadBatch(&reqs);
    if (b1.pending_cqes > 0) {
        try std.testing.expectError(error.BatchInFlight, store.submitReadBatch(&reqs));
    }
    try store.waitReadBatch(&b1);
    try std.testing.expect(!store.batch_in_flight);
    try std.testing.expectEqual(@as(u8, 0xA5), dst[0]);
}

test "CRC32C matches std.hash.crc.Crc32Iscsi across sizes/alignments and legacy IEEE slabs still load" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const total_len: usize = 1024 * 1024 + 37;
    const buf = try allocator.alloc(u8, total_len);
    defer allocator.free(buf);
    var prng = std.Random.DefaultPrng.init(0x5A17_C32C);
    prng.random().bytes(buf);

    // Exhaustive edge sizes + unaligned slices + 1 MiB+ buffers.
    const test_lens = [_]usize{ 0, 1, 2, 3, 7, 8, 9, 15, 63, 64, 4095, 4096, 4097, 65535, 65536, 1024 * 1024, 1024 * 1024 + 13 };
    for (test_lens) |len| {
        const expected = Crc32cRef.hash(buf[0..len]);
        try std.testing.expectEqual(expected, computeCrc32c(buf[0..len]));
        if (len + 7 <= buf.len) {
            for ([_]usize{ 1, 3, 7 }) |off| {
                const exp_un = Crc32cRef.hash(buf[off .. off + len]);
                try std.testing.expectEqual(exp_un, computeCrc32c(buf[off .. off + len]));
            }
        }
    }

    // Legacy IEEE slab (`flags = 0`) remains 100% readable and verified via IEEE Crc32.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    var legacy = try SsdExpertStore.create(allocator, .{
        .dir = dir,
        .filename = "legacy_ieee.slab",
        .num_layers = 1,
        .num_experts = 1,
        .slot_stride_bytes = DISK_ALIGN,
        .unlink_on_deinit = false,
        .probe_p2pdma = false,
    });
    legacy.use_crc32c = false;
    _ = try legacy.writeExpert(0, 0, buf[0..512]);
    try legacy.flushHeaderAndIndex();
    const legacy_path = try allocator.dupe(u8, legacy.filePath());
    defer allocator.free(legacy_path);
    legacy.deinit();

    var reopened = try SsdExpertStore.openExistingReadOnly(allocator, legacy_path, false);
    defer reopened.deinit();
    try std.testing.expect(!reopened.use_crc32c);
    const dst = try allocAlignedSlab(allocator, DISK_ALIGN);
    defer allocator.free(dst);
    const payload = try reopened.readExpertVerified(0, 0, dst);
    try std.testing.expectEqualSlices(u8, buf[0..512], payload);
    util.common.unlinkZ(reopened.path_z.ptr);
}

test "CRC32C single-thread throughput microbench" {
    const allocator = std.testing.allocator;
    const slab_len: usize = 4 * 1024 * 1024;
    const buf = try allocator.alloc(u8, slab_len);
    defer allocator.free(buf);
    var prng = std.Random.DefaultPrng.init(0xBEEF_1234);
    prng.random().bytes(buf);

    const iters: usize = 16;
    const t0 = util.common.nowNs();
    var acc_c: u32 = 0;
    for (0..iters) |_| acc_c ^= computeCrc32c(buf);
    const dt_c: u64 = @intCast(@max(@as(i128, 1), util.common.nowNs() - t0));

    const t1 = util.common.nowNs();
    var acc_i: u32 = 0;
    for (0..iters) |_| acc_i ^= computeCrc32(buf);
    const dt_i: u64 = @intCast(@max(@as(i128, 1), util.common.nowNs() - t1));

    const total_gb = @as(f64, @floatFromInt(slab_len * iters)) / (1024.0 * 1024.0 * 1024.0);
    std.debug.print("[crc-bench] hw_crc32c={} crc32c={d:.2}GB/s ieee={d:.2}GB/s (acc={x}/{x})\n", .{
        hasHardwareCrc32c(),
        total_gb / (@as(f64, @floatFromInt(dt_c)) / 1.0e9),
        total_gb / (@as(f64, @floatFromInt(dt_i)) / 1.0e9),
        acc_c,
        acc_i,
    });
}

test "SlabLayout and header/entry validation reject bad magic, version, flags, CRC, alignment, and truncation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // Checked alignment overflow protection.
    try std.testing.expectEqual(@as(usize, 4096), try checkedAlignSlabSize(1));
    try std.testing.expectEqual(@as(usize, 4096), try checkedAlignSlabSize(4096));
    try std.testing.expectError(error.Overflow, checkedAlignSlabSize(std.math.maxInt(usize)));

    // SlabLayout geometry + overflow bounds.
    const layout = try SlabLayout.compute(2, 128, 5000);
    try std.testing.expectEqual(@as(usize, 256), layout.entry_count);
    try std.testing.expectEqual(@as(usize, 8192), layout.slot_stride_bytes);
    try std.testing.expectEqual(@as(usize, 256 * 32), layout.raw_index_bytes);
    try std.testing.expectEqual(@as(usize, 8192), layout.padded_index_bytes);
    try std.testing.expectEqual(@as(u64, 4096 + 8192), layout.payload_offset);
    try std.testing.expectEqual(layout.payload_offset, try layout.offsetFor(0, 0));
    try std.testing.expectEqual(layout.payload_offset + 8192, try layout.offsetFor(0, 1));
    try std.testing.expectEqual(layout.payload_offset + 128 * 8192, try layout.offsetFor(1, 0));
    try std.testing.expectError(error.OutOfBounds, layout.offsetFor(2, 0));
    try std.testing.expectError(error.InvalidArgs, SlabLayout.compute(0, 4, 4096));
    try std.testing.expectError(error.InvalidArgs, SlabLayout.compute(1, 0, 4096));
    try std.testing.expectError(error.InvalidArgs, SlabLayout.compute(1, 4, 0));
    try std.testing.expectError(error.Overflow, SlabLayout.compute(1000, 1000, std.math.maxInt(usize) - 8192));

    // Header validation matrix.
    const valid_hdr = encodeHeader(.{
        .flags = HEADER_FLAG_CRC32C,
        .num_layers = 2,
        .num_experts = 4,
        .slot_stride_bytes = 8192,
        .payload_offset = 8192,
        .entry_count = 8,
        .index_crc32 = 0x1234_5678,
    });
    const parsed_layout = try validateSlabHeader(valid_hdr);
    try std.testing.expectEqual(@as(usize, 8), parsed_layout.entry_count);

    var bad_magic = valid_hdr;
    bad_magic.magic[0] = 'X';
    try std.testing.expectError(error.InvalidSlabMagic, validateSlabHeader(bad_magic));

    var bad_ver = valid_hdr;
    bad_ver.version = SLAB_VERSION + 1;
    bad_ver.header_crc32 = computeHeaderCrc32(bad_ver);
    try std.testing.expectError(error.UnsupportedSlabVersion, validateSlabHeader(bad_ver));

    var bad_flags = valid_hdr;
    bad_flags.flags = HEADER_FLAG_CRC32C | (1 << 7);
    bad_flags.header_crc32 = computeHeaderCrc32(bad_flags);
    try std.testing.expectError(error.UnsupportedSlabFlags, validateSlabHeader(bad_flags));

    var bad_crc = valid_hdr;
    bad_crc.index_crc32 ^= 1;
    try std.testing.expectError(error.SlabHeaderCorrupt, validateSlabHeader(bad_crc));

    var bad_stride = valid_hdr;
    bad_stride.slot_stride_bytes = 4097;
    bad_stride.header_crc32 = computeHeaderCrc32(bad_stride);
    try std.testing.expectError(error.UnalignedSlabStride, validateSlabHeader(bad_stride));

    var bad_count = valid_hdr;
    bad_count.entry_count = 7;
    bad_count.header_crc32 = computeHeaderCrc32(bad_count);
    try std.testing.expectError(error.InvalidSlabHeader, validateSlabHeader(bad_count));

    var bad_poff = valid_hdr;
    bad_poff.payload_offset = 4096 + 128;
    bad_poff.header_crc32 = computeHeaderCrc32(bad_poff);
    try std.testing.expectError(error.InvalidSlabHeader, validateSlabHeader(bad_poff));

    // Entry validation matrix.
    const good_en = SlabEntry{
        .layer_idx = 0,
        .expert_idx = 1,
        .flags = ENTRY_FLAG_VALID,
        .file_offset = 16384,
        .payload_len = 5000,
        .padded_len = 8192,
        .crc32 = 0xDEAD_BEEF,
    };
    try validateSlabEntry(good_en, 0, 1, 16384, 8192, 24576);
    try std.testing.expectError(error.SlabFileTruncated, validateSlabEntry(good_en, 0, 1, 16384, 8192, 24575));

    var bad_en = good_en;
    bad_en.flags = ENTRY_FLAG_VALID | (1 << 3);
    try std.testing.expectError(error.InvalidSlabEntry, validateSlabEntry(bad_en, 0, 1, 16384, 8192, 24576));

    bad_en = good_en;
    bad_en.expert_idx = 2;
    try std.testing.expectError(error.InvalidSlabEntry, validateSlabEntry(bad_en, 0, 1, 16384, 8192, 24576));

    bad_en = good_en;
    bad_en.file_offset = 8192; // overlapping/wrong grid slot
    try std.testing.expectError(error.InvalidSlabEntry, validateSlabEntry(bad_en, 0, 1, 16384, 8192, 24576));

    bad_en = good_en;
    bad_en.padded_len = 5000; // unaligned padded length
    try std.testing.expectError(error.InvalidSlabEntry, validateSlabEntry(bad_en, 0, 1, 16384, 8192, 24576));

    bad_en = good_en;
    bad_en.payload_len = 8193;
    try std.testing.expectError(error.InvalidSlabEntry, validateSlabEntry(bad_en, 0, 1, 16384, 8192, 24576));

    // On-disk reopen rejects corrupted header, corrupted index, and version bump.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    var store = try SsdExpertStore.create(allocator, .{
        .dir = dir,
        .filename = "hdr_validate.slab",
        .num_layers = 1,
        .num_experts = 2,
        .slot_stride_bytes = 4096,
        .unlink_on_deinit = false,
        .probe_p2pdma = false,
    });
    const slab_path = try allocator.dupe(u8, store.filePath());
    defer allocator.free(slab_path);
    var slab_data: [256]u8 = undefined;
    @memset(&slab_data, 0x3C);
    _ = try store.writeExpert(0, 0, &slab_data);
    try store.flushHeaderAndIndex();
    store.deinit();

    const slab_z = try allocator.dupeSentinel(u8, slab_path, 0);
    defer allocator.free(slab_z);
    defer util.common.unlinkZ(slab_z.ptr);

    // Flip index byte -> SlabIndexCorrupt after keeping header CRC valid?
    // First flip header magic byte -> InvalidSlabMagic.
    const rw_fd = try util.common.openFd(slab_z.ptr, .rdwr_creat, 0o600);
    defer util.common.closeFd(rw_fd);

    const hdr_sec = try allocAlignedSlab(allocator, DISK_ALIGN);
    defer allocator.free(hdr_sec);
    try util.common.preadExactFd(rw_fd, hdr_sec, 0);
    var orig_hdr: [DISK_ALIGN]u8 = undefined;
    @memcpy(&orig_hdr, hdr_sec);

    // 1. Corrupt header magic.
    hdr_sec[0] = 'Z';
    try util.common.pwriteExactFd(rw_fd, hdr_sec, 0);
    try std.testing.expectError(error.InvalidSlabMagic, SsdExpertStore.openExistingReadOnly(allocator, slab_path, false));

    // 2. Corrupt version (recompute header CRC so version error surfaces specifically).
    @memcpy(hdr_sec, &orig_hdr);
    var bad_on_disk = std.mem.bytesToValue(SlabFileHeader, hdr_sec[0..@sizeOf(SlabFileHeader)]);
    bad_on_disk.version = 99;
    bad_on_disk.header_crc32 = computeHeaderCrc32(bad_on_disk);
    @memcpy(hdr_sec[0..@sizeOf(SlabFileHeader)], std.mem.asBytes(&bad_on_disk));
    try util.common.pwriteExactFd(rw_fd, hdr_sec, 0);
    try std.testing.expectError(error.UnsupportedSlabVersion, SsdExpertStore.openExistingReadOnly(allocator, slab_path, false));

    // 3. Restore header, corrupt index byte -> SlabIndexCorrupt.
    try util.common.pwriteExactFd(rw_fd, &orig_hdr, 0);
    const idx_sec = try allocAlignedSlab(allocator, DISK_ALIGN);
    defer allocator.free(idx_sec);
    try util.common.preadExactFd(rw_fd, idx_sec, DISK_ALIGN);
    idx_sec[0] ^= 0xFF;
    try util.common.pwriteExactFd(rw_fd, idx_sec, DISK_ALIGN);
    try std.testing.expectError(error.SlabIndexCorrupt, SsdExpertStore.openExistingReadOnly(allocator, slab_path, false));
}
