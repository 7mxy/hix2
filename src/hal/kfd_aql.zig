const std = @import("std");
const linux = std.os.linux;
const build_options = @import("build_options");
const BLIT_COPY_RDNA1_HSACO: []const u8 = @embedFile("blit_copy_rdna1_hsaco");
const BLIT_COPY_RDNA2_HSACO: []const u8 = @embedFile("blit_copy_rdna2_hsaco");
const BLIT_COPY_RDNA3_HSACO: []const u8 = @embedFile("blit_copy_rdna3_hsaco");
const BLIT_HALF_BYTES: usize = 16 * 1024 * 1024;
const BLIT_STAGE_BYTES: usize = 2 * BLIT_HALF_BYTES;
const BlitCopyArgs = extern struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
};
const BlitBatchArgs = extern struct {
    descs_va: u64,
    count_va: u64,
    max_descs: u32,
    pad: u32 = 0,
};
comptime {
    if (@sizeOf(BlitBatchArgs) != 24) @compileError("BlitBatchArgs must be 24 bytes");
}
const hal = @import("hal.zig");
const sdma = @import("sdma.zig");
const step_pipeline = @import("../sched/step_pipeline.zig");
pub const elf_hsaco = @import("elf_hsaco.zig");

const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
const HSA_PACKET_TYPE_BARRIER_AND: u16 = 3;
const HSA_PACKET_HEADER_BARRIER_SHIFT: u4 = 8;
const HSA_PACKET_HEADER_SCACQUIRE_SHIFT: u4 = 9;
const HSA_PACKET_HEADER_SCRELEASE_SHIFT: u4 = 11;
const HSA_FENCE_SCOPE_NONE: u16 = 0;
const HSA_FENCE_SCOPE_AGENT: u16 = 1;
const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

fn buildPacketHeader(pkt_type: u16, opts: hal.DispatchOpts, acq: hal.FenceScope, rel: hal.FenceScope) u16 {
    var header: u16 = pkt_type;
    if (opts.barrier) header |= @as(u16, 1) << HSA_PACKET_HEADER_BARRIER_SHIFT;
    header |= @as(u16, @backingInt(acq)) << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
    header |= @as(u16, @backingInt(rel)) << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
    return header;
}

fn buildDispatchHeader(opts: hal.DispatchOpts, acq: hal.FenceScope, rel: hal.FenceScope) u16 {
    return buildPacketHeader(HSA_PACKET_TYPE_KERNEL_DISPATCH, opts, acq, rel);
}

fn buildBarrierHeader(opts: hal.DispatchOpts, acq: hal.FenceScope, rel: hal.FenceScope) u16 {
    return buildPacketHeader(HSA_PACKET_TYPE_BARRIER_AND, opts, acq, rel);
}

const QUEUE_PACKETS: u32 = 65536;
const RING_BYTES: usize = @as(usize, QUEUE_PACKETS) * 64;
const KERNARG_RING_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_CWSR_SIZE: u32 = 0x17ef000;
const DEFAULT_CTL_STACK_SIZE: u32 = 0x7000;

const KFD_IOC_QUEUE_TYPE_SDMA: u32 = 0x1;
const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
const KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID: u32 = 0x4;
const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;
const KFD_MAX_QUEUE_PRIORITY: u32 = 15;
pub const KFD_QUEUE_PRIORITY_LOW: u32 = 3;
pub const KFD_QUEUE_PRIORITY_MEDIUM: u32 = 7;
pub const KFD_QUEUE_PRIORITY_HIGH: u32 = 11;
pub const KFD_QUEUE_PRIORITY_REALTIME: u32 = KFD_MAX_QUEUE_PRIORITY;
pub const KFD_MAX_CU_MASK_BITS: u32 = 1024;
pub const KFD_MAX_CU_MASK_WORDS: usize = KFD_MAX_CU_MASK_BITS / 32;

const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;
const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;

fn kfdIoc(comptime dir: u32, comptime nr: u8, comptime T: type) u32 {
    return (dir << 30) | (@as(u32, @sizeOf(T)) << 16) | (@as(u32, 'K') << 8) | nr;
}
fn kfdIor(comptime nr: u8, comptime T: type) u32 {
    return kfdIoc(2, nr, T);
}
fn kfdIow(comptime nr: u8, comptime T: type) u32 {
    return kfdIoc(1, nr, T);
}
fn kfdIowr(comptime nr: u8, comptime T: type) u32 {
    return kfdIoc(3, nr, T);
}
const drmIow = hal.drmIow;
const drmIowr = hal.drmIowr;

const KfdGetVersionArgs = extern struct {
    major_version: u32 = 0,
    minor_version: u32 = 0,
};

const KfdCreateQueueArgs = extern struct {
    ring_base_address: u64,
    write_pointer_address: u64,
    read_pointer_address: u64,
    doorbell_offset: u64 = 0,
    ring_size: u32,
    gpu_id: u32,
    queue_type: u32,
    queue_percentage: u32,
    queue_priority: u32,
    queue_id: u32 = 0,
    eop_buffer_address: u64,
    eop_buffer_size: u64,
    ctx_save_restore_address: u64,
    ctx_save_restore_size: u32,
    ctl_stack_size: u32,
    sdma_engine_id: u32 = 0,
    metadata_ring_size: u32 = 0,
};

const KfdCreateQueueArgs14 = extern struct {
    ring_base_address: u64,
    write_pointer_address: u64,
    read_pointer_address: u64,
    doorbell_offset: u64 = 0,
    ring_size: u32,
    gpu_id: u32,
    queue_type: u32,
    queue_percentage: u32,
    queue_priority: u32,
    queue_id: u32 = 0,
    eop_buffer_address: u64 = 0,
    eop_buffer_size: u64 = 0,
    ctx_save_restore_address: u64 = 0,
    ctx_save_restore_size: u32 = 0,
    ctl_stack_size: u32 = 0,
};

const KfdDestroyQueueArgs = extern struct {
    queue_id: u32,
    pad: u32 = 0,
};

const KfdSetMemoryPolicyArgs = extern struct {
    alternate_aperture_base: u64,
    alternate_aperture_size: u64,
    gpu_id: u32,
    default_policy: u32,
    alternate_policy: u32,
    misc_process_flag: u32 = 0,
};

const KfdProcessDeviceApertures = extern struct {
    lds_base: u64 = 0,
    lds_limit: u64 = 0,
    scratch_base: u64 = 0,
    scratch_limit: u64 = 0,
    gpuvm_base: u64 = 0,
    gpuvm_limit: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

const KfdGetProcessAperturesNewArgs = extern struct {
    kfd_process_device_apertures_ptr: u64,
    num_of_nodes: u32,
    pad: u32 = 0,
};

const KfdAcquireVmArgs = extern struct {
    drm_fd: u32,
    gpu_id: u32,
};

const KfdAllocMemoryOfGpuArgs = extern struct {
    va_addr: u64,
    size: u64,
    handle: u64 = 0,
    mmap_offset: u64 = 0,
    gpu_id: u32,
    flags: u32,
};

const KfdFreeMemoryOfGpuArgs = extern struct {
    handle: u64,
};

const KfdMapMemoryToGpuArgs = extern struct {
    handle: u64,
    device_ids_array_ptr: u64,
    n_devices: u32,
    n_success: u32 = 0,
};

const KfdImportDmabufArgs = extern struct {
    va_addr: u64,
    handle: u64 = 0,
    gpu_id: u32,
    dmabuf_fd: u32,
};

const KfdSetCuMaskArgs = extern struct {
    queue_id: u32,
    num_cu_mask: u32,
    cu_mask_ptr: u64,
};

const KfdSvmAttr = extern struct {
    type: u32,
    value: u32,
};

const KfdSvmArgs6 = extern struct {
    start_addr: u64,
    size: u64,
    op: u32,
    nattr: u32,
    attrs: [6]KfdSvmAttr,
};

const KfdSetScratchBackingVaArgs = extern struct {
    va_addr: u64,
    gpu_id: u32,
    pad: u32 = 0,
};

const KfdSetTrapHandlerArgs = extern struct {
    tba_addr: u64,
    tma_addr: u64,
    gpu_id: u32,
    pad: u32 = 0,
};

const KfdClockCountersArgs = extern struct {
    gpu_clock_counter: u64 = 0,
    cpu_clock_counter: u64 = 0,
    system_clock_counter: u64 = 0,
    system_clock_freq: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

const KfdSmiEventsArgs = extern struct {
    gpuid: u32 = 0,
    anon_fd: u32 = 0,
};

const DrmAmdgpuGemCreateIn = extern struct {
    bo_size: u64,
    alignment: u64,
    domains: u64,
    domain_flags: u64,
};

const DrmAmdgpuGemCreateOut = extern struct {
    handle: u32,
    pad: u32 = 0,
};

const DrmAmdgpuGemCreate = extern union {
    in: DrmAmdgpuGemCreateIn,
    out: DrmAmdgpuGemCreateOut,
};

const DrmAmdgpuGemWaitIdle = extern struct {
    handle: u32,
    flags: u32,
    timeout: u64,
};

const DrmGemClose = extern struct {
    handle: u32,
    pad: u32 = 0,
};

const AMDGPU_GEM_DOMAIN_VRAM: u64 = 0x4;
const AMDGPU_GEM_CREATE_VRAM_CLEARED: u64 = 0x8;
const DRM_IOCTL_AMDGPU_GEM_CREATE = drmIowr(0x40 + 0x00, DrmAmdgpuGemCreate);
const DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE = drmIowr(0x40 + 0x07, DrmAmdgpuGemWaitIdle);
const DRM_IOCTL_GEM_CLOSE = drmIow(0x09, DrmGemClose);

const IOC_GET_VERSION = kfdIor(0x01, KfdGetVersionArgs);
const IOC_CREATE_QUEUE = kfdIowr(0x02, KfdCreateQueueArgs);
const IOC_CREATE_QUEUE_14 = kfdIowr(0x02, KfdCreateQueueArgs14);
const IOC_DESTROY_QUEUE = kfdIowr(0x03, KfdDestroyQueueArgs);
const IOC_SET_MEMORY_POLICY = kfdIow(0x04, KfdSetMemoryPolicyArgs);
const IOC_GET_CLOCK_COUNTERS = kfdIowr(0x05, KfdClockCountersArgs);
const IOC_SET_SCRATCH_BACKING_VA = kfdIowr(0x11, KfdSetScratchBackingVaArgs);
const IOC_SET_TRAP_HANDLER = kfdIow(0x13, KfdSetTrapHandlerArgs);
const IOC_GET_PROCESS_APERTURES_NEW = kfdIowr(0x14, KfdGetProcessAperturesNewArgs);
const IOC_ACQUIRE_VM = kfdIow(0x15, KfdAcquireVmArgs);
const IOC_ALLOC_MEMORY_OF_GPU = kfdIowr(0x16, KfdAllocMemoryOfGpuArgs);
const IOC_FREE_MEMORY_OF_GPU = kfdIow(0x17, KfdFreeMemoryOfGpuArgs);
const IOC_MAP_MEMORY_TO_GPU = kfdIowr(0x18, KfdMapMemoryToGpuArgs);
const IOC_UNMAP_MEMORY_FROM_GPU = kfdIowr(0x19, KfdMapMemoryToGpuArgs);
const IOC_SET_CU_MASK = kfdIow(0x1A, KfdSetCuMaskArgs); // 0x4010_4b1a
const IOC_IMPORT_DMABUF = kfdIowr(0x1D, KfdImportDmabufArgs);
const IOC_SMI_EVENTS = kfdIowr(0x1F, KfdSmiEventsArgs);
const IOC_SVM_6 = kfdIowr(0x20, KfdSvmArgs6); // 0xc048_4b20

pub const AqlDispatchPacket = extern struct {
    header: u16,
    setup: u16,
    workgroup_size_x: u16,
    workgroup_size_y: u16,
    workgroup_size_z: u16,
    reserved0: u16,
    grid_size_x: u32,
    grid_size_y: u32,
    grid_size_z: u32,
    private_segment_size: u32,
    group_segment_size: u32,
    kernel_object: u64,
    kernarg_address: u64,
    reserved2: u64,
    completion_signal: u64,
};

pub const AqlBarrierPacket = extern struct {
    header: u16,
    reserved0: u16,
    reserved1: u32,
    dep_signal: [5]u64,
    reserved2: u64,
    completion_signal: u64,
};

pub const AmdSignal = extern struct {
    kind: i64,
    value: i64,
    event_mailbox_ptr: u64,
    event_id: u32,
    reserved1: u32,
    start_ts: u64,
    end_ts: u64,
    queue_ptr: u64,
    reserved3: [2]u32,
};

comptime {
    if (@sizeOf(AqlDispatchPacket) != 64) @compileError("AqlDispatchPacket must be 64 bytes");
    if (@sizeOf(AqlBarrierPacket) != 64) @compileError("AqlBarrierPacket must be 64 bytes");
    if (@sizeOf(AmdSignal) != 64) @compileError("AmdSignal must be 64 bytes");
    if (@offsetOf(AmdSignal, "value") != 8) @compileError("AmdSignal.value must be at offset 8");
    if (@sizeOf(KfdSvmArgs6) != 72) @compileError("KfdSvmArgs6 must be 72 bytes");
    if (@sizeOf(KfdSetScratchBackingVaArgs) != 16) @compileError("KfdSetScratchBackingVaArgs must be 16 bytes");
    if (@sizeOf(KfdSetTrapHandlerArgs) != 24) @compileError("KfdSetTrapHandlerArgs must be 24 bytes");
    if (@sizeOf(KfdImportDmabufArgs) != 24) @compileError("KfdImportDmabufArgs must be 24 bytes");
    if (@sizeOf(DrmAmdgpuGemCreate) != 32) @compileError("DrmAmdgpuGemCreate must be 32 bytes");
    if (@sizeOf(DrmAmdgpuGemWaitIdle) != 16) @compileError("DrmAmdgpuGemWaitIdle must be 16 bytes");
    if (@sizeOf(DrmGemClose) != 8) @compileError("DrmGemClose must be 8 bytes");
    if (@sizeOf(KfdCreateQueueArgs) != 96) @compileError("KfdCreateQueueArgs must be 96 bytes");
    if (@sizeOf(KfdCreateQueueArgs14) != 88) @compileError("KfdCreateQueueArgs14 must be 88 bytes");
    if (@sizeOf(KfdSetCuMaskArgs) != 16) @compileError("KfdSetCuMaskArgs must be 16 bytes");
    if (@offsetOf(KfdSetCuMaskArgs, "queue_id") != 0) @compileError("KfdSetCuMaskArgs.queue_id must be at offset 0");
    if (@offsetOf(KfdSetCuMaskArgs, "num_cu_mask") != 4) @compileError("KfdSetCuMaskArgs.num_cu_mask must be at offset 4");
    if (@offsetOf(KfdSetCuMaskArgs, "cu_mask_ptr") != 8) @compileError("KfdSetCuMaskArgs.cu_mask_ptr must be at offset 8");
    if (IOC_SET_CU_MASK != 0x4010_4b1a) @compileError("AMDKFD_IOC_SET_CU_MASK encoding mismatch");
}

fn drainVmInitSdma(drm_fd: i32) void {
    var gc = DrmAmdgpuGemCreate{
        .in = .{
            .bo_size = 4096,
            .alignment = 4096,
            .domains = AMDGPU_GEM_DOMAIN_VRAM,
            .domain_flags = AMDGPU_GEM_CREATE_VRAM_CLEARED,
        },
    };
    if (kfdIoctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &gc)) |_| {
        const handle = gc.out.handle;
        var wi = DrmAmdgpuGemWaitIdle{
            .handle = handle,
            .flags = 0,
            .timeout = 5_000_000_000,
        };
        kfdIoctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE, &wi) catch {};
        var cl = DrmGemClose{ .handle = handle };
        kfdIoctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &cl) catch {};
    } else |_| {}

    // Drain any in-flight VM root/PD SDMA clear jobs across Navi21 SDMA rings
    // before AMDKFD_IOC_ACQUIRE_VM switches the VM to CPU updates and maps CWSR TBA.
    const req = linux.timespec{ .sec = 0, .nsec = 5_000_000 };
    _ = linux.nanosleep(&req, null);
}

fn mapKfdErrno(e: linux.E) ?hal.Error {
    return switch (e) {
        .SUCCESS => null,
        .NOMEM => error.OutOfMemory,
        else => error.IoctlFailed,
    };
}

fn kfdIoctl(fd: i32, req: u32, arg: anytype) hal.Error!void {
    while (true) {
        const rc = linux.ioctl(fd, req, @intFromPtr(arg));
        const e = linux.errno(rc);
        switch (e) {
            .INTR, .AGAIN => continue,
            else => {
                if (mapKfdErrno(e)) |err| return err;
                return;
            },
        }
    }
}

fn kfdIoctlErrno(fd: i32, req: u32, arg_ptr: usize) linux.E {
    while (true) {
        const rc = linux.ioctl(fd, req, arg_ptr);
        const e = linux.errno(rc);
        switch (e) {
            .INTR, .AGAIN => continue,
            else => return e,
        }
    }
}

fn isSdmaFallbackErrno(e: linux.E) bool {
    const code = @backingInt(e);
    // EINVAL (22), EOPNOTSUPP/ENOTSUP (95), or Linux internal ENOTSUPP (524)
    return code == 22 or code == 95 or code == 524;
}

fn isPriorityFallbackErrno(e: linux.E) bool {
    const code = @backingInt(e);
    // EPERM (1), EACCES (13), EINVAL (22), EOPNOTSUPP/ENOTSUP (95), ENOTSUPP (524)
    return code == 1 or code == 13 or code == 22 or code == 95 or code == 524;
}

pub const CuMaskError = error{
    InvalidCuMaskLength,
    EmptyCuMask,
    CuMaskOutOfRange,
    InvalidCuMaskSpec,
    PermissionDenied,
    Unsupported,
    InvalidArgument,
    IoctlFailed,
};

pub fn computeCuCount(simd_count: u32, simd_per_cu: u32) u32 {
    const spc: u32 = if (simd_per_cu > 0) simd_per_cu else 2;
    return @max(@as(u32, 1), simd_count / spc);
}

pub fn cuMaskWordCount(cu_count: u32) usize {
    if (cu_count == 0) return 0;
    return (@as(usize, cu_count) + 31) / 32;
}

pub fn validateRawCuMask(mask_words: []const u32, max_cus: u32) CuMaskError!void {
    if (mask_words.len == 0 or mask_words.len > KFD_MAX_CU_MASK_WORDS) {
        return error.InvalidCuMaskLength;
    }
    var any_set = false;
    for (mask_words, 0..) |w, wi| {
        if (w != 0) any_set = true;
        if (max_cus > 0) {
            if (max_cus > KFD_MAX_CU_MASK_BITS) return error.InvalidCuMaskLength;
            const bit_base: u32 = @intCast(wi * 32);
            if (bit_base >= max_cus) {
                if (w != 0) return error.CuMaskOutOfRange;
            } else {
                const avail: u32 = max_cus - bit_base;
                if (avail < 32) {
                    const valid_bits: u32 = (@as(u32, 1) << @intCast(avail)) - 1;
                    if ((w & ~valid_bits) != 0) return error.CuMaskOutOfRange;
                }
            }
        }
    }
    if (!any_set) return error.EmptyCuMask;
}

pub const CuMask = struct {
    words: [KFD_MAX_CU_MASK_WORDS]u32 = @splat(0),
    num_bits: u32 = 0,

    pub fn wordCount(self: CuMask) usize {
        return @as(usize, self.num_bits) / 32;
    }

    pub fn slice(self: *const CuMask) []const u32 {
        return self.words[0..self.wordCount()];
    }

    pub fn popCount(self: CuMask) u32 {
        var total: u32 = 0;
        for (self.words[0..self.wordCount()]) |w| total += @popCount(w);
        return total;
    }

    pub fn eql(self: CuMask, other: CuMask) bool {
        if (self.num_bits != other.num_bits) return false;
        const wc = self.wordCount();
        for (0..wc) |i| {
            if (self.words[i] != other.words[i]) return false;
        }
        return true;
    }

    pub fn isDisjointFrom(self: CuMask, other: CuMask) bool {
        const wc = @min(self.wordCount(), other.wordCount());
        for (0..wc) |i| {
            if ((self.words[i] & other.words[i]) != 0) return false;
        }
        return true;
    }

    pub fn unionOf(a: CuMask, b: CuMask) CuMask {
        var out: CuMask = .{ .num_bits = @max(a.num_bits, b.num_bits) };
        const wc = out.wordCount();
        for (0..wc) |i| {
            const aw: u32 = if (i < a.wordCount()) a.words[i] else 0;
            const bw: u32 = if (i < b.wordCount()) b.words[i] else 0;
            out.words[i] = aw | bw;
        }
        return out;
    }

    fn setBit(self: *CuMask, bit: u32) void {
        self.words[bit / 32] |= @as(u32, 1) << @intCast(bit % 32);
    }

    pub fn fromCount(enabled_cus: u32, total_cus: u32) CuMaskError!CuMask {
        if (total_cus == 0 or total_cus > KFD_MAX_CU_MASK_BITS) return error.InvalidCuMaskLength;
        if (enabled_cus == 0) return error.EmptyCuMask;
        if (enabled_cus > total_cus) return error.CuMaskOutOfRange;
        var out: CuMask = .{ .num_bits = @intCast(cuMaskWordCount(total_cus) * 32) };
        var rem = enabled_cus;
        var wi: usize = 0;
        while (rem > 0) : (wi += 1) {
            if (rem >= 32) {
                out.words[wi] = 0xFFFF_FFFF;
                rem -= 32;
            } else {
                out.words[wi] = (@as(u32, 1) << @intCast(rem)) - 1;
                rem = 0;
            }
        }
        return out;
    }

    pub fn validate(self: CuMask, max_cus: u32) CuMaskError!void {
        if (self.num_bits == 0 or (self.num_bits % 32) != 0 or self.num_bits > KFD_MAX_CU_MASK_BITS) {
            return error.InvalidCuMaskLength;
        }
        try validateRawCuMask(self.words[0..self.wordCount()], max_cus);
    }
};

/// Parses `HIX2_PREFILL_CU_MASK` against the device's dynamic `cu_count`:
///   - `0x...` / `0X...`: explicit hex bitmask (must be non-empty and within `0..cu_count-1`)
///   - `<1..100>%`: percentage cap (`max(1, cu_count * pct / 100)` lowest CUs)
///   - `<1..cu_count>`: explicit decimal CU count cap (lowest `N` CUs)
pub fn parseCuMaskSpec(raw_spec: []const u8, cu_count: u32) CuMaskError!CuMask {
    if (cu_count == 0 or cu_count > KFD_MAX_CU_MASK_BITS) return error.InvalidCuMaskLength;
    const spec = std.mem.trim(u8, raw_spec, " \t\r\n");
    if (spec.len == 0) return error.InvalidCuMaskSpec;

    if (spec.len >= 2 and spec[0] == '0' and (spec[1] == 'x' or spec[1] == 'X')) {
        const hex = spec[2..];
        if (hex.len == 0) return error.InvalidCuMaskSpec;
        var mask: CuMask = .{ .num_bits = @intCast(cuMaskWordCount(cu_count) * 32) };
        var nibble_idx: usize = 0;
        var i: usize = hex.len;
        while (i > 0) {
            i -= 1;
            const c = hex[i];
            if (c == '_') continue;
            const nib: u32 = std.fmt.charToDigit(c, 16) catch return error.InvalidCuMaskSpec;
            const bit_off = nibble_idx * 4;
            if (bit_off >= KFD_MAX_CU_MASK_BITS) return error.InvalidCuMaskLength;
            if (nib != 0) {
                const word_idx = bit_off / 32;
                const shift: u5 = @intCast(bit_off % 32);
                if (word_idx >= mask.wordCount()) return error.CuMaskOutOfRange;
                mask.words[word_idx] |= nib << shift;
            }
            nibble_idx += 1;
        }
        if (nibble_idx == 0) return error.InvalidCuMaskSpec;
        try mask.validate(cu_count);
        return mask;
    }

    if (spec[spec.len - 1] == '%') {
        const pct_str = std.mem.trim(u8, spec[0 .. spec.len - 1], " \t");
        if (pct_str.len == 0) return error.InvalidCuMaskSpec;
        const pct = std.fmt.parseInt(u32, pct_str, 10) catch return error.InvalidCuMaskSpec;
        if (pct == 0 or pct > 100) return error.InvalidCuMaskSpec;
        const enabled: u32 = @max(@as(u32, 1), (cu_count * pct) / 100);
        return CuMask.fromCount(enabled, cu_count);
    }

    const cnt = std.fmt.parseInt(u32, spec, 10) catch return error.InvalidCuMaskSpec;
    return CuMask.fromCount(cnt, cu_count);
}

fn mapCuMaskErrno(e: linux.E) CuMaskError!void {
    const code = @backingInt(e);
    return switch (e) {
        .SUCCESS => {},
        .INVAL => error.InvalidArgument,
        .PERM, .ACCES => error.PermissionDenied,
        .OPNOTSUPP, .NOSYS => error.Unsupported,
        else => if (code == 524) error.Unsupported else error.IoctlFailed,
    };
}

fn setCuMaskWithIoctl(
    ioctl_ctx: anytype,
    comptime ioctl_fn: fn (@TypeOf(ioctl_ctx), u32, usize) linux.E,
    queue_id: u32,
    mask_words: []const u32,
    max_cus: u32,
) CuMaskError!void {
    try validateRawCuMask(mask_words, max_cus);
    var args = KfdSetCuMaskArgs{
        .queue_id = queue_id,
        .num_cu_mask = @intCast(mask_words.len * 32),
        .cu_mask_ptr = @intFromPtr(mask_words.ptr),
    };
    const e = ioctl_fn(ioctl_ctx, IOC_SET_CU_MASK, @intFromPtr(&args));
    try mapCuMaskErrno(e);
}

fn createComputeQueueWithPriorityFallback(
    ioctl_ctx: anytype,
    comptime ioctl_fn: fn (@TypeOf(ioctl_ctx), u32, usize) linux.E,
    cq: *KfdCreateQueueArgs,
    requested_priority: u32,
) hal.Error!u32 {
    const ladder: [3]u32 = switch (requested_priority) {
        KFD_QUEUE_PRIORITY_REALTIME => .{ KFD_QUEUE_PRIORITY_REALTIME, KFD_QUEUE_PRIORITY_HIGH, KFD_QUEUE_PRIORITY_MEDIUM },
        KFD_QUEUE_PRIORITY_HIGH => .{ KFD_QUEUE_PRIORITY_HIGH, KFD_QUEUE_PRIORITY_MEDIUM, KFD_QUEUE_PRIORITY_MEDIUM },
        else => .{ requested_priority, KFD_QUEUE_PRIORITY_MEDIUM, KFD_QUEUE_PRIORITY_MEDIUM },
    };
    var prev: ?u32 = null;
    for (ladder) |prio| {
        if (prev != null and prev.? == prio) continue;
        prev = prio;
        cq.queue_priority = prio;
        const e = ioctl_fn(ioctl_ctx, IOC_CREATE_QUEUE, @intFromPtr(cq));
        if (e == .SUCCESS) return prio;
        if (!isPriorityFallbackErrno(e)) return error.IoctlFailed;
    }
    return error.IoctlFailed;
}

pub const DecodeQosMode = enum {
    auto,
    on,
    off,
};

pub fn parseDecodeQosMode(raw: []const u8) ?DecodeQosMode {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "auto")) return .auto;
    if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "on") or std.ascii.eqlIgnoreCase(t, "true")) return .on;
    if (std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "off") or std.ascii.eqlIgnoreCase(t, "false")) return .off;
    return null;
}

/// Derives whether a queue gets `.realtime` (`priority=15`) and/or the automatic
/// prefill CU mask. Generic `createQueue(.high/.normal)` queues are shared across
/// prefill, decode, and copy traffic, so they must stay at their baseline priority
/// and unmasked; QoS promotion applies strictly to dedicated decode/prefill queues.
pub const QueueQosPolicy = struct {
    is_realtime: bool,
    apply_auto_prefill_mask: bool,
};

pub fn resolveQueueQosPolicy(
    priority: hal.QueuePriority,
    dedicated_decode: bool,
    dedicated_prefill_auto_mask: bool,
    mode: DecodeQosMode,
) QueueQosPolicy {
    if (mode == .off) return .{ .is_realtime = false, .apply_auto_prefill_mask = false };
    return .{
        .is_realtime = dedicated_decode and priority == .high,
        .apply_auto_prefill_mask = dedicated_prefill_auto_mask and priority == .normal,
    };
}

pub const CuMaskPair = struct {
    decode: CuMask,
    prefill: CuMask,
};

fn resolveBalanceGroups(total_cus: u32, array_count: u32) u32 {
    if (total_cus <= 1) return 1;
    const raw: u32 = if (array_count > 0) array_count else if (total_cus >= 8) 4 else 1;
    return @min(raw, total_cus);
}

/// Builds a shader-array / shader-engine balanced pair of strictly complementary
/// non-zero CU masks (`decode & prefill == 0`, `decode | prefill == all CUs`),
/// with per-group CU skew of at most 1 across all `total_cus` layouts.
pub fn buildBalancedCuMaskPair(
    total_cus: u32,
    decode_cus: u32,
    array_count: u32,
) CuMaskError!CuMaskPair {
    if (total_cus == 0 or total_cus > KFD_MAX_CU_MASK_BITS) return error.InvalidCuMaskLength;
    if (decode_cus == 0 or decode_cus >= total_cus) return error.CuMaskOutOfRange;

    const groups = resolveBalanceGroups(total_cus, array_count);
    const num_bits: u32 = @intCast(cuMaskWordCount(total_cus) * 32);
    var decode: CuMask = .{ .num_bits = num_bits };
    var prefill: CuMask = .{ .num_bits = num_bits };

    const g_base = total_cus / groups;
    const g_rem = total_cus % groups;
    const d_base = decode_cus / groups;
    var d_rem = decode_cus % groups;

    var cu_start: u32 = 0;
    var g: u32 = 0;
    while (g < groups) : (g += 1) {
        const g_len = g_base + @as(u32, if (g < g_rem) 1 else 0);
        const want = d_base + @as(u32, if (d_rem > 0) 1 else 0);
        if (d_rem > 0) d_rem -= 1;
        const d_g = @min(g_len, want);
        // Carry any clamped excess forward (only possible if g_len < want).
        if (want > d_g) d_rem += (want - d_g);

        var i: u32 = 0;
        while (i < g_len) : (i += 1) {
            if (i < d_g) {
                decode.setBit(cu_start + i);
            } else {
                prefill.setBit(cu_start + i);
            }
        }
        cu_start += g_len;
    }
    std.debug.assert(cu_start == total_cus);
    std.debug.assert(decode.popCount() == decode_cus);
    std.debug.assert(prefill.popCount() == total_cus - decode_cus);
    std.debug.assert(decode.isDisjointFrom(prefill));
    return .{ .decode = decode, .prefill = prefill };
}

/// Maps a dynamic `step_pipeline.CuMaskSplit` onto balanced hardware `CuMask`s.
pub fn dynamicCuMaskPair(
    total_cus: u32,
    split: step_pipeline.CuMaskSplit,
    array_count: u32,
) CuMaskError!CuMaskPair {
    if (total_cus == 0 or total_cus > KFD_MAX_CU_MASK_BITS) return error.InvalidCuMaskLength;
    if (split.isComplementary() and split.total_cus == total_cus) {
        return buildBalancedCuMaskPair(total_cus, split.decode_cus, array_count);
    }
    const full = try CuMask.fromCount(total_cus, total_cus);
    return .{ .decode = full, .prefill = full };
}

fn setCuMaskCachedWithIoctl(
    ioctl_ctx: anytype,
    comptime ioctl_fn: fn (@TypeOf(ioctl_ctx), u32, usize) linux.E,
    queue_id: u32,
    cached_mask: *?CuMask,
    target: CuMask,
    max_cus: u32,
) CuMaskError!bool {
    try target.validate(max_cus);
    if (cached_mask.*) |prev| {
        if (prev.eql(target)) return false;
    } else {
        const full = CuMask.fromCount(max_cus, max_cus) catch null;
        if (full) |fm| {
            if (fm.eql(target)) return false;
        }
    }
    try setCuMaskWithIoctl(ioctl_ctx, ioctl_fn, queue_id, target.slice(), max_cus);
    cached_mask.* = target;
    return true;
}

fn mapCuMaskErrorToHal(err: CuMaskError) hal.Error {
    return switch (err) {
        error.Unsupported => error.Unsupported,
        else => error.IoctlFailed,
    };
}

const CuMaskQueueState = struct {
    queue_id: u32,
    has_cu_mask: *bool,
    cu_mask_cus: *u32,
    cu_mask_cached: *?CuMask,
    cu_mask_updates: *u64,
    cu_mask_noop_skips: *u64,
};

/// Transactional regime transition helper: snapshots `regime.*` and `pair_ids.*`
/// and rolls both back if mask derivation or either `SET_CU_MASK` ioctl fails.
/// Resets the controller whenever the queue pair identity changes so replacement
/// queues with creation-time masks are always reconciled. Per-queue `cu_mask_cached`
/// stays synced to hardware, so unchanged queues hit cache with zero redundant ioctl.
fn applyDynamicCuMaskRegimeWith(
    ioctl_ctx: anytype,
    comptime ioctl_fn: fn (@TypeOf(ioctl_ctx), u32, usize) linux.E,
    regime: *step_pipeline.CuMaskRegimeController,
    pair_ids: *?[2]u32,
    cu_count: u32,
    array_count: u32,
    dq: CuMaskQueueState,
    pq: CuMaskQueueState,
    n_dec: usize,
    n_prefill: usize,
) CuMaskError!step_pipeline.CuMaskRegimeUpdate {
    const saved_regime = regime.*;
    const saved_pair = pair_ids.*;
    errdefer {
        regime.* = saved_regime;
        pair_ids.* = saved_pair;
    }

    const pair_changed = if (pair_ids.*) |ids|
        (ids[0] != dq.queue_id or ids[1] != pq.queue_id)
    else
        true;
    if (pair_changed) regime.reset();

    const upd = regime.update(cu_count, n_dec, n_prefill);
    if (!upd.anyMaskChanged()) {
        pair_ids.* = .{ dq.queue_id, pq.queue_id };
        dq.cu_mask_noop_skips.* += 1;
        pq.cu_mask_noop_skips.* += 1;
        return upd;
    }

    const pair = try dynamicCuMaskPair(cu_count, upd.split, array_count);
    if (upd.decode_changed) {
        const d_applied = try setCuMaskCachedWithIoctl(
            ioctl_ctx,
            ioctl_fn,
            dq.queue_id,
            dq.cu_mask_cached,
            pair.decode,
            cu_count,
        );
        if (d_applied) {
            dq.has_cu_mask.* = (pair.decode.popCount() < cu_count);
            dq.cu_mask_cus.* = pair.decode.popCount();
            dq.cu_mask_updates.* += 1;
        } else {
            dq.cu_mask_noop_skips.* += 1;
        }
    }
    if (upd.prefill_changed) {
        const p_applied = try setCuMaskCachedWithIoctl(
            ioctl_ctx,
            ioctl_fn,
            pq.queue_id,
            pq.cu_mask_cached,
            pair.prefill,
            cu_count,
        );
        if (p_applied) {
            pq.has_cu_mask.* = (pair.prefill.popCount() < cu_count);
            pq.cu_mask_cus.* = pair.prefill.popCount();
            pq.cu_mask_updates.* += 1;
        } else {
            pq.cu_mask_noop_skips.* += 1;
        }
    }
    pair_ids.* = .{ dq.queue_id, pq.queue_id };
    return upd;
}

/// Derives the automatic prefill CU mask from live KFD topology `cu_count` and
/// `--decode-qos <auto|on|off>` (zero hardcoded CU counts, zero user hex masks):
///   - `off`: null (full CUs, standard priority)
///   - `auto`: reserves 25% of CUs for `.realtime` decode when `cu_count >= 16` (caps prefill at 75%);
///             leaves smaller GPUs (<16 CUs) unmasked so compute isn't starved
///   - `on`: caps prefill at `max(1, cu_count * 75 / 100)` whenever `cu_count >= 2`
pub fn autoPrefillCuMask(cu_count: u32, mode: DecodeQosMode) ?CuMask {
    if (cu_count == 0 or cu_count > KFD_MAX_CU_MASK_BITS) return null;
    const enabled: u32 = switch (mode) {
        .off => return null,
        .auto => if (cu_count >= 16) @max(@as(u32, 1), (cu_count * 75) / 100) else return null,
        .on => if (cu_count >= 2) @max(@as(u32, 1), (cu_count * 75) / 100) else return null,
    };
    if (enabled >= cu_count) return CuMask.fromCount(cu_count, cu_count) catch null;
    const pair = buildBalancedCuMaskPair(cu_count, cu_count - enabled, 0) catch return null;
    return pair.prefill;
}

pub const DuplexTransfer = hal.SdmaDuplexTransfer;
pub const DuplexPairOutcome = hal.SdmaDuplexPairOutcome;

pub const DuplexNonBlockingOutcome = struct {
    full_duplex: bool,
    d2h_submitted: bool = false,
    h2d_submitted: bool = false,
    d2h_would_block: bool = false,
    h2d_would_block: bool = false,
    d2h_err: ?hal.Error = null,
    h2d_err: ?hal.Error = null,
};

/// Two-phase priority-ordered duplex SDMA dispatcher:
///   - Phase 1 (non-blocking): kicks urgent H2D (`SDMA1` / `.prefetch`) first,
///     then D2H (`SDMA0` / `.bulk`), so neither ring blocks the other.
///   - Phase 2 (blocking retry, only when `allow_blocking`): retries deferred
///     H2D (`SDMA1`) strictly BEFORE deferred D2H (`SDMA0`) so a saturated
///     `SDMA0` eviction ring never stalls urgent `SDMA1` expert/Engram prefetch.
fn dispatchDuplexPairWith(
    ctx: anytype,
    comptime try_d2h_fn: fn (@TypeOf(ctx), DuplexTransfer) (hal.Error || error{WouldBlock})!void,
    comptime try_h2d_fn: fn (@TypeOf(ctx), DuplexTransfer) (hal.Error || error{WouldBlock})!void,
    comptime block_d2h_fn: fn (@TypeOf(ctx), DuplexTransfer) hal.Error!void,
    comptime block_h2d_fn: fn (@TypeOf(ctx), DuplexTransfer) hal.Error!void,
    full_duplex: bool,
    d2h: ?DuplexTransfer,
    h2d: ?DuplexTransfer,
    allow_blocking: bool,
) DuplexNonBlockingOutcome {
    var out: DuplexNonBlockingOutcome = .{ .full_duplex = full_duplex };
    var h2d_deferred = false;
    var d2h_deferred = false;

    // Phase 1: non-blocking kick — urgent H2D (SDMA1) first, then D2H (SDMA0).
    if (h2d) |req| {
        if (try_h2d_fn(ctx, req)) {
            out.h2d_submitted = true;
        } else |err| switch (err) {
            error.WouldBlock => {
                h2d_deferred = true;
                out.h2d_would_block = true;
            },
            else => out.h2d_err = @errorCast(err),
        }
    }
    if (d2h) |req| {
        if (try_d2h_fn(ctx, req)) {
            out.d2h_submitted = true;
        } else |err| switch (err) {
            error.WouldBlock => {
                d2h_deferred = true;
                out.d2h_would_block = true;
            },
            else => out.d2h_err = @errorCast(err),
        }
    }

    if (!allow_blocking) return out;

    // Phase 2: retry deferred lanes with urgent H2D (SDMA1) strictly before D2H (SDMA0).
    if (h2d_deferred) {
        const req = h2d.?;
        if (block_h2d_fn(ctx, req)) {
            out.h2d_submitted = true;
            out.h2d_would_block = false;
        } else |err| {
            out.h2d_err = err;
            out.h2d_would_block = false;
        }
    }
    if (d2h_deferred) {
        const req = d2h.?;
        if (block_d2h_fn(ctx, req)) {
            out.d2h_submitted = true;
            out.d2h_would_block = false;
        } else |err| {
            out.d2h_err = err;
            out.d2h_would_block = false;
        }
    }
    return out;
}

const SdmaCreateResult = struct {
    queue_id: u32,
    doorbell_offset: u64,
    used_by_engine: bool,
    used_v14: bool,
};

fn createSdmaQueueWithIoctl(
    ioctl_ctx: anytype,
    comptime ioctl_fn: fn (@TypeOf(ioctl_ctx), u32, usize) linux.E,
    kfd_major: u32,
    kfd_minor: u32,
    gpu_id: u32,
    ring_va: u64,
    ring_size: u32,
    rptr_va: u64,
    wptr_va: u64,
    engine_id: u32,
) hal.Error!SdmaCreateResult {
    const can_by_eng = (kfd_major == 0) or (kfd_major > 1) or (kfd_major == 1 and kfd_minor >= 17);
    var cq = KfdCreateQueueArgs{
        .ring_base_address = ring_va,
        .write_pointer_address = wptr_va,
        .read_pointer_address = rptr_va,
        .ring_size = ring_size,
        .gpu_id = gpu_id,
        .queue_type = if (can_by_eng) KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID else KFD_IOC_QUEUE_TYPE_SDMA,
        .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
        .queue_priority = KFD_MAX_QUEUE_PRIORITY,
        .eop_buffer_address = 0,
        .eop_buffer_size = 0,
        .ctx_save_restore_address = 0,
        .ctx_save_restore_size = 0,
        .ctl_stack_size = 0,
        .sdma_engine_id = if (can_by_eng) engine_id else 0,
        .metadata_ring_size = 0,
    };

    if (can_by_eng) {
        const e0 = ioctl_fn(ioctl_ctx, IOC_CREATE_QUEUE, @intFromPtr(&cq));
        if (e0 == .SUCCESS) {
            return .{
                .queue_id = cq.queue_id,
                .doorbell_offset = cq.doorbell_offset,
                .used_by_engine = true,
                .used_v14 = false,
            };
        }
        if (!isSdmaFallbackErrno(e0)) return error.IoctlFailed;
        cq.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
        cq.sdma_engine_id = 0;
    }

    const e1 = ioctl_fn(ioctl_ctx, IOC_CREATE_QUEUE, @intFromPtr(&cq));
    if (e1 == .SUCCESS) {
        return .{
            .queue_id = cq.queue_id,
            .doorbell_offset = cq.doorbell_offset,
            .used_by_engine = false,
            .used_v14 = false,
        };
    }
    if (!isSdmaFallbackErrno(e1)) return error.IoctlFailed;

    var cq14 = KfdCreateQueueArgs14{
        .ring_base_address = ring_va,
        .write_pointer_address = wptr_va,
        .read_pointer_address = rptr_va,
        .ring_size = ring_size,
        .gpu_id = gpu_id,
        .queue_type = KFD_IOC_QUEUE_TYPE_SDMA,
        .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
        .queue_priority = KFD_MAX_QUEUE_PRIORITY,
    };
    const e2 = ioctl_fn(ioctl_ctx, IOC_CREATE_QUEUE_14, @intFromPtr(&cq14));
    if (e2 == .SUCCESS) {
        return .{
            .queue_id = cq14.queue_id,
            .doorbell_offset = cq14.doorbell_offset,
            .used_by_engine = false,
            .used_v14 = true,
        };
    }
    return error.IoctlFailed;
}

fn isSdmaEnvEnabled() bool {
    const raw = std.c.getenv("HIX2_SDMA") orelse return false;
    const s = std.mem.sliceTo(raw, 0);
    if (s.len == 0) return false;
    return std.mem.eql(u8, s, "1") or
        std.ascii.eqlIgnoreCase(s, "true") or
        std.ascii.eqlIgnoreCase(s, "on") or
        std.ascii.eqlIgnoreCase(s, "yes");
}

fn readSmallSysfs(path: [*:0]const u8, buf: []u8) ?[]const u8 {
    const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc = linux.read(fd, buf.ptr, buf.len);
    if (linux.errno(n_rc) != .SUCCESS) return null;
    const n: usize = @intCast(n_rc);
    return buf[0..n];
}

fn readHsacoFileLinux(allocator: std.mem.Allocator, path: [*:0]const u8, max_bytes: usize) ?[]u8 {
    const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var chunk: [16384]u8 = undefined;
    while (true) {
        const n_rc = linux.read(fd, &chunk, chunk.len);
        if (linux.errno(n_rc) != .SUCCESS) {
            if (linux.errno(n_rc) == .INTR) continue;
            out.deinit(allocator);
            return null;
        }
        const n: usize = @intCast(n_rc);
        if (n == 0) break;
        if (out.items.len + n > max_bytes) {
            out.deinit(allocator);
            return null;
        }
        out.appendSlice(allocator, chunk[0..n]) catch {
            out.deinit(allocator);
            return null;
        };
    }
    return out.toOwnedSlice(allocator) catch {
        out.deinit(allocator);
        return null;
    };
}

const BlitFallbackBytes = struct {
    bytes: []const u8,
    owned: bool,
};

fn formatBlitFallbackPaths(dir: []const u8, arch: []const u8, arch_buf: *[512]u8, flat_buf: *[512]u8) ?struct { arch: [:0]const u8, flat: [:0]const u8 } {
    const arch_path = bufPrintZ(arch_buf, "{s}/{s}/blit_copy.hsaco", .{ dir, arch }) catch return null;
    const flat_path = bufPrintZ(flat_buf, "{s}/blit_copy.hsaco", .{dir}) catch return null;
    return .{ .arch = arch_path, .flat = flat_path };
}

fn parsePropU32(props: []const u8, key: []const u8) ?u32 {
    var it = std.mem.tokenizeAny(u8, props, "\n");
    while (it.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t");
        const k = cols.next() orelse continue;
        if (std.mem.eql(u8, k, key)) {
            const v = cols.next() orelse return null;
            return std.fmt.parseInt(u32, v, 10) catch null;
        }
    }
    return null;
}

fn parsePropU64(props: []const u8, key: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, props, "\n");
    while (it.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t");
        const k = cols.next() orelse continue;
        if (std.mem.eql(u8, k, key)) {
            const v = cols.next() orelse return null;
            return std.fmt.parseInt(u64, v, 10) catch null;
        }
    }
    return null;
}

const TopoGpu = struct {
    gpu_id: u32,
    drm_render_minor: u32,
    simd_count: u32,
    gfx_target: u32,
    cwsr_size: u32,
    ctl_stack_size: u32,
    location_id: u32,
    vram_bytes: u64 = 0,
    is_apu: bool = false,
    simd_per_cu: u32 = 2,
    max_waves_per_simd: u32 = 16,
    lds_size_bytes: u32 = 64 * 1024,
    wave_size: u32 = 32,
    array_count: u32 = 0,
};

/// True when a KFD GPU node's primary memory bank is unified system GTT rather than
/// dedicated VRAM (e.g., RDNA APUs where DRM exposes a small carveout
/// `mem_info_vram_total < mem_info_gtt_total` and KFD reports `bank0 == gtt_total`).
/// Discrete GPUs with Resizable BAR also report `local_mem_size == 0` and `heap_type == 1`,
/// but their `bank0_bytes` equals `drm_vram_total`, not `drm_gtt_total`.
pub fn isUnifiedGttApu(bank0_bytes: u64, drm_vram_total: ?u64, drm_gtt_total: ?u64) bool {
    const vram = drm_vram_total orelse return false;
    const gtt = drm_gtt_total orelse return false;
    if (vram == 0 or gtt == 0) return false;
    return vram < gtt and bank0_bytes == gtt;
}

/// Clamp APU GTT pool size to current host `MemAvailable` so planners never promise
/// more unified memory than the OS can actually back.
pub fn effectiveApuGttBytes(gtt_bytes: u64, mem_avail_bytes: ?u64) u64 {
    return if (mem_avail_bytes) |av| @min(gtt_bytes, av) else gtt_bytes;
}

fn readSysfsU64(path_buf: *[128]u8, text_buf: *[4096]u8, comptime fmt: []const u8, args: anytype) ?u64 {
    const p = bufPrintZ(path_buf, fmt, args) catch return null;
    const raw = readSmallSysfs(p.ptr, text_buf) orelse return null;
    return std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch null;
}

fn readMemAvailableBytes(text_buf: *[4096]u8) ?u64 {
    const raw = readSmallSysfs("/proc/meminfo", text_buf) orelse return null;
    const kb = parsePropU64(raw, "MemAvailable:") orelse return null;
    return kb *| 1024;
}

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn isCompiledGfxTarget(gfx: u32) bool {
    for (build_options.gpu_arches) |arch| {
        if (hal.parseGfxTarget(arch) == gfx) return true;
    }
    return false;
}

fn discoverRdnaGpus(out: *[16]TopoGpu, arch_filter_gfx: ?u32) usize {
    var count: usize = 0;
    var path_buf: [128]u8 = undefined;
    var text_buf: [4096]u8 = undefined;
    var id_buf: [64]u8 = undefined;

    for (0..32) |node| {
        const gp_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id", .{node}) catch continue;
        const gid_raw = readSmallSysfs(gp_path.ptr, &id_buf) orelse continue;
        const gid_trim = std.mem.trim(u8, gid_raw, " \t\r\n");
        const gpu_id = std.fmt.parseInt(u32, gid_trim, 10) catch continue;
        if (gpu_id == 0) continue;

        const prop_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node}) catch continue;
        const props = readSmallSysfs(prop_path.ptr, &text_buf) orelse continue;
        const gfx = parsePropU32(props, "gfx_target_version") orelse continue;
        if (!isCompiledGfxTarget(gfx)) continue;
        if (arch_filter_gfx) |expected_gfx| {
            if (gfx != expected_gfx) continue;
        }

        const drm = parsePropU32(props, "drm_render_minor") orelse continue;
        const simd = parsePropU32(props, "simd_count") orelse 144;
        const simd_per_cu = parsePropU32(props, "simd_per_cu") orelse 2;
        const max_waves_per_simd = parsePropU32(props, "max_waves_per_simd") orelse 16;
        const lds_kb = parsePropU32(props, "lds_size_in_kb") orelse 64;
        const wave_sz = parsePropU32(props, "wave_front_size") orelse 32;
        const array_count = parsePropU32(props, "array_count") orelse 0;
        const cwsr = parsePropU32(props, "cwsr_size") orelse DEFAULT_CWSR_SIZE;
        const ctl = parsePropU32(props, "ctl_stack_size") orelse DEFAULT_CTL_STACK_SIZE;
        const loc = parsePropU32(props, "location_id") orelse 0;
        const mb_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/mem_banks/0/properties", .{node}) catch null;
        const bank0_bytes: u64 = if (mb_path) |mp| blk_v: {
            const mb_props = readSmallSysfs(mp.ptr, &text_buf) orelse break :blk_v 0;
            break :blk_v parsePropU64(mb_props, "size_in_bytes") orelse 0;
        } else 0;
        const drm_vram_total = readSysfsU64(&path_buf, &text_buf, "/sys/class/drm/renderD{d}/device/mem_info_vram_total", .{drm});
        const drm_gtt_total = readSysfsU64(&path_buf, &text_buf, "/sys/class/drm/renderD{d}/device/mem_info_gtt_total", .{drm});
        const is_apu = isUnifiedGttApu(bank0_bytes, drm_vram_total, drm_gtt_total);
        const vram_bytes: u64 = if (is_apu)
            effectiveApuGttBytes(bank0_bytes, readMemAvailableBytes(&text_buf))
        else
            bank0_bytes;

        if (count < out.len) {
            out[count] = .{
                .gpu_id = gpu_id,
                .drm_render_minor = drm,
                .simd_count = simd,
                .gfx_target = gfx,
                .cwsr_size = cwsr,
                .ctl_stack_size = ctl,
                .location_id = loc,
                .vram_bytes = vram_bytes,
                .is_apu = is_apu,
                .simd_per_cu = simd_per_cu,
                .max_waves_per_simd = max_waves_per_simd,
                .lds_size_bytes = lds_kb * 1024,
                .wave_size = wave_sz,
                .array_count = array_count,
            };
            count += 1;
        }
    }
    return count;
}

const SIG_POOL_CAP: usize = 4096;

const LinkHoldMode = enum {
    none,
    primary,
    piggyback,
};

const SdmaQueueCtx = struct {
    mu: FutexMutex = .{},
    queue_id: u32 = 0,
    ring_buf: hal.GpuBuf,
    ptrs_buf: hal.GpuBuf,
    fin_sig: hal.Signal,
    doorbell_page: [*]align(4096) u8,
    ring: sdma.RingState,
    poisoned: bool = false,
    queue_destroyed: bool = false,
    used_by_engine: bool = false,
};

const SdmaLaneSlot = struct {
    tried: std.atomic.Value(bool) = .init(false),
    ok: std.atomic.Value(bool) = .init(false),
    q: ?SdmaQueueCtx = null,
};

const DeviceCtx = struct {
    dev_idx: u32,
    topo: TopoGpu,
    drm_fd: i32,
    ap: KfdProcessDeviceApertures,
    hdp_buf: ?hal.GpuBuf = null,
    trap_buf: ?hal.GpuBuf = null,
    sig_pool_buf: hal.GpuBuf,
    sig_next: usize = 0,
    sig_free_stack: [SIG_POOL_CAP]u16 = @splat(0),
    sig_free_len: usize = 0,
    small_bar: bool = false,
    blit_poisoned: bool = false,
    blit_queue: ?hal.QueueHandle = null,
    blit_sigs: [2]?hal.Signal = .{ null, null },
    blit_stage: ?hal.GpuBuf = null,
    blit_kernel: ?hal.KernelDesc = null,
    blit_batch_kernel: ?hal.KernelDesc = null,
    sdma_lanes: [2]SdmaLaneSlot = .{ .{}, .{} },
    link_gate_mu: FutexMutex = .{},
    link_gate_sig: ?hal.Signal = null,
    link_gate_owner_q: ?usize = null,
    link_gate_ever_held: std.atomic.Value(bool) = .init(false),
    cu_regime: step_pipeline.CuMaskRegimeController = .{},
    cu_regime_pair: ?[2]u32 = null,
};

const QueueCtx = struct {
    dev_idx: u32,
    queue_id: u32,
    ring_buf: hal.GpuBuf,
    ctrl_buf: hal.GpuBuf,
    eop_buf: hal.GpuBuf,
    cwsr_buf: hal.GpuBuf,
    kernarg_buf: hal.GpuBuf,
    doorbell_page: [*]align(4096) u8,
    doorbell_ptr: *volatile u64,
    write_idx: u64 = 0,
    last_flushed_idx: u64 = 0,
    seen_host_gen: u64 = 0,
    kernarg_pos: usize = 0,
    capture_graph: ?*hal.AqlGraph = null,
    kernel_trace: ?*hal.KernelTraceBuf = null,
    link_hold_depth: u32 = 0,
    link_hold_mode: LinkHoldMode = .none,
    capture_link_hold_depth: u32 = 0,
    priority_actual: u32 = KFD_QUEUE_PRIORITY_LOW,
    has_cu_mask: bool = false,
    cu_mask_cus: u32 = 0,
    cu_mask_cached: ?CuMask = null,
    cu_mask_updates: u64 = 0,
    cu_mask_noop_skips: u64 = 0,
};

const LoadedModule = struct {
    dev_idx: u32,
    host_code: bool,
    elf_len: usize,
    sha256: [32]u8,
    vram_buf: hal.GpuBuf,
    parsed: elf_hsaco.ParsedElf,
};

const FutexMutex = struct {
    state: std.atomic.Value(u32) = .init(0),

    fn tryLock(self: *FutexMutex) bool {
        return self.state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null;
    }

    fn lock(self: *FutexMutex) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        while (true) {
            if (self.state.swap(2, .acquire) == 0) return;
            _ = linux.futex_4arg(&self.state.raw, .{ .cmd = .WAIT, .private = true }, 2, null);
        }
    }

    fn unlock(self: *FutexMutex) void {
        if (self.state.swap(0, .release) == 2) {
            _ = linux.futex_3arg(&self.state.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }
};

pub const KfdAql = struct {
    allocator: std.mem.Allocator,
    mu: FutexMutex = .{},
    kfd_fd: i32 = -1,
    kfd_major: u32 = 0,
    kfd_minor: u32 = 0,
    sdma_enabled: bool = false,
    decode_qos_mode: DecodeQosMode = .off,
    num_devs: u32 = 0,
    devs: [8]DeviceCtx = undefined,
    queues: std.ArrayList(?QueueCtx) = .empty,
    modules: std.ArrayList(LoadedModule) = .empty,
    peer_maps: std.AutoHashMapUnmanaged(u64, u64) = .empty,
    host_write_gen: std.atomic.Value(u64) = .init(1),
    sdma_duplex_full_count: std.atomic.Value(u64) = .init(0),
    sdma_duplex_d2h_deferred_count: std.atomic.Value(u64) = .init(0),
    sdma_duplex_h2d_deferred_count: std.atomic.Value(u64) = .init(0),
    arch_filter_gfx: ?u32 = null,
    hsaco_dir: ?[]u8 = null,

    pub fn create(allocator: std.mem.Allocator) hal.Error!*KfdAql {
        return createWithArch(allocator, null);
    }

    pub fn createWithArch(allocator: std.mem.Allocator, arch_filter: ?[]const u8) hal.Error!*KfdAql {
        const self = allocator.create(KfdAql) catch return error.OutOfMemory;
        self.* = .{
            .allocator = allocator,
            .sdma_enabled = isSdmaEnvEnabled(),
            .decode_qos_mode = .off,
            .arch_filter_gfx = if (arch_filter) |a| hal.parseGfxTarget(a) else null,
        };
        return self;
    }

    /// Sets the fallback directory used by `ensureBlitReady` to load `blit_copy.hsaco`
    /// when the binary was built with `-Dbuild-hip=false` (empty embedded blit slices).
    pub fn setHsacoDir(self: *KfdAql, dir: []const u8) hal.Error!void {
        const copy = self.allocator.dupe(u8, dir) catch return error.OutOfMemory;
        self.mu.lock();
        defer self.mu.unlock();
        if (self.hsaco_dir) |old| self.allocator.free(old);
        self.hsaco_dir = copy;
    }

    pub fn setSdmaEnabled(self: *KfdAql, enable: bool) void {
        self.sdma_enabled = enable;
    }

    fn setSdmaEnabledVt(ctx: *anyopaque, enable: bool) void {
        fromCtx(ctx).setSdmaEnabled(enable);
    }

    pub fn setDecodeQosMode(self: *KfdAql, mode: DecodeQosMode) void {
        self.decode_qos_mode = mode;
    }

    /// Creates an isolated `.realtime` (`priority=15`, fallback `11 -> 7`) compute queue
    /// for decode work without altering AQL graph capture/replay semantics.
    pub fn createIsolatedDecodeQueue(self: *KfdAql, dev: u32) hal.Error!hal.QueueHandle {
        self.mu.lock();
        defer self.mu.unlock();
        const qos = resolveQueueQosPolicy(.high, true, false, self.decode_qos_mode);
        return self.createQueueInternalEx(dev, .high, qos.is_realtime, null, qos.apply_auto_prefill_mask);
    }

    /// Creates a prefill compute queue (`priority=3`) with an explicit CU mask spec
    /// or the topology-derived `autoPrefillCuMask()` when `cu_mask_spec == null`.
    pub fn createPrefillQueue(self: *KfdAql, dev: u32, cu_mask_spec: ?[]const u8) hal.Error!hal.QueueHandle {
        self.mu.lock();
        defer self.mu.unlock();
        const qos = resolveQueueQosPolicy(.normal, false, cu_mask_spec == null, self.decode_qos_mode);
        return self.createQueueInternalEx(dev, .normal, qos.is_realtime, cu_mask_spec, qos.apply_auto_prefill_mask);
    }

    // Check the vtable before using a backend-specific operation.
    pub fn fromNativeHal(device: hal.DeviceHAL) ?*KfdAql {
        return if (device.vtable == &vtable) fromCtx(device.ctx) else null;
    }

    pub fn setQueueCuMask(self: *KfdAql, q_handle: hal.QueueHandle, mask_words: []const u32) CuMaskError!void {
        self.mu.lock();
        defer self.mu.unlock();
        if (q_handle.idx >= self.queues.items.len) return error.InvalidArgument;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidArgument);
        if (self.kfd_fd < 0 or q.dev_idx >= self.num_devs) return error.InvalidArgument;
        const d = self.devs[q.dev_idx];
        const cu_count = computeCuCount(d.topo.simd_count, d.topo.simd_per_cu);
        try validateRawCuMask(mask_words, cu_count);
        var target: CuMask = .{ .num_bits = @intCast(mask_words.len * 32) };
        @memcpy(target.words[0..mask_words.len], mask_words);
        const applied = try setCuMaskCachedWithIoctl(self.kfd_fd, kfdIoctlErrno, q.queue_id, &q.cu_mask_cached, target, cu_count);
        if (applied) {
            q.has_cu_mask = true;
            q.cu_mask_cus = target.popCount();
            q.cu_mask_updates += 1;
        } else {
            q.cu_mask_noop_skips += 1;
        }
    }

    pub fn setQueueCuMaskBits(self: *KfdAql, q_handle: hal.QueueHandle, mask: CuMask) CuMaskError!void {
        return self.setQueueCuMask(q_handle, mask.slice());
    }

    /// Dynamically updates the `.realtime` decode and `.prefill` queue CU masks
    /// for `dev` based on live `(n_dec, n_prefill)` step counts, using per-device
    /// hysteresis, transactional regime commit, and cached-mask elision so
    /// `AMDKFD_IOC_SET_CU_MASK` only fires when a queue's actual bitmask changes.
    pub fn applyDynamicCuMaskRegime(
        self: *KfdAql,
        dev: u32,
        decode_q: hal.QueueHandle,
        prefill_q: hal.QueueHandle,
        n_dec: usize,
        n_prefill: usize,
    ) CuMaskError!step_pipeline.CuMaskRegimeUpdate {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.kfd_fd < 0 or dev >= self.num_devs) return error.InvalidArgument;
        if (decode_q.idx >= self.queues.items.len or prefill_q.idx >= self.queues.items.len) {
            return error.InvalidArgument;
        }
        const dq = &(self.queues.items[decode_q.idx] orelse return error.InvalidArgument);
        const pq = &(self.queues.items[prefill_q.idx] orelse return error.InvalidArgument);
        if (dq.dev_idx != dev or pq.dev_idx != dev) return error.InvalidArgument;
        const d = &self.devs[dev];
        const cu_count = computeCuCount(d.topo.simd_count, d.topo.simd_per_cu);
        return applyDynamicCuMaskRegimeWith(
            self.kfd_fd,
            kfdIoctlErrno,
            &d.cu_regime,
            &d.cu_regime_pair,
            cu_count,
            d.topo.array_count,
            .{
                .queue_id = dq.queue_id,
                .has_cu_mask = &dq.has_cu_mask,
                .cu_mask_cus = &dq.cu_mask_cus,
                .cu_mask_cached = &dq.cu_mask_cached,
                .cu_mask_updates = &dq.cu_mask_updates,
                .cu_mask_noop_skips = &dq.cu_mask_noop_skips,
            },
            .{
                .queue_id = pq.queue_id,
                .has_cu_mask = &pq.has_cu_mask,
                .cu_mask_cus = &pq.cu_mask_cus,
                .cu_mask_cached = &pq.cu_mask_cached,
                .cu_mask_updates = &pq.cu_mask_updates,
                .cu_mask_noop_skips = &pq.cu_mask_noop_skips,
            },
            n_dec,
            n_prefill,
        );
    }

    fn createQueueForRoleVt(
        ctx: *anyopaque,
        dev: u32,
        role: hal.QueueRole,
        cu_mask_spec: ?[]const u8,
    ) hal.Error!hal.QueueHandle {
        const self = fromCtx(ctx);
        return switch (role) {
            .unified => blk: {
                if (cu_mask_spec != null) return error.Unsupported;
                self.mu.lock();
                defer self.mu.unlock();
                break :blk self.createQueueInternal(dev, .high);
            },
            .decode => blk: {
                if (cu_mask_spec == null) break :blk self.createIsolatedDecodeQueue(dev);
                self.mu.lock();
                defer self.mu.unlock();
                const qos = resolveQueueQosPolicy(.high, true, false, self.decode_qos_mode);
                break :blk self.createQueueInternalEx(dev, .high, qos.is_realtime, cu_mask_spec, false);
            },
            .prefill => self.createPrefillQueue(dev, cu_mask_spec),
        };
    }

    fn setQueueCuMaskVt(ctx: *anyopaque, q_handle: hal.QueueHandle, mask_words: []const u32) hal.Error!void {
        fromCtx(ctx).setQueueCuMask(q_handle, mask_words) catch |err| {
            return mapCuMaskErrorToHal(err);
        };
    }

    fn isQueueCuMaskRestrictedVt(ctx: *anyopaque, q_handle: hal.QueueHandle) bool {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        if (q_handle.idx >= self.queues.items.len) return false;
        const q = self.queues.items[q_handle.idx] orelse return false;
        if (!q.has_cu_mask or q.dev_idx >= self.num_devs) return false;
        const d = self.devs[q.dev_idx];
        const cu_count = computeCuCount(d.topo.simd_count, d.topo.simd_per_cu);
        return q.cu_mask_cus < cu_count;
    }

    fn applyDynamicCuMaskRegimeVt(
        ctx: *anyopaque,
        dev: u32,
        decode_q: hal.QueueHandle,
        prefill_q: hal.QueueHandle,
        n_dec: usize,
        n_prefill: usize,
    ) hal.Error!bool {
        const upd = fromCtx(ctx).applyDynamicCuMaskRegime(dev, decode_q, prefill_q, n_dec, n_prefill) catch |err| {
            return mapCuMaskErrorToHal(err);
        };
        return upd.anyMaskChanged();
    }

    /// Strictly non-blocking D2H (`SDMA0` `.bulk`) + H2D (`SDMA1` `.prefetch`) dispatch:
    /// a full or busy `SDMA0` ring never stalls urgent `SDMA1` H2D prefetch.
    pub fn submitSdmaDuplexPairNonBlocking(
        self: *KfdAql,
        dev: u32,
        d2h: ?DuplexTransfer,
        h2d: ?DuplexTransfer,
    ) DuplexNonBlockingOutcome {
        return self.submitSdmaDuplexPairImpl(dev, d2h, h2d, false);
    }

    /// Concurrently submits D2H on SDMA0 (`.bulk`) and H2D on SDMA1 (`.prefetch`).
    /// Phase 1 tries BOTH lanes non-blockingly (`tryLock` + `canFitListNonBlocking`)
    /// with urgent H2D first so a full or busy SDMA0 ring never stalls kicking SDMA1.
    /// Phase 2 retries deferred H2D strictly before deferred D2H. Never holds nested locks.
    pub fn submitSdmaDuplexPair(
        self: *KfdAql,
        dev: u32,
        d2h: ?DuplexTransfer,
        h2d: ?DuplexTransfer,
    ) DuplexPairOutcome {
        const nb = self.submitSdmaDuplexPairImpl(dev, d2h, h2d, true);
        return .{
            .full_duplex = nb.full_duplex,
            .d2h_submitted = nb.d2h_submitted,
            .h2d_submitted = nb.h2d_submitted,
            .d2h_err = nb.d2h_err,
            .h2d_err = nb.h2d_err,
        };
    }

    fn submitSdmaDuplexPairImpl(
        self: *KfdAql,
        dev: u32,
        d2h: ?DuplexTransfer,
        h2d: ?DuplexTransfer,
        allow_blocking: bool,
    ) DuplexNonBlockingOutcome {
        if (dev >= self.num_devs) {
            return .{
                .full_duplex = false,
                .d2h_err = if (d2h != null) error.InvalidGpu else null,
                .h2d_err = if (h2d != null) error.InvalidGpu else null,
            };
        }
        // Initialize/probe urgent H2D (.prefetch) before D2H (.bulk).
        const h2d_slot: ?*SdmaLaneSlot = if (h2d != null) blk: {
            if (allow_blocking) break :blk self.ensureSdmaSlot(dev, .prefetch);
            break :blk self.getOpenSdmaSlotNonBlocking(dev, .prefetch) catch null;
        } else null;
        const d2h_slot: ?*SdmaLaneSlot = if (d2h != null) blk: {
            if (allow_blocking) break :blk self.ensureSdmaSlot(dev, .bulk);
            break :blk self.getOpenSdmaSlotNonBlocking(dev, .bulk) catch null;
        } else null;
        const full_duplex = (d2h_slot != null and h2d_slot != null and d2h_slot.? != h2d_slot.?);
        if (full_duplex) {
            _ = self.sdma_duplex_full_count.fetchAdd(1, .monotonic);
        }

        const DispatchCtx = struct {
            kfd: *KfdAql,
            dev: u32,
            allow_lazy_open: bool,
            fn tryD2h(c: @This(), req: DuplexTransfer) (hal.Error || error{WouldBlock})!void {
                return c.kfd.submitSdmaCopyListNonBlocking(c.dev, req.segs, req.wait_sigs, req.done_sig, .{
                    .lane = .bulk,
                    .yield_on_gate = req.yield_on_gate,
                }, c.allow_lazy_open);
            }
            fn tryH2d(c: @This(), req: DuplexTransfer) (hal.Error || error{WouldBlock})!void {
                return c.kfd.submitSdmaCopyListNonBlocking(c.dev, req.segs, req.wait_sigs, req.done_sig, .{
                    .lane = .prefetch,
                    .yield_on_gate = req.yield_on_gate,
                }, c.allow_lazy_open);
            }
            fn blockD2h(c: @This(), req: DuplexTransfer) hal.Error!void {
                _ = c.kfd.sdma_duplex_d2h_deferred_count.fetchAdd(1, .monotonic);
                return submitSdmaCopyList(c.kfd, c.dev, req.segs, req.wait_sigs, req.done_sig, .{
                    .lane = .bulk,
                    .yield_on_gate = req.yield_on_gate,
                });
            }
            fn blockH2d(c: @This(), req: DuplexTransfer) hal.Error!void {
                _ = c.kfd.sdma_duplex_h2d_deferred_count.fetchAdd(1, .monotonic);
                return submitSdmaCopyList(c.kfd, c.dev, req.segs, req.wait_sigs, req.done_sig, .{
                    .lane = .prefetch,
                    .yield_on_gate = req.yield_on_gate,
                });
            }
        };
        const dctx = DispatchCtx{ .kfd = self, .dev = dev, .allow_lazy_open = allow_blocking };
        return dispatchDuplexPairWith(
            dctx,
            DispatchCtx.tryD2h,
            DispatchCtx.tryH2d,
            DispatchCtx.blockD2h,
            DispatchCtx.blockH2d,
            full_duplex,
            d2h,
            h2d,
            allow_blocking,
        );
    }

    fn submitSdmaDuplexPairVt(
        ctx: *anyopaque,
        dev: u32,
        d2h: ?hal.SdmaDuplexTransfer,
        h2d: ?hal.SdmaDuplexTransfer,
    ) hal.SdmaDuplexPairOutcome {
        return fromCtx(ctx).submitSdmaDuplexPair(dev, d2h, h2d);
    }

    pub fn halHandle(self: *KfdAql) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }

    const vtable = hal.DeviceHAL.VTable{
        .initDevices = initDevices,
        .deinit = deinit,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeerAccess,
        .canAccessPeer = canAccessPeer,
        .grantHostBufferAccess = grantHostBufferAccess,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .submitBarrierEx = submitBarrierEx,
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
        .gpuInfo = gpuInfo,
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .isCapturingQueue = isCapturingQueue,
        .replayGraph = replayGraph,
        .replayGraphPhases = replayGraphPhases,
        .setQueueProfiling = setQueueProfiling,
        .setQueueKernelTrace = setQueueKernelTrace,
        .resolveKernelName = resolveKernelName,
        .getClockCounters = getClockCounters,
        .readSignalTs = readSignalTs,
        .openSmiEvents = openSmiEvents,
        .sdmaSupported = sdmaSupported,
        .setSdmaEnabled = setSdmaEnabledVt,
        .submitSdmaCopyList = submitSdmaCopyList,
        .submitSdmaDuplexPair = submitSdmaDuplexPairVt,
        .createQueueForRole = createQueueForRoleVt,
        .setQueueCuMask = setQueueCuMaskVt,
        .isQueueCuMaskRestricted = isQueueCuMaskRestrictedVt,
        .applyDynamicCuMaskRegime = applyDynamicCuMaskRegimeVt,
        .linkHold = linkHold,
        .linkGateSignal = linkGateSignal,
    };

    fn simdCount(ctx: *anyopaque, dev: u32) u32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return 0;
        return self.devs[dev].topo.simd_count;
    }

    fn gfxTarget(ctx: *anyopaque, dev: u32) u32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return 0;
        return self.devs[dev].topo.gfx_target;
    }

    fn gpuInfo(ctx: *anyopaque, dev: u32) hal.GpuInfo {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) {
            return .{
                .dev_idx = dev,
                .gpu_id = 0,
                .drm_render_minor = 0,
                .simd_count = 0,
                .gfx_target = 0,
            };
        }
        const topo = self.devs[dev].topo;
        return .{
            .dev_idx = dev,
            .gpu_id = topo.gpu_id,
            .drm_render_minor = topo.drm_render_minor,
            .simd_count = topo.simd_count,
            .gfx_target = topo.gfx_target,
            .location_id = topo.location_id,
            .vram_bytes = topo.vram_bytes,
            .simd_per_cu = topo.simd_per_cu,
            .max_waves_per_simd = topo.max_waves_per_simd,
            .lds_size_bytes = topo.lds_size_bytes,
            .wave_size = topo.wave_size,
        };
    }

    fn fromCtx(ctx: *anyopaque) *KfdAql {
        return @ptrCast(@alignCast(ctx));
    }

    fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
        const self = fromCtx(ctx);
        if (gpu_indices.len == 0 or gpu_indices.len > 8) return error.InvalidGpu;

        var discovered: [16]TopoGpu = undefined;
        const n_found = discoverRdnaGpus(&discovered, self.arch_filter_gfx);
        if (n_found == 0) return error.InvalidGpu;

        const first_idx = gpu_indices[0];
        if (first_idx >= n_found) return error.InvalidGpu;
        const expected_tp_gfx = discovered[first_idx].gfx_target;
        for (gpu_indices) |gidx| {
            if (gidx >= n_found) return error.InvalidGpu;
            if (discovered[gidx].gfx_target != expected_tp_gfx) return error.Unsupported;
        }

        const kfd_rc = linux.open("/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(kfd_rc) != .SUCCESS) return error.OpenFailed;
        self.kfd_fd = @intCast(kfd_rc);

        var ver: KfdGetVersionArgs = .{};
        try kfdIoctl(self.kfd_fd, IOC_GET_VERSION, &ver);
        self.kfd_major = ver.major_version;
        self.kfd_minor = ver.minor_version;

        var ap_q = KfdGetProcessAperturesNewArgs{
            .kfd_process_device_apertures_ptr = 0,
            .num_of_nodes = 0,
        };
        try kfdIoctl(self.kfd_fd, IOC_GET_PROCESS_APERTURES_NEW, &ap_q);
        if (ap_q.num_of_nodes == 0) return error.IoctlFailed;

        const apertures = self.allocator.alloc(KfdProcessDeviceApertures, ap_q.num_of_nodes) catch return error.OutOfMemory;
        defer self.allocator.free(apertures);
        @memset(apertures, .{});

        var ap_args = KfdGetProcessAperturesNewArgs{
            .kfd_process_device_apertures_ptr = @intFromPtr(apertures.ptr),
            .num_of_nodes = ap_q.num_of_nodes,
        };
        try kfdIoctl(self.kfd_fd, IOC_GET_PROCESS_APERTURES_NEW, &ap_args);

        var info = hal.TopologyInfo{
            .backend = .kfd_aql,
            .num_gpus = @intCast(gpu_indices.len),
            .gpus = undefined,
        };

        var drm_path_buf: [64]u8 = undefined;
        for (gpu_indices, 0..) |gidx, i| {
            if (gidx >= n_found) return error.InvalidGpu;
            const topo = discovered[gidx];

            const drm_path = bufPrintZ(&drm_path_buf, "/dev/dri/renderD{d}", .{topo.drm_render_minor}) catch return error.OpenFailed;
            const drm_rc = linux.open(drm_path.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
            if (linux.errno(drm_rc) != .SUCCESS) return error.OpenFailed;
            const drm_fd: i32 = @intCast(drm_rc);
            drainVmInitSdma(drm_fd);

            var acq = KfdAcquireVmArgs{ .drm_fd = @intCast(drm_fd), .gpu_id = topo.gpu_id };
            try kfdIoctl(self.kfd_fd, IOC_ACQUIRE_VM, &acq);

            // Wake Navi21 out of S: 0Mhz * GFXOFF before SET_MEMORY_POLICY / BO mappings.
            const wake_rc = linux.mmap(
                null,
                4096,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                -1,
                0,
            );
            if (linux.errno(wake_rc) == .SUCCESS) {
                defer _ = linux.munmap(@ptrFromInt(wake_rc), 4096);
                @as(*volatile u8, @ptrFromInt(wake_rc)).* = 0;
                var svm = KfdSvmArgs6{
                    .start_addr = @intCast(wake_rc),
                    .size = 4096,
                    .op = 0, // KFD_IOCTL_SVM_OP_SET_ATTR
                    .nattr = 6,
                    .attrs = .{
                        .{ .type = 1, .value = topo.gpu_id }, // PREFETCH_LOC
                        .{ .type = 0, .value = 0 }, // PREFERRED_LOC (SYSMEM)
                        .{ .type = 6, .value = 0xffff_ffae }, // CLR_FLAGS
                        .{ .type = 5, .value = 0x51 }, // SET_FLAGS (HOST_ACCESS | GPU_EXEC | GPU_ALWAYS_MAPPED)
                        .{ .type = 2, .value = topo.gpu_id }, // ACCESS
                        .{ .type = 7, .value = 0xff }, // GRANULARITY
                    },
                };
                _ = linux.ioctl(self.kfd_fd, IOC_SVM_6, @intFromPtr(&svm));
            }

            var mempol = KfdSetMemoryPolicyArgs{
                .alternate_aperture_base = 0x20_0000,
                .alternate_aperture_size = 0x7fff_ffe0_0000,
                .gpu_id = topo.gpu_id,
                .default_policy = 1, // COHERENT
                .alternate_policy = 0,
            };
            try kfdIoctl(self.kfd_fd, IOC_SET_MEMORY_POLICY, &mempol);

            var found_ap: ?KfdProcessDeviceApertures = null;
            for (apertures[0..ap_args.num_of_nodes]) |a| {
                if (a.gpu_id == topo.gpu_id) {
                    found_ap = a;
                    break;
                }
            }
            const ap = found_ap orelse return error.InvalidGpu;

            self.devs[i] = .{
                .dev_idx = @intCast(i),
                .topo = topo,
                .drm_fd = drm_fd,
                .ap = ap,
                .hdp_buf = null,
                .trap_buf = null,
                .sig_pool_buf = undefined,
            };
            self.num_devs = @intCast(i + 1);

            // Map MMIO_REMAP (HDP flush page) required for GFX10 MEC doorbell/HDP coherency.
            const hdp_va = try reserveVa(ap, 4096);
            var hdp_args = KfdAllocMemoryOfGpuArgs{
                .va_addr = hdp_va,
                .size = 4096,
                .gpu_id = topo.gpu_id,
                .flags = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP |
                    KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                    KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                    KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
            };
            if (linux.errno(linux.ioctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, @intFromPtr(&hdp_args))) == .SUCCESS) {
                var hdp_devs = [_]u32{topo.gpu_id};
                var hdp_map = KfdMapMemoryToGpuArgs{
                    .handle = hdp_args.handle,
                    .device_ids_array_ptr = @intFromPtr(&hdp_devs),
                    .n_devices = 1,
                };
                try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &hdp_map);
                const hdp_m = linux.mmap(
                    @ptrFromInt(hdp_va),
                    4096,
                    .{ .READ = true, .WRITE = true },
                    .{ .TYPE = .SHARED, .FIXED = true },
                    self.kfd_fd,
                    @bitCast(hdp_args.mmap_offset),
                );
                if (linux.errno(hdp_m) != .SUCCESS) return error.MmapFailed;
                self.devs[i].hdp_buf = .{
                    .va = hdp_va,
                    .size = 4096,
                    .handle = hdp_args.handle,
                    .host_ptr = @ptrFromInt(hdp_m),
                    .kind = .device_uncached,
                    .dev_idx = @intCast(i),
                };
            } else {
                _ = linux.munmap(@ptrFromInt(hdp_va), 4096);
            }

            self.devs[i].sig_pool_buf = try self.allocMemInternal(@intCast(i), SIG_POOL_CAP * 64, .host_pinned);

            var sb_args = KfdSetScratchBackingVaArgs{
                .va_addr = ap.scratch_base,
                .gpu_id = topo.gpu_id,
            };
            kfdIoctl(self.kfd_fd, IOC_SET_SCRATCH_BACKING_VA, &sb_args) catch {};

            const trap_buf = try self.allocMemInternal(@intCast(i), 4096, .host_pinned);
            const trap_words: [*]u32 = @ptrCast(@alignCast(trap_buf.host_ptr.?));
            trap_words[0] = if (topo.gfx_target >= 110000) 0xbfb0_0000 else 0xbf81_0000; // s_endpgm
            asm volatile ("mfence" ::: .{ .memory = true });
            self.devs[i].trap_buf = trap_buf;
            var th_args = KfdSetTrapHandlerArgs{
                .tba_addr = trap_buf.va,
                .tma_addr = trap_buf.va + 2048,
                .gpu_id = topo.gpu_id,
            };
            try kfdIoctl(self.kfd_fd, IOC_SET_TRAP_HANDLER, &th_args);

            if (topo.is_apu) {
                const cus: u32 = if (topo.simd_per_cu > 0) topo.simd_count / topo.simd_per_cu else 0;
                std.debug.print(
                    "[hix2] GPU {d} (gfx{d}, {d} CUs) detected as unified-GTT APU; routing device allocations to GTT ({d:.2} GiB)\n",
                    .{ i, topo.gfx_target, cus, @as(f64, @floatFromInt(topo.vram_bytes)) / (1024.0 * 1024.0 * 1024.0) },
                );
            }

            info.gpus[i] = .{
                .dev_idx = @intCast(i),
                .gpu_id = topo.gpu_id,
                .drm_render_minor = topo.drm_render_minor,
                .simd_count = topo.simd_count,
                .gfx_target = topo.gfx_target,
                .location_id = topo.location_id,
                .vram_bytes = topo.vram_bytes,
                .simd_per_cu = topo.simd_per_cu,
                .max_waves_per_simd = topo.max_waves_per_simd,
                .lds_size_bytes = topo.lds_size_bytes,
                .wave_size = topo.wave_size,
            };
        }
        return info;
    }

    fn deinit(ctx: *anyopaque) void {
        const self = fromCtx(ctx);
        for (self.queues.items, 0..) |maybe_q, idx| {
            if (maybe_q != null) {
                self.destroyQueueInternal(idx);
            }
        }
        self.queues.deinit(self.allocator);
        for (self.modules.items) |*m| {
            self.freeMemInternal(m.vram_buf);
            m.parsed.deinit(self.allocator);
        }
        self.modules.deinit(self.allocator);
        for (self.devs[0..self.num_devs], 0..) |*d, dev_i| {
            for (&d.sdma_lanes) |*slot| {
                self.destroySdmaSlot(@intCast(dev_i), slot);
            }
            if (d.link_gate_sig) |gs| {
                self.freeSignalInternal(@intCast(dev_i), gs);
                d.link_gate_sig = null;
            }
            if (d.blit_sigs[0]) |s0| self.freeSignalInternal(@intCast(dev_i), s0);
            if (d.blit_sigs[1]) |s1| self.freeSignalInternal(@intCast(dev_i), s1);
            if (d.blit_stage) |bs| self.freeMemInternal(bs);
            self.freeMemInternal(d.sig_pool_buf);
            if (d.trap_buf) |tb| self.freeMemInternal(tb);
            if (d.hdp_buf) |hb| self.freeMemInternal(hb);
            _ = linux.close(d.drm_fd);
        }
        self.peer_maps.deinit(self.allocator);
        if (self.hsaco_dir) |dir| self.allocator.free(dir);
        if (self.kfd_fd >= 0) _ = linux.close(self.kfd_fd);
        self.allocator.destroy(self);
    }

    fn reserveVa(ap: KfdProcessDeviceApertures, aligned_size: usize) hal.Error!u64 {
        const rc = linux.mmap(
            null,
            aligned_size,
            .{},
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true },
            -1,
            0,
        );
        if (linux.errno(rc) != .SUCCESS) return error.MmapFailed;
        const va: u64 = @intCast(rc);
        if (va < ap.gpuvm_base or va + aligned_size > ap.gpuvm_limit) {
            std.debug.print("[kfd] reserveVa OOM: va=0x{x} size={d} range=[0x{x}, 0x{x}]\n", .{ va, aligned_size, ap.gpuvm_base, ap.gpuvm_limit });
            _ = linux.munmap(@ptrFromInt(va), aligned_size);
            return error.OutOfMemory;
        }
        return va;
    }

    fn reserveAlignedVa2M(ap: KfdProcessDeviceApertures, aligned: usize) hal.Error!u64 {
        const reserve_sz = aligned + 0x20_0000;
        const raw_rc = linux.mmap(
            null,
            reserve_sz,
            .{},
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true },
            -1,
            0,
        );
        if (linux.errno(raw_rc) != .SUCCESS) return error.MmapFailed;
        const raw_va: u64 = @intCast(raw_rc);
        const va = (raw_va + 0x1f_ffff) & ~@as(u64, 0x1f_ffff);
        const tail = (raw_va + reserve_sz) - (va + aligned);
        if (va > raw_va) _ = linux.munmap(@ptrFromInt(raw_va), @intCast(va - raw_va));
        if (tail > 0) _ = linux.munmap(@ptrFromInt(va + aligned), @intCast(tail));
        if (va < ap.gpuvm_base or va + aligned > ap.gpuvm_limit) {
            std.debug.print("[kfd] reserveAlignedVa2M OOM: va=0x{x} size={d} range=[0x{x}, 0x{x}]\n", .{ va, aligned, ap.gpuvm_base, ap.gpuvm_limit });
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return error.OutOfMemory;
        }
        return va;
    }

    fn allocSvmCwsr(self: *KfdAql, dev: u32, size: usize) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = self.devs[dev];
        const aligned = (@max(size, 4096) + 0xfff) & ~@as(usize, 0xfff);
        const va = try reserveAlignedVa2M(d.ap, aligned);

        const p_rc = linux.mmap(
            @ptrFromInt(va),
            aligned,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .FIXED = true, .ANONYMOUS = true },
            -1,
            0,
        );
        if (linux.errno(p_rc) != .SUCCESS) {
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return error.MmapFailed;
        }
        // Fault all CWSR pages before IOC_SVM prefetch so svm_range_prefetch maps the full save area.
        var p_off: usize = 0;
        while (p_off < aligned) : (p_off += 4096) {
            @as(*volatile u8, @ptrFromInt(p_rc + p_off)).* = 0;
        }

        // PREFETCH_LOC = gpu_id wakes Navi21 from S: 0Mhz * GFXOFF prior to CREATE_QUEUE.
        var svm = KfdSvmArgs6{
            .start_addr = va,
            .size = aligned,
            .op = 0, // KFD_IOCTL_SVM_OP_SET_ATTR
            .nattr = 6,
            .attrs = .{
                .{ .type = 1, .value = d.topo.gpu_id }, // PREFETCH_LOC
                .{ .type = 0, .value = 0 }, // PREFERRED_LOC (SYSMEM)
                .{ .type = 6, .value = 0xffff_ffae }, // CLR_FLAGS
                .{ .type = 5, .value = 0x51 }, // SET_FLAGS (HOST_ACCESS | GPU_EXEC | GPU_ALWAYS_MAPPED)
                .{ .type = 2, .value = d.topo.gpu_id }, // ACCESS
                .{ .type = 7, .value = 0xff }, // GRANULARITY
            },
        };
        kfdIoctl(self.kfd_fd, IOC_SVM_6, &svm) catch |err| {
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return err;
        };

        return .{
            .va = va,
            .size = aligned,
            .handle = 0,
            .host_ptr = @ptrFromInt(p_rc),
            .kind = .host_pinned,
            .dev_idx = dev,
        };
    }

    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.allocMemInternal(dev, bytes, kind);
    }

    fn importDmabuf(ctx: *anyopaque, dev: u32, dmabuf_fd: i32, size: usize) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.importDmabufInternal(dev, dmabuf_fd, size);
    }

    fn importDmabufInternal(self: *KfdAql, dev: u32, dmabuf_fd: i32, size: usize) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (dmabuf_fd < 0) return error.IoctlFailed;
        const d = self.devs[dev];
        const aligned = (@max(size, 4096) + 0xfff) & ~@as(usize, 0xfff);
        const va = try reserveVa(d.ap, aligned);

        var args = KfdImportDmabufArgs{
            .va_addr = va,
            .gpu_id = d.topo.gpu_id,
            .dmabuf_fd = @intCast(dmabuf_fd),
        };
        kfdIoctl(self.kfd_fd, IOC_IMPORT_DMABUF, &args) catch |err| {
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return err;
        };

        var dev_ids = [_]u32{d.topo.gpu_id};
        var map_args = KfdMapMemoryToGpuArgs{
            .handle = args.handle,
            .device_ids_array_ptr = @intFromPtr(&dev_ids),
            .n_devices = 1,
        };
        kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args) catch |err| {
            var free_args = KfdFreeMemoryOfGpuArgs{ .handle = args.handle };
            _ = linux.ioctl(self.kfd_fd, IOC_FREE_MEMORY_OF_GPU, @intFromPtr(&free_args));
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return err;
        };

        return .{
            .va = va,
            .size = aligned,
            .handle = args.handle,
            .host_ptr = null,
            .kind = .device_cached,
            .dev_idx = dev,
        };
    }

    fn freeKfdHandle(kfd_fd: linux.fd_t, handle: u64, gpu_id: u32, do_unmap: bool) void {
        if (do_unmap) {
            var dev_ids = [_]u32{gpu_id};
            var unmap = KfdMapMemoryToGpuArgs{
                .handle = handle,
                .device_ids_array_ptr = @intFromPtr(&dev_ids),
                .n_devices = 1,
            };
            _ = linux.ioctl(kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&unmap));
        }
        var free_args = KfdFreeMemoryOfGpuArgs{ .handle = handle };
        _ = linux.ioctl(kfd_fd, IOC_FREE_MEMORY_OF_GPU, @intFromPtr(&free_args));
    }

    fn allocKfdGpuBuf(
        self: *KfdAql,
        dev: u32,
        va: u64,
        aligned: usize,
        flags_in: u32,
        mmap_off_in: u64,
        map_drm: bool,
        zero_host: bool,
        kind: hal.MemKind,
        allow_small_bar_fallback: bool,
        read_only_host: bool,
    ) hal.Error!hal.GpuBuf {
        const d = self.devs[dev];
        var do_mmap = map_drm;
        errdefer _ = linux.munmap(@ptrFromInt(va), aligned);

        var args = KfdAllocMemoryOfGpuArgs{
            .va_addr = va,
            .size = aligned,
            .mmap_offset = mmap_off_in,
            .gpu_id = d.topo.gpu_id,
            .flags = flags_in,
        };
        kfdIoctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, &args) catch |err| {
            if (allow_small_bar_fallback and (err == error.IoctlFailed or err == error.OutOfMemory)) {
                do_mmap = false;
                args = KfdAllocMemoryOfGpuArgs{
                    .va_addr = va,
                    .size = aligned,
                    .mmap_offset = mmap_off_in,
                    .gpu_id = d.topo.gpu_id,
                    .flags = flags_in & ~KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
                };
                try kfdIoctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, &args);
                if (!self.devs[dev].small_bar) {
                    self.devs[dev].small_bar = true;
                    std.debug.print(
                        "[hix2] WARN: GPU {d} (gpu_id={d}) has a small PCIe BAR (Resizable BAR disabled); falling back to GPU blit staging for H2D/D2H. Enable Above 4G Decoding + Resizable BAR in BIOS for direct BAR VRAM access and multi-GPU P2P.\n",
                        .{ dev, d.topo.gpu_id },
                    );
                }
            } else {
                return err;
            }
        };
        var mapped = false;
        errdefer freeKfdHandle(self.kfd_fd, args.handle, d.topo.gpu_id, mapped);

        var dev_ids = [_]u32{d.topo.gpu_id};
        var map_args = KfdMapMemoryToGpuArgs{
            .handle = args.handle,
            .device_ids_array_ptr = @intFromPtr(&dev_ids),
            .n_devices = 1,
        };
        try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args);
        mapped = true;

        var host_ptr: ?[*]u8 = if (mmap_off_in != 0) @ptrFromInt(va) else null;
        if (do_mmap) {
            const prot: linux.PROT = if (read_only_host) .{ .READ = true } else .{ .READ = true, .WRITE = true };
            const m_rc = linux.mmap(
                @ptrFromInt(va),
                aligned,
                prot,
                .{ .TYPE = .SHARED, .FIXED = true },
                d.drm_fd,
                @bitCast(args.mmap_offset),
            );
            if (linux.errno(m_rc) != .SUCCESS) return error.MmapFailed;
            host_ptr = @ptrFromInt(m_rc);
            if (zero_host and !read_only_host) @memset(host_ptr.?[0..aligned], 0);
        }

        return .{
            .va = va,
            .size = aligned,
            .handle = args.handle,
            .host_ptr = host_ptr,
            .kind = kind,
            .dev_idx = dev,
        };
    }

    fn allocGttBuf(self: *KfdAql, dev: u32, bytes: usize, gpu_cached: bool, map_host: bool, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const aligned = (@max(bytes, 4096) + 0xfff) & ~@as(usize, 0xfff);
        const va = try reserveAlignedVa2M(self.devs[dev].ap, aligned);
        const flags: u32 = KFD_IOC_ALLOC_MEM_FLAGS_GTT |
            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
            (if (!gpu_cached) (KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED) else 0);
        // Map gpu_cached GTT BOs read-only on host so immutable weights remain CPU-readable
        // without risking non-coherent CPU writes; copyH2D routes gpu_cached via GPU blit.
        // APU `.device_cached` passes map_host=false so callers expecting discrete-VRAM semantics
        // (host_ptr == null -> GPU blit) never @memset/@memcpy a PROT_READ mapping.
        return self.allocKfdGpuBuf(dev, va, aligned, flags, 0, map_host, map_host and !gpu_cached, kind, false, gpu_cached);
    }

    fn allocMemInternal(self: *KfdAql, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = self.devs[dev];
        const aligned = (@max(bytes, 4096) + 0xfff) & ~@as(usize, 0xfff);

        if (kind == .host_pinned or kind == .host_gpu_cached) {
            return self.allocGttBuf(dev, bytes, kind == .host_gpu_cached, true, kind);
        }

        // Unified-GTT APUs expose a tiny carveout (`mem_info_vram_total << gtt_total`).
        // Route device allocations straight into GTT so models larger than the carveout
        // fit natively. Leave `.device_cached` unmapped on host (host_ptr=null, H2D/D2H
        // via blit, matching discrete VRAM) and map `.host_vram_bar` / `.device_uncached`
        // host-RW coherent (so module load writes and host-mapped ring buffers work).
        if (d.topo.is_apu) {
            const gpu_cached = kind == .device_cached;
            return self.allocGttBuf(dev, bytes, gpu_cached, !gpu_cached, kind);
        }

        // VRAM allocation (device_cached, device_uncached, or host_vram_bar)
        const va = try reserveVa(d.ap, aligned);
        var flags: u32 = KFD_IOC_ALLOC_MEM_FLAGS_VRAM |
            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        var want_bar = false;
        if (kind == .device_uncached) {
            flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        } else if (kind == .host_vram_bar and !d.small_bar) {
            flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
            want_bar = true;
        }
        return self.allocKfdGpuBuf(dev, va, aligned, flags, 0, want_bar, false, kind, want_bar, false);
    }

    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.freeMemInternal(buf);
    }

    fn freeMemInternal(self: *KfdAql, buf: hal.GpuBuf) void {
        if (buf.dev_idx >= self.num_devs) return;
        if (self.peer_maps.fetchRemove(buf.handle)) |kv| {
            const peer_mask = kv.value;
            for (0..self.num_devs) |pidx| {
                if (pidx >= 64) break;
                const bit = @as(u64, 1) << @intCast(pidx);
                if ((peer_mask & bit) != 0 and pidx != buf.dev_idx) {
                    const pgid = self.devs[pidx].topo.gpu_id;
                    var p_ids = [_]u32{pgid};
                    var p_unmap = KfdMapMemoryToGpuArgs{
                        .handle = buf.handle,
                        .device_ids_array_ptr = @intFromPtr(&p_ids),
                        .n_devices = 1,
                    };
                    _ = linux.ioctl(self.kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&p_unmap));
                }
            }
        }
        _ = linux.munmap(@ptrFromInt(buf.va), buf.size);
        freeKfdHandle(self.kfd_fd, buf.handle, self.devs[buf.dev_idx].topo.gpu_id, true);
    }

    fn canAccessPeer(ctx: *anyopaque, src_dev: u32, dst_dev: u32) bool {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        if (src_dev >= self.num_devs or dst_dev >= self.num_devs) return false;
        if (src_dev == dst_dev) return true;
        return !self.devs[src_dev].small_bar and !self.devs[dst_dev].small_bar;
    }

    fn enablePeerAccessUnlocked(self: *KfdAql, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!bool {
        if (src_dev >= self.num_devs or dst_dev >= self.num_devs) return error.InvalidGpu;
        if (src_dev == dst_dev) return false;
        if (dst_dev >= 64) return error.InvalidGpu;
        const bit = @as(u64, 1) << @intCast(dst_dev);
        const cur_mask = self.peer_maps.get(buf.handle) orelse 0;
        if ((cur_mask & bit) != 0) return false;
        const dst_ap = self.devs[dst_dev].ap;
        if (buf.va < dst_ap.gpuvm_base or buf.va + buf.size > dst_ap.gpuvm_limit) {
            return error.OutOfMemory;
        }
        var dev_ids = [_]u32{self.devs[dst_dev].topo.gpu_id};
        var map_args = KfdMapMemoryToGpuArgs{
            .handle = buf.handle,
            .device_ids_array_ptr = @intFromPtr(&dev_ids),
            .n_devices = 1,
        };
        try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args);
        self.peer_maps.put(self.allocator, buf.handle, cur_mask | bit) catch {
            _ = linux.ioctl(self.kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&map_args));
            return error.OutOfMemory;
        };
        return true;
    }

    fn enablePeerAccess(ctx: *anyopaque, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!u64 {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        _ = try self.enablePeerAccessUnlocked(src_dev, dst_dev, buf);
        return buf.va;
    }

    fn grantSvmAccessRange(self: *KfdAql, va: u64, size: usize, dst_devs: []const u32) hal.Error!void {
        if (va == 0 or size == 0) return error.Unsupported;
        for (dst_devs) |dst_dev| {
            if (dst_dev >= self.num_devs) return error.InvalidGpu;
            var svm = KfdSvmArgs6{
                .start_addr = va,
                .size = size,
                .op = 0, // KFD_IOCTL_SVM_OP_SET_ATTR
                .nattr = 1,
                .attrs = .{
                    .{ .type = 2, .value = self.devs[dst_dev].topo.gpu_id }, // KFD_IOCTL_SVM_ATTR_ACCESS
                    .{ .type = 0, .value = 0 },
                    .{ .type = 0, .value = 0 },
                    .{ .type = 0, .value = 0 },
                    .{ .type = 0, .value = 0 },
                    .{ .type = 0, .value = 0 },
                },
            };
            try kfdIoctl(self.kfd_fd, IOC_SVM_6, &svm);
        }
    }

    /// Grants GPU access to a `.host_pinned` or `.host_gpu_cached` buffer across
    /// all devices in `dst_devs`. SVM ranges (`handle == 0`) receive per-GPU
    /// `KFD_IOCTL_SVM_ATTR_ACCESS`; GTT BOs (`handle != 0`) are mapped via
    /// `IOC_MAP_MEMORY_TO_GPU` with full rollback on partial failure.
    fn grantHostBufferAccess(ctx: *anyopaque, buf: hal.GpuBuf, dst_devs: []const u32) hal.Error!void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        if (buf.dev_idx >= self.num_devs) return error.InvalidGpu;
        if (buf.kind != .host_pinned and buf.kind != .host_gpu_cached) return error.Unsupported;
        if (buf.handle == 0) {
            return self.grantSvmAccessRange(buf.va, buf.size, dst_devs);
        }
        var added_mask: u64 = 0;
        errdefer if (added_mask != 0) {
            const cur = self.peer_maps.get(buf.handle) orelse 0;
            const remaining = cur & ~added_mask;
            if (remaining == 0) {
                _ = self.peer_maps.remove(buf.handle);
            } else {
                self.peer_maps.put(self.allocator, buf.handle, remaining) catch {};
            }
            for (0..self.num_devs) |pidx| {
                if (pidx >= 64) break;
                const bit = @as(u64, 1) << @intCast(pidx);
                if ((added_mask & bit) != 0) {
                    var p_ids = [_]u32{self.devs[pidx].topo.gpu_id};
                    var p_unmap = KfdMapMemoryToGpuArgs{
                        .handle = buf.handle,
                        .device_ids_array_ptr = @intFromPtr(&p_ids),
                        .n_devices = 1,
                    };
                    _ = linux.ioctl(self.kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&p_unmap));
                }
            }
        };
        for (dst_devs) |dst_dev| {
            if (try self.enablePeerAccessUnlocked(buf.dev_idx, dst_dev, buf)) {
                added_mask |= @as(u64, 1) << @intCast(dst_dev);
            }
        }
    }

    fn copyElfSegments(dst: []u8, parsed: elf_hsaco.ParsedElf, elf_bytes: []const u8) void {
        @memset(dst, 0);
        for (parsed.segments) |seg| {
            const dst_off: usize = @intCast(seg.vaddr - parsed.min_vaddr);
            @memcpy(dst[dst_off .. dst_off + seg.filesz], elf_bytes[seg.file_off .. seg.file_off + seg.filesz]);
        }
    }

    fn loadModuleInternal(self: *KfdAql, dev: u32, elf_bytes: []const u8, host_code: bool) hal.Error!hal.ModuleHandle {
        if (dev >= self.num_devs) return error.InvalidGpu;
        var digest: [32]u8 = undefined;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(elf_bytes);
        hasher.final(&digest);
        for (self.modules.items, 0..) |m, idx| {
            if (m.dev_idx == dev and m.host_code == host_code and m.elf_len == elf_bytes.len and std.mem.eql(u8, &m.sha256, &digest)) {
                return .{ .dev_idx = dev, .idx = idx };
            }
        }

        var parsed = elf_hsaco.parseHsaco(self.allocator, elf_bytes) catch return error.InvalidElf;
        errdefer parsed.deinit(self.allocator);

        const code_buf = if (host_code)
            try self.allocMemInternal(dev, @intCast(parsed.total_size), .host_pinned)
        else
            try self.allocMemInternal(dev, @intCast(parsed.total_size), .host_vram_bar);
        errdefer self.freeMemInternal(code_buf);

        if (code_buf.host_ptr) |dst| {
            copyElfSegments(dst[0..code_buf.size], parsed, elf_bytes);
            asm volatile ("sfence" ::: .{ .memory = true });
            const flush_probe: *const volatile u8 = @ptrCast(dst);
            _ = flush_probe.*;
        } else {
            const flat = self.allocator.alloc(u8, @intCast(code_buf.size)) catch return error.OutOfMemory;
            defer self.allocator.free(flat);
            copyElfSegments(flat, parsed, elf_bytes);
            try self.copyH2DInternal(code_buf, 0, flat);
        }

        const mod_idx = self.modules.items.len;
        self.modules.append(self.allocator, .{
            .dev_idx = dev,
            .host_code = host_code,
            .elf_len = elf_bytes.len,
            .sha256 = digest,
            .vram_buf = code_buf,
            .parsed = parsed,
        }) catch return error.OutOfMemory;
        return .{ .dev_idx = dev, .idx = mod_idx };
    }

    fn loadHsaco(ctx: *anyopaque, dev: u32, elf_bytes: []const u8) hal.Error!hal.ModuleHandle {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.loadModuleInternal(dev, elf_bytes, false);
    }

    fn getKernelInternal(self: *KfdAql, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        if (mod.idx >= self.modules.items.len) return error.KernelNotFound;
        const m = self.modules.items[mod.idx];
        for (m.parsed.kernels) |k| {
            if (std.mem.eql(u8, k.name, symbol)) {
                return .{
                    .module_idx = mod.idx,
                    .symbol_ptr = m.vram_buf.va + k.symbol_off,
                    .kernarg_size = k.kernarg_segment_size,
                    .group_segment_size = k.group_segment_fixed_size,
                    .private_segment_size = k.private_segment_fixed_size,
                    .hidden_offset = k.hidden_offset,
                    .vgpr_count = k.vgpr_count,
                    .kd_vgprs = k.kd_vgprs,
                    .sgpr_count = k.sgpr_count,
                    .wavefront_size = k.wavefront_size,
                };
            }
        }
        return error.KernelNotFound;
    }

    fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.getKernelInternal(mod, symbol);
    }

    fn createQueue(ctx: *anyopaque, dev: u32, priority: hal.QueuePriority) hal.Error!hal.QueueHandle {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.createQueueInternal(dev, priority);
    }

    fn createQueueInternal(self: *KfdAql, dev: u32, priority: hal.QueuePriority) hal.Error!hal.QueueHandle {
        const qos = resolveQueueQosPolicy(priority, false, false, self.decode_qos_mode);
        return self.createQueueInternalEx(
            dev,
            priority,
            qos.is_realtime,
            null,
            qos.apply_auto_prefill_mask,
        );
    }

    fn createQueueInternalEx(
        self: *KfdAql,
        dev: u32,
        priority: hal.QueuePriority,
        is_realtime: bool,
        explicit_cu_mask_spec: ?[]const u8,
        apply_auto_prefill_mask: bool,
    ) hal.Error!hal.QueueHandle {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = self.devs[dev];
        const cu_count = computeCuCount(d.topo.simd_count, d.topo.simd_per_cu);

        // Derive/validate CU mask before allocating ring/CWSR/kernarg buffers.
        const explicit_mask = (explicit_cu_mask_spec != null);
        const pre_mask: ?CuMask = if (explicit_cu_mask_spec) |ms| blk: {
            break :blk parseCuMaskSpec(ms, cu_count) catch {
                return error.IoctlFailed;
            };
        } else if (apply_auto_prefill_mask and priority == .normal)
            autoPrefillCuMask(cu_count, self.decode_qos_mode)
        else
            null;

        const ring_buf = try self.allocMemInternal(dev, RING_BYTES, .host_pinned);
        errdefer self.freeMemInternal(ring_buf);
        const ctrl_buf = try self.allocMemInternal(dev, 4096, .host_pinned);
        errdefer self.freeMemInternal(ctrl_buf);
        const eop_buf = try self.allocMemInternal(dev, 4096, .device_cached);
        errdefer self.freeMemInternal(eop_buf);
        const cwsr_needed = std.mem.alignForward(usize, @as(usize, d.topo.cwsr_size) + @as(usize, d.topo.ctl_stack_size) + 0x12000, 4096);
        const cwsr_alloc_sz: usize = @max(@as(usize, 0x1801000), cwsr_needed);
        const cwsr_buf = try self.allocSvmCwsr(dev, cwsr_alloc_sz);
        errdefer _ = linux.munmap(@ptrFromInt(cwsr_buf.va), cwsr_buf.size);
        const kernarg_buf = try self.allocMemInternal(dev, KERNARG_RING_BYTES, .host_pinned);
        errdefer self.freeMemInternal(kernarg_buf);

        const base = ctrl_buf.host_ptr.?;
        const writeU32 = struct {
            fn f(p: [*]u8, off: usize, v: u32) void {
                const ptr: *volatile u32 = @ptrCast(@alignCast(p + off));
                ptr.* = v;
            }
        }.f;
        const writeU64 = struct {
            fn f(p: [*]u8, off: usize, v: u64) void {
                const ptr: *volatile u64 = @ptrCast(@alignCast(p + off));
                ptr.* = v;
            }
        }.f;

        // Populate amd_queue_t fields before CREATE_QUEUE.
        writeU64(base, 0x00, 0x0000_0001_0000_0000); // MULTI + KERNEL_DISPATCH
        writeU64(base, 0x08, ring_buf.va);
        writeU64(base, 0x10, 0);
        writeU32(base, 0x18, QUEUE_PACKETS);
        writeU64(base, 0x20, 1);
        writeU64(base, 0x38, 0); // write_dispatch_id
        writeU32(base, 0x40, @intCast(d.ap.lds_base >> 32));
        writeU32(base, 0x44, @intCast(d.ap.scratch_base >> 32));
        writeU32(base, 0x48, cu_count - 1); // max_cu_id
        writeU32(base, 0x4c, 31); // max_wave_id
        writeU64(base, 0x80, 0); // read_dispatch_id
        writeU32(base, 0x88, 0x80); // read_dispatch_id_field_base_byte_offset
        writeU32(base, 0x8c, 0);
        writeU32(base, 0xb4, 2); // AMD_QUEUE_PROPERTIES_IS_PTR64
        writeU64(base, 0xc0, 0);
        asm volatile ("mfence" ::: .{ .memory = true });

        const req_prio: u32 = if (is_realtime)
            KFD_QUEUE_PRIORITY_REALTIME
        else if (priority == .high)
            KFD_QUEUE_PRIORITY_HIGH
        else
            KFD_QUEUE_PRIORITY_LOW;
        var cq = KfdCreateQueueArgs{
            .ring_base_address = ring_buf.va,
            .write_pointer_address = ctrl_buf.va + 0x38,
            .read_pointer_address = ctrl_buf.va + 0x80,
            .ring_size = @intCast(RING_BYTES),
            .gpu_id = d.topo.gpu_id,
            .queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
            .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
            .queue_priority = req_prio,
            .eop_buffer_address = eop_buf.va,
            .eop_buffer_size = 4096,
            .ctx_save_restore_address = cwsr_buf.va,
            .ctx_save_restore_size = d.topo.cwsr_size,
            .ctl_stack_size = d.topo.ctl_stack_size,
        };
        const actual_prio = try createComputeQueueWithPriorityFallback(self.kfd_fd, kfdIoctlErrno, &cq, req_prio);
        errdefer {
            var dq = KfdDestroyQueueArgs{ .queue_id = cq.queue_id };
            _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
        }

        var has_cu_mask = false;
        var cu_mask_cus: u32 = 0;
        var cu_mask_cached: ?CuMask = null;
        if (pre_mask) |cm| {
            if (setCuMaskWithIoctl(self.kfd_fd, kfdIoctlErrno, cq.queue_id, cm.slice(), cu_count)) {
                has_cu_mask = true;
                cu_mask_cus = cm.popCount();
                cu_mask_cached = cm;
            } else |err| {
                // In default `auto` mode, gracefully skip if the kernel/sandbox refuses SET_CU_MASK;
                // fail closed when explicitly requested via `--decode-qos on` or `createPrefillQueue`.
                if (explicit_mask or self.decode_qos_mode == .on or
                    (err != error.Unsupported and err != error.PermissionDenied and err != error.InvalidArgument))
                {
                    return error.IoctlFailed;
                }
            }
        }

        const db_page_off = cq.doorbell_offset & ~@as(u64, 0x1fff);
        const db_byte_off: usize = @intCast(cq.doorbell_offset & 0x1fff);
        const db_rc = linux.mmap(
            null,
            8192,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            self.kfd_fd,
            @bitCast(db_page_off),
        );
        if (linux.errno(db_rc) != .SUCCESS) return error.MmapFailed;
        const db_page: [*]align(4096) u8 = @ptrFromInt(db_rc);
        errdefer _ = linux.munmap(db_page, 8192);
        const db_ptr: *volatile u64 = @ptrCast(@alignCast(db_page + db_byte_off));

        const q_idx = self.queues.items.len;
        self.queues.append(self.allocator, QueueCtx{
            .dev_idx = dev,
            .queue_id = cq.queue_id,
            .ring_buf = ring_buf,
            .ctrl_buf = ctrl_buf,
            .eop_buf = eop_buf,
            .cwsr_buf = cwsr_buf,
            .kernarg_buf = kernarg_buf,
            .doorbell_page = db_page,
            .doorbell_ptr = db_ptr,
            .priority_actual = actual_prio,
            .has_cu_mask = has_cu_mask,
            .cu_mask_cus = cu_mask_cus,
            .cu_mask_cached = cu_mask_cached,
            .cu_mask_updates = if (has_cu_mask) 1 else 0,
        }) catch return error.OutOfMemory;

        return .{ .dev_idx = dev, .idx = q_idx };
    }

    fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.destroyQueueInternal(q.idx);
    }

    fn destroyQueueInternal(self: *KfdAql, q_idx: usize) void {
        if (q_idx >= self.queues.items.len) return;
        if (self.queues.items[q_idx]) |q| {
            var dq = KfdDestroyQueueArgs{ .queue_id = q.queue_id };
            _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
            const d = &self.devs[q.dev_idx];
            if (d.cu_regime_pair) |ids| {
                if (ids[0] == q.queue_id or ids[1] == q.queue_id) {
                    d.cu_regime.reset();
                    d.cu_regime_pair = null;
                }
            }
            d.link_gate_mu.lock();
            if (d.link_gate_owner_q == q_idx) {
                d.link_gate_owner_q = null;
                if (d.link_gate_sig) |gs| {
                    if (gs.host_ptr) |hp| {
                        const cur = @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(hp))), .acquire);
                        if ((cur & 1) != 0) {
                            _ = @atomicRmw(i64, @as(*i64, @ptrCast(@volatileCast(hp))), .Sub, 1, .release);
                        }
                    }
                }
            }
            d.link_gate_mu.unlock();
            _ = linux.munmap(q.doorbell_page, 8192);
            self.freeMemInternal(q.kernarg_buf);
            _ = linux.munmap(@ptrFromInt(q.cwsr_buf.va), q.cwsr_buf.size);
            self.freeMemInternal(q.eop_buf);
            self.freeMemInternal(q.ctrl_buf);
            self.freeMemInternal(q.ring_buf);
            self.queues.items[q_idx] = null;
        }
    }

    fn waitRingSpace(q: *QueueCtx) hal.Error!void {
        return waitRingSpaceN(q, 1);
    }

    fn waitRingSpaceN(q: *QueueCtx, needed_pkts: usize) hal.Error!void {
        const need: u64 = @intCast(needed_pkts);
        if (need >= QUEUE_PACKETS - 2) return error.OutOfMemory;
        const rptr_ptr: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
        if ((q.write_idx -% rptr_ptr.*) + need < QUEUE_PACKETS - 2) return;

        // Flush any deferred doorbells before waiting for ring space so CP actually consumes queued packets.
        flushQueuePtr(q);

        const wptr_ptr: *u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);
        const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
        var last_poke_ns: i128 = t0_ns;
        var spin_i: u32 = 0;
        while ((q.write_idx -% rptr_ptr.*) + need >= QUEUE_PACKETS - 2) {
            if ((spin_i & 255) == 0) {
                var ts1: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts1);
                const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                if (t1_ns - t0_ns >= 60_000_000_000) {
                    std.debug.print("KFD ring-full timeout: wptr={d} rptr={d} cap={d} need={d}\n", .{
                        q.write_idx, rptr_ptr.*, QUEUE_PACKETS, needed_pkts,
                    });
                    return error.Timeout;
                }
                if (t1_ns - last_poke_ns >= 1_000_000 and q.write_idx > 0) {
                    @atomicStore(u64, wptr_ptr, q.write_idx, .release);
                    asm volatile ("mfence" ::: .{ .memory = true });
                    q.doorbell_ptr.* = q.write_idx - 1;
                    last_poke_ns = t1_ns;
                }
            }
            spin_i +%= 1;
            std.atomic.spinLoopHint();
        }
    }

    fn flushQueuePtr(q: *QueueCtx) void {
        if (q.last_flushed_idx >= q.write_idx) return;
        const wptr_ptr: *u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
        @atomicStore(u64, wptr_ptr, q.write_idx, .release);
        asm volatile ("mfence" ::: .{ .memory = true });
        q.doorbell_ptr.* = q.write_idx - 1;
        q.last_flushed_idx = q.write_idx;
    }

    fn flushQueue(ctx: *anyopaque, q_handle: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return;
        if (self.queues.items[q_handle.idx]) |*q| {
            flushQueuePtr(q);
        }
    }

    fn submitKernel(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return submitKernelEx(ctx, q_handle, k, grid, block, lds_bytes, kernarg_bytes, signal, .{});
    }

    fn beginGraphCapture(ctx: *anyopaque, q_handle: hal.QueueHandle, graph: *hal.AqlGraph) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);
        std.debug.assert(q.capture_graph == null);
        graph.reset();
        q.capture_link_hold_depth = 0;
        q.capture_graph = graph;
    }

    fn endGraphCapture(ctx: *anyopaque, q_handle: hal.QueueHandle) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);
        if (q.capture_link_hold_depth > 0) {
            q.capture_link_hold_depth = 0;
            if (q.capture_graph) |g| g.reset();
        }
        q.capture_graph = null;
    }

    fn isCapturingQueue(ctx: *anyopaque, q_handle: hal.QueueHandle) bool {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return false;
        const q = self.queues.items[q_handle.idx] orelse return false;
        return q.capture_graph != null;
    }

    fn replayGraph(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        graph: *const hal.AqlGraph,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return replayGraphPhases(ctx, q_handle, graph, signal, &.{});
    }

    fn replayGraphPhases(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        graph: *const hal.AqlGraph,
        signal: ?*hal.Signal,
        phase_patches: []const hal.PhaseSignalPatch,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);

        const n_pkts = graph.packets.items.len;
        if (n_pkts == 0) {
            if (signal != null) try submitBarrier(ctx, q_handle, &.{}, signal);
            return;
        }

        const need_trailing_barrier = (signal != null) and !graph.last_is_barrier_safe;
        var extra_phase_barriers: usize = 0;
        if (phase_patches.len > 0) {
            var c_patch_i: usize = 0;
            for (graph.packets.items, 0..) |raw_pkt, i| {
                while (c_patch_i < phase_patches.len and phase_patches[c_patch_i].pkt_idx < i) : (c_patch_i += 1) {}
                if (c_patch_i < phase_patches.len and phase_patches[c_patch_i].pkt_idx == i) {
                    const is_end_sig_pkt = (i + 1 == n_pkts and signal != null and !need_trailing_barrier);
                    if (!is_end_sig_pkt and std.mem.readInt(u64, raw_pkt[56..64], .little) != 0) {
                        extra_phase_barriers += 1;
                    }
                    c_patch_i += 1;
                }
            }
        }
        const total_pkts = n_pkts + extra_phase_barriers + @as(usize, if (need_trailing_barrier) 1 else 0);
        try waitRingSpaceN(q, total_pkts);

        const hgen = self.host_write_gen.load(.acquire);
        const need_sys_acq = (q.seen_host_gen != hgen) or (graph.patches.items.len > 0) or (graph.bank_va_patches.items.len > 0);
        if (need_sys_acq) q.seen_host_gen = hgen;

        if (signal) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
        }

        const ring_pkts: [*]AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
        const barrier_ring: [*]AqlBarrierPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
        const base_idx = q.write_idx;
        const kt_opt = q.kernel_trace;
        var patch_i: usize = 0;
        var out_off: usize = 0;
        for (graph.packets.items, 0..) |raw_pkt, i| {
            const slot: usize = @intCast((base_idx + out_off) & (QUEUE_PACKETS - 1));
            const dst_bytes: [*]u8 = @ptrCast(&ring_pkts[slot]);
            @memcpy(dst_bytes[2..64], raw_pkt[2..64]);

            var hdr: u16 = std.mem.readInt(u16, raw_pkt[0..2], .little);
            const pkt_type: u8 = @truncate(hdr & 0xFF);
            if (i == 0 and need_sys_acq) {
                hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCACQUIRE_SHIFT);
                hdr |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
            }
            const is_end_sig_pkt = (i + 1 == n_pkts and signal != null and !need_trailing_barrier);
            var patch_matched = false;
            if (phase_patches.len > 0) {
                while (patch_i < phase_patches.len and phase_patches[patch_i].pkt_idx < i) : (patch_i += 1) {}
                if (patch_i < phase_patches.len and phase_patches[patch_i].pkt_idx == i) {
                    patch_matched = true;
                }
            }
            if (is_end_sig_pkt) {
                hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCRELEASE_SHIFT);
                hdr |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
                ring_pkts[slot].completion_signal = signal.?.handle_va;
                if (kt_opt) |kt| {
                    if (pkt_type == HSA_PACKET_TYPE_KERNEL_DISPATCH and kt.len < kt.entries.len) {
                        kt.entries[kt.len] = .{ .symbol_ptr = ring_pkts[slot].kernel_object, .sig = signal.?.* };
                        kt.len += 1;
                    }
                }
                @atomicStore(u16, &ring_pkts[slot].header, hdr, .release);
                out_off += 1;
            } else if (patch_matched) {
                const p_sig = phase_patches[patch_i].signal;
                if (p_sig.host_ptr) |hp| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
                }
                if (ring_pkts[slot].completion_signal == 0) {
                    hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCRELEASE_SHIFT);
                    hdr |= HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
                    ring_pkts[slot].completion_signal = p_sig.handle_va;
                    if (kt_opt) |kt| {
                        if (pkt_type == HSA_PACKET_TYPE_KERNEL_DISPATCH and kt.len < kt.entries.len) {
                            kt.entries[kt.len] = .{ .symbol_ptr = ring_pkts[slot].kernel_object, .sig = p_sig.* };
                            kt.len += 1;
                        }
                    }
                    @atomicStore(u16, &ring_pkts[slot].header, hdr, .release);
                    out_off += 1;
                } else {
                    // Packet already carries a signal (e.g. link-gate barrier); commit it intact
                    // and emit a separate agent barrier for the profiler phase timestamp.
                    @atomicStore(u16, &ring_pkts[slot].header, hdr, .release);
                    out_off += 1;
                    const p_slot: usize = @intCast((base_idx + out_off) & (QUEUE_PACKETS - 1));
                    writeRingBarrierSlot(barrier_ring, p_slot, p_sig.handle_va, HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_AGENT);
                    out_off += 1;
                }
                patch_i += 1;
            } else if (kt_opt) |kt| {
                if (pkt_type == HSA_PACKET_TYPE_KERNEL_DISPATCH and kt.len < kt.sigs.len and kt.len < kt.entries.len) {
                    const tsig = &kt.sigs[kt.len];
                    if (tsig.host_ptr) |hp| {
                        @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
                    }
                    hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCRELEASE_SHIFT);
                    hdr |= HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
                    ring_pkts[slot].completion_signal = tsig.handle_va;
                    kt.entries[kt.len] = .{ .symbol_ptr = ring_pkts[slot].kernel_object, .sig = tsig.* };
                    kt.len += 1;
                }
                @atomicStore(u16, &ring_pkts[slot].header, hdr, .release);
                out_off += 1;
            } else {
                @atomicStore(u16, &ring_pkts[slot].header, hdr, .release);
                out_off += 1;
            }
        }

        if (need_trailing_barrier) {
            const b_slot: usize = @intCast((base_idx + out_off) & (QUEUE_PACKETS - 1));
            writeRingBarrierSlot(barrier_ring, b_slot, signal.?.handle_va, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM);
            out_off += 1;
        }
        std.debug.assert(out_off == total_pkts);

        if (graph.has_link_gate) {
            self.devs[q.dev_idx].link_gate_ever_held.store(true, .release);
        }
        q.write_idx += @intCast(total_pkts);
        flushQueuePtr(q);
    }

    fn writeRingBarrierSlot(barrier_ring: [*]AqlBarrierPacket, slot: usize, completion_sig_va: u64, acq: u16, rel: u16) void {
        const bpkt = &barrier_ring[slot];
        bpkt.reserved0 = 0;
        bpkt.reserved1 = 0;
        bpkt.reserved2 = 0;
        for (0..5) |d_i| bpkt.dep_signal[d_i] = 0;
        bpkt.completion_signal = completion_sig_va;
        var b_hdr: u16 = HSA_PACKET_TYPE_BARRIER_AND;
        b_hdr |= @as(u16, 1) << HSA_PACKET_HEADER_BARRIER_SHIFT;
        b_hdr |= acq << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
        b_hdr |= rel << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
        @atomicStore(u16, &bpkt.header, b_hdr, .release);
    }

    fn submitKernelEx(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);
        if (k.module_idx >= self.modules.items.len) return error.InvalidGpu;
        if (self.modules.items[k.module_idx].dev_idx != q.dev_idx) return error.InvalidGpu;

        const dims: u16 = if (grid[2] > 1 or block[2] > 1)
            3
        else if (grid[1] > 1 or block[1] > 1)
            2
        else
            1;

        if (q.capture_graph) |g| {
            const chain_sel = g.selectChainStage(
                k,
                opts.aql_chain,
                kernarg_bytes.len,
                grid,
                block,
                lds_bytes,
            );
            const active_k = chain_sel.kernel;
            if (active_k.module_idx >= self.modules.items.len) return error.InvalidGpu;
            if (self.modules.items[active_k.module_idx].dev_idx != q.dev_idx) return error.InvalidGpu;
            const cap_alloc_sz = @max(@max(@as(usize, active_k.kernarg_size), kernarg_bytes.len), 256);
            const cap_aligned_sz = (cap_alloc_sz + 63) & ~@as(usize, 63);
            const ka_off = try g.allocKernarg(cap_aligned_sz);
            const ka_va = g.kernarg_buf.va + ka_off;
            const ka_ptr = g.kernarg_buf.host_ptr.? + ka_off;
            if (kernarg_bytes.len > 0) {
                @memcpy(ka_ptr[0..kernarg_bytes.len], kernarg_bytes);
            }
            if (cap_aligned_sz > kernarg_bytes.len) {
                @memset(ka_ptr[kernarg_bytes.len..cap_aligned_sz], 0);
            }
            const chain_plan = try g.recordChainDispatch(chain_sel, opts.barrier, @intCast(ka_off));
            if (chain_plan.use_chain) {
                @memcpy(
                    ka_ptr[chain_sel.ticket_rel_off..][0..@sizeOf(hal.AqlChainTicket)],
                    std.mem.asBytes(&chain_plan.ticket),
                );
            }
            if (active_k.hidden_offset) |hid| {
                const h: usize = hid;
                if (h + 66 <= cap_aligned_sz) {
                    std.mem.writeInt(u32, ka_ptr[h + 0 ..][0..4], grid[0], .little);
                    std.mem.writeInt(u32, ka_ptr[h + 4 ..][0..4], grid[1], .little);
                    std.mem.writeInt(u32, ka_ptr[h + 8 ..][0..4], grid[2], .little);
                    std.mem.writeInt(u16, ka_ptr[h + 12 ..][0..2], @intCast(block[0]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 14 ..][0..2], @intCast(block[1]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 16 ..][0..2], @intCast(block[2]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 64 ..][0..2], dims, .little);
                }
            }
            g.last_ka_off = @intCast(ka_off);
            var effective_opts = opts;
            effective_opts.barrier = chain_plan.emit_aql_barrier;
            var raw: hal.RawAqlPacket = undefined;
            const pkt: *AqlDispatchPacket = @ptrCast(@alignCast(&raw));
            pkt.setup = dims;
            pkt.workgroup_size_x = @intCast(block[0]);
            pkt.workgroup_size_y = @intCast(block[1]);
            pkt.workgroup_size_z = @intCast(block[2]);
            pkt.reserved0 = 0;
            pkt.grid_size_x = grid[0] * block[0];
            pkt.grid_size_y = grid[1] * block[1];
            pkt.grid_size_z = grid[2] * block[2];
            pkt.private_segment_size = active_k.private_segment_size;
            pkt.group_segment_size = active_k.group_segment_size + lds_bytes;
            pkt.kernel_object = active_k.symbol_ptr;
            pkt.kernarg_address = ka_va;
            pkt.reserved2 = 0;
            pkt.completion_signal = 0;
            const acq: hal.FenceScope = effective_opts.acquire orelse .agent;
            const rel: hal.FenceScope = effective_opts.release orelse .agent;
            pkt.header = buildDispatchHeader(effective_opts, acq, rel);
            g.packets.append(g.allocator, raw) catch return error.OutOfMemory;
            g.last_is_barrier_safe = effective_opts.barrier;
            return;
        }

        const alloc_sz = @max(@max(@as(usize, k.kernarg_size), kernarg_bytes.len), 256);
        const aligned_sz = (alloc_sz + 63) & ~@as(usize, 63);

        if (q.kernarg_pos + aligned_sz > KERNARG_RING_BYTES) {
            q.kernarg_pos = 0;
        }
        const ka_off = q.kernarg_pos;
        q.kernarg_pos += aligned_sz;
        const ka_va = q.kernarg_buf.va + ka_off;
        const ka_ptr = q.kernarg_buf.host_ptr.? + ka_off;

        if (kernarg_bytes.len > 0) {
            @memcpy(ka_ptr[0..kernarg_bytes.len], kernarg_bytes);
        }
        if (aligned_sz > kernarg_bytes.len) {
            @memset(ka_ptr[kernarg_bytes.len..aligned_sz], 0);
        }

        if (k.hidden_offset) |hid| {
            const h: usize = hid;
            if (h + 66 <= aligned_sz) {
                std.mem.writeInt(u32, ka_ptr[h + 0 ..][0..4], grid[0], .little);
                std.mem.writeInt(u32, ka_ptr[h + 4 ..][0..4], grid[1], .little);
                std.mem.writeInt(u32, ka_ptr[h + 8 ..][0..4], grid[2], .little);
                std.mem.writeInt(u16, ka_ptr[h + 12 ..][0..2], @intCast(block[0]), .little);
                std.mem.writeInt(u16, ka_ptr[h + 14 ..][0..2], @intCast(block[1]), .little);
                std.mem.writeInt(u16, ka_ptr[h + 16 ..][0..2], @intCast(block[2]), .little);
                std.mem.writeInt(u16, ka_ptr[h + 64 ..][0..2], dims, .little);
            }
        }

        try waitRingSpace(q);

        const idx = q.write_idx;
        q.write_idx += 1;
        const slot: usize = @intCast(idx & (QUEUE_PACKETS - 1));
        const ring_pkts: [*]AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
        const pkt = &ring_pkts[slot];

        pkt.setup = dims;
        pkt.workgroup_size_x = @intCast(block[0]);
        pkt.workgroup_size_y = @intCast(block[1]);
        pkt.workgroup_size_z = @intCast(block[2]);
        pkt.reserved0 = 0;
        pkt.grid_size_x = grid[0] * block[0];
        pkt.grid_size_y = grid[1] * block[1];
        pkt.grid_size_z = grid[2] * block[2];
        pkt.private_segment_size = k.private_segment_size;
        pkt.group_segment_size = k.group_segment_size + lds_bytes;
        pkt.kernel_object = k.symbol_ptr;
        pkt.kernarg_address = ka_va;
        pkt.reserved2 = 0;

        if (signal) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
            pkt.completion_signal = sig.handle_va;
            if (q.kernel_trace) |kt| {
                if (kt.len < kt.entries.len) {
                    kt.entries[kt.len] = .{ .symbol_ptr = k.symbol_ptr, .sig = sig.* };
                    kt.len += 1;
                }
            }
        } else if (q.kernel_trace) |kt| {
            if (kt.len < kt.sigs.len and kt.len < kt.entries.len) {
                const tsig = &kt.sigs[kt.len];
                if (tsig.host_ptr) |hp| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
                }
                pkt.completion_signal = tsig.handle_va;
                kt.entries[kt.len] = .{ .symbol_ptr = k.symbol_ptr, .sig = tsig.* };
                kt.len += 1;
            } else {
                pkt.completion_signal = 0;
            }
        } else {
            pkt.completion_signal = 0;
        }

        const hgen = self.host_write_gen.load(.acquire);
        const acq: hal.FenceScope = opts.acquire orelse if (q.seen_host_gen != hgen) .system else .agent;
        if (acq == .system) q.seen_host_gen = hgen;
        const rel: hal.FenceScope = opts.release orelse if (signal != null) .system else .agent;
        const header = buildDispatchHeader(opts, acq, rel);
        @atomicStore(u16, &pkt.header, header, .release);

        if (opts.flush_doorbell or (signal != null and !opts.suppress_doorbell) or (q.write_idx - q.last_flushed_idx) >= 16) {
            flushQueuePtr(q);
        }
    }

    fn writeBarrierPacket(
        self: *KfdAql,
        q: *QueueCtx,
        deps: []const hal.Signal,
        completion_sig_va: u64,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const acq: hal.FenceScope = opts.acquire orelse .system;
        const rel: hal.FenceScope = opts.release orelse if (completion_sig_va != 0) .system else .none;
        try waitRingSpace(q);

        const idx = q.write_idx;
        q.write_idx += 1;
        const slot: usize = @intCast(idx & (QUEUE_PACKETS - 1));
        const ring_pkts: [*]AqlBarrierPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
        const pkt = &ring_pkts[slot];
        pkt.reserved0 = 0;
        pkt.reserved1 = 0;
        pkt.reserved2 = 0;
        for (0..5) |i| {
            pkt.dep_signal[i] = if (i < deps.len) deps[i].handle_va else 0;
        }
        pkt.completion_signal = completion_sig_va;
        const header = buildBarrierHeader(opts, acq, rel);
        @atomicStore(u16, &pkt.header, header, .release);

        if (acq == .system) {
            q.seen_host_gen = self.host_write_gen.load(.acquire);
        }
        if (opts.flush_doorbell or (completion_sig_va != 0 and !opts.suppress_doorbell) or (q.write_idx - q.last_flushed_idx) >= 16) {
            flushQueuePtr(q);
        }
    }

    fn submitBarrierEx(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        deps: []const hal.Signal,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);

        const acq: hal.FenceScope = opts.acquire orelse .system;
        if (q.capture_graph) |g| {
            const preserve_sig = opts.preserve_signal_on_capture and signal != null;
            const rel: hal.FenceScope = opts.release orelse (if (preserve_sig) .system else .none);
            var effective_opts = opts;
            effective_opts.barrier = g.onUnchainedDispatch(opts.barrier);
            var raw: hal.RawAqlPacket = undefined;
            const pkt: *AqlBarrierPacket = @ptrCast(@alignCast(&raw));
            pkt.reserved0 = 0;
            pkt.reserved1 = 0;
            pkt.reserved2 = 0;
            for (0..5) |i| {
                pkt.dep_signal[i] = if (i < deps.len) deps[i].handle_va else 0;
            }
            pkt.completion_signal = if (preserve_sig) signal.?.handle_va else 0;
            pkt.header = buildBarrierHeader(effective_opts, acq, rel);
            g.packets.append(g.allocator, raw) catch return error.OutOfMemory;
            if (preserve_sig) {
                try g.recordInternalSignal(signal.?.*);
                g.last_is_barrier_safe = false;
            } else {
                g.last_is_barrier_safe = effective_opts.barrier;
            }
            return;
        }

        const sig_va: u64 = if (signal) |sig| blk: {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
            break :blk sig.handle_va;
        } else 0;
        try self.writeBarrierPacket(q, deps, sig_va, opts);
    }

    fn submitBarrier(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        deps: []const hal.Signal,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return submitBarrierEx(ctx, q_handle, deps, signal, .{
            .barrier = true,
            .acquire = .system,
            .release = if (signal != null) .system else .none,
            .flush_doorbell = true,
        });
    }

    fn waitSignal(ctx: *anyopaque, q_handle: hal.QueueHandle, sig: *hal.Signal, timeout_ns: u64) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx < self.queues.items.len) {
            if (self.queues.items[q_handle.idx]) |*q| {
                flushQueuePtr(q);
            }
        }
        const val_ptr: *const i64 = @ptrCast(@volatileCast(sig.host_ptr orelse return error.InvalidGpu));
        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);
        const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
        var last_poke_ns: i128 = t0_ns;
        var elapsed_ns: i128 = 0;
        var spin_i: u32 = 0;

        while (true) {
            if (@atomicLoad(i64, val_ptr, .acquire) == 0) return;
            if (elapsed_ns >= 64_000 or (spin_i & 255) == 0) {
                var ts1: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts1);
                const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                elapsed_ns = t1_ns - t0_ns;
                if (elapsed_ns >= @as(i128, timeout_ns)) {
                    if (q_handle.idx < self.queues.items.len) {
                        if (self.queues.items[q_handle.idx]) |q| {
                            const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
                            const wp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
                            const hdp_ok = self.devs[q.dev_idx].hdp_buf != null;
                            const rptr_val = rp.*;
                            const slot: usize = @intCast(rptr_val & (QUEUE_PACKETS - 1));
                            const ring_pkts: [*]const AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
                            const pkt = ring_pkts[slot];
                            const findName = struct {
                                fn lookup(mods: []const LoadedModule, kobj: u64) []const u8 {
                                    for (mods) |m| {
                                        if (kobj < m.vram_buf.va) continue;
                                        const off = kobj - m.vram_buf.va;
                                        for (m.parsed.kernels) |k| {
                                            if (k.symbol_off == off) return k.name;
                                        }
                                    }
                                    return "?";
                                }
                            }.lookup;
                            std.debug.print(
                                "KFD waitSignal timeout: wptr={d} rptr={d} sig={d} hdp={} lds_hi=0x{x} scr_hi=0x{x} pkt(hdr=0x{x} wg=({d},{d},{d}) grid=({d},{d},{d}) kobj=0x{x} sym={s} ka=0x{x})\n",
                                .{
                                    wp.*,
                                    rptr_val,
                                    @atomicLoad(i64, val_ptr, .monotonic),
                                    hdp_ok,
                                    self.devs[q.dev_idx].ap.lds_base >> 32,
                                    self.devs[q.dev_idx].ap.scratch_base >> 32,
                                    pkt.header,
                                    pkt.workgroup_size_x,
                                    pkt.workgroup_size_y,
                                    pkt.workgroup_size_z,
                                    pkt.grid_size_x,
                                    pkt.grid_size_y,
                                    pkt.grid_size_z,
                                    pkt.kernel_object,
                                    findName(self.modules.items, pkt.kernel_object),
                                    pkt.kernarg_address,
                                },
                            );
                            const lo_i: u64 = if (rptr_val >= 4) rptr_val - 4 else 0;
                            var ri: u64 = lo_i;
                            while (ri < rptr_val + 4 and ri < wp.*) : (ri += 1) {
                                const pp = ring_pkts[@intCast(ri & (QUEUE_PACKETS - 1))];
                                std.debug.print("  ring[{d}]: hdr=0x{x} wg=({d},{d},{d}) grid=({d},{d},{d}) lds={d} sym={s} ka=0x{x}\n", .{
                                    ri,
                                    pp.header,
                                    pp.workgroup_size_x,
                                    pp.workgroup_size_y,
                                    pp.workgroup_size_z,
                                    pp.grid_size_x,
                                    pp.grid_size_y,
                                    pp.grid_size_z,
                                    pp.group_segment_size,
                                    findName(self.modules.items, pp.kernel_object),
                                    pp.kernarg_address,
                                });
                            }
                        }
                    }
                    if (q_handle.idx == std.math.maxInt(usize) and q_handle.dev_idx < self.num_devs) {
                        self.stopDevSdmaLane(q_handle.dev_idx, .bulk);
                    }
                    return error.Timeout;
                }
                // Idempotent re-ring handles async MEC MAP_QUEUES / Navi21 GFXOFF exit race cleanly.
                if (t1_ns - last_poke_ns >= 1_000_000) {
                    if (q_handle.idx < self.queues.items.len) {
                        if (self.queues.items[q_handle.idx]) |q| {
                            const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
                            if (q.write_idx > 0 and rp.* < q.write_idx) {
                                asm volatile ("mfence" ::: .{ .memory = true });
                                q.doorbell_ptr.* = q.write_idx - 1;
                            }
                        }
                    }
                    last_poke_ns = t1_ns;
                }
            }
            if (elapsed_ns < 64_000) {
                spin_i +%= 1;
                std.atomic.spinLoopHint();
            } else if (elapsed_ns < 500_000) {
                std.Thread.yield() catch {};
            } else {
                const req = linux.timespec{ .sec = 0, .nsec = 50_000 };
                _ = linux.nanosleep(&req, null);
            }
        }
    }

    fn ensureTransferStageReady(self: *KfdAql, dev: u32) hal.Error!void {
        self.mu.lock();
        defer self.mu.unlock();
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = &self.devs[dev];
        if (d.blit_stage == null) {
            d.blit_stage = try self.allocMemInternal(dev, BLIT_STAGE_BYTES, .host_pinned);
        }
        if (d.blit_sigs[0] == null) {
            d.blit_sigs[0] = try self.allocSignalInternal(dev);
        }
        if (d.blit_sigs[1] == null) {
            d.blit_sigs[1] = try self.allocSignalInternal(dev);
        }
    }

    fn loadBlitFallbackLocked(self: *KfdAql, dev: u32) ?BlitFallbackBytes {
        const dir = self.hsaco_dir orelse return null;
        var arch_buf: [16]u8 = undefined;
        const arch = hal.formatGfxArch(self.devs[dev].topo.gfx_target, &arch_buf);
        if (std.mem.eql(u8, dir, hal.hsaco_bundle.EMBEDDED_SENTINEL)) {
            const bytes = hal.hsaco_bundle.lookupEmbedded(arch, "blit_copy.hsaco") catch return null;
            return .{ .bytes = bytes, .owned = false };
        }
        var arch_path_buf: [512]u8 = undefined;
        var flat_path_buf: [512]u8 = undefined;
        const paths = formatBlitFallbackPaths(dir, arch, &arch_path_buf, &flat_path_buf) orelse return null;
        const max_blit_bytes: usize = 16 * 1024 * 1024;
        if (readHsacoFileLinux(self.allocator, paths.arch.ptr, max_blit_bytes)) |bytes| {
            return .{ .bytes = bytes, .owned = true };
        }
        if (readHsacoFileLinux(self.allocator, paths.flat.ptr, max_blit_bytes)) |bytes| {
            return .{ .bytes = bytes, .owned = true };
        }
        return null;
    }

    fn ensureBlitReady(self: *KfdAql, dev: u32) hal.Error!void {
        try self.ensureTransferStageReady(dev);
        self.mu.lock();
        defer self.mu.unlock();
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (self.devs[dev].blit_kernel != null and self.devs[dev].blit_batch_kernel != null) return;
        const embedded_bytes = if (self.devs[dev].topo.gfx_target >= 110000)
            BLIT_COPY_RDNA3_HSACO
        else if (self.devs[dev].topo.gfx_target >= 100300)
            BLIT_COPY_RDNA2_HSACO
        else
            BLIT_COPY_RDNA1_HSACO;
        const blit_src: BlitFallbackBytes = if (embedded_bytes.len > 0)
            .{ .bytes = embedded_bytes, .owned = false }
        else
            self.loadBlitFallbackLocked(dev) orelse return error.Unsupported;
        defer if (blit_src.owned) self.allocator.free(@constCast(blit_src.bytes));

        const q = try self.createQueueInternalEx(dev, .normal, false, null, false);
        errdefer self.destroyQueueInternal(q.idx);
        const mod = try self.loadModuleInternal(dev, blit_src.bytes, true);
        const kernel = try self.getKernelInternal(mod, "hix2_blit_copy");
        const batch_kernel = try self.getKernelInternal(mod, "hix2_blit_batch");

        self.devs[dev].blit_kernel = kernel;
        self.devs[dev].blit_batch_kernel = batch_kernel;
        self.devs[dev].blit_queue = q;
    }

    fn launchBlit(self: *KfdAql, dev: u32, dst_va: u64, src_va: u64, nbytes: usize, sig_ptr: *hal.Signal) hal.Error!void {
        if (nbytes == 0) return;
        const d = &self.devs[dev];
        if (d.blit_poisoned) return error.Timeout;
        const q = d.blit_queue orelse return error.InvalidGpu;
        const k = d.blit_kernel orelse return error.KernelNotFound;
        const args = BlitCopyArgs{
            .dst_va = dst_va,
            .src_va = src_va,
            .nbytes = @intCast(nbytes),
        };
        const n_work: usize = if (((dst_va | src_va) & 15) == 0) (nbytes + 15) / 16 else nbytes;
        const blocks: u32 = @intCast(@min(@max((n_work + 255) / 256, 1), 1024));
        try submitKernelEx(self, q, k, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig_ptr, .{ .acquire = .system, .release = .system, .flush_doorbell = true });
    }

    fn waitBlit(self: *KfdAql, dev: u32, sig_ptr: *hal.Signal) hal.Error!void {
        const d = &self.devs[dev];
        const q = d.blit_queue orelse return error.InvalidGpu;
        waitSignal(self, q, sig_ptr, 30_000_000_000) catch |err| {
            d.blit_poisoned = true;
            self.destroyQueueInternal(q.idx);
            d.blit_queue = null;
            return err;
        };
    }

    fn launchStageTransfer(self: *KfdAql, dev: u32, dst_va: u64, src_va: u64, nbytes: usize, sig_ptr: *hal.Signal, use_sdma: *bool) hal.Error!void {
        if (use_sdma.*) {
            const seg = [_]hal.SdmaCopySeg{.{
                .dst_va = dst_va,
                .src_va = src_va,
                .nbytes = @intCast(nbytes),
            }};
            if (submitSdmaCopyList(self, dev, &seg, &.{}, sig_ptr, .{ .lane = .bulk, .yield_on_gate = true })) {
                return;
            } else |err| {
                if (err != error.Unsupported) {
                    self.devs[dev].blit_poisoned = true;
                    return err;
                }
                use_sdma.* = false;
                try self.ensureBlitReady(dev);
            }
        }
        return self.launchBlit(dev, dst_va, src_va, nbytes, sig_ptr);
    }

    fn waitStageTransfer(self: *KfdAql, dev: u32, sig_ptr: *hal.Signal, use_sdma: bool) hal.Error!void {
        if (!use_sdma) return self.waitBlit(dev, sig_ptr);
        const dummy_q = hal.QueueHandle{ .dev_idx = dev, .idx = std.math.maxInt(usize) };
        waitSignal(self, dummy_q, sig_ptr, 5_000_000_000) catch |err| {
            self.devs[dev].blit_poisoned = true;
            self.stopDevSdmaLane(dev, .bulk);
            return err;
        };
    }

    fn stopDevSdmaLane(self: *KfdAql, dev: u32, lane: hal.SdmaLane) void {
        if (dev >= self.num_devs) return;
        const slot = &self.devs[dev].sdma_lanes[@backingInt(lane)];
        if (slot.q) |*sq| {
            sq.mu.lock();
            defer sq.mu.unlock();
            _ = self.poisonAndStopSdmaQueue(slot, sq);
        } else {
            slot.ok.store(false, .release);
        }
    }

    fn blitTransfer(self: *KfdAql, buf: hal.GpuBuf, offset: usize, src: ?[]const u8, dst: ?[]u8) hal.Error!void {
        if (buf.dev_idx >= self.num_devs) return error.InvalidGpu;
        const d = &self.devs[buf.dev_idx];
        const len = if (src) |s| s.len else dst.?.len;
        if (len == 0) return;
        if (d.blit_poisoned) return error.Timeout;
        var use_sdma = shouldUseSdmaForStageTransfer(self.sdma_enabled, d.topo.gfx_target, src != null, len) and (self.ensureSdmaQueue(buf.dev_idx, .bulk) != null);
        if (use_sdma) {
            try self.ensureTransferStageReady(buf.dev_idx);
        } else {
            try self.ensureBlitReady(buf.dev_idx);
        }
        const stage = d.blit_stage orelse return error.OutOfMemory;
        const stage_ptr = stage.host_ptr orelse return error.Unsupported;
        const sig0_ptr = &(d.blit_sigs[0] orelse return error.InvalidGpu);

        // Single-chunk fast path (<= 16 MiB)
        if (len <= BLIT_HALF_BYTES) {
            if (src) |s| {
                @memcpy(stage_ptr[0..len], s);
                asm volatile ("mfence" ::: .{ .memory = true });
                try self.launchStageTransfer(buf.dev_idx, buf.va + offset, stage.va, len, sig0_ptr, &use_sdma);
                try self.waitStageTransfer(buf.dev_idx, sig0_ptr, use_sdma);
            } else {
                try self.launchStageTransfer(buf.dev_idx, stage.va, buf.va + offset, len, sig0_ptr, &use_sdma);
                try self.waitStageTransfer(buf.dev_idx, sig0_ptr, use_sdma);
                asm volatile ("lfence" ::: .{ .memory = true });
                @memcpy(dst.?, stage_ptr[0..len]);
            }
            return;
        }

        // Double-buffered pipeline (> 16 MiB): overlap host @memcpy with DMA/blit across 2x 16 MiB halves.
        const sig1_ptr = &(d.blit_sigs[1] orelse return error.InvalidGpu);
        const sigs = [2]*hal.Signal{ sig0_ptr, sig1_ptr };
        var in_flight: [2]bool = .{ false, false };
        errdefer for (0..2) |h| {
            if (in_flight[h]) self.waitStageTransfer(buf.dev_idx, sigs[h], use_sdma) catch {};
        };

        if (src) |s| {
            var pos: usize = 0;
            var half: usize = 0;
            while (pos < len) {
                if (in_flight[half]) {
                    try self.waitStageTransfer(buf.dev_idx, sigs[half], use_sdma);
                    in_flight[half] = false;
                }
                const chunk = @min(len - pos, BLIT_HALF_BYTES);
                const half_off = half * BLIT_HALF_BYTES;
                @memcpy(stage_ptr[half_off .. half_off + chunk], s[pos .. pos + chunk]);
                asm volatile ("mfence" ::: .{ .memory = true });
                try self.launchStageTransfer(buf.dev_idx, buf.va + offset + pos, stage.va + half_off, chunk, sigs[half], &use_sdma);
                in_flight[half] = true;
                pos += chunk;
                half ^= 1;
            }
            for (0..2) |h| {
                if (in_flight[h]) {
                    try self.waitStageTransfer(buf.dev_idx, sigs[h], use_sdma);
                    in_flight[h] = false;
                }
            }
        } else {
            const out_dst = dst.?;
            const first_chunk = @min(len, BLIT_HALF_BYTES);
            try self.launchStageTransfer(buf.dev_idx, stage.va, buf.va + offset, first_chunk, sigs[0], &use_sdma);
            var pending_pos: [2]usize = .{ 0, 0 };
            var pending_len: [2]usize = .{ first_chunk, 0 };
            in_flight[0] = true;
            var pos: usize = first_chunk;
            var cur_half: usize = 0;
            while (pos < len) {
                const next_half = cur_half ^ 1;
                const next_chunk = @min(len - pos, BLIT_HALF_BYTES);
                const next_off = next_half * BLIT_HALF_BYTES;
                try self.launchStageTransfer(buf.dev_idx, stage.va + next_off, buf.va + offset + pos, next_chunk, sigs[next_half], &use_sdma);
                pending_pos[next_half] = pos;
                pending_len[next_half] = next_chunk;
                in_flight[next_half] = true;
                pos += next_chunk;

                try self.waitStageTransfer(buf.dev_idx, sigs[cur_half], use_sdma);
                in_flight[cur_half] = false;
                asm volatile ("lfence" ::: .{ .memory = true });
                const cur_off = cur_half * BLIT_HALF_BYTES;
                @memcpy(
                    out_dst[pending_pos[cur_half] .. pending_pos[cur_half] + pending_len[cur_half]],
                    stage_ptr[cur_off .. cur_off + pending_len[cur_half]],
                );
                cur_half = next_half;
            }
            if (in_flight[cur_half]) {
                try self.waitStageTransfer(buf.dev_idx, sigs[cur_half], use_sdma);
                in_flight[cur_half] = false;
                asm volatile ("lfence" ::: .{ .memory = true });
                const cur_off = cur_half * BLIT_HALF_BYTES;
                @memcpy(
                    out_dst[pending_pos[cur_half] .. pending_pos[cur_half] + pending_len[cur_half]],
                    stage_ptr[cur_off .. cur_off + pending_len[cur_half]],
                );
            }
        }
    }

    fn copyH2DInternal(self: *KfdAql, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        if (offset + src.len > buf.size) return error.OutOfMemory;
        if (src.len == 0) return;
        _ = self.host_write_gen.fetchAdd(1, .release);
        if (buf.kind != .host_gpu_cached) {
            if (buf.host_ptr) |hp| {
                @memcpy(hp[offset .. offset + src.len], src);
                asm volatile ("sfence" ::: .{ .memory = true });
                const p: *const volatile u8 = @ptrCast(hp + offset);
                _ = p.*;
                return;
            }
        }
        return self.blitTransfer(buf, offset, src, null);
    }

    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        return fromCtx(ctx).copyH2DInternal(buf, offset, src);
    }

    fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        const self = fromCtx(ctx);
        if (offset + dst.len > buf.size) return error.OutOfMemory;
        if (dst.len == 0) return;
        if (shouldUseBlitForD2H(buf.kind, buf.host_ptr != null, dst.len)) {
            return self.blitTransfer(buf, offset, null, dst) catch |err| {
                if (buf.host_ptr) |hp| {
                    if (err == error.Unsupported or err == error.KernelNotFound) {
                        asm volatile ("lfence" ::: .{ .memory = true });
                        @memcpy(dst, hp[offset .. offset + dst.len]);
                        return;
                    }
                }
                return err;
            };
        }
        if (buf.host_ptr) |hp| {
            asm volatile ("lfence" ::: .{ .memory = true });
            @memcpy(dst, hp[offset .. offset + dst.len]);
            return;
        }
        return self.blitTransfer(buf, offset, null, dst);
    }

    fn pollSignal(_: *anyopaque, sig: *const hal.Signal) bool {
        const val_ptr: *const i64 = @ptrCast(@volatileCast(sig.host_ptr orelse return true));
        return @atomicLoad(i64, val_ptr, .acquire) == 0;
    }

    fn submitCopyAsync(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.dev_idx >= self.num_devs) return error.InvalidGpu;
        if (nbytes == 0) {
            if (signal != null) try submitBarrier(ctx, q_handle, &.{}, signal);
            return;
        }
        try self.ensureBlitReady(q_handle.dev_idx);
        const k = self.devs[q_handle.dev_idx].blit_kernel orelse return error.KernelNotFound;
        const args = BlitCopyArgs{
            .dst_va = dst_va,
            .src_va = src_va,
            .nbytes = @intCast(nbytes),
        };
        const n_work: usize = if (((dst_va | src_va) & 15) == 0) (nbytes + 15) / 16 else nbytes;
        const blocks: u32 = @intCast(@min(@max((n_work + 255) / 256, 1), 1024));
        try submitKernelEx(ctx, q_handle, k, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), signal, .{
            .acquire = .system,
            .release = .system,
            .flush_doorbell = (signal != null),
        });
    }

    fn submitCopyBatchAsync(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.dev_idx >= self.num_devs) return error.InvalidGpu;
        if (max_descs == 0 or descs_va == 0) {
            if (signal != null) try submitBarrier(ctx, q_handle, &.{}, signal);
            return;
        }
        try self.ensureBlitReady(q_handle.dev_idx);
        const k = self.devs[q_handle.dev_idx].blit_batch_kernel orelse return error.KernelNotFound;
        const args = BlitBatchArgs{
            .descs_va = descs_va,
            .count_va = count_va,
            .max_descs = max_descs,
            .pad = 0,
        };
        const blocks_x: u32 = @min(max_descs, 256);
        const blocks_y: u32 = if (blocks_x < 64) @min(@as(u32, 64) / blocks_x, 16) else 1;
        try submitKernelEx(ctx, q_handle, k, .{ blocks_x, blocks_y, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), signal, .{
            .acquire = .system,
            .release = .system,
            .flush_doorbell = (signal != null),
        });
    }

    fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.allocSignalInternal(dev);
    }

    fn allocSignalInternal(self: *KfdAql, dev: u32) hal.Error!hal.Signal {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = &self.devs[dev];
        const idx: usize = if (d.sig_free_len > 0) blk: {
            d.sig_free_len -= 1;
            break :blk d.sig_free_stack[d.sig_free_len];
        } else blk: {
            if (d.sig_next >= SIG_POOL_CAP) return error.OutOfMemory;
            const i = d.sig_next;
            d.sig_next += 1;
            break :blk i;
        };
        const off = idx * 64;
        const sig: *AmdSignal = @ptrCast(@alignCast(d.sig_pool_buf.host_ptr.? + off));
        sig.* = .{
            .kind = 1, // AMD_SIGNAL_KIND_USER
            .value = 1,
            .event_mailbox_ptr = 0,
            .event_id = 0,
            .reserved1 = 0,
            .start_ts = 0,
            .end_ts = 0,
            .queue_ptr = 0,
            .reserved3 = .{ 0, 0 },
        };
        return .{
            .handle_va = d.sig_pool_buf.va + off,
            .host_ptr = @ptrCast(&sig.value),
        };
    }

    fn freeSignal(ctx: *anyopaque, dev: u32, sig: hal.Signal) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.freeSignalInternal(dev, sig);
    }

    fn freeSignalInternal(self: *KfdAql, dev: u32, sig: hal.Signal) void {
        if (dev >= self.num_devs) return;
        const d = &self.devs[dev];
        if (sig.handle_va < d.sig_pool_buf.va) return;
        const off = sig.handle_va - d.sig_pool_buf.va;
        if (off >= SIG_POOL_CAP * 64 or (off & 63) != 0) return;
        if (d.sig_free_len < SIG_POOL_CAP) {
            d.sig_free_stack[d.sig_free_len] = @intCast(off / 64);
            d.sig_free_len += 1;
        }
    }

    fn setQueueProfiling(ctx: *anyopaque, q_handle: hal.QueueHandle, enable: bool) void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return;
        const q = &(self.queues.items[q_handle.idx] orelse return);
        const props_ptr: *volatile u32 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0xb4));
        const bit: u32 = 1 << 3; // AMD_QUEUE_PROPERTIES_ENABLE_PROFILING
        props_ptr.* = if (enable) (props_ptr.* | bit) else (props_ptr.* & ~bit);
        asm volatile ("mfence" ::: .{ .memory = true });
    }

    fn setQueueKernelTrace(ctx: *anyopaque, q_handle: hal.QueueHandle, trace: ?*hal.KernelTraceBuf) void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return;
        const q = &(self.queues.items[q_handle.idx] orelse return);
        q.kernel_trace = trace;
    }

    fn resolveKernelName(ctx: *anyopaque, dev: u32, symbol_ptr: u64) []const u8 {
        const self = fromCtx(ctx);
        for (self.modules.items) |m| {
            if (m.dev_idx != dev) continue;
            if (symbol_ptr < m.vram_buf.va or symbol_ptr >= m.vram_buf.va + m.vram_buf.size) continue;
            const off = symbol_ptr - m.vram_buf.va;
            for (m.parsed.kernels) |k| {
                if (k.symbol_off == off) return k.name;
            }
        }
        return "";
    }

    fn getClockCounters(ctx: *anyopaque, dev: u32) hal.Error!hal.ClockCounters {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or self.kfd_fd < 0) return error.InvalidGpu;
        var args = KfdClockCountersArgs{ .gpu_id = self.devs[dev].topo.gpu_id };
        try kfdIoctl(self.kfd_fd, IOC_GET_CLOCK_COUNTERS, &args);
        return .{
            .gpu_clock = args.gpu_clock_counter,
            .cpu_clock = args.cpu_clock_counter,
            .system_clock = args.system_clock_counter,
            .system_freq = args.system_clock_freq,
        };
    }

    fn readSignalTs(_: *anyopaque, sig: *const hal.Signal) hal.SignalTimestamps {
        const val_ptr = sig.host_ptr orelse return .{};
        const base_addr = @intFromPtr(val_ptr) - @offsetOf(AmdSignal, "value");
        const full: *const volatile AmdSignal = @ptrFromInt(base_addr);
        asm volatile ("lfence" ::: .{ .memory = true });
        return .{
            .start_ts = full.start_ts,
            .end_ts = full.end_ts,
        };
    }

    fn openSmiEvents(ctx: *anyopaque, dev: u32, mask: u64) hal.Error!i32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or self.kfd_fd < 0) return error.InvalidGpu;
        var args = KfdSmiEventsArgs{ .gpuid = self.devs[dev].topo.gpu_id };
        try kfdIoctl(self.kfd_fd, IOC_SMI_EVENTS, &args);
        const fd: linux.fd_t = @intCast(args.anon_fd);
        errdefer _ = linux.close(fd);
        var m = mask;
        const w_rc = linux.write(fd, std.mem.asBytes(&m).ptr, @sizeOf(u64));
        if (linux.errno(w_rc) != .SUCCESS) return error.IoctlFailed;
        const get_rc = linux.fcntl(fd, linux.F.GETFL, 0);
        if (linux.errno(get_rc) == .SUCCESS) {
            const nb: u32 = @bitCast(linux.O{ .NONBLOCK = true });
            _ = linux.fcntl(fd, linux.F.SETFL, get_rc | @as(usize, nb));
        }
        return fd;
    }

    fn kfdNowNs(_: ?*anyopaque) i128 {
        var ts: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    }

    fn kfdNap(_: ?*anyopaque) void {
        const req = linux.timespec{ .sec = 0, .nsec = 20_000 };
        _ = linux.nanosleep(&req, null);
    }

    fn kfdWaitHooks() sdma.WaitHooks {
        return .{
            .nowNs = kfdNowNs,
            .nap = kfdNap,
        };
    }

    fn ensureLinkGateSignalInternal(self: *KfdAql, dev: u32) hal.Error!hal.Signal {
        const d = &self.devs[dev];
        if (d.link_gate_sig) |gs| return gs;
        const gs = try self.allocSignalInternal(dev);
        @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(gs.host_ptr.?))), sdma.GATE_START_VALUE, .release);
        d.link_gate_sig = gs;
        return gs;
    }

    fn poisonAndStopSdmaQueue(self: *KfdAql, slot: *SdmaLaneSlot, sq: *SdmaQueueCtx) bool {
        sq.poisoned = true;
        slot.ok.store(false, .release);
        if (sq.queue_destroyed) return true;
        var dq = KfdDestroyQueueArgs{ .queue_id = sq.queue_id };
        const e = linux.errno(linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq)));
        if (e == .SUCCESS or e == .INVAL or e == .NOENT) {
            sq.queue_destroyed = true;
            return true;
        }
        return false;
    }

    fn destroySdmaSlot(self: *KfdAql, dev: u32, slot: *SdmaLaneSlot) void {
        if (slot.q) |*sq| {
            // Wait briefly for in-flight SDMA lists to drain before unmapping queue buffers.
            if (!sq.poisoned) {
                const t0 = kfdNowNs(null);
                while (sq.ring.readBytes() < sq.ring.w_bytes) {
                    if (kfdNowNs(null) - t0 >= 500_000_000) break;
                    kfdNap(null);
                }
            }
            if (!sq.queue_destroyed) {
                var dq = KfdDestroyQueueArgs{ .queue_id = sq.queue_id };
                _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
                sq.queue_destroyed = true;
            }
            _ = linux.munmap(sq.doorbell_page, sdma.DOORBELL_PAGE_BYTES);
            self.freeSignalInternal(dev, sq.fin_sig);
            self.freeMemInternal(sq.ptrs_buf);
            self.freeMemInternal(sq.ring_buf);
            slot.q = null;
        }
        slot.ok.store(false, .release);
        slot.tried.store(false, .release);
    }

    /// Lock-free lookup of an already-initialized SDMA lane. Never acquires `self.mu`
    /// and never opens a queue synchronously: when `prefetch` is unopened or
    /// unavailable, checks an already-open healthy `bulk` fallback before returning
    /// `error.WouldBlock`. Returns `null` if SDMA is disabled or initialization
    /// previously failed/poisoned.
    fn getOpenSdmaSlotNonBlocking(self: *KfdAql, dev: u32, lane: hal.SdmaLane) error{WouldBlock}!?*SdmaLaneSlot {
        if (!self.sdma_enabled or dev >= self.num_devs or self.kfd_fd < 0) return null;
        const lane_idx: usize = @backingInt(lane);
        const slot = &self.devs[dev].sdma_lanes[lane_idx];
        const untried = !slot.tried.load(.acquire);
        if (!untried and slot.ok.load(.acquire)) {
            if (slot.q) |*sq| {
                if (!sq.poisoned) return slot;
            }
        }
        if (lane == .prefetch) {
            if (try self.getOpenSdmaSlotNonBlocking(dev, .bulk)) |bulk_slot| {
                return bulk_slot;
            }
        }
        if (untried) return error.WouldBlock;
        return null;
    }

    fn ensureSdmaSlot(self: *KfdAql, dev: u32, lane: hal.SdmaLane) ?*SdmaLaneSlot {
        if (!self.sdma_enabled or dev >= self.num_devs or self.kfd_fd < 0) return null;
        const lane_idx: usize = @backingInt(lane);
        const d = &self.devs[dev];
        const slot = &d.sdma_lanes[lane_idx];
        if (!slot.tried.load(.acquire)) {
            self.mu.lock();
            defer self.mu.unlock();
            if (!slot.tried.load(.acquire)) {
                self.openSdmaSlotInternal(dev, lane, slot);
            }
        }
        if (slot.ok.load(.acquire)) {
            if (slot.q) |*sq| {
                if (!sq.poisoned) return slot;
            }
        }
        // If dedicated engine 1 failed (e.g. queue limit), fall back to engine 0 bulk lane if healthy.
        if (lane == .prefetch) {
            return self.ensureSdmaSlot(dev, .bulk);
        }
        return null;
    }

    fn ensureSdmaQueue(self: *KfdAql, dev: u32, lane: hal.SdmaLane) ?*SdmaQueueCtx {
        const slot = self.ensureSdmaSlot(dev, lane) orelse return null;
        return if (slot.q) |*sq| sq else null;
    }

    fn openSdmaSlotFallible(self: *KfdAql, dev: u32, lane: hal.SdmaLane, slot: *SdmaLaneSlot) hal.Error!void {
        const d = &self.devs[dev];

        const ring_buf = try self.allocMemInternal(dev, sdma.RING_BYTES, .host_pinned);
        errdefer self.freeMemInternal(ring_buf);
        const ptrs_buf = try self.allocMemInternal(dev, 4096, .host_pinned);
        errdefer self.freeMemInternal(ptrs_buf);
        const fin_sig = try self.allocSignalInternal(dev);
        errdefer self.freeSignalInternal(dev, fin_sig);
        @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(fin_sig.host_ptr.?))), 0, .release);

        _ = try self.ensureLinkGateSignalInternal(dev);

        const rptr_va = ptrs_buf.va;
        const wptr_va = ptrs_buf.va + 64;
        const res = try createSdmaQueueWithIoctl(
            self.kfd_fd,
            kfdIoctlErrno,
            self.kfd_major,
            self.kfd_minor,
            d.topo.gpu_id,
            ring_buf.va,
            @intCast(sdma.RING_BYTES),
            rptr_va,
            wptr_va,
            @backingInt(lane),
        );
        errdefer {
            var dq = KfdDestroyQueueArgs{ .queue_id = res.queue_id };
            _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
        }

        const db_page_off = res.doorbell_offset & ~@as(u64, sdma.DOORBELL_PAGE_BYTES - 1);
        const db_byte_off: usize = @intCast(res.doorbell_offset & (sdma.DOORBELL_PAGE_BYTES - 1));
        const db_rc = linux.mmap(
            null,
            sdma.DOORBELL_PAGE_BYTES,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            self.kfd_fd,
            @bitCast(db_page_off),
        );
        if (linux.errno(db_rc) != .SUCCESS) return error.MmapFailed;
        const db_page: [*]align(4096) u8 = @ptrFromInt(db_rc);

        const ring_ptr: [*]u32 = @ptrCast(@alignCast(ring_buf.host_ptr.?));
        const rptr_ptr: *const volatile u64 = @ptrCast(@alignCast(ptrs_buf.host_ptr.?));
        const wptr_ptr: *volatile u64 = @ptrCast(@alignCast(ptrs_buf.host_ptr.? + 64));
        const db_ptr: *volatile u64 = @ptrCast(@alignCast(db_page + db_byte_off));
        const fin_ptr: *const volatile u32 = @ptrCast(@volatileCast(fin_sig.host_ptr.?));

        slot.q = .{
            .queue_id = res.queue_id,
            .ring_buf = ring_buf,
            .ptrs_buf = ptrs_buf,
            .fin_sig = fin_sig,
            .doorbell_page = db_page,
            .ring = sdma.RingState.init(
                ring_ptr[0 .. sdma.RING_BYTES / 4],
                rptr_ptr,
                wptr_ptr,
                db_ptr,
                fin_ptr,
                fin_sig.valueVa(),
            ),
            .used_by_engine = res.used_by_engine,
        };
        slot.ok.store(true, .release);
    }

    fn openSdmaSlotInternal(self: *KfdAql, dev: u32, lane: hal.SdmaLane, slot: *SdmaLaneSlot) void {
        defer slot.tried.store(true, .release);
        self.openSdmaSlotFallible(dev, lane, slot) catch {};
    }

    fn sdmaSupported(ctx: *anyopaque, dev: u32, lane: hal.SdmaLane) bool {
        const self = fromCtx(ctx);
        return self.ensureSdmaSlot(dev, lane) != null;
    }

    fn submitSdmaCopyListNonBlocking(
        self: *KfdAql,
        dev: u32,
        segs: []const hal.SdmaCopySeg,
        wait_sigs: []const hal.Signal,
        done_sig: ?*hal.Signal,
        opts: hal.SdmaCopyOpts,
        allow_lazy_open: bool,
    ) (hal.Error || error{WouldBlock})!void {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const slot = if (allow_lazy_open)
            (self.ensureSdmaSlot(dev, opts.lane) orelse return error.Unsupported)
        else
            ((try self.getOpenSdmaSlotNonBlocking(dev, opts.lane)) orelse return error.Unsupported);
        const sq = &(slot.q.?);

        if (!sq.mu.tryLock()) return error.WouldBlock;
        defer sq.mu.unlock();
        if (sq.poisoned) return error.Timeout;

        var stack_wait_vas: [16]u64 = undefined;
        const heap_wait_vas: ?[]u64 = if (wait_sigs.len > stack_wait_vas.len)
            (self.allocator.alloc(u64, wait_sigs.len) catch return error.OutOfMemory)
        else
            null;
        defer if (heap_wait_vas) |hv| self.allocator.free(hv);
        const wait_vas = if (heap_wait_vas) |hv| hv else stack_wait_vas[0..wait_sigs.len];
        for (wait_sigs, 0..) |ws, i| {
            wait_vas[i] = ws.valueVa();
        }

        const d = &self.devs[dev];
        const gate_va: u64 = if (opts.yield_on_gate and (self.num_devs > 1 or d.link_gate_ever_held.load(.acquire)))
            (if (d.link_gate_sig) |gs| gs.valueVa() else 0)
        else
            0;
        const done_va: u64 = if (done_sig) |sig| sig.valueVa() else 0;
        const list_opts: sdma.SubmitListOpts = .{
            .gate_value_va = gate_va,
            .yield_on_gate = (gate_va != 0),
        };
        if (!sq.ring.canFitListNonBlocking(segs, wait_vas, done_va, list_opts)) {
            return error.WouldBlock;
        }
        if (done_sig) |sig| {
            const hp = sig.host_ptr orelse return error.InvalidGpu;
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
        }
        errdefer if (done_sig) |sig| {
            if (sig.host_ptr) |hp| {
                @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 0, .release);
            }
        };
        if (segs.len > 0) _ = self.host_write_gen.fetchAdd(1, .release);
        sq.ring.trySubmitList(segs, wait_vas, done_va, list_opts) catch |err| {
            if (err == error.Timeout or err == error.HipError) {
                if (!self.poisonAndStopSdmaQueue(slot, sq)) return error.HipError;
            }
            return err;
        };
    }

    fn submitSdmaCopyList(
        ctx: *anyopaque,
        dev: u32,
        segs: []const hal.SdmaCopySeg,
        wait_sigs: []const hal.Signal,
        done_sig: ?*hal.Signal,
        opts: hal.SdmaCopyOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return error.InvalidGpu;
        const slot = self.ensureSdmaSlot(dev, opts.lane) orelse return error.Unsupported;
        const sq = &(slot.q.?);

        if (done_sig) |sig| {
            const hp = sig.host_ptr orelse return error.InvalidGpu;
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
        }
        errdefer if (done_sig) |sig| {
            if (sig.host_ptr) |hp| {
                @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 0, .release);
            }
        };

        var stack_wait_vas: [16]u64 = undefined;
        const heap_wait_vas: ?[]u64 = if (wait_sigs.len > stack_wait_vas.len)
            (self.allocator.alloc(u64, wait_sigs.len) catch return error.OutOfMemory)
        else
            null;
        defer if (heap_wait_vas) |hv| self.allocator.free(hv);
        const wait_vas = if (heap_wait_vas) |hv| hv else stack_wait_vas[0..wait_sigs.len];
        for (wait_sigs, 0..) |ws, i| {
            wait_vas[i] = ws.valueVa();
        }

        const d = &self.devs[dev];
        const gate_va: u64 = if (opts.yield_on_gate and (self.num_devs > 1 or d.link_gate_ever_held.load(.acquire)))
            (if (d.link_gate_sig) |gs| gs.valueVa() else 0)
        else
            0;
        const done_va: u64 = if (done_sig) |sig| sig.valueVa() else 0;

        sq.mu.lock();
        defer sq.mu.unlock();
        if (sq.poisoned) return error.Timeout;
        if (segs.len > 0) _ = self.host_write_gen.fetchAdd(1, .release);
        sq.ring.submitList(
            segs,
            wait_vas,
            done_va,
            .{
                .gate_value_va = gate_va,
                .yield_on_gate = (gate_va != 0),
            },
            kfdWaitHooks(),
        ) catch |err| {
            if (err == error.Timeout or err == error.HipError) {
                if (!self.poisonAndStopSdmaQueue(slot, sq)) return error.HipError;
            }
            return err;
        };
    }

    /// `link_gate_sig` is an `AMD_SIGNAL_KIND_USER` signal initialized to even
    /// `sdma.GATE_START_VALUE = 1 << 62`; AQL barrier completion on CP/MEC atomically
    /// decrements `signal->value` by 1 (`hold=true` -> odd `(1<<62)-1` so SDMA
    /// `POLL_REGMEM` `value & 1 == 0` yields; `hold=false` -> even `(1<<62)-2`).
    fn linkHold(ctx: *anyopaque, q_handle: hal.QueueHandle, hold: bool) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);
        if (!self.sdma_enabled) return;

        const d = &self.devs[q.dev_idx];
        if (d.link_gate_sig == null) {
            self.mu.lock();
            defer self.mu.unlock();
            _ = try self.ensureLinkGateSignalInternal(q.dev_idx);
        }
        const gs = d.link_gate_sig orelse return;

        if (q.capture_graph) |g| {
            if (hold) {
                if (q.capture_link_hold_depth > 0) {
                    q.capture_link_hold_depth += 1;
                    return;
                }
                var raw: hal.RawAqlPacket = undefined;
                const pkt: *AqlBarrierPacket = @ptrCast(@alignCast(&raw));
                pkt.reserved0 = 0;
                pkt.reserved1 = 0;
                pkt.reserved2 = 0;
                for (0..5) |i| pkt.dep_signal[i] = 0;
                pkt.completion_signal = gs.handle_va;
                pkt.header = buildBarrierHeader(.{ .barrier = true, .acquire = .none, .release = .none }, .none, .none);
                g.packets.append(g.allocator, raw) catch return error.OutOfMemory;
                g.last_is_barrier_safe = false;
                g.has_link_gate = true;
                q.capture_link_hold_depth = 1;
                return;
            }
            if (q.capture_link_hold_depth == 0) return;
            if (q.capture_link_hold_depth > 1) {
                q.capture_link_hold_depth -= 1;
                return;
            }
            var raw: hal.RawAqlPacket = undefined;
            const pkt: *AqlBarrierPacket = @ptrCast(@alignCast(&raw));
            pkt.reserved0 = 0;
            pkt.reserved1 = 0;
            pkt.reserved2 = 0;
            for (0..5) |i| pkt.dep_signal[i] = 0;
            pkt.completion_signal = gs.handle_va;
            pkt.header = buildBarrierHeader(.{ .barrier = true, .acquire = .none, .release = .none }, .none, .none);
            g.packets.append(g.allocator, raw) catch return error.OutOfMemory;
            // Keep last_is_barrier_safe=false so replayGraphPhases appends a separate trailing
            // barrier for its completion signal instead of overwriting gs.handle_va.
            g.last_is_barrier_safe = false;
            q.capture_link_hold_depth = 0;
            return;
        }

        d.link_gate_mu.lock();
        defer d.link_gate_mu.unlock();

        if (hold) {
            if (q.link_hold_depth > 0) {
                q.link_hold_depth += 1;
                return;
            }
            if (d.link_gate_owner_q != null) {
                q.link_hold_mode = .piggyback;
                q.link_hold_depth = 1;
                return;
            }
            try self.writeBarrierPacket(q, &.{}, gs.handle_va, .{
                .barrier = true,
                .acquire = .none,
                .release = .none,
                .flush_doorbell = true,
            });
            d.link_gate_owner_q = q_handle.idx;
            q.link_hold_mode = .primary;
            q.link_hold_depth = 1;
            d.link_gate_ever_held.store(true, .release);
            return;
        }

        if (q.link_hold_depth == 0) return;
        if (q.link_hold_depth > 1) {
            q.link_hold_depth -= 1;
            return;
        }
        const prev_mode = q.link_hold_mode;
        if (prev_mode == .primary) {
            try self.writeBarrierPacket(q, &.{}, gs.handle_va, .{
                .barrier = true,
                .acquire = .none,
                .release = .none,
                .flush_doorbell = true,
            });
            d.link_gate_owner_q = null;
        }
        q.link_hold_depth = 0;
        q.link_hold_mode = .none;
    }

    fn linkGateSignal(ctx: *anyopaque, dev: u32) ?hal.Signal {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return null;
        return self.devs[dev].link_gate_sig;
    }
};

pub const D2H_BLIT_THRESHOLD: usize = 4096;
pub const RDNA1_SDMA_MIN_BYTES: usize = sdma.RDNA1_SDMA_MIN_BYTES;

pub fn shouldUseSdmaForStageTransfer(sdma_enabled: bool, gfx_target: u32, is_h2d: bool, len: usize) bool {
    return sdma.shouldUseSdmaForStageTransfer(sdma_enabled, gfx_target, is_h2d, len, D2H_BLIT_THRESHOLD);
}

test "shouldUseSdmaForStageTransfer gates RDNA1 staged H2D/D2H at 4 MiB" {
    try std.testing.expect(!shouldUseSdmaForStageTransfer(true, 100101, true, RDNA1_SDMA_MIN_BYTES - 1));
    try std.testing.expect(!shouldUseSdmaForStageTransfer(true, 100101, false, RDNA1_SDMA_MIN_BYTES - 1));
    try std.testing.expect(shouldUseSdmaForStageTransfer(true, 100101, true, RDNA1_SDMA_MIN_BYTES));
    try std.testing.expect(shouldUseSdmaForStageTransfer(true, 100101, false, RDNA1_SDMA_MIN_BYTES));
    try std.testing.expect(shouldUseSdmaForStageTransfer(true, 100300, true, 64));
    try std.testing.expect(!shouldUseSdmaForStageTransfer(true, 100300, false, D2H_BLIT_THRESHOLD));
    try std.testing.expect(shouldUseSdmaForStageTransfer(true, 100300, false, D2H_BLIT_THRESHOLD + 1));
    try std.testing.expect(shouldUseSdmaForStageTransfer(true, 110000, true, 64));
    try std.testing.expect(shouldUseSdmaForStageTransfer(true, 110000, false, D2H_BLIT_THRESHOLD + 1));
}

/// Routes large reads from WC/VRAM-mapped buffers (> D2H_BLIT_THRESHOLD bytes) through
/// the GPU blit DMA engine so ReBAR host reads do not stall on uncached PCIe loads.
pub fn shouldUseBlitForD2H(kind: hal.MemKind, has_host_ptr: bool, len: usize) bool {
    if (len == 0) return false;
    if (!has_host_ptr) return true;
    if (kind == .host_gpu_cached) return true;
    if (kind == .host_pinned) return false;
    return len > D2H_BLIT_THRESHOLD;
}

test "shouldUseBlitForD2H routes large VRAM reads through GPU blit" {
    try std.testing.expect(!shouldUseBlitForD2H(.device_cached, true, 0));
    try std.testing.expect(!shouldUseBlitForD2H(.device_cached, false, 0));
    try std.testing.expect(!shouldUseBlitForD2H(.host_pinned, true, 4));
    try std.testing.expect(!shouldUseBlitForD2H(.host_pinned, true, 130_000_000));
    try std.testing.expect(shouldUseBlitForD2H(.host_gpu_cached, false, 4));
    try std.testing.expect(shouldUseBlitForD2H(.host_gpu_cached, false, 130_000_000));
    try std.testing.expect(shouldUseBlitForD2H(.device_cached, false, 4));
    try std.testing.expect(shouldUseBlitForD2H(.device_cached, false, D2H_BLIT_THRESHOLD));
    for ([_]hal.MemKind{ .device_cached, .device_uncached, .host_vram_bar }) |kind| {
        try std.testing.expect(!shouldUseBlitForD2H(kind, true, 4));
        try std.testing.expect(!shouldUseBlitForD2H(kind, true, D2H_BLIT_THRESHOLD));
        try std.testing.expect(shouldUseBlitForD2H(kind, true, D2H_BLIT_THRESHOLD + 1));
        try std.testing.expect(shouldUseBlitForD2H(kind, true, 130_000_000));
    }
}

test "buildDispatchHeader encodes barrier and fence scopes" {
    const h_agent = buildDispatchHeader(.{ .barrier = true }, .agent, .agent);
    try std.testing.expectEqual(@as(u16, 2 | (1 << 8) | (1 << 9) | (1 << 11)), h_agent);
    const h_nobar = buildDispatchHeader(.{ .barrier = false }, .none, .system);
    try std.testing.expectEqual(@as(u16, 2 | (0 << 8) | (0 << 9) | (2 << 11)), h_nobar);
}

test "buildBarrierHeader encodes barrier and fence scopes" {
    const h_none = buildBarrierHeader(.{ .barrier = false }, .none, .none);
    try std.testing.expectEqual(@as(u16, 3), h_none);
    const h_sys_acq = buildBarrierHeader(.{ .barrier = true }, .system, .none);
    try std.testing.expectEqual(@as(u16, 3 | (1 << 8) | (2 << 9)), h_sys_acq);
}

test "submitKernelEx capture clears AQL packet barrier bit under hix2_aql_chain" {
    const MockGraphHal = struct {
        fn unimplDeinit(_: *anyopaque) void {}
        fn unimplInit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(_: *anyopaque, _: u32, bytes: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            const mem = std.testing.allocator.alignedAlloc(u8, .@"64", bytes) catch return error.OutOfMemory;
            @memset(mem, 0);
            return .{
                .va = @intFromPtr(mem.ptr),
                .size = bytes,
                .handle = 1,
                .host_ptr = mem.ptr,
                .kind = .host_pinned,
                .dev_idx = 0,
            };
        }
        fn freeMem(_: *anyopaque, buf: hal.GpuBuf) void {
            if (buf.host_ptr) |hp| {
                const slice: []align(64) u8 = @alignCast(hp[0..buf.size]);
                std.testing.allocator.free(slice);
            }
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
            const hp = buf.host_ptr orelse return error.OutOfMemory;
            @memcpy(hp[offset..][0..src.len], src);
        }
        fn unimplCopyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
            return error.InvalidGpu;
        }
        fn unimplImport(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn unimplPeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.InvalidGpu;
        }
        fn unimplLoad(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.InvalidGpu;
        }
        fn unimplGetK(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.InvalidGpu;
        }
        fn unimplCreateQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn unimplDestroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplSubmit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn unimplSubmitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn unimplFlush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn unimplWait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn unimplPoll(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn unimplCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn unimplCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn unimplAllocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn unimplFreeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 80;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn gpuInfo(_: *anyopaque, _: u32) hal.GpuInfo {
            return .{
                .dev_idx = 0,
                .gpu_id = 0,
                .drm_render_minor = 128,
                .simd_count = 80,
                .gfx_target = 1030,
            };
        }
        fn unimplBegin(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn unimplEnd(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn unimplReplay(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };
    var dummy: u8 = 0;
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockGraphHal.unimplDeinit,
        .initDevices = MockGraphHal.unimplInit,
        .allocMem = MockGraphHal.allocMem,
        .importDmabuf = MockGraphHal.unimplImport,
        .freeMem = MockGraphHal.freeMem,
        .enablePeerAccess = MockGraphHal.unimplPeer,
        .loadHsaco = MockGraphHal.unimplLoad,
        .getKernel = MockGraphHal.unimplGetK,
        .createQueue = MockGraphHal.unimplCreateQ,
        .destroyQueue = MockGraphHal.unimplDestroyQ,
        .submitKernel = MockGraphHal.unimplSubmit,
        .submitKernelEx = MockGraphHal.unimplSubmitEx,
        .flushQueue = MockGraphHal.unimplFlush,
        .submitBarrier = MockGraphHal.unimplBarrier,
        .waitSignal = MockGraphHal.unimplWait,
        .pollSignal = MockGraphHal.unimplPoll,
        .submitCopyAsync = MockGraphHal.unimplCopyAsync,
        .submitCopyBatchAsync = MockGraphHal.unimplCopyBatchAsync,
        .copyH2D = MockGraphHal.copyH2D,
        .copyD2H = MockGraphHal.unimplCopyD2H,
        .allocSignal = MockGraphHal.unimplAllocSig,
        .freeSignal = MockGraphHal.unimplFreeSig,
        .simdCount = MockGraphHal.simdCount,
        .gfxTarget = MockGraphHal.gfxTarget,
        .gpuInfo = MockGraphHal.gpuInfo,
        .beginGraphCapture = MockGraphHal.unimplBegin,
        .endGraphCapture = MockGraphHal.unimplEnd,
        .replayGraph = MockGraphHal.unimplReplay,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &dummy, .vtable = &vt };

    var g = try hal.AqlGraph.init(std.testing.allocator, dev, 0, 4096);
    defer g.deinit();
    try g.enableChain(MockGraphHal.gpuInfo(&dummy, 0));

    var ka: KfdAql = .{ .allocator = std.testing.allocator };
    defer {
        ka.modules.deinit(std.testing.allocator);
        ka.queues.deinit(std.testing.allocator);
    }
    const dummy_buf: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
    try ka.modules.append(std.testing.allocator, .{
        .dev_idx = 0,
        .host_code = false,
        .elf_len = 0,
        .sha256 = @splat(0),
        .vram_buf = dummy_buf,
        .parsed = .{
            .min_vaddr = 0,
            .total_size = 0,
            .segments = &.{},
            .kernels = &.{},
        },
    });
    var db_page: [4096]u8 align(4096) = @splat(0);
    var db_slot: u64 = 0;
    try ka.queues.append(std.testing.allocator, .{
        .dev_idx = 0,
        .queue_id = 1,
        .ring_buf = dummy_buf,
        .ctrl_buf = dummy_buf,
        .eop_buf = dummy_buf,
        .cwsr_buf = dummy_buf,
        .kernarg_buf = dummy_buf,
        .doorbell_page = &db_page,
        .doorbell_ptr = @ptrCast(&db_slot),
        .capture_graph = &g,
    });

    const base_k: hal.KernelDesc = .{
        .module_idx = 0,
        .symbol_ptr = 0x1111,
        .kernarg_size = 16,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 32,
    };
    const chain_k: hal.KernelDesc = .{
        .module_idx = 0,
        .symbol_ptr = 0x2222,
        .kernarg_size = 16 + @sizeOf(hal.AqlChainTicket),
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 32,
    };
    const args: [16]u8 = @splat(0x55);
    const qh: hal.QueueHandle = .{ .dev_idx = 0, .idx = 0 };
    const ch_opt: hal.AqlChainDispatch = .{ .chain_kernel = chain_k, .m_tokens = 4 };

    // Packet 0: opens window -> keeps barrier bit (1 << 8)
    try KfdAql.submitKernelEx(&ka, qh, base_k, .{ 32, 1, 1 }, .{ 128, 1, 1 }, 0, &args, null, .{ .barrier = true, .aql_chain = ch_opt });
    // Packet 1: chains into open window -> swaps symbol to chain_k and clears barrier bit!
    try KfdAql.submitKernelEx(&ka, qh, base_k, .{ 32, 1, 1 }, .{ 128, 1, 1 }, 0, &args, null, .{ .barrier = true, .aql_chain = ch_opt });
    // Packet 2: M=65 (>64) -> falls back to base_k and keeps barrier bit!
    try KfdAql.submitKernelEx(&ka, qh, base_k, .{ 32, 1, 1 }, .{ 128, 1, 1 }, 0, &args, null, .{
        .barrier = true,
        .aql_chain = .{ .chain_kernel = chain_k, .m_tokens = 65 },
    });

    try std.testing.expectEqual(@as(usize, 3), g.packets.items.len);
    const p0: *const AqlDispatchPacket = @ptrCast(@alignCast(&g.packets.items[0]));
    const p1: *const AqlDispatchPacket = @ptrCast(@alignCast(&g.packets.items[1]));
    const p2: *const AqlDispatchPacket = @ptrCast(@alignCast(&g.packets.items[2]));

    try std.testing.expectEqual(@as(u64, 0x2222), p0.kernel_object);
    try std.testing.expect((p0.header & (1 << 8)) != 0);
    try std.testing.expectEqual(@as(u64, 0x2222), p1.kernel_object);
    try std.testing.expect((p1.header & (1 << 8)) == 0);
    try std.testing.expectEqual(@as(u64, 0x1111), p2.kernel_object);
    try std.testing.expect((p2.header & (1 << 8)) != 0);
    try std.testing.expect(!g.last_is_barrier_safe or p2.header != 0);

    // Cross-device kernel module dispatch must fail closed with InvalidGpu (direct & capture_graph).
    try ka.modules.append(std.testing.allocator, .{
        .dev_idx = 1,
        .host_code = false,
        .elf_len = 0,
        .sha256 = @splat(0),
        .vram_buf = dummy_buf,
        .parsed = .{
            .min_vaddr = 0,
            .total_size = 0,
            .segments = &.{},
            .kernels = &.{},
        },
    });
    const wrong_dev_k: hal.KernelDesc = .{
        .module_idx = 1,
        .symbol_ptr = 0x3333,
        .kernarg_size = 16,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 32,
    };
    try std.testing.expectError(
        error.InvalidGpu,
        KfdAql.submitKernelEx(&ka, qh, wrong_dev_k, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, &args, null, .{}),
    );
    try std.testing.expectError(
        error.InvalidGpu,
        KfdAql.submitKernelEx(&ka, qh, base_k, .{ 32, 1, 1 }, .{ 128, 1, 1 }, 0, &args, null, .{
            .barrier = true,
            .aql_chain = .{ .chain_kernel = wrong_dev_k, .m_tokens = 4 },
        }),
    );
    ka.queues.items[0].capture_graph = null;
    try std.testing.expectError(
        error.InvalidGpu,
        KfdAql.submitKernelEx(&ka, qh, wrong_dev_k, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, &args, null, .{}),
    );
    try std.testing.expectError(
        error.InvalidGpu,
        KfdAql.submitKernelEx(&ka, qh, .{
            .module_idx = 99,
            .symbol_ptr = 0x4444,
            .kernarg_size = 16,
            .group_segment_size = 0,
            .private_segment_size = 0,
            .hidden_offset = null,
            .vgpr_count = 32,
        }, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, &args, null, .{}),
    );
}

test "KfdAql submitBarrierEx preserve_signal_on_capture retains cross-queue signal safely" {
    const Mock = struct {
        fn unimplDeinit(_: *anyopaque) void {}
        fn unimplInit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(_: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            return .{ .va = 0x1000_0000, .size = bytes, .handle = 1, .host_ptr = null, .kind = kind, .dev_idx = dev };
        }
        fn unimplImport(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn unimplPeer(_: *anyopaque, _: u32, _: u32) hal.Error!void {}
        fn unimplLoad(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.InvalidGpu;
        }
        fn unimplGetK(_: *anyopaque, _: hal.ModuleHandle, _: []const u8) hal.Error!hal.KernelDesc {
            return error.InvalidGpu;
        }
        fn unimplCreateQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn unimplDestroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplSubmit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn unimplSubmitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn unimplFlush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn unimplWait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn unimplPoll(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn unimplCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn unimplCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn unimplCopyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn unimplAllocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn unimplFreeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 80;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn unimplBegin(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn unimplEnd(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn unimplReplay(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };
    var dummy: u8 = 0;
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = Mock.unimplDeinit,
        .initDevices = Mock.unimplInit,
        .allocMem = Mock.allocMem,
        .importDmabuf = Mock.unimplImport,
        .freeMem = Mock.freeMem,
        .enablePeerAccess = Mock.unimplPeer,
        .loadHsaco = Mock.unimplLoad,
        .getKernel = Mock.unimplGetK,
        .createQueue = Mock.unimplCreateQ,
        .destroyQueue = Mock.unimplDestroyQ,
        .submitKernel = Mock.unimplSubmit,
        .submitKernelEx = Mock.unimplSubmitEx,
        .flushQueue = Mock.unimplFlush,
        .submitBarrier = Mock.unimplBarrier,
        .waitSignal = Mock.unimplWait,
        .pollSignal = Mock.unimplPoll,
        .submitCopyAsync = Mock.unimplCopyAsync,
        .submitCopyBatchAsync = Mock.unimplCopyBatchAsync,
        .copyH2D = Mock.copyH2D,
        .copyD2H = Mock.unimplCopyD2H,
        .allocSignal = Mock.unimplAllocSig,
        .freeSignal = Mock.unimplFreeSig,
        .simdCount = Mock.simdCount,
        .gfxTarget = Mock.gfxTarget,
        .beginGraphCapture = Mock.unimplBegin,
        .endGraphCapture = Mock.unimplEnd,
        .replayGraph = Mock.unimplReplay,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &dummy, .vtable = &vt };

    var g = try hal.AqlGraph.init(std.testing.allocator, dev, 0, 4096);
    defer g.deinit();

    var ka: KfdAql = .{ .allocator = std.testing.allocator };
    defer ka.queues.deinit(std.testing.allocator);
    const dummy_buf: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
    var db_page: [4096]u8 align(4096) = @splat(0);
    var db_slot: u64 = 0;
    try ka.queues.append(std.testing.allocator, .{
        .dev_idx = 0,
        .queue_id = 1,
        .ring_buf = dummy_buf,
        .ctrl_buf = dummy_buf,
        .eop_buf = dummy_buf,
        .cwsr_buf = dummy_buf,
        .kernarg_buf = dummy_buf,
        .doorbell_page = &db_page,
        .doorbell_ptr = @ptrCast(&db_slot),
        .capture_graph = &g,
    });
    const qh: hal.QueueHandle = .{ .dev_idx = 0, .idx = 0 };
    var dep_val: i64 = 1;
    var out_val: i64 = 0;
    const dep_sig: hal.Signal = .{ .handle_va = 0xAAAA_0000, .host_ptr = @ptrCast(@volatileCast(&dep_val)) };
    var out_sig: hal.Signal = .{ .handle_va = 0xBBBB_0000, .host_ptr = @ptrCast(@volatileCast(&out_val)) };

    // Default capture zeroes completion_signal and does not record internal_signals.
    try KfdAql.submitBarrierEx(&ka, qh, &.{dep_sig}, &out_sig, .{ .barrier = true });
    const p0: *const AqlBarrierPacket = @ptrCast(@alignCast(&g.packets.items[0]));
    try std.testing.expectEqual(@as(u64, 0xAAAA_0000), p0.dep_signal[0]);
    try std.testing.expectEqual(@as(u64, 0), p0.completion_signal);
    try std.testing.expectEqual(@as(usize, 0), g.internal_signals.items.len);
    try std.testing.expect(g.last_is_barrier_safe);

    // preserve_signal_on_capture retains completion_signal, records it for pre-replay
    // re-arming, forces last_is_barrier_safe = false, and defaults release scope to system.
    try KfdAql.submitBarrierEx(&ka, qh, &.{dep_sig}, &out_sig, .{
        .barrier = true,
        .acquire = .system,
        .preserve_signal_on_capture = true,
    });
    const p1: *const AqlBarrierPacket = @ptrCast(@alignCast(&g.packets.items[1]));
    try std.testing.expectEqual(@as(u64, 0xAAAA_0000), p1.dep_signal[0]);
    try std.testing.expectEqual(@as(u64, 0xBBBB_0000), p1.completion_signal);
    try std.testing.expectEqual(@as(usize, 1), g.internal_signals.items.len);
    try std.testing.expectEqual(@as(u64, 0xBBBB_0000), g.internal_signals.items[0].handle_va);
    try std.testing.expect(!g.last_is_barrier_safe);
    const rel_scope = (p1.header >> HSA_PACKET_HEADER_SCRELEASE_SHIFT) & 3;
    try std.testing.expectEqual(HSA_FENCE_SCOPE_SYSTEM, rel_scope);

    hal.AqlGraph.resetInternalSignalsMany(&.{&g});
    try std.testing.expectEqual(@as(i64, 1), out_val);
}

test "createSdmaQueueWithIoctl selects engine_id on KFD >= 1.17 and falls back cleanly on KFD < 1.17" {
    const MockKfd = struct {
        mode: enum { kfd_1_18_by_eng, enotsupp_by_eng, kfd_1_14_88b, refuse_all },
        calls: usize = 0,
        last_queue_type: u32 = 0,
        last_engine_id: u32 = 0,
        last_ring_size: u32 = 0,

        fn ioctlFn(self: *@This(), req: u32, arg_ptr: usize) linux.E {
            self.calls += 1;
            if (req == IOC_CREATE_QUEUE) {
                const cq: *KfdCreateQueueArgs = @ptrFromInt(arg_ptr);
                self.last_queue_type = cq.queue_type;
                self.last_engine_id = cq.sdma_engine_id;
                self.last_ring_size = cq.ring_size;
                switch (self.mode) {
                    .kfd_1_18_by_eng => {
                        cq.queue_id = 100 + cq.sdma_engine_id;
                        cq.doorbell_offset = 0x2000 + @as(u64, cq.sdma_engine_id) * 8;
                        return .SUCCESS;
                    },
                    .enotsupp_by_eng => {
                        if (cq.queue_type == KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID) {
                            return @fromBackingInt(@intCast(524)); // ENOTSUPP
                        }
                        cq.queue_id = 200;
                        cq.doorbell_offset = 0x2010;
                        return .SUCCESS;
                    },
                    .kfd_1_14_88b => return .INVAL,
                    .refuse_all => return .OPNOTSUPP,
                }
            } else if (req == IOC_CREATE_QUEUE_14) {
                const cq14: *KfdCreateQueueArgs14 = @ptrFromInt(arg_ptr);
                self.last_queue_type = cq14.queue_type;
                self.last_ring_size = cq14.ring_size;
                if (self.mode == .kfd_1_14_88b) {
                    cq14.queue_id = 300;
                    cq14.doorbell_offset = 0x2020;
                    return .SUCCESS;
                }
                return .OPNOTSUPP;
            }
            return .INVAL;
        }
    };

    // 1. KFD 1.18 accepts SDMA_BY_ENG_ID for engine 0 (bulk) and engine 1 (prefetch)
    var m1 = MockKfd{ .mode = .kfd_1_18_by_eng };
    const r0 = try createSdmaQueueWithIoctl(&m1, MockKfd.ioctlFn, 1, 18, 42, 0x1000_0000, sdma.RING_BYTES, 0x2000_0000, 0x2000_0040, 0);
    try std.testing.expect(r0.used_by_engine);
    try std.testing.expectEqual(@as(u32, 100), r0.queue_id);
    try std.testing.expectEqual(KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID, m1.last_queue_type);
    try std.testing.expectEqual(@as(u32, 0), m1.last_engine_id);

    const r1 = try createSdmaQueueWithIoctl(&m1, MockKfd.ioctlFn, 1, 18, 42, 0x1000_0000, sdma.RING_BYTES, 0x2000_0000, 0x2000_0040, 1);
    try std.testing.expect(r1.used_by_engine);
    try std.testing.expectEqual(@as(u32, 101), r1.queue_id);
    try std.testing.expectEqual(@as(u32, 1), m1.last_engine_id);

    // 2. Driver returns ENOTSUPP (524) on SDMA_BY_ENG_ID -> falls back to generic SDMA
    var m2 = MockKfd{ .mode = .enotsupp_by_eng };
    const r2 = try createSdmaQueueWithIoctl(&m2, MockKfd.ioctlFn, 1, 18, 42, 0x1000_0000, sdma.RING_BYTES, 0x2000_0000, 0x2000_0040, 1);
    try std.testing.expect(!r2.used_by_engine);
    try std.testing.expect(!r2.used_v14);
    try std.testing.expectEqual(@as(u32, 200), r2.queue_id);
    try std.testing.expectEqual(KFD_IOC_QUEUE_TYPE_SDMA, m2.last_queue_type);

    // 3. KFD 1.14 skips SDMA_BY_ENG_ID, rejects 96-byte struct, succeeds on 88-byte KfdCreateQueueArgs14
    var m3 = MockKfd{ .mode = .kfd_1_14_88b };
    const r3 = try createSdmaQueueWithIoctl(&m3, MockKfd.ioctlFn, 1, 14, 42, 0x1000_0000, sdma.RING_BYTES, 0x2000_0000, 0x2000_0040, 1);
    try std.testing.expect(!r3.used_by_engine);
    try std.testing.expect(r3.used_v14);
    try std.testing.expectEqual(@as(u32, 300), r3.queue_id);
    try std.testing.expectEqual(@as(usize, 2), m3.calls);

    // 4. All refused -> error.IoctlFailed
    var m4 = MockKfd{ .mode = .refuse_all };
    try std.testing.expectError(
        error.IoctlFailed,
        createSdmaQueueWithIoctl(&m4, MockKfd.ioctlFn, 1, 18, 42, 0x1000_0000, sdma.RING_BYTES, 0x2000_0000, 0x2000_0040, 0),
    );
}

test "CuMask validation, encoding and HIX2_PREFILL_CU_MASK parsing across gfx1011/1030/1100" {
    // Dynamic CU counts from (simd_count, simd_per_cu):
    //   gfx1011 (e.g. 72/2=36, 80/2=40), gfx1030 (144/2=72, 160/2=80), gfx1100 (140/2=70, 192/2=96, or simd_per_cu=4).
    const cases = [_]struct { simd: u32, spc: u32, expected_cus: u32, expected_words: usize }{
        .{ .simd = 72, .spc = 2, .expected_cus = 36, .expected_words = 2 },
        .{ .simd = 80, .spc = 2, .expected_cus = 40, .expected_words = 2 },
        .{ .simd = 144, .spc = 2, .expected_cus = 72, .expected_words = 3 },
        .{ .simd = 160, .spc = 2, .expected_cus = 80, .expected_words = 3 },
        .{ .simd = 140, .spc = 2, .expected_cus = 70, .expected_words = 3 },
        .{ .simd = 192, .spc = 2, .expected_cus = 96, .expected_words = 3 },
        .{ .simd = 192, .spc = 4, .expected_cus = 48, .expected_words = 2 },
        .{ .simd = 1, .spc = 2, .expected_cus = 1, .expected_words = 1 },
    };
    for (cases) |c| {
        const cus = computeCuCount(c.simd, c.spc);
        try std.testing.expectEqual(c.expected_cus, cus);
        try std.testing.expectEqual(c.expected_words, cuMaskWordCount(cus));

        const full = try parseCuMaskSpec("100%", cus);
        try std.testing.expectEqual(cus, full.popCount());
        try std.testing.expectEqual(c.expected_words, full.wordCount());
        try full.validate(cus);

        const half = try parseCuMaskSpec("50%", cus);
        try std.testing.expectEqual(@max(@as(u32, 1), cus / 2), half.popCount());
        try half.validate(cus);
    }

    // Specific percentage / count / hex specs on V620 (72 CUs) and gfx1011 (40 CUs) and gfx1100 (96 CUs).
    const p75_72 = try parseCuMaskSpec("75%", 72);
    try std.testing.expectEqual(@as(u32, 54), p75_72.popCount());
    try std.testing.expectEqual(@as(u32, 96), p75_72.num_bits);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), p75_72.words[0]);
    try std.testing.expectEqual(@as(u32, 0x003F_FFFF), p75_72.words[1]);
    try std.testing.expectEqual(@as(u32, 0), p75_72.words[2]);

    const c60_72 = try parseCuMaskSpec(" 60 ", 72);
    try std.testing.expectEqual(@as(u32, 60), c60_72.popCount());
    try std.testing.expectEqual(@as(u32, 0x0FFF_FFFF), c60_72.words[1]);

    const h_40 = try parseCuMaskSpec("0xFF_0000_00FF", 40);
    try std.testing.expectEqual(@as(u32, 16), h_40.popCount());
    try std.testing.expectEqual(@as(u32, 64), h_40.num_bits);
    try std.testing.expectEqual(@as(u32, 0x0000_00FF), h_40.words[0]);
    try std.testing.expectEqual(@as(u32, 0x0000_00FF), h_40.words[1]);

    const h_96 = try parseCuMaskSpec("0xFFFFFFFF_FFFFFFFF_0000FFFF", 96);
    try std.testing.expectEqual(@as(u32, 80), h_96.popCount());
    try std.testing.expectEqual(@as(u32, 0x0000_FFFF), h_96.words[0]);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), h_96.words[1]);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), h_96.words[2]);

    // Reject empty, out-of-range, malformed, and zero specs.
    try std.testing.expectError(error.EmptyCuMask, parseCuMaskSpec("0x0", 72));
    try std.testing.expectError(error.EmptyCuMask, parseCuMaskSpec("0", 72));
    try std.testing.expectError(error.CuMaskOutOfRange, parseCuMaskSpec("0x10000000000", 40)); // bit 40 >= 40
    try std.testing.expectError(error.CuMaskOutOfRange, parseCuMaskSpec("73", 72));
    try std.testing.expectError(error.InvalidCuMaskSpec, parseCuMaskSpec("0%", 72));
    try std.testing.expectError(error.InvalidCuMaskSpec, parseCuMaskSpec("101%", 72));
    try std.testing.expectError(error.InvalidCuMaskSpec, parseCuMaskSpec("0x", 72));
    try std.testing.expectError(error.InvalidCuMaskSpec, parseCuMaskSpec("0xZZ", 72));
    try std.testing.expectError(error.InvalidCuMaskSpec, parseCuMaskSpec("", 72));
    try std.testing.expectError(error.InvalidCuMaskSpec, parseCuMaskSpec("%", 72));
    try std.testing.expectError(error.InvalidCuMaskLength, parseCuMaskSpec("1", 0));
    try std.testing.expectError(error.InvalidCuMaskLength, validateRawCuMask(&.{}, 72));
    var too_many: [KFD_MAX_CU_MASK_WORDS + 1]u32 = @splat(1);
    try std.testing.expectError(error.InvalidCuMaskLength, validateRawCuMask(&too_many, 0));
    try std.testing.expectError(error.EmptyCuMask, validateRawCuMask(&.{ 0, 0, 0 }, 72));
    try std.testing.expectError(error.CuMaskOutOfRange, validateRawCuMask(&.{ 0, 0, 0x100 }, 72));

    // DecodeQosMode parser & automatic topology-derived prefill CU mask (zero env vars).
    try std.testing.expectEqual(DecodeQosMode.auto, parseDecodeQosMode("auto").?);
    try std.testing.expectEqual(DecodeQosMode.on, parseDecodeQosMode("on").?);
    try std.testing.expectEqual(DecodeQosMode.on, parseDecodeQosMode("1").?);
    try std.testing.expectEqual(DecodeQosMode.off, parseDecodeQosMode("off").?);
    try std.testing.expectEqual(DecodeQosMode.off, parseDecodeQosMode("0").?);
    try std.testing.expect(parseDecodeQosMode("invalid") == null);

    try std.testing.expect(autoPrefillCuMask(72, .off) == null);
    try std.testing.expect(autoPrefillCuMask(12, .auto) == null); // small GPU stays unmasked in auto
    try std.testing.expectEqual(@as(u32, 9), autoPrefillCuMask(12, .on).?.popCount());
    try std.testing.expectEqual(@as(u32, 27), autoPrefillCuMask(36, .auto).?.popCount()); // gfx1011
    try std.testing.expectEqual(@as(u32, 30), autoPrefillCuMask(40, .auto).?.popCount()); // gfx1011
    try std.testing.expectEqual(@as(u32, 54), autoPrefillCuMask(72, .auto).?.popCount()); // gfx1030 V620
    try std.testing.expectEqual(@as(u32, 60), autoPrefillCuMask(80, .auto).?.popCount()); // gfx1030 RX6900XT
    try std.testing.expectEqual(@as(u32, 52), autoPrefillCuMask(70, .auto).?.popCount()); // gfx1100 W7800
    try std.testing.expectEqual(@as(u32, 72), autoPrefillCuMask(96, .auto).?.popCount()); // gfx1100 7900XTX

    // Generic queues keep baseline priority and remain unmasked across all modes.
    for ([_]DecodeQosMode{ .off, .auto, .on }) |mode| {
        const gh = resolveQueueQosPolicy(.high, false, false, mode);
        try std.testing.expect(!gh.is_realtime);
        try std.testing.expect(!gh.apply_auto_prefill_mask);
        const gn = resolveQueueQosPolicy(.normal, false, false, mode);
        try std.testing.expect(!gn.is_realtime);
        try std.testing.expect(!gn.apply_auto_prefill_mask);
    }
    // Dedicated decode/prefill queues opt into realtime priority and auto CU mask unless `.off`.
    try std.testing.expect(resolveQueueQosPolicy(.high, true, false, .auto).is_realtime);
    try std.testing.expect(resolveQueueQosPolicy(.high, true, false, .on).is_realtime);
    try std.testing.expect(!resolveQueueQosPolicy(.high, true, false, .off).is_realtime);
    try std.testing.expect(resolveQueueQosPolicy(.normal, false, true, .auto).apply_auto_prefill_mask);
    try std.testing.expect(resolveQueueQosPolicy(.normal, false, true, .on).apply_auto_prefill_mask);
    try std.testing.expect(!resolveQueueQosPolicy(.normal, false, true, .off).apply_auto_prefill_mask);
}

test "setCuMaskWithIoctl and realtime priority fallback ladder encode Linux KFD UAPI cleanly" {
    const MockIoctl = struct {
        ret: linux.E = .SUCCESS,
        fail_prio_above: u32 = 15,
        fail_prio_errno: linux.E = .PERM,
        calls: usize = 0,
        last_req: u32 = 0,
        last_qid: u32 = 0,
        last_num_bits: u32 = 0,
        last_w0: u32 = 0,
        last_w1: u32 = 0,
        last_prio: u32 = 0,

        fn ioctlFn(self: *@This(), req: u32, arg_ptr: usize) linux.E {
            self.calls += 1;
            self.last_req = req;
            if (req == IOC_SET_CU_MASK) {
                const args: *const KfdSetCuMaskArgs = @ptrFromInt(arg_ptr);
                self.last_qid = args.queue_id;
                self.last_num_bits = args.num_cu_mask;
                const words: [*]const u32 = @ptrFromInt(args.cu_mask_ptr);
                self.last_w0 = words[0];
                if (args.num_cu_mask >= 64) self.last_w1 = words[1];
                return self.ret;
            }
            if (req == IOC_CREATE_QUEUE) {
                const cq: *KfdCreateQueueArgs = @ptrFromInt(arg_ptr);
                self.last_prio = cq.queue_priority;
                if (cq.queue_priority > self.fail_prio_above) return self.fail_prio_errno;
                return self.ret;
            }
            return .INVAL;
        }
    };

    // Valid SET_CU_MASK on queue_id=0 (legal in KFD!) for 40-CU GPU (2 words -> 64 bits).
    var m_ok = MockIoctl{};
    const words = [_]u32{ 0xFFFF_FFFF, 0x0000_000F };
    try setCuMaskWithIoctl(&m_ok, MockIoctl.ioctlFn, 0, &words, 40);
    try std.testing.expectEqual(IOC_SET_CU_MASK, m_ok.last_req);
    try std.testing.expectEqual(@as(u32, 0), m_ok.last_qid);
    try std.testing.expectEqual(@as(u32, 64), m_ok.last_num_bits);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), m_ok.last_w0);
    try std.testing.expectEqual(@as(u32, 0x0000_000F), m_ok.last_w1);

    // Errno mappings
    var m_err = MockIoctl{ .ret = .PERM };
    try std.testing.expectError(error.PermissionDenied, setCuMaskWithIoctl(&m_err, MockIoctl.ioctlFn, 7, &words, 40));
    m_err.ret = .INVAL;
    try std.testing.expectError(error.InvalidArgument, setCuMaskWithIoctl(&m_err, MockIoctl.ioctlFn, 7, &words, 40));
    m_err.ret = @fromBackingInt(@intCast(524));
    try std.testing.expectError(error.Unsupported, setCuMaskWithIoctl(&m_err, MockIoctl.ioctlFn, 7, &words, 40));
    m_err.ret = .NODEV;
    try std.testing.expectError(error.IoctlFailed, setCuMaskWithIoctl(&m_err, MockIoctl.ioctlFn, 7, &words, 40));

    // Realtime priority ladder: 15 succeeds when permitted.
    var cq = KfdCreateQueueArgs{
        .ring_base_address = 0,
        .write_pointer_address = 0,
        .read_pointer_address = 0,
        .ring_size = 64,
        .gpu_id = 1,
        .queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
        .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
        .queue_priority = 0,
        .eop_buffer_address = 0,
        .eop_buffer_size = 0,
        .ctx_save_restore_address = 0,
        .ctx_save_restore_size = 0,
        .ctl_stack_size = 0,
    };
    var m_p15 = MockIoctl{ .fail_prio_above = 15 };
    try std.testing.expectEqual(KFD_QUEUE_PRIORITY_REALTIME, try createComputeQueueWithPriorityFallback(&m_p15, MockIoctl.ioctlFn, &cq, KFD_QUEUE_PRIORITY_REALTIME));
    try std.testing.expectEqual(@as(usize, 1), m_p15.calls);

    // Unprivileged kernel rejects 15 with EPERM -> falls back to 11.
    var m_p11 = MockIoctl{ .fail_prio_above = 11, .fail_prio_errno = .PERM };
    try std.testing.expectEqual(KFD_QUEUE_PRIORITY_HIGH, try createComputeQueueWithPriorityFallback(&m_p11, MockIoctl.ioctlFn, &cq, KFD_QUEUE_PRIORITY_REALTIME));
    try std.testing.expectEqual(@as(usize, 2), m_p11.calls);

    // Stricter kernel rejects 15 and 11 with EINVAL -> falls back to 7.
    var m_p7 = MockIoctl{ .fail_prio_above = 7, .fail_prio_errno = .INVAL };
    try std.testing.expectEqual(KFD_QUEUE_PRIORITY_MEDIUM, try createComputeQueueWithPriorityFallback(&m_p7, MockIoctl.ioctlFn, &cq, KFD_QUEUE_PRIORITY_REALTIME));
    try std.testing.expectEqual(@as(usize, 3), m_p7.calls);

    // Non-fallback error (ENOMEM) stops immediately on first call.
    var m_nomem = MockIoctl{ .fail_prio_above = 0, .fail_prio_errno = .NOMEM };
    try std.testing.expectError(error.IoctlFailed, createComputeQueueWithPriorityFallback(&m_nomem, MockIoctl.ioctlFn, &cq, KFD_QUEUE_PRIORITY_REALTIME));
    try std.testing.expectEqual(@as(usize, 1), m_nomem.calls);
}

test "mapKfdErrno preserves ENOMEM as OutOfMemory" {
    try std.testing.expectEqual(@as(?hal.Error, null), mapKfdErrno(.SUCCESS));
    try std.testing.expectEqual(@as(?hal.Error, error.OutOfMemory), mapKfdErrno(.NOMEM));
    try std.testing.expectEqual(@as(?hal.Error, error.IoctlFailed), mapKfdErrno(.INVAL));
}

test "buildBalancedCuMaskPair produces SE-balanced complementary masks across 36/40/70/72/80/96 CUs" {
    const configs = [_]struct { total_cus: u32, groups: u32 }{
        .{ .total_cus = 36, .groups = 4 },
        .{ .total_cus = 40, .groups = 4 },
        .{ .total_cus = 70, .groups = 4 },
        .{ .total_cus = 72, .groups = 8 },
        .{ .total_cus = 80, .groups = 4 },
        .{ .total_cus = 96, .groups = 6 },
        .{ .total_cus = 37, .groups = 4 }, // odd prime count
    };
    for (configs) |cfg| {
        const full = try CuMask.fromCount(cfg.total_cus, cfg.total_cus);
        for ([_]usize{ 1, 2, 4, 8, 12, 16 }) |n_dec| {
            const split = step_pipeline.computeCuMaskSplit(cfg.total_cus, n_dec, 512, .{});
            const pair = try dynamicCuMaskPair(cfg.total_cus, split, cfg.groups);
            try pair.decode.validate(cfg.total_cus);
            try pair.prefill.validate(cfg.total_cus);
            try std.testing.expectEqual(split.decode_cus, pair.decode.popCount());
            try std.testing.expectEqual(split.prefill_cus, pair.prefill.popCount());
            try std.testing.expect(pair.decode.isDisjointFrom(pair.prefill));
            try std.testing.expect(pair.decode.unionOf(pair.prefill).eql(full));
        }

        // Check per-group skew <= 1 across every valid decode_cus sample.
        const samples = [_]u32{ 1, cfg.total_cus / 4, cfg.total_cus / 2, (cfg.total_cus * 3) / 4, cfg.total_cus - 1 };
        for (samples) |dec_cus| {
            if (dec_cus == 0 or dec_cus >= cfg.total_cus) continue;
            const pair = try buildBalancedCuMaskPair(cfg.total_cus, dec_cus, cfg.groups);
            const g_base = cfg.total_cus / cfg.groups;
            const g_rem = cfg.total_cus % cfg.groups;
            var start: u32 = 0;
            var min_d: u32 = std.math.maxInt(u32);
            var max_d: u32 = 0;
            for (0..cfg.groups) |g| {
                const g_len = g_base + @as(u32, if (g < g_rem) 1 else 0);
                var cnt: u32 = 0;
                for (0..g_len) |i| {
                    const bit = start + @as(u32, @intCast(i));
                    if ((pair.decode.words[bit / 32] & (@as(u32, 1) << @intCast(bit % 32))) != 0) cnt += 1;
                }
                if (cnt < min_d) min_d = cnt;
                if (cnt > max_d) max_d = cnt;
                start += g_len;
            }
            try std.testing.expect(max_d - min_d <= 1);
        }
    }

    // Invalid bounds rejected cleanly.
    try std.testing.expectError(error.CuMaskOutOfRange, buildBalancedCuMaskPair(72, 0, 4));
    try std.testing.expectError(error.CuMaskOutOfRange, buildBalancedCuMaskPair(72, 72, 4));
    try std.testing.expectError(error.InvalidCuMaskLength, buildBalancedCuMaskPair(0, 1, 4));
}

test "setCuMaskCachedWithIoctl skips redundant ioctls and preserves cache on failure" {
    const Mock = struct {
        calls: usize = 0,
        ret: linux.E = .SUCCESS,
        fn ioctlFn(self: *@This(), req: u32, _: usize) linux.E {
            std.debug.assert(req == IOC_SET_CU_MASK);
            self.calls += 1;
            return self.ret;
        }
    };
    var m = Mock{};
    var cached: ?CuMask = null;
    const full72 = try CuMask.fromCount(72, 72);
    const pair1 = try buildBalancedCuMaskPair(72, 18, 4);
    const pair4 = try buildBalancedCuMaskPair(72, 30, 4);

    // Unmasked queue -> setting full72 is a zero-ioctl no-op.
    try std.testing.expect(!try setCuMaskCachedWithIoctl(&m, Mock.ioctlFn, 1, &cached, full72, 72));
    try std.testing.expectEqual(@as(usize, 0), m.calls);

    // Transition to mixed c=1 fires once.
    try std.testing.expect(try setCuMaskCachedWithIoctl(&m, Mock.ioctlFn, 1, &cached, pair1.decode, 72));
    try std.testing.expectEqual(@as(usize, 1), m.calls);

    // Repeating same mask is skipped (still 1 ioctl).
    try std.testing.expect(!try setCuMaskCachedWithIoctl(&m, Mock.ioctlFn, 1, &cached, pair1.decode, 72));
    try std.testing.expectEqual(@as(usize, 1), m.calls);

    // Failed ioctl does not overwrite cached mask.
    m.ret = .PERM;
    try std.testing.expectError(error.PermissionDenied, setCuMaskCachedWithIoctl(&m, Mock.ioctlFn, 1, &cached, pair4.decode, 72));
    try std.testing.expectEqual(@as(usize, 2), m.calls);
    try std.testing.expect(cached.?.eql(pair1.decode));

    // Retrying pair4 after clearing error succeeds and updates cache.
    m.ret = .SUCCESS;
    try std.testing.expect(try setCuMaskCachedWithIoctl(&m, Mock.ioctlFn, 1, &cached, pair4.decode, 72));
    try std.testing.expectEqual(@as(usize, 3), m.calls);
    try std.testing.expect(cached.?.eql(pair4.decode));

    // Returning to full unmasked fires once, then subsequent full is a no-op.
    try std.testing.expect(try setCuMaskCachedWithIoctl(&m, Mock.ioctlFn, 1, &cached, full72, 72));
    try std.testing.expectEqual(@as(usize, 4), m.calls);
    try std.testing.expect(!try setCuMaskCachedWithIoctl(&m, Mock.ioctlFn, 1, &cached, full72, 72));
    try std.testing.expectEqual(@as(usize, 4), m.calls);
}

test "dispatchDuplexPairWith isolates saturated SDMA0 from urgent SDMA1 and prioritizes H2D retry" {
    const Event = enum(u8) { try_h2d, try_d2h, block_h2d, block_d2h };
    const Mock = struct {
        events: [8]Event = undefined,
        n_events: usize = 0,
        try_h2d_err: ?(hal.Error || error{WouldBlock}) = null,
        try_d2h_err: ?(hal.Error || error{WouldBlock}) = null,
        block_h2d_err: ?hal.Error = null,
        block_d2h_err: ?hal.Error = null,

        fn record(self: *@This(), ev: Event) void {
            self.events[self.n_events] = ev;
            self.n_events += 1;
        }
        fn tryD2h(self: *@This(), _: DuplexTransfer) (hal.Error || error{WouldBlock})!void {
            self.record(.try_d2h);
            if (self.try_d2h_err) |e| return e;
        }
        fn tryH2d(self: *@This(), _: DuplexTransfer) (hal.Error || error{WouldBlock})!void {
            self.record(.try_h2d);
            if (self.try_h2d_err) |e| return e;
        }
        fn blockD2h(self: *@This(), _: DuplexTransfer) hal.Error!void {
            self.record(.block_d2h);
            if (self.block_d2h_err) |e| return e;
        }
        fn blockH2d(self: *@This(), _: DuplexTransfer) hal.Error!void {
            self.record(.block_h2d);
            if (self.block_h2d_err) |e| return e;
        }
    };
    const seg = [_]hal.SdmaCopySeg{.{ .dst_va = 0x1000, .src_va = 0x2000, .nbytes = 4096 }};
    const req = DuplexTransfer{ .segs = &seg };

    // 1. Saturated SDMA0 (WouldBlock) in non-blocking mode never stalls urgent SDMA1 H2D.
    var m1 = Mock{ .try_d2h_err = error.WouldBlock };
    const o1 = dispatchDuplexPairWith(&m1, Mock.tryD2h, Mock.tryH2d, Mock.blockD2h, Mock.blockH2d, true, req, req, false);
    try std.testing.expect(o1.full_duplex);
    try std.testing.expect(o1.h2d_submitted);
    try std.testing.expect(!o1.d2h_submitted);
    try std.testing.expect(o1.d2h_would_block);
    try std.testing.expect(!o1.h2d_would_block);
    try std.testing.expectEqualSlices(Event, &.{ .try_h2d, .try_d2h }, m1.events[0..m1.n_events]);

    // 2. Both lanes deferred -> Phase 2 retries urgent H2D (SDMA1) strictly before D2H (SDMA0).
    var m2 = Mock{ .try_d2h_err = error.WouldBlock, .try_h2d_err = error.WouldBlock };
    const o2 = dispatchDuplexPairWith(&m2, Mock.tryD2h, Mock.tryH2d, Mock.blockD2h, Mock.blockH2d, true, req, req, true);
    try std.testing.expect(o2.h2d_submitted and o2.d2h_submitted);
    try std.testing.expect(!o2.h2d_would_block and !o2.d2h_would_block);
    try std.testing.expectEqualSlices(Event, &.{ .try_h2d, .try_d2h, .block_h2d, .block_d2h }, m2.events[0..m2.n_events]);

    // 3. Fatal D2H error does not prevent urgent H2D submission.
    var m3 = Mock{ .try_d2h_err = error.Timeout };
    const o3 = dispatchDuplexPairWith(&m3, Mock.tryD2h, Mock.tryH2d, Mock.blockD2h, Mock.blockH2d, true, req, req, true);
    try std.testing.expect(o3.h2d_submitted);
    try std.testing.expect(!o3.d2h_submitted);
    try std.testing.expectEqual(@as(?hal.Error, error.Timeout), o3.d2h_err);
    try std.testing.expectEqual(@as(?hal.Error, null), o3.h2d_err);

    // 4. Single-sided H2D skips D2H completely.
    var m4 = Mock{};
    const o4 = dispatchDuplexPairWith(&m4, Mock.tryD2h, Mock.tryH2d, Mock.blockD2h, Mock.blockH2d, false, null, req, true);
    try std.testing.expect(o4.h2d_submitted and !o4.d2h_submitted);
    try std.testing.expectEqualSlices(Event, &.{.try_h2d}, m4.events[0..m4.n_events]);
}

test "applyDynamicCuMaskRegimeWith rolls back regime on 1st or 2nd ioctl failure and retries cleanly" {
    const Mock = struct {
        calls: usize = 0,
        fail_on_call: usize = 0,
        fail_errno: linux.E = .PERM,
        last_qids: [8]u32 = @splat(0),
        fn ioctlFn(self: *@This(), req: u32, arg_ptr: usize) linux.E {
            std.debug.assert(req == IOC_SET_CU_MASK);
            self.calls += 1;
            const args: *const KfdSetCuMaskArgs = @ptrFromInt(arg_ptr);
            if (self.calls <= self.last_qids.len) self.last_qids[self.calls - 1] = args.queue_id;
            if (self.fail_on_call != 0 and self.calls == self.fail_on_call) return self.fail_errno;
            return .SUCCESS;
        }
    };

    var regime: step_pipeline.CuMaskRegimeController = .{};
    var d_has = false;
    var d_cus: u32 = 0;
    var d_cached: ?CuMask = null;
    var d_upd: u64 = 0;
    var d_skip: u64 = 0;
    const dq = CuMaskQueueState{
        .queue_id = 10,
        .has_cu_mask = &d_has,
        .cu_mask_cus = &d_cus,
        .cu_mask_cached = &d_cached,
        .cu_mask_updates = &d_upd,
        .cu_mask_noop_skips = &d_skip,
    };

    var p_has = false;
    var p_cus: u32 = 0;
    var p_cached: ?CuMask = null;
    var p_upd: u64 = 0;
    var p_skip: u64 = 0;
    const pq = CuMaskQueueState{
        .queue_id = 20,
        .has_cu_mask = &p_has,
        .cu_mask_cus = &p_cus,
        .cu_mask_cached = &p_cached,
        .cu_mask_updates = &p_upd,
        .cu_mask_noop_skips = &p_skip,
    };

    // Seed baseline pure decode (full CUs -> zero ioctls).
    var pair_ids: ?[2]u32 = null;
    var m = Mock{};
    const u_init = try applyDynamicCuMaskRegimeWith(&m, Mock.ioctlFn, &regime, &pair_ids, 72, 8, dq, pq, 1, 0);
    try std.testing.expectEqual(step_pipeline.CuMaskRegime.pure_decode, u_init.split.regime);
    try std.testing.expectEqual(@as(?[2]u32, .{ 10, 20 }), pair_ids);
    try std.testing.expectEqual(@as(usize, 0), m.calls);
    const saved_after_init = regime;

    // 1. Inject failure on 1st ioctl (decode): regime must roll back completely.
    m.fail_on_call = 1;
    try std.testing.expectError(
        error.PermissionDenied,
        applyDynamicCuMaskRegimeWith(&m, Mock.ioctlFn, &regime, &pair_ids, 72, 8, dq, pq, 1, 512),
    );
    try std.testing.expectEqual(saved_after_init.current.?.regime, regime.current.?.regime);
    try std.testing.expectEqual(saved_after_init.transitions, regime.transitions);
    try std.testing.expect(d_cached == null and p_cached == null);
    try std.testing.expectEqual(@as(usize, 1), m.calls);

    // 2. Inject failure on 2nd ioctl (prefill) after 1st ioctl (decode) succeeds:
    //    regime rolls back so next retry re-attempts prefill while hitting decode cache!
    m.fail_on_call = 3; // call 2 = decode OK, call 3 = prefill FAIL
    try std.testing.expectError(
        error.PermissionDenied,
        applyDynamicCuMaskRegimeWith(&m, Mock.ioctlFn, &regime, &pair_ids, 72, 8, dq, pq, 1, 512),
    );
    try std.testing.expectEqual(saved_after_init.current.?.regime, regime.current.?.regime);
    try std.testing.expectEqual(saved_after_init.transitions, regime.transitions);
    try std.testing.expectEqual(@as(u32, 18), d_cached.?.popCount()); // matches hardware!
    try std.testing.expect(p_cached == null); // still old full mask on hardware!
    try std.testing.expectEqual(@as(u64, 1), d_upd);
    try std.testing.expectEqual(@as(u64, 0), p_upd);

    // 3. Retry with same (1, 512): decode hits cache (0 ioctls), only prefill ioctl runs,
    //    and controller commits mixed regime once both queues match target.
    m.fail_on_call = 0;
    const u_ok = try applyDynamicCuMaskRegimeWith(&m, Mock.ioctlFn, &regime, &pair_ids, 72, 8, dq, pq, 1, 512);
    try std.testing.expectEqual(step_pipeline.CuMaskRegime.mixed, u_ok.split.regime);
    try std.testing.expectEqual(step_pipeline.CuMaskRegime.mixed, regime.current.?.regime);
    try std.testing.expectEqual(@as(usize, 4), m.calls); // 1(dec fail) + 1(dec ok) + 1(pf fail) + 1(pf ok)
    try std.testing.expectEqual(@as(u32, 20), m.last_qids[3]); // only prefill retried on call 4
    try std.testing.expectEqual(@as(u32, 18), d_cached.?.popCount());
    try std.testing.expectEqual(@as(u32, 54), p_cached.?.popCount());
    try std.testing.expectEqual(@as(u64, 1), d_upd);
    try std.testing.expectEqual(@as(u64, 1), p_upd);
    try std.testing.expectEqual(@as(u64, 1), d_skip);

    // 4. Subsequent identical call is a strict 0-ioctl no-op.
    const u_noop = try applyDynamicCuMaskRegimeWith(&m, Mock.ioctlFn, &regime, &pair_ids, 72, 8, dq, pq, 1, 512);
    try std.testing.expect(!u_noop.anyMaskChanged());
    try std.testing.expectEqual(@as(usize, 4), m.calls);

    // 5. Destroy/recreate prefill queue (new queue_id=30, fresh unmasked cache) under same (1, 512):
    //    pair change resets controller, decode hits cache (0 ioctls), prefill gets re-applied!
    var p2_has = false;
    var p2_cus: u32 = 0;
    var p2_cached: ?CuMask = null;
    var p2_upd: u64 = 0;
    var p2_skip: u64 = 0;
    const pq2 = CuMaskQueueState{
        .queue_id = 30,
        .has_cu_mask = &p2_has,
        .cu_mask_cus = &p2_cus,
        .cu_mask_cached = &p2_cached,
        .cu_mask_updates = &p2_upd,
        .cu_mask_noop_skips = &p2_skip,
    };
    m.fail_on_call = 5; // fail applying mask to replacement queue 30
    try std.testing.expectError(
        error.PermissionDenied,
        applyDynamicCuMaskRegimeWith(&m, Mock.ioctlFn, &regime, &pair_ids, 72, 8, dq, pq2, 1, 512),
    );
    try std.testing.expectEqual(@as(?[2]u32, .{ 10, 20 }), pair_ids); // rolled back on failure
    try std.testing.expect(p2_cached == null);

    m.fail_on_call = 0;
    const u_reapply = try applyDynamicCuMaskRegimeWith(&m, Mock.ioctlFn, &regime, &pair_ids, 72, 8, dq, pq2, 1, 512);
    try std.testing.expect(u_reapply.anyMaskChanged());
    try std.testing.expectEqual(@as(?[2]u32, .{ 10, 30 }), pair_ids);
    try std.testing.expectEqual(@as(usize, 6), m.calls); // call 5 failed pf2, call 6 succeeded pf2; dq hit cache both times
    try std.testing.expectEqual(@as(u32, 30), m.last_qids[5]);
    try std.testing.expectEqual(@as(u32, 54), p2_cached.?.popCount());
    try std.testing.expectEqual(@as(u64, 1), p2_upd);
    try std.testing.expectEqual(@as(u64, 1), d_upd);
}

test "submitSdmaDuplexPairNonBlocking never locks self.mu or lazily opens SDMA lanes" {
    var kd: KfdAql = .{
        .allocator = std.testing.allocator,
        .kfd_fd = 1, // non-negative sentinel so lookup exercises lane-state logic
        .sdma_enabled = true,
        .num_devs = 1,
    };
    kd.devs[0].sdma_lanes = .{ .{}, .{} };

    // Hold self.mu to prove non-blocking path never attempts to acquire it.
    kd.mu.lock();
    defer kd.mu.unlock();

    // Unopened lanes return WouldBlock immediately without opening queues.
    try std.testing.expectError(error.WouldBlock, kd.getOpenSdmaSlotNonBlocking(0, .bulk));
    try std.testing.expectError(error.WouldBlock, kd.getOpenSdmaSlotNonBlocking(0, .prefetch));

    const seg = [_]hal.SdmaCopySeg{.{ .dst_va = 0x1000, .src_va = 0x2000, .nbytes = 4096 }};
    const req = DuplexTransfer{ .segs = &seg };
    const out = kd.submitSdmaDuplexPairNonBlocking(0, req, req);
    try std.testing.expect(!out.full_duplex);
    try std.testing.expect(!out.d2h_submitted and !out.h2d_submitted);
    try std.testing.expect(out.d2h_would_block and out.h2d_would_block);
    try std.testing.expectEqual(@as(?hal.Error, null), out.d2h_err);
    try std.testing.expectEqual(@as(?hal.Error, null), out.h2d_err);

    // If prefetch failed (tried=true, ok=false) and bulk is still unopened, prefetch propagates WouldBlock.
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.prefetch)].tried.store(true, .release);
    try std.testing.expectError(error.WouldBlock, kd.getOpenSdmaSlotNonBlocking(0, .prefetch));

    // If prefetch is unopened but bulk is already open & healthy, prefetch falls back to bulk immediately.
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.prefetch)].tried.store(false, .release);
    var dummy_ring: [4]u32 = @splat(0);
    var dummy_rptr: u64 = 0;
    var dummy_wptr: u64 = 0;
    var dummy_db: u64 = 0;
    var dummy_db_page: [4096]u8 align(4096) = @splat(0);
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.bulk)].q = .{
        .ring_buf = .{ .va = 0, .size = 0, .dev_idx = 0, .kind = .host_pinned, .handle = 0 },
        .ptrs_buf = .{ .va = 0, .size = 0, .dev_idx = 0, .kind = .host_pinned, .handle = 0 },
        .fin_sig = .{ .handle_va = 0, .dev_idx = 0, .host_ptr = null },
        .doorbell_page = &dummy_db_page,
        .ring = sdma.RingState.init(&dummy_ring, &dummy_rptr, &dummy_wptr, &dummy_db, null, 0),
        .poisoned = false,
    };
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.bulk)].ok.store(true, .release);
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.bulk)].tried.store(true, .release);
    const bulk_ptr = &kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.bulk)];
    try std.testing.expectEqual(bulk_ptr, (try kd.getOpenSdmaSlotNonBlocking(0, .prefetch)).?);

    // If prefetch is unopened and bulk is unavailable (failed), prefetch still reports WouldBlock.
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.bulk)].ok.store(false, .release);
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.bulk)].q = null;
    try std.testing.expectError(error.WouldBlock, kd.getOpenSdmaSlotNonBlocking(0, .prefetch));

    // If both lanes tried and unavailable, lookup returns null (unsupported) cleanly.
    kd.devs[0].sdma_lanes[@backingInt(hal.SdmaLane.prefetch)].tried.store(true, .release);
    try std.testing.expect((try kd.getOpenSdmaSlotNonBlocking(0, .bulk)) == null);
    try std.testing.expect((try kd.getOpenSdmaSlotNonBlocking(0, .prefetch)) == null);

    // Disabled SDMA returns null immediately without touching lane state.
    kd.sdma_enabled = false;
    try std.testing.expect((try kd.getOpenSdmaSlotNonBlocking(0, .bulk)) == null);
}

test "formatBlitFallbackPaths builds arch-qualified and flat blit_copy.hsaco paths" {
    var arch_buf: [512]u8 = undefined;
    var flat_buf: [512]u8 = undefined;
    const paths = formatBlitFallbackPaths("/opt/hix2/hsaco", "gfx1030", &arch_buf, &flat_buf).?;
    try std.testing.expectEqualStrings("/opt/hix2/hsaco/gfx1030/blit_copy.hsaco", paths.arch);
    try std.testing.expectEqualStrings("/opt/hix2/hsaco/blit_copy.hsaco", paths.flat);

    const long_dir: [520]u8 = @splat('a');
    try std.testing.expectEqual(@as(?@TypeOf(paths), null), formatBlitFallbackPaths(&long_dir, "gfx1030", &arch_buf, &flat_buf));
}

test "setHsacoDir stores owned copy and replaces previous path" {
    var kd = try KfdAql.create(std.testing.allocator);
    defer KfdAql.deinit(kd);
    var tmp_dir = [_]u8{ '/', 't', 'm', 'p', '/', 'a' };
    try kd.setHsacoDir(&tmp_dir);
    tmp_dir[5] = 'z';
    try std.testing.expectEqualStrings("/tmp/a", kd.hsaco_dir.?);
    try kd.setHsacoDir("/opt/hsaco");
    try std.testing.expectEqualStrings("/opt/hsaco", kd.hsaco_dir.?);
}

test "isUnifiedGttApu distinguishes APUs from discrete ReBAR GPUs and clamps to MemAvailable" {
    const gib: u64 = 1024 * 1024 * 1024;
    // gfx1036 APU: 2 GiB carveout, 46 GiB GTT, bank0 == 46 GiB -> true
    try std.testing.expect(isUnifiedGttApu(46 * gib, 2 * gib, 46 * gib));
    // Strix Halo APU: 512 MiB carveout, 96 GiB GTT, bank0 == 96 GiB -> true
    try std.testing.expect(isUnifiedGttApu(96 * gib, gib / 2, 96 * gib));
    // Discrete V620 with ReBAR ON: 30 GiB VRAM, 256 GiB GTT, bank0 == 30 GiB -> false
    try std.testing.expect(!isUnifiedGttApu(30 * gib, 30 * gib, 256 * gib));
    // Discrete V520: 8 GiB VRAM, 32 GiB GTT, bank0 == 8 GiB -> false
    try std.testing.expect(!isUnifiedGttApu(8 * gib, 8 * gib, 32 * gib));
    // APU with large BIOS carveout (vram >= gtt) -> stay on carveout (false)
    try std.testing.expect(!isUnifiedGttApu(64 * gib, 64 * gib, 32 * gib));
    // Missing sysfs -> conservatively false
    try std.testing.expect(!isUnifiedGttApu(46 * gib, null, 46 * gib));
    try std.testing.expect(!isUnifiedGttApu(46 * gib, 2 * gib, null));
    try std.testing.expect(!isUnifiedGttApu(0, 0, 46 * gib));

    // Clamp unified GTT pool to MemAvailable when tighter.
    try std.testing.expectEqual(46 * gib, effectiveApuGttBytes(46 * gib, 60 * gib));
    try std.testing.expectEqual(30 * gib, effectiveApuGttBytes(46 * gib, 30 * gib));
    try std.testing.expectEqual(46 * gib, effectiveApuGttBytes(46 * gib, null));
}
