const std = @import("std");
pub const aql_graph = @import("aql_graph.zig");
pub const arch_policy = @import("arch_policy.zig");
pub const hsaco_bundle = @import("hsaco_bundle.zig");
pub const AqlGraph = aql_graph.AqlGraph;
pub const PatchKind = aql_graph.PatchKind;
pub const PatchSlot = aql_graph.PatchSlot;
pub const FallbackOp = aql_graph.FallbackOp;
pub const RawAqlPacket = aql_graph.RawAqlPacket;
pub const VisionPlaneVas = aql_graph.VisionPlaneVas;
pub const DecodeDispatchMode = aql_graph.DecodeDispatchMode;
pub const GraphCaptureMode = aql_graph.GraphCaptureMode;
pub const ServeDecodePath = aql_graph.ServeDecodePath;
pub const GraphCaptureSink = aql_graph.GraphCaptureSink;

pub const DEFAULT_WAIT_TIMEOUT_NS: u64 = 10_000_000_000;

pub const CPU_GFX_TARGET: u32 = 0xFFFF_FFFF;
pub const METAL_GFX_TARGET: u32 = 0x4D54_4C34; // "MTL4"

pub const BackendKind = enum {
    kfd_aql,
    hip_thin,
    metal,
    cpu,
};

pub const MemKind = enum {
    device_cached,
    device_uncached,
    host_pinned,
    host_gpu_cached,
    host_vram_bar,
};

pub const QueuePriority = enum {
    normal,
    high,
};

pub const SdmaLane = enum(u32) {
    /// Engine 0: bulk KV streaming, host<->VRAM staging & paging.
    bulk = 0,
    /// Engine 1: MoE expert weight prefetch / staging.
    prefetch = 1,
};

pub const SdmaCopySeg = struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
};

pub const SdmaCopyOpts = struct {
    lane: SdmaLane = .bulk,
    yield_on_gate: bool = true,
};

pub const SdmaDuplexTransfer = struct {
    segs: []const SdmaCopySeg,
    wait_sigs: []const Signal = &.{},
    done_sig: ?*Signal = null,
    yield_on_gate: bool = true,
};

pub const SdmaDuplexPairOutcome = struct {
    full_duplex: bool,
    d2h_submitted: bool = false,
    h2d_submitted: bool = false,
    d2h_err: ?Error = null,
    h2d_err: ?Error = null,
};

pub const FenceScope = enum(u2) {
    none = 0,
    agent = 1,
    system = 2,
};

pub const MAX_AQL_CHAIN_M: u32 = 64;

pub const AQL_CHAIN_FLAG_NONE: u32 = 0;
pub const AQL_CHAIN_FLAG_WAIT: u32 = 1 << 0;
pub const AQL_CHAIN_FLAG_DONE: u32 = 1 << 1;

pub const AqlChainTicket = extern struct {
    counter_va: u64 = 0,
    wait_target: u64 = 0,
    flags: u32 = AQL_CHAIN_FLAG_NONE,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(AqlChainTicket) != 24) @compileError("AqlChainTicket must be 24 bytes");
}

pub const AqlChainDispatch = struct {
    /// Chain-wrapped `<kernel>_chain` accepting trailing `AqlChainTicket`
    /// after the kernel's normal `args` struct.
    chain_kernel: ?KernelDesc = null,
    /// Active token batch `M` for this dispatch (1..MAX_AQL_CHAIN_M to chain).
    m_tokens: u32 = 0,
};

pub const DispatchOpts = struct {
    barrier: bool = true,
    acquire: ?FenceScope = null,
    release: ?FenceScope = null,
    flush_doorbell: bool = false,
    suppress_doorbell: bool = false,
    aql_chain: ?AqlChainDispatch = null,
};

pub const ClockCounters = struct {
    gpu_clock: u64 = 0,
    cpu_clock: u64 = 0,
    system_clock: u64 = 0,
    system_freq: u64 = 0,
};

/// Hardware wall-clock rate for AQL `AmdSignal.start_ts` / `end_ts` timestamps on RDNA KFD
/// (verified via `AMDGPU_INFO_TIMESTAMP` and `gpu_clock_counter` on gfx1030). Do NOT use
/// `ClockCounters.system_freq`, which is the 1 GHz host monotonic clock (10x distortion).
pub const GPU_TICK_HZ: u64 = 100_000_000;

pub const SignalTimestamps = struct {
    start_ts: u64 = 0,
    end_ts: u64 = 0,
};

pub const PhaseSignalPatch = struct {
    pkt_idx: u32,
    signal: *Signal,
};

pub const KernelTraceEntry = struct {
    symbol_ptr: u64,
    sig: Signal,
};

pub const KernelTraceBuf = struct {
    sigs: []Signal,
    entries: []KernelTraceEntry,
    len: usize = 0,
};

pub const GpuBuf = struct {
    va: u64,
    size: u64,
    handle: u64,
    host_ptr: ?[*]u8,
    kind: MemKind,
    dev_idx: u32,
};

pub const ModuleHandle = struct {
    dev_idx: u32,
    idx: usize,
};

pub const KernelDesc = struct {
    module_idx: usize,
    symbol_ptr: u64,
    kernarg_size: u32,
    group_segment_size: u32,
    private_segment_size: u32,
    hidden_offset: ?u32,
    vgpr_count: u32 = 0,
    kd_vgprs: u32 = 0,
    sgpr_count: u32 = 0,
    wavefront_size: u32 = 32,
};

pub const QueueHandle = struct {
    dev_idx: u32,
    idx: usize,
};

pub const Signal = struct {
    handle_va: u64,
    host_ptr: ?*volatile i64,
    hip_event: ?*anyopaque = null,

    /// GPU VA of the signal's `value` word (`AmdSignal.value` at offset +8).
    pub fn valueVa(self: Signal) u64 {
        return if (self.handle_va != 0) self.handle_va + 8 else 0;
    }
};

pub const GpuInfo = struct {
    dev_idx: u32,
    gpu_id: u32,
    drm_render_minor: u32,
    simd_count: u32,
    gfx_target: u32,
    location_id: u32 = 0,
    vram_bytes: u64 = 0,
    simd_per_cu: u32 = 2,
    max_waves_per_simd: u32 = 16,
    lds_size_bytes: u32 = 64 * 1024,
    wave_size: u32 = 32,
};

pub const TopologyInfo = struct {
    backend: BackendKind,
    num_gpus: u32,
    gpus: [8]GpuInfo,
};

pub const Error = error{
    OpenFailed,
    IoctlFailed,
    MmapFailed,
    MlockFailed,
    InvalidGpu,
    OutOfMemory,
    InvalidElf,
    KernelNotFound,
    DynLibFailed,
    HipError,
    Timeout,
    Unsupported,
    OccupancyExceeded,
    EagerDecodeForbidden,
};

pub const DeviceHAL = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        initDevices: *const fn (ctx: *anyopaque, gpu_indices: []const u32) Error!TopologyInfo,
        deinit: *const fn (ctx: *anyopaque) void,
        allocMem: *const fn (ctx: *anyopaque, dev: u32, bytes: usize, kind: MemKind) Error!GpuBuf,
        importDmabuf: *const fn (ctx: *anyopaque, dev: u32, dmabuf_fd: i32, size: usize) Error!GpuBuf,
        freeMem: *const fn (ctx: *anyopaque, buf: GpuBuf) void,
        enablePeerAccess: *const fn (ctx: *anyopaque, src_dev: u32, dst_dev: u32, buf: GpuBuf) Error!u64,
        canAccessPeer: ?*const fn (ctx: *anyopaque, src_dev: u32, dst_dev: u32) bool = null,
        loadHsaco: *const fn (ctx: *anyopaque, dev: u32, elf_bytes: []const u8) Error!ModuleHandle,
        getKernel: *const fn (ctx: *anyopaque, mod: ModuleHandle, symbol: [:0]const u8) Error!KernelDesc,
        createQueue: *const fn (ctx: *anyopaque, dev: u32, priority: QueuePriority) Error!QueueHandle,
        destroyQueue: *const fn (ctx: *anyopaque, q: QueueHandle) void,
        submitKernel: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            k: KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            lds_bytes: u32,
            kernarg_bytes: []const u8,
            signal: ?*Signal,
        ) Error!void,
        submitKernelEx: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            k: KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            lds_bytes: u32,
            kernarg_bytes: []const u8,
            signal: ?*Signal,
            opts: DispatchOpts,
        ) Error!void,
        flushQueue: *const fn (ctx: *anyopaque, q: QueueHandle) void,
        submitBarrier: *const fn (ctx: *anyopaque, q: QueueHandle, deps: []const Signal, signal: ?*Signal) Error!void,
        submitBarrierEx: ?*const fn (ctx: *anyopaque, q: QueueHandle, deps: []const Signal, signal: ?*Signal, opts: DispatchOpts) Error!void = null,
        waitSignal: *const fn (ctx: *anyopaque, q: QueueHandle, sig: *Signal, timeout_ns: u64) Error!void,
        pollSignal: *const fn (ctx: *anyopaque, sig: *const Signal) bool,
        submitCopyAsync: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            dst_va: u64,
            src_va: u64,
            nbytes: usize,
            signal: ?*Signal,
        ) Error!void,
        submitCopyBatchAsync: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            descs_va: u64,
            count_va: u64,
            max_descs: u32,
            signal: ?*Signal,
        ) Error!void,
        copyH2D: *const fn (ctx: *anyopaque, buf: GpuBuf, offset: usize, src: []const u8) Error!void,
        copyD2H: *const fn (ctx: *anyopaque, dst: []u8, buf: GpuBuf, offset: usize) Error!void,
        allocSignal: *const fn (ctx: *anyopaque, dev: u32) Error!Signal,
        freeSignal: *const fn (ctx: *anyopaque, dev: u32, sig: Signal) void,
        simdCount: *const fn (ctx: *anyopaque, dev: u32) u32,
        gfxTarget: *const fn (ctx: *anyopaque, dev: u32) u32,
        gpuInfo: ?*const fn (ctx: *anyopaque, dev: u32) GpuInfo = null,
        beginGraphCapture: *const fn (ctx: *anyopaque, q: QueueHandle, graph: *AqlGraph) Error!void,
        endGraphCapture: *const fn (ctx: *anyopaque, q: QueueHandle) Error!void,
        isCapturingQueue: ?*const fn (ctx: *anyopaque, q: QueueHandle) bool = null,
        replayGraph: *const fn (ctx: *anyopaque, q: QueueHandle, graph: *const AqlGraph, signal: ?*Signal) Error!void,
        replayGraphPhases: ?*const fn (ctx: *anyopaque, q: QueueHandle, graph: *const AqlGraph, signal: ?*Signal, phase_patches: []const PhaseSignalPatch) Error!void = null,
        setQueueProfiling: ?*const fn (ctx: *anyopaque, q: QueueHandle, enable: bool) void = null,
        setQueueKernelTrace: ?*const fn (ctx: *anyopaque, q: QueueHandle, trace: ?*KernelTraceBuf) void = null,
        resolveKernelName: ?*const fn (ctx: *anyopaque, dev: u32, symbol_ptr: u64) []const u8 = null,
        getClockCounters: ?*const fn (ctx: *anyopaque, dev: u32) Error!ClockCounters = null,
        readSignalTs: ?*const fn (ctx: *anyopaque, sig: *const Signal) SignalTimestamps = null,
        openSmiEvents: ?*const fn (ctx: *anyopaque, dev: u32, mask: u64) Error!i32 = null,
        sdmaSupported: ?*const fn (ctx: *anyopaque, dev: u32, lane: SdmaLane) bool = null,
        submitSdmaCopyList: ?*const fn (
            ctx: *anyopaque,
            dev: u32,
            segs: []const SdmaCopySeg,
            wait_sigs: []const Signal,
            done_sig: ?*Signal,
            opts: SdmaCopyOpts,
        ) Error!void = null,
        submitSdmaDuplexPair: ?*const fn (
            ctx: *anyopaque,
            dev: u32,
            d2h: ?SdmaDuplexTransfer,
            h2d: ?SdmaDuplexTransfer,
        ) SdmaDuplexPairOutcome = null,
        /// Dynamically updates CU masks on dedicated decode/prefill queues from live
        /// `(n_dec, n_prefill)` step counts. Backends without hardware CU masking
        /// (Metal/CPU) leave this `null`, making `DeviceHAL.applyDynamicCuMaskRegime`
        /// a safe no-op returning `false`.
        applyDynamicCuMaskRegime: ?*const fn (
            ctx: *anyopaque,
            dev: u32,
            decode_q: QueueHandle,
            prefill_q: QueueHandle,
            n_dec: usize,
            n_prefill: usize,
        ) Error!bool = null,
        linkHold: ?*const fn (ctx: *anyopaque, q: QueueHandle, hold: bool) Error!void = null,
        linkGateSignal: ?*const fn (ctx: *anyopaque, dev: u32) ?Signal = null,
    };

    pub fn initDevices(self: DeviceHAL, gpu_indices: []const u32) Error!TopologyInfo {
        return self.vtable.initDevices(self.ctx, gpu_indices);
    }
    pub fn deinit(self: DeviceHAL) void {
        self.vtable.deinit(self.ctx);
    }
    pub fn allocMem(self: DeviceHAL, dev: u32, bytes: usize, kind: MemKind) Error!GpuBuf {
        return self.vtable.allocMem(self.ctx, dev, bytes, kind);
    }
    pub fn importDmabuf(self: DeviceHAL, dev: u32, dmabuf_fd: i32, size: usize) Error!GpuBuf {
        return self.vtable.importDmabuf(self.ctx, dev, dmabuf_fd, size);
    }
    pub fn freeMem(self: DeviceHAL, buf: GpuBuf) void {
        self.vtable.freeMem(self.ctx, buf);
    }
    pub fn enablePeerAccess(self: DeviceHAL, src_dev: u32, dst_dev: u32, buf: GpuBuf) Error!u64 {
        return self.vtable.enablePeerAccess(self.ctx, src_dev, dst_dev, buf);
    }
    pub fn canAccessPeer(self: DeviceHAL, src_dev: u32, dst_dev: u32) bool {
        if (self.vtable.canAccessPeer) |f| return f(self.ctx, src_dev, dst_dev);
        return true;
    }
    pub fn loadHsaco(self: DeviceHAL, dev: u32, elf_bytes: []const u8) Error!ModuleHandle {
        return self.vtable.loadHsaco(self.ctx, dev, elf_bytes);
    }
    pub fn loadHsacoFile(
        self: DeviceHAL,
        allocator: std.mem.Allocator,
        io: std.Io,
        dev: u32,
        hsaco_dir: []const u8,
        filename: []const u8,
    ) !ModuleHandle {
        var path_buf: [512]u8 = undefined;
        const gfx = self.gfxTarget(dev);
        if (gfx == CPU_GFX_TARGET) {
            return try self.loadHsaco(dev, &.{});
        }
        if (std.mem.eql(u8, hsaco_dir, hsaco_bundle.EMBEDDED_SENTINEL)) {
            if (gfx == 0) return error.FileNotFound;
            var arch_buf: [16]u8 = undefined;
            const arch = formatGfxArch(gfx, &arch_buf);
            var name_buf: [256]u8 = undefined;
            const eff_name = if (gfx == METAL_GFX_TARGET and std.mem.endsWith(u8, filename, ".hsaco")) blk_m: {
                const stem = filename[0 .. filename.len - ".hsaco".len];
                break :blk_m try std.fmt.bufPrint(&name_buf, "{s}.metallib", .{stem});
            } else filename;
            const elf = try hsaco_bundle.lookupEmbedded(arch, eff_name);
            return try self.loadHsaco(dev, elf);
        }
        const elf = blk_read: {
            var name_buf: [256]u8 = undefined;
            const eff_name = if (gfx == METAL_GFX_TARGET and std.mem.endsWith(u8, filename, ".hsaco")) blk_m: {
                const stem = filename[0 .. filename.len - ".hsaco".len];
                break :blk_m try std.fmt.bufPrint(&name_buf, "{s}.metallib", .{stem});
            } else filename;
            if (gfx != 0) {
                var arch_buf: [16]u8 = undefined;
                const arch = formatGfxArch(gfx, &arch_buf);
                const arch_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}/{s}", .{ hsaco_dir, arch, eff_name });
                if (std.Io.Dir.cwd().readFileAlloc(io, arch_path, allocator, .limited(64 * 1024 * 1024))) |bytes| {
                    break :blk_read bytes;
                } else |err| switch (err) {
                    error.FileNotFound => {},
                    else => return err,
                }
            }
            const flat_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ hsaco_dir, eff_name });
            break :blk_read try std.Io.Dir.cwd().readFileAlloc(io, flat_path, allocator, .limited(64 * 1024 * 1024));
        };
        defer allocator.free(elf);
        return try self.loadHsaco(dev, elf);
    }
    pub fn getKernel(self: DeviceHAL, mod: ModuleHandle, symbol: [:0]const u8) Error!KernelDesc {
        return self.vtable.getKernel(self.ctx, mod, symbol);
    }
    pub fn createQueue(self: DeviceHAL, dev: u32, priority: QueuePriority) Error!QueueHandle {
        return self.vtable.createQueue(self.ctx, dev, priority);
    }
    pub fn destroyQueue(self: DeviceHAL, q: QueueHandle) void {
        self.vtable.destroyQueue(self.ctx, q);
    }
    pub fn submitKernel(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*Signal,
    ) Error!void {
        return self.vtable.submitKernel(self.ctx, q, k, grid, block, lds_bytes, kernarg_bytes, signal);
    }
    pub fn submitKernelEx(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*Signal,
        opts: DispatchOpts,
    ) Error!void {
        return self.vtable.submitKernelEx(self.ctx, q, k, grid, block, lds_bytes, kernarg_bytes, signal, opts);
    }
    pub fn launch(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid_x: u32,
        block_x: u32,
        args: anytype,
        signal: ?*Signal,
    ) Error!void {
        return self.submitKernel(q, k, .{ grid_x, 1, 1 }, .{ block_x, 1, 1 }, 0, std.mem.asBytes(&args), signal);
    }
    pub fn launchEx(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        args: anytype,
        signal: ?*Signal,
        opts: DispatchOpts,
    ) Error!void {
        return self.submitKernelEx(q, k, grid, block, lds_bytes, std.mem.asBytes(&args), signal, opts);
    }
    pub fn launchAndWait(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        args: anytype,
        sig: *Signal,
        timeout_ns: u64,
    ) Error!void {
        try self.submitKernel(q, k, grid, block, lds_bytes, std.mem.asBytes(&args), sig);
        return self.waitSignal(q, sig, timeout_ns);
    }
    pub fn flushQueue(self: DeviceHAL, q: QueueHandle) void {
        self.vtable.flushQueue(self.ctx, q);
    }
    pub fn submitBarrier(self: DeviceHAL, q: QueueHandle, deps: []const Signal, signal: ?*Signal) Error!void {
        return self.vtable.submitBarrier(self.ctx, q, deps, signal);
    }
    pub fn submitBarrierEx(self: DeviceHAL, q: QueueHandle, deps: []const Signal, signal: ?*Signal, opts: DispatchOpts) Error!void {
        if (self.vtable.submitBarrierEx) |f| {
            return f(self.ctx, q, deps, signal, opts);
        }
        return self.vtable.submitBarrier(self.ctx, q, deps, signal);
    }
    pub fn waitSignal(self: DeviceHAL, q: QueueHandle, sig: *Signal, timeout_ns: u64) Error!void {
        return self.vtable.waitSignal(self.ctx, q, sig, timeout_ns);
    }
    pub fn pollSignal(self: DeviceHAL, sig: *const Signal) bool {
        return self.vtable.pollSignal(self.ctx, sig);
    }
    pub fn submitCopyAsync(
        self: DeviceHAL,
        q: QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*Signal,
    ) Error!void {
        return self.vtable.submitCopyAsync(self.ctx, q, dst_va, src_va, nbytes, signal);
    }
    pub fn submitCopyBatchAsync(
        self: DeviceHAL,
        q: QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*Signal,
    ) Error!void {
        return self.vtable.submitCopyBatchAsync(self.ctx, q, descs_va, count_va, max_descs, signal);
    }
    pub fn copyH2D(self: DeviceHAL, buf: GpuBuf, offset: usize, src: []const u8) Error!void {
        return self.vtable.copyH2D(self.ctx, buf, offset, src);
    }
    pub fn copyD2H(self: DeviceHAL, dst: []u8, buf: GpuBuf, offset: usize) Error!void {
        return self.vtable.copyD2H(self.ctx, dst, buf, offset);
    }
    pub fn allocSignal(self: DeviceHAL, dev: u32) Error!Signal {
        return self.vtable.allocSignal(self.ctx, dev);
    }
    pub fn freeSignal(self: DeviceHAL, dev: u32, sig: Signal) void {
        self.vtable.freeSignal(self.ctx, dev, sig);
    }
    pub fn simdCount(self: DeviceHAL, dev: u32) u32 {
        return self.vtable.simdCount(self.ctx, dev);
    }
    pub fn gfxTarget(self: DeviceHAL, dev: u32) u32 {
        return self.vtable.gfxTarget(self.ctx, dev);
    }
    pub fn gpuInfo(self: DeviceHAL, dev: u32) GpuInfo {
        if (self.vtable.gpuInfo) |f| return f(self.ctx, dev);
        return .{
            .dev_idx = dev,
            .gpu_id = dev,
            .drm_render_minor = 0,
            .simd_count = self.simdCount(dev),
            .gfx_target = self.gfxTarget(dev),
        };
    }
    pub fn beginGraphCapture(self: DeviceHAL, q: QueueHandle, graph: *AqlGraph) Error!void {
        return self.vtable.beginGraphCapture(self.ctx, q, graph);
    }
    pub fn endGraphCapture(self: DeviceHAL, q: QueueHandle) Error!void {
        return self.vtable.endGraphCapture(self.ctx, q);
    }
    pub fn isCapturingQueue(self: DeviceHAL, q: QueueHandle) bool {
        if (self.vtable.isCapturingQueue) |f| return f(self.ctx, q);
        return false;
    }
    pub fn replayGraph(self: DeviceHAL, q: QueueHandle, graph: *const AqlGraph, signal: ?*Signal) Error!void {
        return self.vtable.replayGraph(self.ctx, q, graph, signal);
    }
    pub fn replayGraphPhases(
        self: DeviceHAL,
        q: QueueHandle,
        graph: *const AqlGraph,
        signal: ?*Signal,
        phase_patches: []const PhaseSignalPatch,
    ) Error!void {
        if (phase_patches.len > 0) {
            if (self.vtable.replayGraphPhases) |f| {
                return f(self.ctx, q, graph, signal, phase_patches);
            }
        }
        return self.vtable.replayGraph(self.ctx, q, graph, signal);
    }
    pub fn setQueueProfiling(self: DeviceHAL, q: QueueHandle, enable: bool) void {
        if (self.vtable.setQueueProfiling) |f| f(self.ctx, q, enable);
    }
    pub fn setQueueKernelTrace(self: DeviceHAL, q: QueueHandle, trace: ?*KernelTraceBuf) void {
        if (self.vtable.setQueueKernelTrace) |f| f(self.ctx, q, trace);
    }
    pub fn resolveKernelName(self: DeviceHAL, dev: u32, symbol_ptr: u64) []const u8 {
        if (self.vtable.resolveKernelName) |f| return f(self.ctx, dev, symbol_ptr);
        return "";
    }
    pub fn getClockCounters(self: DeviceHAL, dev: u32) Error!ClockCounters {
        if (self.vtable.getClockCounters) |f| return f(self.ctx, dev);
        return error.Unsupported;
    }
    pub fn readSignalTs(self: DeviceHAL, sig: *const Signal) SignalTimestamps {
        if (self.vtable.readSignalTs) |f| return f(self.ctx, sig);
        return .{};
    }
    pub fn openSmiEvents(self: DeviceHAL, dev: u32, mask: u64) Error!i32 {
        if (self.vtable.openSmiEvents) |f| return f(self.ctx, dev, mask);
        return error.Unsupported;
    }
    pub fn sdmaSupported(self: DeviceHAL, dev: u32, lane: SdmaLane) bool {
        if (self.vtable.sdmaSupported) |f| return f(self.ctx, dev, lane);
        return false;
    }
    pub fn submitSdmaCopyList(
        self: DeviceHAL,
        dev: u32,
        segs: []const SdmaCopySeg,
        wait_sigs: []const Signal,
        done_sig: ?*Signal,
        opts: SdmaCopyOpts,
    ) Error!void {
        if (self.vtable.submitSdmaCopyList) |f| {
            return f(self.ctx, dev, segs, wait_sigs, done_sig, opts);
        }
        return error.Unsupported;
    }
    pub fn submitSdmaCopy(
        self: DeviceHAL,
        dev: u32,
        dst_va: u64,
        src_va: u64,
        nbytes: u64,
        wait_sigs: []const Signal,
        done_sig: ?*Signal,
        opts: SdmaCopyOpts,
    ) Error!void {
        const seg = [_]SdmaCopySeg{.{ .dst_va = dst_va, .src_va = src_va, .nbytes = nbytes }};
        return self.submitSdmaCopyList(dev, &seg, wait_sigs, done_sig, opts);
    }
    /// Submits D2H (`.bulk`) and H2D (`.prefetch`) as a paired request through the backend
    /// when supported (two-phase non-blocking kick on `KfdAql`), or falls back sequentially
    /// to `submitSdmaCopyList` when the vtable hook is unset.
    pub fn submitSdmaDuplexPair(
        self: DeviceHAL,
        dev: u32,
        d2h: ?SdmaDuplexTransfer,
        h2d: ?SdmaDuplexTransfer,
    ) SdmaDuplexPairOutcome {
        if (self.vtable.submitSdmaDuplexPair) |f| {
            return f(self.ctx, dev, d2h, h2d);
        }
        var out: SdmaDuplexPairOutcome = .{ .full_duplex = false };
        if (d2h) |req| {
            if (self.submitSdmaCopyList(dev, req.segs, req.wait_sigs, req.done_sig, .{
                .lane = .bulk,
                .yield_on_gate = req.yield_on_gate,
            })) {
                out.d2h_submitted = true;
            } else |err| {
                out.d2h_err = err;
            }
        }
        if (h2d) |req| {
            if (self.submitSdmaCopyList(dev, req.segs, req.wait_sigs, req.done_sig, .{
                .lane = .prefetch,
                .yield_on_gate = req.yield_on_gate,
            })) {
                out.h2d_submitted = true;
            } else |err| {
                out.h2d_err = err;
            }
        }
        return out;
    }
    /// Dynamically updates CU masks on dedicated decode/prefill queues from live
    /// `(n_dec, n_prefill)` step counts when supported by the backend. Returns
    /// `true` when at least one queue mask transitioned, or `false` on no-op or
    /// unsupported backends (Metal/CPU).
    pub fn applyDynamicCuMaskRegime(
        self: DeviceHAL,
        dev: u32,
        decode_q: QueueHandle,
        prefill_q: QueueHandle,
        n_dec: usize,
        n_prefill: usize,
    ) Error!bool {
        if (self.vtable.applyDynamicCuMaskRegime) |f| {
            return f(self.ctx, dev, decode_q, prefill_q, n_dec, n_prefill);
        }
        return false;
    }
    pub fn linkHold(self: DeviceHAL, q: QueueHandle, hold: bool) Error!void {
        if (self.vtable.linkHold) |f| return f(self.ctx, q, hold);
    }
    pub fn linkGateSignal(self: DeviceHAL, dev: u32) ?Signal {
        if (self.vtable.linkGateSignal) |f| return f(self.ctx, dev);
        return null;
    }
};

pub fn drmIoc(comptime dir: u32, comptime nr: u8, comptime T: type) u32 {
    return (dir << 30) | (@as(u32, @sizeOf(T)) << 16) | (@as(u32, 'd') << 8) | nr;
}

pub fn drmIow(comptime nr: u8, comptime T: type) u32 {
    return drmIoc(1, nr, T);
}

pub fn drmIowr(comptime nr: u8, comptime T: type) u32 {
    return drmIoc(3, nr, T);
}

pub fn resolveMegaCtas(
    simd_count: u32,
    default_ctas: u32,
    max_ctas_cap: u32,
) u32 {
    const cu_count: u32 = if (simd_count > 0) @max(@as(u32, 1), simd_count / 2) else default_ctas;
    return @min(cu_count, max_ctas_cap);
}

pub const VgprFileSpec = struct {
    pool_per_simd: u32,
    granule: u32,
};

/// Return the SIMD VGPR file size and Wave32 allocation granule for `gfx_target`,
/// matching `kernels/check_isa.py:vgpr_file_spec`.
pub fn vgprPoolAndGranularity(gfx_target: u32) VgprFileSpec {
    var buf: [16]u8 = undefined;
    const arch = formatGfxArch(gfx_target, &buf);
    if (std.mem.eql(u8, arch, "gfx1100") or
        std.mem.eql(u8, arch, "gfx1101") or
        std.mem.eql(u8, arch, "gfx1151"))
    {
        return .{ .pool_per_simd = 1536, .granule = 24 };
    }
    return .{ .pool_per_simd = 1024, .granule = 16 };
}

pub fn ldsAllocGranule(gfx_target: u32) u32 {
    if (gfx_target >= 100000 and gfx_target < 100300) return 512;
    return 1024;
}

/// Compute the maximum number of CTAs of `kernel` (launched with `block_threads`
/// and `lds_bytes` dynamic LDS) that can execute simultaneously on `gpu`.
pub fn maxResidentCtasForKernel(
    gpu: GpuInfo,
    block_threads: u32,
    lds_bytes: u32,
    kernel: KernelDesc,
) u32 {
    const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
    const cu_count = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
    const wave_sz = @max(@as(u32, 1), if (kernel.wavefront_size > 0) kernel.wavefront_size else gpu.wave_size);
    const waves_per_cta = @max(@as(u32, 1), (block_threads + wave_sz - 1) / wave_sz);
    const max_waves_per_cu = simd_per_cu * @max(@as(u32, 1), gpu.max_waves_per_simd);
    const ctas_by_waves = max_waves_per_cu / waves_per_cta;

    const eff_lds = @max(lds_bytes, kernel.group_segment_size);
    const lds_per_cu = if (gpu.lds_size_bytes > 0) gpu.lds_size_bytes else 64 * 1024;
    const lds_gran = ldsAllocGranule(gpu.gfx_target);
    const alloc_lds = if (eff_lds > 0) ((eff_lds + lds_gran - 1) / lds_gran) * lds_gran else 0;
    const ctas_by_lds = if (alloc_lds > 0) lds_per_cu / alloc_lds else ctas_by_waves;

    const eff_vgprs = if (kernel.vgpr_count > 0) kernel.vgpr_count else kernel.kd_vgprs;
    const ctas_by_vgpr = if (eff_vgprs > 0) blk_v: {
        const spec = vgprPoolAndGranularity(gpu.gfx_target);
        const aligned_vgprs = @max(spec.granule, ((eff_vgprs + spec.granule - 1) / spec.granule) * spec.granule);
        const waves_per_simd_vgpr = @min(@max(@as(u32, 1), gpu.max_waves_per_simd), spec.pool_per_simd / aligned_vgprs);
        break :blk_v (simd_per_cu * waves_per_simd_vgpr) / waves_per_cta;
    } else ctas_by_waves;

    const ctas_per_cu = @min(ctas_by_waves, @min(ctas_by_lds, ctas_by_vgpr));
    return cu_count * ctas_per_cu;
}

/// Fail closed with `error.OccupancyExceeded` if `mega_ctas` cannot reside
/// simultaneously on `gpu` (which would deadlock cross-CTA barrier sync).
pub fn checkMegakernelResidency(
    gpu: GpuInfo,
    mega_ctas: u32,
    block_threads: u32,
    lds_bytes: u32,
    kernel: KernelDesc,
) Error!u32 {
    if (mega_ctas == 0) return error.OccupancyExceeded;
    const max_res = maxResidentCtasForKernel(gpu, block_threads, lds_bytes, kernel);
    if (mega_ctas > max_res) {
        if (!@import("builtin").is_test) {
            std.log.err(
                "megakernel residency exceeded: requested {d} CTAs > max resident {d} CTAs " ++
                    "(simd={d} simd/cu={d} vgprs={d}/{d} lds={d}/{d}B block={d})",
                .{
                    mega_ctas,
                    max_res,
                    gpu.simd_count,
                    gpu.simd_per_cu,
                    kernel.vgpr_count,
                    kernel.kd_vgprs,
                    @max(lds_bytes, kernel.group_segment_size),
                    gpu.lds_size_bytes,
                    block_threads,
                },
            );
        }
        return error.OccupancyExceeded;
    }
    return max_res;
}

/// Convert an AMDGCN architecture name (`gfx<major><minor_hex><step_hex>`,
/// e.g. `"gfx1030"` -> `100300`, `"gfx1101"` -> `110001`) into the decimal
/// `gfx_target_version` exposed by KFD sysfs topology. Falls back to `100300`
/// on malformed input.
pub fn parseGfxTarget(arch: []const u8) u32 {
    if (!std.mem.startsWith(u8, arch, "gfx")) return 100300;
    const rest = arch[3..];
    if (rest.len < 3 or rest.len > 5) return 100300;
    const step = std.fmt.parseInt(u32, rest[rest.len - 1 ..], 16) catch return 100300;
    const minor = std.fmt.parseInt(u32, rest[rest.len - 2 .. rest.len - 1], 16) catch return 100300;
    const major = std.fmt.parseInt(u32, rest[0 .. rest.len - 2], 10) catch return 100300;
    return major * 10000 + minor * 100 + step;
}

/// Format a decimal KFD `gfx_target_version` (e.g. `100300`, `110000`) into
/// an AMDGCN arch string (`"gfx1030"`, `"gfx1100"`), inverse of `parseGfxTarget`.
pub fn formatGfxArch(gfx_target: u32, buf: *[16]u8) []const u8 {
    if (gfx_target == CPU_GFX_TARGET) return "cpu";
    if (gfx_target == METAL_GFX_TARGET) return "metal";
    const major = gfx_target / 10000;
    const minor = (gfx_target / 100) % 100;
    const step = gfx_target % 100;
    return std.fmt.bufPrint(buf, "gfx{d}{x}{x}", .{ major, minor, step }) catch "gfx1030";
}

test "parseGfxTarget" {
    try std.testing.expectEqual(@as(u32, 100100), parseGfxTarget("gfx1010"));
    try std.testing.expectEqual(@as(u32, 100101), parseGfxTarget("gfx1011"));
    try std.testing.expectEqual(@as(u32, 100102), parseGfxTarget("gfx1012"));
    try std.testing.expectEqual(@as(u32, 100300), parseGfxTarget("gfx1030"));
    try std.testing.expectEqual(@as(u32, 100301), parseGfxTarget("gfx1031"));
    try std.testing.expectEqual(@as(u32, 100302), parseGfxTarget("gfx1032"));
    try std.testing.expectEqual(@as(u32, 100303), parseGfxTarget("gfx1033"));
    try std.testing.expectEqual(@as(u32, 100304), parseGfxTarget("gfx1034"));
    try std.testing.expectEqual(@as(u32, 100305), parseGfxTarget("gfx1035"));
    try std.testing.expectEqual(@as(u32, 100306), parseGfxTarget("gfx1036"));
    try std.testing.expectEqual(@as(u32, 110000), parseGfxTarget("gfx1100"));
    try std.testing.expectEqual(@as(u32, 110001), parseGfxTarget("gfx1101"));
    try std.testing.expectEqual(@as(u32, 110002), parseGfxTarget("gfx1102"));
    try std.testing.expectEqual(@as(u32, 110003), parseGfxTarget("gfx1103"));
    try std.testing.expectEqual(@as(u32, 100300), parseGfxTarget("invalid"));
}

test "formatGfxArch" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("gfx1010", formatGfxArch(100100, &buf));
    try std.testing.expectEqualStrings("gfx1011", formatGfxArch(100101, &buf));
    try std.testing.expectEqualStrings("gfx1012", formatGfxArch(100102, &buf));
    try std.testing.expectEqualStrings("gfx1030", formatGfxArch(100300, &buf));
    try std.testing.expectEqualStrings("gfx1036", formatGfxArch(100306, &buf));
    try std.testing.expectEqualStrings("gfx1100", formatGfxArch(110000, &buf));
    try std.testing.expectEqualStrings("gfx1103", formatGfxArch(110003, &buf));
}

test "megakernel residency dynamic bounds" {
    const v620 = GpuInfo{
        .dev_idx = 0,
        .gpu_id = 1,
        .drm_render_minor = 128,
        .simd_count = 144,
        .gfx_target = 100300,
        .simd_per_cu = 2,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    const qwen_k = KernelDesc{
        .module_idx = 0,
        .symbol_ptr = 0,
        .kernarg_size = 16,
        .group_segment_size = 20 * 1024,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 128,
        .kd_vgprs = 128,
        .sgpr_count = 104,
        .wavefront_size = 32,
    };
    // 72 CUs * (2 * (1024 / 128) / 8 = 2 CTAs/CU) = 144 resident CTAs
    try std.testing.expectEqual(@as(u32, 144), try checkMegakernelResidency(v620, 72, 256, 0, qwen_k));
    try std.testing.expectEqual(@as(u32, 144), try checkMegakernelResidency(v620, 144, 256, 0, qwen_k));
    try std.testing.expectError(error.OccupancyExceeded, checkMegakernelResidency(v620, 145, 256, 0, qwen_k));
    try std.testing.expectError(error.OccupancyExceeded, checkMegakernelResidency(v620, 0, 256, 0, qwen_k));

    // High LDS (> 32 KiB) caps residency at 1 CTA/CU = 72 CTAs
    try std.testing.expectEqual(@as(u32, 72), try checkMegakernelResidency(v620, 72, 256, 40 * 1024, qwen_k));
    try std.testing.expectError(error.OccupancyExceeded, checkMegakernelResidency(v620, 73, 256, 40 * 1024, qwen_k));

    // Large-VGPR RDNA3 (96 CUs, 1536 VGPRs/SIMD, step 24): 144 VGPRs -> 10 waves/SIMD -> 2 CTAs/CU = 192 CTAs
    const xtx = GpuInfo{
        .dev_idx = 0,
        .gpu_id = 2,
        .drm_render_minor = 129,
        .simd_count = 192,
        .gfx_target = 110000,
        .simd_per_cu = 2,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    var r3_k = qwen_k;
    r3_k.vgpr_count = 144;
    try std.testing.expectEqual(@as(u32, 192), maxResidentCtasForKernel(xtx, 256, 0, r3_k));

    // RDNA1 (gfx1011: 36 CUs, 20 waves/simd, 512 B LDS granule)
    const v520 = GpuInfo{
        .dev_idx = 0,
        .gpu_id = 1,
        .drm_render_minor = 128,
        .simd_count = 72,
        .gfx_target = 100101,
        .simd_per_cu = 2,
        .max_waves_per_simd = 20,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    var r1_k = qwen_k;
    r1_k.vgpr_count = 48;
    r1_k.kd_vgprs = 48;
    r1_k.group_segment_size = 4608;
    // 4608 B aligns to 512 B (14 blocks/CU) on RDNA1 vs 1024 B (12 blocks/CU) on RDNA2.
    try std.testing.expectEqual(@as(u32, 36 * 5), maxResidentCtasForKernel(v520, 256, 0, r1_k));
    try std.testing.expectEqual(@as(u32, 36 * 14), maxResidentCtasForKernel(v520, 64, 0, r1_k));
    try std.testing.expectEqual(@as(u32, 72 * 12), maxResidentCtasForKernel(v620, 64, 0, r1_k));
}

test "DeviceHAL SDMA and link-gate vtable dispatch and defaults" {
    const Dummy = struct {
        fn uninit(_: *anyopaque, _: []const u32) Error!TopologyInfo {
            unreachable;
        }
        fn noop(_: *anyopaque) void {}
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: MemKind) Error!GpuBuf {
            unreachable;
        }
        fn imp(_: *anyopaque, _: u32, _: i32, _: usize) Error!GpuBuf {
            unreachable;
        }
        fn freeMem(_: *anyopaque, _: GpuBuf) void {}
        fn peer(_: *anyopaque, _: u32, _: u32, _: GpuBuf) Error!u64 {
            unreachable;
        }
        fn load(_: *anyopaque, _: u32, _: []const u8) Error!ModuleHandle {
            unreachable;
        }
        fn kern(_: *anyopaque, _: ModuleHandle, _: [:0]const u8) Error!KernelDesc {
            unreachable;
        }
        fn cq(_: *anyopaque, _: u32, _: QueuePriority) Error!QueueHandle {
            unreachable;
        }
        fn dq(_: *anyopaque, _: QueueHandle) void {}
        fn sk(_: *anyopaque, _: QueueHandle, _: KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*Signal) Error!void {}
        fn ske(_: *anyopaque, _: QueueHandle, _: KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*Signal, _: DispatchOpts) Error!void {}
        fn fq(_: *anyopaque, _: QueueHandle) void {}
        fn sb(_: *anyopaque, _: QueueHandle, _: []const Signal, _: ?*Signal) Error!void {}
        fn ws(_: *anyopaque, _: QueueHandle, _: *Signal, _: u64) Error!void {}
        fn ps(_: *anyopaque, _: *const Signal) bool {
            return true;
        }
        fn sca(_: *anyopaque, _: QueueHandle, _: u64, _: u64, _: usize, _: ?*Signal) Error!void {}
        fn scba(_: *anyopaque, _: QueueHandle, _: u64, _: u64, _: u32, _: ?*Signal) Error!void {}
        fn h2d(_: *anyopaque, _: GpuBuf, _: usize, _: []const u8) Error!void {}
        fn d2h(_: *anyopaque, _: []u8, _: GpuBuf, _: usize) Error!void {}
        fn asig(_: *anyopaque, _: u32) Error!Signal {
            unreachable;
        }
        fn fsig(_: *anyopaque, _: u32, _: Signal) void {}
        fn simd(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfx(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn bg(_: *anyopaque, _: QueueHandle, _: *AqlGraph) Error!void {}
        fn eg(_: *anyopaque, _: QueueHandle) Error!void {}
        fn rg(_: *anyopaque, _: QueueHandle, _: *const AqlGraph, _: ?*Signal) Error!void {}
    };

    const default_vt = DeviceHAL.VTable{
        .initDevices = Dummy.uninit,
        .deinit = Dummy.noop,
        .allocMem = Dummy.allocMem,
        .importDmabuf = Dummy.imp,
        .freeMem = Dummy.freeMem,
        .enablePeerAccess = Dummy.peer,
        .loadHsaco = Dummy.load,
        .getKernel = Dummy.kern,
        .createQueue = Dummy.cq,
        .destroyQueue = Dummy.dq,
        .submitKernel = Dummy.sk,
        .submitKernelEx = Dummy.ske,
        .flushQueue = Dummy.fq,
        .submitBarrier = Dummy.sb,
        .waitSignal = Dummy.ws,
        .pollSignal = Dummy.ps,
        .submitCopyAsync = Dummy.sca,
        .submitCopyBatchAsync = Dummy.scba,
        .copyH2D = Dummy.h2d,
        .copyD2H = Dummy.d2h,
        .allocSignal = Dummy.asig,
        .freeSignal = Dummy.fsig,
        .simdCount = Dummy.simd,
        .gfxTarget = Dummy.gfx,
        .beginGraphCapture = Dummy.bg,
        .endGraphCapture = Dummy.eg,
        .replayGraph = Dummy.rg,
    };
    var dummy_ctx: u8 = 0;
    const dev_default = DeviceHAL{ .ctx = &dummy_ctx, .vtable = &default_vt };
    try std.testing.expect(!dev_default.sdmaSupported(0, .bulk));
    try std.testing.expectEqual(@as(?Signal, null), dev_default.linkGateSignal(0));
    try dev_default.linkHold(.{ .dev_idx = 0, .idx = 0 }, true);
    try std.testing.expectError(
        error.Unsupported,
        dev_default.submitSdmaCopy(0, 0x2000, 0x1000, 64, &.{}, null, .{}),
    );

    const MockState = struct {
        gate_val: i64 = 1 << 62,
        last_lane: SdmaLane = .bulk,
        last_nbytes: u64 = 0,
        copy_calls: usize = 0,
        duplex_calls: usize = 0,
        hold_count: usize = 0,

        fn sdmaSupported(_: *anyopaque, _: u32, lane: SdmaLane) bool {
            return lane == .bulk or lane == .prefetch;
        }
        fn submitSdmaCopyList(ctx: *anyopaque, _: u32, segs: []const SdmaCopySeg, _: []const Signal, _: ?*Signal, opts: SdmaCopyOpts) Error!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.last_lane = opts.lane;
            st.last_nbytes = if (segs.len > 0) segs[0].nbytes else 0;
            st.copy_calls += 1;
        }
        fn submitSdmaDuplexPair(ctx: *anyopaque, _: u32, d2h: ?SdmaDuplexTransfer, h2d: ?SdmaDuplexTransfer) SdmaDuplexPairOutcome {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.duplex_calls += 1;
            return .{
                .full_duplex = (d2h != null and h2d != null),
                .d2h_submitted = d2h != null,
                .h2d_submitted = h2d != null,
            };
        }
        fn linkHold(ctx: *anyopaque, _: QueueHandle, hold: bool) Error!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (hold) {
                st.hold_count += 1;
                st.gate_val -= 1;
            } else {
                st.gate_val -= 1;
            }
        }
        fn linkGateSignal(ctx: *anyopaque, _: u32) ?Signal {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            return .{ .handle_va = 0x5000, .host_ptr = @ptrCast(&st.gate_val) };
        }
    };
    var mock = MockState{};
    var sdma_vt = default_vt;
    sdma_vt.sdmaSupported = MockState.sdmaSupported;
    sdma_vt.submitSdmaCopyList = MockState.submitSdmaCopyList;
    sdma_vt.linkHold = MockState.linkHold;
    sdma_vt.linkGateSignal = MockState.linkGateSignal;

    const dev_sdma = DeviceHAL{ .ctx = &mock, .vtable = &sdma_vt };
    try std.testing.expect(dev_sdma.sdmaSupported(0, .prefetch));
    try dev_sdma.submitSdmaCopy(0, 0x3000, 0x1000, 8192, &.{}, null, .{ .lane = .prefetch });
    try std.testing.expectEqual(SdmaLane.prefetch, mock.last_lane);
    try std.testing.expectEqual(@as(u64, 8192), mock.last_nbytes);

    // Fallback path (vtable hook unset) submits .bulk then .prefetch sequentially.
    const d2h_seg = [_]SdmaCopySeg{.{ .dst_va = 0x1000, .src_va = 0x2000, .nbytes = 4096 }};
    const h2d_seg = [_]SdmaCopySeg{.{ .dst_va = 0x3000, .src_va = 0x4000, .nbytes = 8192 }};
    const fb = dev_sdma.submitSdmaDuplexPair(0, .{ .segs = &d2h_seg }, .{ .segs = &h2d_seg });
    try std.testing.expect(!fb.full_duplex);
    try std.testing.expect(fb.d2h_submitted);
    try std.testing.expect(fb.h2d_submitted);
    try std.testing.expectEqual(@as(?Error, null), fb.d2h_err);
    try std.testing.expectEqual(@as(?Error, null), fb.h2d_err);
    try std.testing.expectEqual(@as(usize, 3), mock.copy_calls);
    try std.testing.expectEqual(SdmaLane.prefetch, mock.last_lane);

    // Backend vtable path routes directly to submitSdmaDuplexPair.
    sdma_vt.submitSdmaDuplexPair = MockState.submitSdmaDuplexPair;
    const dx = dev_sdma.submitSdmaDuplexPair(0, .{ .segs = &d2h_seg }, .{ .segs = &h2d_seg });
    try std.testing.expect(dx.full_duplex);
    try std.testing.expect(dx.d2h_submitted);
    try std.testing.expect(dx.h2d_submitted);
    try std.testing.expectEqual(@as(usize, 1), mock.duplex_calls);

    // Default vtable without CU masking leaves applyDynamicCuMaskRegime as a safe no-op.
    const q0 = QueueHandle{ .dev_idx = 0, .idx = 0 };
    const q1 = QueueHandle{ .dev_idx = 0, .idx = 1 };
    try std.testing.expect(!try dev_sdma.applyDynamicCuMaskRegime(0, q0, q1, 2, 128));

    // Backend vtable path routes directly to applyDynamicCuMaskRegime.
    const CuMaskMock = struct {
        fn apply(ctx: *anyopaque, _: u32, _: QueueHandle, _: QueueHandle, n_dec: usize, n_prefill: usize) Error!bool {
            const st: *MockState = @ptrCast(@alignCast(ctx));
            st.hold_count += 1;
            return n_dec > 0 and n_prefill > 0;
        }
    };
    sdma_vt.applyDynamicCuMaskRegime = CuMaskMock.apply;
    try std.testing.expect(try dev_sdma.applyDynamicCuMaskRegime(0, q0, q1, 2, 128));
    try std.testing.expect(!try dev_sdma.applyDynamicCuMaskRegime(0, q0, q1, 2, 0));
    try std.testing.expectEqual(@as(usize, 2), mock.hold_count);
    mock.hold_count = 0;

    try dev_sdma.linkHold(.{ .dev_idx = 0, .idx = 0 }, true);
    try std.testing.expectEqual(@as(i64, (1 << 62) - 1), mock.gate_val);
    try std.testing.expectEqual(@as(usize, 1), mock.hold_count);
    try dev_sdma.linkHold(.{ .dev_idx = 0, .idx = 0 }, false);
    try std.testing.expectEqual(@as(i64, (1 << 62) - 2), mock.gate_val);
    try std.testing.expectEqual(@as(u64, 0x5008), dev_sdma.linkGateSignal(0).?.valueVa());
}

test "hsaco_bundle integration and loadHsacoFile embedded fallback" {
    _ = hsaco_bundle;
    const allocator = std.testing.allocator;
    const entries = [_]hsaco_bundle.Entry{
        .{ .arch = "gfx1030", .name = "demo.hsaco", .data = "FAKE_ELF_1030" },
        .{ .arch = "gfx1100", .name = "demo.hsaco", .data = "FAKE_ELF_1100" },
    };
    const packed_buf = try hsaco_bundle.encodeBundle(allocator, &entries, .zlib);
    defer allocator.free(packed_buf);
    hsaco_bundle.setEmbeddedBundle(packed_buf);
    defer hsaco_bundle.setEmbeddedBundle(&.{});

    const MockLoad = struct {
        seen: []const u8 = &.{},
        fn loadHsaco(ctx: *anyopaque, _: u32, elf: []const u8) Error!ModuleHandle {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.seen = elf;
            return .{ .dev_idx = 0, .idx = 1 };
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
    };
    var mock = MockLoad{};
    var vt = DeviceHAL.VTable{
        .initDevices = undefined,
        .deinit = undefined,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = MockLoad.loadHsaco,
        .getKernel = undefined,
        .createQueue = undefined,
        .destroyQueue = undefined,
        .submitKernel = undefined,
        .submitKernelEx = undefined,
        .flushQueue = undefined,
        .submitBarrier = undefined,
        .waitSignal = undefined,
        .pollSignal = undefined,
        .submitCopyAsync = undefined,
        .submitCopyBatchAsync = undefined,
        .copyH2D = undefined,
        .copyD2H = undefined,
        .allocSignal = undefined,
        .freeSignal = undefined,
        .simdCount = undefined,
        .gfxTarget = MockLoad.gfxTarget,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
    };
    const dev = DeviceHAL{ .ctx = &mock, .vtable = &vt };
    _ = try dev.loadHsacoFile(allocator, std.testing.io, 0, hsaco_bundle.EMBEDDED_SENTINEL, "demo.hsaco");
    try std.testing.expectEqualStrings("FAKE_ELF_1030", mock.seen);
    try std.testing.expectError(error.FileNotFound, dev.loadHsacoFile(allocator, std.testing.io, 0, hsaco_bundle.EMBEDDED_SENTINEL, "missing.hsaco"));
}
