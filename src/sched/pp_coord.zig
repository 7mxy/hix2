const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const p2p_pp = @import("../hal/p2p_pp.zig");
const pp_plan = @import("pp_plan.zig");
const backend_mod = @import("../model/backend.zig");
const model_config = @import("../loader/model_config.zig");
const api = @import("../server/openai_anthropic.zig");
const mm = @import("../server/multimodal_decode.zig");

pub const MAX_COORD_SEQS: usize = 64;
pub const MAX_PP_BATCH_DECODE: usize = 32;
const STAGE_QUEUE_CAP: usize = 64;
pub const MAX_PP_SPEC_DRAFT: usize = 7;

/// Single source of truth for per-model multi-stage PP (`--pp > 1`) capability gating.
/// Flip a model family to `true` only once its loader, layer loop, KV sizing, and stage
/// adapter are wired through `pp_plan` + `pp_coord`.
pub fn archSupportsPipelineParallel(arch: model_config.ModelArch) bool {
    return switch (arch) {
        .qwen4_moe, .mistral5, .muse_glimmer => true,
        else => false,
    };
}

/// Validate `TP * PP == gpus.len` and produce an optimal stage plan for any supported model.
pub fn validateAndPlan(
    total_layers: u32,
    tp_world: u32,
    pp_world: u32,
    gpus: []const u32,
    profile: pp_plan.LayerCostProfile,
    explicit_splits_csv: ?[]const u8,
) pp_plan.PlanError!pp_plan.StagePlan {
    const plan = try pp_plan.planStages(total_layers, tp_world, pp_world, gpus.len, profile, explicit_splits_csv);
    for (0..pp_world) |s| {
        _ = try plan.stageGpus(gpus, @intCast(s));
    }
    return plan;
}

/// Slice a global `TopologyInfo` into a stage-local topology `[0..dev_count)` starting at `dev_base`.
pub fn subTopology(topo: hal.TopologyInfo, dev_base: u32, dev_count: u32) hal.Error!hal.TopologyInfo {
    if (dev_count == 0 or dev_base > topo.num_gpus or dev_count > topo.num_gpus - dev_base) {
        return error.InvalidGpu;
    }
    var sub = hal.TopologyInfo{
        .backend = topo.backend,
        .num_gpus = dev_count,
        .gpus = @splat(std.mem.zeroes(hal.GpuInfo)),
    };
    for (0..dev_count) |i| {
        var gi = topo.gpus[dev_base + i];
        gi.dev_idx = @intCast(i);
        sub.gpus[i] = gi;
    }
    return sub;
}

/// Lightweight `DeviceHAL` view mapping stage-local GPU indices `[0..dev_count)` onto global
/// indices `[dev_base .. dev_base + dev_count)` of the shared parent HAL.
///
/// Lets every existing engine (`Qwen4Engine`, `TpGroup`, `PleWorker`, `MoeExpertPager`, etc.)
/// run on any PP stage slice without duplicating `dev_base` plumbing across model code.
/// `deinit` is a no-op because the caller owns `parent`.
pub const StageDeviceView = struct {
    parent: hal.DeviceHAL,
    dev_base: u32,
    dev_count: u32,
    vtable_storage: hal.DeviceHAL.VTable,

    pub fn init(parent: hal.DeviceHAL, dev_base: u32, dev_count: u32) hal.Error!StageDeviceView {
        if (dev_count == 0) return error.InvalidGpu;
        return .{
            .parent = parent,
            .dev_base = dev_base,
            .dev_count = dev_count,
            .vtable_storage = .{
                .initDevices = initDevices,
                .deinit = deinitNoop,
                .allocMem = allocMem,
                .importDmabuf = importDmabuf,
                .freeMem = freeMem,
                .enablePeerAccess = enablePeerAccess,
                .canAccessPeer = if (parent.vtable.canAccessPeer != null) canAccessPeer else null,
                .loadHsaco = loadHsaco,
                .getKernel = getKernel,
                .createQueue = createQueue,
                .destroyQueue = destroyQueue,
                .submitKernel = submitKernel,
                .submitKernelEx = submitKernelEx,
                .flushQueue = flushQueue,
                .submitBarrier = submitBarrier,
                .submitBarrierEx = if (parent.vtable.submitBarrierEx != null) submitBarrierEx else null,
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
                .gpuInfo = if (parent.vtable.gpuInfo != null) gpuInfo else null,
                .beginGraphCapture = beginGraphCapture,
                .endGraphCapture = endGraphCapture,
                .isCapturingQueue = if (parent.vtable.isCapturingQueue != null) isCapturingQueue else null,
                .replayGraph = replayGraph,
                .replayGraphPhases = if (parent.vtable.replayGraphPhases != null) replayGraphPhases else null,
                .setQueueProfiling = if (parent.vtable.setQueueProfiling != null) setQueueProfiling else null,
                .setQueueKernelTrace = if (parent.vtable.setQueueKernelTrace != null) setQueueKernelTrace else null,
                .resolveKernelName = if (parent.vtable.resolveKernelName != null) resolveKernelName else null,
                .getClockCounters = if (parent.vtable.getClockCounters != null) getClockCounters else null,
                .readSignalTs = if (parent.vtable.readSignalTs != null) readSignalTs else null,
                .openSmiEvents = if (parent.vtable.openSmiEvents != null) openSmiEvents else null,
                .sdmaSupported = if (parent.vtable.sdmaSupported != null) sdmaSupported else null,
                .submitSdmaCopyList = if (parent.vtable.submitSdmaCopyList != null) submitSdmaCopyList else null,
                .submitSdmaDuplexPair = if (parent.vtable.submitSdmaDuplexPair != null) submitSdmaDuplexPair else null,
                .createQueueForRole = if (parent.vtable.createQueueForRole != null) createQueueForRole else null,
                .setQueueCuMask = if (parent.vtable.setQueueCuMask != null) setQueueCuMask else null,
                .isQueueCuMaskRestricted = if (parent.vtable.isQueueCuMaskRestricted != null) isQueueCuMaskRestricted else null,
                .applyDynamicCuMaskRegime = if (parent.vtable.applyDynamicCuMaskRegime != null) applyDynamicCuMaskRegime else null,
                .linkHold = if (parent.vtable.linkHold != null) linkHold else null,
                .linkGateSignal = if (parent.vtable.linkGateSignal != null) linkGateSignal else null,
            },
        };
    }

    pub fn asHal(self: *StageDeviceView) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &self.vtable_storage };
    }

    fn selfOf(ctx: *anyopaque) *StageDeviceView {
        return @ptrCast(@alignCast(ctx));
    }
    fn mapDev(self: *const StageDeviceView, local_dev: u32) hal.Error!u32 {
        if (local_dev >= self.dev_count) return error.InvalidGpu;
        return self.dev_base + local_dev;
    }
    fn mapQ(self: *const StageDeviceView, q: hal.QueueHandle) hal.QueueHandle {
        return .{ .dev_idx = self.dev_base + q.dev_idx, .idx = q.idx };
    }
    fn unmapQ(self: *const StageDeviceView, q: hal.QueueHandle) hal.QueueHandle {
        return .{ .dev_idx = q.dev_idx - self.dev_base, .idx = q.idx };
    }
    fn mapBuf(self: *const StageDeviceView, buf: hal.GpuBuf) hal.GpuBuf {
        var b = buf;
        b.dev_idx = self.dev_base + buf.dev_idx;
        return b;
    }
    fn unmapBuf(self: *const StageDeviceView, buf: hal.GpuBuf) hal.GpuBuf {
        var b = buf;
        b.dev_idx = buf.dev_idx - self.dev_base;
        return b;
    }

    fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
        const self = selfOf(ctx);
        const full = try self.parent.initDevices(gpu_indices);
        return subTopology(full, 0, @min(self.dev_count, full.num_gpus));
    }
    fn deinitNoop(_: *anyopaque) void {}
    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = selfOf(ctx);
        const gdev = try self.mapDev(dev);
        return self.unmapBuf(try self.parent.allocMem(gdev, bytes, kind));
    }
    fn importDmabuf(ctx: *anyopaque, dev: u32, dmabuf_fd: i32, size: usize) hal.Error!hal.GpuBuf {
        const self = selfOf(ctx);
        const gdev = try self.mapDev(dev);
        return self.unmapBuf(try self.parent.importDmabuf(gdev, dmabuf_fd, size));
    }
    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        const self = selfOf(ctx);
        self.parent.freeMem(self.mapBuf(buf));
    }
    fn enablePeerAccess(ctx: *anyopaque, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!u64 {
        const self = selfOf(ctx);
        const gs = try self.mapDev(src_dev);
        const gd = try self.mapDev(dst_dev);
        return self.parent.enablePeerAccess(gs, gd, self.mapBuf(buf));
    }
    fn canAccessPeer(ctx: *anyopaque, src_dev: u32, dst_dev: u32) bool {
        const self = selfOf(ctx);
        if (src_dev >= self.dev_count or dst_dev >= self.dev_count) return false;
        return self.parent.canAccessPeer(self.dev_base + src_dev, self.dev_base + dst_dev);
    }
    fn loadHsaco(ctx: *anyopaque, dev: u32, elf_bytes: []const u8) hal.Error!hal.ModuleHandle {
        const self = selfOf(ctx);
        const gdev = try self.mapDev(dev);
        var m = try self.parent.loadHsaco(gdev, elf_bytes);
        m.dev_idx = dev;
        return m;
    }
    fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        const self = selfOf(ctx);
        var gm = mod;
        gm.dev_idx = self.dev_base + mod.dev_idx;
        return self.parent.getKernel(gm, symbol);
    }
    fn createQueue(ctx: *anyopaque, dev: u32, priority: hal.QueuePriority) hal.Error!hal.QueueHandle {
        const self = selfOf(ctx);
        const gdev = try self.mapDev(dev);
        return self.unmapQ(try self.parent.createQueue(gdev, priority));
    }
    fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = selfOf(ctx);
        self.parent.destroyQueue(self.mapQ(q));
    }
    fn submitKernel(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.submitKernel(self.mapQ(q), k, grid, block, lds_bytes, kernarg_bytes, signal);
    }
    fn submitKernelEx(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.submitKernelEx(self.mapQ(q), k, grid, block, lds_bytes, kernarg_bytes, signal, opts);
    }
    fn flushQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = selfOf(ctx);
        self.parent.flushQueue(self.mapQ(q));
    }
    fn submitBarrier(ctx: *anyopaque, q: hal.QueueHandle, deps: []const hal.Signal, signal: ?*hal.Signal) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.submitBarrier(self.mapQ(q), deps, signal);
    }
    fn submitBarrierEx(ctx: *anyopaque, q: hal.QueueHandle, deps: []const hal.Signal, signal: ?*hal.Signal, opts: hal.DispatchOpts) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.submitBarrierEx(self.mapQ(q), deps, signal, opts);
    }
    fn waitSignal(ctx: *anyopaque, q: hal.QueueHandle, sig: *hal.Signal, timeout_ns: u64) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.waitSignal(self.mapQ(q), sig, timeout_ns);
    }
    fn pollSignal(ctx: *anyopaque, sig: *const hal.Signal) bool {
        const self = selfOf(ctx);
        return self.parent.pollSignal(sig);
    }
    fn submitCopyAsync(ctx: *anyopaque, q: hal.QueueHandle, dst_va: u64, src_va: u64, nbytes: usize, signal: ?*hal.Signal) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.submitCopyAsync(self.mapQ(q), dst_va, src_va, nbytes, signal);
    }
    fn submitCopyBatchAsync(ctx: *anyopaque, q: hal.QueueHandle, descs_va: u64, count_va: u64, max_descs: u32, signal: ?*hal.Signal) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.submitCopyBatchAsync(self.mapQ(q), descs_va, count_va, max_descs, signal);
    }
    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.copyH2D(self.mapBuf(buf), offset, src);
    }
    fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.copyD2H(dst, self.mapBuf(buf), offset);
    }
    fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
        const self = selfOf(ctx);
        const gdev = try self.mapDev(dev);
        return self.parent.allocSignal(gdev);
    }
    fn freeSignal(ctx: *anyopaque, dev: u32, sig: hal.Signal) void {
        const self = selfOf(ctx);
        self.parent.freeSignal(self.dev_base + dev, sig);
    }
    fn simdCount(ctx: *anyopaque, dev: u32) u32 {
        const self = selfOf(ctx);
        return self.parent.simdCount(self.dev_base + dev);
    }
    fn gfxTarget(ctx: *anyopaque, dev: u32) u32 {
        const self = selfOf(ctx);
        return self.parent.gfxTarget(self.dev_base + dev);
    }
    fn gpuInfo(ctx: *anyopaque, dev: u32) hal.GpuInfo {
        const self = selfOf(ctx);
        var gi = self.parent.gpuInfo(self.dev_base + dev);
        gi.dev_idx = dev;
        return gi;
    }
    fn beginGraphCapture(ctx: *anyopaque, q: hal.QueueHandle, graph: *hal.AqlGraph) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.beginGraphCapture(self.mapQ(q), graph);
    }
    fn endGraphCapture(ctx: *anyopaque, q: hal.QueueHandle) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.endGraphCapture(self.mapQ(q));
    }
    fn isCapturingQueue(ctx: *anyopaque, q: hal.QueueHandle) bool {
        const self = selfOf(ctx);
        return self.parent.isCapturingQueue(self.mapQ(q));
    }
    fn replayGraph(ctx: *anyopaque, q: hal.QueueHandle, graph: *const hal.AqlGraph, signal: ?*hal.Signal) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.replayGraph(self.mapQ(q), graph, signal);
    }
    fn replayGraphPhases(ctx: *anyopaque, q: hal.QueueHandle, graph: *const hal.AqlGraph, signal: ?*hal.Signal, phase_patches: []const hal.PhaseSignalPatch) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.replayGraphPhases(self.mapQ(q), graph, signal, phase_patches);
    }
    fn setQueueProfiling(ctx: *anyopaque, q: hal.QueueHandle, enable: bool) void {
        const self = selfOf(ctx);
        self.parent.vtable.setQueueProfiling.?(self.parent.ctx, self.mapQ(q), enable);
    }
    fn setQueueKernelTrace(ctx: *anyopaque, q: hal.QueueHandle, trace: ?*hal.KernelTraceBuf) void {
        const self = selfOf(ctx);
        self.parent.vtable.setQueueKernelTrace.?(self.parent.ctx, self.mapQ(q), trace);
    }
    fn resolveKernelName(ctx: *anyopaque, dev: u32, symbol_ptr: u64) []const u8 {
        const self = selfOf(ctx);
        return self.parent.vtable.resolveKernelName.?(self.parent.ctx, self.dev_base + dev, symbol_ptr);
    }
    fn getClockCounters(ctx: *anyopaque, dev: u32) hal.Error!hal.ClockCounters {
        const self = selfOf(ctx);
        return self.parent.vtable.getClockCounters.?(self.parent.ctx, self.dev_base + dev);
    }
    fn readSignalTs(ctx: *anyopaque, sig: *const hal.Signal) hal.SignalTimestamps {
        const self = selfOf(ctx);
        return self.parent.readSignalTs(sig);
    }
    fn openSmiEvents(ctx: *anyopaque, dev: u32, mask: u64) hal.Error!i32 {
        const self = selfOf(ctx);
        return self.parent.vtable.openSmiEvents.?(self.parent.ctx, self.dev_base + dev, mask);
    }
    fn sdmaSupported(ctx: *anyopaque, dev: u32, lane: hal.SdmaLane) bool {
        const self = selfOf(ctx);
        return self.parent.vtable.sdmaSupported.?(self.parent.ctx, self.dev_base + dev, lane);
    }
    fn submitSdmaCopyList(ctx: *anyopaque, dev: u32, segs: []const hal.SdmaCopySeg, wait_sigs: []const hal.Signal, done_sig: ?*hal.Signal, opts: hal.SdmaCopyOpts) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.vtable.submitSdmaCopyList.?(self.parent.ctx, self.dev_base + dev, segs, wait_sigs, done_sig, opts);
    }
    fn submitSdmaDuplexPair(ctx: *anyopaque, dev: u32, d2h: ?hal.SdmaDuplexTransfer, h2d: ?hal.SdmaDuplexTransfer) hal.SdmaDuplexPairOutcome {
        const self = selfOf(ctx);
        return self.parent.vtable.submitSdmaDuplexPair.?(self.parent.ctx, self.dev_base + dev, d2h, h2d);
    }
    fn createQueueForRole(ctx: *anyopaque, dev: u32, role: hal.QueueRole, cu_mask_spec: ?[]const u8) hal.Error!hal.QueueHandle {
        const self = selfOf(ctx);
        const gdev = try self.mapDev(dev);
        return self.unmapQ(try self.parent.vtable.createQueueForRole.?(self.parent.ctx, gdev, role, cu_mask_spec));
    }
    fn setQueueCuMask(ctx: *anyopaque, q: hal.QueueHandle, mask_words: []const u32) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.vtable.setQueueCuMask.?(self.parent.ctx, self.mapQ(q), mask_words);
    }
    fn isQueueCuMaskRestricted(ctx: *anyopaque, q: hal.QueueHandle) bool {
        const self = selfOf(ctx);
        return self.parent.vtable.isQueueCuMaskRestricted.?(self.parent.ctx, self.mapQ(q));
    }
    fn applyDynamicCuMaskRegime(ctx: *anyopaque, dev: u32, decode_q: hal.QueueHandle, prefill_q: hal.QueueHandle, n_dec: usize, n_prefill: usize) hal.Error!bool {
        const self = selfOf(ctx);
        return self.parent.vtable.applyDynamicCuMaskRegime.?(self.parent.ctx, self.dev_base + dev, self.mapQ(decode_q), self.mapQ(prefill_q), n_dec, n_prefill);
    }
    fn linkHold(ctx: *anyopaque, q: hal.QueueHandle, hold: bool) hal.Error!void {
        const self = selfOf(ctx);
        return self.parent.vtable.linkHold.?(self.parent.ctx, self.mapQ(q), hold);
    }
    fn linkGateSignal(ctx: *anyopaque, dev: u32) ?hal.Signal {
        const self = selfOf(ctx);
        return self.parent.vtable.linkGateSignal.?(self.parent.ctx, self.dev_base + dev);
    }
};

/// Owns the inter-stage `StageChannel` mesh for a `TP=M x PP=N` pipeline:
/// `(pp_world - 1) * tp_world` forward activation channels plus optional
/// `token_return` channel from stage `PP-1` rank `0` back to stage `0` rank `0`.
pub const StageChannelMesh = struct {
    allocator: std.mem.Allocator,
    pp_world: u32,
    tp_world: u32,
    channels: []p2p_pp.StageChannel,
    transport_summary: p2p_pp.TransportKind,
    peer_mapped_all: bool,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        pp_world: u32,
        tp_world: u32,
        slot_bytes: usize,
        p2p_stage_kind: hal.MemKind,
        force_host_fallback: bool,
    ) !StageChannelMesh {
        if (pp_world < 2 or pp_world > pp_plan.MAX_PP_WORLD) return error.InvalidPpWorld;
        if (tp_world == 0 or tp_world > abi.HIX2_TP_MAX_WORLD) return error.InvalidTpWorld;

        // Load handoff kernels per participating producer GPU (real global dev_idx).
        const total_gpus: usize = @as(usize, pp_world) * @as(usize, tp_world);
        var kernels_by_dev = try allocator.alloc(p2p_pp.PpHandoffKernels, total_gpus);
        defer allocator.free(kernels_by_dev);
        for (0..total_gpus) |g| {
            kernels_by_dev[g] = try p2p_pp.PpHandoffKernels.load(allocator, io, device, @intCast(g), hsaco_dir);
        }

        const n_edges: usize = @as(usize, pp_world - 1) * @as(usize, tp_world);
        const channels = try allocator.alloc(p2p_pp.StageChannel, n_edges);
        errdefer allocator.free(channels);

        var inited: usize = 0;
        errdefer for (0..inited) |i| channels[i].deinit();

        var any_host = false;
        var all_peer_mapped = true;
        for (0..pp_world - 1) |s| {
            for (0..tp_world) |r| {
                const src_dev: u32 = @intCast(s * tp_world + r);
                const dst_dev: u32 = @intCast((s + 1) * tp_world + r);
                var ch = try p2p_pp.StageChannel.init(
                    device,
                    src_dev,
                    dst_dev,
                    @intCast(s),
                    @intCast(s + 1),
                    slot_bytes,
                    p2p_stage_kind,
                    kernels_by_dev[src_dev],
                    force_host_fallback,
                );
                // `wait_recv` executes on the consumer stage GPU (`dst_dev`), so it must
                // use the module loaded on `dst_dev` rather than `src_dev`.
                ch.wait_kernel = kernels_by_dev[dst_dev].wait_recv;
                if (ch.transport != .p2p_bar) any_host = true;
                if (!ch.peer_mapped) all_peer_mapped = false;
                channels[inited] = ch;
                inited += 1;
            }
        }

        return .{
            .allocator = allocator,
            .pp_world = pp_world,
            .tp_world = tp_world,
            .channels = channels,
            .transport_summary = if (any_host) .host_pinned else .p2p_bar,
            .peer_mapped_all = all_peer_mapped,
        };
    }

    pub fn deinit(self: *StageChannelMesh) void {
        for (self.channels) |*ch| ch.deinit();
        self.allocator.free(self.channels);
        self.* = undefined;
    }

    pub fn edgeChannel(self: *StageChannelMesh, src_stage: u32, tp_rank: u32) *p2p_pp.StageChannel {
        std.debug.assert(src_stage + 1 < self.pp_world);
        std.debug.assert(tp_rank < self.tp_world);
        const idx = @as(usize, src_stage) * @as(usize, self.tp_world) + @as(usize, tp_rank);
        return &self.channels[idx];
    }

    pub fn stageInChannels(self: *StageChannelMesh, stage_idx: u32) [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel {
        var out: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel = @splat(null);
        if (stage_idx == 0) return out;
        for (0..self.tp_world) |r| {
            out[r] = self.edgeChannel(stage_idx - 1, @intCast(r));
        }
        return out;
    }

    pub fn stageOutChannels(self: *StageChannelMesh, stage_idx: u32) [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel {
        var out: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel = @splat(null);
        if (stage_idx + 1 >= self.pp_world) return out;
        for (0..self.tp_world) |r| {
            out[r] = self.edgeChannel(stage_idx, @intCast(r));
        }
        return out;
    }

    /// Best-effort abort wake for all wait_recv channels so no peer GPU spins until
    /// hardware timeout during error propagation or shutdown. Writes a host-pinned
    /// wake word polled directly by `hix2_pp_wait_recv` (works on both `.p2p_bar`
    /// where `flag_buf` is device-only and `.host_pinned` fallback paths).
    pub fn abortAll(self: *StageChannelMesh, seq_hint: u32) void {
        const raw_wake: u32 = if (seq_hint == 0) 0x4000_0000 else seq_hint +% 0x4000_0000;
        const wake_val: u32 = if (raw_wake == 0) 1 else raw_wake;
        for (self.channels) |*ch| {
            if (ch.wait_wake_buf.host_ptr) |wake_hp| {
                for (0..abi.HIX2_PP_MAX_SLOTS) |slot| {
                    const abort_ptr: *u32 = @ptrCast(@alignCast(wake_hp + (32 + slot) * @sizeOf(u32)));
                    @atomicStore(u32, abort_ptr, wake_val, .release);
                }
            } else if (ch.flag_buf.host_ptr) |flag_hp| {
                for (0..abi.HIX2_PP_MAX_SLOTS) |slot| {
                    const fptr: *u32 = @ptrCast(@alignCast(flag_hp + slot * 64));
                    @atomicStore(u32, fptr, wake_val, .release);
                }
            }
        }
    }
};

/// Minimal model-agnostic adapter implemented by each pipeline-parallel stage engine.
pub const BatchDecodeItem = struct {
    req_id: u64 = 0,
    slot_idx: usize = 0,
    token: u32 = 0,
    pos_start: u32 = 0,
    sampling: api.SamplingParams = .{},
};

pub const StageHandle = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Execute one contiguous token chunk `[tokens]` starting at `pos_start` for `slot_idx`.
        /// Non-head stages return `null`. The final stage (`has_head`) returns the sampled token
        /// ID when `do_sample == true` and `null` otherwise.
        runStep: *const fn (
            ptr: *anyopaque,
            slot_idx: usize,
            tokens: []const u32,
            pos_start: u32,
            do_sample: bool,
            sampling: api.SamplingParams,
            pp_seq: u32,
        ) anyerror!?u32,
        /// Optional batched multi-slot decode hook (`items.len >= 2`, 1 token per slot).
        /// Writes sampled token IDs to `out_tokens[0..items.len]` on the final stage (`out_tokens.len == items.len`);
        /// non-final stages receive an empty `out_tokens` slice.
        runBatchStep: ?*const fn (
            ptr: *anyopaque,
            items: []const BatchDecodeItem,
            pp_seq: u32,
            out_tokens: []u32,
        ) anyerror!void = null,
        /// Per-stage cap on items accepted by `runBatchStep`.
        max_batch_decode: u32 = MAX_PP_BATCH_DECODE,
        resetSlot: *const fn (ptr: *anyopaque, slot_idx: usize) void,
        snapshotMetrics: *const fn (ptr: *anyopaque) api.EngineMetricsSnapshot,
        modelInfo: *const fn (ptr: *anyopaque) backend_mod.ModelInfo,
        deinit: *const fn (ptr: *anyopaque) void,
        /// Optional speculative draft hook (called on the final stage only).
        /// Returns number of draft tokens written to `out_drafts[0..max_draft]`.
        draftSpecTokens: ?*const fn (
            ptr: *anyopaque,
            slot_idx: usize,
            seed_tok: u32,
            pos_before: u32,
            max_draft: u32,
            out_drafts: []u32,
        ) anyerror!u32 = null,
        /// Optional banked speculative verify forward across all PP stages.
        /// Writes target argmax predictions into `out_preds[0..tokens.len]` on the final stage.
        runVerifyStep: ?*const fn (
            ptr: *anyopaque,
            slot_idx: usize,
            tokens: []const u32,
            pos_start: u32,
            base_bank: u8,
            pp_seq: u32,
            out_preds: []u32,
        ) anyerror!void = null,
        /// Optional commit/rollback hook called on every PP stage after acceptance count is decided.
        commitVerifyState: ?*const fn (
            ptr: *anyopaque,
            slot_idx: usize,
            pos_before: u32,
            n_accepted: u32,
            ver_n: u32,
            base_bank: u8,
            bonus_tok: u32,
            tokens: []const u32,
        ) anyerror!void = null,
    };

    pub fn draftSpecTokens(
        self: StageHandle,
        slot_idx: usize,
        seed_tok: u32,
        pos_before: u32,
        max_draft: u32,
        out_drafts: []u32,
    ) anyerror!u32 {
        const f = self.vtable.draftSpecTokens orelse return 0;
        return f(self.ptr, slot_idx, seed_tok, pos_before, max_draft, out_drafts);
    }

    pub fn runVerifyStep(
        self: StageHandle,
        slot_idx: usize,
        tokens: []const u32,
        pos_start: u32,
        base_bank: u8,
        pp_seq: u32,
        out_preds: []u32,
    ) anyerror!void {
        const f = self.vtable.runVerifyStep orelse return error.SpecVerifyNotSupported;
        return f(self.ptr, slot_idx, tokens, pos_start, base_bank, pp_seq, out_preds);
    }

    pub fn commitVerifyState(
        self: StageHandle,
        slot_idx: usize,
        pos_before: u32,
        n_accepted: u32,
        ver_n: u32,
        base_bank: u8,
        bonus_tok: u32,
        tokens: []const u32,
    ) anyerror!void {
        const f = self.vtable.commitVerifyState orelse return error.SpecVerifyNotSupported;
        return f(self.ptr, slot_idx, pos_before, n_accepted, ver_n, base_bank, bonus_tok, tokens);
    }

    pub fn runStep(
        self: StageHandle,
        slot_idx: usize,
        tokens: []const u32,
        pos_start: u32,
        do_sample: bool,
        sampling: api.SamplingParams,
        pp_seq: u32,
    ) anyerror!?u32 {
        return self.vtable.runStep(self.ptr, slot_idx, tokens, pos_start, do_sample, sampling, pp_seq);
    }

    pub fn runBatchStep(
        self: StageHandle,
        items: []const BatchDecodeItem,
        pp_seq: u32,
        out_tokens: []u32,
    ) anyerror!void {
        const f = self.vtable.runBatchStep orelse return error.BatchDecodeNotSupported;
        return f(self.ptr, items, pp_seq, out_tokens);
    }

    pub fn resetSlot(self: StageHandle, slot_idx: usize) void {
        self.vtable.resetSlot(self.ptr, slot_idx);
    }

    pub fn snapshotMetrics(self: StageHandle) api.EngineMetricsSnapshot {
        return self.vtable.snapshotMetrics(self.ptr);
    }

    pub fn modelInfo(self: StageHandle) backend_mod.ModelInfo {
        return self.vtable.modelInfo(self.ptr);
    }

    pub fn deinit(self: StageHandle) void {
        self.vtable.deinit(self.ptr);
    }
};

const StageCmd = struct {
    req_id: u64 = 0,
    slot_idx: usize = 0,
    tokens: []const u32 = &.{},
    decode_token: u32 = 0,
    pos_start: u32 = 0,
    do_sample: bool = false,
    sampling: api.SamplingParams = .{},
    pp_seq: u32 = 0,
    is_reset: bool = false,
    is_final_prefill: bool = false,
    is_decode: bool = false,
    is_batch_decode: bool = false,
    batch_len: usize = 0,
    is_verify: bool = false,
    is_commit_verify: bool = false,
    verify_base_bank: u8 = 0,
    verify_n_accepted: u32 = 0,
    verify_n: u32 = 0,
    verify_bonus_tok: u32 = 0,
};

const StageResult = struct {
    req_id: u64 = 0,
    slot_idx: usize = 0,
    token_id: u32 = 0,
    pp_seq: u32 = 0,
    is_final_prefill: bool = false,
    is_decode: bool = false,
    has_token: bool = false,
};

const StageQueue = struct {
    mu: std.Io.Mutex = .init,
    cv_nonempty: std.Io.Condition = .init,
    cv_nonfull: std.Io.Condition = .init,
    buf: [STAGE_QUEUE_CAP]StageCmd = undefined,
    head: usize = 0,
    tail: usize = 0,
    len: usize = 0,
    closed: bool = false,

    fn push(self: *StageQueue, io: std.Io, cmd: StageCmd, failed: *const std.atomic.Value(bool)) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (self.len == STAGE_QUEUE_CAP and !self.closed and !failed.load(.acquire)) {
            self.cv_nonfull.waitUncancelable(io, &self.mu);
        }
        if (self.closed or failed.load(.acquire)) return false;
        self.buf[self.tail] = cmd;
        self.tail = (self.tail + 1) % STAGE_QUEUE_CAP;
        self.len += 1;
        self.cv_nonempty.signal(io);
        return true;
    }

    fn pop(self: *StageQueue, io: std.Io, failed: *const std.atomic.Value(bool)) ?StageCmd {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (self.len == 0 and !self.closed and !failed.load(.acquire)) {
            self.cv_nonempty.waitUncancelable(io, &self.mu);
        }
        if (self.len == 0 or self.closed or failed.load(.acquire)) return null;
        const cmd = self.buf[self.head];
        self.head = (self.head + 1) % STAGE_QUEUE_CAP;
        self.len -= 1;
        self.cv_nonfull.signal(io);
        return cmd;
    }

    fn close(self: *StageQueue, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.closed = true;
        self.cv_nonempty.broadcast(io);
        self.cv_nonfull.broadcast(io);
    }
};

const ActiveSlot = struct {
    in_use: bool = false,
    req_id: u64 = 0,
    prompt_tokens: []u32 = &.{},
    sampling: api.SamplingParams = .{},
    eos_override: ?u32 = null,
    pos: u32 = 0,
    prefill_cursor: u32 = 0,
    last_token: u32 = 0,
    generated: usize = 0,
    prefill_done: bool = false,
    prefill_dispatched: bool = false,
    decode_inflight: bool = false,
    canceled: bool = false,
    spec_base_bank: u8 = 0,
};

pub const DEFAULT_MIXED_MICRO_CHUNK: u32 = 512;

pub const CoordConfig = struct {
    max_chunk: u32 = p2p_pp.DEFAULT_MICRO_CHUNK,
    micro_chunk: u32 = 0,
    /// Optional cap on prefill micro-chunk size when at least one decode request is active (`0` = keep `micro_chunk`).
    mixed_micro_chunk: u32 = 0,
    max_active_seqs: usize = 1,
    owns_stages: bool = true,
    owns_mesh: bool = true,
    /// Maximum speculative draft tokens per PP verify step (`0` = disable PP spec verify).
    spec_verify_max_draft: u32 = 0,
    /// Ring size for banked speculative state commits across all PP stages.
    spec_verify_banks: u8 = 8,
};

/// Unified, model-agnostic multi-stage pipeline-parallel coordinator (`PP=N` & `TP=M x PP=N`).
///
/// Implements `backend_mod.EngineBackend` directly so `serveHttpWithModel` serves any
/// PP-capable model with overlapped micro-batch prefill (`MicroBatchScheduler`), double-buffer
/// backpressure (`HIX2_PP_MAX_SLOTS`), and fail-fast error propagation across all stage workers.
const WorkerCtx = struct {
    coord: *PpCoordinator,
    stage_idx: u32,
};

pub const PpCoordinator = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    plan: pp_plan.StagePlan,
    cfg: CoordConfig,
    stages: []StageHandle,
    mesh: ?*StageChannelMesh = null,

    queues: [pp_plan.MAX_PP_WORLD]StageQueue = @splat(.{}),
    threads: [pp_plan.MAX_PP_WORLD]?std.Thread = @splat(null),
    workers_started: usize = 0,

    // Completed work counter per stage (guards double-buffer slots `HIX2_PP_MAX_SLOTS`).
    stage_done_mu: std.Io.Mutex = .init,
    stage_done_cv: std.Io.Condition = .init,
    stage_done_seq: [pp_plan.MAX_PP_WORLD]u64 = @splat(0),

    // Results returned by final stage (`PP-1`) back to the coordinator main loop.
    res_mu: std.Io.Mutex = .init,
    res_cv: std.Io.Condition = .init,
    results: std.ArrayList(StageResult) = .empty,

    // Fail-fast error state shared across all stage worker threads.
    failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    stopping: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    err_mu: std.Io.Mutex = .init,
    first_error: ?anyerror = null,

    // Monotonic pp_seq counter (1..maxInt(u32), wraps skipping 0 to match Qwen4Engine).
    next_pp_seq: u32 = 1,
    total_dispatched: u64 = 0,

    // Request / slot tracking (accessed from coordinator owner thread).
    slots: []ActiveSlot = &.{},
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},
    total_prefill_tokens: u64 = 0,
    total_decode_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    prefill_rr_cursor: usize = 0,
    batch_decode_rr_cursor: usize = 0,
    worker_ctxs: [pp_plan.MAX_PP_WORLD]WorkerCtx = undefined,
    spec_verify_preds: [MAX_PP_SPEC_DRAFT + 1]u32 = @splat(0),
    spec_verify_tokens: [MAX_PP_SPEC_DRAFT + 1]u32 = @splat(0),
    spec_capable: bool = false,
    batch_decode_items: [MAX_COORD_SEQS]BatchDecodeItem = undefined,
    batch_decode_out: [MAX_COORD_SEQS]u32 = @splat(0),
    batch_decode_capable: bool = false,
    max_batch_decode: usize = MAX_PP_BATCH_DECODE,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        plan: pp_plan.StagePlan,
        stages_in: []const StageHandle,
        mesh: ?*StageChannelMesh,
        cfg: CoordConfig,
    ) !*PpCoordinator {
        if (plan.pp_world < 2 or plan.pp_world > pp_plan.MAX_PP_WORLD) return error.InvalidPpWorld;
        if (stages_in.len != plan.pp_world) return error.InvalidStageIndex;

        const max_seqs = @max(@as(usize, 1), @min(cfg.max_active_seqs, MAX_COORD_SEQS));
        const coord = try allocator.create(PpCoordinator);
        errdefer allocator.destroy(coord);

        const stages_owned = try allocator.dupe(StageHandle, stages_in);
        errdefer allocator.free(stages_owned);

        const last_stage = stages_owned[plan.pp_world - 1];
        var spec_ok = (cfg.spec_verify_max_draft > 0) and (last_stage.vtable.draftSpecTokens != null);
        if (spec_ok) {
            for (stages_owned) |sh| {
                if (sh.vtable.runVerifyStep == null or sh.vtable.commitVerifyState == null) {
                    spec_ok = false;
                    break;
                }
            }
        }
        var batch_ok = true;
        var min_batch_cap: usize = MAX_PP_BATCH_DECODE;
        for (stages_owned) |sh| {
            if (sh.vtable.runBatchStep == null) {
                batch_ok = false;
                break;
            }
            const cap: usize = @intCast(@min(sh.vtable.max_batch_decode, MAX_PP_BATCH_DECODE));
            if (cap < 2) {
                batch_ok = false;
                break;
            }
            min_batch_cap = @min(min_batch_cap, cap);
        }

        const slots = try allocator.alloc(ActiveSlot, max_seqs);
        errdefer allocator.free(slots);
        @memset(slots, .{});

        coord.* = .{
            .allocator = allocator,
            .io = io,
            .plan = plan,
            .cfg = .{
                .max_chunk = @max(@as(u32, 1), cfg.max_chunk),
                .micro_chunk = cfg.micro_chunk,
                .mixed_micro_chunk = cfg.mixed_micro_chunk,
                .max_active_seqs = max_seqs,
                .owns_stages = cfg.owns_stages,
                .owns_mesh = cfg.owns_mesh,
                .spec_verify_max_draft = cfg.spec_verify_max_draft,
                .spec_verify_banks = cfg.spec_verify_banks,
            },
            .stages = stages_owned,
            .mesh = mesh,
            .slots = slots,
            .spec_capable = spec_ok,
            .batch_decode_capable = batch_ok,
            .max_batch_decode = min_batch_cap,
        };
        errdefer coord.stopAndJoinWorkers();

        for (0..plan.pp_world) |s| {
            coord.worker_ctxs[s] = .{ .coord = coord, .stage_idx = @intCast(s) };
            coord.threads[s] = try std.Thread.spawn(.{}, workerMain, .{&coord.worker_ctxs[s]});
            coord.workers_started += 1;
        }
        return coord;
    }

    fn stopAndJoinWorkers(self: *PpCoordinator) void {
        self.stopping.store(true, .release);
        for (0..self.plan.pp_world) |s| {
            self.queues[s].close(self.io);
        }
        self.stage_done_mu.lockUncancelable(self.io);
        self.stage_done_cv.broadcast(self.io);
        self.stage_done_mu.unlock(self.io);
        self.res_mu.lockUncancelable(self.io);
        self.res_cv.broadcast(self.io);
        self.res_mu.unlock(self.io);
        if (self.mesh) |m| {
            m.abortAll(@atomicLoad(u32, &self.next_pp_seq, .acquire));
        }
        for (0..self.workers_started) |s| {
            if (self.threads[s]) |t| {
                t.join();
                self.threads[s] = null;
            }
        }
        self.workers_started = 0;
    }

    pub fn deinit(self: *PpCoordinator) void {
        self.stopAndJoinWorkers();
        for (self.slots) |*sl| {
            if (sl.prompt_tokens.len > 0) {
                self.allocator.free(sl.prompt_tokens);
                sl.prompt_tokens = &.{};
            }
        }
        self.allocator.free(self.slots);
        self.deltas.deinit(self.allocator);
        self.results.deinit(self.allocator);
        if (self.cfg.owns_stages) {
            for (self.stages) |st| st.deinit();
        }
        self.allocator.free(self.stages);
        if (self.cfg.owns_mesh) {
            if (self.mesh) |m| {
                m.deinit();
                self.allocator.destroy(m);
            }
        }
        self.allocator.destroy(self);
    }

    fn recordError(self: *PpCoordinator, err: anyerror) void {
        self.err_mu.lockUncancelable(self.io);
        if (self.first_error == null) self.first_error = err;
        self.err_mu.unlock(self.io);
        self.failed.store(true, .release);
        for (0..self.plan.pp_world) |s| {
            self.queues[s].close(self.io);
        }
        self.stage_done_mu.lockUncancelable(self.io);
        self.stage_done_cv.broadcast(self.io);
        self.stage_done_mu.unlock(self.io);
        self.res_mu.lockUncancelable(self.io);
        self.res_cv.broadcast(self.io);
        self.res_mu.unlock(self.io);
        if (self.mesh) |m| {
            m.abortAll(@atomicLoad(u32, &self.next_pp_seq, .acquire));
        }
    }

    fn checkError(self: *PpCoordinator) anyerror!void {
        if (!self.failed.load(.acquire)) return;
        self.err_mu.lockUncancelable(self.io);
        const e = self.first_error orelse error.PipelineFailed;
        self.err_mu.unlock(self.io);
        return e;
    }

    fn allocPpSeq(self: *PpCoordinator) u32 {
        const raw = @atomicLoad(u32, &self.next_pp_seq, .acquire);
        const cur = if (raw == 0) 1 else raw;
        // Skip seq 0 (sentinel) and preserve even/odd slot parity across wrap
        // (0xFFFFFFFF is odd -> slot 1, so next wraps to 2 -> slot 0).
        const next: u32 = if (cur == std.math.maxInt(u32)) 2 else cur + 1;
        @atomicStore(u32, &self.next_pp_seq, next, .release);
        return cur;
    }

    fn workerMain(ctx: *WorkerCtx) void {
        const self = ctx.coord;
        const s = ctx.stage_idx;
        const stage = self.stages[s];
        const is_last = (s + 1 == self.plan.pp_world);

        while (true) {
            const cmd = self.queues[s].pop(self.io, &self.failed) orelse return;
            if (cmd.is_reset) {
                stage.resetSlot(cmd.slot_idx);
                continue;
            }
            if (cmd.is_batch_decode) {
                const items = self.batch_decode_items[0..cmd.batch_len];
                const out_dst: []u32 = if (is_last) self.batch_decode_out[0..cmd.batch_len] else &.{};
                stage.runBatchStep(items, cmd.pp_seq, out_dst) catch |err| {
                    self.recordError(err);
                    return;
                };
                self.stage_done_mu.lockUncancelable(self.io);
                self.stage_done_seq[s] += 1;
                self.stage_done_cv.broadcast(self.io);
                self.stage_done_mu.unlock(self.io);
                continue;
            }
            if (cmd.is_verify) {
                const preds_dst: []u32 = if (is_last) self.spec_verify_preds[0..cmd.tokens.len] else &.{};
                stage.runVerifyStep(
                    cmd.slot_idx,
                    cmd.tokens,
                    cmd.pos_start,
                    cmd.verify_base_bank,
                    cmd.pp_seq,
                    preds_dst,
                ) catch |err| {
                    self.recordError(err);
                    return;
                };
                self.stage_done_mu.lockUncancelable(self.io);
                self.stage_done_seq[s] += 1;
                self.stage_done_cv.broadcast(self.io);
                self.stage_done_mu.unlock(self.io);
                continue;
            }
            if (cmd.is_commit_verify) {
                stage.commitVerifyState(
                    cmd.slot_idx,
                    cmd.pos_start,
                    cmd.verify_n_accepted,
                    cmd.verify_n,
                    cmd.verify_base_bank,
                    cmd.verify_bonus_tok,
                    cmd.tokens,
                ) catch |err| {
                    self.recordError(err);
                    return;
                };
                self.stage_done_mu.lockUncancelable(self.io);
                self.stage_done_seq[s] += 1;
                self.stage_done_cv.broadcast(self.io);
                self.stage_done_mu.unlock(self.io);
                continue;
            }
            const dec_buf: [1]u32 = .{cmd.decode_token};
            const step_tokens: []const u32 = if (cmd.is_decode) &dec_buf else cmd.tokens;
            const tok_opt = stage.runStep(
                cmd.slot_idx,
                step_tokens,
                cmd.pos_start,
                cmd.do_sample,
                cmd.sampling,
                cmd.pp_seq,
            ) catch |err| {
                self.recordError(err);
                return;
            };
            if (is_last and cmd.do_sample) {
                const tok = tok_opt orelse {
                    self.recordError(error.MissingSampledToken);
                    return;
                };
                self.res_mu.lockUncancelable(self.io);
                self.results.append(self.allocator, .{
                    .req_id = cmd.req_id,
                    .slot_idx = cmd.slot_idx,
                    .token_id = tok,
                    .pp_seq = cmd.pp_seq,
                    .is_final_prefill = cmd.is_final_prefill,
                    .is_decode = cmd.is_decode,
                    .has_token = true,
                }) catch |err| {
                    self.res_mu.unlock(self.io);
                    self.recordError(err);
                    return;
                };
                self.res_cv.signal(self.io);
                self.res_mu.unlock(self.io);
            }
            self.stage_done_mu.lockUncancelable(self.io);
            self.stage_done_seq[s] += 1;
            self.stage_done_cv.broadcast(self.io);
            self.stage_done_mu.unlock(self.io);
        }
    }

    fn waitDoubleBufferSlot(self: *PpCoordinator, next_dispatch_idx: u64) anyerror!void {
        // Keep at most HIX2_PP_MAX_SLOTS chunks in flight between stage 0 and stage PP-1
        // so ping-pong slots in StageChannel are never overwritten while still in use.
        const max_inflight: u64 = abi.HIX2_PP_MAX_SLOTS;
        if (next_dispatch_idx < max_inflight) return;
        const need_done: u64 = next_dispatch_idx - max_inflight + 1;
        self.stage_done_mu.lockUncancelable(self.io);
        defer self.stage_done_mu.unlock(self.io);
        for (0..self.plan.pp_world) |s| {
            while (self.stage_done_seq[s] < need_done and !self.failed.load(.acquire) and !self.stopping.load(.acquire)) {
                self.stage_done_cv.waitUncancelable(self.io, &self.stage_done_mu);
            }
        }
        try self.checkError();
    }

    fn waitStageDrain(self: *PpCoordinator, target_done: u64) anyerror!void {
        self.stage_done_mu.lockUncancelable(self.io);
        defer self.stage_done_mu.unlock(self.io);
        for (0..self.plan.pp_world) |s| {
            while (self.stage_done_seq[s] < target_done and !self.failed.load(.acquire) and !self.stopping.load(.acquire)) {
                self.stage_done_cv.waitUncancelable(self.io, &self.stage_done_mu);
            }
        }
        try self.checkError();
    }

    fn dispatchAllStages(self: *PpCoordinator, base_cmd: StageCmd) anyerror!void {
        try self.checkError();
        if (!base_cmd.is_reset) {
            try self.waitDoubleBufferSlot(self.total_dispatched);
        }
        for (0..self.plan.pp_world) |s| {
            var cmd = base_cmd;
            cmd.do_sample = (s + 1 == self.plan.pp_world) and base_cmd.do_sample;
            if (!self.queues[s].push(self.io, cmd, &self.failed)) {
                try self.checkError();
                return error.PipelineStopped;
            }
        }
        if (!base_cmd.is_reset) {
            self.total_dispatched += 1;
        }
    }

    fn findSlotByReq(self: *PpCoordinator, req_id: u64) ?usize {
        for (self.slots, 0..) |*sl, idx| {
            if (sl.in_use and sl.req_id == req_id) return idx;
        }
        return null;
    }

    fn emitTokenDelta(self: *PpCoordinator, sl: *ActiveSlot, tok: u32, force_finish_reason: ?[]const u8) !void {
        sl.generated += 1;
        sl.last_token = tok;
        const max_toks: usize = sl.sampling.max_tokens;
        const is_eos = self.eos.contains(sl.eos_override, tok);
        const finished = (force_finish_reason != null) or is_eos or sl.generated >= max_toks or
            (sl.pos +| 1 >= self.modelInfo().max_seq_len);
        const reason: []const u8 = if (force_finish_reason) |r|
            r
        else if (is_eos)
            "stop"
        else
            "length";

        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = finished,
            .finish_reason = reason,
            .prompt_tokens = sl.prompt_tokens.len,
            .completion_tokens = sl.generated,
            .cached_prompt_tokens = 0,
        });

        if (finished) {
            if (sl.canceled) {
                self.total_requests_cancelled += 1;
            } else {
                self.total_requests_completed += 1;
            }
            self.allocator.free(sl.prompt_tokens);
            sl.* = .{};
        }
    }

    pub fn setEosTokens(self: *PpCoordinator, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn backend(self: *PpCoordinator) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(@This(), self);
    }

    pub fn enqueue(
        self: *PpCoordinator,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        try self.checkError();
        if (images.len > 0) return error.VisionNotSupportedYet;
        const max_seq = self.modelInfo().max_seq_len;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= max_seq) return error.InvalidPromptLength;

        var free_idx: ?usize = null;
        for (self.slots, 0..) |*sl, idx| {
            if (!sl.in_use) {
                free_idx = idx;
                break;
            }
        }
        const slot_idx = free_idx orelse return error.EngineBusy;
        const prompt_copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(prompt_copy);

        const req_id = self.next_req_id;
        self.next_req_id += 1;

        try self.dispatchAllStages(.{
            .req_id = req_id,
            .slot_idx = slot_idx,
            .is_reset = true,
        });

        self.slots[slot_idx] = .{
            .in_use = true,
            .req_id = req_id,
            .prompt_tokens = prompt_copy,
            .sampling = sampling,
            .eos_override = eos_token_id,
        };
        return req_id;
    }

    pub fn cancelRequest(self: *PpCoordinator, req_id: u64) bool {
        const idx = self.findSlotByReq(req_id) orelse return false;
        self.slots[idx].canceled = true;
        return true;
    }

    fn drainCompletedResults(self: *PpCoordinator, wait_for_one: bool) !usize {
        self.res_mu.lockUncancelable(self.io);
        while (wait_for_one and self.results.items.len == 0 and !self.failed.load(.acquire) and !self.stopping.load(.acquire)) {
            self.res_cv.waitUncancelable(self.io, &self.res_mu);
        }
        if (self.failed.load(.acquire)) {
            self.res_mu.unlock(self.io);
            try self.checkError();
        }
        var local_res = std.ArrayList(StageResult).empty;
        defer local_res.deinit(self.allocator);
        std.mem.swap(std.ArrayList(StageResult), &local_res, &self.results);
        self.res_mu.unlock(self.io);

        for (local_res.items) |r| {
            const sl = &self.slots[r.slot_idx];
            if (!sl.in_use or sl.req_id != r.req_id) continue;
            if (r.is_final_prefill) {
                sl.prefill_done = true;
                sl.pos = @intCast(sl.prompt_tokens.len);
                self.total_prefill_tokens += sl.prompt_tokens.len;
            } else if (r.is_decode) {
                sl.decode_inflight = false;
                sl.pos += 1;
                self.total_decode_steps += 1;
            }
            if (sl.canceled) {
                try self.emitTokenDelta(sl, r.token_id, "stop");
            } else {
                try self.emitTokenDelta(sl, r.token_id, null);
            }
        }
        return local_res.items.len;
    }

    pub fn step(self: *PpCoordinator) !bool {
        try self.checkError();
        var did_work = false;

        // 1. Complete any finished results already sitting in the final-stage queue.
        if ((try self.drainCompletedResults(false)) > 0) {
            did_work = true;
        }

        // Check whether any active decoding slot requires interleaved latency protection.
        var has_active_decode = false;
        for (self.slots) |sl| {
            if (sl.in_use and sl.prefill_done and !sl.canceled) {
                has_active_decode = true;
                break;
            }
        }

        // 2. Dispatch prefill chunks:
        //    - When no decode slot is active: overlap ALL remaining chunks via MicroBatchScheduler
        //      for maximum cold prefill throughput.
        //    - When any decode slot is active: interleave ONE prefill micro-chunk with one decode
        //      step per active decode slot so `during_pf_samples > 0` and decode ITL stays bounded.
        var dispatched_final_prefill = false;
        const n_slots = self.slots.len;
        const rr_start = if (n_slots > 0) self.prefill_rr_cursor % n_slots else 0;
        for (0..n_slots) |off| {
            const idx = (rr_start + off) % n_slots;
            const sl = &self.slots[idx];
            if (!sl.in_use or sl.prefill_done or sl.prefill_dispatched) continue;
            if (sl.canceled) {
                self.total_requests_cancelled += 1;
                self.allocator.free(sl.prompt_tokens);
                sl.* = .{};
                did_work = true;
                continue;
            }
            const req_chunk: u32 = if (self.cfg.micro_chunk > 0)
                @min(self.cfg.micro_chunk, self.cfg.max_chunk)
            else
                @min(self.cfg.max_chunk, p2p_pp.DEFAULT_MICRO_CHUNK);
            const prompt_len: u32 = @intCast(sl.prompt_tokens.len);
            const want_sample = sl.sampling.max_tokens > 0;

            if (has_active_decode) {
                const start = sl.prefill_cursor;
                const mixed_cap: u32 = if (self.cfg.mixed_micro_chunk > 0)
                    @min(self.cfg.mixed_micro_chunk, req_chunk)
                else
                    req_chunk;
                const chunk_len = @min(mixed_cap, prompt_len - start);
                const end = start + chunk_len;
                const is_last = (end == prompt_len);
                const seq = self.allocPpSeq();
                sl.prefill_cursor = end;
                if (is_last) {
                    sl.prefill_dispatched = true;
                    dispatched_final_prefill = want_sample;
                }
                try self.dispatchAllStages(.{
                    .req_id = sl.req_id,
                    .slot_idx = idx,
                    .tokens = sl.prompt_tokens[start..end],
                    .pos_start = start,
                    .do_sample = is_last and want_sample,
                    .sampling = sl.sampling,
                    .pp_seq = seq,
                    .is_final_prefill = is_last,
                });
                if (is_last and !want_sample) {
                    try self.waitStageDrain(self.total_dispatched);
                    self.total_prefill_tokens += sl.prompt_tokens.len;
                    try self.deltas.append(self.allocator, .{
                        .req_id = sl.req_id,
                        .token_id = 0,
                        .finished = true,
                        .finish_reason = if (sl.canceled) "stop" else "length",
                        .prompt_tokens = sl.prompt_tokens.len,
                        .completion_tokens = 0,
                        .cached_prompt_tokens = 0,
                    });
                    if (sl.canceled) {
                        self.total_requests_cancelled += 1;
                    } else {
                        self.total_requests_completed += 1;
                    }
                    self.allocator.free(sl.prompt_tokens);
                    sl.* = .{};
                }
                self.prefill_rr_cursor = (idx + 1) % n_slots;
                did_work = true;
                break;
            }

            const rem_tokens: u32 = prompt_len - sl.prefill_cursor;
            const sched = try p2p_pp.MicroBatchScheduler.init(rem_tokens, self.plan.pp_world, req_chunk);
            const base_off = sl.prefill_cursor;
            sl.prefill_cursor = prompt_len;
            sl.prefill_dispatched = true;
            for (0..sched.num_chunks) |ci| {
                const ch = sched.chunk(@intCast(ci));
                const is_last = (ci + 1 == sched.num_chunks);
                const seq = self.allocPpSeq();
                try self.dispatchAllStages(.{
                    .req_id = sl.req_id,
                    .slot_idx = idx,
                    .tokens = sl.prompt_tokens[base_off + ch.tok_start .. base_off + ch.tok_end],
                    .pos_start = base_off + ch.tok_start,
                    .do_sample = is_last and want_sample,
                    .sampling = sl.sampling,
                    .pp_seq = seq,
                    .is_final_prefill = is_last,
                });
            }
            try self.waitStageDrain(self.total_dispatched);
            if (!want_sample) {
                self.total_prefill_tokens += sl.prompt_tokens.len;
                try self.deltas.append(self.allocator, .{
                    .req_id = sl.req_id,
                    .token_id = 0,
                    .finished = true,
                    .finish_reason = if (sl.canceled) "stop" else "length",
                    .prompt_tokens = sl.prompt_tokens.len,
                    .completion_tokens = 0,
                    .cached_prompt_tokens = 0,
                });
                if (sl.canceled) {
                    self.total_requests_cancelled += 1;
                } else {
                    self.total_requests_completed += 1;
                }
                self.allocator.free(sl.prompt_tokens);
                sl.* = .{};
                return true;
            }
            _ = try self.drainCompletedResults(true);
            return true;
        }

        // Release any canceled non-inflight decode slots before speculative early return
        // so replacement requests don't hit EngineBusy.
        for (self.slots) |*sl| {
            if (sl.in_use and sl.prefill_done and !sl.decode_inflight and sl.canceled) {
                self.total_requests_cancelled += 1;
                self.allocator.free(sl.prompt_tokens);
                sl.* = .{};
                did_work = true;
            }
        }

        // 3. Single-sequence greedy speculative decode (draft on last stage + banked verify across all stages).
        if (self.spec_capable and !hasActivePrefill(self.slots)) {
            var active_dec_count: usize = 0;
            var spec_idx: usize = 0;
            for (self.slots, 0..) |sl, idx| {
                if (sl.in_use and sl.prefill_done and !sl.decode_inflight and !sl.canceled) {
                    active_dec_count += 1;
                    spec_idx = idx;
                }
            }
            if (active_dec_count == 1) {
                const sl = &self.slots[spec_idx];
                const max_seq = self.modelInfo().max_seq_len;
                const rem_toks: u32 = if (sl.sampling.max_tokens > sl.generated)
                    @intCast(sl.sampling.max_tokens - sl.generated)
                else
                    0;
                const rem_ctx: u32 = if (max_seq > sl.pos + 1) @intCast(@min(max_seq - (sl.pos + 1), MAX_PP_SPEC_DRAFT)) else 0;
                const max_d: u32 = @min(
                    @min(self.cfg.spec_verify_max_draft, @as(u32, MAX_PP_SPEC_DRAFT)),
                    @min(rem_toks -| 1, rem_ctx),
                );
                if (util.sampling.isGreedy(sl.sampling) and max_d > 0) {
                    var drafts: [MAX_PP_SPEC_DRAFT]u32 = @splat(0);
                    const last_stage = self.stages[self.plan.pp_world - 1];
                    const k_draft = try last_stage.draftSpecTokens(
                        spec_idx,
                        sl.last_token,
                        sl.pos,
                        max_d,
                        drafts[0..max_d],
                    );
                    if (k_draft > 0) {
                        const ver_n: u32 = k_draft + 1;
                        self.spec_verify_tokens = @splat(0);
                        self.spec_verify_tokens[0] = sl.last_token;
                        @memcpy(self.spec_verify_tokens[1 .. 1 + k_draft], drafts[0..k_draft]);
                        const base_bank = sl.spec_base_bank;
                        const pos_before = sl.pos;
                        const seq = self.allocPpSeq();
                        try self.dispatchAllStages(.{
                            .req_id = sl.req_id,
                            .slot_idx = spec_idx,
                            .tokens = self.spec_verify_tokens[0..ver_n],
                            .pos_start = pos_before,
                            .pp_seq = seq,
                            .is_verify = true,
                            .verify_base_bank = base_bank,
                            .verify_n = ver_n,
                        });
                        try self.waitStageDrain(self.total_dispatched);

                        var n_accepted: u32 = 0;
                        while (n_accepted < k_draft and self.spec_verify_preds[n_accepted] == drafts[n_accepted]) : (n_accepted += 1) {}
                        const bonus_tok = self.spec_verify_preds[n_accepted];

                        try self.dispatchAllStages(.{
                            .req_id = sl.req_id,
                            .slot_idx = spec_idx,
                            .tokens = self.spec_verify_tokens[0..ver_n],
                            .pos_start = pos_before,
                            .is_commit_verify = true,
                            .verify_base_bank = base_bank,
                            .verify_n_accepted = n_accepted,
                            .verify_n = ver_n,
                            .verify_bonus_tok = bonus_tok,
                        });
                        try self.waitStageDrain(self.total_dispatched);

                        const n_banks: u8 = @max(@as(u8, 1), self.cfg.spec_verify_banks);
                        sl.spec_base_bank = @intCast((@as(u32, base_bank) + n_accepted) % n_banks);
                        self.total_spec_steps += 1;
                        self.total_spec_proposed += k_draft;
                        self.total_spec_accepted += n_accepted;
                        self.total_decode_steps += @as(u64, n_accepted) + 1;

                        for (0..n_accepted) |di| {
                            if (!sl.in_use) break;
                            sl.pos = pos_before + @as(u32, @intCast(di)) + 1;
                            try self.emitTokenDelta(sl, drafts[di], null);
                        }
                        if (sl.in_use) {
                            sl.pos = pos_before + n_accepted + 1;
                            try self.emitTokenDelta(sl, bonus_tok, null);
                        }
                        return true;
                    }
                }
            }
        }

        // 4. Batched multi-slot decode when >= 2 slots are ready and all stages expose `runBatchStep`
        //    (loads dense/shared/lm_head weights 1x instead of c x per round). Falls back cleanly to
        //    pipelined single-token decode when only 1 slot is ready or a stage lacks `runBatchStep`.
        var ready_dec_count: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.prefill_done and !sl.decode_inflight and !sl.canceled) {
                ready_dec_count += 1;
            }
        }
        if (self.batch_decode_capable and ready_dec_count >= 2) {
            if (did_work) {
                try self.waitStageDrain(self.total_dispatched);
                if (dispatched_final_prefill) {
                    _ = try self.drainCompletedResults(true);
                } else {
                    _ = try self.drainCompletedResults(false);
                }
            }
            var batch_n: usize = 0;
            const b_n_slots = self.slots.len;
            const b_rr_start = if (b_n_slots > 0) self.batch_decode_rr_cursor % b_n_slots else 0;
            for (0..b_n_slots) |off| {
                const idx = (b_rr_start + off) % b_n_slots;
                const sl = self.slots[idx];
                if (!sl.in_use or !sl.prefill_done or sl.decode_inflight or sl.canceled) continue;
                self.batch_decode_items[batch_n] = .{
                    .req_id = sl.req_id,
                    .slot_idx = idx,
                    .token = sl.last_token,
                    .pos_start = sl.pos,
                    .sampling = sl.sampling,
                };
                batch_n += 1;
                if (batch_n == self.max_batch_decode) {
                    self.batch_decode_rr_cursor = (idx + 1) % b_n_slots;
                    break;
                }
            }
            if (batch_n >= 2) {
                const seq = self.allocPpSeq();
                try self.dispatchAllStages(.{
                    .pp_seq = seq,
                    .is_batch_decode = true,
                    .batch_len = batch_n,
                });
                try self.waitStageDrain(self.total_dispatched);
                for (0..batch_n) |bi| {
                    const it = self.batch_decode_items[bi];
                    const sl = &self.slots[it.slot_idx];
                    if (!sl.in_use or sl.req_id != it.req_id) continue;
                    sl.pos += 1;
                    self.total_decode_steps += 1;
                    const tok = self.batch_decode_out[bi];
                    if (sl.canceled) {
                        try self.emitTokenDelta(sl, tok, "stop");
                    } else {
                        try self.emitTokenDelta(sl, tok, null);
                    }
                }
                return true;
            }
        }

        // 4b. Pipeline decode across all active decoding slots (overlaps concurrently when c >= 2
        //     and interleaves directly behind any single prefill micro-chunk dispatched above).
        var dispatched_decode: usize = 0;
        for (self.slots, 0..) |*sl, idx| {
            if (!sl.in_use or !sl.prefill_done or sl.decode_inflight) continue;
            const seq = self.allocPpSeq();
            sl.decode_inflight = true;
            try self.dispatchAllStages(.{
                .req_id = sl.req_id,
                .slot_idx = idx,
                .decode_token = sl.last_token,
                .pos_start = sl.pos,
                .do_sample = true,
                .sampling = sl.sampling,
                .pp_seq = seq,
                .is_decode = true,
            });
            dispatched_decode += 1;
            did_work = true;
        }
        if (did_work and (dispatched_decode > 0 or dispatched_final_prefill or has_active_decode)) {
            try self.waitStageDrain(self.total_dispatched);
            if (dispatched_decode > 0 or dispatched_final_prefill) {
                _ = try self.drainCompletedResults(true);
            }
        }

        return did_work;
    }

    pub fn takeDeltas(self: *PpCoordinator, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const out = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return out;
    }

    pub fn hasActiveWork(self: *const PpCoordinator) bool {
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return self.deltas.items.len > 0;
    }

    pub fn snapshotMetrics(self: *const PpCoordinator) api.EngineMetricsSnapshot {
        var m = self.stages[self.plan.pp_world - 1].snapshotMetrics();
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        m.active_requests = active;
        m.total_prefill_tokens_computed = self.total_prefill_tokens;
        m.total_decode_steps = self.total_decode_steps;
        m.total_spec_steps = self.total_spec_steps;
        m.total_spec_proposed = self.total_spec_proposed;
        m.total_spec_accepted = self.total_spec_accepted;
        m.total_requests_completed = self.total_requests_completed;
        m.total_requests_cancelled = self.total_requests_cancelled;
        return m;
    }

    fn hasActivePrefill(slots: []const ActiveSlot) bool {
        for (slots) |sl| {
            if (sl.in_use and !sl.prefill_done and !sl.canceled) return true;
        }
        return false;
    }

    pub fn modelInfo(self: *const PpCoordinator) backend_mod.ModelInfo {
        var mi = self.stages[0].modelInfo();
        mi.eos_token_ids = self.eos.ids;
        mi.eos_token_count = self.eos.count;
        mi.supports_vision = false;
        return mi;
    }

    pub fn clearRadixCache(_: *PpCoordinator) void {}
};

// ---------------------------------------------------------------------------
// Host unit tests (PP=2, PP=3, PP=4, TP=2 x PP=2, error propagation, fallback)
// ---------------------------------------------------------------------------

const MockStageCtx = struct {
    stage_idx: u32,
    pp_world: u32,
    io: std.Io,
    state_mu: std.Io.Mutex = .init,
    seen_seqs: std.ArrayList(u32) = .empty,
    seen_toks: usize = 0,
    seen_pos_cursor: u32 = 0,
    resets: usize = 0,
    deinits: usize = 0,
    fail_on_seq: ?u32 = null,
    allocator: std.mem.Allocator,
    next_tok_base: u32 = 100,

    fn handle(self: *MockStageCtx) StageHandle {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = StageHandle.VTable{
        .runStep = runStep,
        .resetSlot = resetSlot,
        .snapshotMetrics = snapshotMetrics,
        .modelInfo = modelInfo,
        .deinit = deinitFn,
    };

    fn selfOf(ptr: *anyopaque) *MockStageCtx {
        return @ptrCast(@alignCast(ptr));
    }
    fn runStep(ptr: *anyopaque, _: usize, tokens: []const u32, pos_start: u32, do_sample: bool, _: api.SamplingParams, pp_seq: u32) anyerror!?u32 {
        const self = selfOf(ptr);
        if (self.fail_on_seq) |fs| {
            if (pp_seq == fs) return error.SimulatedStageFailure;
        }
        self.state_mu.lockUncancelable(self.io);
        defer self.state_mu.unlock(self.io);
        try self.seen_seqs.append(self.allocator, pp_seq);
        try std.testing.expectEqual(self.seen_pos_cursor, pos_start);
        self.seen_toks += tokens.len;
        self.seen_pos_cursor += @intCast(tokens.len);
        if (do_sample) {
            return self.next_tok_base + pp_seq;
        }
        return null;
    }
    fn resetSlot(ptr: *anyopaque, _: usize) void {
        const self = selfOf(ptr);
        self.state_mu.lockUncancelable(self.io);
        defer self.state_mu.unlock(self.io);
        self.resets += 1;
        self.seen_pos_cursor = 0;
    }
    fn snapshotMetrics(_: *anyopaque) api.EngineMetricsSnapshot {
        return .{};
    }
    fn modelInfo(_: *anyopaque) backend_mod.ModelInfo {
        return .{ .arch = .qwen4_moe, .max_seq_len = 262144 };
    }
    fn deinitFn(ptr: *anyopaque) void {
        const self = selfOf(ptr);
        self.deinits += 1;
    }
};

test "archSupportsPipelineParallel gates strictly to wired architectures" {
    const t = std.testing;
    try t.expect(archSupportsPipelineParallel(.qwen4_moe));
    try t.expect(archSupportsPipelineParallel(.mistral5));
    try t.expect(archSupportsPipelineParallel(.muse_glimmer));
    try t.expect(!archSupportsPipelineParallel(.inkling2_loop));
}

test "PpCoordinator runs overlapped micro-batch prefill across PP=2, PP=3, PP=4, and TP=2 x PP=2" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = std.testing.io;

    const cases = [_]struct { tp: u32, pp: u32, layers: u32, prompt_len: usize }{
        .{ .tp = 1, .pp = 2, .layers = 40, .prompt_len = 1600 },
        .{ .tp = 1, .pp = 3, .layers = 40, .prompt_len = 1536 },
        .{ .tp = 1, .pp = 4, .layers = 40, .prompt_len = 2048 },
        .{ .tp = 2, .pp = 2, .layers = 40, .prompt_len = 1800 },
    };

    for (cases) |tc| {
        const total_gpus = tc.tp * tc.pp;
        var gpus_buf: [8]u32 = undefined;
        for (0..total_gpus) |i| gpus_buf[i] = @intCast(i);
        const plan = try validateAndPlan(tc.layers, tc.tp, tc.pp, gpus_buf[0..total_gpus], .{}, null);

        var mocks: [4]MockStageCtx = undefined;
        var handles: [4]StageHandle = undefined;
        for (0..tc.pp) |s| {
            mocks[s] = .{ .stage_idx = @intCast(s), .pp_world = tc.pp, .io = io, .allocator = alloc };
            handles[s] = mocks[s].handle();
        }
        defer for (0..tc.pp) |s| mocks[s].seen_seqs.deinit(alloc);

        const coord = try PpCoordinator.init(alloc, io, plan, handles[0..tc.pp], null, .{
            .max_chunk = 512,
            .micro_chunk = 512,
            .max_active_seqs = 2,
            .owns_stages = true,
            .owns_mesh = false,
        });
        var coord_deinited = false;
        defer if (!coord_deinited) coord.deinit();

        const prompt = try alloc.alloc(u32, tc.prompt_len);
        defer alloc.free(prompt);
        for (prompt, 0..) |*v, i| v.* = @intCast(i % 1000);

        const req_id = try coord.enqueue(prompt, &.{}, .{ .max_tokens = 3 }, null);
        // Step 1: prefill + first token.
        try t.expect(try coord.step());
        const d1 = try coord.takeDeltas(alloc);
        defer alloc.free(d1);
        try t.expectEqual(@as(usize, 1), d1.len);
        try t.expectEqual(req_id, d1[0].req_id);
        try t.expect(!d1[0].finished);
        try t.expectEqual(tc.prompt_len, d1[0].prompt_tokens);
        try t.expectEqual(@as(usize, 1), d1[0].completion_tokens);

        // Verify every stage saw every prompt token and identical monotonic pp_seq order.
        for (0..tc.pp) |s| {
            try t.expectEqual(tc.prompt_len, mocks[s].seen_toks);
            try t.expectEqual(@as(usize, 1), mocks[s].resets);
            try t.expectEqualSlices(u32, mocks[0].seen_seqs.items, mocks[s].seen_seqs.items);
        }

        // Steps 2 & 3: decode remaining 2 tokens to completion.
        try t.expect(try coord.step());
        const d2 = try coord.takeDeltas(alloc);
        defer alloc.free(d2);
        try t.expectEqual(@as(usize, 1), d2.len);
        try t.expect(!d2[0].finished);
        try t.expectEqual(@as(usize, 2), d2[0].completion_tokens);

        try t.expect(try coord.step());
        const d3 = try coord.takeDeltas(alloc);
        defer alloc.free(d3);
        try t.expectEqual(@as(usize, 1), d3.len);
        try t.expect(d3[0].finished);
        try t.expectEqualStrings("length", d3[0].finish_reason);
        try t.expectEqual(@as(usize, 3), d3[0].completion_tokens);
        try t.expect(!coord.hasActiveWork());

        for (0..tc.pp) |s| {
            try t.expectEqual(tc.prompt_len + 2, mocks[s].seen_toks);
            try t.expectEqualSlices(u32, mocks[0].seen_seqs.items, mocks[s].seen_seqs.items);
        }

        coord.deinit();
        coord_deinited = true;
        for (0..tc.pp) |s| {
            try t.expectEqual(@as(usize, 1), mocks[s].deinits);
        }
    }
}

test "PpCoordinator propagates stage failure cleanly without hanging workers" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = std.testing.io;

    const fail_stages = [_]u32{ 0, 1, 2 };
    for (fail_stages) |fs| {
        const gpus = [_]u32{ 0, 1, 2 };
        const plan = try validateAndPlan(40, 1, 3, &gpus, .{}, null);

        var mocks: [3]MockStageCtx = undefined;
        var handles: [3]StageHandle = undefined;
        for (0..3) |s| {
            mocks[s] = .{
                .stage_idx = @intCast(s),
                .pp_world = 3,
                .io = io,
                .allocator = alloc,
                .fail_on_seq = if (s == fs) @as(?u32, 2) else null,
            };
            handles[s] = mocks[s].handle();
        }
        defer for (0..3) |s| mocks[s].seen_seqs.deinit(alloc);

        const coord = try PpCoordinator.init(alloc, io, plan, &handles, null, .{
            .max_chunk = 256,
            .micro_chunk = 256,
            .max_active_seqs = 1,
            .owns_stages = true,
            .owns_mesh = false,
        });
        defer coord.deinit();

        const prompt: [768]u32 = @splat(1); // 3 chunks -> seq 1, 2, 3
        _ = try coord.enqueue(&prompt, &.{}, .{ .max_tokens = 2 }, null);
        try t.expectError(error.SimulatedStageFailure, coord.step());
        try t.expectError(error.SimulatedStageFailure, coord.checkError());
    }
}

test "StageChannelMesh.abortAll wakes p2p_bar channels via host-pinned wait_wake_buf" {
    const t = std.testing;
    var wake_mem: [p2p_pp.FLAG_PAGE_BYTES]u8 align(16) = @splat(0);
    var chs = [_]p2p_pp.StageChannel{.{
        .device = undefined,
        .src_dev = 0,
        .dst_dev = 1,
        .stage_idx = 0,
        .next_stage_idx = 1,
        .slot_bytes = 4096,
        .transport = .p2p_bar,
        .peer_mapped = true,
        .stage_buf = .{ .va = 0x1000, .size = 8192, .dev_idx = 1, .kind = .device_cached, .handle = 1, .host_ptr = null },
        .dst_stage_va = 0x1000,
        .flag_buf = .{ .va = 0x4000, .size = p2p_pp.FLAG_PAGE_BYTES, .dev_idx = 1, .kind = .device_cached, .handle = 2, .host_ptr = null },
        .dst_flag_va = 0x4000,
        .arrive_buf = .{ .va = 0x5000, .size = p2p_pp.FLAG_PAGE_BYTES, .dev_idx = 0, .kind = .device_cached, .handle = 3, .host_ptr = null },
        .wait_wake_buf = .{ .va = 0x6000, .size = p2p_pp.FLAG_PAGE_BYTES, .dev_idx = 1, .kind = .host_pinned, .handle = 4, .host_ptr = &wake_mem },
        .push_kernel = undefined,
        .wait_kernel = undefined,
        .tok_wb_kernel = undefined,
    }};
    var mesh = StageChannelMesh{
        .allocator = t.allocator,
        .pp_world = 2,
        .tp_world = 1,
        .channels = &chs,
        .transport_summary = .p2p_bar,
        .peer_mapped_all = true,
    };

    try chs[0].checkWaitTimeout(1);
    mesh.abortAll(1);
    try t.expectError(error.Timeout, chs[0].checkWaitTimeout(1));
    try t.expectError(error.Timeout, chs[0].checkWaitTimeout(2));

    // Zero-hint and 0xC000_0000 boundary (must never write sentinel 0).
    wake_mem = @splat(0);
    mesh.abortAll(0);
    try t.expectError(error.Timeout, chs[0].checkWaitTimeout(1));
    wake_mem = @splat(0);
    mesh.abortAll(0xC000_0000);
    const slot0_ptr: *const u32 = @ptrCast(@alignCast(&wake_mem[32 * @sizeOf(u32)]));
    try t.expect(slot0_ptr.* != 0);
}

test "StageChannel *On dispatches remap stage-local queue and buffer via StageDeviceView" {
    const t = std.testing;
    const Mock = struct {
        last_q_dev: u32 = 99,
        last_k_sym: u64 = 0,
        last_d2h_dev: u32 = 99,
        fn selfOf(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.Unsupported;
        }
        fn deinit(_: *anyopaque) void {}
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.Unsupported;
        }
        fn canAccessPeer(_: *anyopaque, _: u32, _: u32) bool {
            return false;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 7 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(ctx: *anyopaque, q: hal.QueueHandle, k: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            const s = selfOf(ctx);
            s.last_q_dev = q.dev_idx;
            s.last_k_sym = k.symbol_ptr;
        }
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, _: usize) hal.Error!void {
            selfOf(ctx).last_d2h_dev = buf.dev_idx;
            @memset(dst, 0x3C);
        }
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return .{ .handle_va = 1, .host_ptr = null };
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = Mock.initDevices,
        .deinit = Mock.deinit,
        .allocMem = Mock.allocMem,
        .importDmabuf = Mock.importDmabuf,
        .freeMem = Mock.freeMem,
        .enablePeerAccess = Mock.enablePeerAccess,
        .canAccessPeer = Mock.canAccessPeer,
        .loadHsaco = Mock.loadHsaco,
        .getKernel = Mock.getKernel,
        .createQueue = Mock.createQueue,
        .destroyQueue = Mock.destroyQueue,
        .submitKernel = Mock.submitKernel,
        .submitKernelEx = Mock.submitKernelEx,
        .flushQueue = Mock.flushQueue,
        .submitBarrier = Mock.submitBarrier,
        .waitSignal = Mock.waitSignal,
        .pollSignal = Mock.pollSignal,
        .submitCopyAsync = Mock.submitCopyAsync,
        .submitCopyBatchAsync = Mock.submitCopyBatchAsync,
        .copyH2D = Mock.copyH2D,
        .copyD2H = Mock.copyD2H,
        .allocSignal = Mock.allocSignal,
        .freeSignal = Mock.freeSignal,
        .simdCount = Mock.simdCount,
        .gfxTarget = Mock.gfxTarget,
        .beginGraphCapture = Mock.beginGraphCapture,
        .endGraphCapture = Mock.endGraphCapture,
        .replayGraph = Mock.replayGraph,
    };
    var mock = Mock{};
    const parent = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };
    var view = try StageDeviceView.init(parent, 1, 1);
    const sdev = view.asHal();
    const local_q = try sdev.createQueue(0, .normal);
    try t.expectEqual(@as(u32, 0), local_q.dev_idx);

    var stage_mem: [8192]u8 align(16) = @splat(0);
    var flag_mem: [p2p_pp.FLAG_PAGE_BYTES]u8 align(16) = @splat(0);
    const ch = p2p_pp.StageChannel{
        .device = parent,
        .src_dev = 1,
        .dst_dev = 2,
        .stage_idx = 1,
        .next_stage_idx = 2,
        .slot_bytes = 4096,
        .transport = .p2p_bar,
        .peer_mapped = true,
        .stage_buf = .{ .va = 0x1000, .size = 8192, .dev_idx = 2, .kind = .device_cached, .handle = 1, .host_ptr = &stage_mem },
        .dst_stage_va = 0x2000,
        .flag_buf = .{ .va = 0x4000, .size = p2p_pp.FLAG_PAGE_BYTES, .dev_idx = 2, .kind = .device_cached, .handle = 2, .host_ptr = &flag_mem },
        .dst_flag_va = 0x5000,
        .arrive_buf = .{ .va = 0x6000, .size = p2p_pp.FLAG_PAGE_BYTES, .dev_idx = 1, .kind = .device_cached, .handle = 3, .host_ptr = null },
        .wait_wake_buf = .{ .va = 0x7000, .size = p2p_pp.FLAG_PAGE_BYTES, .dev_idx = 2, .kind = .host_pinned, .handle = 4, .host_ptr = null },
        .push_kernel = .{ .module_idx = 1, .symbol_ptr = 101, .kernarg_size = 80, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
        .wait_kernel = .{ .module_idx = 1, .symbol_ptr = 202, .kernarg_size = 80, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
        .tok_wb_kernel = .{ .module_idx = 1, .symbol_ptr = 303, .kernarg_size = 80, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null },
    };
    const opts = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
    try ch.submitWaitRecvOn(sdev, local_q, 1, 0x3000, 128, opts);
    try t.expectEqual(@as(u32, 1), mock.last_q_dev);
    try t.expectEqual(@as(u64, 202), mock.last_k_sym);

    mock.last_q_dev = 99;
    try ch.submitPushActOn(sdev, local_q, 1, 0x3000, 128, opts);
    try t.expectEqual(@as(u32, 1), mock.last_q_dev);
    try t.expectEqual(@as(u64, 101), mock.last_k_sym);

    const local_buf = hal.GpuBuf{ .va = 0x3000, .size = 4096, .dev_idx = 0, .kind = .device_cached, .handle = 9, .host_ptr = null };
    try ch.copyViaHostStagingOn(sdev, 1, local_buf, 0, 64);
    try t.expectEqual(@as(u32, 1), mock.last_d2h_dev);
    try t.expectEqual(@as(u8, 0x3C), stage_mem[ch.slotOffset(1)]);
}

test "PpCoordinator interleaves decode steps between prefill micro-chunks" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = std.testing.io;

    const PerSlotMock = struct {
        io: std.Io,
        mu: std.Io.Mutex = .init,
        pos_by_slot: [4]u32 = @splat(0),
        toks_by_slot: [4]usize = @splat(0),
        seqs: std.ArrayList(u32) = .empty,
        allocator: std.mem.Allocator,

        fn handle(self: *@This()) StageHandle {
            return .{ .ptr = self, .vtable = &vt };
        }
        const vt = StageHandle.VTable{
            .runStep = runStepFn,
            .resetSlot = resetFn,
            .snapshotMetrics = snapFn,
            .modelInfo = infoFn,
            .deinit = deinitFn,
        };
        fn selfOf(p: *anyopaque) *@This() {
            return @ptrCast(@alignCast(p));
        }
        fn runStepFn(p: *anyopaque, slot_idx: usize, tokens: []const u32, pos_start: u32, do_sample: bool, _: api.SamplingParams, pp_seq: u32) anyerror!?u32 {
            const self = selfOf(p);
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            try std.testing.expectEqual(self.pos_by_slot[slot_idx], pos_start);
            self.pos_by_slot[slot_idx] += @intCast(tokens.len);
            self.toks_by_slot[slot_idx] += tokens.len;
            try self.seqs.append(self.allocator, pp_seq);
            return if (do_sample) @as(?u32, 1000 + pp_seq) else null;
        }
        fn resetFn(p: *anyopaque, slot_idx: usize) void {
            const self = selfOf(p);
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            self.pos_by_slot[slot_idx] = 0;
            self.toks_by_slot[slot_idx] = 0;
        }
        fn snapFn(_: *anyopaque) api.EngineMetricsSnapshot {
            return .{};
        }
        fn infoFn(_: *anyopaque) backend_mod.ModelInfo {
            return .{ .arch = .mistral5, .max_seq_len = 131072 };
        }
        fn deinitFn(_: *anyopaque) void {}
    };

    const gpus = [_]u32{ 0, 1, 2, 3 };
    const plan = try validateAndPlan(44, 2, 2, &gpus, .{}, null);
    var mocks: [2]PerSlotMock = .{
        .{ .io = io, .allocator = alloc },
        .{ .io = io, .allocator = alloc },
    };
    defer for (&mocks) |*m| m.seqs.deinit(alloc);
    var handles = [_]StageHandle{ mocks[0].handle(), mocks[1].handle() };

    const coord = try PpCoordinator.init(alloc, io, plan, &handles, null, .{
        .max_chunk = 512,
        .micro_chunk = 256,
        .max_active_seqs = 2,
        .owns_stages = true,
        .owns_mesh = false,
    });
    defer coord.deinit();

    // Slot 0: short prompt, then decode 6 tokens.
    const dec_prompt: [64]u32 = @splat(7);
    const req_dec = try coord.enqueue(&dec_prompt, &.{}, .{ .max_tokens = 6 }, null);
    try t.expect(try coord.step()); // prefill req_dec -> token 1
    {
        const d = try coord.takeDeltas(alloc);
        defer alloc.free(d);
        try t.expectEqual(@as(usize, 1), d.len);
        try t.expectEqual(req_dec, d[0].req_id);
    }

    // Slot 1: 4-chunk prefill (1024 tokens / 256 chunk) arrives while slot 0 is actively decoding.
    const pf_prompt: [1024]u32 = @splat(42);
    const req_pf = try coord.enqueue(&pf_prompt, &.{}, .{ .max_tokens = 2 }, null);

    var dec_during_pf: usize = 0;
    var pf_finished_prefill = false;
    var iters: usize = 0;
    while (!pf_finished_prefill and iters < 16) : (iters += 1) {
        try t.expect(try coord.step());
        const d = try coord.takeDeltas(alloc);
        defer alloc.free(d);
        for (d) |ev| {
            if (ev.req_id == req_dec and !pf_finished_prefill) dec_during_pf += 1;
            if (ev.req_id == req_pf) pf_finished_prefill = true;
        }
    }
    try t.expect(pf_finished_prefill);
    try t.expect(dec_during_pf >= 3); // decode serviced between every single prefill micro-chunk!
    // Exact monotonic seq parity across both stages.
    try t.expectEqualSlices(u32, mocks[0].seqs.items, mocks[1].seqs.items);
    // Exact token conservation on prefill slot.
    try t.expectEqual(@as(usize, 1024), mocks[0].toks_by_slot[1]);
    try t.expectEqual(@as(usize, 1024), mocks[1].toks_by_slot[1]);
}

test "PpCoordinator caps mixed-step prefill chunks to protect decode ITL" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = std.testing.io;

    const SizeMock = struct {
        mu: std.Io.Mutex = .init,
        io: std.Io,
        max_chunk_slot0: usize = 0,
        max_chunk_slot1: usize = 0,
        pos_by_slot: [2]u32 = @splat(0),
        chunks_slot1: usize = 0,

        fn handle(self: *@This()) StageHandle {
            return .{ .ptr = self, .vtable = &vt };
        }
        const vt = StageHandle.VTable{
            .runStep = runStepFn,
            .resetSlot = resetFn,
            .snapshotMetrics = snapFn,
            .modelInfo = infoFn,
            .deinit = deinitFn,
        };
        fn selfOf(p: *anyopaque) *@This() {
            return @ptrCast(@alignCast(p));
        }
        fn runStepFn(p: *anyopaque, slot_idx: usize, tokens: []const u32, pos_start: u32, do_sample: bool, _: api.SamplingParams, pp_seq: u32) anyerror!?u32 {
            const self = selfOf(p);
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            try std.testing.expectEqual(self.pos_by_slot[slot_idx], pos_start);
            self.pos_by_slot[slot_idx] += @intCast(tokens.len);
            if (slot_idx == 0) {
                self.max_chunk_slot0 = @max(self.max_chunk_slot0, tokens.len);
            } else {
                self.max_chunk_slot1 = @max(self.max_chunk_slot1, tokens.len);
                self.chunks_slot1 += 1;
            }
            return if (do_sample) @as(?u32, 2000 + pp_seq) else null;
        }
        fn resetFn(p: *anyopaque, slot_idx: usize) void {
            const self = selfOf(p);
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            self.pos_by_slot[slot_idx] = 0;
        }
        fn snapFn(_: *anyopaque) api.EngineMetricsSnapshot {
            return .{};
        }
        fn infoFn(_: *anyopaque) backend_mod.ModelInfo {
            return .{ .arch = .qwen4_moe, .max_seq_len = 262144 };
        }
        fn deinitFn(_: *anyopaque) void {}
    };

    const gpus = [_]u32{ 0, 1, 2, 3 };
    const plan = try validateAndPlan(40, 2, 2, &gpus, .{}, null);
    var mocks: [2]SizeMock = .{ .{ .io = io }, .{ .io = io } };
    var handles = [_]StageHandle{ mocks[0].handle(), mocks[1].handle() };

    const coord = try PpCoordinator.init(alloc, io, plan, &handles, null, .{
        .max_chunk = 1024,
        .micro_chunk = 1024,
        .mixed_micro_chunk = DEFAULT_MIXED_MICRO_CHUNK,
        .max_active_seqs = 2,
        .owns_stages = true,
        .owns_mesh = false,
    });
    defer coord.deinit();

    // Pure c=1 prefill on slot 0 keeps the full 1024-token micro-chunk.
    const dec_prompt: [1024]u32 = @splat(3);
    _ = try coord.enqueue(&dec_prompt, &.{}, .{ .max_tokens = 12 }, null);
    try t.expect(try coord.step());
    {
        const d = try coord.takeDeltas(alloc);
        defer alloc.free(d);
        try t.expectEqual(@as(usize, 1), d.len);
    }
    try t.expectEqual(@as(usize, 1024), mocks[0].max_chunk_slot0);

    // Mixed prefill on slot 1 while slot 0 decodes must cap chunks to DEFAULT_MIXED_MICRO_CHUNK (512).
    const pf_prompt: [1024]u32 = @splat(9);
    _ = try coord.enqueue(&pf_prompt, &.{}, .{ .max_tokens = 1 }, null);
    var iters: usize = 0;
    while (mocks[0].pos_by_slot[1] < 1024 and iters < 16) : (iters += 1) {
        try t.expect(try coord.step());
        const d = try coord.takeDeltas(alloc);
        defer alloc.free(d);
    }
    try t.expectEqual(@as(usize, DEFAULT_MIXED_MICRO_CHUNK), mocks[0].max_chunk_slot1);
    try t.expectEqual(@as(usize, 2), mocks[0].chunks_slot1);
    try t.expectEqual(@as(usize, 1024), mocks[0].pos_by_slot[1]);

    // Default mixed_micro_chunk=0 keeps full 512-token chunks (protects offloaded MoE and PP>=4).
    const plan4 = try validateAndPlan(40, 1, 4, &gpus, .{}, null);
    var mocks4: [4]SizeMock = .{ .{ .io = io }, .{ .io = io }, .{ .io = io }, .{ .io = io } };
    var handles4 = [_]StageHandle{ mocks4[0].handle(), mocks4[1].handle(), mocks4[2].handle(), mocks4[3].handle() };
    const coord4 = try PpCoordinator.init(alloc, io, plan4, &handles4, null, .{
        .max_chunk = 512,
        .micro_chunk = 512,
        .max_active_seqs = 2,
        .owns_stages = true,
        .owns_mesh = false,
    });
    defer coord4.deinit();
    _ = try coord4.enqueue(dec_prompt[0..512], &.{}, .{ .max_tokens = 4 }, null);
    try t.expect(try coord4.step());
    {
        const d = try coord4.takeDeltas(alloc);
        defer alloc.free(d);
    }
    _ = try coord4.enqueue(pf_prompt[0..512], &.{}, .{ .max_tokens = 1 }, null);
    iters = 0;
    while (mocks4[0].pos_by_slot[1] < 512 and iters < 8) : (iters += 1) {
        try t.expect(try coord4.step());
        const d = try coord4.takeDeltas(alloc);
        defer alloc.free(d);
    }
    try t.expectEqual(@as(usize, 512), mocks4[0].max_chunk_slot1);
    try t.expectEqual(@as(usize, 1), mocks4[0].chunks_slot1);
}

test "PpCoordinator speculative verify matches greedy target across accept, reject, and EOS" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = t.io;

    const SpecMock = struct {
        stage_idx: u32,
        is_last: bool,
        committed_pos: u32 = 0,
        last_bank: u8 = 0,
        target_seq: []const u32,
        draft_seq: []const u32,
        verify_calls: usize = 0,
        commit_calls: usize = 0,
        pipe_out: ?*u32 = null,
        pipe_in: ?*const u32 = null,

        fn runStep(ptr: *anyopaque, _: usize, tokens: []const u32, pos_start: u32, do_sample: bool, _: api.SamplingParams, _: u32) anyerror!?u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.committed_pos = pos_start + @as(u32, @intCast(tokens.len));
            if (self.is_last and do_sample) {
                return self.target_seq[0];
            }
            return null;
        }
        fn resetSlot(ptr: *anyopaque, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.committed_pos = 0;
            self.last_bank = 0;
        }
        fn draftSpecTokens(ptr: *anyopaque, _: usize, _: u32, pos_before: u32, max_draft: u32, out_drafts: []u32) anyerror!u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const base = pos_before -| 4;
            var n: u32 = 0;
            while (n < max_draft and base + n < self.draft_seq.len) : (n += 1) {
                out_drafts[n] = self.draft_seq[base + n];
            }
            return n;
        }
        fn runVerifyStep(ptr: *anyopaque, _: usize, tokens: []const u32, pos_start: u32, base_bank: u8, _: u32, out_preds: []u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.verify_calls += 1;
            self.last_bank = base_bank;
            if (!self.is_last) {
                if (self.pipe_out) |p| p.* = pos_start + @as(u32, @intCast(tokens.len));
                return;
            }
            const base = pos_start -| 3;
            for (0..tokens.len) |i| {
                const idx = base + i;
                out_preds[i] = if (idx < self.target_seq.len) self.target_seq[idx] else 999;
            }
        }
        fn commitVerifyState(ptr: *anyopaque, _: usize, pos_before: u32, n_accepted: u32, _: u32, base_bank: u8, _: u32, _: []const u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.commit_calls += 1;
            self.committed_pos = pos_before + n_accepted + 1;
            self.last_bank = @intCast((@as(u32, base_bank) + n_accepted) % 8);
        }
        fn snapshotMetrics(_: *anyopaque) api.EngineMetricsSnapshot {
            return .{};
        }
        fn modelInfo(_: *anyopaque) backend_mod.ModelInfo {
            return .{ .max_seq_len = 1024, .vocab_size = 1024 };
        }
        fn deinit(_: *anyopaque) void {}
        const vt = StageHandle.VTable{
            .runStep = runStep,
            .resetSlot = resetSlot,
            .snapshotMetrics = snapshotMetrics,
            .modelInfo = modelInfo,
            .deinit = deinit,
            .draftSpecTokens = draftSpecTokens,
            .runVerifyStep = runVerifyStep,
            .commitVerifyState = commitVerifyState,
        };
        fn handle(self: *@This()) StageHandle {
            return .{ .ptr = self, .vtable = &vt };
        }
    };

    // target_seq[0] is emitted by prefill; then verify checks target_seq[1..].
    // Drafts match tokens 1, 2, then diverge at 3 (99 != 13), then match 4..6, EOS=2 at index 6.
    const target = [_]u32{ 10, 11, 12, 13, 14, 15, 2, 17 };
    const draft = [_]u32{ 11, 12, 99, 14, 15, 2, 17 };
    var sync_word: u32 = 0;
    var mocks = [_]SpecMock{
        .{ .stage_idx = 0, .is_last = false, .target_seq = &target, .draft_seq = &draft, .pipe_out = &sync_word },
        .{ .stage_idx = 1, .is_last = true, .target_seq = &target, .draft_seq = &draft, .pipe_in = &sync_word },
    };
    const handles = [_]StageHandle{ mocks[0].handle(), mocks[1].handle() };
    const plan = try pp_plan.planStages(40, 1, 2, 2, .{}, null);
    var coord = try PpCoordinator.init(alloc, io, plan, &handles, null, .{
        .max_chunk = 16,
        .micro_chunk = 16,
        .max_active_seqs = 1,
        .owns_stages = false,
        .owns_mesh = false,
        .spec_verify_max_draft = 4,
        .spec_verify_banks = 8,
    });
    defer coord.deinit();
    coord.setEosTokens(&.{2});

    const prompt = [_]u32{ 1, 3, 4, 5 };
    _ = try coord.enqueue(&prompt, &.{}, .{ .max_tokens = 12, .temperature = 0.0 }, null);

    var emitted = std.ArrayList(u32).empty;
    defer emitted.deinit(alloc);
    var steps: usize = 0;
    while (coord.hasActiveWork() and steps < 16) : (steps += 1) {
        try t.expect(try coord.step());
        const ds = try coord.takeDeltas(alloc);
        defer alloc.free(ds);
        for (ds) |d| try emitted.append(alloc, d.token_id);
    }
    try t.expectEqualSlices(u32, target[0..7], emitted.items);
    try t.expect(mocks[0].verify_calls == mocks[1].verify_calls and mocks[0].verify_calls > 0);
    try t.expect(mocks[0].commit_calls == mocks[1].commit_calls and mocks[0].commit_calls == mocks[0].verify_calls);
    try t.expectEqual(mocks[0].committed_pos, mocks[1].committed_pos);
    const m = coord.snapshotMetrics();
    try t.expect(m.total_spec_steps >= 2);
    try t.expect(m.total_spec_accepted >= 2);
    try t.expectEqual(m.total_spec_accepted + m.total_spec_steps, m.total_decode_steps);
    try t.expectEqual(@as(u64, mocks[0].committed_pos - 4), m.total_decode_steps);
}

test "PpCoordinator frees canceled decode slot before speculative early return" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = t.io;

    const CancelSpecMock = struct {
        is_last: bool,
        fn runStep(ptr: *anyopaque, _: usize, _: []const u32, _: u32, _: bool, _: api.SamplingParams, _: u32) anyerror!?u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return if (self.is_last) 10 else null;
        }
        fn resetSlot(_: *anyopaque, _: usize) void {}
        fn draftSpecTokens(_: *anyopaque, _: usize, _: u32, _: u32, _: u32, out_drafts: []u32) anyerror!u32 {
            out_drafts[0] = 11;
            return 1;
        }
        fn runVerifyStep(ptr: *anyopaque, _: usize, _: []const u32, _: u32, _: u8, _: u32, out_preds: []u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.is_last) {
                out_preds[0] = 11;
                if (out_preds.len > 1) out_preds[1] = 12;
            }
        }
        fn commitVerifyState(_: *anyopaque, _: usize, _: u32, _: u32, _: u32, _: u8, _: u32, _: []const u32) anyerror!void {}
        fn snapshotMetrics(_: *anyopaque) api.EngineMetricsSnapshot {
            return .{};
        }
        fn modelInfo(_: *anyopaque) backend_mod.ModelInfo {
            return .{ .max_seq_len = 1024, .vocab_size = 1024 };
        }
        fn deinit(_: *anyopaque) void {}
        const vt = StageHandle.VTable{
            .runStep = runStep,
            .resetSlot = resetSlot,
            .snapshotMetrics = snapshotMetrics,
            .modelInfo = modelInfo,
            .deinit = deinit,
            .draftSpecTokens = draftSpecTokens,
            .runVerifyStep = runVerifyStep,
            .commitVerifyState = commitVerifyState,
        };
        fn handle(self: *@This()) StageHandle {
            return .{ .ptr = self, .vtable = &vt };
        }
    };

    var mocks = [_]CancelSpecMock{
        .{ .is_last = false },
        .{ .is_last = true },
    };
    const handles = [_]StageHandle{ mocks[0].handle(), mocks[1].handle() };
    const plan = try pp_plan.planStages(40, 1, 2, 2, .{}, null);
    var coord = try PpCoordinator.init(alloc, io, plan, &handles, null, .{
        .max_chunk = 16,
        .micro_chunk = 16,
        .max_active_seqs = 2,
        .owns_stages = false,
        .owns_mesh = false,
        .spec_verify_max_draft = 2,
        .spec_verify_banks = 8,
    });
    defer coord.deinit();

    const prompt = [_]u32{ 1, 3, 4 };
    _ = try coord.enqueue(&prompt, &.{}, .{ .max_tokens = 12, .temperature = 0.0 }, null);
    const req_b = try coord.enqueue(&prompt, &.{}, .{ .max_tokens = 12, .temperature = 0.0 }, null);
    // Finish both prefills so both slots are in decode state.
    while (!coord.slots[0].prefill_done or !coord.slots[1].prefill_done) {
        try t.expect(try coord.step());
        const ds = try coord.takeDeltas(alloc);
        alloc.free(ds);
    }
    try t.expect(coord.cancelRequest(req_b));
    // Single step must release canceled slot B even as slot A runs speculative verify.
    try t.expect(try coord.step());
    const ds2 = try coord.takeDeltas(alloc);
    alloc.free(ds2);
    try t.expectEqual(@as(u64, 1), coord.snapshotMetrics().total_requests_cancelled);
    _ = try coord.enqueue(&prompt, &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
}

test "PpCoordinator batches multiple concurrent decode slots into one runBatchStep per stage" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = t.io;

    const BatchMock = struct {
        is_last: bool,
        single_calls: usize = 0,
        batch_calls: usize = 0,
        last_batch_len: usize = 0,

        fn runStep(ptr: *anyopaque, _: usize, _: []const u32, _: u32, do_sample: bool, _: api.SamplingParams, _: u32) anyerror!?u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.single_calls += 1;
            return if (self.is_last and do_sample) 10 else null;
        }
        fn runBatchStep(ptr: *anyopaque, items: []const BatchDecodeItem, _: u32, out_tokens: []u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.batch_calls += 1;
            self.last_batch_len = items.len;
            if (self.is_last) {
                for (items, 0..) |it, bi| {
                    out_tokens[bi] = it.token + 1;
                }
            }
        }
        fn resetSlot(_: *anyopaque, _: usize) void {}
        fn snapshotMetrics(_: *anyopaque) api.EngineMetricsSnapshot {
            return .{};
        }
        fn modelInfo(_: *anyopaque) backend_mod.ModelInfo {
            return .{ .max_seq_len = 128, .vocab_size = 256, .eos_token_ids = .{ 99, 0, 0, 0 }, .eos_token_count = 1 };
        }
        fn deinit(_: *anyopaque) void {}
        fn handle(self: *@This()) StageHandle {
            return .{
                .ptr = self,
                .vtable = &.{
                    .runStep = runStep,
                    .runBatchStep = runBatchStep,
                    .resetSlot = resetSlot,
                    .snapshotMetrics = snapshotMetrics,
                    .modelInfo = modelInfo,
                    .deinit = deinit,
                },
            };
        }
    };

    var mocks = [_]BatchMock{
        .{ .is_last = false },
        .{ .is_last = true },
    };
    const handles = [_]StageHandle{ mocks[0].handle(), mocks[1].handle() };
    const plan = try pp_plan.planStages(40, 1, 2, 2, .{}, null);
    var coord = try PpCoordinator.init(alloc, io, plan, &handles, null, .{
        .max_chunk = 16,
        .micro_chunk = 16,
        .max_active_seqs = 4,
        .owns_stages = false,
        .owns_mesh = false,
    });
    defer coord.deinit();

    const prompt = [_]u32{ 1, 2, 3 };
    for (0..3) |_| {
        _ = try coord.enqueue(&prompt, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
    }
    while (!coord.slots[0].prefill_done or !coord.slots[1].prefill_done or !coord.slots[2].prefill_done) {
        try t.expect(try coord.step());
        const ds = try coord.takeDeltas(alloc);
        alloc.free(ds);
    }
    const singles_before_dec = mocks[1].single_calls;
    const batches_before_dec = mocks[1].batch_calls;
    const exp_tok0: u32 = coord.slots[0].last_token + 1;
    const exp_tok1: u32 = coord.slots[1].last_token + 1;
    const exp_tok2: u32 = coord.slots[2].last_token + 1;
    try t.expect(try coord.step());
    const ds1 = try coord.takeDeltas(alloc);
    defer alloc.free(ds1);
    try t.expectEqual(batches_before_dec + 1, mocks[0].batch_calls);
    try t.expectEqual(batches_before_dec + 1, mocks[1].batch_calls);
    try t.expectEqual(@as(usize, 3), mocks[1].last_batch_len);
    try t.expectEqual(singles_before_dec, mocks[1].single_calls);
    try t.expectEqual(@as(usize, 3), ds1.len);
    try t.expectEqual(exp_tok0, ds1[0].token_id);
    try t.expectEqual(exp_tok1, ds1[1].token_id);
    try t.expectEqual(exp_tok2, ds1[2].token_id);

    try t.expect(try coord.step());
    const ds2 = try coord.takeDeltas(alloc);
    defer alloc.free(ds2);
    try t.expectEqual(batches_before_dec + 2, mocks[1].batch_calls);
    try t.expectEqual(@as(usize, 3), ds2.len);
    try t.expectEqual(exp_tok0 + 1, ds2[0].token_id);
    try t.expectEqual(exp_tok1 + 1, ds2[1].token_id);
    try t.expectEqual(exp_tok2 + 1, ds2[2].token_id);
}
