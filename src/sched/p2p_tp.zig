const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
pub const policy = @import("tp_policy.zig");

const nowNs = util.common.nowNs;
const HANDOFF_RING_LEN: usize = 32;

comptime {
    if (@sizeOf(abi.Hix2P2pState) != 200) @compileError("Hix2P2pState size mismatch");
    if (@sizeOf(abi.Hix2P2pAllReduceArgs) != 40) @compileError("Hix2P2pAllReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2P2pAllReducePipeArgs) != 88) @compileError("Hix2P2pAllReducePipeArgs size mismatch");
    if (@sizeOf(abi.Hix2P2pArgmaxArgs) != 48) @compileError("Hix2P2pArgmaxArgs size mismatch");
}

pub fn pickBlocks(staged_bytes: usize, world: u32) u32 {
    _ = world;
    if (staged_bytes <= 16384) return 4;
    if (staged_bytes <= 65536) return 8;
    if (staged_bytes <= 262144) return 16;
    if (staged_bytes <= 524288) return 32;
    return 72;
}

pub fn pickArgmaxBlocks(rows: usize) u32 {
    if (rows <= 256) return 1;
    if (rows <= 4096) return 4;
    return 16;
}

/// Derive balanced PCIe-switch/island group size G from live GPU topology (`buses`, `numa_nodes`).
/// Returns 0 when GPUs do not form >= 2 balanced contiguous islands of size >= 2.
pub fn deriveHierGroupSize(world: u32, pcie_buses: []const u32, numa_nodes: []const i32) u32 {
    if (world < 4 or pcie_buses.len < world or numa_nodes.len < world) return 0;
    var g_cand: u32 = world / 2;
    while (g_cand >= 2) : (g_cand -= 1) {
        if ((world % g_cand) != 0) continue;
        const n_isl = world / g_cand;
        if (n_isl < 2) continue;

        // Primary: PCIe bus clustering (contiguous islands within 0x10 bus span, distinct across islands).
        var any_bus_nz = false;
        for (0..world) |r| if (pcie_buses[r] != 0) {
            any_bus_nz = true;
            break;
        };
        if (any_bus_nz) {
            var ok = true;
            var max_intra_step: u32 = 0;
            var isl_lo: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            var isl_hi: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            for (0..n_isl) |isl| {
                const base = isl * g_cand;
                var lo: u32 = pcie_buses[base];
                var hi: u32 = lo;
                for (1..g_cand) |k| {
                    const prev = pcie_buses[base + k - 1];
                    const b = pcie_buses[base + k];
                    const step = if (b >= prev) b - prev else prev - b;
                    if (step > max_intra_step) max_intra_step = step;
                    if (b < lo) lo = b;
                    if (b > hi) hi = b;
                }
                if (hi - lo > 0x10) {
                    ok = false;
                    break;
                }
                isl_lo[isl] = lo;
                isl_hi[isl] = hi;
            }
            if (ok) {
                for (0..n_isl) |i| {
                    for (i + 1..n_isl) |j| {
                        const gap = if (isl_lo[j] > isl_hi[i])
                            isl_lo[j] - isl_hi[i]
                        else if (isl_lo[i] > isl_hi[j])
                            isl_lo[i] - isl_hi[j]
                        else
                            0;
                        // Accept either a large bus window gap (> 0x10) or a clear jump above intra-switch stride
                        // (e.g. par1-cs25 cb/d9 switches: cf,d2,d5,d8 | dd,e0,e3,e6 -> stride 3, inter-switch gap 5).
                        if (gap <= 0x10 and (max_intra_step == 0 or gap <= max_intra_step)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                }
                if (ok) return g_cand;
            }
        }

        // Secondary: balanced distinct NUMA/root clusters when PCIe bus info is absent.
        var ok_numa = true;
        var isl_numa: [abi.HIX2_TP_MAX_WORLD]i32 = undefined;
        for (0..n_isl) |isl| {
            const base = isl * g_cand;
            const n0 = numa_nodes[base];
            if (n0 < 0) {
                ok_numa = false;
                break;
            }
            for (1..g_cand) |k| {
                if (numa_nodes[base + k] != n0) {
                    ok_numa = false;
                    break;
                }
            }
            if (!ok_numa) break;
            for (0..isl) |prev| {
                if (isl_numa[prev] == n0) {
                    ok_numa = false;
                    break;
                }
            }
            if (!ok_numa) break;
            isl_numa[isl] = n0;
        }
        if (ok_numa) return g_cand;
    }
    return 0;
}

pub const HIER_I8_GROUP_ELEMS: u64 = 32;
pub const HIER_I8_GROUP_BYTES: u64 = 36; // 32x int8 + float32 scale
pub const HIER_PREFILL_MIN_ELEMS: usize = 32768; // e.g. M>=6 * H=5120

/// Production hierarchical wire-mode selector: always returns exact FP32 cross-island
/// subtotals (`mode=2`) so neither `coded_u4` (`mode=0`, rounds subtotals to FP16) nor
/// `int8_g32` (`mode=1`) introduces intermediate rounding in TP reductions.
/// Use `allReduceHierCodedU4ExperimentalF16` / `allReduceHierI8ExperimentalF16` for self-tests.
pub fn selectHierWireMode(
    hier_prefill_mode: util.env.HierPrefillMode,
    coded_mode: policy.CodedMode,
    chunk: usize,
) u32 {
    _ = hier_prefill_mode;
    _ = coded_mode;
    _ = chunk;
    return 2;
}

pub fn hierCrossMaxBytes(chunk_elems: u64, wire_mode: u32) u64 {
    return switch (wire_mode) {
        2 => chunk_elems * 4,
        1 => (chunk_elems / HIER_I8_GROUP_ELEMS) * HIER_I8_GROUP_BYTES + 96,
        else => (chunk_elems / policy.CODED_U4_TILE_ELEMS) * policy.CODED_U4_TILE_SLOT_BYTES + 96,
    };
}

pub fn hierFitsHalfSlot(chunk: usize, hier_g: u32, wire_mode: u32, max_bytes: usize) bool {
    if (hier_g < 2 or (max_bytes & 15) != 0) return false;
    const chunk_vecs: u64 = (@as(u64, chunk) + 7 + (@as(u64, hier_g) - 1) * 8) / (8 * @as(u64, hier_g));
    const chunk_elems: u64 = chunk_vecs * 8;
    const shard_bytes: u64 = chunk_elems * 2;
    const half_slot: u64 = (@as(u64, max_bytes) >> 1) & ~@as(u64, 255);
    const cross_bytes: u64 = hierCrossMaxBytes(chunk_elems, wire_mode);
    return (half_slot >= shard_bytes) and (half_slot + cross_bytes <= max_bytes);
}

pub const TpInitOpts = struct {
    p2p_mode: ?policy.P2pMode = null,
    shards_raw: ?[]const u8 = null,
    piecewise_mode: ?policy.PiecewiseMode = null,
    coded_mode: ?policy.CodedMode = null,
    hier_mode: ?util.env.AutoToggle = null,
    hier_prefill_mode: ?util.env.HierPrefillMode = null,
    prio_queue: ?bool = null,
    log_config: bool = true,
};

fn toPolicyP2pMode(m: util.env.P2pMode) policy.P2pMode {
    return switch (m) {
        .auto => .auto,
        .on => .on,
        .off => .off,
    };
}

fn toPolicyPiecewiseMode(m: util.env.PiecewiseMode) policy.PiecewiseMode {
    return switch (m) {
        .auto => .auto,
        .off => .off,
        .on => .on,
    };
}

fn toPolicyCodedMode(m: util.env.CodedMode) policy.CodedMode {
    return switch (m) {
        .auto => .auto,
        .off => .off,
        .u4 => .u4,
    };
}

pub const TpGroup = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    world: u32,
    max_bytes: usize,
    mem_kind: hal.MemKind,
    gpu_indices: [abi.HIX2_TP_MAX_WORLD]u32,
    queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle,
    sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal,
    ar_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_ti8_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_f32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_pipe_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_pipe_f32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_pipe_bf16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_coded_u4_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_coded_u4_bf16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_wht6_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_wht6_bf16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_hier_f16: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    hier_mode: util.env.AutoToggle = .auto,
    hier_prefill_mode: util.env.HierPrefillMode = .auto,
    hier_group_size: u32 = 0,
    use_ti8: bool,
    host_mailbox: bool,
    p2p_mode: policy.P2pMode,
    piecewise_mode: policy.PiecewiseMode,
    coded_mode: policy.CodedMode,
    prio_queue: bool,
    prio_queue_handoff: bool,
    has_asymmetric_shards: bool,
    shard_weights: [abi.HIX2_TP_MAX_WORLD]f64,
    pcie_rates_gbs: [abi.HIX2_TP_MAX_WORLD]f64,
    numa_nodes: [abi.HIX2_TP_MAX_WORLD]i32,
    ag_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    argmax_f32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    zero_u32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    stage_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    arrive_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    seq_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    timeout_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    report_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    state_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    state_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    handoff_ring: ?[][HANDOFF_RING_LEN]hal.Signal = null,
    done_ring: ?[][HANDOFF_RING_LEN]hal.Signal = null,
    done_armed: [abi.HIX2_TP_MAX_WORLD][HANDOFF_RING_LEN]bool = @splat(@splat(false)),
    handoff_seq: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        gpu_list: []const u32,
        max_bytes_in: usize,
    ) !TpGroup {
        return initWithOpts(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, max_bytes_in, .{});
    }

    fn allocAndMapStage(
        device: hal.DeviceHAL,
        w: u32,
        total_stage_bytes: usize,
        stage_kind: hal.MemKind,
        stage_bufs: *[abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    ) !void {
        var alloc_count: usize = 0;
        errdefer for (0..alloc_count) |i| {
            device.freeMem(stage_bufs[i]);
        };
        for (0..w) |r| {
            stage_bufs[r] = try device.allocMem(@intCast(r), total_stage_bytes, stage_kind);
            alloc_count += 1;
        }
        if (w > 1) {
            for (0..w) |src| {
                for (0..w) |dst| {
                    if (src == dst) continue;
                    const va = try device.enablePeerAccess(@intCast(src), @intCast(dst), stage_bufs[src]);
                    if (va != stage_bufs[src].va) return error.InvalidGpu;
                }
            }
        }
    }

    pub fn initWithOpts(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        gpu_list: []const u32,
        max_bytes_in: usize,
        init_opts: TpInitOpts,
    ) !TpGroup {
        const w: u32 = @intCast(gpu_list.len);
        if (w == 0 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidGpu;
        if (topo.num_gpus != w) return error.InvalidGpu;
        const max_bytes = (@max(max_bytes_in, 4096) + 255) & ~@as(usize, 255);

        const use_ti8 = util.env.getP2pUseTi8();
        const p2p_mode = init_opts.p2p_mode orelse toPolicyP2pMode(util.env.getP2pMode());
        const shards_raw = init_opts.shards_raw orelse util.env.getP2pShardsRaw();
        const piecewise_mode = init_opts.piecewise_mode orelse toPolicyPiecewiseMode(util.env.getP2pPiecewiseMode());
        const coded_mode = init_opts.coded_mode orelse toPolicyCodedMode(util.env.getP2pCodedMode());
        const hier_mode = init_opts.hier_mode orelse util.env.getP2pHierMode();
        const hier_prefill_mode = init_opts.hier_prefill_mode orelse util.env.getP2pHierPrefillMode();
        const prio_mode = init_opts.prio_queue orelse util.env.getTpPrioQueueMode();
        const prio_queue = prio_mode orelse true;
        const prio_queue_handoff = (prio_mode == true);

        var self = TpGroup{
            .allocator = allocator,
            .device = device,
            .world = w,
            .max_bytes = max_bytes,
            .mem_kind = mem_kind,
            .gpu_indices = @splat(0),
            .queues = undefined,
            .sigs = undefined,
            .ar_f16 = undefined,
            .ar_ti8_f16 = undefined,
            .ar_f32 = undefined,
            .ar_pipe_f16 = undefined,
            .ar_pipe_f32 = undefined,
            .ar_pipe_bf16 = undefined,
            .ar_coded_u4_f16 = undefined,
            .ar_coded_u4_bf16 = undefined,
            .ar_wht6_f16 = undefined,
            .ar_wht6_bf16 = undefined,
            .use_ti8 = use_ti8,
            .host_mailbox = (p2p_mode == .off),
            .p2p_mode = p2p_mode,
            .piecewise_mode = piecewise_mode,
            .coded_mode = coded_mode,
            .hier_mode = hier_mode,
            .hier_prefill_mode = hier_prefill_mode,
            .prio_queue = prio_queue,
            .prio_queue_handoff = prio_queue_handoff,
            .has_asymmetric_shards = false,
            .shard_weights = @splat(0.0),
            .pcie_rates_gbs = @splat(0.0),
            .numa_nodes = @splat(-1),
            .ag_f16 = undefined,
            .argmax_f32 = undefined,
            .zero_u32 = undefined,
            .stage_bufs = undefined,
            .arrive_bufs = undefined,
            .seq_bufs = undefined,
            .timeout_bufs = undefined,
            .report_bufs = undefined,
            .state_bufs = undefined,
            .state_vas = @splat(0),
        };
        var pcie_buses: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
        for (gpu_list, 0..) |gi, r| {
            self.gpu_indices[r] = gi;
            const info = device.gpuInfo(@intCast(r));
            pcie_buses[r] = (info.location_id >> 8) & 0xFF;
            if (info.drm_render_minor > 0) {
                const probed = policy.probeSysfsGpuInfo(allocator, io, info.drm_render_minor);
                self.pcie_rates_gbs[r] = probed.bw_gbs;
                self.numa_nodes[r] = probed.numa_node;
            }
        }
        self.hier_group_size = deriveHierGroupSize(w, pcie_buses[0..w], self.numa_nodes[0..w]);

        self.has_asymmetric_shards = policy.resolveShardWeights(
            shards_raw,
            self.pcie_rates_gbs[0..w],
            w,
            &self.shard_weights,
        ) catch |err| {
            std.debug.print("[P2P] invalid HIX2_P2P_SHARDS '{s}': {s}\n", .{ shards_raw orelse "", @errorName(err) });
            return err;
        };

        if (w > 1 and p2p_mode == .auto) {
            for (0..w) |src| {
                for (0..w) |dst| {
                    if (src == dst) continue;
                    if (!device.canAccessPeer(@intCast(src), @intCast(dst))) {
                        self.host_mailbox = true;
                        break;
                    }
                }
                if (self.host_mailbox) break;
            }
        }

        const q_prio: hal.QueuePriority = if (prio_queue) .high else .normal;
        for (0..w) |r| {
            const dev: u32 = @intCast(r);
            self.queues[r] = try device.createQueue(dev, q_prio);
            self.sigs[r] = try device.allocSignal(dev);
            const mod = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "p2p_allreduce.hsaco");
            self.ar_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_f16");
            self.ar_ti8_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_ti8_f16");
            self.ar_f32[r] = try device.getKernel(mod, "hix2_p2p_allreduce_f32");
            self.ar_pipe_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_pipe_f16");
            self.ar_pipe_f32[r] = try device.getKernel(mod, "hix2_p2p_allreduce_pipe_f32");
            self.ar_pipe_bf16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_pipe_bf16");
            self.ar_coded_u4_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_coded_u4_f16");
            self.ar_coded_u4_bf16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_coded_u4_bf16");
            self.ar_wht6_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_wht6_f16");
            self.ar_wht6_bf16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_wht6_bf16");
            self.ar_hier_f16[r] = device.getKernel(mod, "hix2_p2p_hier_4x2_allreduce_f16") catch null;
            self.ag_f16[r] = try device.getKernel(mod, "hix2_p2p_allgather_f16");
            self.argmax_f32[r] = try device.getKernel(mod, "hix2_p2p_argmax_f32");
            self.zero_u32[r] = try device.getKernel(mod, "hix2_p2p_zero_u32");

            self.arrive_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.seq_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.timeout_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.report_bufs[r] = try device.allocMem(dev, 4096, .host_pinned);
            self.state_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.state_vas[r] = if (w > 1) self.state_bufs[r].va else 0;
        }

        const p2p_kind: hal.MemKind = if (topo.backend == .kfd_aql) .device_uncached else .device_cached;
        const stage_bytes = 2 * @as(usize, w) * max_bytes;
        const total_stage_bytes = stage_bytes + abi.HIX2_AR_FLAG_PAGE;

        if (!self.host_mailbox) {
            allocAndMapStage(device, w, total_stage_bytes, p2p_kind, &self.stage_bufs) catch |err| {
                if (p2p_mode != .auto) return err;
                self.host_mailbox = true;
                try allocAndMapStage(device, w, total_stage_bytes, .host_pinned, &self.stage_bufs);
            };
        } else {
            try allocAndMapStage(device, w, total_stage_bytes, .host_pinned, &self.stage_bufs);
        }

        if (prio_queue_handoff and w > 1) {
            const h_ring = try allocator.alloc([HANDOFF_RING_LEN]hal.Signal, w);
            errdefer allocator.free(h_ring);
            const d_ring = try allocator.alloc([HANDOFF_RING_LEN]hal.Signal, w);
            errdefer allocator.free(d_ring);
            for (0..w) |r| {
                for (0..HANDOFF_RING_LEN) |s| {
                    h_ring[r][s] = try device.allocSignal(@intCast(r));
                    d_ring[r][s] = try device.allocSignal(@intCast(r));
                }
            }
            self.handoff_ring = h_ring;
            self.done_ring = d_ring;
        }

        var peer_stage_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var peer_flags_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            peer_stage_vas[r] = self.stage_bufs[r].va;
            peer_flags_vas[r] = self.stage_bufs[r].va + stage_bytes;
        }

        // Initialize Hix2P2pState + zero all control & flag pages on each rank.
        const zeros: [4096]u8 = @splat(0);
        const state_flags: u32 = if (self.host_mailbox) abi.HIX2_P2P_FLAG_HOST_MAILBOX else 0;
        for (0..w) |r| {
            try device.copyH2D(self.arrive_bufs[r], 0, &zeros);
            try device.copyH2D(self.seq_bufs[r], 0, &zeros);
            try device.copyH2D(self.timeout_bufs[r], 0, &zeros);
            @memset(self.report_bufs[r].host_ptr.?[0..64], 0);

            const st = abi.Hix2P2pState{
                .peer_stage_va = peer_stage_vas,
                .peer_flags_va = peer_flags_vas,
                .arrive_va = self.arrive_bufs[r].va,
                .seq_va = self.seq_bufs[r].va,
                .timeout_va = self.timeout_bufs[r].va,
                .report_va = self.report_bufs[r].va,
                .max_bytes = max_bytes,
                .wait_ticks = abi.HIX2_AR_WAIT_MS * 100_000,
                .ticks_per_ms = 100_000,
                .rank = @intCast(r),
                .world = w,
                .pace = 0,
                .pad = state_flags,
            };
            try device.copyH2D(self.state_bufs[r], 0, std.mem.asBytes(&st));

            const z_flag = abi.Hix2ZeroU32Args{
                .va = self.stage_bufs[r].va + stage_bytes,
                .n_words = abi.HIX2_AR_FLAG_PAGE / 4,
                .pad = 0,
            };
            try device.submitKernel(self.queues[r], self.zero_u32[r], .{ 4, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&z_flag), &self.sigs[r]);
        }
        for (0..w) |r| {
            try device.waitSignal(self.queues[r], &self.sigs[r], 5_000_000_000);
        }
        if (init_opts.log_config and w > 1) {
            std.debug.print("[P2P] world={d} transport={s} hier={s}(G={d},pf={s}) asym_shards={} coded={s} piecewise={s} prio_handoff={}\n", .{
                w,
                if (self.host_mailbox) "host_mailbox" else "p2p_bar",
                @tagName(hier_mode),
                self.hier_group_size,
                @tagName(hier_prefill_mode),
                self.has_asymmetric_shards,
                @tagName(coded_mode),
                @tagName(piecewise_mode),
                prio_queue_handoff,
            });
        }
        return self;
    }

    pub fn deinit(self: *TpGroup) void {
        if (self.handoff_ring) |h_ring| {
            for (0..self.world) |r| {
                for (0..HANDOFF_RING_LEN) |s| {
                    self.device.freeSignal(@intCast(r), h_ring[r][s]);
                }
            }
            self.allocator.free(h_ring);
        }
        if (self.done_ring) |d_ring| {
            for (0..self.world) |r| {
                for (0..HANDOFF_RING_LEN) |s| {
                    self.device.freeSignal(@intCast(r), d_ring[r][s]);
                }
            }
            self.allocator.free(d_ring);
        }
        for (0..self.world) |r| {
            self.device.destroyQueue(self.queues[r]);
            self.device.freeSignal(@intCast(r), self.sigs[r]);
        }
        // Free peer-mapped stage_bufs while all devices remain initialized.
        for (0..self.world) |r| {
            self.device.freeMem(self.state_bufs[r]);
            self.device.freeMem(self.report_bufs[r]);
            self.device.freeMem(self.timeout_bufs[r]);
            self.device.freeMem(self.seq_bufs[r]);
            self.device.freeMem(self.arrive_bufs[r]);
            self.device.freeMem(self.stage_bufs[r]);
        }
    }

    pub fn checkAbort(self: *const TpGroup) !void {
        for (0..self.world) |r| {
            const p: *const u64 = @ptrCast(@alignCast(self.report_bufs[r].host_ptr.?));
            const code = @atomicLoad(u64, p, .monotonic);
            if ((code & 1) != 0) {
                const phase: u32 = @truncate((code >> 8) & 0xF);
                const peer: u32 = @truncate((code >> 12) & 0xF);
                const ms: u64 = ((code >> 16) & 0xFFFF) * 16;
                const seq: u32 = @truncate(code >> 32);
                std.debug.print("[P2P ABORT] rank={d} phase={d} peer={d} seq={d} wait~={d}ms code=0x{x}\n", .{
                    r, phase, peer, seq, ms, code,
                });
                return error.P2pTimeoutAbort;
            }
        }
    }

    fn needsLinkHold(self: *const TpGroup, ext_queues: ?[]const hal.QueueHandle, sync_host: bool) bool {
        if (self.device.vtable.linkHold == null) return false;
        // Preserve the SDMA link gate whenever SDMA lanes are active: external compute queues
        // order compute packets, not KFD's independent SDMA copy queues.
        if (self.device.vtable.sdmaSupported != null) {
            for (0..self.world) |r| {
                const dev: u32 = @intCast(r);
                if (self.device.sdmaSupported(dev, .bulk) or self.device.sdmaSupported(dev, .prefetch)) {
                    return true;
                }
            }
            return false;
        }
        // Without active SDMA (no sdmaSupported probe), non-capturing async prefill collectives
        // on ext_queues when prio_queue_handoff=false are serialized on ext_queues; skip
        // redundant per-collective linkHold barriers there.
        if (!self.prio_queue_handoff and !sync_host and ext_queues != null) {
            const qs = ext_queues.?;
            var capturing = false;
            for (0..self.world) |r| {
                if (self.device.isCapturingQueue(qs[r])) {
                    capturing = true;
                    break;
                }
            }
            if (!capturing) return false;
        }
        return true;
    }

    fn holdAllLinks(self: *TpGroup, ext_queues: ?[]const hal.QueueHandle, sync_host: bool) hal.Error!usize {
        if (!self.needsLinkHold(ext_queues, sync_host)) return 0;
        var held: usize = 0;
        errdefer self.releaseAllLinks(ext_queues, held) catch {};
        for (0..self.world) |r| {
            const q = if (ext_queues) |qs| qs[r] else self.queues[r];
            try self.device.linkHold(q, true);
            held += 1;
        }
        return held;
    }

    fn releaseAllLinks(self: *TpGroup, ext_queues: ?[]const hal.QueueHandle, count: usize) hal.Error!void {
        if (count == 0) return;
        var first_err: ?hal.Error = null;
        for (0..count) |r| {
            const q = if (ext_queues) |qs| qs[r] else self.queues[r];
            self.device.linkHold(q, false) catch |err| {
                if (first_err == null) first_err = err;
            };
        }
        if (first_err) |err| return err;
    }

    fn dispatchCollectiveKernel(
        self: *TpGroup,
        r: usize,
        kern: hal.KernelDesc,
        nblocks: u32,
        arg_bytes: []const u8,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
        slot_idx: usize,
    ) !hal.QueueHandle {
        const direct_q = if (ext_queues) |qs| qs[r] else self.queues[r];
        const need_sys_rel = sync_host or (ext_sigs != null);
        const opts: hal.DispatchOpts = .{
            .acquire = if (sync_host) .system else .agent,
            .release = if (need_sys_rel) .system else .agent,
            .flush_doorbell = true,
        };
        const ext_sig: ?*hal.Signal = if (ext_sigs) |ss| &ss[r] else null;
        const sig: ?*hal.Signal = ext_sig orelse if (sync_host) &self.sigs[r] else null;
        const use_handoff = self.prio_queue_handoff and
            ext_queues != null and
            !self.device.isCapturingQueue(direct_q);

        if (!use_handoff) {
            try self.device.submitKernelEx(direct_q, kern, .{ nblocks, 1, 1 }, .{ 256, 1, 1 }, 0, arg_bytes, sig, opts);
            return direct_q;
        }

        const h_ring = self.handoff_ring.?;
        const d_ring = self.done_ring.?;
        if (self.done_armed[r][slot_idx]) {
            if (!self.device.pollSignal(&d_ring[r][slot_idx])) {
                try self.device.waitSignal(self.queues[r], &d_ring[r][slot_idx], 65_000_000_000);
            }
            self.done_armed[r][slot_idx] = false;
        }
        try self.device.submitBarrierEx(direct_q, &.{}, &h_ring[r][slot_idx], .{
            .barrier = true,
            .acquire = .agent,
            .release = .agent,
            .flush_doorbell = true,
        });
        try self.device.submitBarrierEx(self.queues[r], &.{h_ring[r][slot_idx]}, null, .{
            .barrier = true,
            .acquire = .agent,
            .release = .agent,
            .flush_doorbell = false,
        });
        if (sync_host) {
            try self.device.submitKernelEx(self.queues[r], kern, .{ nblocks, 1, 1 }, .{ 256, 1, 1 }, 0, arg_bytes, sig, opts);
            return self.queues[r];
        }
        try self.device.submitKernelEx(self.queues[r], kern, .{ nblocks, 1, 1 }, .{ 256, 1, 1 }, 0, arg_bytes, &d_ring[r][slot_idx], .{
            .acquire = .agent,
            .release = .agent,
            .flush_doorbell = true,
        });
        self.done_armed[r][slot_idx] = true;
        try self.device.submitBarrierEx(direct_q, &.{d_ring[r][slot_idx]}, ext_sig, .{
            .barrier = true,
            .acquire = .agent,
            .release = if (ext_sig != null) .system else .agent,
            .flush_doorbell = true,
        });
        return direct_q;
    }

    fn selectLegacyAllReduceKernel(self: *const TpGroup, r: usize, dtype: policy.Dtype, use_ti8_kern: bool) hal.KernelDesc {
        return switch (dtype) {
            .f16 => if (use_ti8_kern) self.ar_ti8_f16[r] else self.ar_f16[r],
            .f32 => self.ar_f32[r],
            .bf16 => self.ar_pipe_bf16[r],
        };
    }

    fn selectPipeKernel(self: *const TpGroup, r: usize, dtype: policy.Dtype, kind: policy.ArKernelKind) hal.KernelDesc {
        return switch (kind) {
            .pipe_exact => switch (dtype) {
                .f16 => self.ar_pipe_f16[r],
                .f32 => self.ar_pipe_f32[r],
                .bf16 => self.ar_pipe_bf16[r],
            },
            .coded_u4 => switch (dtype) {
                .f16 => self.ar_coded_u4_f16[r],
                .bf16 => self.ar_coded_u4_bf16[r],
                .f32 => self.ar_pipe_f32[r],
            },
            .legacy_ti8 => self.ar_ti8_f16[r],
            .legacy_one_or_two_shot => self.selectLegacyAllReduceKernel(r, dtype, false),
        };
    }

    /// Submits FP16/FP32/BF16 P2P/host-mailbox all-reduce on all `W` queues BEFORE waiting on any rank!
    fn submitAllReduceTyped(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        dtype: policy.Dtype,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        if (self.world <= 1 or n_elems == 0) return;
        if (in_vas.len < self.world or out_vas.len < self.world) return error.InvalidArgs;
        const elem_bytes = dtype.elemBytes();
        const max_chunk_elems = self.max_bytes / elem_bytes;
        const held_n = try self.holdAllLinks(ext_queues, sync_host);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(ext_queues, held_n) catch {};
        var off: usize = 0;
        while (off < n_elems) {
            const chunk = @min(max_chunk_elems, n_elems - off);
            const nblocks = pickBlocks(chunk * elem_bytes, self.world);
            const plan = policy.selectAllReduceStrategy(
                dtype,
                @intCast(chunk),
                self.world,
                self.max_bytes,
                sync_host,
                self.use_ti8,
                self.has_asymmetric_shards,
                self.piecewise_mode,
                self.coded_mode,
                self.host_mailbox,
                self.shard_weights[0..self.world],
            );

            const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
            self.handoff_seq +%= 1;

            const hier_g: u32 = if (self.hier_group_size >= 2 and self.hier_group_size <= self.world)
                self.hier_group_size
            else if (self.hier_mode == .on and self.world >= 4 and (self.world & 1) == 0)
                self.world / 2
            else
                0;
            const hier_wire_mode: u32 = selectHierWireMode(self.hier_prefill_mode, self.coded_mode, chunk);
            const hier_fits = hierFitsHalfSlot(chunk, hier_g, hier_wire_mode, self.max_bytes);
            const use_hier = (dtype == .f16) and
                !self.host_mailbox and
                !self.has_asymmetric_shards and
                (self.ar_hier_f16[0] != null) and
                (chunk >= 4096) and
                hier_fits and
                switch (self.hier_mode) {
                    .off => false,
                    .on => true,
                    .auto => (self.hier_group_size >= 2),
                };

            var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
            for (0..self.world) |r| {
                if (use_hier) {
                    // Default to exact FP32 cross-island subtotals (mode 2) with ascending rank/island order.
                    const wire_mode: u32 = hier_wire_mode;
                    const cfg_g: u32 = if (self.hier_group_size >= 2) self.hier_group_size else 0;
                    const args = abi.Hix2P2pAllReduceArgs{
                        .p2p_state_va = self.state_vas[r],
                        .in_va = in_vas[r] + off * elem_bytes,
                        .out_va = out_vas[r] + off * elem_bytes,
                        .n_elems = @intCast(chunk),
                        .n_blocks = nblocks,
                        .dtype = @backingInt(dtype),
                        .pad = wire_mode | (cfg_g << 4),
                    };
                    wait_qs[r] = try self.dispatchCollectiveKernel(r, self.ar_hier_f16[r].?, nblocks, std.mem.asBytes(&args), ext_queues, ext_sigs, sync_host, slot_idx);
                    continue;
                }
                switch (plan.kernel) {
                    .legacy_one_or_two_shot, .legacy_ti8 => {
                        const kern = self.selectLegacyAllReduceKernel(r, dtype, plan.kernel == .legacy_ti8);
                        const args = abi.Hix2P2pAllReduceArgs{
                            .p2p_state_va = self.state_vas[r],
                            .in_va = in_vas[r] + off * elem_bytes,
                            .out_va = out_vas[r] + off * elem_bytes,
                            .n_elems = @intCast(chunk),
                            .n_blocks = nblocks,
                            .dtype = @backingInt(dtype),
                            .pad = 0,
                        };
                        wait_qs[r] = try self.dispatchCollectiveKernel(r, kern, nblocks, std.mem.asBytes(&args), ext_queues, ext_sigs, sync_host, slot_idx);
                    },
                    .pipe_exact, .coded_u4 => {
                        const kern = self.selectPipeKernel(r, dtype, plan.kernel);
                        const args = abi.Hix2P2pAllReducePipeArgs{
                            .p2p_state_va = self.state_vas[r],
                            .in_va = in_vas[r] + off * elem_bytes,
                            .out_va = out_vas[r] + off * elem_bytes,
                            .n_elems = @intCast(chunk),
                            .n_blocks = nblocks,
                            .dtype = @backingInt(dtype),
                            .n_pieces = plan.n_pieces,
                            .shard_off = plan.shards.shard_off,
                            .sh_max = plan.shards.sh_max,
                            .flags = plan.flags,
                            .pad = 0,
                        };
                        wait_qs[r] = try self.dispatchCollectiveKernel(r, kern, nblocks, std.mem.asBytes(&args), ext_queues, ext_sigs, sync_host, slot_idx);
                    },
                }
            }
            if (sync_host) {
                for (0..self.world) |r| {
                    const sig = if (ext_sigs) |ss| &ss[r] else &self.sigs[r];
                    try self.device.waitSignal(wait_qs[r], sig, 65_000_000_000);
                }
                try self.checkAbort();
            }
            off += chunk;
        }
        released = true;
        try self.releaseAllLinks(ext_queues, held_n);
    }

    fn allReduceHierModeExperimentalF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        wire_mode: u32,
    ) !void {
        if (self.world <= 1 or n_elems == 0) return;
        if (in_vas.len < self.world or out_vas.len < self.world) return error.InvalidArgs;
        if (self.host_mailbox or self.has_asymmetric_shards or self.ar_hier_f16[0] == null) return error.UnsupportedTopology;
        const hier_g: u32 = if (self.hier_group_size >= 2 and self.hier_group_size <= self.world)
            self.hier_group_size
        else if (self.world >= 4 and (self.world & 1) == 0)
            self.world / 2
        else
            return error.UnsupportedTopology;
        const max_chunk_elems = self.max_bytes / 2;
        const held_n = try self.holdAllLinks(null, true);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(null, held_n) catch {};
        var off: usize = 0;
        while (off < n_elems) {
            const chunk = @min(max_chunk_elems, n_elems - off);
            if (!hierFitsHalfSlot(chunk, hier_g, wire_mode, self.max_bytes)) return error.InvalidChunkSize;
            const nblocks = pickBlocks(chunk * 2, self.world);
            const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
            self.handoff_seq +%= 1;
            const cfg_g: u32 = if (self.hier_group_size >= 2) self.hier_group_size else 0;
            var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
            for (0..self.world) |r| {
                const args = abi.Hix2P2pAllReduceArgs{
                    .p2p_state_va = self.state_vas[r],
                    .in_va = in_vas[r] + off * 2,
                    .out_va = out_vas[r] + off * 2,
                    .n_elems = @intCast(chunk),
                    .n_blocks = nblocks,
                    .dtype = @backingInt(policy.Dtype.f16),
                    .pad = (wire_mode & 3) | (cfg_g << 4),
                };
                wait_qs[r] = try self.dispatchCollectiveKernel(r, self.ar_hier_f16[r].?, nblocks, std.mem.asBytes(&args), null, null, true, slot_idx);
            }
            for (0..self.world) |r| {
                try self.device.waitSignal(wait_qs[r], &self.sigs[r], 65_000_000_000);
            }
            try self.checkAbort();
            off += chunk;
        }
        released = true;
        try self.releaseAllLinks(null, held_n);
    }

    /// Experimental `coded_u4` hierarchical helper (rounds island subtotals to FP16 before
    /// cross-island reduction). Strictly for explicit self-testing / microbenchmarking.
    pub fn allReduceHierCodedU4ExperimentalF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        return self.allReduceHierModeExperimentalF16(in_vas, out_vas, n_elems, 0);
    }

    /// Experimental lossy FP32-scaled `int8_g32` hierarchical cross-island helper strictly
    /// for explicit kernel self-testing / microbenchmarking. Excluded from production TP reductions.
    pub fn allReduceHierI8ExperimentalF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        return self.allReduceHierModeExperimentalF16(in_vas, out_vas, n_elems, 1);
    }

    /// Lossy WHT6 rotated 6-bit collective helper strictly for explicit kernel self-testing.
    /// Excluded from `selectAllReduceStrategy` and all exact TP model reductions.
    pub fn allReduceWht6ExperimentalF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        if (self.world <= 1 or n_elems == 0) return;
        if (in_vas.len < self.world or out_vas.len < self.world) return error.InvalidArgs;
        const max_chunk_elems = self.max_bytes / 2;
        if (!policy.wht6FitsSlot(@intCast(@min(max_chunk_elems, n_elems)), self.max_bytes)) return error.InvalidChunkSize;
        const held_n = try self.holdAllLinks(null, true);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(null, held_n) catch {};
        var off: usize = 0;
        while (off < n_elems) {
            const chunk = @min(max_chunk_elems, n_elems - off);
            if (!policy.wht6FitsSlot(@intCast(chunk), self.max_bytes)) return error.InvalidChunkSize;
            const nblocks = pickBlocks(chunk * 2, self.world);
            const shards = policy.computeShardTable(@intCast(chunk), self.world, policy.CODED_U4_TILE_ELEMS, self.shard_weights[0..self.world]);
            const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
            self.handoff_seq +%= 1;

            var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
            for (0..self.world) |r| {
                const args = abi.Hix2P2pAllReducePipeArgs{
                    .p2p_state_va = self.state_vas[r],
                    .in_va = in_vas[r] + off * 2,
                    .out_va = out_vas[r] + off * 2,
                    .n_elems = @intCast(chunk),
                    .n_blocks = nblocks,
                    .dtype = @backingInt(policy.Dtype.f16),
                    .n_pieces = 1,
                    .shard_off = shards.shard_off,
                    .sh_max = shards.sh_max,
                    .flags = if (self.host_mailbox) 1 else 0,
                    .pad = 0,
                };
                wait_qs[r] = try self.dispatchCollectiveKernel(r, self.ar_wht6_f16[r], nblocks, std.mem.asBytes(&args), null, null, true, slot_idx);
            }
            for (0..self.world) |r| {
                try self.device.waitSignal(wait_qs[r], &self.sigs[r], 65_000_000_000);
            }
            try self.checkAbort();
            off += chunk;
        }
        released = true;
        try self.releaseAllLinks(null, held_n);
    }

    pub fn allReduceF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, .f16, ext_queues, ext_sigs, true);
    }

    pub fn allReduceBF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, .bf16, ext_queues, ext_sigs, true);
    }

    pub fn allReduceF32(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, .f32, ext_queues, ext_sigs, true);
    }

    pub fn allReduceF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, .f16, ext_queues, null, false);
    }

    pub fn allReduceBF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, .bf16, ext_queues, null, false);
    }

    pub fn allReduceF32Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, .f32, ext_queues, null, false);
    }

    fn dispatchAllGatherChunk(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        in_byte_off: usize,
        out_byte_off: usize,
        chunk_elems: usize,
        row_arg: u32,
        stride_arg: u32,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        const nblocks = pickBlocks(chunk_elems * 2, self.world);
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;

        var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        for (0..self.world) |r| {
            const args = abi.Hix2P2pAllReduceArgs{
                .p2p_state_va = self.state_vas[r],
                .in_va = in_vas[r] + in_byte_off,
                .out_va = out_vas[r] + out_byte_off,
                .n_elems = @intCast(chunk_elems),
                .n_blocks = nblocks,
                .dtype = row_arg,
                .pad = stride_arg,
            };
            wait_qs[r] = try self.dispatchCollectiveKernel(r, self.ag_f16[r], nblocks, std.mem.asBytes(&args), ext_queues, ext_sigs, sync_host, slot_idx);
        }
        if (sync_host) {
            for (0..self.world) |r| {
                const sig = if (ext_sigs) |ss| &ss[r] else &self.sigs[r];
                try self.device.waitSignal(wait_qs[r], sig, 65_000_000_000);
            }
            try self.checkAbort();
        }
    }

    /// Submits FP16 P2P all-gather on all `W` queues BEFORE waiting on any rank.
    /// Gathers `[m_rows, row_elems_per_rank]` from each rank into `[m_rows, world * row_elems_per_rank]`
    /// in `out_vas[r]` (`in_vas[r]` and `out_vas[r]` must not alias).
    fn submitAllGatherF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        if (self.world <= 1) return;
        if (in_vas.len < self.world or out_vas.len < self.world) return error.InvalidArgs;
        if (m_rows == 0 or row_elems_per_rank == 0) return;

        const held_n = try self.holdAllLinks(ext_queues, sync_host);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(ext_queues, held_n) catch {};

        const max_chunk_elems = self.max_bytes / 2;
        if (row_elems_per_rank <= max_chunk_elems) {
            const rows_per_chunk = @max(@as(usize, 1), max_chunk_elems / row_elems_per_rank);
            var row_off: usize = 0;
            while (row_off < m_rows) {
                const chunk_rows = @min(rows_per_chunk, m_rows - row_off);
                const chunk_elems = chunk_rows * row_elems_per_rank;
                const row_arg: u32 = if (chunk_rows == 1) 0 else @intCast(row_elems_per_rank);
                try self.dispatchAllGatherChunk(
                    in_vas,
                    out_vas,
                    row_off * row_elems_per_rank * 2,
                    row_off * (@as(usize, self.world) * row_elems_per_rank) * 2,
                    chunk_elems,
                    row_arg,
                    0,
                    ext_queues,
                    ext_sigs,
                    sync_host,
                );
                row_off += chunk_rows;
            }
            released = true;
            try self.releaseAllLinks(ext_queues, held_n);
            return;
        }

        for (0..m_rows) |row| {
            var col_off: usize = 0;
            while (col_off < row_elems_per_rank) {
                const chunk = @min(max_chunk_elems, row_elems_per_rank - col_off);
                try self.dispatchAllGatherChunk(
                    in_vas,
                    out_vas,
                    (row * row_elems_per_rank + col_off) * 2,
                    (row * @as(usize, self.world) * row_elems_per_rank + col_off) * 2,
                    chunk,
                    0,
                    @intCast(row_elems_per_rank),
                    ext_queues,
                    ext_sigs,
                    sync_host,
                );
                col_off += chunk;
            }
        }
        released = true;
        try self.releaseAllLinks(ext_queues, held_n);
    }

    pub fn allGatherF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, 1, n_elems_per_rank, ext_queues, ext_sigs, true);
    }

    pub fn allGatherF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, 1, n_elems_per_rank, ext_queues, null, false);
    }

    pub fn allGatherRowsF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, m_rows, row_elems_per_rank, ext_queues, ext_sigs, true);
    }

    pub fn allGatherRowsF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, m_rows, row_elems_per_rank, ext_queues, null, false);
    }

    fn submitArgmaxF32(
        self: *TpGroup,
        in_val_vas: []const u64,
        in_idx_vas: []const u64,
        out_idx_vas: []const u64,
        vocab_offsets: []const u32,
        n_rows: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        if (self.world <= 1) return;
        const nblocks = pickArgmaxBlocks(n_rows);
        const held_n = try self.holdAllLinks(ext_queues, sync_host);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(ext_queues, held_n) catch {};
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;

        var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        for (0..self.world) |r| {
            const args = abi.Hix2P2pArgmaxArgs{
                .p2p_state_va = self.state_vas[r],
                .in_val_va = in_val_vas[r],
                .in_idx_va = in_idx_vas[r],
                .out_idx_va = out_idx_vas[r],
                .n_rows = @intCast(n_rows),
                .n_blocks = nblocks,
                .vocab_offset = vocab_offsets[r],
                .pad = 0,
            };
            wait_qs[r] = try self.dispatchCollectiveKernel(r, self.argmax_f32[r], nblocks, std.mem.asBytes(&args), ext_queues, ext_sigs, sync_host, slot_idx);
        }
        if (sync_host) {
            for (0..self.world) |r| {
                const sig = if (ext_sigs) |ss| &ss[r] else &self.sigs[r];
                try self.device.waitSignal(wait_qs[r], sig, 65_000_000_000);
            }
            try self.checkAbort();
        }
        released = true;
        try self.releaseAllLinks(ext_queues, held_n);
    }

    pub fn argmaxF32(
        self: *TpGroup,
        in_val_vas: []const u64,
        in_idx_vas: []const u64,
        out_idx_vas: []const u64,
        vocab_offsets: []const u32,
        n_rows: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitArgmaxF32(in_val_vas, in_idx_vas, out_idx_vas, vocab_offsets, n_rows, ext_queues, ext_sigs, true);
    }

    pub fn argmaxF32Async(
        self: *TpGroup,
        in_val_vas: []const u64,
        in_idx_vas: []const u64,
        out_idx_vas: []const u64,
        vocab_offsets: []const u32,
        n_rows: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitArgmaxF32(in_val_vas, in_idx_vas, out_idx_vas, vocab_offsets, n_rows, ext_queues, ext_sigs, false);
    }
};

fn detPatternF64(rank: usize, elem: usize) f64 {
    const x: f64 = @floatFromInt(((rank + 1) * 131 +% elem * 17) & 255);
    return (x - 128.0) * 0.015625;
}

fn f32ToBf16Bits(v: f32) u16 {
    var bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    bits +%= 0x7FFF +% lsb;
    return @truncate(bits >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    const bits: u32 = @as(u32, b) << 16;
    return @bitCast(bits);
}

pub fn runP2pSelfTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_list: []const u32,
    out: anytype,
) !void {
    const w = gpu_list.len;
    if (w < 2) {
        try out.print("Error: --test-p2p requires --gpus with >= 2 GPUs (e.g. --gpus 4,5 or --gpus 4,5,6,7)\n", .{});
        return error.InvalidArgs;
    }

    var same_switch = true;
    const bus0: u32 = (topo.gpus[0].location_id >> 8) & 0xFF;
    const bus_min_slot_a: u32 = 0xCF;
    const bus_max_slot_a: u32 = 0xD8;
    const is_slot_a0 = (bus0 >= bus_min_slot_a and bus0 <= bus_max_slot_a);
    for (1..w) |r| {
        const b = (topo.gpus[r].location_id >> 8) & 0xFF;
        const is_a = (b >= bus_min_slot_a and b <= bus_max_slot_a);
        if (is_a != is_slot_a0) same_switch = false;
    }
    try out.print("[P2P] world={d} same_pex_switch={} buses=", .{ w, same_switch });
    for (0..w) |r| {
        try out.print("0x{x}{s}", .{ (topo.gpus[r].location_id >> 8) & 0xFF, if (r + 1 < w) "," else "\n" });
    }
    try out.flush();

    var grp = try TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, 8 * 1024 * 1024);
    defer grp.deinit();

    // 1. Parity across representative sizes (FP16 & FP32) + rank bit-exactness
    const sizes_bytes = [_]usize{ 4608, 9216, 65536, 524288, 2 * 1024 * 1024 };
    const max_test_bytes: usize = 2 * 1024 * 1024;

    var in_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
    var out_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
    var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
    var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
    for (0..w) |r| {
        in_bufs[r] = try device.allocMem(@intCast(r), max_test_bytes, mem_kind);
        out_bufs[r] = try device.allocMem(@intCast(r), max_test_bytes, mem_kind);
        in_vas[r] = in_bufs[r].va;
        out_vas[r] = out_bufs[r].va;
    }
    defer for (0..w) |r| {
        device.freeMem(in_bufs[r]);
        device.freeMem(out_bufs[r]);
    };

    const host_in = try allocator.alloc(u8, max_test_bytes);
    defer allocator.free(host_in);
    const host_out0 = try allocator.alloc(u8, max_test_bytes);
    defer allocator.free(host_out0);
    const host_out_r = try allocator.alloc(u8, max_test_bytes);
    defer allocator.free(host_out_r);

    // FP16 tests
    for (sizes_bytes) |sz| {
        const n_f16 = sz / 2;
        const h16 = std.mem.bytesAsSlice(u16, host_in[0..sz]);
        for (0..w) |r| {
            for (0..n_f16) |i| {
                h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
            }
            try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
        }

        try grp.allReduceF16(in_vas[0..w], out_vas[0..w], n_f16, null, null);
        try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
        const got0 = std.mem.bytesAsSlice(u16, host_out0[0..sz]);

        var max_abs: f64 = 0.0;
        for (0..n_f16) |i| {
            var ref_sum: f64 = 0.0;
            for (0..w) |r| {
                const hf: f16 = @floatCast(detPatternF64(r, i));
                ref_sum += @as(f64, @floatCast(hf));
            }
            const ref_h: f16 = @floatCast(ref_sum);
            const g_f: f64 = @floatCast(@as(f16, @bitCast(got0[i])));
            const r_f: f64 = @floatCast(ref_h);
            max_abs = @max(max_abs, @abs(g_f - r_f));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) {
                try out.print("FAIL p2p_ar_f16 rank {d} mismatch size={d}\n", .{ r, sz });
                return error.VerificationFailed;
            }
        }
        if (max_abs > 1.0e-2) return error.VerificationFailed;
        try out.print("[PASS] p2p_ar_f16 (W={d}, bytes={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{
            w, sz, n_f16, max_abs,
        });
    }

    // FP16 TI8 async RS+AG tests (W > 2, aligned + unaligned tail elements, cross-rank bit-exactness)
    if (w > 2 and grp.use_ti8) {
        const ti8_elems = [_]usize{ 32768, 262144, 262144 + 19, 1048576, 1048576 - 13 };
        for (ti8_elems) |n_f16| {
            const sz = n_f16 * 2;
            if (sz > max_test_bytes) continue;
            const h16 = std.mem.bytesAsSlice(u16, host_in[0..sz]);
            for (0..w) |r| {
                for (0..n_f16) |i| {
                    h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
                }
                try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
            }
            try grp.allReduceF16Async(in_vas[0..w], out_vas[0..w], n_f16, null);
            for (0..w) |r| {
                try device.submitBarrier(grp.queues[r], &.{}, &grp.sigs[r]);
            }
            for (0..w) |r| {
                try device.waitSignal(grp.queues[r], &grp.sigs[r], 65_000_000_000);
            }
            try grp.checkAbort();
            try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
            const got0 = std.mem.bytesAsSlice(u16, host_out0[0..sz]);

            var max_abs: f64 = 0.0;
            for (0..n_f16) |i| {
                var ref_sum: f64 = 0.0;
                for (0..w) |r| {
                    const hf: f16 = @floatCast(detPatternF64(r, i));
                    ref_sum += @as(f64, @floatCast(hf));
                }
                const ref_h: f16 = @floatCast(ref_sum);
                const g_f: f64 = @floatCast(@as(f16, @bitCast(got0[i])));
                const r_f: f64 = @floatCast(ref_h);
                max_abs = @max(max_abs, @abs(g_f - r_f));
            }
            for (1..w) |r| {
                try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
                if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) {
                    try out.print("FAIL p2p_ar_ti8_f16 rank {d} mismatch n={d}\n", .{ r, n_f16 });
                    return error.VerificationFailed;
                }
            }
            if (max_abs > 0.25) return error.VerificationFailed;
            try out.print("[PASS] p2p_ar_ti8_f16 (W={d}, bytes={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{
                w, sz, n_f16, max_abs,
            });
        }
    }

    // FP32 tests (exact fixed rank 0..W-1 reduction)
    for (sizes_bytes) |sz| {
        const n_f32 = sz / 4;
        const h32 = std.mem.bytesAsSlice(f32, host_in[0..sz]);
        for (0..w) |r| {
            for (0..n_f32) |i| {
                h32[i] = @floatCast(detPatternF64(r, i));
            }
            try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
        }
        try grp.allReduceF32(in_vas[0..w], out_vas[0..w], n_f32, null, null);
        try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
        const got0 = std.mem.bytesAsSlice(f32, host_out0[0..sz]);
        var max_abs: f64 = 0.0;
        for (0..n_f32) |i| {
            var ref_sum: f32 = 0.0;
            for (0..w) |r| ref_sum += @floatCast(detPatternF64(r, i));
            max_abs = @max(max_abs, @abs(@as(f64, got0[i]) - @as(f64, ref_sum)));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) {
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] p2p_ar_f32 (W={d}, bytes={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{
            w, sz, n_f32, max_abs,
        });
        if (max_abs > 1.0e-5) return error.VerificationFailed;
    }

    // 1a-kir. Asymmetric piecewise exact, lossless coded_u4 (FP16 & BF16), and WHT6 parity
    {
        const asym_str: []const u8 = if (w == 4) "4,4,1,1" else if (w == 2) "3,1" else "auto";
        var pipe_grp = try TpGroup.initWithOpts(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, 8 * 1024 * 1024, .{
            .shards_raw = asym_str,
            .piecewise_mode = .on,
            .coded_mode = .off,
            .log_config = false,
        });
        defer pipe_grp.deinit();

        const test_n: usize = 131072 + 19;
        const sz = test_n * 2;
        const h16 = std.mem.bytesAsSlice(u16, host_in[0..sz]);
        for (0..w) |r| {
            for (0..test_n) |i| {
                h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
            }
            try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
        }
        try pipe_grp.allReduceF16(in_vas[0..w], out_vas[0..w], test_n, null, null);
        try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
        const got0 = std.mem.bytesAsSlice(u16, host_out0[0..sz]);
        var max_abs: f64 = 0.0;
        for (0..test_n) |i| {
            var ref_sum: f64 = 0.0;
            for (0..w) |r| {
                const hf: f16 = @floatCast(detPatternF64(r, i));
                ref_sum += @as(f64, @floatCast(hf));
            }
            const ref_h: f16 = @floatCast(ref_sum);
            max_abs = @max(max_abs, @abs(@as(f64, @floatCast(@as(f16, @bitCast(got0[i])))) - @as(f64, @floatCast(ref_h))));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) return error.VerificationFailed;
        }
        try out.print("[PASS] p2p_ar_pipe_f16 (W={d}, n={d}, asym={s}): max_abs={e:.3} rank_diff_bytes=0\n", .{ w, test_n, asym_str, max_abs });
        if (max_abs > 1.0e-2) return error.VerificationFailed;

        // Lossless coded_u4 BF16 + FP16 exactness
        var u4_grp = try TpGroup.initWithOpts(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, 8 * 1024 * 1024, .{
            .shards_raw = asym_str,
            .piecewise_mode = .auto,
            .coded_mode = .u4,
            .log_config = false,
        });
        defer u4_grp.deinit();

        try u4_grp.allReduceF16(in_vas[0..w], out_vas[0..w], test_n, null, null);
        try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
        max_abs = 0.0;
        for (0..test_n) |i| {
            var ref_sum: f64 = 0.0;
            for (0..w) |r| {
                const hf: f16 = @floatCast(detPatternF64(r, i));
                ref_sum += @as(f64, @floatCast(hf));
            }
            const ref_h: f16 = @floatCast(ref_sum);
            max_abs = @max(max_abs, @abs(@as(f64, @floatCast(@as(f16, @bitCast(got0[i])))) - @as(f64, @floatCast(ref_h))));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) return error.VerificationFailed;
        }
        try out.print("[PASS] p2p_ar_coded_u4_f16 (W={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{ w, test_n, max_abs });
        if (max_abs > 1.0e-2) return error.VerificationFailed;

        // BF16 coded_u4 lossless test
        for (0..w) |r| {
            for (0..test_n) |i| {
                h16[i] = f32ToBf16Bits(@floatCast(detPatternF64(r, i)));
            }
            try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
        }
        try u4_grp.allReduceBF16(in_vas[0..w], out_vas[0..w], test_n, null, null);
        try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
        max_abs = 0.0;
        for (0..test_n) |i| {
            var ref_sum: f32 = 0.0;
            for (0..w) |r| {
                ref_sum += bf16BitsToF32(f32ToBf16Bits(@floatCast(detPatternF64(r, i))));
            }
            const ref_bf = bf16BitsToF32(f32ToBf16Bits(ref_sum));
            max_abs = @max(max_abs, @abs(@as(f64, bf16BitsToF32(got0[i])) - @as(f64, ref_bf)));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) return error.VerificationFailed;
        }
        try out.print("[PASS] p2p_ar_coded_u4_bf16 (W={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{ w, test_n, max_abs });
        if (max_abs > 2.0e-2) return error.VerificationFailed;

        // Experimental WHT6 rotated 6-bit collective parity + rank bit-exactness (test-only helper)
        const wht_n: usize = 32768 + 11;
        const wht_sz = wht_n * 2;
        const w16 = std.mem.bytesAsSlice(u16, host_in[0..wht_sz]);
        for (0..w) |r| {
            for (0..wht_n) |i| {
                w16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
            }
            try device.copyH2D(in_bufs[r], 0, host_in[0..wht_sz]);
        }
        try grp.allReduceWht6ExperimentalF16(in_vas[0..w], out_vas[0..w], wht_n);
        try device.copyD2H(host_out0[0..wht_sz], out_bufs[0], 0);
        const wgot0 = std.mem.bytesAsSlice(u16, host_out0[0..wht_sz]);
        var wht_max_abs: f64 = 0.0;
        for (0..wht_n) |i| {
            var ref_sum: f64 = 0.0;
            for (0..w) |r| ref_sum += @as(f64, @floatCast(@as(f16, @floatCast(detPatternF64(r, i)))));
            wht_max_abs = @max(wht_max_abs, @abs(@as(f64, @floatCast(@as(f16, @bitCast(wgot0[i])))) - ref_sum));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..wht_sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..wht_sz], host_out_r[0..wht_sz])) return error.VerificationFailed;
        }
        if (wht_max_abs > 0.75) return error.VerificationFailed;
        try out.print("[PASS] p2p_ar_wht6_f16 (W={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{ w, wht_n, wht_max_abs });

        // Explicit coherent host-mailbox fallback check when primary group used P2P BAR
        if (!grp.host_mailbox) {
            var mb_grp = try TpGroup.initWithOpts(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, 8 * 1024 * 1024, .{
                .p2p_mode = .off,
                .coded_mode = .auto,
                .log_config = false,
            });
            defer mb_grp.deinit();
            if (!mb_grp.host_mailbox) return error.VerificationFailed;

            const mb_n: usize = 65536 + 7;
            const mb_sz = mb_n * 2;
            const mb16 = std.mem.bytesAsSlice(u16, host_in[0..mb_sz]);
            for (0..w) |r| {
                for (0..mb_n) |i| mb16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
                try device.copyH2D(in_bufs[r], 0, host_in[0..mb_sz]);
            }
            try mb_grp.allReduceF16(in_vas[0..w], out_vas[0..w], mb_n, null, null);
            try device.copyD2H(host_out0[0..mb_sz], out_bufs[0], 0);
            const mbgot0 = std.mem.bytesAsSlice(u16, host_out0[0..mb_sz]);
            var mb_max_abs: f64 = 0.0;
            for (0..mb_n) |i| {
                var ref_sum: f64 = 0.0;
                for (0..w) |r| ref_sum += @as(f64, @floatCast(@as(f16, @floatCast(detPatternF64(r, i)))));
                const ref_h: f16 = @floatCast(ref_sum);
                mb_max_abs = @max(mb_max_abs, @abs(@as(f64, @floatCast(@as(f16, @bitCast(mbgot0[i])))) - @as(f64, @floatCast(ref_h))));
            }
            for (1..w) |r| {
                try device.copyD2H(host_out_r[0..mb_sz], out_bufs[r], 0);
                if (!std.mem.eql(u8, host_out0[0..mb_sz], host_out_r[0..mb_sz])) return error.VerificationFailed;
            }
            if (mb_max_abs > 1.0e-2) return error.VerificationFailed;
            try out.print("[PASS] p2p_host_mailbox_f16 (W={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{ w, mb_n, mb_max_abs });
        }
    }

    // 1b. FP16 AllGather (1D flat & 2D row-strided) + rank bit-exactness
    {
        const ag_cases = [_]struct { m_rows: usize, row_elems: usize }{
            .{ .m_rows = 1, .row_elems = 80 },
            .{ .m_rows = 1, .row_elems = 640 },
            .{ .m_rows = 1, .row_elems = 8192 },
            .{ .m_rows = 1, .row_elems = 65536 },
            .{ .m_rows = 4, .row_elems = 80 },
            .{ .m_rows = 16, .row_elems = 512 },
            .{ .m_rows = 32, .row_elems = 640 },
        };
        for (ag_cases) |ac| {
            const per_rank_elems = ac.m_rows * ac.row_elems;
            const per_rank_bytes = per_rank_elems * 2;
            const out_bytes = w * per_rank_bytes;
            if (out_bytes > max_test_bytes) continue;

            const h16 = std.mem.bytesAsSlice(u16, host_in[0..per_rank_bytes]);
            for (0..w) |r| {
                for (0..per_rank_elems) |i| {
                    h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
                }
                try device.copyH2D(in_bufs[r], 0, host_in[0..per_rank_bytes]);
            }
            try grp.allGatherRowsF16(in_vas[0..w], out_vas[0..w], ac.m_rows, ac.row_elems, null, null);
            try device.copyD2H(host_out0[0..out_bytes], out_bufs[0], 0);
            const got0 = std.mem.bytesAsSlice(u16, host_out0[0..out_bytes]);
            for (0..ac.m_rows) |t| {
                for (0..w) |r| {
                    for (0..ac.row_elems) |c| {
                        const idx = t * ac.row_elems + c;
                        const exp: u16 = @bitCast(@as(f16, @floatCast(detPatternF64(r, idx))));
                        const got = got0[(t * w + r) * ac.row_elems + c];
                        if (got != exp) return error.VerificationFailed;
                    }
                }
            }
            for (1..w) |r| {
                try device.copyD2H(host_out_r[0..out_bytes], out_bufs[r], 0);
                if (!std.mem.eql(u8, host_out0[0..out_bytes], host_out_r[0..out_bytes])) {
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] p2p_ag_f16 (W={d}, m={d}, row_elems={d}): bit_exact=true rank_diff_bytes=0\n", .{
                w, ac.m_rows, ac.row_elems,
            });
        }
    }

    // 2. Distributed 8-byte Argmax Parity + Tie-Breaking
    {
        const n_rows: usize = 64;
        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var oidx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var voff: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        const vals_h = try allocator.alloc(f32, n_rows);
        defer allocator.free(vals_h);
        const idxs_h = try allocator.alloc(u32, n_rows);
        defer allocator.free(idxs_h);
        const oidx_h = try allocator.alloc(u32, n_rows);
        defer allocator.free(oidx_h);
        const exp_h = try allocator.alloc(u32, n_rows);
        defer allocator.free(exp_h);

        for (0..n_rows) |row| {
            var best_v: f32 = -1.0e30;
            var best_g: u32 = 0;
            for (0..w) |r| {
                const lv: f32 = if (row % 7 == 0) 3.5 else @floatFromInt((row * 13 +% r * 5) % 97);
                const li: u32 = @intCast((row * 11 +% r) % 1000);
                const gi: u32 = @as(u32, @intCast(r)) * 50000 + li;
                if (r == 0 or lv > best_v or (lv == best_v and gi < best_g)) {
                    best_v = lv;
                    best_g = gi;
                }
            }
            exp_h[row] = best_g;
        }
        for (0..w) |r| {
            val_vas[r] = in_bufs[r].va;
            idx_vas[r] = in_bufs[r].va + 4096;
            oidx_vas[r] = out_bufs[r].va;
            voff[r] = @intCast(r * 50000);
            for (0..n_rows) |row| {
                vals_h[row] = if (row % 7 == 0) 3.5 else @floatFromInt((row * 13 +% r * 5) % 97);
                idxs_h[row] = @intCast((row * 11 +% r) % 1000);
            }
            try device.copyH2D(in_bufs[r], 0, std.mem.sliceAsBytes(vals_h));
            try device.copyH2D(in_bufs[r], 4096, std.mem.sliceAsBytes(idxs_h));
        }
        try grp.argmaxF32(val_vas[0..w], idx_vas[0..w], oidx_vas[0..w], voff[0..w], n_rows, null, null);
        for (0..w) |r| {
            try device.copyD2H(std.mem.sliceAsBytes(oidx_h), out_bufs[r], 0);
            if (!std.mem.eql(u32, oidx_h, exp_h)) return error.VerificationFailed;
        }
        try out.print("[PASS] p2p_argmax_f32 (W={d}, rows={d}): rank_exact=true tie_break=exact\n", .{ w, n_rows });
    }

    // 3. Latency Microbenchmark + 1000-iter Stress Test (H=2304 FP16=4608B, H=2304 FP32=9216B, 64KiB)
    const bench_cases = [_]struct { label: []const u8, elems: usize, elem_b: usize, iters: usize }{
        .{ .label = "ar_4608B_f16", .elems = 2304, .elem_b = 2, .iters = 200 },
        .{ .label = "ar_9216B_f32", .elems = 2304, .elem_b = 4, .iters = 200 },
        .{ .label = "ar_64KB_f16", .elems = 32768, .elem_b = 2, .iters = 100 },
        .{ .label = "stress_1000x_f32", .elems = 2304, .elem_b = 4, .iters = 1000 },
    };
    const lats = try allocator.alloc(i64, 1000);
    defer allocator.free(lats);
    for (bench_cases) |bc| {
        for (0..5) |_| {
            if (bc.elem_b == 2) {
                try grp.allReduceF16(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            } else {
                try grp.allReduceF32(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            }
        }
        for (0..bc.iters) |it| {
            const t0 = nowNs();
            if (bc.elem_b == 2) {
                try grp.allReduceF16(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            } else {
                try grp.allReduceF32(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            }
            lats[it] = @intCast(nowNs() - t0);
        }
        std.mem.sort(i64, lats[0..bc.iters], {}, std.sort.asc(i64));
        const p50_us = @as(f64, @floatFromInt(lats[bc.iters / 2])) / 1000.0;
        const p99_us = @as(f64, @floatFromInt(lats[(bc.iters * 99) / 100])) / 1000.0;
        const min_us = @as(f64, @floatFromInt(lats[0])) / 1000.0;
        const bytes_pushed: f64 = @floatFromInt(bc.elems * bc.elem_b * (w - 1));
        const eff_gbps = bytes_pushed / (p50_us * 1000.0);
        try out.print("[P2P_BENCH] {s} (W={d}, {d} iters): min={d:.2} us p50={d:.2} us p99={d:.2} us peer_push_bw={d:.2} GB/s aborts=0\n", .{
            bc.label, w, bc.iters, min_us, p50_us, p99_us, eff_gbps,
        });
    }
    try out.flush();
}

test "pickBlocks covers small 4-CTA and large 64-CTA ranges" {
    try std.testing.expectEqual(@as(u32, 4), pickBlocks(4608, 4));
    try std.testing.expectEqual(@as(u32, 4), pickBlocks(16384, 4));
    try std.testing.expectEqual(@as(u32, 8), pickBlocks(65536, 4));
    try std.testing.expectEqual(@as(u32, 16), pickBlocks(262144, 4));
    try std.testing.expectEqual(@as(u32, 32), pickBlocks(524288, 4));
    try std.testing.expectEqual(@as(u32, 72), pickBlocks(20 * 1024 * 1024, 4));
}

test "Hix2P2pAllReducePipeArgs ABI offsets and BF16/shard policy integration" {
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(abi.Hix2P2pAllReducePipeArgs));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(abi.Hix2P2pAllReducePipeArgs, "p2p_state_va"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(abi.Hix2P2pAllReducePipeArgs, "shard_off"));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(abi.Hix2P2pAllReducePipeArgs, "sh_max"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(abi.Hix2P2pAllReducePipeArgs, "flags"));

    // Reference all policy unit tests so main_tests executes them too.
    _ = policy;
    try std.testing.expectEqual(policy.P2pMode.off, toPolicyP2pMode(.off));
    try std.testing.expectEqual(policy.PiecewiseMode.on, toPolicyPiecewiseMode(.on));
    try std.testing.expectEqual(policy.CodedMode.off, toPolicyCodedMode(.off));
    try std.testing.expectEqual(policy.CodedMode.u4, toPolicyCodedMode(.u4));

    // BF16 round-trip consistency check
    const raw_bf = f32ToBf16Bits(1.75);
    try std.testing.expectApproxEqAbs(@as(f32, 1.75), bf16BitsToF32(raw_bf), 1e-6);
}

test "TpGroup skips async prefill linkHold/handoff barriers when prio_handoff=false and hoists per-chunk holds" {
    const MockCtx = struct {
        sdma_ok: bool = true,
        capturing: bool = false,
        link_holds: usize = 0,
        link_releases: usize = 0,
        barriers: usize = 0,
        kernels: usize = 0,

        fn uninit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn noop(_: *anyopaque) void {}
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn imp(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn peer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            unreachable;
        }
        fn load(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn kern(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn cq(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            unreachable;
        }
        fn dq(_: *anyopaque, _: hal.QueueHandle) void {}
        fn sk(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn fq(_: *anyopaque, _: hal.QueueHandle) void {}
        fn sb(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn sca(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn scba(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn h2d(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn d2h(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn asig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            unreachable;
        }
        fn fsig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simd(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfx(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn bg(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn eg(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn rg(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
        fn getSelf(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn sdmaSupported(ctx: *anyopaque, _: u32, _: hal.SdmaLane) bool {
            return getSelf(ctx).sdma_ok;
        }
        fn linkHold(ctx: *anyopaque, _: hal.QueueHandle, hold: bool) hal.Error!void {
            const s = getSelf(ctx);
            if (hold) s.link_holds += 1 else s.link_releases += 1;
        }
        fn isCapturingQueue(ctx: *anyopaque, _: hal.QueueHandle) bool {
            return getSelf(ctx).capturing;
        }
        fn submitKernelEx(ctx: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            getSelf(ctx).kernels += 1;
        }
        fn submitBarrierEx(ctx: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            getSelf(ctx).barriers += 1;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
    };

    var mock = MockCtx{};
    const vt = hal.DeviceHAL.VTable{
        .initDevices = MockCtx.uninit,
        .deinit = MockCtx.noop,
        .allocMem = MockCtx.allocMem,
        .importDmabuf = MockCtx.imp,
        .freeMem = MockCtx.freeMem,
        .enablePeerAccess = MockCtx.peer,
        .loadHsaco = MockCtx.load,
        .getKernel = MockCtx.kern,
        .createQueue = MockCtx.cq,
        .destroyQueue = MockCtx.dq,
        .submitKernel = MockCtx.sk,
        .submitKernelEx = MockCtx.submitKernelEx,
        .flushQueue = MockCtx.fq,
        .submitBarrier = MockCtx.sb,
        .submitBarrierEx = MockCtx.submitBarrierEx,
        .waitSignal = MockCtx.waitSignal,
        .pollSignal = MockCtx.pollSignal,
        .submitCopyAsync = MockCtx.sca,
        .submitCopyBatchAsync = MockCtx.scba,
        .copyH2D = MockCtx.h2d,
        .copyD2H = MockCtx.d2h,
        .allocSignal = MockCtx.asig,
        .freeSignal = MockCtx.fsig,
        .simdCount = MockCtx.simd,
        .gfxTarget = MockCtx.gfx,
        .beginGraphCapture = MockCtx.bg,
        .endGraphCapture = MockCtx.eg,
        .isCapturingQueue = MockCtx.isCapturingQueue,
        .replayGraph = MockCtx.rg,
        .sdmaSupported = MockCtx.sdmaSupported,
        .linkHold = MockCtx.linkHold,
    };

    const dummy_k = hal.KernelDesc{
        .module_idx = 0,
        .symbol_ptr = 1,
        .kernarg_size = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
    };
    var grp: TpGroup = undefined;
    grp.allocator = std.testing.allocator;
    grp.device = .{ .ctx = &mock, .vtable = &vt };
    grp.world = 4;
    grp.max_bytes = 4096;
    grp.mem_kind = .device_uncached;
    grp.gpu_indices = .{ 0, 1, 2, 3, 0, 0, 0, 0 };
    grp.queues = @splat(.{ .dev_idx = 0, .idx = 0 });
    grp.sigs = @splat(.{ .handle_va = 0, .host_ptr = null });
    grp.ar_f16 = @splat(dummy_k);
    grp.ar_ti8_f16 = @splat(dummy_k);
    grp.ar_f32 = @splat(dummy_k);
    grp.ar_pipe_f16 = @splat(dummy_k);
    grp.ar_pipe_f32 = @splat(dummy_k);
    grp.ar_pipe_bf16 = @splat(dummy_k);
    grp.ar_coded_u4_f16 = @splat(dummy_k);
    grp.ar_coded_u4_bf16 = @splat(dummy_k);
    grp.ar_wht6_f16 = @splat(dummy_k);
    grp.ar_wht6_bf16 = @splat(dummy_k);
    grp.ar_hier_f16 = @splat(null);
    grp.hier_mode = .auto;
    grp.hier_group_size = 0;
    grp.use_ti8 = false;
    grp.host_mailbox = false;
    grp.p2p_mode = .on;
    grp.piecewise_mode = .off;
    grp.coded_mode = .off;
    grp.prio_queue = true;
    grp.prio_queue_handoff = false;
    grp.has_asymmetric_shards = false;
    grp.shard_weights = @splat(0.25);
    grp.pcie_rates_gbs = @splat(0.0);
    grp.numa_nodes = @splat(-1);
    grp.ag_f16 = @splat(dummy_k);
    grp.argmax_f32 = @splat(dummy_k);
    grp.zero_u32 = @splat(dummy_k);
    grp.state_vas = @splat(0x1000);
    grp.handoff_ring = null;
    grp.done_ring = null;
    grp.done_armed = @splat(@splat(false));
    grp.handoff_seq = 0;

    // Dummy zeroed report buffer host pointers for checkAbort() when sync_host=true
    var zero_rep: [64]u8 = @splat(0);
    for (0..4) |r| {
        grp.report_bufs[r] = .{ .va = 0, .size = 64, .handle = 0, .host_ptr = &zero_rep, .kind = .host_pinned, .dev_idx = @intCast(r) };
    }

    const in_vas = [_]u64{ 0x10000, 0x20000, 0x30000, 0x40000 };
    const out_vas = [_]u64{ 0x50000, 0x60000, 0x70000, 0x80000 };
    const ext_qs = [_]hal.QueueHandle{
        .{ .dev_idx = 0, .idx = 10 },
        .{ .dev_idx = 1, .idx = 11 },
        .{ .dev_idx = 2, .idx = 12 },
        .{ .dev_idx = 3, .idx = 13 },
    };

    // 1. Async prefill collective with prio_handoff=false and SDMA active: preserves SDMA link gate, 0 handoff barriers.
    try grp.allReduceF16Async(&in_vas, &out_vas, 4096, &ext_qs);
    try grp.allGatherF16Async(&in_vas, &out_vas, 4096, &ext_qs);
    try std.testing.expectEqual(@as(usize, 8), mock.link_holds);
    try std.testing.expectEqual(@as(usize, 8), mock.link_releases);
    try std.testing.expectEqual(@as(usize, 0), mock.barriers);
    try std.testing.expect(mock.kernels > 0);

    // 2. Sync multi-chunk collective (3 chunks of 4096B = 6144 f16 elems): linkHold hoisted to 1 hold + 1 release per collective.
    mock.link_holds = 0;
    mock.link_releases = 0;
    try grp.allReduceF16(&in_vas, &out_vas, 6144, &ext_qs, null);
    try std.testing.expectEqual(@as(usize, 4), mock.link_holds);
    try std.testing.expectEqual(@as(usize, 4), mock.link_releases);

    // 3. When SDMA is unsupported, both async and sync collectives skip linkHold.
    mock.sdma_ok = false;
    mock.link_holds = 0;
    mock.link_releases = 0;
    try grp.allReduceF16Async(&in_vas, &out_vas, 4096, &ext_qs);
    try grp.allReduceF16(&in_vas, &out_vas, 6144, &ext_qs, null);
    try std.testing.expectEqual(@as(usize, 0), mock.link_holds);
    try std.testing.expectEqual(@as(usize, 0), mock.link_releases);

    // 4. Without sdmaSupported probe, async non-capturing ext_queues with prio_handoff=false skips linkHold, while sync holds.
    var vt_no_sdma = vt;
    vt_no_sdma.sdmaSupported = null;
    grp.device = .{ .ctx = &mock, .vtable = &vt_no_sdma };
    mock.link_holds = 0;
    mock.link_releases = 0;
    try grp.allReduceF16Async(&in_vas, &out_vas, 4096, &ext_qs);
    try std.testing.expectEqual(@as(usize, 0), mock.link_holds);
    try grp.allReduceF16(&in_vas, &out_vas, 6144, &ext_qs, null);
    try std.testing.expectEqual(@as(usize, 4), mock.link_holds);
    try std.testing.expectEqual(@as(usize, 4), mock.link_releases);
}

test "deriveHierGroupSize detects balanced PCIe bus and NUMA islands" {
    const plx_buses = [_]u32{ 0xce, 0xd3, 0xd8, 0xdb, 0x0a, 0x0f, 0x14, 0x17 };
    const no_numa = [_]i32{ -1, -1, -1, -1, -1, -1, -1, -1 };
    try std.testing.expectEqual(@as(u32, 4), deriveHierGroupSize(8, &plx_buses, &no_numa));

    // Real par1-cs25 cb/d9 dual PLX switches (intra stride 3, inter-switch gap 5).
    const cs25_buses = [_]u32{ 0xcf, 0xd2, 0xd5, 0xd8, 0xdd, 0xe0, 0xe3, 0xe6 };
    try std.testing.expectEqual(@as(u32, 4), deriveHierGroupSize(8, &cs25_buses, &no_numa));

    // Evenly strided unswitched buses must not falsely report islands.
    const flat_buses = [_]u32{ 0x10, 0x13, 0x16, 0x19, 0x1c, 0x1f, 0x22, 0x25 };
    try std.testing.expectEqual(@as(u32, 0), deriveHierGroupSize(8, &flat_buses, &no_numa));

    const zero_buses = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const bal_numa = [_]i32{ 0, 0, 0, 0, 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(u32, 4), deriveHierGroupSize(8, &zero_buses, &bal_numa));
    try std.testing.expectEqual(@as(u32, 0), deriveHierGroupSize(8, &zero_buses, &no_numa));

    const unbal_numa = [_]i32{ 0, 0, 0, 1, 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(u32, 0), deriveHierGroupSize(8, &zero_buses, &unbal_numa));
    try std.testing.expectEqual(@as(u32, 0), deriveHierGroupSize(2, plx_buses[0..2], no_numa[0..2]));
}

test "selectHierWireMode preserves exact FP32 and hierFitsHalfSlot matches HIP kernel layout" {
    // Production TP reductions must never round island subtotals to FP16 (mode=0) or int8 (mode=1).
    try std.testing.expectEqual(@as(u32, 2), selectHierWireMode(.auto, .auto, 2048 * 5120));
    try std.testing.expectEqual(@as(u32, 2), selectHierWireMode(.raw, .u4, 2048 * 5120));
    try std.testing.expectEqual(@as(u32, 2), selectHierWireMode(.auto, .u4, 2048 * 5120));
    try std.testing.expectEqual(@as(u32, 2), selectHierWireMode(.raw, .auto, 5120));
    try std.testing.expectEqual(@as(u32, 2), selectHierWireMode(.auto, .u4, 5120));

    // Check cross-island byte sizing: mode=1 (36B/32) < mode=0 (68B/32) < mode=2 (128B/32).
    const chunk_e: u64 = 2048 * 5120 / 4;
    const b_raw = hierCrossMaxBytes(chunk_e, 2);
    const b_u4 = hierCrossMaxBytes(chunk_e, 0);
    const b_i8 = hierCrossMaxBytes(chunk_e, 1);
    try std.testing.expect(b_i8 < b_u4 and b_u4 < b_raw);
    try std.testing.expect(b_raw > b_i8 * 3); // >= 3.5x smaller than FP32 cross-island

    // Slot fit checks for G=4 and G=2 on real 20 MiB + 4096B max_bytes slot.
    const slot: usize = (2048 * 5120 * 2 + 4096 + 255) & ~@as(usize, 255);
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 2, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 1, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 0, slot));
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 2, 2, slot)); // G=2 raw_f32 exceeds half-slot
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 2, 1, slot)); // G=2 i8_g32 fits easily!
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 1, 2, slot));
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 4, 2, slot + 1)); // unaligned max_bytes
}
