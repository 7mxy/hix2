const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
pub const policy = @import("tp_policy.zig");

const nowNs = util.common.nowNs;
const HANDOFF_RING_LEN: usize = 32;
const TI8_3K_RING_LEN: usize = 4;
const TI8_3K_SLOT_BYTES: usize = 1024 * 1024;
const TI8_3K_MIN_BYTES: usize = 512 * 1024;

comptime {
    if (@sizeOf(abi.Hix2P2pState) != 200) @compileError("Hix2P2pState size mismatch");
    if (@sizeOf(abi.Hix2P2pAllReduceArgs) != 40) @compileError("Hix2P2pAllReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2P2pTi8PhaseArgs) != 80) @compileError("Hix2P2pTi8PhaseArgs size mismatch");
    if (@sizeOf(abi.Hix2P2pAllReducePipeArgs) != 88) @compileError("Hix2P2pAllReducePipeArgs size mismatch");
    if (@sizeOf(abi.Hix2P2pArgmaxArgs) != 48) @compileError("Hix2P2pArgmaxArgs size mismatch");
}

/// Minimum collective payload size (bytes) before engaging 2-level hierarchical P2P all-reduce.
/// Smaller payloads stay on flat 1-shot push to avoid cross-island hop overhead on tiny c=1 decode.
pub const HIER_MIN_BYTES: usize = 20 * 1024;

pub fn pickBlocks(staged_bytes: usize, world: u32) u32 {
    _ = world;
    if (staged_bytes <= 16384) return 4;
    if (staged_bytes <= 65536) return 8;
    if (staged_bytes <= 262144) return 16;
    if (staged_bytes <= 524288) return 32;
    return 72;
}

pub fn pickBlocksForTarget(staged_bytes: usize, world: u32, gfx_target: u32) u32 {
    const base = pickBlocks(staged_bytes, world);
    // RDNA1 (gfx1010..gfx101f): >16 CTAs thrash PCIe BAR and atomic barrier sync on 36-CU V520
    // (ti8_f16 1088x2048: nb=72 696.0 us -> nb=16 225.7 us, 3.08x on 4x V520).
    if (gfx_target >= 100100 and gfx_target < 100200 and base > 16) return 16;
    return base;
}

pub fn pickArgmaxBlocks(rows: usize) u32 {
    if (rows <= 256) return 1;
    if (rows <= 4096) return 4;
    return 16;
}

/// Derive balanced PCIe-switch/island group size G from probed upstream switch IDs first,
/// falling back to bus clustering and NUMA nodes when sysfs switch IDs are unavailable.
pub fn deriveHierGroupSizeFromTopo(
    world: u32,
    pcie_switch_ids: []const u64,
    pcie_buses: []const u32,
    numa_nodes: []const i32,
) u32 {
    if (world < 4) return 0;
    if (pcie_switch_ids.len >= world) {
        var all_sw_nz = true;
        for (0..world) |r| {
            if (pcie_switch_ids[r] == 0) {
                all_sw_nz = false;
                break;
            }
        }
        if (all_sw_nz) {
            var g_cand: u32 = world / 2;
            while (g_cand >= 2) : (g_cand -= 1) {
                if ((world % g_cand) != 0) continue;
                const n_isl = world / g_cand;
                if (n_isl < 2) continue;
                var ok = true;
                var isl_sw: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                for (0..n_isl) |isl| {
                    const base = isl * g_cand;
                    const s0 = pcie_switch_ids[base];
                    for (1..g_cand) |k| {
                        if (pcie_switch_ids[base + k] != s0) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                    for (0..isl) |prev| {
                        if (isl_sw[prev] == s0) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                    isl_sw[isl] = s0;
                }
                if (ok) return g_cand;
            }
            return 0;
        }
    }
    return deriveHierGroupSize(world, pcie_buses, numa_nodes);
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
pub const HIER_I8_F16S_GROUP_BYTES: u64 = 34; // 32x int8 + fp16 scale
pub const HIER_I4_F16S_GROUP_BYTES: u64 = 18; // 32x int4 + fp16 scale (0.5625 B/elem)
pub const HIER_PREFILL_MIN_ELEMS: usize = 32768; // e.g. M>=6 * H=5120
pub const HIER_F16_MAX_FINITE: f32 = 65504.0;

pub fn hierF16OvBytes(chunk_elems: u64) u64 {
    const n_vec: u64 = (chunk_elems + 7) >> 3;
    const ov_words: u64 = ((n_vec + 31) >> 5) + 1;
    return (ov_words * 4 + 15) & ~@as(u64, 15);
}

/// Hierarchical cross-island wire-mode selector:
/// Uses FP16 cross-island wire with FP32 accumulation and a per-vector overflow ballot mask (scaled FP16 values) (`mode=3`) by default
/// (ascending island-tree FP32 accumulation, `rank_diff_bytes == 0`), and strict
/// FP32 cross-island wire (`mode=2`) when `hier_prefill_mode == .raw`.
pub fn selectHierWireMode(
    hier_prefill_mode: util.env.HierPrefillMode,
    coded_mode: policy.CodedMode,
    chunk: usize,
) u32 {
    _ = coded_mode;
    _ = chunk;
    return switch (hier_prefill_mode) {
        .raw => 2,
        .i8f16s => 5,
        .auto => 3,
    };
}

pub fn hierCrossMaxBytes(chunk_elems: u64, wire_mode: u32) u64 {
    return switch (wire_mode) {
        7 => (chunk_elems / HIER_I8_GROUP_ELEMS) * HIER_I4_F16S_GROUP_BYTES + 128,
        5 => (chunk_elems / HIER_I8_GROUP_ELEMS) * HIER_I8_F16S_GROUP_BYTES + 128,
        4, 1 => (chunk_elems / HIER_I8_GROUP_ELEMS) * HIER_I8_GROUP_BYTES + 128,
        3 => ((chunk_elems * 2 + 15) & ~@as(u64, 15)) + hierF16OvBytes(chunk_elems),
        2 => chunk_elems * 4,
        else => (chunk_elems / policy.CODED_U4_TILE_ELEMS) * policy.CODED_U4_TILE_SLOT_BYTES + 96,
    };
}

pub fn hierFitsHalfSlot(chunk: usize, hier_g: u32, wire_mode: u32, max_bytes: usize) bool {
    if (hier_g < 2 or (max_bytes & 15) != 0) return false;
    const chunk_vecs: u64 = (@as(u64, chunk) + 7 + (@as(u64, hier_g) - 1) * 8) / (8 * @as(u64, hier_g));
    const chunk_elems: u64 = chunk_vecs * 8;
    const cross_bytes: u64 = hierCrossMaxBytes(chunk_elems, wire_mode);
    const shard_bytes: u64 = if (wire_mode == 7) hierCrossMaxBytes(chunk_elems, 5) else if (wire_mode >= 4) cross_bytes else chunk_elems * 2;
    const half_slot: u64 = (@as(u64, max_bytes) >> 1) & ~@as(u64, 255);
    return (half_slot >= shard_bytes) and (half_slot + cross_bytes <= max_bytes);
}

/// Opt-in init-time all-reduce autotune: payload sizes (in f16 elements) representative of the model's
/// largest prefill-chunk reduce and of a decode/verify-step reduce.
pub const AutotuneOpts = struct {
    prefill_elems: usize,
    decode_elems: usize,
};

pub const TpInitOpts = struct {
    autotune: ?AutotuneOpts = null,
    p2p_mode: ?policy.P2pMode = null,
    p2p_cached_mode: ?policy.P2pMode = null,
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

pub fn shouldUseTi8ThreeKernel(gfx_target: u32, mode: policy.P2pMode) bool {
    return switch (mode) {
        .on => true,
        .off => false,
        .auto => (gfx_target >= 100100 and gfx_target < 100200),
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
    ar_ti8_rs: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    ar_ti8_ag: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    ar_ti8_unp: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    ar_f32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_pipe_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_pipe_f32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_pipe_bf16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_coded_u4_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_coded_u4_bf16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_wht6_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_wht6_bf16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_hier_f16: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    allow_wide_mailbox_mhc: bool = false,
    ar_oneshot_mhc: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    ar_hier_mhc_f16: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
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
    ag_hier_f16: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    ag_island_u32: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
    ag_hier_i8_f16: [abi.HIX2_TP_MAX_WORLD]?hal.KernelDesc = @splat(null),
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
    p2p_stage_kind: hal.MemKind = .device_cached,
    max_ar_blocks: u32 = 72,
    ti8_3k_ok: bool = false,
    ti8_3k_stage_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined,
    ti8_3k_sig_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined,
    ti8_3k_p1_sigs: [abi.HIX2_TP_MAX_WORLD][TI8_3K_RING_LEN]hal.Signal = undefined,
    ti8_3k_p2_sigs: [abi.HIX2_TP_MAX_WORLD][TI8_3K_RING_LEN]hal.Signal = undefined,
    ti8_3k_p3_sigs: [abi.HIX2_TP_MAX_WORLD][TI8_3K_RING_LEN]hal.Signal = undefined,
    ti8_3k_armed: [abi.HIX2_TP_MAX_WORLD][TI8_3K_RING_LEN]bool = @splat(@splat(false)),
    ti8_3k_seq: usize = 0,
    stage_valid: bool = false,
    queues_valid: bool = false,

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
        const p2p_cached_mode = init_opts.p2p_cached_mode orelse toPolicyP2pMode(util.env.getP2pCachedMode());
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
        var pcie_switch_ids: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var max_ar_blocks: u32 = 72;
        var all_use_ti8_3k = true;
        for (gpu_list, 0..) |gi, r| {
            self.gpu_indices[r] = gi;
            const info = device.gpuInfo(@intCast(r));
            max_ar_blocks = @min(max_ar_blocks, pickBlocksForTarget(std.math.maxInt(usize), w, info.gfx_target));
            all_use_ti8_3k = all_use_ti8_3k and shouldUseTi8ThreeKernel(info.gfx_target, p2p_cached_mode);
            pcie_buses[r] = (info.location_id >> 8) & 0xFF;
            if (info.drm_render_minor > 0) {
                const probed = policy.probeSysfsGpuInfo(allocator, io, info.drm_render_minor);
                self.pcie_rates_gbs[r] = probed.bw_gbs;
                self.numa_nodes[r] = probed.numa_node;
                pcie_switch_ids[r] = probed.pcie_switch_id;
            }
        }
        self.max_ar_blocks = max_ar_blocks;
        self.hier_group_size = deriveHierGroupSizeFromTopo(w, pcie_switch_ids[0..w], pcie_buses[0..w], self.numa_nodes[0..w]);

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

        self.allow_wide_mailbox_mhc = util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_fuse_wide) orelse "0");
        const oneshot_mhc = w == 4 and util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_fuse_oneshot) orelse "0");
        const q_prio: hal.QueuePriority = if (prio_queue) .high else .normal;
        const load_ti8_3k = all_use_ti8_3k and w == 4 and topo.backend == .kfd_aql and !self.host_mailbox;
        for (0..w) |r| {
            const dev: u32 = @intCast(r);
            self.queues[r] = try device.createQueue(dev, q_prio);
            self.sigs[r] = try device.allocSignal(dev);
            const mod = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "p2p_allreduce.hsaco");
            if (oneshot_mhc) self.ar_oneshot_mhc[r] = try device.getKernel(mod, "hix2_p2p_tp4_oneshot_mhc_f16");
            self.ar_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_f16");
            self.ar_ti8_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_ti8_f16");
            if (load_ti8_3k) {
                self.ar_ti8_rs[r] = device.getKernel(mod, "hix2_p2p_ti8_rs_f16") catch null;
                self.ar_ti8_ag[r] = device.getKernel(mod, "hix2_p2p_ti8_ag_f16") catch null;
                self.ar_ti8_unp[r] = device.getKernel(mod, "hix2_p2p_ti8_unp_f16") catch null;
            }
            self.ar_f32[r] = try device.getKernel(mod, "hix2_p2p_allreduce_f32");
            self.ar_pipe_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_pipe_f16");
            self.ar_pipe_f32[r] = try device.getKernel(mod, "hix2_p2p_allreduce_pipe_f32");
            self.ar_pipe_bf16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_pipe_bf16");
            self.ar_coded_u4_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_coded_u4_f16");
            self.ar_coded_u4_bf16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_coded_u4_bf16");
            self.ar_wht6_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_wht6_f16");
            self.ar_wht6_bf16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_wht6_bf16");
            self.ar_hier_f16[r] = device.getKernel(mod, "hix2_p2p_hier_4x2_allreduce_f16") catch null;
            self.ar_hier_mhc_f16[r] = device.getKernel(mod, "hix2_p2p_hier_4x2_allreduce_mhc_combine_f16") catch null;
            self.ag_f16[r] = try device.getKernel(mod, "hix2_p2p_allgather_f16");
            self.ag_hier_f16[r] = device.getKernel(mod, "hix2_p2p_hier_4x2_allgather_rows_f16") catch null;
            self.ag_island_u32[r] = device.getKernel(mod, "hix2_p2p_island_host_gather_u32") catch null;
            self.ag_hier_i8_f16[r] = device.getKernel(mod, "hix2_p2p_hier_4x2_allgather_rows_i8_f16") catch null;
            self.argmax_f32[r] = try device.getKernel(mod, "hix2_p2p_argmax_f32");
            self.zero_u32[r] = try device.getKernel(mod, "hix2_p2p_zero_u32");

            self.arrive_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.seq_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.timeout_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.report_bufs[r] = try device.allocMem(dev, 4096, .host_pinned);
            self.state_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.state_vas[r] = if (w > 1) self.state_bufs[r].va else 0;
        }
        self.queues_valid = true;

        self.p2p_stage_kind = if (topo.backend == .kfd_aql) .device_uncached else .device_cached;
        try self.setupStage();

        // Allocate small device_cached staging pool for 3-kernel ti8_f16 prefill all-reduce
        // when enabled (--p2p-cached auto: RDNA1 only; on: any kfd_aql TP=4 GPU; off: never).
        const ti8_3k_kernels_ready = blk: {
            if (!load_ti8_3k) break :blk false;
            for (0..w) |r| {
                if (self.ar_ti8_rs[r] == null or self.ar_ti8_ag[r] == null or self.ar_ti8_unp[r] == null) {
                    break :blk false;
                }
            }
            break :blk true;
        };
        if (ti8_3k_kernels_ready) {
            const pool_bytes = TI8_3K_RING_LEN * 2 * 4 * TI8_3K_SLOT_BYTES;
            if (allocAndMapStage(device, w, pool_bytes, .device_cached, &self.ti8_3k_stage_bufs)) {
                if (allocAndMapStage(device, w, 4096, .host_pinned, &self.ti8_3k_sig_bufs)) {
                    var sigs_ok = true;
                    for (0..w) |r| {
                        const hp = self.ti8_3k_sig_bufs[r].host_ptr orelse {
                            sigs_ok = false;
                            break;
                        };
                        @memset(hp[0..4096], 0);
                        for (0..TI8_3K_RING_LEN) |s| {
                            inline for (.{ 0, 1, 2 }) |ph| {
                                const idx = s * 3 + ph;
                                const off = idx * 64;
                                const sig_p: [*]i64 = @ptrCast(@alignCast(hp + off));
                                sig_p[0] = 1; // AMD_SIGNAL_KIND_USER
                                sig_p[1] = 1; // value = 1
                                const sig = hal.Signal{
                                    .handle_va = self.ti8_3k_sig_bufs[r].va + off,
                                    .host_ptr = @ptrCast(&sig_p[1]),
                                };
                                switch (ph) {
                                    0 => self.ti8_3k_p1_sigs[r][s] = sig,
                                    1 => self.ti8_3k_p2_sigs[r][s] = sig,
                                    2 => self.ti8_3k_p3_sigs[r][s] = sig,
                                    else => unreachable,
                                }
                            }
                        }
                    }
                    if (sigs_ok) {
                        self.ti8_3k_ok = true;
                    } else {
                        for (0..w) |r| {
                            device.freeMem(self.ti8_3k_sig_bufs[r]);
                            device.freeMem(self.ti8_3k_stage_bufs[r]);
                        }
                    }
                } else |_| {
                    for (0..w) |r| device.freeMem(self.ti8_3k_stage_bufs[r]);
                }
            } else |_| {}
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

        if (shouldRunAutotune(w, init_opts.autotune != null, p2p_mode, coded_mode, hier_mode, prio_mode, util.env.getTpAutotuneEnabled())) {
            self.autotune(init_opts.autotune.?, init_opts.log_config) catch |err| {
                self.deinit();
                return err;
            };
        }
        if (init_opts.log_config and w > 1) {
            std.debug.print("[P2P] world={d} transport={s} hier={s}(G={d},pf={s}) asym_shards={} coded={s} piecewise={s} prio_handoff={}\n", .{
                w,
                if (self.host_mailbox) "host_mailbox" else "p2p_bar",
                @tagName(hier_mode),
                self.hier_group_size,
                @tagName(hier_prefill_mode),
                self.has_asymmetric_shards,
                @tagName(self.coded_mode),
                @tagName(piecewise_mode),
                prio_queue_handoff,
            });
        }
        return self;
    }

    pub fn shouldRunAutotune(
        world: u32,
        autotune_enabled_for_model: bool,
        p2p_mode: policy.P2pMode,
        coded_mode: policy.CodedMode,
        hier_mode: util.env.AutoToggle,
        prio_mode: ?bool,
        env_autotune_enabled: bool,
    ) bool {
        return world > 1 and
            autotune_enabled_for_model and
            p2p_mode == .auto and
            coded_mode == .auto and
            hier_mode != .on and
            prio_mode == null and
            env_autotune_enabled;
    }

    /// (Re)allocates the peer-visible staging area for the current `host_mailbox` setting and
    /// reinitializes `Hix2P2pState` + control/flag pages on every rank. Must only be called while all
    /// collective queues are idle (init, or between synchronous autotune measurements).
    fn setupStage(self: *TpGroup) !void {
        const device = self.device;
        const w = self.world;
        const max_bytes = self.max_bytes;
        const stage_bytes = 2 * @as(usize, w) * max_bytes;
        const total_stage_bytes = stage_bytes + abi.HIX2_AR_FLAG_PAGE;

        if (self.stage_valid) {
            self.stage_valid = false;
            for (0..w) |r| device.freeMem(self.stage_bufs[r]);
        }
        if (!self.host_mailbox) {
            allocAndMapStage(device, w, total_stage_bytes, self.p2p_stage_kind, &self.stage_bufs) catch |err| {
                if (self.p2p_mode != .auto) return err;
                self.host_mailbox = true;
                try allocAndMapStage(device, w, total_stage_bytes, .host_pinned, &self.stage_bufs);
            };
        } else {
            try allocAndMapStage(device, w, total_stage_bytes, .host_pinned, &self.stage_bufs);
        }
        self.stage_valid = true;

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
    }

    const AutotuneCand = struct {
        hmb: bool,
        coded: policy.CodedMode,

        fn name(c: AutotuneCand, hier_wire: ?u32) []const u8 {
            if (c.hmb) return if (c.coded == .off) "host_mailbox/exact" else "host_mailbox/coded_auto";
            if (hier_wire) |wm| return if (wm == 2) "p2p_bar/hier_m2" else "p2p_bar/hier_m3";
            return if (c.coded == .off) "p2p_bar/exact" else "p2p_bar/coded_auto";
        }
    };

    fn syncCollectiveQueues(self: *TpGroup) !void {
        for (0..self.world) |r| {
            try self.device.submitBarrier(self.queues[r], &.{}, &self.sigs[r]);
            self.device.flushQueue(self.queues[r]);
        }
        for (0..self.world) |r| {
            try self.device.waitSignal(self.queues[r], &self.sigs[r], 65_000_000_000);
        }
        try self.checkAbort();
    }

    /// Median wall time (ns) of `iters` synchronous-completion f16 all-reduces issued through the same
    /// async queue path used by serving.
    fn timeAllReduce(self: *TpGroup, in_vas: []const u64, out_vas: []const u64, elems: usize, warm: u32, iters: u32, queues_dirty: *bool) !u64 {
        var samples: [64]u64 = undefined;
        const n: u32 = @min(iters, @as(u32, samples.len));
        const w = self.world;
        var i: u32 = 0;
        while (i < warm + n) : (i += 1) {
            const t0 = nowNs();
            queues_dirty.* = true;
            try self.submitAllReduceTyped(in_vas, out_vas, elems, .f16, self.queues[0..w], null, false);
            try self.syncCollectiveQueues();
            queues_dirty.* = false;
            if (i >= warm) samples[i - warm] = @intCast(nowNs() - t0);
        }
        std.mem.sort(u64, samples[0..n], {}, std.sort.asc(u64));
        return samples[n / 2];
    }

    fn stopCollectiveQueues(self: *TpGroup) void {
        if (!self.queues_valid) return;
        self.queues_valid = false;
        for (0..self.world) |r| {
            self.device.destroyQueue(self.queues[r]);
        }
    }

    fn selectMatchingTransportCand(
        cands: []const AutotuneCand,
        samples: []const policy.AutotuneSample,
        cand_idx: []const usize,
        actual_hmb: bool,
    ) ?AutotuneCand {
        var fb_samples: [4]policy.AutotuneSample = undefined;
        var fb_cand_idx: [4]usize = undefined;
        var fb_ns: usize = 0;
        for (samples, cand_idx) |sm, ci| {
            if (cands[ci].hmb == actual_hmb) {
                fb_samples[fb_ns] = sm;
                fb_cand_idx[fb_ns] = ci;
                fb_ns += 1;
            }
        }
        if (fb_ns == 0) return null;
        const fb_pick = policy.pickAutotuneCandidate(fb_samples[0..fb_ns]);
        return cands[fb_cand_idx[fb_pick]];
    }

    fn applyAutotuneCand(self: *TpGroup, c: AutotuneCand) !void {
        if (c.hmb != self.host_mailbox or !self.stage_valid) {
            self.host_mailbox = c.hmb;
            try self.setupStage();
        }
        self.coded_mode = c.coded;
    }

    /// Measures candidate (transport, coded) configurations at prefill- and decode-sized payloads and
    /// keeps the fastest one that does not regress decode-sized latency (see `policy.pickAutotuneCandidate`).
    /// Candidate 0 is the incumbent default (preserving hierarchical `mode=3`/`mode=2` when active);
    /// every flat fallback candidate (`pipe_exact` or flat `coded_u4`) is lossless.
    fn autotune(self: *TpGroup, opts: AutotuneOpts, log: bool) !void {
        const w = self.world;
        const pf_elems = @min(opts.prefill_elems, self.max_bytes / 2);
        const dc_elems = @min(opts.decode_elems, pf_elems);
        if (pf_elems < 65536 or dc_elems == 0) return;

        const start_hmb = self.host_mailbox;
        const start_hier_wire = self.hierWireModeIfActive(.f16, pf_elems);
        var cands: [4]AutotuneCand = undefined;
        var nc: usize = 0;
        cands[nc] = .{ .hmb = start_hmb, .coded = .auto };
        nc += 1;
        // When hierarchical AR is active at prefill size, `coded=.off` runs the exact same hier kernel.
        if (start_hier_wire == null) {
            cands[nc] = .{ .hmb = start_hmb, .coded = .off };
            nc += 1;
        }
        if (!start_hmb) {
            cands[nc] = .{ .hmb = true, .coded = .off };
            nc += 1;
            cands[nc] = .{ .hmb = true, .coded = .auto };
            nc += 1;
        }

        var in_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
        var out_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
        var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var n_alloc: usize = 0;
        defer for (0..n_alloc) |r| {
            self.device.freeMem(in_bufs[r]);
            self.device.freeMem(out_bufs[r]);
        };
        var queues_dirty = false;
        errdefer if (queues_dirty) self.stopCollectiveQueues();
        const host = self.allocator.alloc(u16, pf_elems) catch |err| switch (err) {
            error.OutOfMemory => {
                if (log) std.debug.print("[P2P-AUTOTUNE] skipped (host OOM allocating {d} KiB scratch)\n", .{pf_elems * 2 / 1024});
                return;
            },
        };
        defer self.allocator.free(host);
        for (0..w) |r| {
            // ~N(0,1)-like f16 data (sum of uniforms): coded transports are data dependent, so avoid zeros.
            var prng = std.Random.DefaultPrng.init(0x9E3779B97F4A7C15 +% @as(u64, r) * 0x100000001B3);
            const rnd = prng.random();
            for (host) |*v| {
                const x: f32 = (rnd.float(f32) + rnd.float(f32) + rnd.float(f32) + rnd.float(f32)) - 2.0;
                v.* = @bitCast(@as(f16, @floatCast(x * 1.7)));
            }
            in_bufs[r] = self.device.allocMem(@intCast(r), pf_elems * 2, self.mem_kind) catch |err| switch (err) {
                error.OutOfMemory => {
                    if (log) std.debug.print("[P2P-AUTOTUNE] skipped (OOM allocating {d} KiB scratch on rank {d})\n", .{ pf_elems * 2 / 1024, r });
                    return;
                },
                else => return err,
            };
            out_bufs[r] = self.device.allocMem(@intCast(r), pf_elems * 2, self.mem_kind) catch |err| {
                self.device.freeMem(in_bufs[r]);
                switch (err) {
                    error.OutOfMemory => {
                        if (log) std.debug.print("[P2P-AUTOTUNE] skipped (OOM allocating {d} KiB scratch on rank {d})\n", .{ pf_elems * 2 / 1024, r });
                        return;
                    },
                    else => return err,
                }
            };
            n_alloc += 1;
            in_vas[r] = in_bufs[r].va;
            out_vas[r] = out_bufs[r].va;
            try self.device.copyH2D(in_bufs[r], 0, std.mem.sliceAsBytes(host));
        }

        var samples: [4]policy.AutotuneSample = undefined;
        var cand_idx: [4]usize = undefined;
        var ns: usize = 0;
        for (cands[0..nc], 0..) |c, ci| {
            const cname = c.name(if (!c.hmb) start_hier_wire else null);
            self.applyAutotuneCand(c) catch |err| {
                if (ci == 0) return err;
                if (log) std.debug.print("[P2P-AUTOTUNE] {s}: unavailable ({s})\n", .{ cname, @errorName(err) });
                // Stage may be half-set-up after a failed switch: rebuild the incumbent transport.
                try self.applyAutotuneCand(cands[0]);
                continue;
            };
            if (self.host_mailbox != c.hmb) {
                if (log) std.debug.print("[P2P-AUTOTUNE] {s}: unavailable (transport fell back)\n", .{cname});
                try self.applyAutotuneCand(cands[0]);
                continue;
            }
            const pf_ns = try self.timeAllReduce(in_vas[0..w], out_vas[0..w], pf_elems, 2, 5, &queues_dirty);
            const dc_ns = try self.timeAllReduce(in_vas[0..w], out_vas[0..w], dc_elems, 5, 40, &queues_dirty);
            samples[ns] = .{ .prefill_ns = pf_ns, .decode_ns = dc_ns };
            cand_idx[ns] = ci;
            ns += 1;
            if (log) std.debug.print("[P2P-AUTOTUNE] {s}: prefill_payload={d}KiB {d:.2}ms decode_payload={d}KiB {d:.1}us\n", .{
                cname,
                pf_elems * 2 / 1024,
                @as(f64, @floatFromInt(pf_ns)) / 1e6,
                dc_elems * 2 / 1024,
                @as(f64, @floatFromInt(dc_ns)) / 1e3,
            });
        }

        const pick = policy.pickAutotuneCandidate(samples[0..ns]);
        var chosen = cands[cand_idx[pick]];
        var fell_back_transport = false;
        try self.applyAutotuneCand(chosen);
        if (self.host_mailbox != chosen.hmb) {
            if (log) std.debug.print("[P2P-AUTOTUNE] {s}: unavailable on final apply (transport fell back to {s})\n", .{
                chosen.name(if (!chosen.hmb) start_hier_wire else null),
                if (self.host_mailbox) "host_mailbox" else "p2p_bar",
            });
            if (selectMatchingTransportCand(cands[0..nc], samples[0..ns], cand_idx[0..ns], self.host_mailbox)) |fb| {
                chosen = fb;
                self.coded_mode = fb.coded;
            } else {
                chosen.hmb = self.host_mailbox;
            }
            fell_back_transport = true;
        }
        if (log) std.debug.print("[P2P-AUTOTUNE] selected {s}{s}\n", .{
            chosen.name(if (!chosen.hmb) start_hier_wire else null),
            if (pick == 0 and !fell_back_transport) " (default)" else "",
        });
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
        self.stopCollectiveQueues();
        for (0..self.world) |r| {
            self.device.freeSignal(@intCast(r), self.sigs[r]);
        }
        if (self.ti8_3k_ok) {
            for (0..self.world) |r| {
                self.device.freeMem(self.ti8_3k_sig_bufs[r]);
                self.device.freeMem(self.ti8_3k_stage_bufs[r]);
            }
            self.ti8_3k_ok = false;
        }
        // Free peer-mapped stage_bufs while all devices remain initialized.
        for (0..self.world) |r| {
            self.device.freeMem(self.state_bufs[r]);
            self.device.freeMem(self.report_bufs[r]);
            self.device.freeMem(self.timeout_bufs[r]);
            self.device.freeMem(self.seq_bufs[r]);
            self.device.freeMem(self.arrive_bufs[r]);
            if (self.stage_valid) self.device.freeMem(self.stage_bufs[r]);
        }
        self.stage_valid = false;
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

    fn hierWireModeIfActive(self: *const TpGroup, dtype: policy.Dtype, chunk: usize) ?u32 {
        const min_elems = HIER_MIN_BYTES / dtype.elemBytes();
        if (dtype != .f16 or self.host_mailbox or self.has_asymmetric_shards or
            self.ar_hier_f16[0] == null or chunk < min_elems)
        {
            return null;
        }
        const hier_allowed = switch (self.hier_mode) {
            .off => false,
            .on => true,
            .auto => (self.hier_group_size >= 2),
        };
        if (!hier_allowed) return null;
        const hier_g: u32 = if (self.hier_group_size >= 2 and self.hier_group_size <= self.world)
            self.hier_group_size
        else if (self.hier_mode == .on and self.world >= 4 and (self.world & 1) == 0)
            self.world / 2
        else
            0;
        const hier_wire_mode: u32 = selectHierWireMode(self.hier_prefill_mode, self.coded_mode, chunk);
        if (!hierFitsHalfSlot(chunk, hier_g, hier_wire_mode, self.max_bytes)) return null;
        return hier_wire_mode;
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
            const nblocks = @min(pickBlocks(chunk * elem_bytes, self.world), self.max_ar_blocks);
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

            const hier_wire_opt = self.hierWireModeIfActive(dtype, chunk);
            const use_hier = (hier_wire_opt != null);

            if (!use_hier and self.ti8_3k_ok and dtype == .f16 and plan.kernel == .legacy_ti8 and
                chunk * elem_bytes >= TI8_3K_MIN_BYTES and (chunk & 127) == 0)
            {
                const sg: u32 = @intCast((chunk >> 5) / 4);
                const sc_off_b: u64 = (@as(u64, sg) * 32 + 15) & ~@as(u64, 15);
                const need_b: usize = @intCast(sc_off_b + @as(u64, sg) * 2);
                const capturing = blk: {
                    for (0..4) |r| {
                        const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                        if (self.device.isCapturingQueue(q)) break :blk true;
                    }
                    break :blk false;
                };
                if (!capturing and need_b <= TI8_3K_SLOT_BYTES) {
                    const rs_slot = self.ti8_3k_seq % TI8_3K_RING_LEN;
                    self.ti8_3k_seq +%= 1;
                    const nb3k: u32 = 72;
                    const slot_stride: u64 = 4 * TI8_3K_SLOT_BYTES;
                    const bank_off1: u64 = @as(u64, rs_slot) * 2 * slot_stride;
                    const bank_off2: u64 = bank_off1 + slot_stride;
                    for (0..4) |r| {
                        const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                        if (self.ti8_3k_armed[r][rs_slot]) {
                            if (!self.device.pollSignal(&self.ti8_3k_p3_sigs[r][rs_slot])) {
                                try self.device.waitSignal(q, &self.ti8_3k_p3_sigs[r][rs_slot], 65_000_000_000);
                            }
                            self.ti8_3k_armed[r][rs_slot] = false;
                        }
                    }
                    // Phase 1: Reduce-scatter push into peer cached staging bank 1.
                    for (0..4) |r| {
                        const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                        const args1 = abi.Hix2P2pTi8PhaseArgs{
                            .in_va = in_vas[r] + off * elem_bytes,
                            .out_va = out_vas[r] + off * elem_bytes,
                            .buf_va = .{
                                self.ti8_3k_stage_bufs[r ^ 1].va + bank_off1 + @as(u64, r) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r ^ 2].va + bank_off1 + @as(u64, r) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r ^ 3].va + bank_off1 + @as(u64, r) * TI8_3K_SLOT_BYTES,
                            },
                            .aux_va = .{ 0, 0, 0 },
                            .rank = @intCast(r),
                            .sg = sg,
                            .sc_off_b = sc_off_b,
                        };
                        try self.device.submitKernelEx(q, self.ar_ti8_rs[r].?, .{ nb3k, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args1), &self.ti8_3k_p1_sigs[r][rs_slot], .{
                            .barrier = true,
                            .acquire = .agent,
                            .release = .system,
                            .flush_doorbell = true,
                        });
                    }
                    // Phase 2: Hardware .system barrier (invalidates GL2) -> reduce, write my_out, push bank 2.
                    for (0..4) |r| {
                        const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                        const deps1 = [_]hal.Signal{
                            self.ti8_3k_p1_sigs[r ^ 1][rs_slot],
                            self.ti8_3k_p1_sigs[r ^ 2][rs_slot],
                            self.ti8_3k_p1_sigs[r ^ 3][rs_slot],
                        };
                        try self.device.submitBarrierEx(q, &deps1, null, .{
                            .barrier = true,
                            .acquire = .none,
                            .release = .none,
                            .flush_doorbell = false,
                        });
                        const args2 = abi.Hix2P2pTi8PhaseArgs{
                            .in_va = in_vas[r] + off * elem_bytes,
                            .out_va = out_vas[r] + off * elem_bytes,
                            .buf_va = .{
                                self.ti8_3k_stage_bufs[r].va + bank_off1 + @as(u64, r ^ 1) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r].va + bank_off1 + @as(u64, r ^ 2) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r].va + bank_off1 + @as(u64, r ^ 3) * TI8_3K_SLOT_BYTES,
                            },
                            .aux_va = .{
                                self.ti8_3k_stage_bufs[r ^ 1].va + bank_off2 + @as(u64, r) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r ^ 2].va + bank_off2 + @as(u64, r) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r ^ 3].va + bank_off2 + @as(u64, r) * TI8_3K_SLOT_BYTES,
                            },
                            .rank = @intCast(r),
                            .sg = sg,
                            .sc_off_b = sc_off_b,
                        };
                        try self.device.submitKernelEx(q, self.ar_ti8_ag[r].?, .{ nb3k, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args2), &self.ti8_3k_p2_sigs[r][rs_slot], .{
                            .barrier = true,
                            .acquire = .system,
                            .release = .system,
                            .flush_doorbell = true,
                        });
                    }
                    // Phase 3: Hardware .system barrier (invalidates GL2) -> unpack peer shards from bank 2.
                    for (0..4) |r| {
                        const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                        const deps2 = [_]hal.Signal{
                            self.ti8_3k_p2_sigs[r ^ 1][rs_slot],
                            self.ti8_3k_p2_sigs[r ^ 2][rs_slot],
                            self.ti8_3k_p2_sigs[r ^ 3][rs_slot],
                        };
                        try self.device.submitBarrierEx(q, &deps2, null, .{
                            .barrier = true,
                            .acquire = .none,
                            .release = .none,
                            .flush_doorbell = false,
                        });
                        const args3 = abi.Hix2P2pTi8PhaseArgs{
                            .in_va = in_vas[r] + off * elem_bytes,
                            .out_va = out_vas[r] + off * elem_bytes,
                            .buf_va = .{
                                self.ti8_3k_stage_bufs[r].va + bank_off2 + @as(u64, r ^ 1) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r].va + bank_off2 + @as(u64, r ^ 2) * TI8_3K_SLOT_BYTES,
                                self.ti8_3k_stage_bufs[r].va + bank_off2 + @as(u64, r ^ 3) * TI8_3K_SLOT_BYTES,
                            },
                            .aux_va = .{ 0, 0, 0 },
                            .rank = @intCast(r),
                            .sg = sg,
                            .sc_off_b = sc_off_b,
                        };
                        try self.device.submitKernelEx(q, self.ar_ti8_unp[r].?, .{ nb3k, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args3), &self.ti8_3k_p3_sigs[r][rs_slot], .{
                            .barrier = true,
                            .acquire = .system,
                            .release = .system,
                            .flush_doorbell = true,
                        });
                        self.ti8_3k_armed[r][rs_slot] = true;
                        if (ext_sigs) |ss| {
                            try self.device.submitBarrierEx(q, &.{self.ti8_3k_p3_sigs[r][rs_slot]}, &ss[r], .{
                                .barrier = true,
                                .acquire = .agent,
                                .release = .system,
                                .flush_doorbell = true,
                            });
                        } else if (sync_host) {
                            try self.device.waitSignal(q, &self.ti8_3k_p3_sigs[r][rs_slot], 65_000_000_000);
                            self.ti8_3k_armed[r][rs_slot] = false;
                        }
                    }
                    off += chunk;
                    continue;
                }
            }

            var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
            for (0..self.world) |r| {
                if (use_hier) {
                    // Default to FP16 cross-island wire with FP32 accumulation and a per-vector overflow ballot mask (scaled FP16 values) (mode=3); raw selects mode=2.
                    const wire_mode: u32 = hier_wire_opt.?;
                    const cfg_g: u32 = if (self.hier_group_size >= 2) self.hier_group_size else 0;
                    const args = abi.Hix2P2pAllReduceArgs{
                        .p2p_state_va = self.state_vas[r],
                        .in_va = in_vas[r] + off * elem_bytes,
                        .out_va = out_vas[r] + off * elem_bytes,
                        .n_elems = @intCast(chunk),
                        .n_blocks = nblocks,
                        .dtype = @backingInt(dtype),
                        .pad = (wire_mode & 7) | (cfg_g << 4),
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
            const nblocks = @min(pickBlocks(chunk * 2, self.world), self.max_ar_blocks);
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
                    .pad = (wire_mode & 7) | (cfg_g << 4),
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

    /// Explicit FP16-wire overflow-guarded hierarchical helper (`mode=3`) for parity testing / microbench.
    pub fn allReduceHierF16WireF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        return self.allReduceHierModeExperimentalF16(in_vas, out_vas, n_elems, 3);
    }

    /// Explicit 3-hop (L1+L2+L3) `int8_g32` FP32-scale helper (`mode=4`, `36B/32 = 1.125 B/elem`).
    pub fn allReduceHierI83HopF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        return self.allReduceHierModeExperimentalF16(in_vas, out_vas, n_elems, 4);
    }

    /// Explicit 3-hop (L1+L2+L3) `int8_g32` FP16-scale helper (`mode=5`, `34B/32 = 1.0625 B/elem`).
    pub fn allReduceHierI8F16s3HopF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        return self.allReduceHierModeExperimentalF16(in_vas, out_vas, n_elems, 5);
    }

    /// Explicit 3-hop (L1+L2+L3) lossless `coded_u4` helper (`mode=6`).
    pub fn allReduceHierCodedU43HopF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        return self.allReduceHierModeExperimentalF16(in_vas, out_vas, n_elems, 6);
    }

    /// Explicit 3-hop hybrid `int4_g32 f16s` cross-switch / `int8_g32 f16s` intra-switch (`mode=7`).
    /// Excluded from `.auto` pending Gate 2 latency + `262K` needle quality verification.
    pub fn allReduceHierHybridI4I83HopF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
    ) !void {
        return self.allReduceHierModeExperimentalF16(in_vas, out_vas, n_elems, 7);
    }

    pub fn canPrestageHierMhcL1(self: *const TpGroup, n_elems: usize) bool {
        if (self.world < 4 or n_elems == 0 or (n_elems & 7) != 0) return false;
        if (self.host_mailbox or self.has_asymmetric_shards or self.ar_hier_mhc_f16[0] == null) return false;
        if (self.hier_mode == .off) return false;
        const hier_g: u32 = if (self.hier_group_size >= 2 and self.hier_group_size <= self.world)
            self.hier_group_size
        else if (self.hier_mode == .on and self.world >= 4 and (self.world & 1) == 0)
            self.world / 2
        else
            return false;
        if ((self.world % hier_g) != 0 or self.world / hier_g < 2) return false;
        const wire_mode = selectHierWireMode(self.hier_prefill_mode, self.coded_mode, n_elems);
        if (wire_mode != 3) return false;
        return n_elems <= self.max_bytes / 2 and hierFitsHalfSlot(n_elems, hier_g, 3, self.max_bytes);
    }

    pub fn hierTopoPadForPrestage(self: *const TpGroup) u32 {
        const cfg_g: u32 = if (self.hier_group_size >= 2) self.hier_group_size else 0;
        return 3 | (cfg_g << 4) | abi.HIX2_P2P_HIER_FLAG_PRESTAGED_L1;
    }

    /// Fused hierarchical 4+4 PLX FP16 AllReduce + mHC residual combine.
    /// Pass `out_vas == null` to skip writing `delta_va` completely (saves `2 * m * H * 2 B` HBM traffic).
    pub fn allReduceMhcCombineF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: ?[]const u64,
        res_vas: []const u64,
        gates_vas: []const u64,
        m_tokens: usize,
        hidden: usize,
        res_is_f32: bool,
        ext_queues: []const hal.QueueHandle,
    ) !void {
        return self.allReduceMhcCombineF16AsyncImpl(in_vas, out_vas, res_vas, gates_vas, m_tokens, hidden, res_is_f32, ext_queues, false);
    }

    /// Variant for mode=3 when the upstream producer (e.g. `moe_accum_vec8_p2p_stage`)
    /// already wrote each rank's 8-element FP16 shards directly into peers' `p1` stage buffers.
    pub fn allReduceMhcCombinePrestagedL1F16Async(
        self: *TpGroup,
        res_vas: []const u64,
        gates_vas: []const u64,
        m_tokens: usize,
        hidden: usize,
        res_is_f32: bool,
        ext_queues: []const hal.QueueHandle,
    ) !void {
        var zeros: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        return self.allReduceMhcCombineF16AsyncImpl(zeros[0..self.world], null, res_vas, gates_vas, m_tokens, hidden, res_is_f32, ext_queues, true);
    }

    /// Only substitute the flat FP16 reduction when no consumer needs delta.
    /// Complete all fallback checks before submitting to the first peer.
    pub fn tryOneShotMhc(
        self: *TpGroup,
        in_vas: []const u64,
        res_vas: []const u64,
        gates_vas: []const u64,
        m_tokens: usize,
        hidden: usize,
        res_is_f32: bool,
        ext_queues: []const hal.QueueHandle,
    ) !bool {
        if (self.world != 4 or self.ar_oneshot_mhc[0] == null or
            m_tokens < 6 or m_tokens > 18 or hidden != 5120 or self.max_bytes % 16 != 0) return false;
        const n_elems = m_tokens * hidden;
        if (n_elems > self.max_bytes / 2 or self.hierWireModeIfActive(.f16, n_elems) != null) return false;
        const plan = policy.selectAllReduceStrategy(
            .f16,
            @intCast(n_elems),
            self.world,
            self.max_bytes,
            false,
            self.use_ti8,
            self.has_asymmetric_shards,
            self.piecewise_mode,
            self.coded_mode,
            self.host_mailbox,
            self.shard_weights[0..self.world],
        );
        // The exact two-piece mailbox path sums ranks 0..3 in FP32 and
        // rounds to half before mHC. Restrict the alternate staging to
        // symmetric FP16 mailboxes with space for the complete message.
        if (m_tokens == 6) {
            if (plan.kernel != .legacy_one_or_two_shot) return false;
        } else if (!self.allow_wide_mailbox_mhc or !self.host_mailbox or self.has_asymmetric_shards or
            self.coded_mode != .off or self.piecewise_mode != .auto or plan.kernel != .pipe_exact or
            plan.n_pieces != 2) return false;
        if (in_vas.len < 4 or res_vas.len < 4 or gates_vas.len < 4 or ext_queues.len < 4) return error.InvalidArgs;
        for (0..4) |r| {
            if (self.ar_oneshot_mhc[r] == null or (in_vas[r] | res_vas[r]) & 15 != 0 or gates_vas[r] & 3 != 0) return false;
        }
        const nblocks = @min(pickBlocks(n_elems * 2, self.world), self.max_ar_blocks);
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;
        const held_n = try self.holdAllLinks(ext_queues, false);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(ext_queues, held_n) catch {};
        for (0..self.world) |r| {
            const args = abi.Hix2P2pAllReduceMhcArgs{
                .p2p_state_va = self.state_vas[r],
                .in_va = in_vas[r],
                .out_va = 0,
                .res_va = res_vas[r],
                .gates_va = gates_vas[r],
                .n_elems = @intCast(n_elems),
                .n_blocks = nblocks,
                .hidden = @intCast(hidden),
                .res_is_f32 = @intFromBool(res_is_f32),
                .pad = 0,
                .pad1 = 0,
            };
            _ = try self.dispatchCollectiveKernel(r, self.ar_oneshot_mhc[r].?, nblocks, std.mem.asBytes(&args), ext_queues, null, false, slot_idx);
        }
        released = true;
        try self.releaseAllLinks(ext_queues, held_n);
        return true;
    }

    fn allReduceMhcCombineF16AsyncImpl(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: ?[]const u64,
        res_vas: []const u64,
        gates_vas: []const u64,
        m_tokens: usize,
        hidden: usize,
        res_is_f32: bool,
        ext_queues: []const hal.QueueHandle,
        prestaged_l1: bool,
    ) !void {
        if (self.world <= 1 or m_tokens == 0 or hidden == 0) return;
        const n_elems = m_tokens * hidden;
        if (in_vas.len < self.world or res_vas.len < self.world or gates_vas.len < self.world) return error.InvalidArgs;
        if (out_vas) |ov| {
            if (ov.len < self.world) return error.InvalidArgs;
        }
        if (self.host_mailbox or self.has_asymmetric_shards or self.ar_hier_mhc_f16[0] == null) {
            return error.UnsupportedTopology;
        }
        const hier_g: u32 = if (self.hier_group_size >= 2 and self.hier_group_size <= self.world)
            self.hier_group_size
        else if (self.hier_mode == .on and self.world >= 4 and (self.world & 1) == 0)
            self.world / 2
        else
            return error.UnsupportedTopology;
        const wire_mode = selectHierWireMode(self.hier_prefill_mode, self.coded_mode, n_elems);
        if (prestaged_l1 and (wire_mode != 3 or (n_elems & 7) != 0)) return error.UnsupportedTopology;
        if (n_elems > self.max_bytes / 2 or !hierFitsHalfSlot(n_elems, hier_g, wire_mode, self.max_bytes)) {
            return error.InvalidChunkSize;
        }
        const nblocks = @min(pickBlocks(n_elems * 2, self.world), self.max_ar_blocks);
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;
        const cfg_g: u32 = if (self.hier_group_size >= 2) self.hier_group_size else 0;
        const pre_flag: u32 = if (prestaged_l1) abi.HIX2_P2P_HIER_FLAG_PRESTAGED_L1 else 0;
        const held_n = try self.holdAllLinks(ext_queues, false);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(ext_queues, held_n) catch {};
        for (0..self.world) |r| {
            const args = abi.Hix2P2pAllReduceMhcArgs{
                .p2p_state_va = self.state_vas[r],
                .in_va = if (prestaged_l1) 0 else in_vas[r],
                .out_va = if (out_vas) |ov| ov[r] else 0,
                .res_va = res_vas[r],
                .gates_va = gates_vas[r],
                .n_elems = @intCast(n_elems),
                .n_blocks = nblocks,
                .hidden = @intCast(hidden),
                .res_is_f32 = @intFromBool(res_is_f32),
                .pad = (wire_mode & 7) | (cfg_g << 4) | pre_flag,
                .pad1 = 0,
            };
            _ = try self.dispatchCollectiveKernel(r, self.ar_hier_mhc_f16[r].?, nblocks, std.mem.asBytes(&args), ext_queues, null, false, slot_idx);
        }
        released = true;
        try self.releaseAllLinks(ext_queues, held_n);
    }

    /// Explicit-mode fused hierarchical AllReduce + mHC combine helper for parity testing.
    pub fn allReduceMhcCombineModeExperimentalF16(
        self: *TpGroup,
        in_vas: []const u64,
        res_vas: []const u64,
        gates_vas: []const u64,
        m_tokens: usize,
        hidden: usize,
        res_is_f32: bool,
        wire_mode: u32,
    ) !void {
        if (self.world <= 1 or m_tokens == 0 or hidden == 0) return;
        const n_elems = m_tokens * hidden;
        if (in_vas.len < self.world or res_vas.len < self.world or gates_vas.len < self.world) return error.InvalidArgs;
        if (self.host_mailbox or self.has_asymmetric_shards or self.ar_hier_mhc_f16[0] == null) return error.UnsupportedTopology;
        const hier_g: u32 = if (self.hier_group_size >= 2 and self.hier_group_size <= self.world)
            self.hier_group_size
        else if (self.world >= 4 and (self.world & 1) == 0)
            self.world / 2
        else
            return error.UnsupportedTopology;
        if (n_elems > self.max_bytes / 2 or !hierFitsHalfSlot(n_elems, hier_g, wire_mode, self.max_bytes)) return error.InvalidChunkSize;
        const nblocks = @min(pickBlocks(n_elems * 2, self.world), self.max_ar_blocks);
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;
        const cfg_g: u32 = if (self.hier_group_size >= 2) self.hier_group_size else 0;
        const held_n = try self.holdAllLinks(null, true);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(null, held_n) catch {};
        var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        for (0..self.world) |r| {
            const args = abi.Hix2P2pAllReduceMhcArgs{
                .p2p_state_va = self.state_vas[r],
                .in_va = in_vas[r],
                .out_va = 0,
                .res_va = res_vas[r],
                .gates_va = gates_vas[r],
                .n_elems = @intCast(n_elems),
                .n_blocks = nblocks,
                .hidden = @intCast(hidden),
                .res_is_f32 = @intFromBool(res_is_f32),
                .pad = (wire_mode & 7) | (cfg_g << 4),
                .pad1 = 0,
            };
            wait_qs[r] = try self.dispatchCollectiveKernel(r, self.ar_hier_mhc_f16[r].?, nblocks, std.mem.asBytes(&args), null, null, true, slot_idx);
        }
        for (0..self.world) |r| {
            try self.device.waitSignal(wait_qs[r], &self.sigs[r], 65_000_000_000);
        }
        try self.checkAbort();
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
            const nblocks = @min(pickBlocks(chunk * 2, self.world), self.max_ar_blocks);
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

    pub fn shouldUseHierAllGather(
        host_mailbox: bool,
        has_kernel: bool,
        hier_mode: util.env.AutoToggle,
        world: u32,
        hier_group_size: u32,
        chunk_elems: usize,
        max_bytes: usize,
    ) bool {
        return !host_mailbox and
            has_kernel and
            hier_mode != .off and
            world == 8 and
            hier_group_size == 4 and
            chunk_elems >= 8 and
            (chunk_elems & 7) == 0 and
            chunk_elems <= max_bytes / 2;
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
        const nblocks = @min(pickBlocks(chunk_elems * 2, self.world), self.max_ar_blocks);
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;
        const row_eff: usize = if (row_arg != 0) row_arg else chunk_elems;
        const stride_eff: usize = if (stride_arg != 0) stride_arg else row_eff;
        const use_hier = shouldUseHierAllGather(
            self.host_mailbox,
            self.ag_hier_f16[0] != null,
            self.hier_mode,
            self.world,
            self.hier_group_size,
            chunk_elems,
            self.max_bytes,
        ) and (row_eff & 7) == 0 and (stride_eff & 7) == 0;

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
            const kd = if (use_hier) (self.ag_hier_f16[r] orelse self.ag_f16[r]) else self.ag_f16[r];
            wait_qs[r] = try self.dispatchCollectiveKernel(r, kd, nblocks, std.mem.asBytes(&args), ext_queues, ext_sigs, sync_host, slot_idx);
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

    pub fn shouldUseHierAllGatherI8(
        host_mailbox: bool,
        has_kernel: bool,
        hier_mode: util.env.AutoToggle,
        world: u32,
        hier_group_size: u32,
        m_rows: usize,
        row_elems: usize,
        max_bytes: usize,
    ) bool {
        if (host_mailbox or !has_kernel or hier_mode == .off) return false;
        if (world != 8 or hier_group_size != 4) return false;
        if (m_rows == 0 or row_elems < 32 or (row_elems & 31) != 0) return false;
        const n_elems = std.math.mul(usize, m_rows, row_elems) catch return false;
        if ((n_elems & 31) != 0) return false;
        const wire_bytes: usize = (n_elems / 32) * @as(usize, HIER_I8_F16S_GROUP_BYTES);
        return wire_bytes <= max_bytes;
    }

    /// Explicit 2-level `4+4` hierarchical AllGather using `int8_g32 f16s` wire compression (`34B/32`).
    /// Leaves lossless `allGatherRowsF16` untouched pending Gate 2 latency + `262K` needle check.
    pub fn allGatherRowsI8WireF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllGatherRowsI8WireF16(in_vas, out_vas, m_rows, row_elems_per_rank, ext_queues, ext_sigs, true);
    }

    pub fn allGatherRowsI8WireF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllGatherRowsI8WireF16(in_vas, out_vas, m_rows, row_elems_per_rank, ext_queues, null, false);
    }

    fn submitAllGatherRowsI8WireF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        if (self.world <= 1 or m_rows == 0 or row_elems_per_rank == 0) return;
        if (in_vas.len < self.world or out_vas.len < self.world) return error.InvalidArgs;
        if (!shouldUseHierAllGatherI8(
            self.host_mailbox,
            self.ag_hier_i8_f16[0] != null,
            self.hier_mode,
            self.world,
            self.hier_group_size,
            m_rows,
            row_elems_per_rank,
            self.max_bytes,
        )) return error.UnsupportedTopology;

        const n_elems = m_rows * row_elems_per_rank;
        const nblocks = @min(pickBlocks(n_elems * 2, self.world), self.max_ar_blocks);
        const row_arg: u32 = if (m_rows == 1) 0 else @intCast(row_elems_per_rank);
        const held_n = try self.holdAllLinks(ext_queues, sync_host);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(ext_queues, held_n) catch {};
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;

        var wait_qs: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        for (0..self.world) |r| {
            const kd = self.ag_hier_i8_f16[r] orelse return error.MissingKernel;
            const args = abi.Hix2P2pAllReduceArgs{
                .p2p_state_va = self.state_vas[r],
                .in_va = in_vas[r],
                .out_va = out_vas[r],
                .n_elems = @intCast(n_elems),
                .n_blocks = nblocks,
                .dtype = row_arg,
                .pad = 0,
            };
            wait_qs[r] = try self.dispatchCollectiveKernel(r, kd, nblocks, std.mem.asBytes(&args), ext_queues, ext_sigs, sync_host, slot_idx);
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

    /// Gathers `[n_u32_per_rank]` raw 32-bit words per rank into `[world * n_u32_per_rank]`
    /// on all ranks asynchronously via `hix2_p2p_allgather_f16` (auto-chunks at `max_bytes`).
    pub fn allGatherU32Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_u32_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        const n_u16 = try std.math.mul(usize, n_u32_per_rank, 2);
        try self.submitAllGatherF16(in_vas, out_vas, 1, n_u16, ext_queues, null, false);
    }

    pub fn shouldUseIslandHostGather(
        host_mailbox: bool,
        has_kernel: bool,
        hier_mode: util.env.AutoToggle,
        world: u32,
        hier_group_size: u32,
        n_u32: usize,
        max_bytes: usize,
    ) bool {
        if (host_mailbox or !has_kernel or hier_mode == .off) return false;
        if (hier_group_size < 2 or hier_group_size > world) return false;
        if ((hier_group_size & (hier_group_size - 1)) != 0 or (world % hier_group_size) != 0) return false;
        if (n_u32 < 16384 or n_u32 > std.math.maxInt(u32)) return false;
        const n_vec: usize = n_u32 >> 2;
        if (n_vec == 0) return false;
        const chunk_u4: usize = (n_vec + hier_group_size - 1) / hier_group_size;
        return chunk_u4 <= max_bytes / 16;
    }

    /// Intra-island split `host_pinned -> VRAM` copy + PLX P2P gather for replicated host inputs.
    /// Each rank reads only `1 / hier_group_size` of `count_u32` from `src_vas[r]` and pushes it
    /// to its `hier_group_size - 1` intra-island peers (4x less host->PLX traffic for G=4).
    pub fn islandHostGatherU32Async(
        self: *TpGroup,
        src_vas: []const u64,
        dst_vas: []const u64,
        count_u32: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        if (self.world <= 1 or count_u32 == 0) return;
        if (src_vas.len < self.world or dst_vas.len < self.world) return error.InvalidArgs;
        const g = self.hier_group_size;
        if (!shouldUseIslandHostGather(
            self.host_mailbox,
            self.ag_island_u32[0] != null,
            self.hier_mode,
            self.world,
            g,
            count_u32,
            self.max_bytes,
        )) return error.UnsupportedTopology;

        const n_vec: usize = count_u32 >> 2;
        const chunk_u4: usize = (n_vec + g - 1) / g;
        const nblocks = @min(pickBlocks(chunk_u4 * 16, self.world), self.max_ar_blocks);
        const held_n = try self.holdAllLinks(ext_queues, false);
        var released = false;
        errdefer if (!released) self.releaseAllLinks(ext_queues, held_n) catch {};
        const slot_idx = self.handoff_seq % HANDOFF_RING_LEN;
        self.handoff_seq +%= 1;

        for (0..self.world) |r| {
            const kd = self.ag_island_u32[r] orelse return error.MissingKernel;
            const args = abi.Hix2P2pAllReduceArgs{
                .p2p_state_va = self.state_vas[r],
                .in_va = src_vas[r],
                .out_va = dst_vas[r],
                .n_elems = @intCast(count_u32),
                .n_blocks = nblocks,
                .dtype = g,
                .pad = 0,
            };
            _ = try self.dispatchCollectiveKernel(r, kd, nblocks, std.mem.asBytes(&args), ext_queues, null, false, slot_idx);
        }
        released = true;
        try self.releaseAllLinks(ext_queues, held_n);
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

    var switch_ids: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var root_port_ids: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var have_switch_ids = true;
    for (0..w) |r| {
        if (topo.gpus[r].drm_render_minor > 0) {
            const probed = policy.probeSysfsGpuInfo(allocator, io, topo.gpus[r].drm_render_minor);
            switch_ids[r] = probed.pcie_switch_id;
            root_port_ids[r] = probed.pcie_root_port_id;
        }
        if (switch_ids[r] == 0 or root_port_ids[r] == 0) have_switch_ids = false;
    }
    const same_switch = if (have_switch_ids)
        policy.samePcieSwitch(switch_ids[0..w], root_port_ids[0..w])
    else
        false;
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
            .{ .m_rows = 64, .row_elems = 3200 },
            .{ .m_rows = 2048, .row_elems = 3200 },
        };
        const max_ag_out_bytes: usize = @max(max_test_bytes, w * grp.max_bytes * 2);
        for (ag_cases) |ac| {
            const per_rank_elems = ac.m_rows * ac.row_elems;
            const per_rank_bytes = per_rank_elems * 2;
            const out_bytes = w * per_rank_bytes;
            if (out_bytes > max_ag_out_bytes) continue;

            const use_tmp = (out_bytes > max_test_bytes);
            var ag_in_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
            var ag_out_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
            var ag_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var ag_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var tmp_inited: usize = 0;
            defer if (use_tmp) {
                for (0..tmp_inited) |r| {
                    device.freeMem(ag_in_bufs[r]);
                    device.freeMem(ag_out_bufs[r]);
                }
            };
            var tmp_host_in: []u8 = &.{};
            var tmp_host_out0: []u8 = &.{};
            var tmp_host_out_r: []u8 = &.{};
            defer {
                if (tmp_host_in.len > 0) allocator.free(tmp_host_in);
                if (tmp_host_out0.len > 0) allocator.free(tmp_host_out0);
                if (tmp_host_out_r.len > 0) allocator.free(tmp_host_out_r);
            }
            if (use_tmp) {
                for (0..w) |r| {
                    ag_in_bufs[r] = try device.allocMem(@intCast(r), per_rank_bytes, mem_kind);
                    errdefer device.freeMem(ag_in_bufs[r]);
                    ag_out_bufs[r] = try device.allocMem(@intCast(r), out_bytes, mem_kind);
                    ag_in_vas[r] = ag_in_bufs[r].va;
                    ag_out_vas[r] = ag_out_bufs[r].va;
                    tmp_inited += 1;
                }
                tmp_host_in = try allocator.alloc(u8, per_rank_bytes);
                tmp_host_out0 = try allocator.alloc(u8, out_bytes);
                tmp_host_out_r = try allocator.alloc(u8, out_bytes);
            }
            const cur_in_bufs = if (use_tmp) ag_in_bufs[0..w] else in_bufs[0..w];
            const cur_out_bufs = if (use_tmp) ag_out_bufs[0..w] else out_bufs[0..w];
            const cur_in_vas = if (use_tmp) ag_in_vas[0..w] else in_vas[0..w];
            const cur_out_vas = if (use_tmp) ag_out_vas[0..w] else out_vas[0..w];
            const cur_host_in = if (use_tmp) tmp_host_in else host_in[0..per_rank_bytes];
            const cur_host_out0 = if (use_tmp) tmp_host_out0 else host_out0[0..out_bytes];
            const cur_host_out_r = if (use_tmp) tmp_host_out_r else host_out_r[0..out_bytes];

            const h16 = std.mem.bytesAsSlice(u16, cur_host_in);
            for (0..w) |r| {
                for (0..per_rank_elems) |i| {
                    h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
                }
                try device.copyH2D(cur_in_bufs[r], 0, cur_host_in);
            }
            try grp.allGatherRowsF16(cur_in_vas, cur_out_vas, ac.m_rows, ac.row_elems, null, null);
            try device.copyD2H(cur_host_out0, cur_out_bufs[0], 0);
            const got0 = std.mem.bytesAsSlice(u16, cur_host_out0);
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
                try device.copyD2H(cur_host_out_r, cur_out_bufs[r], 0);
                if (!std.mem.eql(u8, cur_host_out0, cur_host_out_r)) {
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] p2p_ag_f16 (W={d}, m={d}, row_elems={d}): bit_exact=true rank_diff_bytes=0\n", .{
                w, ac.m_rows, ac.row_elems,
            });

            if (TpGroup.shouldUseHierAllGatherI8(
                grp.host_mailbox,
                grp.ag_hier_i8_f16[0] != null,
                grp.hier_mode,
                grp.world,
                grp.hier_group_size,
                ac.m_rows,
                ac.row_elems,
                grp.max_bytes,
            )) {
                const ag_iters: usize = 20;
                var ag_lats: [ag_iters]i64 = undefined;
                for (0..3) |_| try grp.allGatherRowsF16(cur_in_vas, cur_out_vas, ac.m_rows, ac.row_elems, null, null);
                for (0..ag_iters) |it| {
                    const t0 = nowNs();
                    try grp.allGatherRowsF16(cur_in_vas, cur_out_vas, ac.m_rows, ac.row_elems, null, null);
                    ag_lats[it] = @intCast(nowNs() - t0);
                }
                std.mem.sort(i64, ag_lats[0..ag_iters], {}, std.sort.asc(i64));
                const fp16_p50_ms = @as(f64, @floatFromInt(ag_lats[ag_iters / 2])) / 1.0e6;

                for (0..3) |_| try grp.allGatherRowsI8WireF16(cur_in_vas, cur_out_vas, ac.m_rows, ac.row_elems, null, null);
                for (0..ag_iters) |it| {
                    const t0 = nowNs();
                    try grp.allGatherRowsI8WireF16(cur_in_vas, cur_out_vas, ac.m_rows, ac.row_elems, null, null);
                    ag_lats[it] = @intCast(nowNs() - t0);
                }
                std.mem.sort(i64, ag_lats[0..ag_iters], {}, std.sort.asc(i64));
                const i8_p50_ms = @as(f64, @floatFromInt(ag_lats[ag_iters / 2])) / 1.0e6;
                try device.copyD2H(cur_host_out0, cur_out_bufs[0], 0);
                var max_abs_ag: f64 = 0.0;
                var ref_peak: f64 = 0.0;
                var ag_nonfinite: usize = 0;
                for (0..ac.m_rows) |t| {
                    for (0..w) |r| {
                        for (0..ac.row_elems) |c| {
                            const idx = t * ac.row_elems + c;
                            const exp_f: f64 = @floatCast(@as(f16, @floatCast(detPatternF64(r, idx))));
                            const got_f: f64 = @floatCast(@as(f16, @bitCast(got0[(t * w + r) * ac.row_elems + c])));
                            if (!std.math.isFinite(got_f)) ag_nonfinite += 1;
                            ref_peak = @max(ref_peak, @abs(exp_f));
                            max_abs_ag = @max(max_abs_ag, @abs(got_f - exp_f));
                        }
                    }
                }
                var ag_diff_bytes: usize = 0;
                for (1..w) |r| {
                    try device.copyD2H(cur_host_out_r, cur_out_bufs[r], 0);
                    for (cur_host_out0, cur_host_out_r) |a, b| {
                        if (a != b) ag_diff_bytes += 1;
                    }
                }
                const rel_peak_ag: f64 = if (ref_peak > 0.0) max_abs_ag / ref_peak else 0.0;
                const ag_err_bad = if (ref_peak > 0.0) rel_peak_ag >= 0.02 else max_abs_ag > 0.0;
                if (ag_diff_bytes != 0 or ag_nonfinite != 0 or !std.math.isFinite(max_abs_ag) or ag_err_bad) {
                    return error.VerificationFailed;
                }
                try out.print("[PASS] p2p_ag_i8_f16 (W={d}, m={d}, row_elems={d}): fp16_p50={d:.3}ms i8_p50={d:.3}ms max_abs={e:.3} rel_peak={e:.3} rank_diff_bytes=0\n", .{
                    w, ac.m_rows, ac.row_elems, fp16_p50_ms, i8_p50_ms, max_abs_ag, rel_peak_ag,
                });
            }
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

    // 4. Real DeepSeek-V4.1 prefill chunk shootout (m=2048 x H=5120 = 20.97 MiB FP16):
    // mode=2 (FP32 exact) vs mode=3 (FP16-wire) vs mode=1 (INT8 g32) vs mode=0 (coded_u4).
    if (!grp.host_mailbox and grp.ar_hier_f16[0] != null and w >= 4 and (w & 1) == 0) {
        const big_n: usize = 2048 * 5120;
        const big_bytes: usize = big_n * 2;
        var big_in_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
        var big_out_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
        var big_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var big_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (0..w) |r| {
            big_in_bufs[r] = try device.allocMem(@intCast(r), big_bytes, mem_kind);
            big_out_bufs[r] = try device.allocMem(@intCast(r), big_bytes, mem_kind);
            big_in_vas[r] = big_in_bufs[r].va;
            big_out_vas[r] = big_out_bufs[r].va;
        }
        defer for (0..w) |r| {
            device.freeMem(big_in_bufs[r]);
            device.freeMem(big_out_bufs[r]);
        };
        const big_h_in = try allocator.alloc(u8, big_bytes);
        defer allocator.free(big_h_in);
        const big_h_out0 = try allocator.alloc(u8, big_bytes);
        defer allocator.free(big_h_out0);
        const big_h_outr = try allocator.alloc(u8, big_bytes);
        defer allocator.free(big_h_outr);
        const b16 = std.mem.bytesAsSlice(u16, big_h_in);
        for (0..w) |r| {
            for (0..big_n) |i| b16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
            try device.copyH2D(big_in_bufs[r], 0, big_h_in);
        }

        const big_hier_g: u32 = if (grp.hier_group_size >= 2 and grp.hier_group_size <= w) grp.hier_group_size else @intCast(w / 2);
        const big_chunk_vecs: u64 = (@as(u64, big_n) + 7 + (@as(u64, big_hier_g) - 1) * 8) / (8 * @as(u64, big_hier_g));
        const big_chunk_elems: u64 = big_chunk_vecs * 8;
        const big_need_half: usize = @intCast(@max(big_chunk_elems * 2, hierCrossMaxBytes(big_chunk_elems, 2)));
        const big_slot_bytes: usize = @max(big_bytes + 4096, (big_need_half * 2 + 4096 + 255) & ~@as(usize, 255));
        var big_grp = try TpGroup.initWithOpts(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, big_slot_bytes, .{
            .hier_prefill_mode = .raw,
            .log_config = false,
        });
        defer big_grp.deinit();

        const mode_labels = [_]struct { label: []const u8, mode: u32 }{
            .{ .label = "hier_mode2_fp32", .mode = 2 },
            .{ .label = "hier_mode3_f16wire", .mode = 3 },
            .{ .label = "hier_mode1_i8g32", .mode = 1 },
            .{ .label = "hier_mode0_coded_u4", .mode = 0 },
            .{ .label = "hier_mode4_i8g32_3hop", .mode = 4 },
            .{ .label = "hier_mode5_i8f16s_3hop", .mode = 5 },
            .{ .label = "hier_mode6_coded_u4_3hop", .mode = 6 },
            .{ .label = "hier_mode7_i4cross_i8intra_3hop", .mode = 7 },
        };
        const big_iters: usize = 25;
        for (mode_labels) |ml| {
            for (0..3) |_| {
                try big_grp.allReduceHierModeExperimentalF16(big_in_vas[0..w], big_out_vas[0..w], big_n, ml.mode);
            }
            for (0..big_iters) |it| {
                const t0 = nowNs();
                try big_grp.allReduceHierModeExperimentalF16(big_in_vas[0..w], big_out_vas[0..w], big_n, ml.mode);
                lats[it] = @intCast(nowNs() - t0);
            }
            try device.copyD2H(big_h_out0, big_out_bufs[0], 0);
            const got0 = std.mem.bytesAsSlice(u16, big_h_out0);
            var max_abs: f64 = 0.0;
            for (0..big_n) |i| {
                var ref_sum: f64 = 0.0;
                for (0..w) |r| ref_sum += @as(f64, @floatCast(@as(f16, @floatCast(detPatternF64(r, i)))));
                max_abs = @max(max_abs, @abs(@as(f64, @floatCast(@as(f16, @bitCast(got0[i])))) - ref_sum));
            }
            var diff_bytes: usize = 0;
            for (1..w) |r| {
                try device.copyD2H(big_h_outr, big_out_bufs[r], 0);
                for (big_h_out0, big_h_outr) |a, b| {
                    if (a != b) diff_bytes += 1;
                }
            }
            std.mem.sort(i64, lats[0..big_iters], {}, std.sort.asc(i64));
            const min_ms = @as(f64, @floatFromInt(lats[0])) / 1.0e6;
            const p50_ms = @as(f64, @floatFromInt(lats[big_iters / 2])) / 1.0e6;
            const p99_ms = @as(f64, @floatFromInt(lats[(big_iters * 99) / 100])) / 1.0e6;
            try out.print("[P2P_20MB] {s} (W={d}, n={d}, {d} iters): min={d:.3} ms p50={d:.3} ms p99={d:.3} ms max_abs={e:.3} rank_diff_bytes={d} aborts=0\n", .{
                ml.label, w, big_n, big_iters, min_ms, p50_ms, p99_ms, max_abs, diff_bytes,
            });
        }

        if (big_grp.ar_hier_mhc_f16[0] != null) {
            const mhc_m: usize = 179;
            const mhc_h: usize = 5120;
            const mhc_n: usize = mhc_m * mhc_h;
            const res_elems: usize = mhc_m * 4 * mhc_h;
            const gates_elems: usize = mhc_m * 24;
            var res_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
            var gates_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
            var res_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var gates_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            for (0..w) |r| {
                res_bufs[r] = try device.allocMem(@intCast(r), res_elems * 4, mem_kind);
                gates_bufs[r] = try device.allocMem(@intCast(r), gates_elems * 4, mem_kind);
                res_vas[r] = res_bufs[r].va;
                gates_vas[r] = gates_bufs[r].va;
            }
            defer for (0..w) |r| {
                device.freeMem(res_bufs[r]);
                device.freeMem(gates_bufs[r]);
            };
            const h_res_init = try allocator.alloc(f32, res_elems);
            defer allocator.free(h_res_init);
            const h_res_got0 = try allocator.alloc(f32, res_elems);
            defer allocator.free(h_res_got0);
            const h_res_gotr = try allocator.alloc(f32, res_elems);
            defer allocator.free(h_res_gotr);
            const h_gates = try allocator.alloc(f32, gates_elems);
            defer allocator.free(h_gates);
            for (0..res_elems) |i| {
                const v: i32 = @intCast((i * 19 + 5) % 101);
                h_res_init[i] = @as(f32, @floatFromInt(v - 50)) * 0.01;
            }
            for (0..mhc_m) |mi| {
                const base = mi * 24;
                for (0..4) |j| h_gates[base + j] = 0.25;
                for (0..4) |j| h_gates[base + 4 + j] = 0.1 + @as(f32, @floatFromInt(j)) * 0.05;
                for (0..16) |k| h_gates[base + 8 + k] = if ((k / 4) == (k % 4)) 0.85 else 0.05;
            }
            for (0..w) |r| try device.copyH2D(gates_bufs[r], 0, std.mem.sliceAsBytes(h_gates));
            const mhc_modes = [_]struct { label: []const u8, mode: u32, tol: f64 }{
                .{ .label = "mhc_mode3_f16wire", .mode = 3, .tol = 0.05 },
                .{ .label = "mhc_mode4_i8g32_3hop", .mode = 4, .tol = 0.25 },
                .{ .label = "mhc_mode5_i8f16s_3hop", .mode = 5, .tol = 0.25 },
            };
            for (mhc_modes) |mm| {
                for (0..w) |r| try device.copyH2D(res_bufs[r], 0, std.mem.sliceAsBytes(h_res_init));
                try big_grp.allReduceMhcCombineModeExperimentalF16(big_in_vas[0..w], res_vas[0..w], gates_vas[0..w], mhc_m, mhc_h, true, mm.mode);
                try device.copyD2H(std.mem.sliceAsBytes(h_res_got0), res_bufs[0], 0);
                var mhc_max_abs: f64 = 0.0;
                for (0..mhc_n) |idx_e| {
                    const mi = idx_e / mhc_h;
                    const di = idx_e % mhc_h;
                    var dv: f64 = 0.0;
                    for (0..w) |r| dv += @as(f64, @floatCast(@as(f16, @floatCast(detPatternF64(r, idx_e)))));
                    if (mm.mode == 3) dv = @as(f64, @floatCast(@as(f16, @floatCast(dv))));
                    const gbase = mi * 24;
                    for (0..4) |j| {
                        var acc: f64 = @as(f64, h_gates[gbase + 4 + j]) * dv;
                        for (0..4) |i| {
                            acc += @as(f64, h_gates[gbase + 8 + i * 4 + j]) * @as(f64, h_res_init[(mi * 4 + i) * mhc_h + di]);
                        }
                        const got_v: f64 = @floatCast(h_res_got0[(mi * 4 + j) * mhc_h + di]);
                        mhc_max_abs = @max(mhc_max_abs, @abs(got_v - acc));
                    }
                }
                var mhc_diff_ranks: usize = 0;
                for (1..w) |r| {
                    try device.copyD2H(std.mem.sliceAsBytes(h_res_gotr), res_bufs[r], 0);
                    for (h_res_got0, h_res_gotr) |a, b| {
                        if (a != b) mhc_diff_ranks += 1;
                    }
                }
                try out.print("[P2P_MHC] {s} (W={d}, m={d}, H={d}): max_abs={e:.3} rank_diff_elems={d}\n", .{
                    mm.label, w, mhc_m, mhc_h, mhc_max_abs, mhc_diff_ranks,
                });
                if (mhc_max_abs > mm.tol or mhc_diff_ranks != 0) return error.VerificationFailed;
            }
        }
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
    try std.testing.expectEqual(@as(u32, 16), pickBlocksForTarget(20 * 1024 * 1024, 4, 100101));
    try std.testing.expectEqual(@as(u32, 8), pickBlocksForTarget(65536, 4, 100101));
    try std.testing.expectEqual(@as(u32, 72), pickBlocksForTarget(20 * 1024 * 1024, 4, 100300));
    try std.testing.expectEqual(@as(u32, 72), pickBlocksForTarget(20 * 1024 * 1024, 4, 110000));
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
    grp.ar_hier_mhc_f16 = @splat(null);
    grp.hier_mode = .auto;
    grp.hier_prefill_mode = .auto;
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
    grp.ag_hier_f16 = @splat(null);
    grp.ag_island_u32 = @splat(null);
    grp.ag_hier_i8_f16 = @splat(null);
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

test "deriveHierGroupSizeFromTopo prefers probed upstream switch IDs over bus clustering" {
    const no_numa = [_]i32{ -1, -1, -1, -1, -1, -1, -1, -1 };
    // gputest-xl: 4 separate root ports/bridges -> G=0 even if buses happened to look clustered.
    const xl_sw = [_]u64{ 101, 102, 103, 104 };
    const fake_clustered_buses = [_]u32{ 0x10, 0x11, 0x20, 0x21 };
    try std.testing.expectEqual(@as(u32, 0), deriveHierGroupSizeFromTopo(4, &xl_sw, &fake_clustered_buses, no_numa[0..4]));

    // Dual-PLX 8-GPU rig: 2 balanced switch islands -> G=4 regardless of bus numbering.
    const plx8_sw = [_]u64{ 0xA, 0xA, 0xA, 0xA, 0xB, 0xB, 0xB, 0xB };
    const flat_buses = [_]u32{ 0x10, 0x13, 0x16, 0x19, 0x1c, 0x1f, 0x22, 0x25 };
    try std.testing.expectEqual(@as(u32, 4), deriveHierGroupSizeFromTopo(8, &plx8_sw, &flat_buses, &no_numa));

    // Single-PLX 4-GPU rig: all share one switch -> G=0 (only 1 island).
    const plx4_sw = [_]u64{ 0xA, 0xA, 0xA, 0xA };
    try std.testing.expectEqual(@as(u32, 0), deriveHierGroupSizeFromTopo(4, &plx4_sw, &fake_clustered_buses, no_numa[0..4]));

    // Cross-slot 4-GPU rig: 2+2 distinct switches -> G=2.
    const cross4_sw = [_]u64{ 0xA, 0xA, 0xB, 0xB };
    try std.testing.expectEqual(@as(u32, 2), deriveHierGroupSizeFromTopo(4, &cross4_sw, flat_buses[0..4], no_numa[0..4]));

    // Missing switch IDs (sysfs unavailable) fall back to bus clustering.
    const zero_sw = [_]u64{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const cs25_buses = [_]u32{ 0xcf, 0xd2, 0xd5, 0xd8, 0xdd, 0xe0, 0xe3, 0xe6 };
    try std.testing.expectEqual(@as(u32, 4), deriveHierGroupSizeFromTopo(8, &zero_sw, &cs25_buses, &no_numa));
}

test "selectHierWireMode defaults auto to mode=3 and raw to mode=2, and hierFitsHalfSlot matches HIP layout" {
    // Auto selects FP16 cross-island wire with FP32 accumulation and a per-vector overflow ballot mask (scaled FP16 values) (mode=3); raw selects strict FP32 (mode=2).
    try std.testing.expectEqual(@as(u32, 3), selectHierWireMode(.auto, .auto, 2048 * 5120));
    try std.testing.expectEqual(@as(u32, 3), selectHierWireMode(.auto, .u4, 2048 * 5120));
    try std.testing.expectEqual(@as(u32, 2), selectHierWireMode(.raw, .u4, 2048 * 5120));
    try std.testing.expectEqual(@as(u32, 2), selectHierWireMode(.raw, .auto, 5120));
    try std.testing.expectEqual(@as(u32, 3), selectHierWireMode(.auto, .u4, 5120));

    // Check cross-island byte sizing: mode=1 (36B/32) < mode=0 (68B/32) < mode=3 (~64.5B/32) vs mode=2 (128B/32).
    const chunk_e: u64 = 2048 * 5120 / 4;
    const b_raw = hierCrossMaxBytes(chunk_e, 2);
    const b_f16 = hierCrossMaxBytes(chunk_e, 3);
    const b_u4 = hierCrossMaxBytes(chunk_e, 0);
    const b_i8 = hierCrossMaxBytes(chunk_e, 1);
    try std.testing.expect(b_i8 < b_f16 and b_f16 < b_u4 and b_u4 < b_raw);
    try std.testing.expect(b_raw > b_i8 * 3); // >= 3.5x smaller than FP32 cross-island
    try std.testing.expect(b_f16 * 2 <= b_raw + 90_000); // ~1.98x smaller than FP32 cross-island

    // Slot fit checks for G=4 and G=2 on real 20 MiB + 4096B max_bytes slot.
    const slot: usize = (2048 * 5120 * 2 + 4096 + 255) & ~@as(usize, 255);
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 3, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 2, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 1, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 0, slot));
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 2, 3, slot)); // G=2 f16 + ov bitmap exceeds tight 20MiB+4K half-slot
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 2, 2, slot)); // G=2 raw_f32 exceeds half-slot
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 2, 1, slot)); // G=2 i8_g32 fits easily!
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 1, 2, slot));
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 4, 2, slot + 1)); // unaligned max_bytes
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(abi.Hix2P2pAllReduceMhcArgs));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(abi.Hix2Ds41MhcGatesPreMixArgs));
}

fn refHierMode2F16(inputs: [8][16]f16) [16]f16 {
    var out: [16]f16 = undefined;
    for (0..16) |i| {
        const s0: f32 = (@as(f32, inputs[0][i]) + @as(f32, inputs[1][i])) + (@as(f32, inputs[2][i]) + @as(f32, inputs[3][i]));
        const s1: f32 = (@as(f32, inputs[4][i]) + @as(f32, inputs[5][i])) + (@as(f32, inputs[6][i]) + @as(f32, inputs[7][i]));
        out[i] = @floatCast(s0 + s1);
    }
    return out;
}

fn refHierMode3F16(inputs: [8][16]f16) [16]f16 {
    const ov_scale: f32 = 4.0;
    const ov_inv: f32 = 0.25;
    var wire: [2][2][8]f16 = undefined;
    var ov_mask: [2][2]bool = @splat(@splat(false));
    for (0..2) |isl| {
        for (0..2) |v| {
            var a: [8]f32 = @splat(0);
            var ov = false;
            for (0..4) |lj| {
                const r = isl * 4 + lj;
                for (0..8) |k| a[k] += @as(f32, inputs[r][v * 8 + k]);
            }
            for (a) |x| {
                if (!std.math.isFinite(x) or @abs(x) > HIER_F16_MAX_FINITE) ov = true;
            }
            ov_mask[isl][v] = ov;
            for (0..8) |k| wire[isl][v][k] = @floatCast(if (ov) a[k] * ov_inv else a[k]);
        }
    }
    var out: [16]f16 = undefined;
    for (0..2) |v| {
        for (0..8) |k| {
            const sc0: f32 = if (ov_mask[0][v]) ov_scale else 1.0;
            const sc1: f32 = if (ov_mask[1][v]) ov_scale else 1.0;
            const acc: f32 = @as(f32, wire[0][v][k]) * sc0 + @as(f32, wire[1][v][k]) * sc1;
            out[v * 8 + k] = @floatCast(acc);
        }
    }
    return out;
}

test "mode=3 FP16-wire overflow guard matches mode=2 on normal, cancelling-overflow, and NaN/Inf" {
    var inputs: [8][16]f16 = undefined;
    for (0..8) |r| {
        for (0..16) |i| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 17 + i * 13) % 29)) - 14)) * 0.25;
            inputs[r][i] = @floatCast(val);
        }
    }
    // Vector 0: extreme cancelling overflow (+240000 on island 0, -240000 on island 1 -> 0.0 exact!).
    for (0..4) |lj| {
        inputs[lj][0] = 60000.0;
        inputs[4 + lj][0] = -60000.0;
    }
    // Vector 1: non-finite propagation (+Inf, NaN).
    inputs[0][8] = std.math.inf(f16);
    inputs[1][9] = std.math.nan(f16);

    const ref2 = refHierMode2F16(inputs);
    const got3 = refHierMode3F16(inputs);

    try std.testing.expectEqual(@as(f16, 0.0), got3[0]);
    try std.testing.expectEqual(ref2[0], got3[0]);
    try std.testing.expect(std.math.isPositiveInf(got3[8]));
    try std.testing.expect(std.math.isNan(got3[9]));
    for (1..8) |i| try std.testing.expectApproxEqAbs(@as(f32, ref2[i]), @as(f32, got3[i]), 0.01);
    for (10..16) |i| try std.testing.expectApproxEqAbs(@as(f32, ref2[i]), @as(f32, got3[i]), 0.01);
}

fn refI8G32Roundtrip(vals: *const [32]f32, comptime f16_scale: bool, out: *[32]f32) void {
    var any_nf = false;
    var amax: f32 = 0.0;
    for (vals) |x| {
        if (!std.math.isFinite(x)) {
            any_nf = true;
        } else {
            amax = @max(amax, @abs(x));
        }
    }
    if (any_nf) {
        for (vals, 0..) |x, i| {
            out[i] = if (std.math.isNan(x))
                std.math.nan(f32)
            else if (std.math.isInf(x))
                if (x > 0) std.math.inf(f32) else -std.math.inf(f32)
            else
                0.0;
        }
        return;
    }
    if (amax == 0.0) {
        out.* = @splat(0.0);
        return;
    }
    var sc: f32 = amax * (1.0 / 127.0);
    if (f16_scale) {
        const sh: f16 = @floatCast(sc);
        sc = @as(f32, sh);
        if (sc <= 0.0 or !std.math.isFinite(sc)) {
            out.* = @splat(0.0);
            return;
        }
    }
    const inv: f32 = 1.0 / sc;
    for (vals, 0..) |x, i| {
        const q_f = @round(std.math.clamp(x * inv, -127.0, 127.0));
        const q_i: i8 = @intFromFloat(q_f);
        out[i] = @as(f32, @floatFromInt(q_i)) * sc;
    }
}

fn refHierI83Hop(inputs: [8][32]f16, comptime f16_scale: bool) [32]f16 {
    // Hop 1: rank 0..3 -> rank 0 (island 0), rank 4..7 -> rank 4 (island 1) via int8_g32.
    var p1: [8][32]f32 = undefined;
    for (0..8) |r| {
        var f: [32]f32 = undefined;
        for (0..32) |i| f[i] = @as(f32, inputs[r][i]);
        refI8G32Roundtrip(&f, f16_scale, &p1[r]);
    }
    // Hop 2: local reduce in ascending global rank order + int8_g32 re-encode across islands.
    var p2: [2][32]f32 = undefined;
    for (0..2) |isl| {
        var acc: [32]f32 = @splat(0.0);
        for (0..4) |lj| {
            const r = isl * 4 + lj;
            for (0..32) |i| {
                acc[i] += if (lj == 0) @as(f32, inputs[r][i]) else p1[r][i];
            }
        }
        refI8G32Roundtrip(&acc, f16_scale, &p2[isl]);
    }
    // Hop 3: cross-island reduce in ascending island order + int8_g32 broadcast.
    var acc3: [32]f32 = @splat(0.0);
    for (0..32) |i| acc3[i] = p2[0][i] + p2[1][i];
    var p3: [32]f32 = undefined;
    refI8G32Roundtrip(&acc3, f16_scale, &p3);
    var out: [32]f16 = undefined;
    for (0..32) |i| out[i] = @floatCast(p3[i]);
    return out;
}

test "3-hop modes 4/5/6 slot sizing, HierFastDiv exactness, and int8_g32 3-hop parity" {
    // Byte sizing & slot fit checks (mode=4: 36B/32, mode=5: 34B/32, mode=6: 68B/32 max).
    const chunk_e: u64 = 2048 * 5120 / 4;
    const b_f16 = hierCrossMaxBytes(chunk_e, 3);
    const b_i8 = hierCrossMaxBytes(chunk_e, 4);
    const b_i8_f16s = hierCrossMaxBytes(chunk_e, 5);
    const b_u4_3h = hierCrossMaxBytes(chunk_e, 6);
    try std.testing.expect(b_i8_f16s < b_i8 and b_i8 < b_f16 and b_f16 < b_u4_3h);
    try std.testing.expectEqual(hierCrossMaxBytes(chunk_e, 1), b_i8);
    try std.testing.expectEqual(hierCrossMaxBytes(chunk_e, 0), b_u4_3h);

    const slot: usize = (2048 * 5120 * 2 + 4096 + 255) & ~@as(usize, 255);
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 4, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 5, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 6, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 2, 4, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 2, 5, slot));
    try std.testing.expect(!hierFitsHalfSlot(2048 * 5120, 2, 6, slot));

    // Verify HierFastDiv math matches exact division across edge dimensions.
    for ([_]u32{ 1, 2, 3, 7, 128, 4096, 5120, 5121, 7168, 8192 }) |d| {
        const is_p2 = (d <= 1) or ((d & (d - 1)) == 0);
        const shift: u5 = if (d <= 1) 0 else if (is_p2) @intCast(@ctz(d)) else @intCast(31 - @clz(d - 1));
        const magic: u32 = if (is_p2) 0 else @intCast(((@as(u64, 1) << (@as(u6, 32) + shift)) + d - 1) / d);
        for ([_]u32{ 0, 1, d - 1, d, d + 1, 2048 * d - 1, 10_485_759 }) |x| {
            const q: u32 = if (is_p2) (x >> shift) else @intCast((@as(u64, x) * magic) >> (@as(u6, 32) + shift));
            const r: u32 = if (is_p2 and d > 1) (x & (d - 1)) else (x - q * d);
            try std.testing.expectEqual(x / d, q);
            try std.testing.expectEqual(x % d, r);
        }
    }

    // Simulated 8-rank 4+4 PLX 3-hop parity on normal activations (both FP32 and FP16 scales).
    var norm_in: [8][32]f16 = undefined;
    var ref_norm: [32]f32 = @splat(0.0);
    for (0..8) |r| {
        for (0..32) |i| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 17 + i * 13) % 29)) - 14)) * 0.25;
            norm_in[r][i] = @floatCast(val);
            ref_norm[i] += @as(f32, norm_in[r][i]);
        }
    }
    const got4 = refHierI83Hop(norm_in, false);
    const got5 = refHierI83Hop(norm_in, true);
    var max_abs4: f32 = 0.0;
    var max_abs5: f32 = 0.0;
    var ref_max: f32 = 0.0;
    for (0..32) |i| {
        ref_max = @max(ref_max, @abs(ref_norm[i]));
        max_abs4 = @max(max_abs4, @abs(@as(f32, got4[i]) - ref_norm[i]));
        max_abs5 = @max(max_abs5, @abs(@as(f32, got5[i]) - ref_norm[i]));
    }
    // 3-hop int8_g32 relative error stays < 3% of group peak on balanced activations.
    try std.testing.expect(max_abs4 / ref_max < 0.03);
    try std.testing.expect(max_abs5 / ref_max < 0.03);

    // Outlier + cancelling overflow: +60000 on island 0, -60000 on island 1 -> finite ~0.
    var ov_in = norm_in;
    for (0..4) |lj| {
        ov_in[lj][0] = 60000.0;
        ov_in[4 + lj][0] = -60000.0;
    }
    const ov4 = refHierI83Hop(ov_in, false);
    const ov5 = refHierI83Hop(ov_in, true);
    try std.testing.expect(std.math.isFinite(ov4[0]) and @abs(@as(f32, ov4[0])) < 1.0);
    try std.testing.expect(std.math.isFinite(ov5[0]) and @abs(@as(f32, ov5[0])) < 1.0);

    // Non-finite propagation via negative scale sentinel (`sc = -1.0f` / `0xBC00`).
    var nf_in = norm_in;
    nf_in[0][5] = std.math.inf(f16);
    nf_in[2][6] = -std.math.inf(f16);
    nf_in[7][7] = std.math.nan(f16);
    const nf4 = refHierI83Hop(nf_in, false);
    const nf5 = refHierI83Hop(nf_in, true);
    try std.testing.expect(std.math.isPositiveInf(nf4[5]) and std.math.isNegativeInf(nf4[6]) and std.math.isNan(nf4[7]));
    try std.testing.expect(std.math.isPositiveInf(nf5[5]) and std.math.isNegativeInf(nf5[6]) and std.math.isNan(nf5[7]));
}

test "shouldUseHierAllGather gating and 4+4 hierarchical allGatherRowsF16 bit-exactness" {
    const max_b: usize = 20 * 1024 * 1024;
    try std.testing.expect(TpGroup.shouldUseHierAllGather(false, true, .auto, 8, 4, 2048 * 3200, max_b));
    try std.testing.expect(TpGroup.shouldUseHierAllGather(false, true, .auto, 8, 4, 64 * 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGather(true, true, .auto, 8, 4, 64 * 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGather(false, false, .auto, 8, 4, 64 * 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGather(false, true, .off, 8, 4, 64 * 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGather(false, true, .auto, 4, 4, 64 * 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGather(false, true, .auto, 8, 2, 64 * 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGather(false, true, .auto, 8, 4, 64 * 3200 + 1, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGather(false, true, .auto, 8, 4, max_b / 2 + 8, max_b));

    // Bit-exact simulation of hix2_p2p_hier_4x2_allgather_rows_f16 (Phase 1 1:1 cross-island push
    // + Phase 2 local PLX gather) on the exact wave3i shapes: (64, 3200) and (2048, 3200).
    const shapes = [_]struct { m_rows: usize, row_elems: usize }{
        .{ .m_rows = 64, .row_elems = 3200 },
        .{ .m_rows = 2048, .row_elems = 3200 },
    };
    const strip_rows: usize = 64;
    var stage_self: [8][]u16 = undefined;
    var stage_peer: [8][]u16 = undefined;
    var inputs: [8][]u16 = undefined;
    const row_buf = try std.testing.allocator.alloc(u16, 8 * 3200);
    defer std.testing.allocator.free(row_buf);
    var alloc_ok: usize = 0;
    defer for (0..alloc_ok) |r| {
        std.testing.allocator.free(inputs[r]);
        std.testing.allocator.free(stage_self[r]);
        std.testing.allocator.free(stage_peer[r]);
    };
    for (0..8) |r| {
        inputs[r] = try std.testing.allocator.alloc(u16, strip_rows * 3200);
        stage_self[r] = try std.testing.allocator.alloc(u16, strip_rows * 3200);
        stage_peer[r] = try std.testing.allocator.alloc(u16, strip_rows * 3200);
        alloc_ok += 1;
    }
    for (shapes) |sh| {
        const total_n = sh.m_rows * sh.row_elems;
        try std.testing.expect(total_n * 2 <= max_b);
        var row0: usize = 0;
        while (row0 < sh.m_rows) : (row0 += strip_rows) {
            const cur_rows = @min(strip_rows, sh.m_rows - row0);
            const cur_n = cur_rows * sh.row_elems;
            for (0..8) |r| {
                for (0..cur_n) |i| {
                    const gi = row0 * sh.row_elems + i;
                    inputs[r][i] = @truncate((r *% 1315423911 +% gi *% 2654435761) >> 16);
                }
            }
            // Phase 1: write self + push to (r ^ 4).
            for (0..8) |r| {
                const opp = r ^ 4;
                @memcpy(stage_self[r][0..cur_n], inputs[r][0..cur_n]);
                @memcpy(stage_peer[opp][0..cur_n], inputs[r][0..cur_n]);
            }
            // Phase 2: verify every rank reconstructs all 8 columns from local + 3 intra-island peers.
            for (0..8) |r| {
                const opp = r ^ 4;
                const local_base = r & ~@as(usize, 3);
                const local_rank = r & 3;
                for (0..cur_rows) |t| {
                    const src_off = t * sh.row_elems;
                    @memcpy(row_buf[r * sh.row_elems .. (r + 1) * sh.row_elems], inputs[r][src_off .. src_off + sh.row_elems]);
                    @memcpy(row_buf[opp * sh.row_elems .. (opp + 1) * sh.row_elems], stage_peer[r][src_off .. src_off + sh.row_elems]);
                    for (1..4) |k| {
                        const lp = local_base + ((local_rank + k) & 3);
                        const op = lp ^ 4;
                        @memcpy(row_buf[lp * sh.row_elems .. (lp + 1) * sh.row_elems], stage_self[lp][src_off .. src_off + sh.row_elems]);
                        @memcpy(row_buf[op * sh.row_elems .. (op + 1) * sh.row_elems], stage_peer[lp][src_off .. src_off + sh.row_elems]);
                    }
                    for (0..8) |src_r| {
                        try std.testing.expectEqualSlices(
                            u16,
                            inputs[src_r][src_off .. src_off + sh.row_elems],
                            row_buf[src_r * sh.row_elems .. (src_r + 1) * sh.row_elems],
                        );
                    }
                }
            }
        }
    }
}

test "shouldUseIslandHostGather gating and 4+4 intra-island bit-exactness" {
    const max_b: usize = 20 * 1024 * 1024;
    const engram_q_u32: usize = (2048 * 6 * 1024) >> 2; // 12 MiB
    const engram_sc_u32: usize = (2048 * 6 * 32) >> 2; // 384 KiB
    try std.testing.expect(TpGroup.shouldUseIslandHostGather(false, true, .auto, 8, 4, engram_q_u32, max_b));
    try std.testing.expect(TpGroup.shouldUseIslandHostGather(false, true, .auto, 8, 4, engram_sc_u32, max_b));
    try std.testing.expect(!TpGroup.shouldUseIslandHostGather(true, true, .auto, 8, 4, engram_q_u32, max_b));
    try std.testing.expect(!TpGroup.shouldUseIslandHostGather(false, false, .auto, 8, 4, engram_q_u32, max_b));
    try std.testing.expect(!TpGroup.shouldUseIslandHostGather(false, true, .off, 8, 4, engram_q_u32, max_b));
    try std.testing.expect(!TpGroup.shouldUseIslandHostGather(false, true, .auto, 8, 3, engram_q_u32, max_b));
    try std.testing.expect(!TpGroup.shouldUseIslandHostGather(false, true, .auto, 6, 4, engram_q_u32, max_b));
    try std.testing.expect(!TpGroup.shouldUseIslandHostGather(false, true, .auto, 8, 4, 16383, max_b));
    try std.testing.expect(!TpGroup.shouldUseIslandHostGather(false, true, .auto, 8, 4, (max_b / 16) * 4 * 4 + 4, max_b));

    // Bit-exact simulation of hix2_p2p_island_host_gather_u32 (world=8, G=4) covering aligned
    // (sc-sized) and odd-tail (non-multiple-of-4-u32 & non-divisible-by-4-chunks) inputs.
    const sizes = [_]usize{ 65536, 98304, 65539 };
    for (sizes) |count_u32| {
        const n_vec = count_u32 >> 2;
        const chunk_u4 = (n_vec + 3) / 4;
        const src = try std.testing.allocator.alloc(u32, count_u32);
        defer std.testing.allocator.free(src);
        for (0..count_u32) |i| src[i] = @truncate(i *% 2654435761 +% 0x9E3779B9);

        var stage: [8][8][]u32 = undefined;
        var dst: [8][]u32 = undefined;
        for (0..8) |r| {
            dst[r] = try std.testing.allocator.alloc(u32, count_u32);
            @memset(dst[r], 0);
            for (0..8) |p| {
                stage[r][p] = try std.testing.allocator.alloc(u32, chunk_u4 * 4);
                @memset(stage[r][p], 0);
            }
        }
        defer for (0..8) |r| {
            std.testing.allocator.free(dst[r]);
            for (0..8) |p| std.testing.allocator.free(stage[r][p]);
        };

        // Phase 1: each rank reads only 1/4 from host_pinned, writes local dst + 3 intra-island peers.
        for (0..8) |r| {
            const local_base = r & ~@as(usize, 3);
            const local_rank = r & 3;
            const my_start = @min(local_rank * chunk_u4, n_vec);
            const my_end = @min(my_start + chunk_u4, n_vec);
            const my_len_u32 = (my_end - my_start) * 4;
            const s_off = my_start * 4;
            if (my_len_u32 > 0) {
                @memcpy(dst[r][s_off .. s_off + my_len_u32], src[s_off .. s_off + my_len_u32]);
                for (1..4) |k| {
                    const peer = local_base + ((local_rank + k) & 3);
                    @memcpy(stage[peer][r][0..my_len_u32], src[s_off .. s_off + my_len_u32]);
                }
            }
            for (n_vec * 4..count_u32) |t| dst[r][t] = src[t];
        }
        // Phase 2: pure local gather from own staging buffer for the 3 intra-island peers.
        for (0..8) |r| {
            const local_base = r & ~@as(usize, 3);
            const local_rank = r & 3;
            for (1..4) |k| {
                const peer_loc = (local_rank + k) & 3;
                const peer = local_base + peer_loc;
                const p_start = @min(peer_loc * chunk_u4, n_vec);
                const p_end = @min(p_start + chunk_u4, n_vec);
                const p_len_u32 = (p_end - p_start) * 4;
                const d_off = p_start * 4;
                if (p_len_u32 > 0) {
                    @memcpy(dst[r][d_off .. d_off + p_len_u32], stage[r][peer][0..p_len_u32]);
                }
            }
            try std.testing.expectEqualSlices(u32, src, dst[r]);
        }
    }
}

fn refI4QuantDeq32(x: [32]f32) [32]f32 {
    var any_nf = false;
    var amax: f32 = 0.0;
    for (x) |v| {
        if (!std.math.isFinite(v)) any_nf = true else amax = @max(amax, @abs(v));
    }
    var out: [32]f32 = undefined;
    if (any_nf) {
        for (x, 0..) |v, i| {
            out[i] = if (std.math.isNan(v)) std.math.nan(f32) else if (std.math.isInf(v)) (if (v > 0) std.math.inf(f32) else -std.math.inf(f32)) else 0.0;
        }
        return out;
    }
    if (amax == 0.0) return @splat(0.0);
    const sh: f16 = @floatCast(amax * (1.0 / 7.0));
    const sq: f32 = @floatCast(sh);
    if (!(sq > 0.0 and std.math.isFinite(sq))) return @splat(0.0);
    const inv: f32 = 1.0 / sq;
    for (x, 0..) |v, i| {
        var q: i32 = @intFromFloat(@round(v * inv));
        q = @max(-7, @min(7, q));
        out[i] = @as(f32, @floatFromInt(q)) * sq;
    }
    return out;
}

fn refHierHybridI4I83Hop(inputs: [8][32]f16) [32]f16 {
    var l1: [8][32]f32 = undefined;
    for (0..8) |r| {
        var tmp: [32]f32 = undefined;
        for (0..32) |i| tmp[i] = @floatCast(inputs[r][i]);
        refI8G32Roundtrip(&tmp, true, &l1[r]);
    }
    var l2: [2][32]f32 = undefined;
    for (0..2) |isl| {
        var acc: [32]f32 = @splat(0.0);
        for (0..4) |lj| {
            for (0..32) |i| acc[i] += l1[isl * 4 + lj][i];
        }
        l2[isl] = refI4QuantDeq32(acc);
    }
    var sum: [32]f32 = undefined;
    for (0..32) |i| sum[i] = l2[0][i] + l2[1][i];
    var l3: [32]f32 = undefined;
    refI8G32Roundtrip(&sum, true, &l3);
    var out: [32]f16 = undefined;
    for (0..32) |i| out[i] = @floatCast(l3[i]);
    return out;
}

test "mode=6 coded_u4 audit and mode=7 hybrid i4/i8 3-hop error/overflow bounds" {
    // Wire byte budget at real DSV4.1 prefill chunk (m=2048, hidden=5120, W=8, G=4).
    const chunk_e: u64 = 2048 * 5120 / 4;
    const b_raw = hierCrossMaxBytes(chunk_e, 2); // FP32: 10.49 MiB
    const b_f16 = hierCrossMaxBytes(chunk_e, 3); // FP16+ov: 5.28 MiB
    const b_i8_f16s = hierCrossMaxBytes(chunk_e, 5); // int8_g32 f16s: 2.79 MiB
    const b_coded = hierCrossMaxBytes(chunk_e, 6); // coded_u4 slot: 68B/32 = 5.57 MiB
    const b_i4 = hierCrossMaxBytes(chunk_e, 7); // int4_g32 f16s: 1.47 MiB (0.5625 B/elem)
    try std.testing.expect(b_i4 < b_i8_f16s and b_i8_f16s < b_f16 and b_f16 < b_coded and b_coded < b_raw);
    try std.testing.expect(b_i8_f16s > b_i4 * 18 / 10);
    const slot: usize = (2048 * 5120 * 2 + 4096 + 255) & ~@as(usize, 255);
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 6, slot));
    try std.testing.expect(hierFitsHalfSlot(2048 * 5120, 4, 7, slot));

    // Audit finding for mode=6: unguarded Hop-2 `part_h = hix2_f2h_bits(acc)` overflows on
    // cancelling +/-40000 4-rank island sums (160000 -> +Inf, -160000 -> -Inf, sum -> NaN),
    // whereas mode=3 guards it via ov_mask and mode=7's `1/7` FP16 scale stays finite (22857 <= 65504).
    const pos_inf_h: f16 = @floatCast(@as(f32, 40000.0) * 4.0);
    const neg_inf_h: f16 = @floatCast(@as(f32, -40000.0) * 4.0);
    try std.testing.expect(std.math.isNan(@as(f32, pos_inf_h) + @as(f32, neg_inf_h)));

    // Verify mode=7 balanced error bound (RMSE < 10% of group peak) + cancelling overflow + NaN/Inf.
    var norm_in: [8][32]f16 = undefined;
    for (0..8) |r| {
        for (0..32) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 19 + i * 11) % 31)) - 15)) * 0.1;
            norm_in[r][i] = @floatCast(v);
        }
    }
    const got7 = refHierHybridI4I83Hop(norm_in);
    var ref_max: f32 = 0.0;
    var mse: f64 = 0.0;
    for (0..32) |i| {
        var acc: f32 = 0.0;
        for (0..8) |r| acc += @as(f32, norm_in[r][i]);
        ref_max = @max(ref_max, @abs(acc));
        const d: f64 = @as(f64, @as(f32, got7[i]) - acc);
        mse += d * d;
    }
    const rmse = @sqrt(mse / 32.0);
    try std.testing.expect(rmse / ref_max < 0.10);

    var ov_in = norm_in;
    for (0..4) |lj| {
        ov_in[lj][0] = 40000.0;
        ov_in[4 + lj][0] = -40000.0;
    }
    const ov7 = refHierHybridI4I83Hop(ov_in);
    try std.testing.expect(std.math.isFinite(ov7[0]) and @abs(@as(f32, ov7[0])) < 10.0);

    var nf_in = norm_in;
    nf_in[0][5] = std.math.inf(f16);
    nf_in[2][6] = -std.math.inf(f16);
    nf_in[7][7] = std.math.nan(f16);
    const nf7 = refHierHybridI4I83Hop(nf_in);
    try std.testing.expect(std.math.isPositiveInf(nf7[5]) and std.math.isNegativeInf(nf7[6]) and std.math.isNan(nf7[7]));
}

test "shouldUseHierAllGatherI8 gating, wire sizing, accuracy and rank determinism" {
    const max_b: usize = 20 * 1024 * 1024;
    try std.testing.expect(TpGroup.shouldUseHierAllGatherI8(false, true, .auto, 8, 4, 2048, 3200, max_b));
    try std.testing.expect(TpGroup.shouldUseHierAllGatherI8(false, true, .auto, 8, 4, 64, 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGatherI8(true, true, .auto, 8, 4, 64, 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGatherI8(false, false, .auto, 8, 4, 64, 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGatherI8(false, true, .off, 8, 4, 64, 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGatherI8(false, true, .auto, 4, 4, 64, 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGatherI8(false, true, .auto, 8, 2, 64, 3200, max_b));
    try std.testing.expect(!TpGroup.shouldUseHierAllGatherI8(false, true, .auto, 8, 4, 64, 3208, max_b));
    // Verify 1.88x wire compression on Engram allGather (2048x3200): 12.5 MiB -> 6.64 MiB/rank.
    const fp16_bytes: usize = 2048 * 3200 * 2;
    const i8_bytes: usize = (2048 * 3200 / 32) * @as(usize, HIER_I8_F16S_GROUP_BYTES);
    try std.testing.expectEqual(@as(usize, 13_107_200), fp16_bytes);
    try std.testing.expectEqual(@as(usize, 6_963_200), i8_bytes);
    try std.testing.expect(i8_bytes * 18 < fp16_bytes * 10);

    // Accuracy + NaN/Inf sentinel + deterministic replica check across all 8 ranks.
    var inputs: [8][32]f16 = undefined;
    for (0..8) |r| {
        for (0..32) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 23 + i * 7) % 37)) - 18)) * 0.125;
            inputs[r][i] = @floatCast(v);
        }
    }
    var ref_max: f32 = 0.0;
    var max_abs: f32 = 0.0;
    var encoded_dec: [8][32]f16 = undefined;
    for (0..8) |r| {
        var f_in: [32]f32 = undefined;
        var f_out: [32]f32 = undefined;
        for (0..32) |i| f_in[i] = @floatCast(inputs[r][i]);
        refI8G32Roundtrip(&f_in, true, &f_out);
        for (0..32) |i| {
            encoded_dec[r][i] = @floatCast(f_out[i]);
            ref_max = @max(ref_max, @abs(f_in[i]));
            max_abs = @max(max_abs, @abs(@as(f32, encoded_dec[r][i]) - f_in[i]));
        }
    }
    try std.testing.expect(max_abs / ref_max < 0.02);

    // Owning rank emits encoded_dec[r] (not raw inputs[r]) -> rank_diff_bytes == 0 across all 8 ranks.
    var out_ranks: [8][8][32]u16 = undefined;
    for (0..8) |dst_r| {
        for (0..8) |src_r| {
            for (0..32) |i| out_ranks[dst_r][src_r][i] = @bitCast(encoded_dec[src_r][i]);
        }
    }
    for (1..8) |dst_r| {
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&out_ranks[0]), std.mem.asBytes(&out_ranks[dst_r]));
    }

    var nf_in: [32]f32 = @splat(0.25);
    var nf_out: [32]f32 = undefined;
    nf_in[3] = std.math.inf(f32);
    nf_in[9] = -std.math.inf(f32);
    nf_in[17] = std.math.nan(f32);
    refI8G32Roundtrip(&nf_in, true, &nf_out);
    try std.testing.expect(std.math.isPositiveInf(nf_out[3]) and std.math.isNegativeInf(nf_out[9]) and std.math.isNan(nf_out[17]));
}

test "mode=3 prestaged L1 sharding matches p2p_hier_4x2_impl vec8 alignment" {
    const group_size: usize = 4;
    for ([_]usize{ 2048 * 5120, 64 * 5120, 100 * 5120, 13 * 8 }) |n_elems| {
        try std.testing.expectEqual(@as(usize, 0), n_elems & 7);
        const n_vec_ceil = (n_elems + 7) / 8;
        const chunk_vecs = (n_vec_ceil + group_size - 1) / group_size;
        const chunk_elems = chunk_vecs * 8;
        var seen: usize = 0;
        var idx: usize = 0;
        while (idx < n_elems) : (idx += 8) {
            const local_j = idx / chunk_elems;
            const local_off = idx - local_j * chunk_elems;
            try std.testing.expect(local_j < group_size);
            try std.testing.expectEqual(@as(usize, 0), local_off & 7);
            try std.testing.expect(local_off + 8 <= chunk_elems);
            try std.testing.expectEqual(local_j, (idx + 7) / chunk_elems);
            seen += 8;
        }
        try std.testing.expectEqual(n_elems, seen);
    }
    try std.testing.expectEqual(@as(u32, 3 | (4 << 4) | abi.HIX2_P2P_HIER_FLAG_PRESTAGED_L1), @as(u32, 0x143));
}

test "setupStage stage_valid prevents double-free and autotune falls back cleanly on OOM" {
    const MockHal = struct {
        fail_alloc_at: ?usize = null,
        alloc_calls: usize = 0,
        next_va: u64 = 0x1000_0000,
        live_count: usize = 0,
        freed_vas: [64]u64 = @splat(0),
        freed_n: usize = 0,
        double_free: bool = false,
        report_mem: [2][64]u8 align(8) = @splat(@splat(0)),

        fn uninit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn noop(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.alloc_calls;
            self.alloc_calls += 1;
            if (self.fail_alloc_at) |fail_at| {
                if (idx >= fail_at) return error.OutOfMemory;
            }
            const va = self.next_va;
            self.next_va += ((bytes + 4095) & ~@as(usize, 4095)) + 4096;
            self.live_count += 1;
            return .{ .va = va, .size = bytes, .handle = va, .host_ptr = null, .kind = kind, .dev_idx = dev };
        }
        fn imp(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (buf.va == 0) return;
            for (self.freed_vas[0..self.freed_n]) |prev| {
                if (prev == buf.va) {
                    self.double_free = true;
                    return;
                }
            }
            if (self.freed_n < self.freed_vas.len) {
                self.freed_vas[self.freed_n] = buf.va;
                self.freed_n += 1;
            }
            self.live_count -= 1;
        }
        fn peer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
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
        fn ske(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn fq(_: *anyopaque, _: hal.QueueHandle) void {}
        fn sb(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn ws(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn ps(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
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

        const vt = hal.DeviceHAL.VTable{
            .initDevices = uninit,
            .deinit = noop,
            .allocMem = allocMem,
            .importDmabuf = imp,
            .freeMem = freeMem,
            .enablePeerAccess = peer,
            .loadHsaco = load,
            .getKernel = kern,
            .createQueue = cq,
            .destroyQueue = dq,
            .submitKernel = sk,
            .submitKernelEx = ske,
            .flushQueue = fq,
            .submitBarrier = sb,
            .waitSignal = ws,
            .pollSignal = ps,
            .submitCopyAsync = sca,
            .submitCopyBatchAsync = scba,
            .copyH2D = h2d,
            .copyD2H = d2h,
            .allocSignal = asig,
            .freeSignal = fsig,
            .simdCount = simd,
            .gfxTarget = gfx,
            .beginGraphCapture = bg,
            .endGraphCapture = eg,
            .replayGraph = rg,
        };
    };

    var mock = MockHal{};
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vt };
    var grp: TpGroup = undefined;
    grp.allocator = std.testing.allocator;
    grp.device = dev;
    grp.world = 2;
    grp.max_bytes = 256 * 1024;
    grp.mem_kind = .device_cached;
    grp.p2p_stage_kind = .device_cached;
    grp.host_mailbox = false;
    grp.p2p_mode = .on;
    grp.coded_mode = .auto;
    grp.hier_mode = .off;
    grp.hier_prefill_mode = .auto;
    grp.hier_group_size = 0;
    grp.has_asymmetric_shards = false;
    grp.stage_valid = false;
    grp.queues_valid = false;
    grp.ar_hier_f16 = @splat(null);
    grp.handoff_ring = null;
    grp.done_ring = null;
    grp.queues = @splat(.{ .dev_idx = 0, .idx = 0 });
    grp.sigs = @splat(.{ .handle_va = 0, .host_ptr = null });
    grp.zero_u32 = @splat(std.mem.zeroes(hal.KernelDesc));
    const empty_buf: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .device_cached, .dev_idx = 0 };
    grp.stage_bufs = @splat(empty_buf);
    grp.arrive_bufs = @splat(empty_buf);
    grp.seq_bufs = @splat(empty_buf);
    grp.timeout_bufs = @splat(empty_buf);
    grp.state_bufs = @splat(empty_buf);
    grp.report_bufs = @splat(empty_buf);
    grp.report_bufs[0] = .{ .va = 0, .size = 64, .handle = 0, .host_ptr = &mock.report_mem[0], .kind = .host_pinned, .dev_idx = 0 };
    grp.report_bufs[1] = .{ .va = 0, .size = 64, .handle = 0, .host_ptr = &mock.report_mem[1], .kind = .host_pinned, .dev_idx = 1 };

    // 1. Initial setup succeeds -> stage_valid == true, 2 live stage bufs.
    try grp.setupStage();
    try std.testing.expect(grp.stage_valid);
    try std.testing.expectEqual(@as(usize, 2), mock.live_count);

    // 2. autotune() hits OOM on rank 0 out_buf (alloc call #3: rank0 in succeeds, rank0 out fails).
    mock.fail_alloc_at = mock.alloc_calls + 1;
    try grp.autotune(.{ .prefill_elems = 65536, .decode_elems = 1024 }, false);
    try std.testing.expect(grp.stage_valid);
    try std.testing.expectEqual(false, grp.host_mailbox);
    try std.testing.expectEqual(policy.CodedMode.auto, grp.coded_mode);
    try std.testing.expectEqual(@as(usize, 2), mock.live_count);
    try std.testing.expect(!mock.double_free);

    // 3. Failed stage switch leaves stage_valid == false without double-freeing in recovery or deinit.
    mock.fail_alloc_at = mock.alloc_calls;
    try std.testing.expectError(error.OutOfMemory, grp.applyAutotuneCand(.{ .hmb = true, .coded = .off }));
    try std.testing.expect(!grp.stage_valid);
    try std.testing.expectEqual(@as(usize, 0), mock.live_count);
    try std.testing.expect(!mock.double_free);

    // Recovery attempt fails cleanly too, still zero double-frees, and deinit is a safe no-op for stage_bufs.
    try std.testing.expectError(error.OutOfMemory, grp.applyAutotuneCand(.{ .hmb = false, .coded = .auto }));
    try std.testing.expect(!grp.stage_valid);
    grp.deinit();
    try std.testing.expect(!mock.double_free);
    try std.testing.expectEqual(@as(usize, 0), mock.live_count);
}

test "shouldRunAutotune skips explicit HIX2_TP_PRIO_QUEUE overrides (0 and 1) and keeps auto" {
    try std.testing.expect(TpGroup.shouldRunAutotune(4, true, .auto, .auto, .auto, null, true));
    try std.testing.expect(TpGroup.shouldRunAutotune(4, true, .auto, .auto, .off, null, true));
    try std.testing.expect(!TpGroup.shouldRunAutotune(4, true, .auto, .auto, .auto, false, true));
    try std.testing.expect(!TpGroup.shouldRunAutotune(4, true, .auto, .auto, .auto, true, true));
    try std.testing.expect(!TpGroup.shouldRunAutotune(4, true, .auto, .auto, .on, null, true));
    try std.testing.expect(!TpGroup.shouldRunAutotune(4, true, .on, .auto, .auto, null, true));
    try std.testing.expect(!TpGroup.shouldRunAutotune(4, true, .auto, .off, .auto, null, true));
    try std.testing.expect(!TpGroup.shouldRunAutotune(4, true, .auto, .auto, .auto, null, false));
    try std.testing.expect(!TpGroup.shouldRunAutotune(4, false, .auto, .auto, .auto, null, true));
    try std.testing.expect(!TpGroup.shouldRunAutotune(1, true, .auto, .auto, .auto, null, true));
}

test "autotune quiesces queues before freeing scratch, propagates non-OOM, and handles final-apply fallback" {
    const Event = enum { destroy_q, free_scratch, free_other };
    const TraceHal = struct {
        fail_alloc_err: ?hal.Error = null,
        fail_alloc_at: ?usize = null,
        fail_submit_at: ?usize = null,
        fail_wait_err: ?hal.Error = null,
        alloc_calls: usize = 0,
        submit_calls: usize = 0,
        destroy_q_calls: usize = 0,
        events: [64]Event = undefined,
        ev_n: usize = 0,
        scratch_min_va: u64 = 0,
        report_mem: [2][64]u8 align(8) = @splat(@splat(0)),
        next_va: u64 = 0x2000_0000,

        fn record(self: *@This(), ev: Event) void {
            if (self.ev_n < self.events.len) {
                self.events[self.ev_n] = ev;
                self.ev_n += 1;
            }
        }
        fn uninit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn noop(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.alloc_calls;
            self.alloc_calls += 1;
            if (self.fail_alloc_at) |at| {
                if (idx >= at) return self.fail_alloc_err orelse error.OutOfMemory;
            }
            const va = self.next_va;
            self.next_va += ((bytes + 4095) & ~@as(usize, 4095)) + 4096;
            return .{ .va = va, .size = bytes, .handle = va, .host_ptr = null, .kind = kind, .dev_idx = dev };
        }
        fn imp(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (buf.va == 0) return;
            if (self.scratch_min_va != 0 and buf.va >= self.scratch_min_va) {
                self.record(.free_scratch);
            } else {
                self.record(.free_other);
            }
        }
        fn peer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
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
        fn dq(ctx: *anyopaque, _: hal.QueueHandle) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.destroy_q_calls += 1;
            self.record(.destroy_q);
        }
        fn sk(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn ske(ctx: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.submit_calls;
            self.submit_calls += 1;
            if (self.fail_submit_at) |at| {
                if (idx == at) return error.IoctlFailed;
            }
        }
        fn fq(_: *anyopaque, _: hal.QueueHandle) void {}
        fn sb(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn ws(ctx: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail_wait_err) |err| return err;
        }
        fn ps(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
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

        const vt = hal.DeviceHAL.VTable{
            .initDevices = uninit,
            .deinit = noop,
            .allocMem = allocMem,
            .importDmabuf = imp,
            .freeMem = freeMem,
            .enablePeerAccess = peer,
            .loadHsaco = load,
            .getKernel = kern,
            .createQueue = cq,
            .destroyQueue = dq,
            .submitKernel = sk,
            .submitKernelEx = ske,
            .flushQueue = fq,
            .submitBarrier = sb,
            .waitSignal = ws,
            .pollSignal = ps,
            .submitCopyAsync = sca,
            .submitCopyBatchAsync = scba,
            .copyH2D = h2d,
            .copyD2H = d2h,
            .allocSignal = asig,
            .freeSignal = fsig,
            .simdCount = simd,
            .gfxTarget = gfx,
            .beginGraphCapture = bg,
            .endGraphCapture = eg,
            .replayGraph = rg,
        };

        fn makeGroup(self: *@This()) TpGroup {
            const dev = hal.DeviceHAL{ .ctx = self, .vtable = &vt };
            const dummy_k = std.mem.zeroes(hal.KernelDesc);
            const zero_buf = hal.GpuBuf{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .device_cached, .dev_idx = 0 };
            var grp = TpGroup{
                .allocator = std.testing.allocator,
                .device = dev,
                .world = 2,
                .max_bytes = 256 * 1024,
                .mem_kind = .device_cached,
                .gpu_indices = @splat(0),
                .queues = @splat(.{ .dev_idx = 0, .idx = 0 }),
                .sigs = @splat(.{ .handle_va = 0, .host_ptr = null }),
                .ar_f16 = @splat(dummy_k),
                .ar_ti8_f16 = @splat(dummy_k),
                .ar_f32 = @splat(dummy_k),
                .ar_pipe_f16 = @splat(dummy_k),
                .ar_pipe_f32 = @splat(dummy_k),
                .ar_pipe_bf16 = @splat(dummy_k),
                .ar_coded_u4_f16 = @splat(dummy_k),
                .ar_coded_u4_bf16 = @splat(dummy_k),
                .ar_wht6_f16 = @splat(dummy_k),
                .ar_wht6_bf16 = @splat(dummy_k),
                .use_ti8 = true,
                .host_mailbox = false,
                .p2p_mode = .auto,
                .piecewise_mode = .auto,
                .coded_mode = .auto,
                .prio_queue = false,
                .prio_queue_handoff = false,
                .has_asymmetric_shards = false,
                .shard_weights = @splat(1.0),
                .pcie_rates_gbs = @splat(32.0),
                .numa_nodes = @splat(0),
                .ag_f16 = @splat(dummy_k),
                .argmax_f32 = @splat(dummy_k),
                .zero_u32 = @splat(dummy_k),
                .stage_bufs = @splat(zero_buf),
                .arrive_bufs = @splat(zero_buf),
                .seq_bufs = @splat(zero_buf),
                .timeout_bufs = @splat(zero_buf),
                .report_bufs = @splat(zero_buf),
                .state_bufs = @splat(zero_buf),
                .state_vas = @splat(0),
                .p2p_stage_kind = .device_uncached,
                .stage_valid = false,
                .queues_valid = true,
            };
            grp.report_bufs[0].host_ptr = &self.report_mem[0];
            grp.report_bufs[1].host_ptr = &self.report_mem[1];
            return grp;
        }
    };

    // 1. Timeout during timeAllReduce stops all collective queues before freeing scratch, and deinit does not double-destroy.
    {
        var mock = TraceHal{};
        var grp = mock.makeGroup();
        try grp.setupStage();
        mock.scratch_min_va = mock.next_va;
        mock.fail_wait_err = error.Timeout;
        try std.testing.expectError(error.Timeout, grp.autotune(.{ .prefill_elems = 65536, .decode_elems = 1024 }, false));
        try std.testing.expectEqual(@as(usize, 2), mock.destroy_q_calls);
        try std.testing.expect(!grp.queues_valid);
        try std.testing.expect(mock.ev_n >= 6);
        try std.testing.expectEqual(Event.destroy_q, mock.events[0]);
        try std.testing.expectEqual(Event.destroy_q, mock.events[1]);
        try std.testing.expectEqual(Event.free_scratch, mock.events[2]);
        grp.deinit();
        try std.testing.expectEqual(@as(usize, 2), mock.destroy_q_calls);
    }

    // 2. Mid-rank submit error also stops all queues before freeing scratch.
    {
        var mock = TraceHal{};
        var grp = mock.makeGroup();
        try grp.setupStage();
        mock.scratch_min_va = mock.next_va;
        mock.fail_submit_at = 1; // rank 0 submitted, rank 1 fails
        try std.testing.expectError(error.IoctlFailed, grp.autotune(.{ .prefill_elems = 65536, .decode_elems = 1024 }, false));
        try std.testing.expectEqual(@as(usize, 2), mock.destroy_q_calls);
        try std.testing.expectEqual(Event.destroy_q, mock.events[0]);
        try std.testing.expectEqual(Event.destroy_q, mock.events[1]);
        try std.testing.expectEqual(Event.free_scratch, mock.events[2]);
        grp.deinit();
        try std.testing.expectEqual(@as(usize, 2), mock.destroy_q_calls);
    }

    // 3. Non-OOM scratch allocation error propagates cleanly instead of silently skipping autotune.
    {
        var mock = TraceHal{};
        var grp = mock.makeGroup();
        try grp.setupStage();
        mock.fail_alloc_at = mock.alloc_calls;
        mock.fail_alloc_err = error.IoctlFailed;
        try std.testing.expectError(error.IoctlFailed, grp.autotune(.{ .prefill_elems = 65536, .decode_elems = 1024 }, false));
        grp.deinit();
    }

    // 4. Final-apply BAR->host_mailbox fallback selects the best measured host_mailbox candidate.
    {
        const cands = [_]TpGroup.AutotuneCand{
            .{ .hmb = false, .coded = .auto },
            .{ .hmb = false, .coded = .off },
            .{ .hmb = true, .coded = .off },
            .{ .hmb = true, .coded = .auto },
        };
        const samples = [_]policy.AutotuneSample{
            .{ .prefill_ns = 1_000_000, .decode_ns = 20_000 },
            .{ .prefill_ns = 900_000, .decode_ns = 20_000 },
            .{ .prefill_ns = 5_000_000, .decode_ns = 25_000 },
            .{ .prefill_ns = 2_000_000, .decode_ns = 22_000 },
        };
        const cand_idx = [_]usize{ 0, 1, 2, 3 };
        const fb = TpGroup.selectMatchingTransportCand(&cands, &samples, &cand_idx, true).?;
        try std.testing.expectEqual(true, fb.hmb);
        try std.testing.expectEqual(policy.CodedMode.auto, fb.coded);
    }
}

test "HIER_MIN_BYTES enforces 20 KiB flat-1-shot floor on FP16 hierWireModeIfActive" {
    var grp: TpGroup = undefined;
    grp.host_mailbox = false;
    grp.has_asymmetric_shards = false;
    grp.ar_hier_f16 = @splat(null);
    grp.ar_hier_f16[0] = .{
        .symbol_ptr = 1,
        .module_idx = 0,
        .kernarg_size = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = 0,
    };
    grp.hier_mode = .on;
    grp.hier_group_size = 2;
    grp.world = 4;
    grp.hier_prefill_mode = .auto;
    grp.coded_mode = .off;
    grp.max_bytes = 64 * 1024 * 1024;

    try std.testing.expectEqual(@as(usize, 20 * 1024), HIER_MIN_BYTES);
    try std.testing.expectEqual(@as(?u32, null), grp.hierWireModeIfActive(.f16, 4096)); // 8 KiB
    try std.testing.expectEqual(@as(?u32, null), grp.hierWireModeIfActive(.f16, 10239)); // < 20 KiB
    try std.testing.expect(grp.hierWireModeIfActive(.f16, 10240) != null); // exact 20 KiB
}

test "shouldUseTi8ThreeKernel handles auto/on/off across RDNA1/2/3" {
    try std.testing.expectEqual(true, shouldUseTi8ThreeKernel(100101, .auto));
    try std.testing.expectEqual(false, shouldUseTi8ThreeKernel(100300, .auto));
    try std.testing.expectEqual(false, shouldUseTi8ThreeKernel(110000, .auto));

    try std.testing.expectEqual(true, shouldUseTi8ThreeKernel(100101, .on));
    try std.testing.expectEqual(true, shouldUseTi8ThreeKernel(100300, .on));
    try std.testing.expectEqual(true, shouldUseTi8ThreeKernel(110000, .on));

    try std.testing.expectEqual(false, shouldUseTi8ThreeKernel(100101, .off));
    try std.testing.expectEqual(false, shouldUseTi8ThreeKernel(100300, .off));
    try std.testing.expectEqual(false, shouldUseTi8ThreeKernel(110000, .off));
}
