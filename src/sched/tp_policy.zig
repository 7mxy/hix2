const std = @import("std");

pub const MAX_TP_WORLD: usize = 8;

pub const UnitShard = struct {
    off: u32,
    len: u32,
};

pub const TpShardPlan = struct {
    world: u32,
    rank: u32,
    total: u32,
    unit_align: u32,
    off: u32,
    len: u32,
    max_len: u32,
};

pub const KvHeadShard = struct {
    sharded: bool,
    local_heads: u32,
    group_idx: u32,
};

pub const TpPlanError = error{
    InvalidTpWorld,
    InvalidTpRank,
    UnsupportedTpSharding,
};

/// Validates any TP/EP world size in `1..MAX_TP_WORLD` (including non-power-of-2
/// worlds such as `TP=3`, `TP=5`, `TP=6`, `TP=7`).
pub fn validateTpWorld(world: u32) TpPlanError!void {
    if (world == 0 or world > MAX_TP_WORLD) return error.InvalidTpWorld;
}

pub fn isPowerOfTwoWorld(world: u32) bool {
    return world > 0 and (world & (world - 1)) == 0;
}

/// Returns true for valid non-power-of-2 multi-GPU worlds (`3, 5, 6, 7`).
pub fn isNonPowerOfTwoWorld(world: u32) bool {
    return world >= 3 and world <= MAX_TP_WORLD and !isPowerOfTwoWorld(world);
}

pub const CollectiveTopology = enum {
    single_gpu,
    pairwise_bar,
    all_to_all_bar,
    p2p_ring_fallback,
};

pub const RingEdge = struct {
    src_rank: u32 = 0,
    dst_rank: u32 = 0,
    p2p_direct: bool = false,
    bw_gbs: f64 = 0.0,
};

/// Deterministic ring ordering and fallback metadata for non-power-of-2
/// (`TP=3/5/6/7`), cross-switch, or partial-P2P topologies.
pub const RingFallbackPlan = struct {
    world: u32 = 1,
    is_non_pow2: bool = false,
    topology: CollectiveTopology = .single_gpu,
    use_ring_fallback: bool = false,
    require_host_mailbox: bool = false,
    cross_switch_hops: u32 = 0,
    ring_order: [MAX_TP_WORLD]u32 = @splat(0),
    edges: [MAX_TP_WORLD]RingEdge = @splat(.{}),
    bottleneck_bw_gbs: f64 = 0.0,

    pub fn orderSlice(self: *const RingFallbackPlan) []const u32 {
        return self.ring_order[0..self.world];
    }

    pub fn edgesSlice(self: *const RingFallbackPlan) []const RingEdge {
        if (self.world <= 1) return &.{};
        return self.edges[0..self.world];
    }

    pub fn nextRank(self: *const RingFallbackPlan, rank: u32) TpPlanError!u32 {
        if (rank >= self.world) return error.InvalidTpRank;
        for (self.ring_order[0..self.world], 0..) |r, idx| {
            if (r == rank) return self.ring_order[(idx + 1) % self.world];
        }
        return error.InvalidTpRank;
    }

    pub fn prevRank(self: *const RingFallbackPlan, rank: u32) TpPlanError!u32 {
        if (rank >= self.world) return error.InvalidTpRank;
        for (self.ring_order[0..self.world], 0..) |r, idx| {
            if (r == rank) return self.ring_order[(idx + self.world - 1) % self.world];
        }
        return error.InvalidTpRank;
    }

    pub fn isValidPermutation(self: *const RingFallbackPlan) bool {
        if (self.world == 0 or self.world > MAX_TP_WORLD) return false;
        var seen: [MAX_TP_WORLD]bool = @splat(false);
        for (self.ring_order[0..self.world]) |r| {
            if (r >= self.world or seen[r]) return false;
            seen[r] = true;
        }
        return true;
    }
};

fn minPositiveBw(a: f64, b: f64) f64 {
    const a_ok = std.math.isFinite(a) and a > 0.0;
    const b_ok = std.math.isFinite(b) and b > 0.0;
    if (a_ok and b_ok) return @min(a, b);
    if (a_ok) return a;
    if (b_ok) return b;
    return 0.0;
}

/// Builds a locality-aware ring fallback plan for any `world` in `1..MAX_TP_WORLD`.
/// Groups GPUs sharing the same `(root_port_id, switch_id)` adjacently to minimize
/// cross-switch hops on mixed PLX topologies (e.g., 3/5/6/7-GPU rigs).
/// When `p2p_matrix` is supplied, it must be row-major of length `world * world`.
pub fn planRingFallback(
    world: u32,
    p2p_matrix: ?[]const bool,
    bw_gbs: []const f64,
    switch_ids: []const u64,
    root_port_ids: []const u64,
) TpPlanError!RingFallbackPlan {
    try validateTpWorld(world);
    const w: usize = @intCast(world);
    var plan = RingFallbackPlan{
        .world = world,
        .is_non_pow2 = isNonPowerOfTwoWorld(world),
    };
    for (0..w) |i| plan.ring_order[i] = @intCast(i);

    if (world == 1) {
        plan.topology = .single_gpu;
        return plan;
    }

    // Stable insertion sort by (root_port_id, switch_id, rank) so same-switch GPUs are contiguous.
    if (switch_ids.len >= w and root_port_ids.len >= w) {
        for (1..w) |i| {
            const key = plan.ring_order[i];
            const k_rp = root_port_ids[key];
            const k_sw = switch_ids[key];
            var j = i;
            while (j > 0) : (j -= 1) {
                const prev = plan.ring_order[j - 1];
                const p_rp = root_port_ids[prev];
                const p_sw = switch_ids[prev];
                const less = (k_rp < p_rp) or (k_rp == p_rp and k_sw < p_sw) or (k_rp == p_rp and k_sw == p_sw and key < prev);
                if (!less) break;
                plan.ring_order[j] = prev;
            }
            plan.ring_order[j] = key;
        }
    }

    var full_mesh_p2p = true;
    if (p2p_matrix) |mat| {
        if (mat.len < w * w) return error.UnsupportedTpSharding;
        for (0..w) |i| {
            for (0..w) |j| {
                if (i == j) continue;
                if (!mat[i * w + j]) {
                    full_mesh_p2p = false;
                    break;
                }
            }
            if (!full_mesh_p2p) break;
        }
    }

    const on_same_switch = samePcieSwitch(
        if (switch_ids.len >= w) switch_ids[0..w] else &.{},
        if (root_port_ids.len >= w) root_port_ids[0..w] else &.{},
    );

    var min_edge_bw: f64 = std.math.inf(f64);
    var have_edge_bw = false;
    var cross_hops: u32 = 0;
    var any_non_p2p_edge = false;

    for (0..w) |i| {
        const src = plan.ring_order[i];
        const dst = plan.ring_order[(i + 1) % w];
        const direct = if (p2p_matrix) |mat| mat[@as(usize, src) * w + @as(usize, dst)] else true;
        if (!direct) any_non_p2p_edge = true;
        const src_bw = if (bw_gbs.len >= w) bw_gbs[src] else 0.0;
        const dst_bw = if (bw_gbs.len >= w) bw_gbs[dst] else 0.0;
        const ebw = minPositiveBw(src_bw, dst_bw);
        if (ebw > 0.0 and ebw < min_edge_bw) {
            min_edge_bw = ebw;
            have_edge_bw = true;
        }
        if (switch_ids.len >= w and root_port_ids.len >= w) {
            if (switch_ids[src] == 0 or switch_ids[src] != switch_ids[dst] or root_port_ids[src] != root_port_ids[dst]) {
                cross_hops += 1;
            }
        }
        plan.edges[i] = .{
            .src_rank = src,
            .dst_rank = dst,
            .p2p_direct = direct,
            .bw_gbs = ebw,
        };
    }

    plan.bottleneck_bw_gbs = if (have_edge_bw) min_edge_bw else 0.0;
    plan.cross_switch_hops = cross_hops;
    plan.require_host_mailbox = any_non_p2p_edge;

    if (world == 2) {
        plan.topology = .pairwise_bar;
        plan.use_ring_fallback = !full_mesh_p2p;
    } else if (plan.is_non_pow2 or !full_mesh_p2p or (!on_same_switch and switch_ids.len >= w and root_port_ids.len >= w)) {
        plan.topology = .p2p_ring_fallback;
        plan.use_ring_fallback = true;
    } else {
        plan.topology = .all_to_all_bar;
        plan.use_ring_fallback = false;
    }
    return plan;
}

/// Computes an aligned shard table for any `world` (including `TP=3/5/6/7`),
/// balancing shards by the actual measured minimum of normalized per-rank VRAM
/// capacity and effective PCIe link bandwidth (no artificial floor inflation) so
/// neither a smaller-VRAM nor slower-link GPU is over-assigned. Ranks whose
/// proportional share rounds to zero aligned units receive 0 elements.
pub fn computeVramBandwidthShardTable(
    n_elems: u32,
    world: u32,
    unit_elems: u32,
    vram_bytes: []const u64,
    bw_gbs: []const f64,
) TpPlanError!ShardTable {
    try validateTpWorld(world);
    const w: usize = @intCast(world);
    var weights: [MAX_TP_WORLD]f64 = @splat(0.0);
    fillEvenWeights(w, &weights);

    if (w > 1) {
        const have_vram = (vram_bytes.len >= w) and blk: {
            for (vram_bytes[0..w]) |v| {
                if (v == 0) break :blk false;
            }
            break :blk true;
        };
        const have_bw = (bw_gbs.len >= w) and blk: {
            for (bw_gbs[0..w]) |b| {
                if (!std.math.isFinite(b) or b <= 0.0) break :blk false;
            }
            break :blk true;
        };
        if (have_vram or have_bw) {
            var max_vram: f64 = 1.0;
            var max_bw: f64 = 1.0;
            if (have_vram) {
                max_vram = 0.0;
                for (vram_bytes[0..w]) |v| {
                    const vf: f64 = @floatFromInt(v);
                    if (vf > max_vram) max_vram = vf;
                }
            }
            if (have_bw) {
                max_bw = 0.0;
                for (bw_gbs[0..w]) |b| {
                    if (b > max_bw) max_bw = b;
                }
            }
            var raw: [MAX_TP_WORLD]f64 = @splat(0.0);
            var min_raw: f64 = std.math.inf(f64);
            var max_raw: f64 = 0.0;
            for (0..w) |i| {
                const v_ratio: f64 = if (have_vram) @as(f64, @floatFromInt(vram_bytes[i])) / max_vram else 1.0;
                const b_ratio: f64 = if (have_bw) bw_gbs[i] / max_bw else 1.0;
                const cap = @min(v_ratio, b_ratio);
                if (!std.math.isFinite(cap) or cap <= 0.0) return error.UnsupportedTpSharding;
                raw[i] = cap;
                if (cap < min_raw) min_raw = cap;
                if (cap > max_raw) max_raw = cap;
            }
            // Ignore sub-15% jitter to preserve uniform sharding on symmetric rigs.
            if (max_raw / min_raw > 1.15) {
                var sum: f64 = 0.0;
                for (0..w) |i| sum += raw[i];
                for (0..w) |i| weights[i] = raw[i] / sum;
            }
        }
    }

    return computeShardTable(n_elems, world, unit_elems, weights[0..w]);
}

/// Generic aligned balanced remainder sharding matching our PP/TP formal model:
/// `base = n_units / world`, `rem = n_units % world`; the first `rem` ranks
/// (cyclically rotated by `rotate_shift % world`) receive `base + 1` units.
/// Fails closed if `total == 0`, `total % unit_align != 0`, or any rank would be empty.
pub fn computeBalancedShard(
    total: u32,
    world: u32,
    rank: u32,
    unit_align_in: u32,
    rotate_shift: u32,
) TpPlanError!TpShardPlan {
    try validateTpWorld(world);
    if (rank >= world or total == 0) return error.InvalidTpRank;
    if (world == 1) {
        return .{
            .world = 1,
            .rank = 0,
            .total = total,
            .unit_align = @max(@as(u32, 1), unit_align_in),
            .off = 0,
            .len = total,
            .max_len = total,
        };
    }
    const unit_align: u32 = @max(@as(u32, 1), unit_align_in);
    if ((total % unit_align) != 0) return error.UnsupportedTpSharding;
    const n_units: u32 = total / unit_align;
    if (n_units < world) return error.UnsupportedTpSharding;
    const base: u32 = n_units / world;
    const rem: u32 = n_units % world;
    const rot: u32 = rotate_shift % world;

    var off_units: u32 = 0;
    var my_units: u32 = 0;
    for (0..world) |ri| {
        const r_u32: u32 = @intCast(ri);
        const slot: u32 = (r_u32 + world - rot) % world;
        const u: u32 = base + @as(u32, if (slot < rem) 1 else 0);
        if (r_u32 < rank) {
            off_units += u;
        } else if (r_u32 == rank) {
            my_units = u;
        }
    }
    const max_units: u32 = base + @as(u32, if (rem > 0) 1 else 0);
    return .{
        .world = world,
        .rank = rank,
        .total = total,
        .unit_align = unit_align,
        .off = off_units * unit_align,
        .len = my_units * unit_align,
        .max_len = max_units * unit_align,
    };
}

/// Exact uniform sharding helper for kernels/loaders that require equal shard
/// sizes across every rank (`total % (world * unit_align) == 0`).
pub fn computeExactShard(
    total: u32,
    world: u32,
    rank: u32,
    unit_align_in: u32,
) TpPlanError!TpShardPlan {
    const plan = try computeBalancedShard(total, world, rank, unit_align_in, 0);
    if (world > 1 and (total % (world * plan.unit_align)) != 0) {
        return error.UnsupportedTpSharding;
    }
    return plan;
}

/// Splits attention heads evenly across `world` ranks (fails closed if indivisible).
pub fn computeHeadShard(num_heads: u32, world: u32, rank: u32) TpPlanError!TpShardPlan {
    return computeExactShard(num_heads, world, rank, 1);
}

/// Computes GQA KV head sharding for any `world >= 1`:
/// - `num_kv_heads % world == 0`: disjoint shard of `num_kv_heads / world` per rank
/// - `world % num_kv_heads == 0`: replicated per group (`1` local KV head per rank)
/// - otherwise: replicate all `num_kv_heads` on every rank (`sharded = false`)
pub fn computeKvHeadShard(num_kv_heads: u32, world: u32, rank: u32) TpPlanError!KvHeadShard {
    try validateTpWorld(world);
    if (rank >= world or num_kv_heads == 0) return error.InvalidTpRank;
    if (world == 1) {
        return .{ .sharded = false, .local_heads = num_kv_heads, .group_idx = 0 };
    }
    if ((num_kv_heads % world) == 0) {
        return .{ .sharded = true, .local_heads = num_kv_heads / world, .group_idx = rank };
    }
    if ((world % num_kv_heads) == 0) {
        return .{ .sharded = true, .local_heads = 1, .group_idx = rank / (world / num_kv_heads) };
    }
    return .{ .sharded = false, .local_heads = num_kv_heads, .group_idx = 0 };
}
pub const CODED_U4_TILE_ELEMS: u32 = 32;
pub const CODED_U4_TILE_SLOT_BYTES: usize = 68; // 4B header + up to 64B raw spill
pub const WHT6_TILE_ELEMS: u32 = 64;
pub const WHT6_TILE_SLOT_BYTES: usize = 52; // 4B header (bf16 scale) + 12 * 4B bit-planes

pub const P2pMode = enum(u8) {
    auto = 1,
    on = 2,
    off = 3,
};

pub const TransportKind = enum(u8) {
    p2p_bar = 0,
    host_mailbox = 1,
};

pub const PiecewiseMode = enum(u8) {
    auto = 0,
    off = 1,
    on = 2,
};

pub const CodedMode = enum(u8) {
    auto = 0,
    off = 1,
    u4 = 2,
};

pub const Dtype = enum(u32) {
    f16 = 0,
    f32 = 1,
    bf16 = 2,

    pub fn elemBytes(self: Dtype) usize {
        return switch (self) {
            .f16, .bf16 => 2,
            .f32 => 4,
        };
    }
};

pub const ArKernelKind = enum {
    legacy_one_or_two_shot,
    legacy_ti8,
    pipe_exact,
    coded_u4,
};

pub const PcieLinkInfo = struct {
    link_speed_gts: f64 = 0.0,
    link_width: u32 = 0,
    bw_gbs: f64 = 0.0,
    numa_node: i32 = -1,
    pcie_switch_id: u64 = 0,
    pcie_root_port_id: u64 = 0,
};

pub const PcieTopoIds = struct {
    switch_id: u64 = 0,
    root_port_id: u64 = 0,
};

fn isAsciiHex(ch: u8) bool {
    return (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F');
}

/// Returns true for canonical Linux sysfs PCI BDF segments (`DDDD:BB:DD.F`).
pub fn isPciBdf(seg: []const u8) bool {
    if (seg.len != 12) return false;
    if (seg[4] != ':' or seg[7] != ':' or seg[10] != '.') return false;
    inline for (.{ 0, 1, 2, 3, 5, 6, 8, 9, 11 }) |i| {
        if (!isAsciiHex(seg[i])) return false;
    }
    return true;
}

/// Deterministic non-zero identifier for a PCI BDF path component (0 reserved for unknown/absent).
pub fn hashPcieTopoId(bdf: []const u8) u64 {
    const h = std.hash.Fnv1a_64.hash(bdf);
    return if (h == 0) 1 else h;
}

/// Extracts deterministic root-port and upstream PCIe-switch IDs from a resolved sysfs device path.
/// Example paths:
/// - Distinct root ports w/ card-internal bridges (`gputest-xl`):
///   `/sys/devices/pci0000:17/0000:17:02.0/0000:18:00.0/0000:19:00.0/0000:1a:00.0`
///   -> root_port=`0000:17:02.0`, switch=`0000:18:00.0` (unique per GPU).
/// - Shared PLX/PEX switch (`par1-cs25` Slot A):
///   `/sys/devices/pci0000:c0/0000:c0:01.1/0000:cb:00.0/0000:cc:00.0/0000:ce:00.0`
///   -> root_port=`0000:c0:01.1`, switch=`0000:cb:00.0` (shared across Slot A GPUs).
/// - Direct root-port attach (no intermediate bridge):
///   `/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0`
///   -> root_port=`0000:00:01.1`, switch=0.
pub fn extractPcieTopologyIds(resolved_sysfs_path: []const u8) PcieTopoIds {
    var ids = PcieTopoIds{};
    var first_bdf: []const u8 = "";
    var second_bdf: []const u8 = "";
    var bdf_count: usize = 0;
    var it = std.mem.splitScalar(u8, resolved_sysfs_path, '/');
    while (it.next()) |seg| {
        if (!isPciBdf(seg)) continue;
        if (bdf_count == 0) {
            first_bdf = seg;
        } else if (bdf_count == 1) {
            second_bdf = seg;
        }
        bdf_count += 1;
    }
    if (bdf_count >= 1) ids.root_port_id = hashPcieTopoId(first_bdf);
    // Require >= 3 BDF components (root_port, bridge..., endpoint) so the endpoint itself
    // is never misclassified as a switch bridge.
    if (bdf_count >= 3) ids.switch_id = hashPcieTopoId(second_bdf);
    return ids;
}

/// Returns true when all GPUs share the same non-zero upstream PCIe switch and root port.
pub fn samePcieSwitch(switch_ids: []const u64, root_port_ids: []const u64) bool {
    if (switch_ids.len < 2 or root_port_ids.len < switch_ids.len) return false;
    const sw0 = switch_ids[0];
    const rp0 = root_port_ids[0];
    if (sw0 == 0 or rp0 == 0) return false;
    for (1..switch_ids.len) |i| {
        if (switch_ids[i] != sw0 or root_port_ids[i] != rp0) return false;
    }
    return true;
}

pub const ShardTable = struct {
    shard_off: [MAX_TP_WORLD + 1]u32 = @splat(0),
    sh_max: u32 = 0,
};

pub const ArDispatchPlan = struct {
    kernel: ArKernelKind,
    n_pieces: u32,
    shards: ShardTable,
    flags: u32,
};

pub fn trimAscii(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

pub fn parseLinkSpeedGts(raw: []const u8) f64 {
    const t = trimAscii(raw);
    if (t.len == 0) return 0.0;
    var end: usize = 0;
    var seen_dot = false;
    while (end < t.len) : (end += 1) {
        const ch = t[end];
        if (ch >= '0' and ch <= '9') continue;
        if (ch == '.' and !seen_dot) {
            seen_dot = true;
            continue;
        }
        break;
    }
    if (end == 0) return 0.0;
    const val = std.fmt.parseFloat(f64, t[0..end]) catch return 0.0;
    if (!std.math.isFinite(val) or val <= 0.0) return 0.0;
    return val;
}

pub fn parseLinkWidth(raw: []const u8) u32 {
    const t = trimAscii(raw);
    if (t.len == 0) return 0;
    const w = std.fmt.parseInt(u32, t, 10) catch return 0;
    return w;
}

pub fn parseNumaNode(raw: []const u8) i32 {
    const t = trimAscii(raw);
    if (t.len == 0) return -1;
    const n = std.fmt.parseInt(i32, t, 10) catch return -1;
    return if (n >= 0) n else -1;
}

/// Effective unidirectional PCIe payload bandwidth in GB/s from GT/s and lane width.
pub fn linkBandwidthGbs(gts: f64, width: u32) f64 {
    if (!std.math.isFinite(gts) or gts <= 0.0 or width == 0) return 0.0;
    // Gen1/2 (<= 5 GT/s): 8b/10b (80%). Gen3-5 (8..32 GT/s): 128b/130b. Gen6 (>32 GT/s): FLIT.
    const eff: f64 = if (gts <= 5.1)
        0.80
    else if (gts <= 33.0)
        128.0 / 130.0
    else
        0.94;
    return (gts * eff / 8.0) * @as(f64, @floatFromInt(width));
}

fn readTrimmedFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(256)) catch null;
}

/// Probes the weakest PCIe link (speed/width bottleneck) along `/sys/class/drm/renderD<minor>/device`
/// up to the PCIe root port, plus the endpoint's NUMA node. Safe on non-Linux hosts (returns zeros).
pub fn probeLinkBottleneckAtRoot(
    allocator: std.mem.Allocator,
    io: std.Io,
    sysfs_root: []const u8,
    drm_minor: u32,
) PcieLinkInfo {
    var info = PcieLinkInfo{};

    var dev_path_buf: [512]u8 = undefined;
    const dev_path = std.fmt.bufPrint(&dev_path_buf, "{s}/class/drm/renderD{d}/device", .{
        std.mem.trimEnd(u8, sysfs_root, "/"),
        drm_minor,
    }) catch return info;

    var numa_path_buf: [544]u8 = undefined;
    if (std.fmt.bufPrint(&numa_path_buf, "{s}/numa_node", .{dev_path})) |numa_path| {
        if (readTrimmedFile(allocator, io, numa_path)) |raw| {
            defer allocator.free(raw);
            info.numa_node = parseNumaNode(raw);
        }
    } else |_| {}

    const resolved = std.Io.Dir.cwd().realPathFileAlloc(io, dev_path, allocator) catch return info;
    defer allocator.free(resolved);

    const topo_ids = extractPcieTopologyIds(resolved);
    info.pcie_switch_id = topo_ids.switch_id;
    info.pcie_root_port_id = topo_ids.root_port_id;

    var cur: []const u8 = resolved;
    var best_bw: f64 = std.math.inf(f64);
    var found_any = false;
    var depth: usize = 0;
    while (depth < 16) : (depth += 1) {
        var spd_buf: [544]u8 = undefined;
        var wid_buf: [544]u8 = undefined;
        const spd_path = std.fmt.bufPrint(&spd_buf, "{s}/current_link_speed", .{cur}) catch break;
        const wid_path = std.fmt.bufPrint(&wid_buf, "{s}/current_link_width", .{cur}) catch break;

        const spd_raw = readTrimmedFile(allocator, io, spd_path);
        const wid_raw = readTrimmedFile(allocator, io, wid_path);
        if (spd_raw != null and wid_raw != null) {
            defer allocator.free(spd_raw.?);
            defer allocator.free(wid_raw.?);
            const gts = parseLinkSpeedGts(spd_raw.?);
            const width = parseLinkWidth(wid_raw.?);
            const bw = linkBandwidthGbs(gts, width);
            if (bw > 0.0 and bw < best_bw) {
                best_bw = bw;
                info.link_speed_gts = gts;
                info.link_width = width;
                info.bw_gbs = bw;
                found_any = true;
            }
        } else {
            if (spd_raw) |r| allocator.free(r);
            if (wid_raw) |r| allocator.free(r);
            if (found_any) break;
        }

        const parent = std.fs.path.dirname(cur) orelse break;
        if (parent.len == 0 or std.mem.eql(u8, parent, cur) or std.mem.eql(u8, parent, "/")) break;
        cur = parent;
    }

    return info;
}

pub fn probeSysfsGpuInfo(allocator: std.mem.Allocator, io: std.Io, drm_minor: u32) PcieLinkInfo {
    return probeLinkBottleneckAtRoot(allocator, io, "/sys", drm_minor);
}

pub fn parseShardWeightsCsv(csv: []const u8, world: usize, out: *[MAX_TP_WORLD]f64) !void {
    if (world == 0 or world > MAX_TP_WORLD) return error.InvalidArgs;
    var it = std.mem.splitScalar(u8, csv, ',');
    var idx: usize = 0;
    var sum: f64 = 0.0;
    while (it.next()) |part| {
        const t = trimAscii(part);
        if (t.len == 0) return error.InvalidArgs;
        if (idx >= world) return error.InvalidArgs;
        const w = std.fmt.parseFloat(f64, t) catch return error.InvalidArgs;
        if (!std.math.isFinite(w) or w <= 0.0) return error.InvalidArgs;
        out[idx] = w;
        sum += w;
        idx += 1;
    }
    if (idx != world or sum <= 0.0) return error.InvalidArgs;
    for (0..world) |r| {
        out[r] /= sum;
    }
}

pub fn hasAsymmetricWeights(weights: []const f64) bool {
    if (weights.len <= 1) return false;
    var min_w: f64 = weights[0];
    var max_w: f64 = weights[0];
    for (weights[1..]) |w| {
        if (w < min_w) min_w = w;
        if (w > max_w) max_w = w;
    }
    if (min_w <= 0.0) return true;
    return (max_w / min_w) > 1.05;
}

pub fn fillEvenWeights(world: usize, out: *[MAX_TP_WORLD]f64) void {
    if (world == 0) return;
    const inv = 1.0 / @as(f64, @floatFromInt(world));
    for (0..world) |r| out[r] = inv;
    for (world..MAX_TP_WORLD) |r| out[r] = 0.0;
}

/// Resolves normalized per-rank two-shot shard weights from `HIX2_P2P_SHARDS` and probed PCIe link
/// bandwidths. Returns `true` when non-uniform weights are selected.
pub fn resolveShardWeights(
    raw_opt: ?[]const u8,
    bw_gbs: []const f64,
    world: usize,
    out: *[MAX_TP_WORLD]f64,
) !bool {
    if (world == 0 or world > MAX_TP_WORLD) return error.InvalidArgs;
    fillEvenWeights(world, out);
    if (world == 1) return false;

    if (raw_opt) |raw_in| {
        const raw = trimAscii(raw_in);
        if (raw.len > 0 and !std.ascii.eqlIgnoreCase(raw, "auto")) {
            if (std.ascii.eqlIgnoreCase(raw, "even") or
                std.ascii.eqlIgnoreCase(raw, "uniform") or
                std.ascii.eqlIgnoreCase(raw, "off"))
            {
                return false;
            }
            try parseShardWeightsCsv(raw, world, out);
            return hasAsymmetricWeights(out[0..world]);
        }
    }

    if (bw_gbs.len < world) return false;
    var min_bw: f64 = std.math.inf(f64);
    var max_bw: f64 = 0.0;
    for (bw_gbs[0..world]) |bw| {
        if (!std.math.isFinite(bw) or bw <= 0.0) return false;
        if (bw < min_bw) min_bw = bw;
        if (bw > max_bw) max_bw = bw;
    }
    // Ignore sub-15% sysfs/probe jitter; only skew shards on materially asymmetric links.
    if (max_bw / min_bw <= 1.15) return false;

    // Weight proportionally to each rank's bottleneck link capacity with a 5% floor per rank
    // so slower GPUs still participate on medium tensors.
    const floor_w = 0.05;
    var sum: f64 = 0.0;
    for (0..world) |r| {
        const w = @max(floor_w * max_bw, bw_gbs[r]);
        out[r] = w;
        sum += w;
    }
    for (0..world) |r| {
        out[r] /= sum;
    }
    return hasAsymmetricWeights(out[0..world]);
}

/// Partitions `[0, n_elems)` across `world` shards aligned to `unit_elems`.
/// Remainder `n_elems % unit_elems` stays in the final rank's shard.
pub fn computeShardTable(n_elems: u32, world: u32, unit_elems_in: u32, weights: []const f64) ShardTable {
    var tbl = ShardTable{};
    if (world == 0 or world > MAX_TP_WORLD) return tbl;
    const unit_elems: u32 = @max(@as(u32, 1), unit_elems_in);
    const total_units: u32 = n_elems / unit_elems;

    tbl.shard_off[0] = 0;
    var prev_units: u32 = 0;
    var cum_w: f64 = 0.0;
    var r: u32 = 0;
    while (r + 1 < world) : (r += 1) {
        cum_w += if (r < weights.len) weights[r] else (1.0 / @as(f64, @floatFromInt(world)));
        const raw_u: i64 = @intFromFloat(@round(@min(1.0, @max(0.0, cum_w)) * @as(f64, @floatFromInt(total_units))));
        const clamped: u32 = @intCast(@min(@as(i64, total_units), @max(@as(i64, prev_units), raw_u)));
        tbl.shard_off[r + 1] = clamped * unit_elems;
        prev_units = clamped;
    }
    tbl.shard_off[world] = n_elems;

    var max_len: u32 = 0;
    for (0..world) |i| {
        const len = tbl.shard_off[i + 1] - tbl.shard_off[i];
        if (len > max_len) max_len = len;
    }
    tbl.sh_max = max_len;
    return tbl;
}

/// Upper bound on element count assigned to a single shard for sizing staging buffers.
pub fn shardMaxBoundElems(n_elems: u32, world: u32, unit_elems_in: u32, weights: []const f64) u32 {
    return computeShardTable(n_elems, world, unit_elems_in, weights).sh_max;
}

pub fn autoPieces(n_bytes: usize, world: u32, mode: PiecewiseMode, host_mailbox: bool) u32 {
    if (mode == .off or world <= 1) return 1;
    if (mode == .on) {
        if (n_bytes < 16 * 1024) return 1;
        if (n_bytes < 128 * 1024) return 2;
        if (n_bytes < 2 * 1024 * 1024) return 4;
        return 8;
    }
    // `.auto`: single-shot / small payloads suffer barrier overhead if split.
    if (world == 2 and n_bytes < 512 * 1024) return 1;
    if (n_bytes < 64 * 1024) return 1;
    if (n_bytes < 256 * 1024) return 2;
    if (n_bytes < 2 * 1024 * 1024) return if (host_mailbox) 2 else 4;
    return if (host_mailbox) 4 else 6;
}

/// Staging bytes required per `(parity, rank)` sub-slot for `coded_u4` given max shard elems.
pub fn codedU4SlotBytesNeeded(sh_max: u32) usize {
    const body = sh_max & ~@as(u32, CODED_U4_TILE_ELEMS - 1);
    const tail = sh_max - body;
    const tiles: usize = body / CODED_U4_TILE_ELEMS;
    const tail_bytes: usize = @as(usize, tail) * 2 + 16;
    return tiles * CODED_U4_TILE_SLOT_BYTES + tail_bytes;
}

pub fn codedU4FitsSlot(sh_max: u32, slot_bytes: usize) bool {
    return codedU4SlotBytesNeeded(sh_max) <= slot_bytes;
}

/// Staging bytes required per `(parity, rank)` sub-slot for `wht6` given max chunk elems.
pub fn wht6SlotBytesNeeded(chunk_elems: u32) usize {
    const body = chunk_elems & ~@as(u32, WHT6_TILE_ELEMS - 1);
    const tail = chunk_elems - body;
    const tiles: usize = body / WHT6_TILE_ELEMS;
    return tiles * WHT6_TILE_SLOT_BYTES + @as(usize, tail) * 2 + 16;
}

pub fn wht6FitsSlot(chunk_elems: u32, slot_bytes: usize) bool {
    return wht6SlotBytesNeeded(chunk_elems) <= slot_bytes;
}

pub fn selectAllReduceStrategy(
    dtype: Dtype,
    chunk_elems: u32,
    world: u32,
    slot_bytes: usize,
    sync_host: bool,
    use_ti8: bool,
    has_asymmetric_shards: bool,
    piecewise_mode: PiecewiseMode,
    coded_mode: CodedMode,
    host_mailbox: bool,
    weights: []const f64,
) ArDispatchPlan {
    const payload_bytes: usize = @as(usize, chunk_elems) * dtype.elemBytes();
    const flags: u32 = if (host_mailbox) 1 else 0;

    // 1. Preserve tuned FP16 ti8 fast path when P2P BAR symmetric async & ti8 enabled & coded=auto.
    if (dtype == .f16 and coded_mode == .auto and !sync_host and !host_mailbox and
        !has_asymmetric_shards and use_ti8 and world > 2 and chunk_elems >= 32768 and
        piecewise_mode != .on)
    {
        return .{
            .kernel = .legacy_ti8,
            .n_pieces = 1,
            .shards = computeShardTable(chunk_elems, world, 8, weights),
            .flags = flags,
        };
    }

    // 3. Lossless coded_u4 two-shot for BF16/FP16.
    const coded_u4_auto = (coded_mode == .auto and (dtype == .bf16 or dtype == .f16) and
        ((dtype == .bf16 and world >= 2 and chunk_elems >= 4096) or
            (dtype == .f16 and world >= 2 and chunk_elems >= 16384 and (host_mailbox or has_asymmetric_shards or world > 2))));
    if ((coded_mode == .u4 or coded_u4_auto) and (dtype == .bf16 or dtype == .f16) and
        chunk_elems >= CODED_U4_TILE_ELEMS)
    {
        const n_pieces_u4 = autoPieces(payload_bytes, world, piecewise_mode, host_mailbox);
        // Estimate largest per-piece shard to check worst-case 0xFF raw spill staging budget.
        const max_piece_elems: u32 = (chunk_elems + n_pieces_u4 - 1) / n_pieces_u4;
        const shards_u4 = computeShardTable(chunk_elems, world, CODED_U4_TILE_ELEMS, weights);
        const est_sh_max: u32 = (shards_u4.sh_max + n_pieces_u4 - 1) / n_pieces_u4 + CODED_U4_TILE_ELEMS;
        _ = max_piece_elems;
        if (codedU4FitsSlot(est_sh_max, slot_bytes)) {
            return .{
                .kernel = .coded_u4,
                .n_pieces = n_pieces_u4,
                .shards = shards_u4,
                .flags = flags,
            };
        }
    }

    // 3. Asymmetric-shard or piecewise-pipelined exact two-shot (`pipe_exact`):
    //    - always used for BF16 (legacy kernel only supports FP16/FP32)
    //    - used whenever shards are asymmetric or piecewise > 1 or forced `.on` on `world > 2`
    const unit: u32 = if (dtype == .f32) 4 else 8;
    const n_pieces = autoPieces(payload_bytes, world, piecewise_mode, host_mailbox);
    const need_pipe = (dtype == .bf16) or
        has_asymmetric_shards or
        n_pieces > 1 or
        (piecewise_mode == .on and world > 2);
    if (need_pipe) {
        return .{
            .kernel = .pipe_exact,
            .n_pieces = n_pieces,
            .shards = computeShardTable(chunk_elems, world, unit, weights),
            .flags = flags,
        };
    }

    // 4. Legacy ti8 (when FP16 async + enabled + W>2 + >=32K) or baseline f16/f32 kernel.
    if (dtype == .f16 and coded_mode != .off and !sync_host and use_ti8 and world > 2 and chunk_elems >= 32768) {
        return .{
            .kernel = .legacy_ti8,
            .n_pieces = 1,
            .shards = computeShardTable(chunk_elems, world, unit, weights),
            .flags = flags,
        };
    }

    return .{
        .kernel = .legacy_one_or_two_shot,
        .n_pieces = 1,
        .shards = computeShardTable(chunk_elems, world, unit, weights),
        .flags = flags,
    };
}

// ---------------------------------------------------------------------------
// Init-time all-reduce autotune selection (pure; measurement lives in `p2p_tp.zig`)
// ---------------------------------------------------------------------------

/// Median wall time of one synchronous all-reduce for a prefill-sized and a decode-sized payload.
pub const AutotuneSample = struct {
    prefill_ns: u64,
    decode_ns: u64,
};

/// A candidate must beat the default (index 0) prefill time by at least this margin to be chosen,
/// so measurement noise can never flip a working default.
pub const AUTOTUNE_MIN_GAIN_PCT: u64 = 10;
/// A candidate's decode-sized all-reduce may be at most this much slower than the fastest candidate
/// (plus `AUTOTUNE_DECODE_SLACK_ABS_NS`) so a prefill win cannot silently regress decode latency.
pub const AUTOTUNE_DECODE_SLACK_PCT: u64 = 15;
pub const AUTOTUNE_DECODE_SLACK_ABS_NS: u64 = 5_000;

/// Returns the index of the chosen candidate. `samples[0]` is the incumbent default.
pub fn pickAutotuneCandidate(samples: []const AutotuneSample) usize {
    if (samples.len <= 1) return 0;
    var best_decode: u64 = std.math.maxInt(u64);
    for (samples) |sm| best_decode = @min(best_decode, sm.decode_ns);
    const decode_limit: u64 = best_decode + best_decode * AUTOTUNE_DECODE_SLACK_PCT / 100 + AUTOTUNE_DECODE_SLACK_ABS_NS;

    var best: usize = 0;
    for (samples[1..], 1..) |sm, i| {
        if (sm.decode_ns > decode_limit) continue;
        if (sm.prefill_ns < samples[best].prefill_ns) best = i;
    }
    if (best == 0) return 0;
    // Hysteresis vs the incumbent: require a clear win.
    if (samples[best].prefill_ns * 100 > samples[0].prefill_ns * (100 - AUTOTUNE_MIN_GAIN_PCT)) return 0;
    return best;
}

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "PCIe speed, width, NUMA, and sysfs bottleneck traversal" {
    try std.testing.expectApproxEqAbs(@as(f64, 16.0), parseLinkSpeedGts("16.0 GT/s PCIe\n"), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), parseLinkSpeedGts(" 8.0 GT/s "), 1e-9);
    try std.testing.expectEqual(@as(f64, 0.0), parseLinkSpeedGts("Unknown"));
    try std.testing.expectEqual(@as(u32, 16), parseLinkWidth("16\n"));
    try std.testing.expectEqual(@as(i32, 1), parseNumaNode("1\n"));
    try std.testing.expectEqual(@as(i32, -1), parseNumaNode("-1\n"));

    // Gen4 x16 ~ 31.508 GB/s; Gen3 x4 ~ 3.938 GB/s
    try std.testing.expectApproxEqAbs(@as(f64, 31.5076923), linkBandwidthGbs(16.0, 16), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 3.9384615), linkBandwidthGbs(8.0, 4), 1e-4);

    // Synthetic sysfs tree: root/bus/switch_up(Gen3 x4) -> dev(Gen4 x16) and drm symlink
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &tmp_buf);
    const root = tmp_buf[0..tmp_len];

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const up_dir = try std.fmt.bufPrint(&path_buf, "{s}/devices/pci0000/0000:01:00.0/0000:03:00.0", .{root});
    try std.Io.Dir.cwd().createDirPath(io, up_dir);
    var p2: [std.fs.max_path_bytes]u8 = undefined;
    const drm_dir = try std.fmt.bufPrint(&p2, "{s}/class/drm/renderD128", .{root});
    try std.Io.Dir.cwd().createDirPath(io, drm_dir);

    // Upstream switch runs at Gen3 x4; leaf GPU reports Gen4 x16 -> bottleneck must be Gen3 x4
    var fbuf: [std.fs.max_path_bytes]u8 = undefined;
    const up_root = try std.fmt.bufPrint(&fbuf, "{s}/devices/pci0000/0000:01:00.0", .{root});
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = try std.fmt.bufPrint(&fbuf, "{s}/devices/pci0000/0000:01:00.0/current_link_speed", .{root}),
        .data = "8.0 GT/s PCIe\n",
    });
    _ = up_root;
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = try std.fmt.bufPrint(&fbuf, "{s}/devices/pci0000/0000:01:00.0/current_link_width", .{root}),
        .data = "4\n",
    });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = try std.fmt.bufPrint(&fbuf, "{s}/devices/pci0000/0000:01:00.0/0000:03:00.0/current_link_speed", .{root}),
        .data = "16.0 GT/s PCIe\n",
    });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = try std.fmt.bufPrint(&fbuf, "{s}/devices/pci0000/0000:01:00.0/0000:03:00.0/current_link_width", .{root}),
        .data = "16\n",
    });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = try std.fmt.bufPrint(&fbuf, "{s}/devices/pci0000/0000:01:00.0/0000:03:00.0/numa_node", .{root}),
        .data = "1\n",
    });

    var lnk_buf: [std.fs.max_path_bytes]u8 = undefined;
    const lnk_path = try std.fmt.bufPrint(&lnk_buf, "{s}/class/drm/renderD128/device", .{root});
    var drm_open = try std.Io.Dir.cwd().openDir(io, drm_dir, .{});
    defer drm_open.close(io);
    try drm_open.symLink(io, up_dir, "device", .{ .is_directory = true });
    _ = lnk_path;

    const probed = probeLinkBottleneckAtRoot(std.testing.allocator, io, root, 128);
    try std.testing.expectEqual(@as(i32, 1), probed.numa_node);
    try std.testing.expectEqual(@as(u32, 4), probed.link_width);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), probed.link_speed_gts, 1e-9);
    try std.testing.expectApproxEqAbs(linkBandwidthGbs(8.0, 4), probed.bw_gbs, 1e-6);
    // Synthetic path has 2 BDF segments (0000:01:00.0 -> 0000:03:00.0): root port set, switch 0.
    try std.testing.expectEqual(hashPcieTopoId("0000:01:00.0"), probed.pcie_root_port_id);
    try std.testing.expectEqual(@as(u64, 0), probed.pcie_switch_id);
}

test "extractPcieTopologyIds and samePcieSwitch classify root ports and PLX switches dynamically" {
    try std.testing.expect(isPciBdf("0000:17:02.0"));
    try std.testing.expect(isPciBdf("0000:cb:00.0"));
    try std.testing.expect(!isPciBdf("pci0000:17"));
    try std.testing.expect(!isPciBdf("0000:17:02"));
    try std.testing.expect(!isPciBdf("0000:zz:00.0"));

    // gputest-xl: 4 distinct root ports with per-card internal bridges.
    const xl_paths = [_][]const u8{
        "/sys/devices/pci0000:17/0000:17:02.0/0000:18:00.0/0000:19:00.0/0000:1a:00.0",
        "/sys/devices/pci0000:50/0000:50:02.0/0000:51:00.0/0000:52:00.0/0000:53:00.0",
        "/sys/devices/pci0000:89/0000:89:02.0/0000:8a:00.0/0000:8b:00.0/0000:8c:00.0",
        "/sys/devices/pci0000:c2/0000:c2:02.0/0000:c3:00.0/0000:c4:00.0/0000:c5:00.0",
    };
    var xl_sw: [4]u64 = undefined;
    var xl_rp: [4]u64 = undefined;
    for (xl_paths, 0..) |p, i| {
        const ids = extractPcieTopologyIds(p);
        try std.testing.expect(ids.root_port_id != 0 and ids.switch_id != 0);
        xl_sw[i] = ids.switch_id;
        xl_rp[i] = ids.root_port_id;
    }
    try std.testing.expect(!samePcieSwitch(&xl_sw, &xl_rp));
    try std.testing.expect(xl_sw[0] != xl_sw[1] and xl_sw[1] != xl_sw[2] and xl_sw[2] != xl_sw[3]);

    // Dual-PLX 8-GPU rig: 4 GPUs share upstream bridge 0000:cb:00.0, 4 share 0000:07:00.0.
    const plx_a0 = extractPcieTopologyIds("/sys/devices/pci0000:c0/0000:c0:01.1/0000:cb:00.0/0000:cc:00.0/0000:ce:00.0");
    const plx_a1 = extractPcieTopologyIds("/sys/devices/pci0000:c0/0000:c0:01.1/0000:cb:00.0/0000:cc:01.0/0000:d3:00.0");
    const plx_b0 = extractPcieTopologyIds("/sys/devices/pci0000:00/0000:00:01.1/0000:07:00.0/0000:08:00.0/0000:0a:00.0");
    const plx_b1 = extractPcieTopologyIds("/sys/devices/pci0000:00/0000:00:01.1/0000:07:00.0/0000:08:01.0/0000:0f:00.0");
    try std.testing.expect(samePcieSwitch(&.{ plx_a0.switch_id, plx_a1.switch_id }, &.{ plx_a0.root_port_id, plx_a1.root_port_id }));
    try std.testing.expect(samePcieSwitch(&.{ plx_b0.switch_id, plx_b1.switch_id }, &.{ plx_b0.root_port_id, plx_b1.root_port_id }));
    try std.testing.expect(!samePcieSwitch(&.{ plx_a0.switch_id, plx_b0.switch_id }, &.{ plx_a0.root_port_id, plx_b0.root_port_id }));

    // Direct root-port attach (no switch bridge) and missing sysfs path never falsely report same_switch.
    const dir0 = extractPcieTopologyIds("/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0");
    const dir1 = extractPcieTopologyIds("/sys/devices/pci0000:00/0000:00:01.1/0000:02:00.0");
    try std.testing.expectEqual(@as(u64, 0), dir0.switch_id);
    try std.testing.expect(!samePcieSwitch(&.{ dir0.switch_id, dir1.switch_id }, &.{ dir0.root_port_id, dir1.root_port_id }));
    const empty = extractPcieTopologyIds("/sys/class/drm/renderD128/device");
    try std.testing.expectEqual(@as(u64, 0), empty.root_port_id);
    try std.testing.expectEqual(@as(u64, 0), empty.switch_id);
    try std.testing.expect(!samePcieSwitch(&.{ empty.switch_id, empty.switch_id }, &.{ empty.root_port_id, empty.root_port_id }));
}

test "asymmetric shard weights and aligned shard partition cover full payload" {
    var w: [MAX_TP_WORLD]f64 = undefined;

    // Symmetric bandwidths -> even weights, asym=false
    const sym_bw = [_]f64{ 31.5, 31.5, 31.5, 31.5 };
    try std.testing.expect(!(try resolveShardWeights("auto", &sym_bw, 4, &w)));
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), w[0], 1e-9);

    // Asymmetric PEX links (2 fast Gen4 x16, 2 slow Gen3 x4) -> proportional skew
    const asym_bw = [_]f64{ 31.5, 31.5, 3.94, 3.94 };
    try std.testing.expect(try resolveShardWeights("auto", &asym_bw, 4, &w));
    try std.testing.expect(w[0] > w[2] * 6.0);
    try std.testing.expectApproxEqAbs(w[0] + w[1] + w[2] + w[3], 1.0, 1e-9);

    // Explicit override CSV & "even" override
    try std.testing.expect(try resolveShardWeights("4,4,1,1", &sym_bw, 4, &w));
    try std.testing.expectApproxEqAbs(@as(f64, 0.4), w[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), w[2], 1e-9);
    try std.testing.expectError(error.InvalidArgs, resolveShardWeights("1,2", &sym_bw, 4, &w));
    try std.testing.expectError(error.InvalidArgs, resolveShardWeights("1,0,1,1", &sym_bw, 4, &w));

    try std.testing.expect(!(try resolveShardWeights("even", &asym_bw, 4, &w)));
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), w[3], 1e-9);

    // Shard partition invariants with odd tail
    try parseShardWeightsCsv("4,4,1,1", 4, &w);
    const tbl = computeShardTable(1031, 4, 32, &w);
    try std.testing.expectEqual(@as(u32, 0), tbl.shard_off[0]);
    try std.testing.expectEqual(@as(u32, 1031), tbl.shard_off[4]);
    for (0..4) |r| {
        try std.testing.expect(tbl.shard_off[r] <= tbl.shard_off[r + 1]);
        if (r > 0) try std.testing.expectEqual(@as(u32, 0), tbl.shard_off[r] % 32);
    }
    try std.testing.expect(tbl.sh_max >= 384);
}

test "strategy selection honors host mailbox, coded u4 slot bounds, and coded=off toggles" {
    var w: [MAX_TP_WORLD]f64 = undefined;
    fillEvenWeights(4, &w);

    // BF16 auto with sufficient slot selects coded_u4
    const p_bf16 = selectAllReduceStrategy(.bf16, 16384, 4, 65536, true, true, false, .auto, .auto, true, &w);
    try std.testing.expectEqual(ArKernelKind.coded_u4, p_bf16.kernel);
    try std.testing.expectEqual(@as(u32, 1), p_bf16.flags);

    // When coded_u4 would overflow tiny slot_bytes, falls back safely to pipe_exact
    const p_tight = selectAllReduceStrategy(.bf16, 16384, 4, 4096, true, true, false, .auto, .u4, true, &w);
    try std.testing.expectEqual(ArKernelKind.pipe_exact, p_tight.kernel);

    // FP16 with asymmetric shards and coded=off selects pipe_exact
    const p_asym = selectAllReduceStrategy(.f16, 8192, 4, 65536, false, true, true, .auto, .off, false, &w);
    try std.testing.expectEqual(ArKernelKind.pipe_exact, p_asym.kernel);
    try std.testing.expectEqual(@as(u32, 0), p_asym.flags);

    // WHT6 staging bound helper remains well-defined for experimental kernel validation
    try std.testing.expect(wht6FitsSlot(8192, 65536));
    try std.testing.expect(!wht6FitsSlot(8192, 1024));

    // FP16 symmetric async >=32K on P2P BAR preserves legacy_ti8 under coded=auto,
    // while host_mailbox or coded=u4 routes to coded_u4.
    const p_ti8 = selectAllReduceStrategy(.f16, 65536, 4, 262144, false, true, false, .auto, .auto, false, &w);
    try std.testing.expectEqual(ArKernelKind.legacy_ti8, p_ti8.kernel);

    const p_mb_f16 = selectAllReduceStrategy(.f16, 65536, 4, 262144, false, true, false, .auto, .auto, true, &w);
    try std.testing.expectEqual(ArKernelKind.coded_u4, p_mb_f16.kernel);
    try std.testing.expectEqual(@as(u32, 1), p_mb_f16.flags);
}

test "autotune keeps the default unless a candidate is clearly faster" {
    const t = std.testing;
    // Default is best, candidate is only 5% faster -> keep default (hysteresis).
    try t.expectEqual(@as(usize, 0), pickAutotuneCandidate(&.{
        .{ .prefill_ns = 1_000_000, .decode_ns = 30_000 },
        .{ .prefill_ns = 950_000, .decode_ns = 30_000 },
    }));
    // Candidate 4x faster at prefill with equal decode -> picked.
    try t.expectEqual(@as(usize, 1), pickAutotuneCandidate(&.{
        .{ .prefill_ns = 45_000_000, .decode_ns = 30_000 },
        .{ .prefill_ns = 11_000_000, .decode_ns = 31_000 },
    }));
    // Single candidate / empty.
    try t.expectEqual(@as(usize, 0), pickAutotuneCandidate(&.{.{ .prefill_ns = 1, .decode_ns = 1 }}));
    try t.expectEqual(@as(usize, 0), pickAutotuneCandidate(&.{}));
}

test "autotune rejects candidates that regress decode-sized latency" {
    const t = std.testing;
    // Candidate 1 is 10x faster at prefill but 3x slower at decode -> rejected, fall to candidate 2.
    try t.expectEqual(@as(usize, 2), pickAutotuneCandidate(&.{
        .{ .prefill_ns = 40_000_000, .decode_ns = 30_000 },
        .{ .prefill_ns = 4_000_000, .decode_ns = 90_000 },
        .{ .prefill_ns = 12_000_000, .decode_ns = 32_000 },
    }));
    // All fast candidates regress decode -> keep default.
    try t.expectEqual(@as(usize, 0), pickAutotuneCandidate(&.{
        .{ .prefill_ns = 40_000_000, .decode_ns = 30_000 },
        .{ .prefill_ns = 4_000_000, .decode_ns = 90_000 },
    }));
    // Picks the fastest eligible among several.
    try t.expectEqual(@as(usize, 3), pickAutotuneCandidate(&.{
        .{ .prefill_ns = 40_000_000, .decode_ns = 30_000 },
        .{ .prefill_ns = 20_000_000, .decode_ns = 30_000 },
        .{ .prefill_ns = 15_000_000, .decode_ns = 33_000 },
        .{ .prefill_ns = 9_000_000, .decode_ns = 34_000 },
    }));
}

test "TpShardPlan covers TP=1/2/3/4/5/8 with disjoint remainder balance and alignment checks" {
    const t = std.testing;
    const worlds = [_]u32{ 1, 2, 3, 4, 5, 8 };
    for (worlds) |w| {
        const total: u32 = 1024; // 16 x 64-elem blocks
        for (0..w) |rot| {
            var cursor: u32 = 0;
            for (0..w) |r| {
                const p = try computeBalancedShard(total, w, @intCast(r), 64, @intCast(rot));
                try t.expectEqual(cursor, p.off);
                try t.expect(p.len > 0 and p.len <= p.max_len);
                try t.expectEqual(@as(u32, 0), p.off % 64);
                try t.expectEqual(@as(u32, 0), p.len % 64);
                cursor += p.len;
            }
            try t.expectEqual(total, cursor);
        }
    }

    // Specific TP=3 remainder check: 640 / 64 = 10 blocks -> rotated 4/3/3, 3/4/3, 3/3/4.
    const r0_s0 = try computeBalancedShard(640, 3, 0, 64, 0);
    const r1_s0 = try computeBalancedShard(640, 3, 1, 64, 0);
    const r2_s0 = try computeBalancedShard(640, 3, 2, 64, 0);
    try t.expectEqualSlices(u32, &.{ 256, 192, 192 }, &.{ r0_s0.len, r1_s0.len, r2_s0.len });
    const r0_s1 = try computeBalancedShard(640, 3, 0, 64, 1);
    const r1_s1 = try computeBalancedShard(640, 3, 1, 64, 1);
    const r2_s1 = try computeBalancedShard(640, 3, 2, 64, 1);
    try t.expectEqualSlices(u32, &.{ 192, 256, 192 }, &.{ r0_s1.len, r1_s1.len, r2_s1.len });

    // Strict rejections.
    try t.expectError(error.InvalidTpWorld, validateTpWorld(0));
    try t.expectError(error.InvalidTpWorld, validateTpWorld(MAX_TP_WORLD + 1));
    try t.expectError(error.InvalidTpRank, computeBalancedShard(768, 3, 3, 64, 0));
    try t.expectError(error.UnsupportedTpSharding, computeBalancedShard(641, 3, 0, 64, 0)); // unaligned
    try t.expectError(error.UnsupportedTpSharding, computeBalancedShard(128, 3, 0, 64, 0)); // 2 blocks < 3 ranks
    try t.expectError(error.UnsupportedTpSharding, computeExactShard(640, 3, 0, 64)); // uneven exact
    try t.expectEqual(@as(u32, 256), (try computeExactShard(768, 3, 1, 64)).len);
    try t.expectError(error.UnsupportedTpSharding, computeHeadShard(16, 3, 0));
    try t.expectEqual(@as(u32, 8), (try computeHeadShard(24, 3, 2)).len);

    // GQA KV head helper on TP=3.
    const kv_sh = try computeKvHeadShard(3, 3, 2);
    try t.expect(kv_sh.sharded);
    try t.expectEqual(@as(u32, 1), kv_sh.local_heads);
    try t.expectEqual(@as(u32, 2), kv_sh.group_idx);
    const kv_rep = try computeKvHeadShard(2, 3, 1);
    try t.expect(!kv_rep.sharded);
    try t.expectEqual(@as(u32, 2), kv_rep.local_heads);
}

test "§10O non-power-of-2 TP=3/5/6/7 balanced shards, ring fallback, and VRAM/BW weighting" {
    const t = std.testing;
    const non_pow2 = [_]u32{ 3, 5, 6, 7 };

    for (non_pow2) |w| {
        try t.expect(isNonPowerOfTwoWorld(w));
        try t.expect(!isPowerOfTwoWorld(w));

        // Exhaustive balanced remainder invariants across every rotation.
        const total: u32 = 40 * 64;
        for (0..w) |rot| {
            var cursor: u32 = 0;
            var min_len: u32 = total;
            var max_len: u32 = 0;
            for (0..w) |r| {
                const sh = try computeBalancedShard(total, w, @intCast(r), 64, @intCast(rot));
                try t.expectEqual(cursor, sh.off);
                try t.expectEqual(@as(u32, 0), sh.off % 64);
                try t.expectEqual(@as(u32, 0), sh.len % 64);
                min_len = @min(min_len, sh.len);
                max_len = @max(max_len, sh.len);
                cursor += sh.len;
            }
            try t.expectEqual(total, cursor);
            try t.expect(max_len - min_len <= 64);
        }

        // Ring fallback metadata always required for non-power-of-2 worlds.
        const ring = try planRingFallback(w, null, &.{}, &.{}, &.{});
        try t.expect(ring.is_non_pow2);
        try t.expect(ring.use_ring_fallback);
        try t.expectEqual(CollectiveTopology.p2p_ring_fallback, ring.topology);
        try t.expect(!ring.require_host_mailbox);
        try t.expect(ring.isValidPermutation());
        try t.expectEqual(@as(usize, w), ring.edgesSlice().len);
        for (0..w) |r| {
            const nxt = try ring.nextRank(@intCast(r));
            const prv = try ring.prevRank(nxt);
            try t.expectEqual(@as(u32, @intCast(r)), prv);
        }
    }

    // Power-of-2 worlds on same switch stay all_to_all_bar when full-mesh P2P exists.
    const sw4 = [_]u64{ 10, 10, 10, 10 };
    const rp4 = [_]u64{ 1, 1, 1, 1 };
    const bw4 = [_]f64{ 31.5, 31.5, 31.5, 31.5 };
    const p2p_all: [16]bool = @splat(true);
    const pow2_same = try planRingFallback(4, &p2p_all, &bw4, &sw4, &rp4);
    try t.expect(!pow2_same.is_non_pow2);
    try t.expect(!pow2_same.use_ring_fallback);
    try t.expectEqual(CollectiveTopology.all_to_all_bar, pow2_same.topology);
    try t.expectEqual(@as(u32, 0), pow2_same.cross_switch_hops);
    try t.expectApproxEqAbs(@as(f64, 31.5), pow2_same.bottleneck_bw_gbs, 1e-6);

    // 6-GPU dual-PLX topology (interleaved input order): ring reorders to group switch 10 and switch 20
    // so only 2 cross-switch hops occur (leaving switch 10 -> 20 and wrapping 20 -> 10).
    const sw6 = [_]u64{ 10, 20, 10, 20, 10, 20 };
    const rp6 = [_]u64{ 1, 2, 1, 2, 1, 2 };
    const bw6 = [_]f64{ 31.5, 31.5, 15.75, 31.5, 31.5, 31.5 };
    const ring6 = try planRingFallback(6, null, &bw6, &sw6, &rp6);
    try t.expect(ring6.isValidPermutation());
    try t.expectEqual(@as(u32, 2), ring6.cross_switch_hops);
    try t.expectEqualSlices(u32, &.{ 0, 2, 4, 1, 3, 5 }, ring6.orderSlice());
    try t.expectApproxEqAbs(@as(f64, 15.75), ring6.bottleneck_bw_gbs, 1e-6);

    // Broken P2P link on ring triggers require_host_mailbox.
    var p2p3: [9]bool = @splat(true);
    p2p3[0 * 3 + 1] = false;
    const ring3_mb = try planRingFallback(3, &p2p3, &.{}, &.{}, &.{});
    try t.expect(ring3_mb.use_ring_fallback);
    try t.expect(ring3_mb.require_host_mailbox);
    try t.expect(!ring3_mb.edges[0].p2p_direct);

    // Short P2P matrix fails closed.
    const bad_mat: [4]bool = @splat(true);
    try t.expectError(error.UnsupportedTpSharding, planRingFallback(3, &bad_mat, &.{}, &.{}, &.{}));

    // VRAM/BW shard table: rank 0 has 16 GiB, ranks 1..2 have 32 GiB -> rank 0 gets ~1/5, ranks 1..2 ~2/5 each.
    const vram3 = [_]u64{ 16, 32, 32 };
    const bw3 = [_]f64{ 31.5, 31.5, 31.5 };
    const tbl = try computeVramBandwidthShardTable(3200, 3, 64, &vram3, &bw3);
    try t.expectEqual(@as(u32, 0), tbl.shard_off[0]);
    try t.expectEqual(@as(u32, 3200), tbl.shard_off[3]);
    const l0 = tbl.shard_off[1] - tbl.shard_off[0];
    const l1 = tbl.shard_off[2] - tbl.shard_off[1];
    const l2 = tbl.shard_off[3] - tbl.shard_off[2];
    try t.expect(l0 < l1 and l0 < l2);
    try t.expectEqual(@as(u32, 0), tbl.shard_off[1] % 64);
    try t.expectEqual(@as(u32, 0), tbl.shard_off[2] % 64);

    // Mixed VRAM & BW bottleneck uses min(vram_ratio, bw_ratio): rank 1 has 32 GiB but half BW -> matches rank 0, smaller than rank 2.
    const bw3_asym = [_]f64{ 31.5, 15.75, 31.5 };
    const tbl_min = try computeVramBandwidthShardTable(2560, 3, 64, &vram3, &bw3_asym);
    const m0 = tbl_min.shard_off[1] - tbl_min.shard_off[0];
    const m1 = tbl_min.shard_off[2] - tbl_min.shard_off[1];
    const m2 = tbl_min.shard_off[3] - tbl_min.shard_off[2];
    try t.expectEqual(@as(u32, 640), m0);
    try t.expectEqual(@as(u32, 640), m1);
    try t.expectEqual(@as(u32, 1280), m2);
    // Non-multiple total (3200 = 50x64) keeps equal-weight ranks within 1 alignment unit.
    const tbl_min_odd = try computeVramBandwidthShardTable(3200, 3, 64, &vram3, &bw3_asym);
    const o0 = tbl_min_odd.shard_off[1] - tbl_min_odd.shard_off[0];
    const o1 = tbl_min_odd.shard_off[2] - tbl_min_odd.shard_off[1];
    const o2 = tbl_min_odd.shard_off[3] - tbl_min_odd.shard_off[2];
    try t.expect((if (o0 >= o1) o0 - o1 else o1 - o0) <= 64);
    try t.expect(o2 > o0 and o2 > o1);

    // Symmetric VRAM & BW stays strictly uniform on TP=3.
    const vram3_sym = [_]u64{ 32, 32, 32 };
    const tbl_sym = try computeVramBandwidthShardTable(1920, 3, 64, &vram3_sym, &bw3);
    try t.expectEqual(@as(u32, 640), tbl_sym.shard_off[1] - tbl_sym.shard_off[0]);
    try t.expectEqual(@as(u32, 640), tbl_sym.shard_off[2] - tbl_sym.shard_off[1]);
    try t.expectEqual(@as(u32, 640), tbl_sym.shard_off[3] - tbl_sym.shard_off[2]);

    // Extreme 100:1 VRAM/BW ratio preserves exact measured ratio (no 5% floor inflation).
    const vram_ext = [_]u64{ 1, 100 };
    const bw_ext = [_]f64{ 1.0, 100.0 };
    const tbl_ext = try computeVramBandwidthShardTable(101 * 64, 2, 64, &vram_ext, &bw_ext);
    try t.expectEqual(@as(u32, 64), tbl_ext.shard_off[1] - tbl_ext.shard_off[0]);
    try t.expectEqual(@as(u32, 100 * 64), tbl_ext.shard_off[2] - tbl_ext.shard_off[1]);

    // When a rank's proportional share rounds below 0.5 units (1000:1 on 101 units), it gets 0 elements.
    const vram_tiny = [_]u64{ 1, 1000 };
    const tbl_tiny = try computeVramBandwidthShardTable(101 * 64, 2, 64, &vram_tiny, &.{});
    try t.expectEqual(@as(u32, 0), tbl_tiny.shard_off[1] - tbl_tiny.shard_off[0]);
    try t.expectEqual(@as(u32, 101 * 64), tbl_tiny.shard_off[2] - tbl_tiny.shard_off[1]);

    // Single-GPU & pairwise checks.
    const r1 = try planRingFallback(1, null, &.{}, &.{}, &.{});
    try t.expectEqual(CollectiveTopology.single_gpu, r1.topology);
    try t.expect(!r1.use_ring_fallback);
    try t.expectEqual(@as(usize, 0), r1.edgesSlice().len);

    const r2 = try planRingFallback(2, null, &.{}, &.{}, &.{});
    try t.expectEqual(CollectiveTopology.pairwise_bar, r2.topology);
    try t.expect(!r2.use_ring_fallback);
    try t.expectError(error.InvalidTpRank, r2.nextRank(2));
}
