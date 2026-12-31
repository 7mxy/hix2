//! Host-RAM paged KV mirror + GPU VRAM hot-ring cache ("dsa_kvstream") for
//! Mistral-5-Nano (`Mistral5ForCausalLM`) DSA/MTP attention layers.
//!
//! `idx_k` (`136 B/tok` in int8_per32, `256 B/tok` in fp16) stays in VRAM so
//! `dsa_idx_scores` runs at full HBM/Infinity-Cache bandwidth, while the much
//! larger `K + V` payload lives in pinned GPU-cached host RAM backed by a
//! per-layer VRAM hot-ring resolved deterministically inside captured AQL graphs.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const sparse_kv_ring = @import("../../mem/sparse_kv_ring.zig");
const types = @import("types.zig");

pub const CTL_LEN: usize = sparse_kv_ring.CTL_LEN;
pub const Stats = sparse_kv_ring.Stats;
pub const readLinuxMemAvailableBytes = sparse_kv_ring.readLinuxMemAvailableBytes;

pub const LayerOffsets = sparse_kv_ring.OwnerLayout;

pub const Config = struct {
    dev_idx: u32 = 0,
    num_layers: usize,
    head_dim: u32 = 256,
    kv_mode: types.KvCacheMode = .int8_per32,
    n_host_blocks: usize,
    n_ring_slots: usize,
    max_items: usize = 16,
    vram_kind: hal.MemKind = .device_cached,
};

pub const StreamPlan = struct {
    n_host_blocks: usize,
    n_ring_slots: usize,
    block_pair_bytes: usize,
    host_total_bytes: u64,
    vram_ring_bytes: u64,
    vram_maps_bytes: u64,
    vram_total_bytes: u64,
};

pub inline fn blockPairBytes(head_dim: u32, kv_mode: types.KvCacheMode) usize {
    return @intCast(types.kvPoolBlockBytesK(kv_mode, head_dim) + types.kvPoolBlockBytesV(kv_mode, head_dim));
}

pub fn computeMinSafeRingSlots(
    max_active_seqs: usize,
    dsa_topk: u32,
    n_host_blocks: usize,
) usize {
    // At most max_active_seqs * topk distinct blocks can be requested in one decode step
    // when topk indices scatter across blocks; floor to 256 blocks (4096 tokens) for prefill/small tests.
    const want = @max(@as(usize, 256), max_active_seqs * @as(usize, dsa_topk));
    return @min(n_host_blocks, want);
}

pub fn computeEffectiveRingSlots(
    kv_resident_tokens: u32,
    n_host_blocks: usize,
    min_safe_slots: usize,
    enforce_min_safe: bool,
) usize {
    const req = if (kv_resident_tokens > 0)
        std.math.divCeil(usize, kv_resident_tokens, types.KV_BLOCK_SIZE) catch unreachable
    else
        min_safe_slots;
    const floored = if (enforce_min_safe) @max(req, min_safe_slots) else @max(req, @as(usize, 1));
    return @min(n_host_blocks, floored);
}

pub fn estimateMapsBytes(num_layers: usize, n_host_blocks: usize, n_ring_slots: usize) usize {
    const res_stride = std.mem.alignForward(usize, n_host_blocks * @sizeOf(i32), 256);
    const sb_stride = std.mem.alignForward(usize, n_ring_slots * @sizeOf(i32), 256);
    const ss_stride = std.mem.alignForward(usize, n_ring_slots * 2 * @sizeOf(i32), 256);
    const ctl_stride = std.mem.alignForward(usize, CTL_LEN * @sizeOf(i32), 256);
    // Size miss_block to pow2Ceil(n_ring_slots) so bitonic sort in hix2_kv_ring.h
    // stays strictly in-bounds for non-power-of-two ring capacities.
    const mb_stride = std.mem.alignForward(usize, sparse_kv_ring.pow2Ceil(n_ring_slots) * @sizeOf(i32), 256);
    const ms_stride = sb_stride;
    const per_layer = res_stride + sb_stride + ss_stride + ctl_stride + mb_stride + ms_stride;
    return std.mem.alignForward(usize, num_layers * per_layer, sparse_kv_ring.GPU_PAGE_BYTES);
}

pub fn planFromParams(
    head_dim: u32,
    num_layers: usize,
    kv_mode: types.KvCacheMode,
    n_host_blocks: usize,
    n_ring_slots: usize,
) StreamPlan {
    const blk_b = blockPairBytes(head_dim, kv_mode);
    const host_layer = std.mem.alignForward(usize, n_host_blocks * blk_b, 256);
    const ring_layer = std.mem.alignForward(usize, n_ring_slots * blk_b, 256);
    const host_total = std.mem.alignForward(u64, @as(u64, num_layers) * host_layer, 4096);
    const vram_ring = std.mem.alignForward(u64, @as(u64, num_layers) * ring_layer, 4096);
    const vram_maps: u64 = estimateMapsBytes(num_layers, n_host_blocks, n_ring_slots);
    return .{
        .n_host_blocks = n_host_blocks,
        .n_ring_slots = n_ring_slots,
        .block_pair_bytes = blk_b,
        .host_total_bytes = host_total,
        .vram_ring_bytes = vram_ring,
        .vram_maps_bytes = vram_maps,
        .vram_total_bytes = vram_ring + vram_maps,
    };
}

pub const DsaKvStream = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: Config,
    block_pair_bytes: usize,
    host_layer_stride: usize,
    ring_layer_stride: usize,
    vram_pool_bytes: u64,
    host_total_bytes: u64,
    res_stride_bytes: usize,
    sb_stride_bytes: usize,
    maps_total_bytes: usize,
    resolve_items_bytes: usize,

    vram_buf: hal.GpuBuf,
    host_mirror_buf: hal.GpuBuf,
    maps_vram_buf: hal.GpuBuf,
    resolve_items_buf: hal.GpuBuf,
    ctl_read_buf: hal.GpuBuf,

    layer_offs: []LayerOffsets,
    host_resolve_items: []abi.Hix2Mistral5DsaKvResolveItem,
    last_n_items: u32 = 0,

    pub fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, cfg: Config) !DsaKvStream {
        if (cfg.num_layers == 0 or cfg.n_host_blocks == 0 or cfg.n_ring_slots == 0 or cfg.max_items == 0) {
            return error.InvalidDsaKvStreamConfig;
        }
        const blk_b = blockPairBytes(cfg.head_dim, cfg.kv_mode);
        const owner_specs = try allocator.alloc(sparse_kv_ring.OwnerSpec, cfg.num_layers);
        defer allocator.free(owner_specs);
        for (owner_specs) |*os| {
            os.* = .{
                .n_host_blocks = cfg.n_host_blocks,
                .n_ring_slots = cfg.n_ring_slots,
                .block_bytes = blk_b,
            };
        }
        const built = try sparse_kv_ring.buildOwnerLayouts(allocator, owner_specs);
        const layer_offs = built.layouts;
        errdefer allocator.free(layer_offs);
        const host_layer_stride = layer_offs[0].host_stride_bytes;
        const ring_layer_stride = layer_offs[0].ring_stride_bytes;
        const host_total_bytes: usize = @intCast(built.sizes.host_total_bytes);
        const vram_pool_bytes: usize = @intCast(built.sizes.vram_ring_bytes);
        const res_stride = layer_offs[0].res_stride_bytes;
        const sb_stride = layer_offs[0].sb_stride_bytes;
        const maps_total_bytes: usize = @intCast(built.sizes.vram_maps_bytes);
        const resolve_items_bytes = std.mem.alignForward(usize, cfg.max_items * @sizeOf(abi.Hix2Mistral5DsaKvResolveItem), 256);

        const host_resolve_items = try allocator.alloc(abi.Hix2Mistral5DsaKvResolveItem, cfg.max_items);
        errdefer allocator.free(host_resolve_items);
        @memset(host_resolve_items, std.mem.zeroes(abi.Hix2Mistral5DsaKvResolveItem));

        const vram_buf = try device.allocMem(cfg.dev_idx, vram_pool_bytes, cfg.vram_kind);
        errdefer device.freeMem(vram_buf);
        const host_mirror_buf = try device.allocMem(cfg.dev_idx, host_total_bytes, .host_gpu_cached);
        errdefer device.freeMem(host_mirror_buf);
        const maps_vram_buf = try device.allocMem(cfg.dev_idx, maps_total_bytes, cfg.vram_kind);
        errdefer device.freeMem(maps_vram_buf);
        const resolve_items_buf = try device.allocMem(cfg.dev_idx, resolve_items_bytes, .host_pinned);
        errdefer device.freeMem(resolve_items_buf);
        const ctl_read_buf = try device.allocMem(cfg.dev_idx, std.mem.alignForward(usize, CTL_LEN * @sizeOf(i32), 256), .host_pinned);
        errdefer device.freeMem(ctl_read_buf);

        var stream = DsaKvStream{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .block_pair_bytes = blk_b,
            .host_layer_stride = host_layer_stride,
            .ring_layer_stride = ring_layer_stride,
            .vram_pool_bytes = vram_pool_bytes,
            .host_total_bytes = host_total_bytes,
            .res_stride_bytes = res_stride,
            .sb_stride_bytes = sb_stride,
            .maps_total_bytes = maps_total_bytes,
            .resolve_items_bytes = resolve_items_bytes,
            .vram_buf = vram_buf,
            .host_mirror_buf = host_mirror_buf,
            .maps_vram_buf = maps_vram_buf,
            .resolve_items_buf = resolve_items_buf,
            .ctl_read_buf = ctl_read_buf,
            .layer_offs = layer_offs,
            .host_resolve_items = host_resolve_items,
        };
        try stream.resetAllLayers();
        return stream;
    }

    pub fn deinit(self: *DsaKvStream) void {
        self.device.freeMem(self.ctl_read_buf);
        self.device.freeMem(self.resolve_items_buf);
        self.device.freeMem(self.maps_vram_buf);
        self.device.freeMem(self.host_mirror_buf);
        self.device.freeMem(self.vram_buf);
        self.allocator.free(self.host_resolve_items);
        self.allocator.free(self.layer_offs);
    }

    pub fn resetAllLayers(self: *DsaKvStream) !void {
        const init_maps = try self.allocator.alloc(u8, self.maps_total_bytes);
        defer self.allocator.free(init_maps);
        @memset(init_maps, 0);
        for (0..self.cfg.num_layers) |l| {
            const lo = self.layer_offs[l];
            sparse_kv_ring.SparseKvRing.initOwnerMapsBytes(lo, init_maps[lo.res_off..][0..sparse_kv_ring.SparseKvRing.ownerMapsTotalBytes(lo)]);
        }
        try self.device.copyH2D(self.maps_vram_buf, 0, init_maps);
    }

    pub fn writeResolveItems(self: *DsaKvStream, items: []const abi.Hix2Mistral5DsaKvResolveItem) !void {
        if (items.len > self.cfg.max_items) return error.TooManyResolveItems;
        if (items.len == 0) {
            self.last_n_items = 0;
            return;
        }
        @memcpy(self.host_resolve_items[0..items.len], items);
        try self.device.copyH2D(
            self.resolve_items_buf,
            0,
            std.mem.sliceAsBytes(self.host_resolve_items[0..items.len]),
        );
        self.last_n_items = @intCast(items.len);
    }

    pub fn snapshotStats(self: *DsaKvStream) !Stats {
        var st = Stats{};
        var buf: [CTL_LEN]i32 = @splat(0);
        for (0..self.cfg.num_layers) |l| {
            try self.device.copyD2H(std.mem.sliceAsBytes(&buf), self.maps_vram_buf, self.layer_offs[l].ctl_off);
            sparse_kv_ring.SparseKvRing.accumulateCtlStats(&st, &buf);
        }
        return st;
    }

    pub fn hostMirrorBytes(self: *const DsaKvStream) u64 {
        return self.host_total_bytes;
    }

    pub fn vramTotalBytes(self: *const DsaKvStream) u64 {
        return self.vram_pool_bytes + self.maps_vram_buf.size;
    }

    pub fn kvBlockHalfBytes(self: *const DsaKvStream) u32 {
        return @intCast(self.block_pair_bytes / 2);
    }

    pub fn hostLayerVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.host_mirror_buf.va + @as(u64, layer_idx) * @as(u64, self.host_layer_stride);
    }

    pub fn ringLayerVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.vram_buf.va + @as(u64, layer_idx) * @as(u64, self.ring_layer_stride);
    }

    pub fn resVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.maps_vram_buf.va + @as(u64, self.layer_offs[layer_idx].res_off);
    }

    pub fn slotBlockVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.maps_vram_buf.va + @as(u64, self.layer_offs[layer_idx].slot_block_off);
    }

    pub fn slotStateVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.maps_vram_buf.va + @as(u64, self.layer_offs[layer_idx].slot_state_off);
    }

    pub fn ctlVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.maps_vram_buf.va + @as(u64, self.layer_offs[layer_idx].ctl_off);
    }

    pub fn missBlockVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.maps_vram_buf.va + @as(u64, self.layer_offs[layer_idx].miss_block_off);
    }

    pub fn missSlotVa(self: *const DsaKvStream, layer_idx: usize) u64 {
        return self.maps_vram_buf.va + @as(u64, self.layer_offs[layer_idx].miss_slot_off);
    }

    pub fn resolveItemsVa(self: *const DsaKvStream) u64 {
        return self.resolve_items_buf.va;
    }
};

test "dsa_kvstream sizing math" {
    const p_i8 = planFromParams(256, 9, .int8_per32, 16384, 4096);
    try std.testing.expectEqual(@as(usize, 8704), p_i8.block_pair_bytes);
    try std.testing.expect(p_i8.host_total_bytes > p_i8.vram_total_bytes);
    try std.testing.expectEqual(@as(usize, 256), computeMinSafeRingSlots(1, 2048, 256));
    try std.testing.expectEqual(@as(usize, 8192), computeMinSafeRingSlots(4, 2048, 16384));
    try std.testing.expectEqual(@as(usize, 2), computeEffectiveRingSlots(32, 8, 256, false));
    try std.testing.expectEqual(@as(usize, 4096), computeEffectiveRingSlots(65536, 16384, 256, true));
}
