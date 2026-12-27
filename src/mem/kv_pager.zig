const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const ArenaMod = @import("arena.zig");

pub const BLOCK_SIZE: usize = abi.HIX2_KV_BLOCK_SIZE;
pub const SPLIT_KV: usize = abi.HIX2_SPLIT_KV;
pub const TAP_NONE: u32 = abi.HIX2_TAP_NONE;

pub const KvCacheMode = enum(u32) {
    fp16 = abi.HIX2_KV_MODE_FP16,
    int8_per32 = abi.HIX2_KV_MODE_INT8_PER32,
};

pub const KvLayerSpec = struct {
    window: u32 = 0,
};

pub fn headRecordBytes(mode: KvCacheMode, head_dim: usize) usize {
    return switch (mode) {
        .fp16 => head_dim * 2,
        .int8_per32 => head_dim + 4 * (head_dim / 32),
    };
}

pub fn bytesPerBlock(mode: KvCacheMode, num_kv_heads: usize, head_dim: usize, block_size: usize) usize {
    return block_size * num_kv_heads * 2 * headRecordBytes(mode, head_dim);
}

/// Architecture-agnostic paged KV cache allocator (FP16 and INT8 per-32 KV blocks,
/// sliding-window ring mapping when `layer_specs[l].window > 0`, refcounted prefix sharing,
/// and per-sequence dirty span uploads).
pub const KvPager = struct {
    allocator: std.mem.Allocator,
    mode: KvCacheMode,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    block_bytes: usize,
    max_seq_len: usize,
    max_full_blocks_per_seq: usize,
    blocks_per_layer: usize,
    num_seqs: usize,

    layer_specs: []KvLayerSpec,
    max_logical_per_layer: []usize,
    kv_pool_slices: []ArenaMod.VramSlice,
    block_table_slices: []ArenaMod.VramSlice,

    free_stacks: [][]u32,
    free_counts: []usize,
    host_tables: [][]u32,
    ref_counts: [][]u32,
    dirty_min: [][]u32,
    dirty_max: [][]u32,
    /// Exclusive upper bound of possibly-mapped logical blocks per (layer, seq).
    /// Invariant: host_tables[l][s * max_l + lb] == TAP_NONE for all lb >= high_water[l][s].
    high_water: [][]u32,
    sync_bytes_uploaded: u64 = 0,
    sync_calls: u64 = 0,

    pub fn requiredMetadataArenaBytes(
        layer_specs: []const KvLayerSpec,
        num_seqs: usize,
        max_seq_len: usize,
    ) usize {
        const max_full = (max_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        var total: usize = 0;
        for (layer_specs) |spec| {
            const max_l = if (spec.window > 0) (spec.window + BLOCK_SIZE - 1) / BLOCK_SIZE else max_full;
            total += num_seqs * max_l * @sizeOf(u32) + 128;
        }
        return total;
    }

    /// Independent physical pool caps for global vs. sliding-window attention layers.
    pub const KvPoolSizes = struct {
        global_blocks: usize,
        swa_blocks: usize,
    };

    pub fn requiredArenaBytes(
        mode: KvCacheMode,
        layer_specs: []const KvLayerSpec,
        num_seqs: usize,
        blocks_per_layer: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) usize {
        return requiredArenaBytesWithPoolSizes(
            mode,
            layer_specs,
            num_seqs,
            .{ .global_blocks = blocks_per_layer, .swa_blocks = blocks_per_layer },
            max_seq_len,
            num_kv_heads,
            head_dim,
        );
    }

    pub fn requiredArenaBytesWithPoolSizes(
        mode: KvCacheMode,
        layer_specs: []const KvLayerSpec,
        num_seqs: usize,
        pool_sizes: KvPoolSizes,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) usize {
        const blk_bytes = bytesPerBlock(mode, num_kv_heads, head_dim, BLOCK_SIZE);
        const max_full = (max_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        var total: usize = requiredMetadataArenaBytes(layer_specs, num_seqs, max_seq_len);
        for (layer_specs) |spec| {
            const max_l = if (spec.window > 0) (spec.window + BLOCK_SIZE - 1) / BLOCK_SIZE else max_full;
            const n_phys = if (spec.window > 0) @min(pool_sizes.swa_blocks, num_seqs * max_l) else pool_sizes.global_blocks;
            total += n_phys * blk_bytes + 256;
        }
        return total;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        arena: ?*ArenaMod.VramArena,
        mode: KvCacheMode,
        layer_specs: []const KvLayerSpec,
        num_seqs: usize,
        blocks_per_layer: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) !KvPager {
        return initEx(allocator, device, arena, mode, layer_specs, num_seqs, blocks_per_layer, max_seq_len, num_kv_heads, head_dim, true);
    }

    pub fn initEx(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        arena: ?*ArenaMod.VramArena,
        mode: KvCacheMode,
        layer_specs: []const KvLayerSpec,
        num_seqs: usize,
        blocks_per_layer: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        alloc_vram_pools: bool,
    ) !KvPager {
        return initWithPoolSizes(
            allocator,
            device,
            arena,
            mode,
            layer_specs,
            num_seqs,
            .{ .global_blocks = blocks_per_layer, .swa_blocks = blocks_per_layer },
            max_seq_len,
            num_kv_heads,
            head_dim,
            alloc_vram_pools,
        );
    }

    /// Initializes `KvPager` with independent physical block pools for global and
    /// sliding-window layers so compact Tier-0 global budgets are never inflated by
    /// SWA ring requirements.
    pub fn initWithPoolSizes(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        arena: ?*ArenaMod.VramArena,
        mode: KvCacheMode,
        layer_specs: []const KvLayerSpec,
        num_seqs: usize,
        pool_sizes: KvPoolSizes,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        alloc_vram_pools: bool,
    ) !KvPager {
        const n_layers = layer_specs.len;
        std.debug.assert(n_layers > 0);
        const blk_bytes = bytesPerBlock(mode, num_kv_heads, head_dim, BLOCK_SIZE);
        const max_full = (max_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

        var self = KvPager{
            .allocator = allocator,
            .mode = mode,
            .num_layers = n_layers,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .block_size = BLOCK_SIZE,
            .block_bytes = blk_bytes,
            .max_seq_len = max_seq_len,
            .max_full_blocks_per_seq = max_full,
            .blocks_per_layer = pool_sizes.global_blocks,
            .num_seqs = num_seqs,
            .layer_specs = try allocator.dupe(KvLayerSpec, layer_specs),
            .max_logical_per_layer = try allocator.alloc(usize, n_layers),
            .kv_pool_slices = try allocator.alloc(ArenaMod.VramSlice, n_layers),
            .block_table_slices = try allocator.alloc(ArenaMod.VramSlice, n_layers),
            .free_stacks = try allocator.alloc([]u32, n_layers),
            .free_counts = try allocator.alloc(usize, n_layers),
            .host_tables = try allocator.alloc([]u32, n_layers),
            .ref_counts = try allocator.alloc([]u32, n_layers),
            .dirty_min = try allocator.alloc([]u32, n_layers),
            .dirty_max = try allocator.alloc([]u32, n_layers),
            .high_water = try allocator.alloc([]u32, n_layers),
        };
        errdefer allocator.free(self.layer_specs);
        errdefer allocator.free(self.max_logical_per_layer);
        errdefer allocator.free(self.kv_pool_slices);
        errdefer allocator.free(self.block_table_slices);
        errdefer allocator.free(self.free_stacks);
        errdefer allocator.free(self.free_counts);
        errdefer allocator.free(self.host_tables);
        errdefer allocator.free(self.ref_counts);
        errdefer allocator.free(self.dirty_min);
        errdefer allocator.free(self.dirty_max);
        errdefer allocator.free(self.high_water);

        var inited_layers: usize = 0;
        errdefer {
            for (0..inited_layers) |l| {
                allocator.free(self.free_stacks[l]);
                allocator.free(self.host_tables[l]);
                allocator.free(self.ref_counts[l]);
                allocator.free(self.dirty_min[l]);
                allocator.free(self.dirty_max[l]);
                allocator.free(self.high_water[l]);
            }
        }

        for (0..n_layers) |l| {
            const win = layer_specs[l].window;
            const max_l = if (win > 0) (win + BLOCK_SIZE - 1) / BLOCK_SIZE else max_full;
            const n_phys = if (win > 0) @min(pool_sizes.swa_blocks, num_seqs * max_l) else pool_sizes.global_blocks;
            self.max_logical_per_layer[l] = max_l;
            self.free_counts[l] = n_phys;
            self.free_stacks[l] = try allocator.alloc(u32, n_phys);
            errdefer allocator.free(self.free_stacks[l]);
            for (0..n_phys) |b| {
                // Pop from tail so physical block 0 is allocated first.
                self.free_stacks[l][b] = @intCast(n_phys - 1 - b);
            }
            self.host_tables[l] = try allocator.alloc(u32, num_seqs * max_l);
            errdefer allocator.free(self.host_tables[l]);
            @memset(self.host_tables[l], TAP_NONE);
            self.ref_counts[l] = try allocator.alloc(u32, n_phys);
            errdefer allocator.free(self.ref_counts[l]);
            @memset(self.ref_counts[l], 0);
            self.dirty_min[l] = try allocator.alloc(u32, num_seqs);
            errdefer allocator.free(self.dirty_min[l]);
            @memset(self.dirty_min[l], @intCast(max_l));
            self.dirty_max[l] = try allocator.alloc(u32, num_seqs);
            errdefer allocator.free(self.dirty_max[l]);
            @memset(self.dirty_max[l], 0);
            self.high_water[l] = try allocator.alloc(u32, num_seqs);
            errdefer allocator.free(self.high_water[l]);
            @memset(self.high_water[l], 0);

            if (arena) |ar| {
                self.kv_pool_slices[l] = if (alloc_vram_pools)
                    try ar.alloc(n_phys * blk_bytes, 128)
                else
                    ArenaMod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
                self.block_table_slices[l] = try ar.alloc(num_seqs * max_l * @sizeOf(u32), 64);
                if (device) |dev| {
                    try ar.copyIn(dev, self.block_table_slices[l], std.mem.sliceAsBytes(self.host_tables[l]));
                }
            } else {
                const dummy = ArenaMod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
                self.kv_pool_slices[l] = dummy;
                self.block_table_slices[l] = dummy;
            }
            inited_layers = l + 1;
        }
        return self;
    }

    pub fn deinit(self: *KvPager) void {
        for (0..self.num_layers) |l| {
            self.allocator.free(self.free_stacks[l]);
            self.allocator.free(self.host_tables[l]);
            self.allocator.free(self.ref_counts[l]);
            self.allocator.free(self.dirty_min[l]);
            self.allocator.free(self.dirty_max[l]);
            self.allocator.free(self.high_water[l]);
        }
        self.allocator.free(self.layer_specs);
        self.allocator.free(self.max_logical_per_layer);
        self.allocator.free(self.kv_pool_slices);
        self.allocator.free(self.block_table_slices);
        self.allocator.free(self.free_stacks);
        self.allocator.free(self.free_counts);
        self.allocator.free(self.host_tables);
        self.allocator.free(self.ref_counts);
        self.allocator.free(self.dirty_min);
        self.allocator.free(self.dirty_max);
        self.allocator.free(self.high_water);
    }

    pub fn maxLogicalBlocksForLayer(self: *const KvPager, layer_idx: usize) usize {
        return self.max_logical_per_layer[layer_idx];
    }

    pub fn logicalBlockIndex(self: *const KvPager, layer_idx: usize, seq_pos: usize) usize {
        const win = self.layer_specs[layer_idx].window;
        const eff_pos = if (win > 0) (seq_pos % @as(usize, win)) else seq_pos;
        return eff_pos / BLOCK_SIZE;
    }

    pub fn blockTableVaForSeq(self: *const KvPager, layer_idx: usize, seq_idx: usize) u64 {
        const max_l = self.maxLogicalBlocksForLayer(layer_idx);
        return self.block_table_slices[layer_idx].va + @as(u64, seq_idx * max_l * @sizeOf(u32));
    }

    pub fn freeBlocksRemaining(self: *const KvPager, layer_idx: usize) usize {
        return self.free_counts[layer_idx];
    }

    /// Decrements refcount on `phys_blk` for `layer_idx` and returns it to `free_stacks[layer_idx]`
    /// once the refcount reaches zero.
    ///
    /// **CRITICAL GPU BARRIER CONTRACT:** Callers MUST guarantee that every previously submitted
    /// GPU kernel reading `phys_blk` (e.g. `hix2_kvo1_fw_delta_update_kv_block`) has completed
    /// (via `waitSignal` / `syncQueue`, or same in-order queue `.barrier = true` before any
    /// subsequent allocation/write reuses `phys_blk`) before calling this helper.
    pub fn releasePhysicalBlock(self: *KvPager, layer_idx: usize, phys_blk: u32) void {
        std.debug.assert(layer_idx < self.num_layers);
        if (phys_blk == TAP_NONE or phys_blk >= self.ref_counts[layer_idx].len) return;
        if (self.ref_counts[layer_idx][phys_blk] > 0) {
            self.ref_counts[layer_idx][phys_blk] -= 1;
        }
        if (self.ref_counts[layer_idx][phys_blk] == 0) {
            const fc = self.free_counts[layer_idx];
            std.debug.assert(fc < self.free_stacks[layer_idx].len);
            self.free_stacks[layer_idx][fc] = phys_blk;
            self.free_counts[layer_idx] = fc + 1;
        }
    }

    /// Remaps `logical_idx` of `seq_idx` on `layer_idx` to `new_phys_blk`, returning the previous
    /// physical block without releasing it (so the caller can wait on GPU readers before calling
    /// `releasePhysicalBlock`).
    pub fn remapLogicalBlock(
        self: *KvPager,
        layer_idx: usize,
        seq_idx: usize,
        logical_idx: usize,
        new_phys_blk: u32,
    ) !u32 {
        std.debug.assert(layer_idx < self.num_layers and seq_idx < self.num_seqs);
        const max_l = self.maxLogicalBlocksForLayer(layer_idx);
        if (logical_idx >= max_l) return error.OutOfMemory;
        if (new_phys_blk != TAP_NONE and new_phys_blk >= self.ref_counts[layer_idx].len) {
            return error.InvalidArgs;
        }
        const tbl_idx = seq_idx * max_l + logical_idx;
        const old_phys = self.host_tables[layer_idx][tbl_idx];
        if (old_phys == new_phys_blk) return old_phys;
        if (new_phys_blk != TAP_NONE) {
            self.ref_counts[layer_idx][new_phys_blk] += 1;
            self.noteSlotHighWater(layer_idx, seq_idx, logical_idx);
        }
        self.host_tables[layer_idx][tbl_idx] = new_phys_blk;
        const lb32: u32 = @intCast(logical_idx);
        if (lb32 < self.dirty_min[layer_idx][seq_idx]) self.dirty_min[layer_idx][seq_idx] = lb32;
        if (lb32 + 1 > self.dirty_max[layer_idx][seq_idx]) self.dirty_max[layer_idx][seq_idx] = lb32 + 1;
        return old_phys;
    }

    /// Pops the victim physical block at `victim_lb` from a global layer's logical block table,
    /// compacts `[sink | pinned | recent_window]` left by 1 slot, marks dirty span `[victim_lb, hi)`
    /// (including the cleared trailing `TAP_NONE` slot), decrements `high_water`, and returns the
    /// victim physical block to `free_stacks[layer_idx]`.
    ///
    /// **CRITICAL GPU BARRIER CONTRACT:** NEVER call this before GPU kernels reading the victim
    /// physical block (specifically `hix2_kvo1_fw_delta_update_kv_block`) have completed execution
    /// (e.g. `syncQueue()` / `waitSignal()` after `.barrier = true`).
    pub fn evictLogicalBlockAndCompact(
        self: *KvPager,
        layer_idx: usize,
        seq_idx: usize,
        victim_lb: usize,
    ) !u32 {
        std.debug.assert(layer_idx < self.num_layers and seq_idx < self.num_seqs);
        if (self.layer_specs[layer_idx].window > 0) return error.InvalidArgs;
        const max_l = self.maxLogicalBlocksForLayer(layer_idx);
        const hi = @min(max_l, @as(usize, self.high_water[layer_idx][seq_idx]));
        if (victim_lb >= hi) return error.InvalidArgs;
        const row = self.host_tables[layer_idx][seq_idx * max_l ..][0..max_l];
        const victim_phys = row[victim_lb];
        if (victim_phys == TAP_NONE) return error.InvalidArgs;

        if (victim_lb + 1 < hi) {
            std.mem.copyForwards(u32, row[victim_lb .. hi - 1], row[victim_lb + 1 .. hi]);
        }
        row[hi - 1] = TAP_NONE;

        const lo32: u32 = @intCast(victim_lb);
        const hi32: u32 = @intCast(hi);
        if (lo32 < self.dirty_min[layer_idx][seq_idx]) self.dirty_min[layer_idx][seq_idx] = lo32;
        if (hi32 > self.dirty_max[layer_idx][seq_idx]) self.dirty_max[layer_idx][seq_idx] = hi32;
        self.high_water[layer_idx][seq_idx] = @intCast(hi - 1);

        self.releasePhysicalBlock(layer_idx, victim_phys);
        return victim_phys;
    }

    fn noteSlotHighWater(self: *KvPager, layer_idx: usize, seq_idx: usize, lb: usize) void {
        const hi: u32 = @intCast(lb + 1);
        if (hi > self.high_water[layer_idx][seq_idx]) self.high_water[layer_idx][seq_idx] = hi;
    }

    pub fn markDirty(self: *KvPager, layer_idx: usize, seq_idx: usize, lb: usize) void {
        // External writers (radix_tree bind/promote) write host_tables directly then markDirty.
        self.noteSlotHighWater(layer_idx, seq_idx, lb);
        const lb32: u32 = @intCast(lb);
        if (lb32 < self.dirty_min[layer_idx][seq_idx]) self.dirty_min[layer_idx][seq_idx] = lb32;
        if (lb32 + 1 > self.dirty_max[layer_idx][seq_idx]) self.dirty_max[layer_idx][seq_idx] = lb32 + 1;
    }

    pub fn ensureSlot(self: *KvPager, seq_idx: usize, layer_idx: usize, seq_pos: usize) !u32 {
        std.debug.assert(seq_idx < self.num_seqs);
        const max_l = self.maxLogicalBlocksForLayer(layer_idx);
        const lb = self.logicalBlockIndex(layer_idx, seq_pos);
        if (lb >= max_l) return error.OutOfMemory;
        const tbl_idx = seq_idx * max_l + lb;
        if (self.host_tables[layer_idx][tbl_idx] == TAP_NONE) {
            const fc = self.free_counts[layer_idx];
            if (fc == 0) return error.OutOfMemory;
            const phys = self.free_stacks[layer_idx][fc - 1];
            self.free_counts[layer_idx] = fc - 1;
            self.host_tables[layer_idx][tbl_idx] = phys;
            self.noteSlotHighWater(layer_idx, seq_idx, lb);
            self.ref_counts[layer_idx][phys] = 1;
            self.markDirty(layer_idx, seq_idx, lb);
        }
        return self.host_tables[layer_idx][tbl_idx];
    }

    pub fn ensureRangeAllLayers(self: *KvPager, seq_idx: usize, start_pos: usize, count: usize) !void {
        if (count == 0) return;
        const end_pos = start_pos + count;
        for (0..self.num_layers) |l| {
            var pos = start_pos;
            while (pos < end_pos) {
                _ = try self.ensureSlot(seq_idx, l, pos);
                pos = (pos / BLOCK_SIZE + 1) * BLOCK_SIZE;
            }
        }
    }

    pub fn sharePrefixBlocks(self: *KvPager, src_seq: usize, dst_seq: usize, prefix_tokens: usize) !void {
        if (src_seq >= self.num_seqs or dst_seq >= self.num_seqs or src_seq == dst_seq) return error.InvalidArgs;
        const n_blks: usize = prefix_tokens / BLOCK_SIZE;
        if (n_blks == 0) return;
        for (0..self.num_layers) |l| {
            if (self.layer_specs[l].window > 0) continue;
            const max_l = self.maxLogicalBlocksForLayer(l);
            if (n_blks > max_l) return error.OutOfMemory;
            const src_row = self.host_tables[l][src_seq * max_l ..][0..max_l];
            const dst_row = self.host_tables[l][dst_seq * max_l ..][0..max_l];
            for (0..n_blks) |lb| {
                const phys = src_row[lb];
                if (phys == TAP_NONE) return error.InvalidArgs;
                self.noteSlotHighWater(l, dst_seq, lb);
                const cur = dst_row[lb];
                if (cur == phys) continue;
                if (cur != TAP_NONE) {
                    if (self.ref_counts[l][cur] > 0) self.ref_counts[l][cur] -= 1;
                    if (self.ref_counts[l][cur] == 0) {
                        const fc = self.free_counts[l];
                        self.free_stacks[l][fc] = cur;
                        self.free_counts[l] = fc + 1;
                    }
                }
                dst_row[lb] = phys;
                self.ref_counts[l][phys] += 1;
                self.markDirty(l, dst_seq, lb);
            }
        }
    }

    pub fn syncTablesToDevice(self: *KvPager, device: hal.DeviceHAL, arena: *const ArenaMod.VramArena) hal.Error!void {
        var last_flush: ?struct { va: u64, off: usize, word: [4]u8 } = null;
        for (0..self.num_layers) |l| {
            const max_l = self.maxLogicalBlocksForLayer(l);
            const base = self.block_table_slices[l];
            for (0..self.num_seqs) |s| {
                const lo: usize = self.dirty_min[l][s];
                const hi: usize = self.dirty_max[l][s];
                if (lo < hi) {
                    const byte_off = (s * max_l + lo) * @sizeOf(u32);
                    const byte_len = (hi - lo) * @sizeOf(u32);
                    const src_bytes = std.mem.sliceAsBytes(self.host_tables[l][s * max_l + lo .. s * max_l + hi]);
                    if (arena.buf.host_ptr) |hp| {
                        const arena_off = base.offset + byte_off;
                        @memcpy(hp[arena_off .. arena_off + byte_len], src_bytes);
                        last_flush = .{ .va = base.va + byte_off, .off = arena_off, .word = src_bytes[0..4].* };
                    } else {
                        try arena.copyIn(
                            device,
                            .{ .va = base.va + byte_off, .offset = base.offset + byte_off, .size = byte_len },
                            src_bytes,
                        );
                    }
                    self.sync_bytes_uploaded += byte_len;
                    self.sync_calls += 1;
                    self.dirty_min[l][s] = @intCast(max_l);
                    self.dirty_max[l][s] = 0;
                }
            }
        }
        if (last_flush) |lf| {
            try arena.copyIn(device, .{ .va = lf.va, .offset = lf.off, .size = 4 }, &lf.word);
        }
    }

    pub fn freeSequence(self: *KvPager, seq_idx: usize) void {
        std.debug.assert(seq_idx < self.num_seqs);
        for (0..self.num_layers) |l| {
            const max_l = self.maxLogicalBlocksForLayer(l);
            const hi = @min(max_l, @as(usize, self.high_water[l][seq_idx]));
            if (hi > 0) {
                const row = self.host_tables[l][seq_idx * max_l ..][0..max_l];
                for (row[0..hi], 0..) |*entry, lb| {
                    if (entry.* != TAP_NONE) {
                        const phys = entry.*;
                        if (self.ref_counts[l][phys] > 0) {
                            self.ref_counts[l][phys] -= 1;
                        }
                        if (self.ref_counts[l][phys] == 0) {
                            const fc = self.free_counts[l];
                            self.free_stacks[l][fc] = phys;
                            self.free_counts[l] = fc + 1;
                        }
                        entry.* = TAP_NONE;
                        self.markDirty(l, seq_idx, lb);
                    }
                }
            }
            self.high_water[l][seq_idx] = 0;
        }
    }

    pub fn truncateSequence(self: *KvPager, seq_idx: usize, new_len: usize) void {
        std.debug.assert(seq_idx < self.num_seqs);
        const keep_blks: usize = (new_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for (0..self.num_layers) |l| {
            if (self.layer_specs[l].window > 0) continue;
            const max_l = self.maxLogicalBlocksForLayer(l);
            const hi = @min(max_l, @as(usize, self.high_water[l][seq_idx]));
            if (keep_blks >= hi) continue;
            const row = self.host_tables[l][seq_idx * max_l ..][0..max_l];
            for (row[keep_blks..hi], keep_blks..) |*entry, lb| {
                if (entry.* != TAP_NONE) {
                    const phys = entry.*;
                    if (self.ref_counts[l][phys] > 0) {
                        self.ref_counts[l][phys] -= 1;
                    }
                    if (self.ref_counts[l][phys] == 0) {
                        const fc = self.free_counts[l];
                        self.free_stacks[l][fc] = phys;
                        self.free_counts[l] = fc + 1;
                    }
                    entry.* = TAP_NONE;
                    self.markDirty(l, seq_idx, lb);
                }
            }
            self.high_water[l][seq_idx] = @intCast(keep_blks);
        }
    }
};

test "KvPager supports Qwen4 10 full-attn layers (2 KV heads, D=256)" {
    try std.testing.expectEqual(@as(usize, 288), headRecordBytes(.int8_per32, 256));
    try std.testing.expectEqual(@as(usize, 512), headRecordBytes(.fp16, 256));
    try std.testing.expectEqual(@as(usize, 18432), bytesPerBlock(.int8_per32, 2, 256, 16));
    try std.testing.expectEqual(@as(usize, 32768), bytesPerBlock(.fp16, 2, 256, 16));

    const specs: [10]KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPager.init(std.testing.allocator, null, null, .int8_per32, &specs, 4, 64, 1024, 2, 256);
    defer pager.deinit();

    try std.testing.expectEqual(@as(usize, 10), pager.num_layers);
    try std.testing.expectEqual(@as(usize, 18432), pager.block_bytes);
    try std.testing.expectEqual(@as(usize, 64), pager.maxLogicalBlocksForLayer(0));

    try pager.ensureRangeAllLayers(0, 0, 32);
    try std.testing.expectEqual(@as(usize, 62), pager.freeBlocksRemaining(9));
    try pager.sharePrefixBlocks(0, 1, 32);
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 62), pager.freeBlocksRemaining(9));
    pager.freeSequence(1);
    try std.testing.expectEqual(@as(usize, 64), pager.freeBlocksRemaining(9));
}

test "KvPager high_water bound tracks slot ownership across bind/truncate/free" {
    const specs = [_]KvLayerSpec{ .{ .window = 0 }, .{ .window = 0 } };
    var pager = try KvPager.init(std.testing.allocator, null, null, .int8_per32, &specs, 2, 32, 512, 2, 256);
    defer pager.deinit();

    const max_l = pager.maxLogicalBlocksForLayer(0);
    try std.testing.expectEqual(@as(usize, 32), max_l);
    try std.testing.expectEqual(@as(u32, 0), pager.high_water[0][0]);

    // Out-of-order slot allocation extends high_water to the highest assigned block + 1.
    const phys0 = try pager.ensureSlot(0, 0, 0);
    const phys2 = try pager.ensureSlot(0, 0, 2 * BLOCK_SIZE);
    const phys5 = try pager.ensureSlot(0, 0, 5 * BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 6), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(usize, 29), pager.freeBlocksRemaining(0));
    _ = try pager.ensureSlot(0, 0, 1 * BLOCK_SIZE);
    _ = try pager.ensureSlot(0, 1, 0);
    _ = try pager.ensureSlot(0, 1, 1 * BLOCK_SIZE);
    _ = try pager.ensureSlot(0, 1, 2 * BLOCK_SIZE);

    // Prefix sharing binds dst blocks and raises dst high_water independently.
    try pager.sharePrefixBlocks(0, 1, 3 * BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 3), pager.high_water[0][1]);
    try std.testing.expectEqual(@as(u32, 3), pager.high_water[1][1]);
    try std.testing.expectEqual(@as(u32, 6), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(usize, 28), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(phys0, pager.host_tables[0][0]);
    try std.testing.expectEqual(phys2, pager.host_tables[0][max_l + 2]);
    try std.testing.expectEqual(@as(u32, 2), pager.ref_counts[0][phys0]);

    // Truncation frees only mapped blocks below high_water and tightens the bound.
    pager.truncateSequence(0, 2 * BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 2), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(u32, 3), pager.high_water[0][1]);
    try std.testing.expectEqual(TAP_NONE, pager.host_tables[0][2]);
    try std.testing.expectEqual(TAP_NONE, pager.host_tables[0][5]);
    try std.testing.expectEqual(@as(usize, 29), pager.freeBlocksRemaining(0));

    // Repeated truncation to a length >= high_water is a no-op.
    pager.truncateSequence(0, 10 * BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 2), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(usize, 29), pager.freeBlocksRemaining(0));

    // Re-allocation after truncation reuses freed blocks and extends the bound again.
    const phys5b = try pager.ensureSlot(0, 0, 5 * BLOCK_SIZE);
    _ = try pager.ensureSlot(0, 0, 4 * BLOCK_SIZE);
    try std.testing.expectEqual(phys5, phys5b);
    try std.testing.expectEqual(@as(u32, 6), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(usize, 27), pager.freeBlocksRemaining(0));
    pager.truncateSequence(0, 2 * BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 2), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(usize, 29), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(TAP_NONE, pager.host_tables[0][4]);
    try std.testing.expectEqual(TAP_NONE, pager.host_tables[0][5]);
    try std.testing.expectEqual(phys0, pager.host_tables[0][0]);

    // freeSequence releases only the owned blocks below high_water.
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(u32, 0), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(usize, 29), pager.freeBlocksRemaining(0));

    // External direct table writers (radix_tree) call markDirty; high_water must follow.
    const fc = pager.free_counts[0];
    const phys_ext = pager.free_stacks[0][fc - 1];
    pager.free_counts[0] = fc - 1;
    pager.host_tables[0][7] = phys_ext;
    pager.ref_counts[0][phys_ext] = 1;
    pager.markDirty(0, 0, 7);
    try std.testing.expectEqual(@as(u32, 8), pager.high_water[0][0]);
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(u32, 0), pager.high_water[0][0]);
    try std.testing.expectEqual(@as(usize, 29), pager.freeBlocksRemaining(0));

    pager.freeSequence(1);
    try std.testing.expectEqual(@as(u32, 0), pager.high_water[0][1]);
    try std.testing.expectEqual(@as(usize, 32), pager.freeBlocksRemaining(0));
    for (0..pager.num_layers) |l| {
        const ml = pager.maxLogicalBlocksForLayer(l);
        for (0..pager.num_seqs) |s| {
            try std.testing.expectEqual(@as(u32, 0), pager.high_water[l][s]);
            for (0..ml) |lb| {
                try std.testing.expectEqual(TAP_NONE, pager.host_tables[l][s * ml + lb]);
            }
        }
    }
}

test "KvPager.syncTablesToDevice uploads dirty block tables on non-ReBAR HAL" {
    const MockCopyHal = struct {
        buf_mem: [4096]u8 = @splat(0),
        h2d_calls: usize = 0,
        last_bytes: usize = 0,

        fn uninit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn noop(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return .{
                .va = @intFromPtr(&self.buf_mem),
                .size = @min(bytes, self.buf_mem.len),
                .handle = 1,
                .host_ptr = null, // non-ReBAR -> copyH2D (SDMA in KfdAql)
                .kind = kind,
                .dev_idx = dev,
            };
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
        fn ske(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn fq(_: *anyopaque, _: hal.QueueHandle) void {}
        fn sb(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn ws(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn ps(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn sca(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn scba(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn h2d(ctx: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.h2d_calls += 1;
            self.last_bytes = src.len;
            const dst: [*]u8 = @ptrFromInt(buf.va);
            @memcpy(dst[off .. off + src.len], src);
        }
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

        const vtable = hal.DeviceHAL.VTable{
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

    var mock = MockCopyHal{};
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockCopyHal.vtable };
    var arena = try ArenaMod.VramArena.init(dev, 0, 4096, .device_cached);
    defer arena.deinit(dev);

    const specs = [_]KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPager.initEx(std.testing.allocator, dev, &arena, .int8_per32, &specs, 1, 8, 64, 1, 32, false);
    defer pager.deinit();

    const h2d_before = mock.h2d_calls;
    const phys = try pager.ensureSlot(0, 0, 0);
    try pager.syncTablesToDevice(dev, &arena);
    try std.testing.expectEqual(h2d_before + 1, mock.h2d_calls);
    const bt_slice = pager.block_table_slices[0];
    const uploaded_word = std.mem.readInt(u32, mock.buf_mem[bt_slice.offset..][0..4], .little);
    try std.testing.expectEqual(phys, uploaded_word);
}

test "KvPager logicalBlockIndex handles non-power-of-two ring windows" {
    var specs = [_]KvLayerSpec{.{ .window = 2560 }};
    var pager: KvPager = undefined;
    pager.layer_specs = &specs;
    try std.testing.expectEqual(@as(usize, 0), pager.logicalBlockIndex(0, 0));
    try std.testing.expectEqual(@as(usize, 32), pager.logicalBlockIndex(0, 512));
    try std.testing.expectEqual(@as(usize, 128), pager.logicalBlockIndex(0, 2048));
    try std.testing.expectEqual(@as(usize, 159), pager.logicalBlockIndex(0, 2559));
    try std.testing.expectEqual(@as(usize, 0), pager.logicalBlockIndex(0, 2560));
    try std.testing.expectEqual(@as(usize, 32), pager.logicalBlockIndex(0, 3072));
}

test "KvPager evictLogicalBlockAndCompact, remapLogicalBlock, and releasePhysicalBlock preserve invariants" {
    const specs = [_]KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPager.init(std.testing.allocator, null, null, .int8_per32, &specs, 2, 8, 128, 2, 128);
    defer pager.deinit();

    // Map 4 logical blocks [b0, b1, b2, b3] -> phys [0, 1, 2, 3].
    const p0 = try pager.ensureSlot(0, 0, 0 * BLOCK_SIZE);
    const p1 = try pager.ensureSlot(0, 0, 1 * BLOCK_SIZE);
    const p2 = try pager.ensureSlot(0, 0, 2 * BLOCK_SIZE);
    const p3 = try pager.ensureSlot(0, 0, 3 * BLOCK_SIZE);
    try std.testing.expectEqual(@as(usize, 4), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(u32, 4), pager.high_water[0][0]);

    // Share block 0 with seq 1 so refcount(p0) == 2; releasing once keeps p0 off free stack.
    try pager.sharePrefixBlocks(0, 1, BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 2), pager.ref_counts[0][p0]);
    const old0 = try pager.evictLogicalBlockAndCompact(0, 0, 0);
    try std.testing.expectEqual(p0, old0);
    try std.testing.expectEqual(@as(u32, 1), pager.ref_counts[0][p0]);
    try std.testing.expectEqual(@as(usize, 4), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(u32, 3), pager.high_water[0][0]);
    try std.testing.expectEqual(p1, pager.host_tables[0][0]);
    try std.testing.expectEqual(p2, pager.host_tables[0][1]);
    try std.testing.expectEqual(p3, pager.host_tables[0][2]);
    try std.testing.expectEqual(TAP_NONE, pager.host_tables[0][3]);
    try std.testing.expectEqual(@as(u32, 0), pager.dirty_min[0][0]);
    try std.testing.expectEqual(@as(u32, 4), pager.dirty_max[0][0]);

    // Evicting middle block (lb=1 -> p2) compacts [p1, p3, TAP_NONE] and returns p2 to free stack.
    const old2 = try pager.evictLogicalBlockAndCompact(0, 0, 1);
    try std.testing.expectEqual(p2, old2);
    try std.testing.expectEqual(@as(usize, 5), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(u32, 2), pager.high_water[0][0]);
    try std.testing.expectEqual(p1, pager.host_tables[0][0]);
    try std.testing.expectEqual(p3, pager.host_tables[0][1]);
    try std.testing.expectEqual(TAP_NONE, pager.host_tables[0][2]);

    // remapLogicalBlock swaps p3 -> p0 (refcount bump) without freeing p3 until caller releases it.
    const prev = try pager.remapLogicalBlock(0, 0, 1, p0);
    try std.testing.expectEqual(p3, prev);
    try std.testing.expectEqual(@as(u32, 2), pager.ref_counts[0][p0]);
    try std.testing.expectEqual(@as(usize, 5), pager.freeBlocksRemaining(0));
    pager.releasePhysicalBlock(0, prev);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));

    // Out-of-bounds eviction fails cleanly.
    try std.testing.expectError(error.InvalidArgs, pager.evictLogicalBlockAndCompact(0, 0, 2));
}

test "KvPager initWithPoolSizes allocates independent global and SWA pools" {
    const a = std.testing.allocator;
    // Glimmer-like mixed layers: SWA window=2560 (160 blocks) + global compact Tier-0 (50 blocks).
    const specs = [_]KvLayerSpec{
        .{ .window = 2560 },
        .{ .window = 0 },
    };
    const pool_sizes = KvPager.KvPoolSizes{
        .global_blocks = 50,
        .swa_blocks = 160,
    };
    var pager = try KvPager.initWithPoolSizes(
        a,
        null,
        null,
        .int8_per32,
        &specs,
        1,
        pool_sizes,
        50 * BLOCK_SIZE,
        4,
        128,
        false,
    );
    defer pager.deinit();

    // SWA layer gets full 160 ring blocks; global layer gets only 50 (no 3.2x over-allocation).
    try std.testing.expectEqual(@as(usize, 160), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 50), pager.freeBlocksRemaining(1));

    const split_bytes = KvPager.requiredArenaBytesWithPoolSizes(.int8_per32, &specs, 1, pool_sizes, 50 * BLOCK_SIZE, 4, 128);
    const shared_bytes = KvPager.requiredArenaBytes(.int8_per32, &specs, 1, 160, 50 * BLOCK_SIZE, 4, 128);
    const blk_bytes = bytesPerBlock(.int8_per32, 4, 128, BLOCK_SIZE);
    try std.testing.expectEqual(shared_bytes - 110 * blk_bytes, split_bytes);
}
