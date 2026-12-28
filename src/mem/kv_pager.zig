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

    /// Read-only verification that a `RaggedBatchPlan`'s advertised page ranges fit
    /// within this pager's sequence-slot bounds, layer logical block table capacity
    /// (including sliding-window rings), and allocated block mappings.
    pub fn validateRaggedBatchPlan(self: *const KvPager, plan: *const RaggedBatchPlan, layer_idx: usize) RaggedPlanError!void {
        try plan.validate();
        if (plan.block_size != @as(u32, @intCast(BLOCK_SIZE))) return error.InvalidInvariant;
        if (layer_idx >= self.num_layers) return error.InvalidLayer;
        const max_l = self.maxLogicalBlocksForLayer(layer_idx);
        const n_active: usize = @intCast(plan.active_slots);
        for (0..n_active) |i| {
            const slot: usize = @intCast(plan.slot_indices[i]);
            if (slot >= self.num_seqs) return error.SlotOutOfRange;
            const advertised_pages: usize = @intCast(plan.kvPageRange(i).len);
            if (advertised_pages > max_l) return error.PageCapacityExceeded;
            if (advertised_pages > @as(usize, self.high_water[layer_idx][slot])) return error.UnmappedBlock;
            const row = self.host_tables[layer_idx][slot * max_l ..][0..max_l];
            for (0..advertised_pages) |lb| {
                if (row[lb] == TAP_NONE) return error.UnmappedBlock;
            }
        }
    }
};

/// Fixed upper bound on continuous-batching slots captured in a single
/// `RaggedBatchPlan` (covers `c=1..16+` with headroom for zero-eager AQL replay).
pub const MAX_RAGGED_SLOTS: usize = 32;

pub const RaggedPlanError = error{
    TooManySlots,
    DuplicateSlot,
    KvLenLessThanQuery,
    QueryCapacityExceeded,
    PageCapacityExceeded,
    SeqLenExceeded,
    Overflow,
    InvalidInvariant,
    InvalidLayer,
    SlotOutOfRange,
    UnmappedBlock,
};

/// Per-slot descriptor consumed by `buildRaggedBatchPlan`.
pub const RaggedSlotRequest = struct {
    slot_idx: u32,
    q_len: u32,
    kv_len: u32,
};

/// Contiguous slice range within a flattened ragged buffer (`[start, end)`).
pub const RaggedSpan = struct {
    start: u32,
    len: u32,

    pub inline fn end(self: RaggedSpan) u32 {
        return self.start + self.len;
    }
};

/// Zero-alloc, fixed-capacity FlashInfer-style plan-once / execute-in-graph ragged
/// attention metadata for mixed prefill+decode continuous batching (`c=1..16+`).
///
/// Layout invariants guaranteed by `buildRaggedBatchPlan` and `validate()`:
///   - `q_indptr[0] == 0`, `kv_page_indptr[0] == 0`.
///   - Active lanes `i < active_slots` have strictly positive `q_len`, `kv_len >= q_len`,
///     non-overlapping contiguous `[indptr[i], indptr[i + 1])` spans, unique `slot_idx`,
///     `kv_page_indptr[i + 1] - kv_page_indptr[i] == ceil(kv_len / block_size)`, and
///     `last_page_lens[i] == ((kv_len - 1) % block_size) + 1`.
///   - Inactive lanes `i >= active_slots` hold repeating tail offsets (`indptr[i + 1] == total`),
///     `kv_lens[i] == 0`, `q_lens[i] == 0`, `last_page_lens[i] == 0`, and `slot_indices[i] == TAP_NONE`,
///     so fixed-shape AQL graph replays reading `indptr[bid + 1] - indptr[bid]` see zero work.
pub const RaggedBatchPlan = struct {
    q_indptr: [MAX_RAGGED_SLOTS + 1]u32 = @splat(0),
    kv_page_indptr: [MAX_RAGGED_SLOTS + 1]u32 = @splat(0),
    q_lens: [MAX_RAGGED_SLOTS]u32 = @splat(0),
    kv_lens: [MAX_RAGGED_SLOTS]u32 = @splat(0),
    last_page_lens: [MAX_RAGGED_SLOTS]u32 = @splat(0),
    slot_indices: [MAX_RAGGED_SLOTS]u32 = @splat(TAP_NONE),

    active_slots: u32 = 0,
    prefill_slots: u32 = 0,
    decode_slots: u32 = 0,
    total_q_tokens: u32 = 0,
    total_kv_pages: u32 = 0,
    total_kv_tokens: u64 = 0,

    block_size: u32 = @intCast(BLOCK_SIZE),
    max_q_cap: u32 = 0,
    max_kv_pages_cap: u32 = 0,
    max_seq_len_cap: u32 = 0,

    pub inline fn isEmpty(self: *const RaggedBatchPlan) bool {
        return self.active_slots == 0;
    }

    pub inline fn isMixedPrefillDecode(self: *const RaggedBatchPlan) bool {
        return self.prefill_slots > 0 and self.decode_slots > 0;
    }

    pub inline fn qRange(self: *const RaggedBatchPlan, lane: usize) RaggedSpan {
        std.debug.assert(lane < MAX_RAGGED_SLOTS);
        const start = self.q_indptr[lane];
        const len = self.q_indptr[lane + 1] - start;
        return .{ .start = start, .len = len };
    }

    pub inline fn kvPageRange(self: *const RaggedBatchPlan, lane: usize) RaggedSpan {
        std.debug.assert(lane < MAX_RAGGED_SLOTS);
        const start = self.kv_page_indptr[lane];
        const len = self.kv_page_indptr[lane + 1] - start;
        return .{ .start = start, .len = len };
    }

    /// Deterministically checks all offset, capacity, uniqueness, and tail-padding invariants.
    pub fn validate(self: *const RaggedBatchPlan) RaggedPlanError!void {
        if (self.block_size == 0) return error.InvalidInvariant;
        if (self.active_slots > MAX_RAGGED_SLOTS) return error.InvalidInvariant;
        if (self.q_indptr[0] != 0 or self.kv_page_indptr[0] != 0) return error.InvalidInvariant;

        const n_active: usize = @intCast(self.active_slots);
        var exp_q: u32 = 0;
        var exp_pages: u32 = 0;
        var exp_kv_toks: u64 = 0;
        var exp_prefill: u32 = 0;
        var exp_decode: u32 = 0;

        for (0..n_active) |i| {
            const slot = self.slot_indices[i];
            if (slot == TAP_NONE) return error.InvalidInvariant;
            for (0..i) |prev| {
                if (self.slot_indices[prev] == slot) return error.DuplicateSlot;
            }

            const q_start = self.q_indptr[i];
            const q_end = self.q_indptr[i + 1];
            if (q_start != exp_q or q_end <= q_start) return error.InvalidInvariant;
            const q_len = q_end - q_start;
            if (self.q_lens[i] != q_len) return error.InvalidInvariant;

            const kv_len = self.kv_lens[i];
            if (kv_len < q_len) return error.KvLenLessThanQuery;
            if (self.max_seq_len_cap > 0 and kv_len > self.max_seq_len_cap) return error.SeqLenExceeded;

            const pages = std.math.divCeil(u32, kv_len, self.block_size) catch return error.Overflow;
            const p_start = self.kv_page_indptr[i];
            const p_end = self.kv_page_indptr[i + 1];
            if (p_start != exp_pages or p_end < p_start or (p_end - p_start) != pages) {
                return error.InvalidInvariant;
            }

            const exp_last = ((kv_len - 1) % self.block_size) + 1;
            if (self.last_page_lens[i] != exp_last) return error.InvalidInvariant;

            exp_q = std.math.add(u32, exp_q, q_len) catch return error.Overflow;
            exp_pages = std.math.add(u32, exp_pages, pages) catch return error.Overflow;
            exp_kv_toks = std.math.add(u64, exp_kv_toks, kv_len) catch return error.Overflow;
            if (q_len > 1) {
                exp_prefill += 1;
            } else {
                exp_decode += 1;
            }
        }

        if (self.total_q_tokens != exp_q or self.total_q_tokens > self.max_q_cap) return error.QueryCapacityExceeded;
        if (self.total_kv_pages != exp_pages or self.total_kv_pages > self.max_kv_pages_cap) return error.PageCapacityExceeded;
        if (self.total_kv_tokens != exp_kv_toks) return error.InvalidInvariant;
        if (self.prefill_slots != exp_prefill or self.decode_slots != exp_decode) return error.InvalidInvariant;
        if (self.prefill_slots + self.decode_slots != self.active_slots) return error.InvalidInvariant;

        for (n_active..MAX_RAGGED_SLOTS) |i| {
            if (self.q_indptr[i + 1] != exp_q) return error.InvalidInvariant;
            if (self.kv_page_indptr[i + 1] != exp_pages) return error.InvalidInvariant;
            if (self.q_lens[i] != 0 or self.kv_lens[i] != 0 or self.last_page_lens[i] != 0) return error.InvalidInvariant;
            if (self.slot_indices[i] != TAP_NONE) return error.InvalidInvariant;
        }
    }
};

/// Build a zero-alloc, deterministic `RaggedBatchPlan` from active slot requests.
///
/// Requests with `q_len == 0` (idle/paused slots) are skipped so the compacted active
/// lanes contain only runnable work. Returns typed errors on capacity exhaustion,
/// duplicate active slots, `kv_len < q_len`, or integer overflow.
pub fn buildRaggedBatchPlan(
    reqs: []const RaggedSlotRequest,
    max_total_q: u32,
    max_total_kv_pages: u32,
    max_seq_len: u32,
) RaggedPlanError!RaggedBatchPlan {
    var plan = RaggedBatchPlan{
        .block_size = @intCast(BLOCK_SIZE),
        .max_q_cap = max_total_q,
        .max_kv_pages_cap = max_total_kv_pages,
        .max_seq_len_cap = max_seq_len,
    };

    var n_active: usize = 0;
    var q_off: u32 = 0;
    var page_off: u32 = 0;
    var kv_tok_sum: u64 = 0;
    var n_prefill: u32 = 0;
    var n_decode: u32 = 0;

    for (reqs) |req| {
        if (req.q_len == 0) continue;
        if (n_active >= MAX_RAGGED_SLOTS) return error.TooManySlots;
        if (req.slot_idx == TAP_NONE) return error.SlotOutOfRange;
        for (0..n_active) |prev| {
            if (plan.slot_indices[prev] == req.slot_idx) return error.DuplicateSlot;
        }
        if (req.kv_len < req.q_len) return error.KvLenLessThanQuery;
        if (max_seq_len > 0 and req.kv_len > max_seq_len) return error.SeqLenExceeded;

        const next_q = std.math.add(u32, q_off, req.q_len) catch return error.Overflow;
        if (next_q > max_total_q) return error.QueryCapacityExceeded;

        const pages = std.math.divCeil(u32, req.kv_len, plan.block_size) catch return error.Overflow;
        const next_pages = std.math.add(u32, page_off, pages) catch return error.Overflow;
        if (next_pages > max_total_kv_pages) return error.PageCapacityExceeded;

        const next_kv_toks = std.math.add(u64, kv_tok_sum, req.kv_len) catch return error.Overflow;

        plan.slot_indices[n_active] = req.slot_idx;
        plan.q_lens[n_active] = req.q_len;
        plan.kv_lens[n_active] = req.kv_len;
        plan.last_page_lens[n_active] = ((req.kv_len - 1) % plan.block_size) + 1;
        plan.q_indptr[n_active + 1] = next_q;
        plan.kv_page_indptr[n_active + 1] = next_pages;

        q_off = next_q;
        page_off = next_pages;
        kv_tok_sum = next_kv_toks;
        if (req.q_len > 1) {
            n_prefill += 1;
        } else {
            n_decode += 1;
        }
        n_active += 1;
    }

    // Pad inactive tail offsets so fixed-cap AQL graph replays read zero work per idle lane.
    for (n_active..MAX_RAGGED_SLOTS) |i| {
        plan.q_indptr[i + 1] = q_off;
        plan.kv_page_indptr[i + 1] = page_off;
    }

    plan.active_slots = @intCast(n_active);
    plan.prefill_slots = n_prefill;
    plan.decode_slots = n_decode;
    plan.total_q_tokens = q_off;
    plan.total_kv_pages = page_off;
    plan.total_kv_tokens = kv_tok_sum;

    try plan.validate();
    return plan;
}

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

test "buildRaggedBatchPlan handles empty and zero-token continuous-batching steps" {
    const empty = try buildRaggedBatchPlan(&.{}, 0, 0, 262_144);
    try std.testing.expect(empty.isEmpty());
    try std.testing.expect(!empty.isMixedPrefillDecode());
    try std.testing.expectEqual(@as(u32, 0), empty.total_q_tokens);
    try std.testing.expectEqual(@as(u32, 0), empty.total_kv_pages);
    try std.testing.expectEqual(@as(u64, 0), empty.total_kv_tokens);
    for (0..MAX_RAGGED_SLOTS) |i| {
        try std.testing.expectEqual(@as(u32, 0), empty.qRange(i).len);
        try std.testing.expectEqual(@as(u32, 0), empty.kvPageRange(i).len);
        try std.testing.expectEqual(TAP_NONE, empty.slot_indices[i]);
    }

    const idle_only = [_]RaggedSlotRequest{
        .{ .slot_idx = 0, .q_len = 0, .kv_len = 65_536 },
        .{ .slot_idx = 1, .q_len = 0, .kv_len = 0 },
    };
    const p_idle = try buildRaggedBatchPlan(&idle_only, 4096, 65_536, 262_144);
    try std.testing.expect(p_idle.isEmpty());
    try std.testing.expectEqual(@as(u32, 0), p_idle.total_q_tokens);
    try std.testing.expectEqual(@as(u32, 0), p_idle.total_kv_pages);
}

test "buildRaggedBatchPlan mixed 64K-262K+ ragged plans across c=1..16 with non-overlapping offsets" {
    const bs: u32 = @intCast(BLOCK_SIZE);
    const max_seq: u32 = 300_000;
    const lengths = [_]u32{
        65_536,  65_537,  98_304,  131_072, 131_087, 163_840, 200_000, 200_001,
        229_376, 262_144, 262_145, 262_159, 262_160, 270_000, 280_003, 299_999,
    };

    for (1..17) |conc| {
        var reqs: [16]RaggedSlotRequest = undefined;
        var exp_q: u32 = 0;
        var exp_pages: u32 = 0;
        var exp_kv_toks: u64 = 0;
        var exp_prefill: u32 = 0;
        var exp_decode: u32 = 0;

        for (0..conc) |i| {
            const q_len: u32 = if (i % 3 == 0) 512 else if (i % 5 == 0) 129 else 1;
            const kv_len = lengths[i];
            reqs[i] = .{ .slot_idx = @intCast(i), .q_len = q_len, .kv_len = kv_len };
            exp_q += q_len;
            exp_pages += (kv_len + bs - 1) / bs;
            exp_kv_toks += kv_len;
            if (q_len > 1) exp_prefill += 1 else exp_decode += 1;
        }

        const plan = try buildRaggedBatchPlan(reqs[0..conc], exp_q, exp_pages, max_seq);
        const plan2 = try buildRaggedBatchPlan(reqs[0..conc], exp_q, exp_pages, max_seq);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plan), std.mem.asBytes(&plan2));

        try std.testing.expectEqual(@as(u32, @intCast(conc)), plan.active_slots);
        try std.testing.expectEqual(exp_q, plan.total_q_tokens);
        try std.testing.expectEqual(exp_pages, plan.total_kv_pages);
        try std.testing.expectEqual(exp_kv_toks, plan.total_kv_tokens);
        try std.testing.expectEqual(exp_prefill, plan.prefill_slots);
        try std.testing.expectEqual(exp_decode, plan.decode_slots);
        try std.testing.expectEqual(exp_prefill > 0 and exp_decode > 0, plan.isMixedPrefillDecode());

        // Check contiguous non-overlapping Q and KV-page spans and exact tail lengths.
        var prev_q_end: u32 = 0;
        var prev_p_end: u32 = 0;
        for (0..conc) |i| {
            const qr = plan.qRange(i);
            const pr = plan.kvPageRange(i);
            try std.testing.expectEqual(prev_q_end, qr.start);
            try std.testing.expectEqual(reqs[i].q_len, qr.len);
            try std.testing.expectEqual(prev_p_end, pr.start);
            try std.testing.expectEqual((reqs[i].kv_len + bs - 1) / bs, pr.len);
            const exp_last = ((reqs[i].kv_len - 1) % bs) + 1;
            try std.testing.expectEqual(exp_last, plan.last_page_lens[i]);
            try std.testing.expect(plan.last_page_lens[i] >= 1 and plan.last_page_lens[i] <= bs);
            prev_q_end = qr.end();
            prev_p_end = pr.end();
        }
        try std.testing.expectEqual(exp_q, prev_q_end);
        try std.testing.expectEqual(exp_pages, prev_p_end);

        // Inactive lanes carry zero span lengths and TAP_NONE slot sentinels.
        for (conc..MAX_RAGGED_SLOTS) |i| {
            try std.testing.expectEqual(exp_q, plan.qRange(i).start);
            try std.testing.expectEqual(@as(u32, 0), plan.qRange(i).len);
            try std.testing.expectEqual(exp_pages, plan.kvPageRange(i).start);
            try std.testing.expectEqual(@as(u32, 0), plan.kvPageRange(i).len);
            try std.testing.expectEqual(TAP_NONE, plan.slot_indices[i]);
        }
    }
}

test "buildRaggedBatchPlan rejects capacity, duplicate, causality, and overflow violations" {
    const bs: u32 = @intCast(BLOCK_SIZE);

    // Too many active slots (> MAX_RAGGED_SLOTS).
    var too_many: [MAX_RAGGED_SLOTS + 1]RaggedSlotRequest = undefined;
    for (&too_many, 0..) |*r, i| r.* = .{ .slot_idx = @intCast(i), .q_len = 1, .kv_len = 64 };
    try std.testing.expectError(error.TooManySlots, buildRaggedBatchPlan(&too_many, 1024, 1024, 4096));

    // Duplicate active slot index.
    const dup = [_]RaggedSlotRequest{
        .{ .slot_idx = 3, .q_len = 1, .kv_len = 65_536 },
        .{ .slot_idx = 3, .q_len = 4, .kv_len = 65_536 },
    };
    try std.testing.expectError(error.DuplicateSlot, buildRaggedBatchPlan(&dup, 1024, 65_536, 262_144));

    // Causality violation: kv_len < q_len.
    const bad_kv = [_]RaggedSlotRequest{
        .{ .slot_idx = 0, .q_len = 128, .kv_len = 127 },
    };
    try std.testing.expectError(error.KvLenLessThanQuery, buildRaggedBatchPlan(&bad_kv, 1024, 1024, 262_144));

    // Sequence length bound exceeded.
    const over_seq = [_]RaggedSlotRequest{
        .{ .slot_idx = 0, .q_len = 1, .kv_len = 262_145 },
    };
    try std.testing.expectError(error.SeqLenExceeded, buildRaggedBatchPlan(&over_seq, 1024, 65_536, 262_144));

    // Query token capacity exceeded.
    const over_q = [_]RaggedSlotRequest{
        .{ .slot_idx = 0, .q_len = 64, .kv_len = 65_536 },
        .{ .slot_idx = 1, .q_len = 65, .kv_len = 65_536 },
    };
    try std.testing.expectError(error.QueryCapacityExceeded, buildRaggedBatchPlan(&over_q, 128, 65_536, 262_144));

    // KV page capacity exceeded.
    const over_p = [_]RaggedSlotRequest{
        .{ .slot_idx = 0, .q_len = 1, .kv_len = 4 * bs },
        .{ .slot_idx = 1, .q_len = 1, .kv_len = 4 * bs + 1 }, // 5 pages => total 9 > 8
    };
    try std.testing.expectError(error.PageCapacityExceeded, buildRaggedBatchPlan(&over_p, 64, 8, 262_144));

    // Arithmetic overflow on q_len sum and kv_pages sum (16 * ceil(maxInt(u32)/16) == 2^32).
    const q_ovf = [_]RaggedSlotRequest{
        .{ .slot_idx = 0, .q_len = std.math.maxInt(u32), .kv_len = std.math.maxInt(u32) },
        .{ .slot_idx = 1, .q_len = 1, .kv_len = 1 },
    };
    try std.testing.expectError(error.Overflow, buildRaggedBatchPlan(&q_ovf, std.math.maxInt(u32), std.math.maxInt(u32), 0));

    var p_ovf: [16]RaggedSlotRequest = undefined;
    for (&p_ovf, 0..) |*r, i| r.* = .{ .slot_idx = @intCast(i), .q_len = 1, .kv_len = std.math.maxInt(u32) };
    try std.testing.expectError(error.Overflow, buildRaggedBatchPlan(&p_ovf, 64, std.math.maxInt(u32), 0));

    // Corrupted plan fails validate().
    var valid = try buildRaggedBatchPlan(&.{.{ .slot_idx = 0, .q_len = 2, .kv_len = 65_536 }}, 16, 4096, 262_144);
    valid.q_indptr[1] = 1; // mismatch with q_lens[0]
    try std.testing.expectError(error.InvalidInvariant, valid.validate());
}

test "KvPager.validateRaggedBatchPlan verifies mapped blocks and detects unmapped slots" {
    const specs = [_]KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPager.init(std.testing.allocator, null, null, .int8_per32, &specs, 4, 32, 256, 2, 128);
    defer pager.deinit();

    try pager.ensureRangeAllLayers(0, 0, 48); // 3 blocks
    try pager.ensureRangeAllLayers(1, 0, 32); // 2 blocks

    const reqs = [_]RaggedSlotRequest{
        .{ .slot_idx = 0, .q_len = 1, .kv_len = 48 },
        .{ .slot_idx = 1, .q_len = 16, .kv_len = 32 },
    };
    const plan = try buildRaggedBatchPlan(&reqs, 64, 16, 256);
    try pager.validateRaggedBatchPlan(&plan, 0);

    // Asking for 1 more block than mapped on slot 1 must fail.
    const bad_plan = try buildRaggedBatchPlan(&.{.{ .slot_idx = 1, .q_len = 1, .kv_len = 33 }}, 64, 16, 256);
    try std.testing.expectError(error.UnmappedBlock, pager.validateRaggedBatchPlan(&bad_plan, 0));

    // Slot index >= num_seqs fails cleanly.
    const oob_plan = try buildRaggedBatchPlan(&.{.{ .slot_idx = 4, .q_len = 1, .kv_len = 16 }}, 64, 16, 256);
    try std.testing.expectError(error.SlotOutOfRange, pager.validateRaggedBatchPlan(&oob_plan, 0));
}

test "KvPager.validateRaggedBatchPlan rejects sliding-window kv_len exceeding ring page capacity" {
    // Sliding-window layer with window = 4 * BLOCK_SIZE (64 tokens -> 4 ring blocks).
    const win: u32 = @intCast(4 * BLOCK_SIZE);
    const specs = [_]KvLayerSpec{.{ .window = win }};
    var pager = try KvPager.init(std.testing.allocator, null, null, .int8_per32, &specs, 2, 16, 256, 2, 128);
    defer pager.deinit();

    // Fill all 4 ring blocks on slot 0 (wrapped once via ensureRangeAllLayers).
    try pager.ensureRangeAllLayers(0, 0, win + BLOCK_SIZE);
    try std.testing.expectEqual(@as(usize, 4), pager.maxLogicalBlocksForLayer(0));
    try std.testing.expectEqual(@as(u32, 4), pager.high_water[0][0]);

    // Exactly fitting the ring window (4 advertised pages) passes.
    const fit_plan = try buildRaggedBatchPlan(&.{.{ .slot_idx = 0, .q_len = 1, .kv_len = win }}, 16, 8, 256);
    try pager.validateRaggedBatchPlan(&fit_plan, 0);

    // Exceeding the ring window (kv_len = win + 1 -> 5 advertised pages > 4 ring blocks) MUST fail.
    const over_win_plan = try buildRaggedBatchPlan(&.{.{ .slot_idx = 0, .q_len = 1, .kv_len = win + 1 }}, 16, 8, 256);
    try std.testing.expectError(error.PageCapacityExceeded, pager.validateRaggedBatchPlan(&over_win_plan, 0));

    // Mismatched block_size must fail.
    var bad_bs = fit_plan;
    bad_bs.block_size = @intCast(BLOCK_SIZE * 2);
    try std.testing.expectError(error.InvalidInvariant, pager.validateRaggedBatchPlan(&bad_bs, 0));
}
