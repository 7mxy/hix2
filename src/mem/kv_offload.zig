const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const sdma = @import("../hal/sdma.zig");
const vpage = @import("vpage.zig");
const KvPagerMod = @import("kv_pager.zig");

pub const BLIT_DESC_RING_CAP: usize = 8192;
pub const DISK_WAVE_QD: usize = vpage.DirectIoRing.WAVE_QD;

comptime {
    if (@sizeOf(abi.Hix2BlitDesc) != 32) @compileError("Hix2BlitDesc must be 32 bytes");
    if (@sizeOf(abi.Hix2BlitBatchArgs) != 24) @compileError("Hix2BlitBatchArgs must be 24 bytes");
}

pub const KvOffloadConfig = struct {
    dev_idx: u32 = 0,
    block_bytes: usize,
    num_tracked_layers: usize,
    num_ram_slots: usize,
    disk_path: ?[]const u8 = null,
    disk_fd: ?util.common.Fd = null,
    max_disk_slots: usize = 0,
};

pub const KvOffloadStats = struct {
    demotions_d2h: u64 = 0,
    promotions_h2d: u64 = 0,
    spills_to_disk: u64 = 0,
    loads_from_disk: u64 = 0,
    seq_swaps_out: u64 = 0,
    seq_swaps_in: u64 = 0,
    bytes_d2h: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_disk_write: u64 = 0,
    bytes_disk_read: u64 = 0,
    sdma_batches: u64 = 0,
};

pub const BatchKind = enum(u8) {
    promote_h2d,
    evict_d2h,
};

pub const PendingBatch = struct {
    sig: hal.Signal,
    slot_count: usize,
    kind: BatchKind = .promote_h2d,
};

pub const SwappedSeq = struct {
    num_blocks: usize = 0,
    slots: []u32 = &.{},
    tiers: []vpage.Tier = &.{},
};

pub const SALS_SKETCH_DIM: usize = 8;
pub const KVTC_MAGIC: u32 = 0x4354_564B; // "KVTC" little-endian
pub const KVTC_VERSION: u16 = 1;
pub const KVTC_FLAG_LOSSLESS_RESIDUAL: u8 = 1 << 0;
pub const KVTC_FLAG_QUANT_SCALED: u8 = 1 << 1;
pub const KVTC_FLAG_CRC_VALID: u8 = 1 << 2;
pub const DEFAULT_FLASH_RING_SLOTS: usize = 256;
pub const DEFAULT_FLASH_MAX_LOGICAL_PAGES: usize = 1024;

/// PuzzleKV (arXiv:2608.23843) calibration-free per-16-token-block low-rank basis metadata.
/// Avoids a single global basis that fails on rare needles/dense JSON lookups.
pub const PuzzleKvPageBasis = struct {
    page_id: u32 = 0,
    layer_idx: u16 = 0,
    kv_head_idx: u16 = 0,
    block_tokens: u16 = KvPagerMod.BLOCK_SIZE,
    rank: u16 = 0,
    head_dim: u16 = 0,
    elem_bytes: u8 = 2,
    calibration_free: bool = true,
    residual_energy_q16: u16 = 0,
    max_abs_err_q8: u16 = 0,
    force_lossless_recall: bool = false,
    basis_byte_offset: u64 = 0,
    basis_bytes: u32 = 0,

    pub fn rawPageBytes(self: PuzzleKvPageBasis) u64 {
        return @as(u64, self.block_tokens) * @as(u64, self.head_dim) * @as(u64, self.elem_bytes);
    }

    /// Factor U ([block_tokens, rank]) + basis V ([rank, head_dim]) in `elem_bytes`.
    pub fn expectedBasisBytes(self: PuzzleKvPageBasis) u64 {
        return (@as(u64, self.block_tokens) + @as(u64, self.head_dim)) *
            @as(u64, self.rank) * @as(u64, self.elem_bytes);
    }

    pub fn initFromResidual(
        page_id: u32,
        layer_idx: u16,
        kv_head_idx: u16,
        head_dim: u16,
        rank: u16,
        elem_bytes: u8,
        residual_energy_q16: u16,
        max_abs_err_q8: u16,
        max_residual_q16: u16,
    ) !PuzzleKvPageBasis {
        if (head_dim == 0 or rank == 0 or rank > head_dim or elem_bytes == 0) {
            return error.InvalidArgs;
        }
        const basis_u64 = (@as(u64, KvPagerMod.BLOCK_SIZE) + @as(u64, head_dim)) *
            @as(u64, rank) * @as(u64, elem_bytes);
        const basis_bytes = std.math.cast(u32, basis_u64) orelse return error.Overflow;
        const raw_bytes = @as(u64, KvPagerMod.BLOCK_SIZE) * @as(u64, head_dim) * @as(u64, elem_bytes);
        const force_recall = (basis_u64 >= raw_bytes) or (residual_energy_q16 > max_residual_q16);
        return .{
            .page_id = page_id,
            .layer_idx = layer_idx,
            .kv_head_idx = kv_head_idx,
            .block_tokens = KvPagerMod.BLOCK_SIZE,
            .rank = rank,
            .head_dim = head_dim,
            .elem_bytes = elem_bytes,
            .calibration_free = true,
            .residual_energy_q16 = residual_energy_q16,
            .max_abs_err_q8 = max_abs_err_q8,
            .force_lossless_recall = force_recall,
            .basis_bytes = basis_bytes,
        };
    }

    pub fn validate(self: PuzzleKvPageBasis) !void {
        if (self.block_tokens != KvPagerMod.BLOCK_SIZE) return error.InvalidArgs;
        if (self.head_dim == 0 or self.rank == 0 or self.rank > self.head_dim) return error.InvalidArgs;
        if (self.elem_bytes == 0) return error.InvalidArgs;
        if (self.basis_bytes < self.expectedBasisBytes()) return error.InvalidArgs;
    }

    pub fn compressionRatioX100(self: PuzzleKvPageBasis) u32 {
        const raw = self.rawPageBytes();
        if (self.basis_bytes == 0) return 100;
        return std.math.cast(u32, (@as(u128, raw) * 100) / @as(u128, self.basis_bytes)) orelse
            std.math.maxInt(u32);
    }

    /// Returns true when the page must fall back to lossless full-KV recall (arXiv:2604.08426).
    pub fn needsLosslessRecall(self: PuzzleKvPageBasis, max_residual_q16: u16) bool {
        return self.force_lossless_recall or !self.calibration_free or
            self.residual_energy_q16 > max_residual_q16;
    }
};

/// SALS (arXiv:2510.24273) RoPE-free latent key sketch paired with Quest (arXiv:2406.10774)
/// per-page min/max bounds for zero-allocation critical-page upper-bound scoring.
pub const SalsLatentSummary = struct {
    page_id: u32 = 0,
    token_start: u32 = 0,
    token_count: u16 = 0,
    rope_stripped: bool = true,
    dim_count: u8 = SALS_SKETCH_DIM,
    sketch_mean: [SALS_SKETCH_DIM]f32 = @splat(0),
    quest_min: [SALS_SKETCH_DIM]f32 = @splat(0),
    quest_max: [SALS_SKETCH_DIM]f32 = @splat(0),

    pub fn initFromSamples(
        page_id: u32,
        token_start: u32,
        rope_free_keys: []const [SALS_SKETCH_DIM]f32,
    ) !SalsLatentSummary {
        if (rope_free_keys.len == 0 or rope_free_keys.len > std.math.maxInt(u16)) {
            return error.InvalidArgs;
        }
        var s = SalsLatentSummary{
            .page_id = page_id,
            .token_start = token_start,
            .token_count = @intCast(rope_free_keys.len),
            .rope_stripped = true,
            .dim_count = SALS_SKETCH_DIM,
        };
        var sums: [SALS_SKETCH_DIM]f64 = @splat(0);
        for (0..SALS_SKETCH_DIM) |d| {
            const v0 = rope_free_keys[0][d];
            if (!std.math.isFinite(v0)) return error.InvalidArgs;
            s.quest_min[d] = v0;
            s.quest_max[d] = v0;
        }
        for (rope_free_keys) |k| {
            for (0..SALS_SKETCH_DIM) |d| {
                const v = k[d];
                if (!std.math.isFinite(v)) return error.InvalidArgs;
                if (v < s.quest_min[d]) s.quest_min[d] = v;
                if (v > s.quest_max[d]) s.quest_max[d] = v;
                sums[d] += @as(f64, v);
            }
        }
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(rope_free_keys.len));
        for (0..SALS_SKETCH_DIM) |d| {
            const m: f32 = @floatCast(sums[d] * inv_n);
            s.sketch_mean[d] = std.math.clamp(m, s.quest_min[d], s.quest_max[d]);
        }
        return s;
    }

    pub fn validate(self: SalsLatentSummary) !void {
        if (!self.rope_stripped) return error.RopeMustBeStripped;
        if (self.token_count == 0 or self.dim_count == 0 or self.dim_count > SALS_SKETCH_DIM) {
            return error.InvalidArgs;
        }
        for (0..self.dim_count) |d| {
            const lo = self.quest_min[d];
            const hi = self.quest_max[d];
            const mu = self.sketch_mean[d];
            if (!std.math.isFinite(lo) or !std.math.isFinite(hi) or !std.math.isFinite(mu)) {
                return error.InvalidArgs;
            }
            if (lo > mu or mu > hi) return error.InvalidArgs;
        }
    }

    pub fn updateToken(self: *SalsLatentSummary, key_latent: *const [SALS_SKETCH_DIM]f32) !void {
        if (!self.rope_stripped) return error.RopeMustBeStripped;
        if (self.token_count == std.math.maxInt(u16)) return error.Overflow;
        // Validate all dimensions before mutating any summary field so errors are side-effect free.
        for (0..self.dim_count) |d| {
            if (!std.math.isFinite(key_latent[d])) return error.InvalidArgs;
        }
        const n_old: f64 = @floatFromInt(self.token_count);
        const n_new: f64 = n_old + 1.0;
        for (0..self.dim_count) |d| {
            const v = key_latent[d];
            if (self.token_count == 0) {
                self.quest_min[d] = v;
                self.quest_max[d] = v;
                self.sketch_mean[d] = v;
            } else {
                if (v < self.quest_min[d]) self.quest_min[d] = v;
                if (v > self.quest_max[d]) self.quest_max[d] = v;
                const next_mu: f32 = @floatCast((@as(f64, self.sketch_mean[d]) * n_old + @as(f64, v)) / n_new);
                self.sketch_mean[d] = std.math.clamp(next_mu, self.quest_min[d], self.quest_max[d]);
            }
        }
        self.token_count += 1;
    }

    /// Exact Quest upper bound on dot(query_latent, k) for any k inside [quest_min, quest_max].
    pub fn questUpperBoundDot(self: SalsLatentSummary, query_latent: *const [SALS_SKETCH_DIM]f32) !f32 {
        if (!self.rope_stripped) return error.RopeMustBeStripped;
        var acc: f32 = 0;
        for (0..self.dim_count) |d| {
            const q = query_latent[d];
            if (!std.math.isFinite(q)) return error.InvalidArgs;
            const p_lo = q * self.quest_min[d];
            const p_hi = q * self.quest_max[d];
            acc += if (p_lo >= p_hi) p_lo else p_hi;
        }
        return acc;
    }

    pub fn meanDot(self: SalsLatentSummary, query_latent: *const [SALS_SKETCH_DIM]f32) !f32 {
        if (!self.rope_stripped) return error.RopeMustBeStripped;
        var acc: f32 = 0;
        for (0..self.dim_count) |d| {
            const q = query_latent[d];
            if (!std.math.isFinite(q)) return error.InvalidArgs;
            acc += q * self.sketch_mean[d];
        }
        return acc;
    }

    pub fn containsKey(self: SalsLatentSummary, key_latent: *const [SALS_SKETCH_DIM]f32) bool {
        for (0..self.dim_count) |d| {
            const v = key_latent[d];
            if (!std.math.isFinite(v) or v < self.quest_min[d] or v > self.quest_max[d]) {
                return false;
            }
        }
        return true;
    }
};

/// FlashOffloading (arXiv:2611.07542) rolling HBM ring paired with a reverse sparse
/// index mapping logical KV pages to HBM / Host-DRAM / SSD slots. Strictly enforces
/// `SDMA0` (`.bulk`) for KV transfers so `SDMA1` (`.prefetch`) MoE traffic stays isolated.
pub fn FlashOffloadRingType(comptime max_hbm_slots: usize, comptime max_logical_pages: usize) type {
    return struct {
        const Self = @This();

        pub const ReversePageEntry = struct {
            tier: vpage.Tier = .none,
            hbm_slot: u32 = vpage.NONE,
            host_dram_slot: u32 = vpage.NONE,
            ssd_slot: u32 = vpage.NONE,
            dirty: bool = false,
            wb_in_progress: bool = false,
            admit_pending: bool = false,
            write_gen: u32 = 0,
            wb_inflight_gen: u32 = 0,
        };

        pub const AdmitResult = struct {
            hbm_slot: u32,
            from_tier: vpage.Tier,
            evicted_logical: ?u32 = null,
            sdma_seg: ?hal.SdmaCopySeg = null,
        };

        sdma_lane: hal.SdmaLane = .bulk,
        page_bytes: u64 = 0,
        align_bytes: usize = vpage.DISK_ALIGN,
        hbm_capacity: usize = 0,
        logical_page_count: usize = 0,
        ring_head: usize = 0,
        ring_count: usize = 0,

        hbm_hits: u64 = 0,
        dram_recalls: u64 = 0,
        ssd_recalls: u64 = 0,
        ring_evictions: u64 = 0,
        sdma0_transfers: u64 = 0,
        sdma0_bytes: u64 = 0,

        slot_to_logical: [max_hbm_slots]u32 = @splat(vpage.NONE),
        slot_pinned: [max_hbm_slots]bool = @splat(false),
        logical_to_entry: [max_logical_pages]ReversePageEntry = @splat(.{}),

        pub fn init(
            hbm_capacity: usize,
            logical_page_count: usize,
            page_bytes: u64,
            sdma_lane: hal.SdmaLane,
        ) !Self {
            if (sdma_lane != .bulk) return error.InvalidSdmaLane;
            if (hbm_capacity == 0 or hbm_capacity > max_hbm_slots) return error.InvalidArgs;
            if (logical_page_count == 0 or logical_page_count > max_logical_pages) return error.InvalidArgs;
            if (page_bytes == 0 or (page_bytes & 15) != 0) return error.InvalidAlignment;
            return .{
                .sdma_lane = .bulk,
                .page_bytes = page_bytes,
                .hbm_capacity = hbm_capacity,
                .logical_page_count = logical_page_count,
            };
        }

        pub fn registerHostPage(
            self: *Self,
            logical_page: u32,
            host_dram_slot: u32,
            ssd_slot: u32,
        ) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            if (host_dram_slot == vpage.NONE and ssd_slot == vpage.NONE) return error.InvalidArgs;
            var entry = &self.logical_to_entry[logical_page];
            entry.host_dram_slot = host_dram_slot;
            entry.ssd_slot = ssd_slot;
            if (entry.tier == .none) {
                entry.tier = if (host_dram_slot != vpage.NONE) .ram else .disk;
            }
        }

        pub fn lookupReverse(self: *const Self, logical_page: u32) ?ReversePageEntry {
            if (logical_page >= self.logical_page_count) return null;
            const e = self.logical_to_entry[logical_page];
            if (e.tier == .none) return null;
            return e;
        }

        pub fn hbmResidentCount(self: *const Self) usize {
            return self.ring_count;
        }

        pub fn pinPage(self: *Self, logical_page: u32, pinned: bool) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            const e = self.logical_to_entry[logical_page];
            if (e.tier != .vram or e.hbm_slot == vpage.NONE) return error.PageNotResident;
            self.slot_pinned[e.hbm_slot] = pinned;
        }

        /// Records that an SSD-backed page has been staged into a real host DRAM slot
        /// so a subsequent `admitOrRecall` can emit a valid `SDMA0` host->HBM copy.
        pub fn stageSsdToHostDram(self: *Self, logical_page: u32, host_dram_slot: u32) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            if (host_dram_slot == vpage.NONE) return error.InvalidArgs;
            var e = &self.logical_to_entry[logical_page];
            if (e.ssd_slot == vpage.NONE) return error.PageNotBacked;
            e.host_dram_slot = host_dram_slot;
            if (e.tier == .disk) e.tier = .ram;
            self.ssd_recalls +%= 1;
        }

        /// Marks a VRAM-resident page dirty and advances its write generation so an
        /// older in-flight writeback cannot clear the newer dirty state.
        pub fn markDirty(self: *Self, logical_page: u32) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            var e = &self.logical_to_entry[logical_page];
            if (e.tier != .vram or e.hbm_slot == vpage.NONE) return error.PageNotResident;
            e.dirty = true;
            e.write_gen +%= 1;
        }

        /// Builds an alignment-checked `SDMA0` (`.bulk`) HBM->Host DRAM writeback segment
        /// for a dirty resident page, snapshotting `write_gen` so concurrent writes stay dirty.
        pub fn beginDirtyWriteback(
            self: *Self,
            logical_page: u32,
            hbm_base_va: u64,
            host_base_va: u64,
            lane: hal.SdmaLane,
        ) !hal.SdmaCopySeg {
            if (lane != .bulk or self.sdma_lane != .bulk) return error.InvalidSdmaLane;
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            var e = &self.logical_to_entry[logical_page];
            if (e.tier != .vram or e.hbm_slot == vpage.NONE) return error.PageNotResident;
            if (!e.dirty) return error.PageNotDirty;
            if (e.wb_in_progress) return error.WritebackInProgress;
            if (e.host_dram_slot == vpage.NONE) return error.NeedsSsdStage;
            if (hbm_base_va == 0 or host_base_va == 0) return error.NullBufferVa;
            const align_mask: u64 = @intCast(self.align_bytes - 1);
            if ((hbm_base_va & align_mask) != 0 or (host_base_va & align_mask) != 0) {
                return error.InvalidAlignment;
            }
            const src_off = std.math.mul(u64, e.hbm_slot, self.page_bytes) catch return error.Overflow;
            const dst_off = std.math.mul(u64, e.host_dram_slot, self.page_bytes) catch return error.Overflow;
            const src_va = std.math.add(u64, hbm_base_va, src_off) catch return error.Overflow;
            const dst_va = std.math.add(u64, host_base_va, dst_off) catch return error.Overflow;
            _ = std.math.add(u64, src_va, self.page_bytes) catch return error.Overflow;
            _ = std.math.add(u64, dst_va, self.page_bytes) catch return error.Overflow;
            e.wb_in_progress = true;
            e.wb_inflight_gen = e.write_gen;
            return .{
                .dst_va = dst_va,
                .src_va = src_va,
                .nbytes = self.page_bytes,
            };
        }

        /// Clears a page's dirty bit after its `SDMA0` writeback completes, preserving
        /// `dirty = true` if a newer `markDirty` occurred while writeback was in flight.
        pub fn completeWriteback(self: *Self, logical_page: u32) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            var e = &self.logical_to_entry[logical_page];
            if (e.tier != .vram or e.hbm_slot == vpage.NONE) return error.PageNotResident;
            if (!e.wb_in_progress) return error.WritebackNotStarted;
            e.wb_in_progress = false;
            if (e.write_gen == e.wb_inflight_gen) {
                e.dirty = false;
            }
        }

        /// Rolls back a started writeback after DMA submission failure, clearing
        /// `wb_in_progress` while preserving `dirty` so a later writeback can retry.
        pub fn abortWriteback(self: *Self, logical_page: u32) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            var e = &self.logical_to_entry[logical_page];
            if (e.tier != .vram or e.hbm_slot == vpage.NONE) return error.PageNotResident;
            if (!e.wb_in_progress) return error.WritebackNotStarted;
            e.wb_in_progress = false;
            e.wb_inflight_gen = 0;
        }

        /// Marks a pending HBM admission complete once its `SDMA0` H2D copy has succeeded.
        pub fn completeAdmit(self: *Self, logical_page: u32) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            var e = &self.logical_to_entry[logical_page];
            if (e.tier != .vram or e.hbm_slot == vpage.NONE) return error.PageNotResident;
            e.admit_pending = false;
        }

        /// Rolls back an unconfirmed HBM admission so the page returns cleanly to host DRAM.
        pub fn abortAdmit(self: *Self, logical_page: u32) !void {
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;
            var e = &self.logical_to_entry[logical_page];
            if (!e.admit_pending or e.hbm_slot == vpage.NONE) return error.AdmitNotPending;
            const slot_idx = e.hbm_slot;
            self.slot_to_logical[slot_idx] = vpage.NONE;
            self.slot_pinned[slot_idx] = false;
            if (self.ring_count > 0) self.ring_count -= 1;
            e.hbm_slot = vpage.NONE;
            e.admit_pending = false;
            e.dirty = false;
            e.wb_in_progress = false;
            e.tier = if (e.host_dram_slot != vpage.NONE) .ram else .disk;
        }

        /// Admits or recalls `logical_page` into the rolling HBM ring using `SDMA0` (`.bulk`).
        /// SSD-only pages must be staged into host DRAM via `stageSsdToHostDram` first
        /// (`error.NeedsSsdStage`). Dirty HBM victims are never silently discarded
        /// (`error.DirtyVictimRequiresWriteback` when no clean unpinned slot exists).
        /// Re-calling `admitOrRecall` while `admit_pending` is true returns the retry SDMA0 copy
        /// segment instead of a spurious resident hit.
        pub fn admitOrRecall(
            self: *Self,
            logical_page: u32,
            hbm_base_va: u64,
            host_base_va: u64,
            lane: hal.SdmaLane,
        ) !AdmitResult {
            if (lane != .bulk or self.sdma_lane != .bulk) return error.InvalidSdmaLane;
            if (logical_page >= self.logical_page_count) return error.OutOfBounds;

            const cur = &self.logical_to_entry[logical_page];
            if (cur.tier == .vram and cur.hbm_slot != vpage.NONE) {
                if (!cur.admit_pending) {
                    self.hbm_hits +%= 1;
                    return .{
                        .hbm_slot = cur.hbm_slot,
                        .from_tier = .vram,
                    };
                }
                if (hbm_base_va == 0 or host_base_va == 0) return error.NullBufferVa;
                const align_mask_r: u64 = @intCast(self.align_bytes - 1);
                if ((hbm_base_va & align_mask_r) != 0 or (host_base_va & align_mask_r) != 0) {
                    return error.InvalidAlignment;
                }
                const dst_off_r = std.math.mul(u64, cur.hbm_slot, self.page_bytes) catch return error.Overflow;
                const src_off_r = std.math.mul(u64, cur.host_dram_slot, self.page_bytes) catch return error.Overflow;
                const dst_va_r = std.math.add(u64, hbm_base_va, dst_off_r) catch return error.Overflow;
                const src_va_r = std.math.add(u64, host_base_va, src_off_r) catch return error.Overflow;
                _ = std.math.add(u64, dst_va_r, self.page_bytes) catch return error.Overflow;
                _ = std.math.add(u64, src_va_r, self.page_bytes) catch return error.Overflow;
                return .{
                    .hbm_slot = cur.hbm_slot,
                    .from_tier = .ram,
                    .sdma_seg = .{
                        .dst_va = dst_va_r,
                        .src_va = src_va_r,
                        .nbytes = self.page_bytes,
                    },
                };
            }
            if (cur.host_dram_slot == vpage.NONE and cur.ssd_slot == vpage.NONE) {
                return error.PageNotBacked;
            }
            // SSD-only pages cannot be read directly from host_base_va; caller must stage into DRAM first.
            if (cur.host_dram_slot == vpage.NONE) {
                return error.NeedsSsdStage;
            }
            const src_tier: vpage.Tier = .ram;
            const src_slot: u32 = cur.host_dram_slot;

            // Reject misses lacking either DMA base VA before touching ring state or residency.
            if (hbm_base_va == 0 or host_base_va == 0) {
                return error.NullBufferVa;
            }
            // Validate alignment before scanning/advancing `ring_head` so rejected calls are side-effect free.
            const align_mask: u64 = @intCast(self.align_bytes - 1);
            if ((hbm_base_va & align_mask) != 0 or (host_base_va & align_mask) != 0) {
                return error.InvalidAlignment;
            }

            // Find next unpinned, clean, settled rolling HBM ring slot starting from ring_head.
            var victim_slot: ?usize = null;
            var next_head: usize = self.ring_head;
            var unpinned_count: usize = 0;
            for (0..self.hbm_capacity) |step| {
                const idx = (self.ring_head + step) % self.hbm_capacity;
                if (self.slot_pinned[idx]) continue;
                unpinned_count += 1;
                const occ = self.slot_to_logical[idx];
                if (occ != vpage.NONE and (self.logical_to_entry[occ].dirty or self.logical_to_entry[occ].admit_pending)) continue;
                victim_slot = idx;
                next_head = (idx + 1) % self.hbm_capacity;
                break;
            }
            if (victim_slot == null) {
                return if (unpinned_count == 0) error.AllSlotsPinned else error.DirtyVictimRequiresWriteback;
            }
            const slot_idx = victim_slot.?;

            const dst_off = std.math.mul(u64, slot_idx, self.page_bytes) catch return error.Overflow;
            const src_off = std.math.mul(u64, src_slot, self.page_bytes) catch return error.Overflow;
            const dst_va = std.math.add(u64, hbm_base_va, dst_off) catch return error.Overflow;
            const src_va = std.math.add(u64, host_base_va, src_off) catch return error.Overflow;
            _ = std.math.add(u64, dst_va, self.page_bytes) catch return error.Overflow;
            _ = std.math.add(u64, src_va, self.page_bytes) catch return error.Overflow;
            const sdma_seg: hal.SdmaCopySeg = .{
                .dst_va = dst_va,
                .src_va = src_va,
                .nbytes = self.page_bytes,
            };
            self.ring_head = next_head;

            var evicted_logical: ?u32 = null;
            const prev_lp = self.slot_to_logical[slot_idx];
            if (prev_lp != vpage.NONE) {
                evicted_logical = prev_lp;
                var prev_e = &self.logical_to_entry[prev_lp];
                std.debug.assert(!prev_e.dirty);
                prev_e.hbm_slot = vpage.NONE;
                prev_e.tier = if (prev_e.host_dram_slot != vpage.NONE) .ram else .disk;
                self.ring_evictions +%= 1;
            } else {
                self.ring_count += 1;
            }

            self.slot_to_logical[slot_idx] = logical_page;
            cur.tier = .vram;
            cur.hbm_slot = @intCast(slot_idx);
            cur.admit_pending = true;
            self.dram_recalls +%= 1;
            self.sdma0_transfers +%= 1;
            self.sdma0_bytes +%= self.page_bytes;

            return .{
                .hbm_slot = @intCast(slot_idx),
                .from_tier = src_tier,
                .evicted_logical = evicted_logical,
                .sdma_seg = sdma_seg,
            };
        }

        pub fn verifyInvariants(self: *const Self) !void {
            if (self.sdma_lane != .bulk) return error.InvalidSdmaLane;
            var counted_hbm: usize = 0;
            for (0..self.hbm_capacity) |s| {
                const lp = self.slot_to_logical[s];
                if (lp == vpage.NONE) {
                    if (self.slot_pinned[s]) return error.CorruptRingState;
                    continue;
                }
                if (lp >= self.logical_page_count) return error.CorruptRingState;
                const e = self.logical_to_entry[lp];
                if (e.tier != .vram or e.hbm_slot != s) return error.CorruptRingState;
                counted_hbm += 1;
            }
            if (counted_hbm != self.ring_count) return error.CorruptRingState;
            var rev_hbm: usize = 0;
            for (0..self.logical_page_count) |lp| {
                const e = self.logical_to_entry[lp];
                if (e.tier == .vram) {
                    if (e.hbm_slot >= self.hbm_capacity) return error.CorruptRingState;
                    if (self.slot_to_logical[e.hbm_slot] != lp) return error.CorruptRingState;
                    rev_hbm += 1;
                }
            }
            if (rev_hbm != counted_hbm) return error.CorruptRingState;
        }
    };
}

pub const FlashOffloadRing = FlashOffloadRingType(DEFAULT_FLASH_RING_SLOTS, DEFAULT_FLASH_MAX_LOGICAL_PAGES);

/// TidalDecode (arXiv:2410.05076) position-persistent sparse attention refresh schedule.
/// Reuses selected token positions across decode steps between periodic full refreshes to
/// eliminate redundant SDMA0 KV reload churn.
pub const TidalRefreshSchedule = struct {
    refresh_interval: u32 = 8,
    min_refresh_interval: u32 = 2,
    max_refresh_interval: u32 = 32,
    step_in_epoch: u32 = 0,
    epoch: u64 = 0,
    full_refreshes: u64 = 0,
    reused_steps: u64 = 0,
    forced_recall_refreshes: u64 = 0,
    last_overlap_q16: u16 = 65535,

    pub const Action = enum(u8) {
        full_reselect = 0,
        reuse_persistent = 1,
    };

    pub fn validate(self: TidalRefreshSchedule) !void {
        if (self.min_refresh_interval == 0 or self.max_refresh_interval < self.min_refresh_interval) {
            return error.InvalidArgs;
        }
        if (self.refresh_interval == 0 or self.refresh_interval > self.max_refresh_interval) {
            return error.InvalidArgs;
        }
    }

    pub fn nextAction(self: *TidalRefreshSchedule, force_lossless_recall: bool) Action {
        if (force_lossless_recall) {
            self.step_in_epoch = 1;
            self.epoch +%= 1;
            self.full_refreshes +%= 1;
            self.forced_recall_refreshes +%= 1;
            return .full_reselect;
        }
        if (self.step_in_epoch == 0 or self.step_in_epoch >= self.refresh_interval) {
            self.step_in_epoch = 1;
            self.epoch +%= 1;
            self.full_refreshes +%= 1;
            return .full_reselect;
        }
        self.step_in_epoch += 1;
        self.reused_steps +%= 1;
        return .reuse_persistent;
    }

    /// Adapts refresh cadence from measured selection overlap (Q0.16):
    /// tightens when overlap drops below 75%, loosens when overlap exceeds ~94%.
    pub fn recordSelectionOverlap(self: *TidalRefreshSchedule, overlap_q16: u16) void {
        self.last_overlap_q16 = overlap_q16;
        if (overlap_q16 < 49_152) {
            const halved = self.refresh_interval / 2;
            self.refresh_interval = @max(self.min_refresh_interval, halved);
        } else if (overlap_q16 >= 61_603) {
            self.refresh_interval = @min(self.max_refresh_interval, self.refresh_interval +| 2);
        }
    }

    pub fn sdmaReloadSavingsPct(self: TidalRefreshSchedule) f64 {
        const total = self.full_refreshes + self.reused_steps;
        if (total == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.reused_steps)) * 100.0) / @as(f64, @floatFromInt(total));
    }
};

/// KVTC (arXiv:2511.01815) transform-coded cold-tier block header (32 bytes fixed).
pub const KvtcBlockHeader = extern struct {
    magic: u32 = KVTC_MAGIC,
    version: u16 = KVTC_VERSION,
    transform: u8 = @intFromEnum(TransformKind.hadamard_int8),
    flags: u8 = 0,
    raw_bytes: u32 = 0,
    compressed_bytes: u32 = 0,
    block_tokens: u16 = KvPagerMod.BLOCK_SIZE,
    retained_coeffs: u16 = 0,
    page_id: u32 = 0,
    crc32: u32 = 0,
    scale_f16_bits: u16 = 0,
    reserved: u16 = 0,

    pub const TransformKind = enum(u8) {
        none = 0,
        dct_fp16 = 1,
        hadamard_int8 = 2,
        pca_residual = 3,
    };

    fn isValidQuantScaleF16(bits: u16) bool {
        const scale: f16 = @bitCast(bits);
        return std.math.isFinite(scale) and scale != 0.0;
    }

    pub fn initHeader(
        page_id: u32,
        transform: TransformKind,
        raw_bytes: u32,
        compressed_bytes: u32,
        retained_coeffs: u16,
        lossless_residual: bool,
        scale_f16_bits: u16,
        payload: ?[]const u8,
    ) !KvtcBlockHeader {
        if (raw_bytes == 0 or compressed_bytes == 0) return error.InvalidArgs;
        var flags: u8 = 0;
        if (lossless_residual) flags |= KVTC_FLAG_LOSSLESS_RESIDUAL;
        var stored_scale: u16 = 0;
        if (transform == .hadamard_int8) {
            if (!isValidQuantScaleF16(scale_f16_bits)) return error.InvalidQuantScale;
            flags |= KVTC_FLAG_QUANT_SCALED;
            stored_scale = scale_f16_bits;
        } else if (scale_f16_bits != 0) {
            if (!isValidQuantScaleF16(scale_f16_bits)) return error.InvalidQuantScale;
            stored_scale = scale_f16_bits;
        }
        var crc: u32 = 0;
        if (payload) |p| {
            crc = std.hash.Crc32.hash(p);
            flags |= KVTC_FLAG_CRC_VALID;
        }
        return .{
            .transform = @intFromEnum(transform),
            .flags = flags,
            .raw_bytes = raw_bytes,
            .compressed_bytes = compressed_bytes,
            .block_tokens = KvPagerMod.BLOCK_SIZE,
            .retained_coeffs = retained_coeffs,
            .page_id = page_id,
            .crc32 = crc,
            .scale_f16_bits = stored_scale,
        };
    }

    pub fn validate(self: KvtcBlockHeader) !void {
        if (self.magic != KVTC_MAGIC or self.version != KVTC_VERSION) return error.InvalidHeader;
        if (self.transform > @intFromEnum(TransformKind.pca_residual)) return error.InvalidHeader;
        if (self.raw_bytes == 0 or self.compressed_bytes == 0) return error.InvalidArgs;
        if (self.block_tokens != KvPagerMod.BLOCK_SIZE) return error.InvalidArgs;
        if ((self.flags & KVTC_FLAG_QUANT_SCALED) != 0 and !isValidQuantScaleF16(self.scale_f16_bits)) {
            return error.InvalidQuantScale;
        }
    }

    pub fn hasLosslessResidual(self: KvtcBlockHeader) bool {
        return (self.flags & KVTC_FLAG_LOSSLESS_RESIDUAL) != 0;
    }

    pub fn verifyPayloadCrc(self: KvtcBlockHeader, payload: []const u8) bool {
        if ((self.flags & KVTC_FLAG_CRC_VALID) == 0) return true;
        return std.hash.Crc32.hash(payload) == self.crc32;
    }

    pub fn bytesSaved(self: KvtcBlockHeader) u32 {
        return self.raw_bytes -| self.compressed_bytes;
    }

    pub fn compressionRatioX100(self: KvtcBlockHeader) u32 {
        if (self.compressed_bytes == 0) return 100;
        return std.math.cast(u32, (@as(u64, self.raw_bytes) * 100) / @as(u64, self.compressed_bytes)) orelse
            std.math.maxInt(u32);
    }
};

comptime {
    if (@sizeOf(KvtcBlockHeader) != 32) @compileError("KvtcBlockHeader must be 32 bytes");
}

/// ShadowKV (M5 P2) offload policy: keeps a compact low-rank K basis resident in
/// VRAM while streaming full V blocks over `SDMA0` (`.bulk`) to pinned host RAM
/// for long-context budgets (`200K–262K+`).
/// Enforces lossless recall capability (`arXiv:2604.08426`) on every policy.
pub const ShadowKvPolicy = struct {
    min_context_tokens: u32 = 200_000,
    target_context_tokens: u32 = 262_144,
    key_low_rank: u16 = 64,
    full_head_dim: u16 = 128,
    num_kv_heads: u16 = 8,
    num_layers: u16 = 32,
    k_elem_bytes: u8 = 2,
    v_elem_bytes: u8 = 2,
    block_tokens: u16 = KvPagerMod.BLOCK_SIZE,
    vram_kv_budget_bytes: u64 = 0,
    sdma_lane: hal.SdmaLane = .bulk,
    align_bytes: usize = vpage.DISK_ALIGN,
    /// Mandatory guardrail (arXiv:2604.08426): blind lossy eviction without a recall path is forbidden.
    lossless_recall_enabled: bool = true,
    /// When set for dense lookup tasks (e.g. Text2JSON / exact needle verification), forces lossless recall.
    require_lossless_recall: bool = false,
    /// Optional PuzzleKV per-16-token-block low-rank basis rank (0 = legacy global basis).
    puzzle_kv_rank: u16 = 0,
    /// Optional SALS RoPE-free latent summary + Quest per-page min/max bounds.
    sals_enabled: bool = false,
    /// Optional TidalDecode periodic full re-selection interval (0 = disabled).
    tidal_refresh_interval: u32 = 0,
    /// Optional KVTC transform coding for cold RAM/SSD tiers.
    kvtc_cold_transform: KvtcBlockHeader.TransformKind = .none,

    pub fn validate(self: ShadowKvPolicy) !void {
        if (self.min_context_tokens == 0 or self.target_context_tokens < self.min_context_tokens) {
            return error.InvalidArgs;
        }
        if (self.full_head_dim == 0 or self.key_low_rank == 0 or self.key_low_rank > self.full_head_dim) {
            return error.InvalidArgs;
        }
        if (self.puzzle_kv_rank > self.full_head_dim) {
            return error.InvalidArgs;
        }
        if (self.num_kv_heads == 0 or self.num_layers == 0 or self.block_tokens == 0) {
            return error.InvalidArgs;
        }
        if (self.k_elem_bytes == 0 or self.v_elem_bytes == 0) {
            return error.InvalidArgs;
        }
        // arXiv:2604.08426 guardrail: ShadowKV MUST retain a lossless recall path.
        if (!self.lossless_recall_enabled) return error.LosslessRecallRequired;
        // ShadowKV V offload streams on SDMA0 (.bulk) to avoid contending with SDMA1 MoE prefetch.
        if (self.sdma_lane != .bulk) return error.InvalidSdmaLane;
        if (self.align_bytes < 16 or !std.math.isPowerOfTwo(self.align_bytes)) {
            return error.InvalidAlignment;
        }
    }
};

/// Computed ShadowKV layout and SDMA0 transfer descriptor for a single context budget.
pub const ShadowKvDescriptor = struct {
    context_tokens: u32,
    num_blocks: u32,
    enabled: bool,
    sdma_lane: hal.SdmaLane,
    key_low_rank: u16,
    full_head_dim: u16,
    align_bytes: usize,
    dense_kv_bytes: u64,
    vram_k_shadow_bytes: u64,
    host_v_offload_bytes: u64,
    per_layer_k_bytes: u64,
    per_layer_v_block_bytes: u64,
    vram_bytes_saved: u64,
    compression_ratio_x100: u32,
    fits_vram_budget: bool,
    lossless_recall_available: bool = true,
    lossless_recall_required: bool = false,
    puzzle_kv_rank: u16 = 0,
    puzzle_per_page_basis_bytes: u64 = 0,
    sals_summary_bytes: u64 = 0,
    tidal_refresh_interval: u32 = 0,
    kvtc_cold_transform: KvtcBlockHeader.TransformKind = .none,

    pub fn residentVramBytes(self: ShadowKvDescriptor) u64 {
        return if (self.enabled) self.vram_k_shadow_bytes else self.dense_kv_bytes;
    }

    pub fn canUseLossyShadow(self: ShadowKvDescriptor) bool {
        return self.enabled and !self.lossless_recall_required;
    }

    /// Builds an alignment-checked `SDMA0` bulk copy segment covering `block_count`
    /// contiguous V blocks for one layer.
    pub fn buildSdmaVCopySeg(
        self: ShadowKvDescriptor,
        dst_va: u64,
        src_va: u64,
        block_count: u32,
    ) !hal.SdmaCopySeg {
        if (!self.enabled) return error.ShadowKvDisabled;
        if (self.sdma_lane != .bulk) return error.InvalidSdmaLane;
        if (block_count == 0 or block_count > self.num_blocks) return error.InvalidArgs;
        if (dst_va == 0 or src_va == 0) return error.NullBufferVa;
        const align_mask: u64 = @intCast(self.align_bytes - 1);
        if ((dst_va & align_mask) != 0 or (src_va & align_mask) != 0) return error.InvalidAlignment;
        const nbytes = std.math.mul(u64, self.per_layer_v_block_bytes, block_count) catch
            return error.Overflow;
        _ = std.math.add(u64, dst_va, nbytes) catch return error.Overflow;
        _ = std.math.add(u64, src_va, nbytes) catch return error.Overflow;
        return .{
            .dst_va = dst_va,
            .src_va = src_va,
            .nbytes = nbytes,
        };
    }
};

fn alignUpU64(val: u64, alignment: usize) !u64 {
    const a: u64 = @intCast(alignment);
    const mask = a - 1;
    const sum = std.math.add(u64, val, mask) catch return error.Overflow;
    return sum & ~mask;
}

/// Plans a zero-allocation ShadowKV low-rank K + `SDMA0` V offload descriptor for
/// `context_tokens`. Activates when `context_tokens >= policy.min_context_tokens`
/// (default `200K`) or when `vram_kv_budget_bytes` is non-zero and dense KV exceeds it.
pub fn planShadowKvOffload(policy: ShadowKvPolicy, context_tokens: u32) !ShadowKvDescriptor {
    try policy.validate();
    const bt: u64 = policy.block_tokens;
    const num_blocks_u64: u64 = if (context_tokens == 0)
        0
    else
        ((@as(u64, context_tokens) + bt - 1) / bt);
    const num_blocks = std.math.cast(u32, num_blocks_u64) orelse return error.Overflow;

    const tok_per_blk: u128 = @as(u128, policy.block_tokens) * @as(u128, policy.num_kv_heads);
    const dense_k_per_blk: u128 = tok_per_blk * @as(u128, policy.full_head_dim) * @as(u128, policy.k_elem_bytes);
    const dense_v_per_blk: u128 = tok_per_blk * @as(u128, policy.full_head_dim) * @as(u128, policy.v_elem_bytes);
    const layers_128: u128 = policy.num_layers;
    const blocks_128: u128 = num_blocks_u64;

    const dense_kv_128 = (dense_k_per_blk + dense_v_per_blk) * blocks_128 * layers_128;
    const dense_kv_bytes = std.math.cast(u64, dense_kv_128) orelse return error.Overflow;

    const puzzle_per_page_basis_bytes: u64 = if (policy.puzzle_kv_rank > 0)
        (@as(u64, policy.block_tokens) + @as(u64, policy.full_head_dim)) *
            @as(u64, policy.puzzle_kv_rank) * @as(u64, policy.k_elem_bytes)
    else
        0;
    const sals_summary_bytes: u64 = if (policy.sals_enabled)
        @as(u64, @sizeOf(SalsLatentSummary)) * num_blocks_u64 * @as(u64, policy.num_kv_heads) * @as(u64, policy.num_layers)
    else
        0;

    const enabled = (context_tokens >= policy.min_context_tokens) or
        (policy.vram_kv_budget_bytes > 0 and dense_kv_bytes > policy.vram_kv_budget_bytes);

    if (!enabled) {
        return .{
            .context_tokens = context_tokens,
            .num_blocks = num_blocks,
            .enabled = false,
            .sdma_lane = .bulk,
            .key_low_rank = policy.full_head_dim,
            .full_head_dim = policy.full_head_dim,
            .align_bytes = policy.align_bytes,
            .dense_kv_bytes = dense_kv_bytes,
            .vram_k_shadow_bytes = 0,
            .host_v_offload_bytes = 0,
            .per_layer_k_bytes = 0,
            .per_layer_v_block_bytes = 0,
            .vram_bytes_saved = 0,
            .compression_ratio_x100 = 100,
            .fits_vram_budget = (policy.vram_kv_budget_bytes == 0) or (dense_kv_bytes <= policy.vram_kv_budget_bytes),
            .lossless_recall_available = policy.lossless_recall_enabled,
            .lossless_recall_required = policy.require_lossless_recall,
            .puzzle_kv_rank = policy.puzzle_kv_rank,
            .puzzle_per_page_basis_bytes = puzzle_per_page_basis_bytes,
            .sals_summary_bytes = sals_summary_bytes,
            .tidal_refresh_interval = policy.tidal_refresh_interval,
            .kvtc_cold_transform = policy.kvtc_cold_transform,
        };
    }

    const raw_k_layer_128 = tok_per_blk * @as(u128, policy.key_low_rank) * @as(u128, policy.k_elem_bytes) * blocks_128;
    const raw_k_layer = std.math.cast(u64, raw_k_layer_128) orelse return error.Overflow;
    const per_layer_k_bytes = if (raw_k_layer == 0) 0 else try alignUpU64(raw_k_layer, policy.align_bytes);
    const vram_k_shadow_bytes = std.math.mul(u64, per_layer_k_bytes, @as(u64, policy.num_layers)) catch
        return error.Overflow;

    const raw_v_blk = std.math.cast(u64, dense_v_per_blk) orelse return error.Overflow;
    const per_layer_v_block_bytes = try alignUpU64(raw_v_blk, policy.align_bytes);
    const host_v_layer_bytes = std.math.mul(u64, per_layer_v_block_bytes, num_blocks_u64) catch
        return error.Overflow;
    const host_v_offload_bytes = std.math.mul(u64, host_v_layer_bytes, @as(u64, policy.num_layers)) catch
        return error.Overflow;

    const saved = dense_kv_bytes -| vram_k_shadow_bytes;
    const ratio_x100: u32 = if (vram_k_shadow_bytes == 0)
        100
    else
        std.math.cast(u32, (@as(u128, dense_kv_bytes) * 100) / @as(u128, vram_k_shadow_bytes)) orelse std.math.maxInt(u32);

    return .{
        .context_tokens = context_tokens,
        .num_blocks = num_blocks,
        .enabled = true,
        .sdma_lane = .bulk,
        .key_low_rank = policy.key_low_rank,
        .full_head_dim = policy.full_head_dim,
        .align_bytes = policy.align_bytes,
        .dense_kv_bytes = dense_kv_bytes,
        .vram_k_shadow_bytes = vram_k_shadow_bytes,
        .host_v_offload_bytes = host_v_offload_bytes,
        .per_layer_k_bytes = per_layer_k_bytes,
        .per_layer_v_block_bytes = per_layer_v_block_bytes,
        .vram_bytes_saved = saved,
        .compression_ratio_x100 = ratio_x100,
        .fits_vram_budget = (policy.vram_kv_budget_bytes == 0) or (vram_k_shadow_bytes <= policy.vram_kv_budget_bytes),
        .lossless_recall_available = policy.lossless_recall_enabled,
        .lossless_recall_required = policy.require_lossless_recall,
        .puzzle_kv_rank = policy.puzzle_kv_rank,
        .puzzle_per_page_basis_bytes = puzzle_per_page_basis_bytes,
        .sals_summary_bytes = sals_summary_bytes,
        .tidal_refresh_interval = policy.tidal_refresh_interval,
        .kvtc_cold_transform = policy.kvtc_cold_transform,
    };
}

/// 3-tier KV-cache offload store (VRAM <-> Pinned Host RAM <-> Disk) backed by `q_copy` async DMA
/// (`hix2_blit_batch`), hardware cross-queue barriers on `q_compute`, and batched `O_DIRECT` + `io_uring`
/// Tier-3 disk I/O. Each slot stores one block-set across all tracked full-attention layers
/// (`num_tracked_layers * block_bytes`, 4 KiB aligned).
pub const KvOffloadStore = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    dev_idx: u32,
    block_bytes: usize,
    num_tracked_layers: usize,
    slot_bytes: usize,
    num_ram_slots: usize,
    max_disk_slots: usize,

    ram_buf: ?hal.GpuBuf = null,
    host_ram_emu: ?[]align(vpage.DISK_ALIGN) u8 = null,
    emu_layer_vram: ?[][]u8 = null,

    blit_desc_buf: ?hal.GpuBuf = null,
    blit_desc_pos: usize = 0,
    pending_promote_descs: std.ArrayList(abi.Hix2BlitDesc) = .empty,
    pending_demote_descs: std.ArrayList(abi.Hix2BlitDesc) = .empty,
    scratch_sdma_segs: std.ArrayList(hal.SdmaCopySeg) = .empty,

    disk_fd: ?util.common.Fd = null,
    disk_direct: bool = false,
    owns_disk_fd: bool = false,
    owned_disk_path_z: ?[:0]u8 = null,
    io_ring: vpage.DirectIoRing,

    ram_free: []u32,
    ram_free_len: usize,
    ram_d2h_inflight: []u16,
    disk_free: []u32,
    disk_free_len: usize,

    pending_batches: std.ArrayList(PendingBatch) = .empty,
    pending_batches_head: usize = 0,
    pending_slots: std.ArrayList(u32) = .empty,
    pending_slots_head: usize = 0,
    stats: KvOffloadStats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        cfg: KvOffloadConfig,
    ) !KvOffloadStore {
        if (cfg.block_bytes == 0 or (cfg.block_bytes & 15) != 0) return error.InvalidAlignment;
        if (cfg.num_tracked_layers == 0 or cfg.num_ram_slots == 0) return error.InvalidArgs;
        if (device) |dev| {
            if (q_copy == null and !dev.sdmaSupported(cfg.dev_idx, .bulk)) return error.InvalidGpu;
        }

        const slot_bytes = vpage.alignDiskSize(cfg.num_tracked_layers * cfg.block_bytes);
        var fd_opt: ?util.common.Fd = cfg.disk_fd;
        var disk_direct = false;
        var owns_fd = false;
        var path_z_opt: ?[:0]u8 = null;
        errdefer {
            if (owns_fd) {
                if (fd_opt) |fd| util.common.closeFd(fd);
            }
            if (path_z_opt) |pz| {
                util.common.unlinkZ(pz.ptr);
                allocator.free(pz);
            }
        }
        if (fd_opt == null) {
            if (cfg.disk_path) |dp| {
                const pz = try allocator.allocSentinel(u8, dp.len, 0);
                errdefer if (path_z_opt == null) allocator.free(pz);
                @memcpy(pz, dp);
                const opened = try vpage.openDirectOrBuffered(pz.ptr);
                fd_opt = opened.fd;
                disk_direct = opened.direct;
                owns_fd = true;
                path_z_opt = pz;
            }
        }

        const has_disk = (fd_opt != null);
        const max_disk: usize = if (has_disk)
            (if (cfg.max_disk_slots > 0) cfg.max_disk_slots else @max(cfg.num_ram_slots * 4, 256))
        else
            0;

        const ram_free = try allocator.alloc(u32, cfg.num_ram_slots);
        errdefer allocator.free(ram_free);
        for (0..cfg.num_ram_slots) |i| {
            ram_free[i] = @intCast(cfg.num_ram_slots - 1 - i);
        }

        const ram_d2h_inflight = try allocator.alloc(u16, cfg.num_ram_slots);
        errdefer allocator.free(ram_d2h_inflight);
        @memset(ram_d2h_inflight, 0);

        const disk_free = try allocator.alloc(u32, max_disk);
        errdefer allocator.free(disk_free);
        for (0..max_disk) |i| {
            disk_free[i] = @intCast(max_disk - 1 - i);
        }

        var ram_buf_opt: ?hal.GpuBuf = null;
        var blit_desc_buf_opt: ?hal.GpuBuf = null;
        var host_ram_emu_opt: ?[]align(vpage.DISK_ALIGN) u8 = null;
        const ram_total_bytes = cfg.num_ram_slots * slot_bytes;
        if (device) |dev| {
            ram_buf_opt = try dev.allocMem(cfg.dev_idx, ram_total_bytes, .host_pinned);
            errdefer if (ram_buf_opt) |rb| dev.freeMem(rb);
            blit_desc_buf_opt = try dev.allocMem(cfg.dev_idx, BLIT_DESC_RING_CAP * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        } else {
            const emu = try allocator.alignedAlloc(u8, .fromByteUnits(vpage.DISK_ALIGN), ram_total_bytes);
            @memset(emu, 0);
            host_ram_emu_opt = emu;
        }
        errdefer {
            if (device) |dev| {
                if (blit_desc_buf_opt) |bdb| dev.freeMem(bdb);
                if (ram_buf_opt) |rb| dev.freeMem(rb);
            } else {
                if (host_ram_emu_opt) |hr| allocator.free(hr);
            }
        }

        var io_ring = vpage.DirectIoRing.init(allocator);
        if (has_disk) {
            if (ram_buf_opt) |rb| {
                if (rb.host_ptr) |hp| io_ring.registerBuffer(hp, ram_total_bytes);
            } else if (host_ram_emu_opt) |hr| {
                io_ring.registerBuffer(hr.ptr, ram_total_bytes);
            }
        }

        return .{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .dev_idx = cfg.dev_idx,
            .block_bytes = cfg.block_bytes,
            .num_tracked_layers = cfg.num_tracked_layers,
            .slot_bytes = slot_bytes,
            .num_ram_slots = cfg.num_ram_slots,
            .max_disk_slots = max_disk,
            .ram_buf = ram_buf_opt,
            .host_ram_emu = host_ram_emu_opt,
            .blit_desc_buf = blit_desc_buf_opt,
            .disk_fd = fd_opt,
            .disk_direct = disk_direct,
            .owns_disk_fd = owns_fd,
            .owned_disk_path_z = path_z_opt,
            .io_ring = io_ring,
            .ram_free = ram_free,
            .ram_free_len = cfg.num_ram_slots,
            .ram_d2h_inflight = ram_d2h_inflight,
            .disk_free = disk_free,
            .disk_free_len = max_disk,
        };
    }

    pub fn deinit(self: *KvOffloadStore) void {
        self.drainAll() catch {};
        self.pending_promote_descs.deinit(self.allocator);
        self.pending_demote_descs.deinit(self.allocator);
        self.scratch_sdma_segs.deinit(self.allocator);
        self.pending_batches.deinit(self.allocator);
        self.pending_slots.deinit(self.allocator);
        self.io_ring.deinit();
        if (self.owns_disk_fd) {
            if (self.disk_fd) |fd| util.common.closeFd(fd);
        }
        if (self.owned_disk_path_z) |pz| {
            util.common.unlinkZ(pz.ptr);
            self.allocator.free(pz);
        }
        if (self.device) |dev| {
            if (self.blit_desc_buf) |bdb| dev.freeMem(bdb);
            if (self.ram_buf) |rb| dev.freeMem(rb);
        } else {
            if (self.host_ram_emu) |hr| self.allocator.free(hr);
        }
        self.allocator.free(self.disk_free);
        self.allocator.free(self.ram_d2h_inflight);
        self.allocator.free(self.ram_free);
    }

    pub fn attachHostEmuVram(self: *KvOffloadStore, layer_bufs: [][]u8) void {
        self.emu_layer_vram = layer_bufs;
    }

    pub fn hasDisk(self: *const KvOffloadStore) bool {
        return self.disk_fd != null and self.max_disk_slots > 0;
    }

    pub fn freeRamSlots(self: *const KvOffloadStore) usize {
        return self.ram_free_len;
    }

    pub fn freeDiskSlots(self: *const KvOffloadStore) usize {
        return self.disk_free_len;
    }

    pub fn ramSlotVa(self: *const KvOffloadStore, slot: u32) u64 {
        std.debug.assert(slot < self.num_ram_slots);
        const off = @as(u64, slot) * self.slot_bytes;
        if (self.ram_buf) |rb| return rb.va + off;
        return @intFromPtr(self.host_ram_emu.?.ptr) + off;
    }

    pub fn ramSlotSlice(self: *KvOffloadStore, slot: u32) ?[]u8 {
        if (slot >= self.num_ram_slots) return null;
        const off = @as(usize, slot) * self.slot_bytes;
        if (self.ram_buf) |rb| {
            const hp = rb.host_ptr orelse return null;
            return hp[off .. off + self.slot_bytes];
        }
        if (self.host_ram_emu) |hr| return hr[off .. off + self.slot_bytes];
        return null;
    }

    pub fn hasPendingBatches(self: *const KvOffloadStore) bool {
        return self.pending_batches_head < self.pending_batches.items.len;
    }

    fn reclaimFrontBatch(self: *KvOffloadStore, dev: hal.DeviceHAL) void {
        const batch = self.pending_batches.items[self.pending_batches_head];
        self.pending_batches_head += 1;
        if (self.pending_batches_head == self.pending_batches.items.len) {
            self.pending_batches.clearRetainingCapacity();
            self.pending_batches_head = 0;
        } else if (self.pending_batches_head >= 64 and self.pending_batches_head * 2 >= self.pending_batches.items.len) {
            const rem_b = self.pending_batches.items.len - self.pending_batches_head;
            std.mem.copyForwards(PendingBatch, self.pending_batches.items[0..rem_b], self.pending_batches.items[self.pending_batches_head..]);
            self.pending_batches.shrinkRetainingCapacity(rem_b);
            self.pending_batches_head = 0;
        }

        const slots = self.pending_slots.items[self.pending_slots_head .. self.pending_slots_head + batch.slot_count];
        for (slots) |slot| {
            switch (batch.kind) {
                .promote_h2d => self.freeRamSlot(slot),
                .evict_d2h => {
                    if (slot < self.num_ram_slots and self.ram_d2h_inflight[slot] > 0) {
                        self.ram_d2h_inflight[slot] -= 1;
                    }
                },
            }
        }
        self.pending_slots_head += batch.slot_count;
        if (self.pending_slots_head == self.pending_slots.items.len) {
            self.pending_slots.clearRetainingCapacity();
            self.pending_slots_head = 0;
        } else if (self.pending_slots_head >= 256 and self.pending_slots_head * 2 >= self.pending_slots.items.len) {
            const rem_s = self.pending_slots.items.len - self.pending_slots_head;
            std.mem.copyForwards(u32, self.pending_slots.items[0..rem_s], self.pending_slots.items[self.pending_slots_head..]);
            self.pending_slots.shrinkRetainingCapacity(rem_s);
            self.pending_slots_head = 0;
        }
        dev.freeSignal(self.dev_idx, batch.sig);
    }

    pub fn pollCompletions(self: *KvOffloadStore) void {
        const dev = self.device orelse return;
        while (self.hasPendingBatches()) {
            if (!dev.pollSignal(&self.pending_batches.items[self.pending_batches_head].sig)) break;
            self.reclaimFrontBatch(dev);
        }
    }

    fn waitQueueHandle(self: *const KvOffloadStore, _: hal.DeviceHAL) hal.QueueHandle {
        if (self.q_copy) |q| return q;
        return .{ .dev_idx = self.dev_idx, .idx = std.math.maxInt(usize) };
    }

    pub fn drainAll(self: *KvOffloadStore) !void {
        const dev = self.device orelse return;
        const q = self.waitQueueHandle(dev);
        while (self.hasPendingBatches()) {
            try dev.waitSignal(q, &self.pending_batches.items[self.pending_batches_head].sig, 30_000_000_000);
            self.reclaimFrontBatch(dev);
        }
    }

    fn waitRamSlotD2h(self: *KvOffloadStore, ram_slot: u32) !void {
        if (ram_slot >= self.num_ram_slots or self.ram_d2h_inflight[ram_slot] == 0) return;
        self.pollCompletions();
        const dev = self.device orelse return;
        const q = self.waitQueueHandle(dev);
        while (self.ram_d2h_inflight[ram_slot] > 0 and self.hasPendingBatches()) {
            try dev.waitSignal(q, &self.pending_batches.items[self.pending_batches_head].sig, 30_000_000_000);
            self.reclaimFrontBatch(dev);
        }
    }

    pub fn allocRamSlot(self: *KvOffloadStore) !u32 {
        self.pollCompletions();
        while (self.ram_free_len == 0 and self.hasPendingBatches()) {
            const dev = self.device orelse break;
            const q = self.waitQueueHandle(dev);
            try dev.waitSignal(q, &self.pending_batches.items[self.pending_batches_head].sig, 30_000_000_000);
            self.reclaimFrontBatch(dev);
        }
        if (self.ram_free_len == 0) return error.OutOfMemory;
        self.ram_free_len -= 1;
        return self.ram_free[self.ram_free_len];
    }

    pub fn freeRamSlot(self: *KvOffloadStore, slot: u32) void {
        if (slot == vpage.NONE or slot >= self.num_ram_slots) return;
        std.debug.assert(self.ram_free_len < self.num_ram_slots);
        self.ram_free[self.ram_free_len] = slot;
        self.ram_free_len += 1;
    }

    pub fn allocDiskSlot(self: *KvOffloadStore) !u32 {
        if (!self.hasDisk() or self.disk_free_len == 0) return error.OutOfMemory;
        self.disk_free_len -= 1;
        return self.disk_free[self.disk_free_len];
    }

    pub fn freeDiskSlot(self: *KvOffloadStore, slot: u32) void {
        if (slot == vpage.NONE or slot >= self.max_disk_slots) return;
        std.debug.assert(self.disk_free_len < self.max_disk_slots);
        self.disk_free[self.disk_free_len] = slot;
        self.disk_free_len += 1;
    }

    fn submitDescsBatch(
        self: *KvOffloadStore,
        descs: []const abi.Hix2BlitDesc,
        final_signal: ?*hal.Signal,
    ) !void {
        const dev = self.device orelse return error.InvalidGpu;
        if (dev.sdmaSupported(self.dev_idx, .bulk)) {
            self.scratch_sdma_segs.clearRetainingCapacity();
            for (descs) |d| {
                try sdma.appendCoalescedSeg(&self.scratch_sdma_segs, self.allocator, d.dst_va, d.src_va, d.nbytes);
            }
            if (dev.submitSdmaCopyList(
                self.dev_idx,
                self.scratch_sdma_segs.items,
                &.{},
                final_signal,
                .{ .lane = .bulk, .yield_on_gate = true },
            )) {
                self.stats.sdma_batches += 1;
                return;
            } else |err| {
                if (err != error.Unsupported) return err;
                // Fall back to compute blit batch if q_copy is available.
            }
        }
        if (descs.len == 0) {
            if (final_signal) |sig| {
                const q = self.q_copy orelse return error.InvalidGpu;
                try dev.submitBarrier(q, &.{}, sig);
            }
            return;
        }
        const q = self.q_copy orelse return error.InvalidGpu;
        const desc_buf = self.blit_desc_buf orelse return error.OutOfMemory;
        const hp = desc_buf.host_ptr orelse return error.Unsupported;
        const ring: [*]abi.Hix2BlitDesc = @ptrCast(@alignCast(hp));

        var pos: usize = 0;
        while (pos < descs.len) {
            const take = @min(descs.len - pos, BLIT_DESC_RING_CAP);
            if (self.blit_desc_pos + take > BLIT_DESC_RING_CAP) {
                try self.drainAll();
                self.blit_desc_pos = 0;
            }
            const start = self.blit_desc_pos;
            @memcpy(ring[start .. start + take], descs[pos .. pos + take]);
            if (comptime builtin.cpu.arch == .x86_64) {
                asm volatile ("sfence" ::: .{ .memory = true });
            }
            const descs_va = desc_buf.va + @as(u64, start) * @sizeOf(abi.Hix2BlitDesc);
            self.blit_desc_pos = start + take;
            const is_last = (pos + take == descs.len);
            try dev.submitCopyBatchAsync(
                q,
                descs_va,
                0,
                @intCast(take),
                if (is_last) final_signal else null,
            );
            pos += take;
        }
    }

    pub fn enqueueDemoteBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
        ram_slot: u32,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        if (self.device != null) {
            const dst_base = self.ramSlotVa(ram_slot);
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                try self.pending_demote_descs.append(self.allocator, .{
                    .dst_va = dst_base + @as(u64, fi) * self.block_bytes,
                    .src_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes,
                    .nbytes = self.block_bytes,
                    .flags = 0,
                });
            }
        } else {
            const emu = self.emu_layer_vram orelse return error.Unsupported;
            const dst_base = self.ramSlotSlice(ram_slot) orelse return error.Unsupported;
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const src = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                const dst = dst_base[fi * self.block_bytes ..][0..self.block_bytes];
                @memcpy(dst, src);
            }
        }
        self.stats.demotions_d2h += 1;
        self.stats.bytes_d2h += layers.len * self.block_bytes;
    }

    pub fn finishDemoteBatch(self: *KvOffloadStore, ram_slots: []const u32) !void {
        if (ram_slots.len == 0 and self.pending_demote_descs.items.len == 0) return;
        if (self.device) |dev| {
            var sig = try dev.allocSignal(self.dev_idx);
            errdefer dev.freeSignal(self.dev_idx, sig);

            try self.submitDescsBatch(self.pending_demote_descs.items, &sig);
            self.pending_demote_descs.clearRetainingCapacity();

            const prev_len = self.pending_slots.items.len;
            errdefer self.pending_slots.shrinkRetainingCapacity(prev_len);
            try self.pending_slots.appendSlice(self.allocator, ram_slots);
            try self.pending_batches.append(self.allocator, .{
                .sig = sig,
                .slot_count = ram_slots.len,
                .kind = .evict_d2h,
            });
            for (ram_slots) |rslot| {
                if (rslot < self.num_ram_slots) self.ram_d2h_inflight[rslot] += 1;
            }
        } else {
            self.pending_demote_descs.clearRetainingCapacity();
        }
    }

    /// Submits a non-blocking batched D2H copy for one block-set (`layers.len * block_bytes`)
    /// from VRAM to a newly allocated pinned Host RAM slot via 1 `submitCopyBatchAsync` launch
    /// + 1 completion signal, deferring signal reclamation to `pollCompletions()` / `drainAll()`.
    pub fn offloadBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
    ) !u32 {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);
        const prev_desc_len = self.pending_demote_descs.items.len;
        errdefer self.pending_demote_descs.shrinkRetainingCapacity(prev_desc_len);
        try self.enqueueDemoteBlockSet(pager, layers, phys_blocks, rslot);
        try self.finishDemoteBatch(&.{rslot});
        return rslot;
    }

    pub fn spillRamToDisk(self: *KvOffloadStore, ram_slot: u32) !u32 {
        const fd = self.disk_fd orelse return error.Unsupported;
        try self.waitRamSlotD2h(ram_slot);
        const rslice = self.ramSlotSlice(ram_slot) orelse return error.InvalidArgs;
        const dslot = try self.allocDiskSlot();
        errdefer self.freeDiskSlot(dslot);

        const off = @as(u64, dslot) * self.slot_bytes;
        const op = [_]vpage.DirectIoRing.IoOp{.{
            .op = .write,
            .buf = rslice.ptr,
            .len = rslice.len,
            .offset = off,
        }};
        try self.io_ring.submitAndWaitBatch(fd, &op);
        self.freeRamSlot(ram_slot);
        self.stats.spills_to_disk += 1;
        self.stats.bytes_disk_write += self.slot_bytes;
        return dslot;
    }

    pub fn stageDiskToRam(self: *KvOffloadStore, disk_slot: u32) !u32 {
        const fd = self.disk_fd orelse return error.Unsupported;
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);
        const rslice = self.ramSlotSlice(rslot) orelse return error.Unsupported;

        const off = @as(u64, disk_slot) * self.slot_bytes;
        const op = [_]vpage.DirectIoRing.IoOp{.{
            .op = .read,
            .buf = rslice.ptr,
            .len = rslice.len,
            .offset = off,
        }};
        try self.io_ring.submitAndWaitBatch(fd, &op);
        self.freeDiskSlot(disk_slot);
        self.stats.loads_from_disk += 1;
        self.stats.bytes_disk_read += self.slot_bytes;
        return rslot;
    }

    pub fn stageDiskSlotsToRam(self: *KvOffloadStore, disk_slots: []const u32, out_ram_slots: []u32) !void {
        std.debug.assert(disk_slots.len == out_ram_slots.len);
        if (disk_slots.len == 0) return;
        const fd = self.disk_fd orelse return error.Unsupported;

        const ops = try self.allocator.alloc(vpage.DirectIoRing.IoOp, disk_slots.len);
        defer self.allocator.free(ops);

        var allocated: usize = 0;
        errdefer for (0..allocated) |i| {
            self.freeRamSlot(out_ram_slots[i]);
        };

        for (disk_slots, 0..) |dslot, i| {
            const rslot = try self.allocRamSlot();
            out_ram_slots[i] = rslot;
            allocated = i + 1;
            const rslice = self.ramSlotSlice(rslot) orelse return error.Unsupported;
            ops[i] = .{
                .op = .read,
                .buf = rslice.ptr,
                .len = rslice.len,
                .offset = @as(u64, dslot) * self.slot_bytes,
            };
        }

        try self.io_ring.submitAndWaitBatch(fd, ops);
        for (disk_slots) |dslot| {
            self.freeDiskSlot(dslot);
            self.stats.loads_from_disk += 1;
            self.stats.bytes_disk_read += self.slot_bytes;
        }
    }

    /// Stages H2D copy descriptors for one block-set from `ram_slot` into VRAM.
    /// Must be followed by `finishPromoteBatch` to submit 1 `submitCopyBatchAsync` launch
    /// + 1 completion signal and barrier `q_compute`.
    pub fn enqueuePromoteBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
        ram_slot: u32,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        if (self.device != null) {
            const src_base = self.ramSlotVa(ram_slot);
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                try self.pending_promote_descs.append(self.allocator, .{
                    .dst_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes,
                    .src_va = src_base + @as(u64, fi) * self.block_bytes,
                    .nbytes = self.block_bytes,
                    .flags = 0,
                });
            }
        } else {
            const emu = self.emu_layer_vram orelse return error.Unsupported;
            const src_base = self.ramSlotSlice(ram_slot) orelse return error.Unsupported;
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const src = src_base[fi * self.block_bytes ..][0..self.block_bytes];
                const dst = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                @memcpy(dst, src);
            }
        }
        self.stats.promotions_h2d += 1;
        self.stats.bytes_h2d += layers.len * self.block_bytes;
    }

    /// Launches all staged `enqueuePromoteBlockSet` descriptors in 1 `submitCopyBatchAsync` call
    /// + 1 completion signal, emits a zero-CPU-wait hardware barrier on `q_compute`, and defers
    /// freeing `ram_slots` until the copy signal completes.
    pub fn finishPromoteBatch(
        self: *KvOffloadStore,
        q_compute: ?hal.QueueHandle,
        ram_slots: []const u32,
    ) !void {
        if (ram_slots.len == 0 and self.pending_promote_descs.items.len == 0) return;
        if (self.device) |dev| {
            const qcomp = q_compute orelse return error.InvalidGpu;
            var sig = try dev.allocSignal(self.dev_idx);
            errdefer dev.freeSignal(self.dev_idx, sig);

            try self.submitDescsBatch(self.pending_promote_descs.items, &sig);
            self.pending_promote_descs.clearRetainingCapacity();

            try dev.submitBarrier(qcomp, &.{sig}, null);

            const prev_len = self.pending_slots.items.len;
            errdefer self.pending_slots.shrinkRetainingCapacity(prev_len);
            try self.pending_slots.appendSlice(self.allocator, ram_slots);
            try self.pending_batches.append(self.allocator, .{
                .sig = sig,
                .slot_count = ram_slots.len,
                .kind = .promote_h2d,
            });
        } else {
            self.pending_promote_descs.clearRetainingCapacity();
            for (ram_slots) |rs| self.freeRamSlot(rs);
        }
    }

    fn flushStagedD2hAndWait(self: *KvOffloadStore, descs: *std.ArrayList(abi.Hix2BlitDesc)) !void {
        if (descs.items.len == 0) return;
        if (self.device) |dev| {
            const q = self.waitQueueHandle(dev);
            var sig = try dev.allocSignal(self.dev_idx);
            defer dev.freeSignal(self.dev_idx, sig);
            try self.submitDescsBatch(descs.items, &sig);
            try dev.waitSignal(q, &sig, 30_000_000_000);
        }
        descs.clearRetainingCapacity();
    }

    /// Swaps `num_blocks` of an active sequence's full-attention KV blocks out of VRAM into
    /// Host RAM (spilling to Disk if RAM fills and disk is enabled) using 1 `submitCopyBatchAsync`
    /// launch + 1 completion signal, then frees `seq_idx` VRAM.
    pub fn offloadSeqToRam(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        seq_idx: usize,
        num_blocks: usize,
    ) !SwappedSeq {
        std.debug.assert(layers.len == self.num_tracked_layers);
        if (num_blocks == 0) return .{};

        const slots = try allocator.alloc(u32, num_blocks);
        errdefer allocator.free(slots);
        @memset(slots, vpage.NONE);

        const tiers = try allocator.alloc(vpage.Tier, num_blocks);
        errdefer allocator.free(tiers);
        @memset(tiers, .none);

        var staged_descs = std.ArrayList(abi.Hix2BlitDesc).empty;
        defer staged_descs.deinit(allocator);

        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |i| {
                if (slots[i] == vpage.NONE) continue;
                switch (tiers[i]) {
                    .ram => self.freeRamSlot(slots[i]),
                    .disk => self.freeDiskSlot(slots[i]),
                    else => {},
                }
            }
        }

        for (0..num_blocks) |lb| {
            const rslot = self.allocRamSlot() catch |err| blk: {
                if (err != error.OutOfMemory or !self.hasDisk()) return err;
                try self.flushStagedD2hAndWait(&staged_descs);
                try self.drainAll();
                const fd = self.disk_fd orelse return err;
                var ram_in_seq: usize = 0;
                for (0..lb) |j| {
                    if (tiers[j] == .ram) ram_in_seq += 1;
                }
                if (ram_in_seq == 0) return err;
                const target = @min(@as(usize, 32), @max(@as(usize, 1), ram_in_seq / 2));
                var ops: [32]vpage.DirectIoRing.IoOp = undefined;
                var spill_js: [32]usize = undefined;
                var spill_rslots: [32]u32 = undefined;
                var spill_dslots: [32]u32 = undefined;
                var n_spill: usize = 0;
                errdefer {
                    for (0..n_spill) |k_sp| self.freeDiskSlot(spill_dslots[k_sp]);
                }
                for (0..lb) |j| {
                    if (tiers[j] != .ram) continue;
                    const rslice = self.ramSlotSlice(slots[j]) orelse return error.InvalidArgs;
                    const ds = self.allocDiskSlot() catch |derr| {
                        if (derr == error.OutOfMemory and n_spill > 0) break;
                        return derr;
                    };
                    spill_js[n_spill] = j;
                    spill_rslots[n_spill] = slots[j];
                    spill_dslots[n_spill] = ds;
                    ops[n_spill] = .{
                        .op = .write,
                        .buf = rslice.ptr,
                        .len = rslice.len,
                        .offset = @as(u64, ds) * self.slot_bytes,
                    };
                    n_spill += 1;
                    if (n_spill == target) break;
                }
                if (n_spill == 0) return err;
                try self.io_ring.submitAndWaitBatch(fd, ops[0..n_spill]);
                for (0..n_spill) |k_sp| {
                    slots[spill_js[k_sp]] = spill_dslots[k_sp];
                    tiers[spill_js[k_sp]] = .disk;
                    self.freeRamSlot(spill_rslots[k_sp]);
                }
                self.stats.spills_to_disk += n_spill;
                self.stats.bytes_disk_write += n_spill * self.slot_bytes;
                break :blk try self.allocRamSlot();
            };
            slots[lb] = rslot;
            tiers[lb] = .ram;
            allocated = lb + 1;

            if (self.device != null) {
                const dst_base = self.ramSlotVa(rslot);
                for (layers, 0..) |fv, fi| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (lb >= max_l) return error.OutOfMemory;
                    const pb = pager.host_tables[fv][seq_idx * max_l + lb];
                    if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                    try staged_descs.append(allocator, .{
                        .dst_va = dst_base + @as(u64, fi) * self.block_bytes,
                        .src_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes,
                        .nbytes = self.block_bytes,
                        .flags = 0,
                    });
                }
            } else {
                const emu = self.emu_layer_vram orelse return error.Unsupported;
                const dst_base = self.ramSlotSlice(rslot) orelse return error.Unsupported;
                for (layers, 0..) |fv, fi| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (lb >= max_l) return error.OutOfMemory;
                    const pb = pager.host_tables[fv][seq_idx * max_l + lb];
                    if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                    const src = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                    const dst = dst_base[fi * self.block_bytes ..][0..self.block_bytes];
                    @memcpy(dst, src);
                }
            }
            self.stats.demotions_d2h += 1;
            self.stats.bytes_d2h += layers.len * self.block_bytes;
        }

        try self.flushStagedD2hAndWait(&staged_descs);

        pager.freeSequence(seq_idx);
        self.stats.seq_swaps_out += 1;
        return .{ .num_blocks = num_blocks, .slots = slots, .tiers = tiers };
    }

    const DiskWaveItem = struct {
        lb: usize,
        disk_slot: u32,
        ram_slot: u32,
    };

    fn prepareDiskWaveOps(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        swapped: *const SwappedSeq,
        disk_lbs: []const usize,
        ops: *std.ArrayList(vpage.DirectIoRing.IoOp),
        items: *std.ArrayList(DiskWaveItem),
    ) !void {
        ops.clearRetainingCapacity();
        items.clearRetainingCapacity();
        var alloc_ok: usize = 0;
        errdefer for (0..alloc_ok) |i| {
            self.freeRamSlot(items.items[i].ram_slot);
        };
        for (disk_lbs) |lb| {
            std.debug.assert(swapped.tiers[lb] == .disk);
            const rslot = try self.allocRamSlot();
            const rslice = self.ramSlotSlice(rslot) orelse {
                self.freeRamSlot(rslot);
                return error.Unsupported;
            };
            const dslot = swapped.slots[lb];
            try items.append(allocator, .{ .lb = lb, .disk_slot = dslot, .ram_slot = rslot });
            alloc_ok = items.items.len;
            try ops.append(allocator, .{
                .op = .read,
                .buf = rslice.ptr,
                .len = rslice.len,
                .offset = @as(u64, dslot) * self.slot_bytes,
            });
        }
    }

    fn commitDiskWaveDone(
        self: *KvOffloadStore,
        swapped: *SwappedSeq,
        items: []const DiskWaveItem,
    ) void {
        for (items) |it| {
            self.freeDiskSlot(it.disk_slot);
            swapped.slots[it.lb] = it.ram_slot;
            swapped.tiers[it.lb] = .ram;
            self.stats.loads_from_disk += 1;
            self.stats.bytes_disk_read += self.slot_bytes;
        }
    }

    fn enqueueListH2d(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        swapped: *SwappedSeq,
        lbs: []const usize,
        wave_ram_slots: *std.ArrayList(u32),
    ) !void {
        if (lbs.len == 0) return;
        var phys_tmp: [64]u32 = undefined;
        std.debug.assert(layers.len <= phys_tmp.len);
        wave_ram_slots.clearRetainingCapacity();
        for (lbs) |lb| {
            const rslot = swapped.slots[lb];
            for (layers, 0..) |fv, fi| {
                phys_tmp[fi] = try pager.ensureSlot(seq_idx, fv, lb * KvPagerMod.BLOCK_SIZE);
            }
            try self.enqueuePromoteBlockSet(pager, layers, phys_tmp[0..layers.len], rslot);
            try wave_ram_slots.append(allocator, rslot);
            swapped.tiers[lb] = .none;
        }
        try self.finishPromoteBatch(q_compute, wave_ram_slots.items);
    }

    /// Restores a previously swapped-out sequence back into fresh VRAM blocks via wave-pipelined
    /// `DirectIoRing` NVMe reads (wave k+1) overlapped with `q_copy` batched H2D DMA (wave k)
    /// and hardware cross-queue barriers on `q_compute`.
    pub fn restoreSeqFromRam(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        swapped: *SwappedSeq,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers);
        if (swapped.num_blocks == 0) {
            if (swapped.slots.len > 0) allocator.free(swapped.slots);
            if (swapped.tiers.len > 0) allocator.free(swapped.tiers);
            swapped.* = .{};
            return;
        }

        var ram_lbs = std.ArrayList(usize).empty;
        defer ram_lbs.deinit(allocator);
        var disk_lbs = std.ArrayList(usize).empty;
        defer disk_lbs.deinit(allocator);
        for (0..swapped.num_blocks) |lb| {
            switch (swapped.tiers[lb]) {
                .ram => try ram_lbs.append(allocator, lb),
                .disk => try disk_lbs.append(allocator, lb),
                else => {},
            }
        }

        var wave_ram_slots = std.ArrayList(u32).empty;
        defer wave_ram_slots.deinit(allocator);

        // Pass 1: Promote all RAM-resident blocks first so their RAM slots become free
        // for wave-pipelined disk reads (critical when swapped blocks fill RAM).
        if (ram_lbs.items.len > 0) {
            try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, ram_lbs.items, &wave_ram_slots);
        }

        if (disk_lbs.items.len > 0) {
            const fd = self.disk_fd orelse return error.Unsupported;
            try self.drainAll();
            const avail_ram = self.freeRamSlots();
            if (avail_ram == 0) return error.OutOfMemory;
            const wave_size: usize = if (avail_ram >= 2) @min(DISK_WAVE_QD, avail_ram / 2) else 1;

            var cur_ops = std.ArrayList(vpage.DirectIoRing.IoOp).empty;
            defer cur_ops.deinit(allocator);
            var cur_items = std.ArrayList(DiskWaveItem).empty;
            defer cur_items.deinit(allocator);

            const d_items = disk_lbs.items;
            const w0_end = @min(wave_size, d_items.len);
            try self.prepareDiskWaveOps(allocator, swapped, d_items[0..w0_end], &cur_ops, &cur_items);
            if (cur_ops.items.len > 0) {
                errdefer for (cur_items.items) |it| self.freeRamSlot(it.ram_slot);
                try self.io_ring.submitAndWaitBatch(fd, cur_ops.items);
                self.commitDiskWaveDone(swapped, cur_items.items);
            }

            var w_start: usize = 0;
            while (w_start < d_items.len) {
                const w_end = @min(w_start + wave_size, d_items.len);
                const cur_lbs = d_items[w_start..w_end];
                if (w_end < d_items.len) {
                    const n_start = w_end;
                    const n_end = @min(n_start + wave_size, d_items.len);
                    const next_lbs = d_items[n_start..n_end];

                    self.pollCompletions();
                    if (self.freeRamSlots() < next_lbs.len) {
                        try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, cur_lbs, &wave_ram_slots);
                        try self.drainAll();
                        try self.prepareDiskWaveOps(allocator, swapped, next_lbs, &cur_ops, &cur_items);
                        if (cur_ops.items.len > 0) {
                            errdefer for (cur_items.items) |it| self.freeRamSlot(it.ram_slot);
                            try self.io_ring.submitAndWaitBatch(fd, cur_ops.items);
                            self.commitDiskWaveDone(swapped, cur_items.items);
                        }
                        w_start = w_end;
                        continue;
                    }

                    // Double-buffered overlap: submit wave k+1 NVMe DirectIoRing reads,
                    // then launch wave k q_copy H2D while NVMe reads are in flight.
                    try self.prepareDiskWaveOps(allocator, swapped, next_lbs, &cur_ops, &cur_items);
                    const pending = try self.io_ring.submitBatchAsync(fd, cur_ops.items);
                    errdefer {
                        self.io_ring.waitBatch(fd, cur_ops.items, pending) catch {};
                        for (cur_items.items) |it| self.freeRamSlot(it.ram_slot);
                    }
                    try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, cur_lbs, &wave_ram_slots);
                    try self.io_ring.waitBatch(fd, cur_ops.items, pending);
                    self.commitDiskWaveDone(swapped, cur_items.items);
                    w_start = w_end;
                    continue;
                }

                try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, cur_lbs, &wave_ram_slots);
                w_start = w_end;
            }
        }

        self.stats.seq_swaps_in += 1;

        allocator.free(swapped.slots);
        allocator.free(swapped.tiers);
        swapped.* = .{};
    }

    pub fn freeSwappedSeq(self: *KvOffloadStore, allocator: std.mem.Allocator, swapped: *SwappedSeq) void {
        for (0..swapped.num_blocks) |i| {
            if (swapped.slots[i] == vpage.NONE) continue;
            switch (swapped.tiers[i]) {
                .ram => self.freeRamSlot(swapped.slots[i]),
                .disk => self.freeDiskSlot(swapped.slots[i]),
                else => {},
            }
        }
        if (swapped.slots.len > 0) allocator.free(swapped.slots);
        if (swapped.tiers.len > 0) allocator.free(swapped.tiers);
        swapped.* = .{};
    }
};

fn testFillBlock(buf: []u8, layer_idx: usize, block_id: usize, tag: u32) void {
    const words: [*]u32 = @ptrCast(@alignCast(buf.ptr));
    for (0..buf.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + block_id * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        words[i] = x ^ (x >> 13);
    }
}

fn testExpectBlock(buf: []const u8, layer_idx: usize, block_id: usize, tag: u32) !void {
    const words: [*]const u32 = @ptrCast(@alignCast(buf.ptr));
    for (0..buf.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + block_id * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        try std.testing.expectEqual(x ^ (x >> 13), words[i]);
    }
}

test "RadixTree + KvOffloadStore VRAM->RAM->VRAM prefix roundtrip is bit-exact with zero leaks" {
    const RadixMod = @import("radix_tree.zig");
    const allocator = std.testing.allocator;

    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 6, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 6 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(200 + i);
    try pager.ensureRangeAllLayers(0, 0, 64);

    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x1111);
        }
    }

    _ = try tree.insertFromSeq(&pager, 0, &prompt, 3);
    pager.freeSequence(0);

    // Demote all 4 blocks to RAM -> all 6 VRAM blocks become free!
    const dem = try tree.demoteLruToOffload(&pager, &store, 4);
    try std.testing.expectEqual(@as(usize, 4), dem);
    try std.testing.expectEqual(@as(usize, 4), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 0), store.freeRamSlots());

    // Overwrite all VRAM blocks with poison
    for (layer_vram) |b| @memset(b, 0xA5);

    // Promote back to seq 1 via bindPrefixWithOffload
    const mr = try tree.bindPrefixWithOffload(&pager, &store, null, 1, &prompt, null);
    try std.testing.expectEqual(@as(usize, 4), mr.matched_blocks);
    try std.testing.expectEqual(@as(?u32, 3), mr.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][1 * max_l + lb];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x1111);
        }
    }

    pager.freeSequence(1);
    const evicted = tree.clearAllWithOffload(&pager, &store);
    try std.testing.expectEqual(@as(usize, 4), evicted);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(3));
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());
}

test "RadixTree + KvOffloadStore 3-tier VRAM->RAM->Disk->RAM->VRAM spill & reload" {
    const RadixMod = @import("radix_tree.zig");
    const allocator = std.testing.allocator;

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_kv_offload_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/kv_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 8, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 8 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    // Only 2 RAM slots, 6 cached blocks -> 4 spills to disk!
    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 2,
        .disk_path = disk_path,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(900 + i);
    try pager.ensureRangeAllLayers(0, 0, 96);

    for (0..6) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x3333);
        }
    }
    _ = try tree.insertFromSeq(&pager, 0, &prompt, null);
    pager.freeSequence(0);

    const dem = try tree.demoteLruToOffload(&pager, &store, 6);
    try std.testing.expectEqual(@as(usize, 6), dem);
    try std.testing.expectEqual(@as(usize, 2), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 4), tree.offloaded_disk_blocks);
    try std.testing.expectEqual(@as(u64, 4), store.stats.spills_to_disk);
    try std.testing.expectEqual(@as(usize, 8), pager.freeBlocksRemaining(0));

    for (layer_vram) |b| @memset(b, 0x5A);

    const mr = try tree.bindPrefixWithOffload(&pager, &store, null, 1, &prompt, null);
    try std.testing.expectEqual(@as(usize, 6), mr.matched_blocks);
    try std.testing.expect(store.stats.loads_from_disk >= 4);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_disk_blocks);

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..6) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][1 * max_l + lb];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x3333);
        }
    }

    pager.freeSequence(1);
    _ = tree.clearAllWithOffload(&pager, &store);
    try std.testing.expectEqual(@as(usize, 8), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 2), store.freeRamSlots());
    try std.testing.expectEqual(store.max_disk_slots, store.freeDiskSlots());
}

test "KvOffloadStore active sequence swap-out and swap-in preserves KV bit-exactly" {
    const allocator = std.testing.allocator;
    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 6, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 6 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    try pager.ensureRangeAllLayers(0, 0, 64);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x7777);
        }
    }

    var swapped = try store.offloadSeqToRam(allocator, &pager, &tracked, 0, 4);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 0), store.freeRamSlots());

    for (layer_vram) |b| @memset(b, 0xFF);

    try store.restoreSeqFromRam(allocator, &pager, &tracked, null, 0, &swapped);
    try std.testing.expectEqual(@as(usize, 2), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb % max_l];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x7777);
        }
    }
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
}

test "KvOffloadStore ABI struct sizes, 4KiB alignment, and wave-pipelined disk restore" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(abi.Hix2BlitDesc));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(abi.Hix2BlitBatchArgs));

    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_kvo_wave_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/wave_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const blk_bytes: usize = 256;
    const n_blocks: usize = 40;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, n_blocks + 4, (n_blocks + 4) * 16, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, (n_blocks + 4) * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    // 8 RAM slots (< 40 blocks) forces 32 disk spills and multi-wave pipelined restore!
    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 8,
        .disk_path = disk_path,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    try std.testing.expectEqual(@as(usize, vpage.DISK_ALIGN), store.slot_bytes);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(store.host_ram_emu.?.ptr) & (vpage.DISK_ALIGN - 1));

    const tracked = [_]usize{ 0, 1, 2, 3 };
    try pager.ensureRangeAllLayers(0, 0, n_blocks * 16);
    for (0..n_blocks) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x9999);
        }
    }

    var swapped = try store.offloadSeqToRam(allocator, &pager, &tracked, 0, n_blocks);
    errdefer store.freeSwappedSeq(allocator, &swapped);
    try std.testing.expectEqual(@as(u64, 32), store.stats.spills_to_disk);
    try std.testing.expectEqual(@as(usize, n_blocks + 4), pager.freeBlocksRemaining(0));

    for (layer_vram) |b| @memset(b, 0xCC);

    try store.restoreSeqFromRam(allocator, &pager, &tracked, null, 0, &swapped);
    try std.testing.expectEqual(@as(u64, 32), store.stats.loads_from_disk);
    try std.testing.expectEqual(@as(usize, 8), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..n_blocks) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb % max_l];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x9999);
        }
    }
    pager.freeSequence(0);
}

test "KvOffloadStore promotes and demotes KV blocks via SDMA lane 0 and falls back when disabled" {
    const allocator = std.testing.allocator;

    const MockKvHal = struct {
        allocator: std.mem.Allocator,
        sdma_ok: bool = true,
        sdma_calls: usize = 0,
        blit_batch_calls: usize = 0,
        barrier_calls: usize = 0,
        last_lane: hal.SdmaLane = .prefetch,
        sig_vals: [64]i64 = @splat(0),
        next_sig: usize = 0,
        allocs: std.ArrayList([]align(4096) u8) = .empty,

        fn deinit(self: *@This()) void {
            for (self.allocs.items) |buf| self.allocator.free(buf);
            self.allocs.deinit(self.allocator);
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
            @memset(buf, 0);
            self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = buf.len,
                .handle = self.allocs.items.len,
                .host_ptr = if (kind == .host_pinned or kind == .host_gpu_cached) buf.ptr else null,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 0 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(ctx: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, sig: ?*hal.Signal) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.barrier_calls += 1;
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn submitCopyBatchAsync(ctx: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, sig: ?*hal.Signal) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.blit_batch_calls += 1;
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            const dst: [*]u8 = @ptrFromInt(buf.va);
            @memcpy(dst[off .. off + src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
            const src: [*]const u8 = @ptrFromInt(buf.va);
            @memcpy(dst, src[off .. off + dst.len]);
        }
        fn allocSignal(ctx: *anyopaque, _: u32) hal.Error!hal.Signal {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.next_sig % self.sig_vals.len;
            self.next_sig += 1;
            self.sig_vals[idx] = 1;
            return .{
                .handle_va = @intFromPtr(&self.sig_vals[idx]) - 8,
                .host_ptr = @ptrCast(&self.sig_vals[idx]),
            };
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
        fn sdmaSupported(ctx: *anyopaque, _: u32, lane: hal.SdmaLane) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.sdma_ok and lane == .bulk;
        }
        fn submitSdmaCopyList(ctx: *anyopaque, _: u32, segs: []const hal.SdmaCopySeg, _: []const hal.Signal, done_sig: ?*hal.Signal, opts: hal.SdmaCopyOpts) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.sdma_calls += 1;
            self.last_lane = opts.lane;
            for (segs) |sg| {
                const dst: [*]u8 = @ptrFromInt(sg.dst_va);
                const src: [*]const u8 = @ptrFromInt(sg.src_va);
                @memcpy(dst[0..@intCast(sg.nbytes)], src[0..@intCast(sg.nbytes)]);
            }
            if (done_sig) |ds| ds.host_ptr.?.* = 0;
        }

        const vtable = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeer,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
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
            .beginGraphCapture = beginGraph,
            .endGraphCapture = endGraph,
            .replayGraph = replayGraph,
            .sdmaSupported = sdmaSupported,
            .submitSdmaCopyList = submitSdmaCopyList,
        };
    };

    var mock = MockKvHal{ .allocator = allocator };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockKvHal.vtable };

    const blk_bytes: usize = 256;
    const specs: [2]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 4, 64, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    // Give KvPager real backed slices in mock memory
    const l0_buf = try dev.allocMem(0, 4 * blk_bytes, .device_cached);
    const l1_buf = try dev.allocMem(0, 4 * blk_bytes, .device_cached);
    pager.kv_pool_slices[0] = .{ .va = l0_buf.va, .offset = 0, .size = 4 * blk_bytes };
    pager.kv_pool_slices[1] = .{ .va = l1_buf.va, .offset = 0, .size = 4 * blk_bytes };

    var store = try KvOffloadStore.init(allocator, dev, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 2,
        .num_ram_slots = 4,
    });
    defer store.deinit();

    const layers = [_]usize{ 0, 1 };
    const pbs = [_]u32{ 0, 0 };
    testFillBlock(@as([*]u8, @ptrFromInt(l0_buf.va))[0..blk_bytes], 0, 0, 0xCAFE);
    testFillBlock(@as([*]u8, @ptrFromInt(l1_buf.va))[0..blk_bytes], 1, 0, 0xCAFE);

    const rslot = try store.offloadBlockSet(&pager, &layers, &pbs);
    try std.testing.expectEqual(@as(usize, 1), mock.sdma_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.blit_batch_calls);
    try std.testing.expectEqual(hal.SdmaLane.bulk, mock.last_lane);
    try std.testing.expectEqual(@as(u64, 1), store.stats.sdma_batches);

    @memset(@as([*]u8, @ptrFromInt(l0_buf.va))[0..blk_bytes], 0);
    @memset(@as([*]u8, @ptrFromInt(l1_buf.va))[0..blk_bytes], 0);
    try store.enqueuePromoteBlockSet(&pager, &layers, &pbs, rslot);
    try store.finishPromoteBatch(.{ .dev_idx = 0, .idx = 9 }, &.{rslot});
    try std.testing.expectEqual(@as(usize, 2), mock.sdma_calls);
    try std.testing.expectEqual(@as(usize, 1), mock.barrier_calls);
    try testExpectBlock(@as([*]const u8, @ptrFromInt(l0_buf.va))[0..blk_bytes], 0, 0, 0xCAFE);
    try testExpectBlock(@as([*]const u8, @ptrFromInt(l1_buf.va))[0..blk_bytes], 1, 0, 0xCAFE);

    // Fallback path when SDMA is disabled
    mock.sdma_ok = false;
    var fb_store = try KvOffloadStore.init(allocator, dev, .{ .dev_idx = 0, .idx = 1 }, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 2,
        .num_ram_slots = 2,
    });
    defer fb_store.deinit();
    _ = try fb_store.offloadBlockSet(&pager, &layers, &pbs);
    try std.testing.expectEqual(@as(usize, 1), mock.blit_batch_calls);
}
