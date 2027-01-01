const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const sdma = @import("../hal/sdma.zig");
const hi2_v5 = @import("../loader/hi2_v5.zig");
const hi2_v6 = @import("../loader/hi2_v6.zig");
const hi2_v7 = @import("../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../quant/hi2_v7_loader.zig");
const ggml_quant = @import("../loader/ggml_quant.zig");
const vpage = @import("vpage.zig");
const ssd_expert_store = @import("ssd_expert_store.zig");
const nvme_pager = @import("nvme_pager.zig");
const moe_prefetch_policy = @import("moe_prefetch_policy.zig");
const cache_aware_router = @import("cache_aware_router.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const pcie_pacer = @import("../sched/pcie_pacer.zig");
const numa_pool = @import("../hal/numa_pool.zig");
const hybrid_deque = @import("../cpu/hybrid_deque.zig");

comptime {
    if (@backingInt(pcie_pacer.WorkloadPhase.decode_kv_urgent) != @backingInt(vram_arbiter.WorkloadPhase.decode_kv_urgent) or
        @backingInt(pcie_pacer.WorkloadPhase.decode_moe_urgent) != @backingInt(vram_arbiter.WorkloadPhase.decode_moe_urgent) or
        @backingInt(pcie_pacer.WorkloadPhase.prefill_balanced) != @backingInt(vram_arbiter.WorkloadPhase.prefill_balanced))
    {
        @compileError("WorkloadPhase numeric tags must match across pcie_pacer and vram_arbiter");
    }
}

pub const MoeOffloadConfig = struct {
    dev_idx: u32 = 0,
    vram_kind: hal.MemKind = .device_cached,
    vram_budget_mb: usize = 0,
    ram_budget_mb: usize = 0,
    vram_slots_per_layer: usize = 0,
    vram_slots_total: usize = 0,
    ram_slots_per_layer: usize = 0,
    disk_path: ?[]const u8 = null,
    ssd_cache_dir: ?[]const u8 = null,
    ssd_offload: ?bool = null,
    layer_weights: ?[]const f32 = null,
    expert_bytes_per_layer: ?[]const []const usize = null,
    fixed_resident_prefix_bytes: ?[]const []const usize = null,
    min_slots_per_layer: usize = 8,
    protected_ratio_pct: u8 = 75,
    promote_threshold: u8 = 2,
    rebalance_interval: u32 = 32,
    shared_vram_slab: bool = true,
    lookahead_stage_disk: bool = true,
    non_inclusive: ?bool = null,

    pub fn resolveNonInclusive(self: MoeOffloadConfig) bool {
        return self.non_inclusive orelse util.env.isMoeNonInclusiveEnabled();
    }

    pub fn resolveSsdOffload(self: MoeOffloadConfig) bool {
        if (self.ssd_cache_dir != null) return true;
        return self.ssd_offload orelse false;
    }
};

pub const MoeOffloadStats = struct {
    hits_vram: u64 = 0,
    demand_misses: u64 = 0,
    misses_h2d: u64 = 0,
    prefetches_issued: u64 = 0,
    lookahead_prefetches: u64 = 0,
    lookahead_hits: u64 = 0,
    evictions_clean: u64 = 0,
    evictions_dirty_d2h: u64 = 0,
    evictions_demote_d2h: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_d2h: u64 = 0,
    bytes_disk_read: u64 = 0,
    ram_slabs_released: u64 = 0,
    cpu_cold_evals: u64 = 0,
    rebalances: u64 = 0,
    dual_stage_resident: u64 = 0,
    dual_stage_staged: u64 = 0,
    dual_stage_bytes_h2d: u64 = 0,
};

pub const LastDescWrite = struct {
    buf: hal.GpuBuf,
    off: usize,
    word: [4]u8,
};

pub fn writeDescTable(
    dev: hal.DeviceHAL,
    buf: hal.GpuBuf,
    off: usize,
    bytes: []const u8,
    last_write: *?LastDescWrite,
) !void {
    if (buf.host_ptr) |hp| {
        @memcpy(hp[off .. off + bytes.len], bytes);
        if (bytes.len >= 4) {
            last_write.* = .{ .buf = buf, .off = off, .word = bytes[0..4].* };
        } else {
            try dev.copyH2D(buf, off, bytes);
        }
    } else {
        try dev.copyH2D(buf, off, bytes);
    }
}

pub fn flushDescBar(dev_opt: ?hal.DeviceHAL, last_write: ?LastDescWrite) !void {
    if (last_write) |lw| {
        if (dev_opt) |dev| {
            // Single trailing 4-byte copyH2D emits sfence + BAR readback AND bumps
            // KfdAql.host_write_gen so the next compute dispatch acquires .system (L2 inv).
            try dev.copyH2D(lw.buf, lw.off, &lw.word);
        }
    }
}

fn containsU32(haystack: []const u32, needle: u32) bool {
    for (haystack) |v| {
        if (v == needle) return true;
    }
    return false;
}

pub const FitqSliceLayout = struct {
    r_total: u32,
    k_cols: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,
    flags: u32,
    unit_bits: u32 = 0,
    fixed_sign_in_va: u64 = 0,
    fixed_out_signs_va: u64 = 0,
    qdata_len: usize,
    eff_scale_len: usize,
    sign_in_len: usize = 0,
    out_signs_len: usize = 0,
};

pub const FitqExpertLayout = struct {
    w13: FitqSliceLayout,
    w2: FitqSliceLayout,
};

pub const FitqCopySliceFn = *const fn (
    ctx: *const anyopaque,
    eid: usize,
    is_w13: bool,
    qdata_dst: []u8,
    eff_scale_dst: []u8,
    sign_in_dst: []u8,
    out_signs_dst: []u8,
) anyerror!void;

pub const FitqLayerSource = struct {
    experts: []const FitqExpertLayout,
    copy_ctx: *const anyopaque,
    copy_fn: FitqCopySliceFn,
};

pub const FitqSliceSpec = struct {
    r_total: u32,
    k_cols: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,
    flags: u32,
    unit_bits: u32 = 0,
    fixed_sign_in_va: u64 = 0,
    fixed_out_signs_va: u64 = 0,
    qdata: []const u8,
    eff_scale: []const f32,
    sign_in: []const u32 = &.{},
    out_signs: []const u32 = &.{},
};

pub const FitqExpertSpec = struct {
    w13: FitqSliceSpec,
    w2: FitqSliceSpec,
};

fn computeExpertSlabBytesFor(
    comptime ExpertLayoutT: type,
    comptime parseFn: anytype,
    ex: ExpertLayoutT,
) !usize {
    const m13 = try parseFn(ex.w13, 0);
    const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
    const m2 = try parseFn(ex.w2, w2_base);
    const raw_end = @as(usize, @intCast(w2_base)) + m2.total_bytes;
    return std.mem.alignForward(usize, @max(@as(usize, 256), raw_end), 256);
}

fn computeLayerPageBytesFor(
    comptime ExpertLayoutT: type,
    comptime parseFn: anytype,
    experts: []const ExpertLayoutT,
) !usize {
    if (experts.len == 0) return error.InvalidArgs;
    var max_slab: usize = 256;
    for (experts) |ex| {
        max_slab = @max(max_slab, try computeExpertSlabBytesFor(ExpertLayoutT, parseFn, ex));
    }
    return max_slab;
}

pub fn computeFitqExpertSlabBytes(ex: FitqExpertLayout) !usize {
    return computeExpertSlabBytesFor(FitqExpertLayout, SliceRelMeta.parseFitq, ex);
}

pub fn computeFitqLayerPageBytes(experts: []const FitqExpertLayout) !usize {
    return computeLayerPageBytesFor(FitqExpertLayout, SliceRelMeta.parseFitq, experts);
}

pub const Hi2V7SliceLayout = struct {
    rows: u32,
    cols: u32,
    n_words: u32,
    flags: u32,
    blk_k: u32 = 0,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    k_out: u16 = 0,
    uniform_cid: u8,
    tile_order: u8 = 0,
    col_seed: u32 = hi2_v7.SEED_COL,
    row_seed: u32 = hi2_v7.SEED_ROW_V6,
    col_off: u32 = 0,
    row_off: u32 = 0,
    w4nl_lut_words: [4]u32 = hi2_v7.packLut16Words(hi2_v7.DEFAULT_W4NL_LUT),
    codes_len: usize,
    row_scale_len: usize,
    qad_scale_mult_len: usize = 0,
    exp_u4_len: usize = 0,
    out_idx_len: usize = 0,
    out_w_len: usize = 0,
    out_scale_len: usize = 0,
    draft_scale_len: usize = 0,
    draft_zp_len: usize = 0,
    inv_col_scale_len: usize = 0,
    fixed_row_scale_va: u64 = 0,
    fixed_qad_scale_mult_va: u64 = 0,
    fixed_post_unrot_scale_va: u64 = 0,
    fixed_exp_u4_va: u64 = 0,
    fixed_out_idx_va: u64 = 0,
    fixed_out_w_va: u64 = 0,
    fixed_out_scale_va: u64 = 0,
    fixed_draft_scale_va: u64 = 0,
    fixed_draft_zp_va: u64 = 0,
    fixed_inv_col_scale_va: u64 = 0,

    pub fn isDraftZpElided(self: Hi2V7SliceLayout) bool {
        return self.fixed_draft_zp_va != 0 or self.draft_zp_len == 0;
    }
};

/// Shared bitmask & copy-plan helper for symmetric MoE zero-point copy elision (`Wave B2`, `P1 #9`).
/// When a quantized MoE bank is symmetric, immutable zero-point payloads are initialized once
/// and verified at load time so per-miss transfers copy only the 4 mutable payloads (e.g.
/// `gate_up_q`, `gate_up_sc`, `down_q`, `down_sc`) instead of all 6.
pub const SymmetricMoEPayloadMask = packed struct(u8) {
    gate_up_q: bool = true,
    gate_up_sc: bool = true,
    down_q: bool = true,
    down_sc: bool = true,
    gate_up_zp: bool = true,
    down_zp: bool = true,
    _pad: u2 = 0,

    pub fn forSymmetric(is_symmetric: bool) SymmetricMoEPayloadMask {
        return .{
            .gate_up_zp = !is_symmetric,
            .down_zp = !is_symmetric,
        };
    }

    pub fn activeCount(self: SymmetricMoEPayloadMask) usize {
        return @as(usize, @intFromBool(self.gate_up_q)) +
            @as(usize, @intFromBool(self.gate_up_sc)) +
            @as(usize, @intFromBool(self.down_q)) +
            @as(usize, @intFromBool(self.down_sc)) +
            @as(usize, @intFromBool(self.gate_up_zp)) +
            @as(usize, @intFromBool(self.down_zp));
    }

    /// Filter a 6-element payload descriptor array (`[gu_q, gu_sc, d_q, d_sc, gu_zp, d_zp]`)
    /// down to the active mutable slice (4 for symmetric banks, 6 for asymmetric banks).
    pub fn filterDescs(
        self: SymmetricMoEPayloadMask,
        src: *const [6]abi.Hix2BlitDesc,
        dst_out: *[6]abi.Hix2BlitDesc,
    ) []const abi.Hix2BlitDesc {
        const flags = [6]bool{
            self.gate_up_q,
            self.gate_up_sc,
            self.down_q,
            self.down_sc,
            self.gate_up_zp,
            self.down_zp,
        };
        var n: usize = 0;
        for (flags, 0..) |keep, i| {
            if (keep and src[i].nbytes > 0) {
                dst_out[n] = src[i];
                n += 1;
            }
        }
        return dst_out[0..n];
    }
};

pub const Hi2V7ExpertLayout = struct {
    w13: Hi2V7SliceLayout,
    w2: Hi2V7SliceLayout,
};

pub const Hi2V7SliceDst = struct {
    codes: []u8,
    row_scale: []u8,
    qad_scale_mult: []u8 = &.{},
    post_unrot_scale: []u8 = &.{},
    exp_u4: []u8 = &.{},
    out_idx: []u8 = &.{},
    out_w: []u8 = &.{},
    out_scale: []u8 = &.{},
    draft_scale: []u8 = &.{},
    draft_zp: []u8 = &.{},
    inv_col_scale: []u8 = &.{},
};

pub const Hi2V7CopySliceFn = *const fn (
    ctx: *const anyopaque,
    eid: usize,
    is_w13: bool,
    dst: Hi2V7SliceDst,
) anyerror!void;

pub const Hi2V7LayerSource = struct {
    experts: []const Hi2V7ExpertLayout,
    copy_ctx: *const anyopaque,
    copy_fn: Hi2V7CopySliceFn,
};

pub const Hi2V7SliceSpec = struct {
    blob: []const u8,
    qad_scale_mult: ?[]const f32 = null,
    draft_scale: ?[]const u16 = null,
    draft_zp: ?[]const u16 = null,
    inv_col_scale: ?[]const u16 = null,
    fixed_row_scale_va: u64 = 0,
    fixed_qad_scale_mult_va: u64 = 0,
    fixed_post_unrot_scale_va: u64 = 0,
    fixed_exp_u4_va: u64 = 0,
    fixed_out_idx_va: u64 = 0,
    fixed_out_w_va: u64 = 0,
    fixed_out_scale_va: u64 = 0,
    fixed_draft_scale_va: u64 = 0,
    fixed_draft_zp_va: u64 = 0,
    fixed_inv_col_scale_va: u64 = 0,
};

pub const Hi2V7ExpertSpec = struct {
    w13: Hi2V7SliceSpec,
    w2: Hi2V7SliceSpec,
};

pub const Hi2V7SliceRel = struct {
    n_words: u32,
    blk_k: u32,
    k_out: u16,
    uniform_cid: u8,
    tile_order: u8,
    col_seed: u32,
    row_seed: u32,
    w4nl_lut_words: [4]u32,
    outer_svh_post_unrot: bool,
    codes_rel: u64,
    codes_len: usize,
    row_scale_rel: u64,
    row_scale_len: usize,
    qad_scale_mult_rel: u64,
    qad_scale_mult_len: usize,
    post_unrot_scale_rel: u64,
    post_unrot_scale_len: usize,
    exp_u4_rel: u64,
    exp_u4_len: usize,
    out_idx_rel: u64,
    out_idx_len: usize,
    out_w_rel: u64,
    out_w_len: usize,
    out_scale_rel: u64,
    out_scale_len: usize,
    draft_scale_rel: u64,
    draft_scale_len: usize,
    draft_zp_rel: u64,
    draft_zp_len: usize,
    inv_col_scale_rel: u64,
    inv_col_scale_len: usize,
    fixed_row_scale_va: u64 = 0,
    fixed_qad_scale_mult_va: u64 = 0,
    fixed_post_unrot_scale_va: u64 = 0,
    fixed_exp_u4_va: u64 = 0,
    fixed_out_idx_va: u64 = 0,
    fixed_out_w_va: u64 = 0,
    fixed_out_scale_va: u64 = 0,
    fixed_draft_scale_va: u64 = 0,
    fixed_draft_zp_va: u64 = 0,
    fixed_inv_col_scale_va: u64 = 0,
};

fn hi2V7ValidateRotOut(rot_out: u16, rows: u32, k_out: u16, outer_svh: bool, uniform_cid: u8) !void {
    if (rot_out == 1) return;
    if (rot_out == 128 and (rows % 128) == 0 and k_out == 0) {
        if (outer_svh and uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID) return error.UnsupportedHi2V7Rotation;
        return;
    }
    return error.UnsupportedHi2V7Rotation;
}

fn hi2V7ResolveVa(fixed_va: u64, rel: u64, len: usize, slot_va: u64) u64 {
    if (fixed_va != 0) return fixed_va;
    if (len > 0) return slot_va + rel;
    return 0;
}

pub fn hi2V7LayoutFromHeader(
    hdr: *const hi2_v7.Hi2V7BlobHeader,
    w4nl_lut: ?[16]i8,
    qad_scale_mult_len: usize,
    draft_scale_len: usize,
    draft_zp_len: usize,
    inv_col_scale_len: usize,
) !Hi2V7SliceLayout {
    _ = try hi2_v7.validateBlobHeader(hdr);
    if (hdr.num_slices != 1) return error.UnsupportedHi2V7Slices;
    const rows: usize = hdr.r_slice;
    const cols: usize = hdr.k_pad;
    const outer_svh = (hdr.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0;
    try hi2V7ValidateRotOut(hdr.rot_out, hdr.r_slice, hdr.k_out, outer_svh, hdr.uniform_cid);

    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    const expected_words = n_rt * n_kt * @as(usize, hdr.n_words);
    if (hdr.total_words != expected_words) return error.InvalidHi2V7TotalWords;

    const exp_u4_len: usize = if ((hdr.flags & hi2_v7.BLOB_FLAG_HAS_MICRO_EXP_U4) != 0 or hdr.blk_k > 0) blk_exp: {
        if (hdr.blk_k == 0) return error.InvalidMicroExpShape;
        break :blk_exp rows * (cols / hdr.blk_k) / 2;
    } else 0;
    const has_out = ((hdr.flags & hi2_v7.BLOB_FLAG_HAS_OUTLIER_STRIP) != 0 or hdr.k_out > 0);
    const k_out: usize = hdr.k_out;
    if (has_out and k_out == 0) return error.InvalidOutlierStripShape;
    if (qad_scale_mult_len != 0 and qad_scale_mult_len != rows * @sizeOf(f32)) return error.UnexpectedShape;
    if (inv_col_scale_len != 0 and inv_col_scale_len != cols * @sizeOf(u16)) return error.UnexpectedShape;
    if (hdr.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID) {
        if ((cols % hi2_v7.DRAFT_U2_GROUP_SIZE) != 0) return error.InvalidDraftU2Params;
        const want_len = rows * (cols / hi2_v7.DRAFT_U2_GROUP_SIZE) * @sizeOf(u16);
        if (draft_scale_len != want_len or draft_zp_len != want_len) return error.InvalidDraftU2Params;
    } else if (draft_scale_len != 0 or draft_zp_len != 0) {
        return error.UnexpectedDraftU2Params;
    }

    var flags = hdr.flags;
    if (qad_scale_mult_len > 0) {
        flags |= abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
    } else {
        flags &= ~abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
    }

    return .{
        .rows = hdr.r_slice,
        .cols = hdr.k_pad,
        .n_words = hdr.n_words,
        .flags = flags,
        .blk_k = hdr.blk_k,
        .rot_in = hdr.rot_in,
        .rot_out = hdr.rot_out,
        .k_out = hdr.k_out,
        .uniform_cid = hdr.uniform_cid,
        .tile_order = hdr.tile_order,
        .col_seed = hdr.col_seed,
        .row_seed = hdr.row_seed,
        .col_off = hdr.col_off,
        .row_off = hdr.row_off,
        .w4nl_lut_words = hi2_v7.packLut16Words(w4nl_lut orelse hi2_v7.DEFAULT_W4NL_LUT),
        .codes_len = expected_words * @sizeOf(u32),
        .row_scale_len = rows * @sizeOf(f32),
        .qad_scale_mult_len = qad_scale_mult_len,
        .exp_u4_len = exp_u4_len,
        .out_idx_len = if (has_out) k_out * @sizeOf(u16) else 0,
        .out_w_len = if (has_out) rows * k_out * @sizeOf(i8) else 0,
        .out_scale_len = if (has_out) rows * @sizeOf(u16) else 0,
        .draft_scale_len = draft_scale_len,
        .draft_zp_len = draft_zp_len,
        .inv_col_scale_len = inv_col_scale_len,
    };
}

pub fn computeHi2V7ExpertSlabBytes(ex: Hi2V7ExpertLayout) !usize {
    return computeExpertSlabBytesFor(Hi2V7ExpertLayout, SliceRelMeta.parseHi2V7, ex);
}

pub fn computeHi2V7LayerPageBytes(experts: []const Hi2V7ExpertLayout) !usize {
    return computeLayerPageBytesFor(Hi2V7ExpertLayout, SliceRelMeta.parseHi2V7, experts);
}

var spill_tmp_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

/// Opaque token connecting `beginPrepareLayerExpertsEx` and `finishPrepareLayerExperts`
/// so multi-rank TP setups can launch all ranks' SDMA transfers concurrently before waiting.
pub const PrepareHandle = struct {
    layer_idx: usize,
    n_pin: usize,
    has_desc_writes: bool = false,
    last_write: ?LastDescWrite = null,
};

fn prefillBlitBytes(layers: usize, experts: usize) !usize {
    const count = try std.math.mul(usize, layers, experts);
    return std.math.mul(usize, count, @sizeOf(abi.Hix2BlitDesc));
}

/// Generic 3-tier MoE Expert Weight Pager (VRAM slot pool <-> Pinned Host RAM <-> Disk)
/// built on `VirtualPagePool` + `vpage.allocateLayerSlots` knapsack allocation.
pub fn ExpertPager(comptime Format: type) type {
    return struct {
        const Self = @This();

        pub const LayerPool = struct {
            pool: vpage.VirtualPagePool,
            metas: []Format.ExpertMeta = &.{},
            cached_slot_va: []u64,
            prefill_desc_ids: []u32 = &.{},
            active_slot_va: []u64,
            outlier_vas: []u64,
            tables: Format.DescTables = .{},
            pinned_eids: std.ArrayList(u32) = .empty,
            prefetched_eids: std.ArrayList(u32) = .empty,
            page_bytes: usize = 0,
            min_slots: usize = 1,
            miss_ema_q8: u32 = 0,
            hit_ema_q8: u32 = 0,
        };

        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        dev_idx: u32,
        num_layers: usize,
        num_experts: usize,
        layers: []LayerPool,
        shared_vram_buf: ?hal.GpuBuf = null,
        shared_emu_slab: ?[]u8 = null,
        shared_slot_stride: usize = 0,
        outlier_vram_buf: ?hal.GpuBuf = null,
        outlier_slot_sizes: ?[]usize = null,
        outlier_emu_slab: ?[]u8 = null,
        stage_slab_buf: []align(vpage.DISK_ALIGN) u8 = &.{},
        rebalance_interval: u32 = 32,
        rebalance_step_ctr: u32 = 0,
        lookahead_stage_disk: bool = true,
        non_inclusive: bool = true,
        ssd_store: ?*ssd_expert_store.SsdExpertStore = null,
        disk_fd: ?util.common.Fd = null,
        owns_disk_fd: bool = false,
        owned_disk_path_z: ?[:0]u8 = null,
        disk_next_off: u64 = 0,
        lookahead_hits: u64 = 0,
        lookahead_prefetches: u64 = 0,
        cpu_cold_evals: u64 = 0,
        rebalances: u64 = 0,
        dual_stage_cap: usize = 0,
        dual_stage_base_va: [2]u64 = .{ 0, 0 },
        dual_stage_vram_buf: ?hal.GpuBuf = null,
        dual_stage_blit_buf: ?hal.GpuBuf = null,
        dual_stage_ready_sig: [2]?hal.Signal = .{ null, null },
        dual_stage_free_sig: [2]?hal.Signal = .{ null, null },
        dual_stage_last_write: [2]?LastDescWrite = .{ null, null },
        dual_stage_active_layer: [2]?usize = .{ null, null },
        dual_stage_resident: u64 = 0,
        dual_stage_staged: u64 = 0,
        dual_stage_bytes_h2d: u64 = 0,
        dual_stage_sdma_transfers: u64 = 0,
        dual_stage_sdma_segs: std.ArrayList(hal.SdmaCopySeg) = .empty,
        dual_stage_blit_descs: std.ArrayList(abi.Hix2BlitDesc) = .empty,
        dual_stage_perm_eids: std.ArrayList(u32) = .empty,
        dual_stage_sigs_to_free: std.ArrayList(hal.Signal) = .empty,

        const StagedLayoutPlan = struct {
            eff_pb: []usize,
            vram_slots_per_layer: []usize,
            ram_slots_per_layer: []usize,
            normal_exp_per_layer: []usize,
            outlier_offs: ?[]u64 = null,
            outlier_total_bytes: usize = 0,
            total_vram_slots: usize,
            min_floor: usize,
            min_pb: usize,
            max_pb: usize,
            use_shared: bool,
            need_disk: bool,
            use_ssd_store: bool,

            fn deinit(self: *const StagedLayoutPlan, allocator: std.mem.Allocator) void {
                allocator.free(self.eff_pb);
                allocator.free(self.vram_slots_per_layer);
                allocator.free(self.ram_slots_per_layer);
                allocator.free(self.normal_exp_per_layer);
                if (self.outlier_offs) |oo| allocator.free(oo);
            }
        };

        fn planOutliers(
            allocator: std.mem.Allocator,
            n_layers: usize,
            n_exp: usize,
            eff_pb: []usize,
            cfg: MoeOffloadConfig,
        ) !struct { offs: ?[]u64, total_bytes: usize, normal_exp: []usize } {
            const normal_exp = try allocator.alloc(usize, n_layers);
            errdefer allocator.free(normal_exp);
            @memset(normal_exp, n_exp);

            // Reuse the existing permanent slab for exact-size, preselected experts.
            if (cfg.fixed_resident_prefix_bytes) |layers| {
                if (layers.len != n_layers or cfg.vram_slots_per_layer != 1 or cfg.shared_vram_slab or
                    !cfg.resolveNonInclusive() or cfg.disk_path != null or cfg.resolveSsdOffload())
                {
                    return error.InvalidArgs;
                }
                const offs = try allocator.alloc(u64, try std.math.mul(usize, n_layers, n_exp));
                errdefer allocator.free(offs);
                @memset(offs, std.math.maxInt(u64));
                var total_bytes: usize = 0;
                for (layers, 0..) |sizes, l| {
                    if (sizes.len == 0 or sizes.len >= n_exp) return error.InvalidArgs;
                    normal_exp[l] = n_exp - sizes.len;
                    for (sizes, 0..) |bytes, e| {
                        if (bytes == 0 or bytes % 256 != 0 or bytes > eff_pb[l]) return error.InvalidArgs;
                        offs[l * n_exp + e] = total_bytes;
                        total_bytes = try std.math.add(usize, total_bytes, bytes);
                    }
                }
                return .{ .offs = offs, .total_bytes = total_bytes, .normal_exp = normal_exp };
            }

            const ebl = cfg.expert_bytes_per_layer orelse return .{ .offs = null, .total_bytes = 0, .normal_exp = normal_exp };
            if (ebl.len != n_layers or cfg.vram_slots_per_layer > 0 or cfg.vram_slots_total > 0 or cfg.vram_budget_mb == 0 or n_exp < 16) {
                return .{ .offs = null, .total_bytes = 0, .normal_exp = normal_exp };
            }
            const budget_bytes = cfg.vram_budget_mb * 1024 * 1024;
            const total_exps = n_layers * n_exp;
            const use_ssd_store = cfg.resolveSsdOffload();
            const min_floor = @min(n_exp, @max(@as(usize, 1), cfg.min_slots_per_layer));

            var raw_max_pb: usize = 256;
            const sorted = try allocator.alloc(usize, total_exps);
            defer allocator.free(sorted);
            var si: usize = 0;
            for (0..n_layers) |l| {
                if (ebl[l].len != n_exp) return error.LengthMismatch;
                for (0..n_exp) |e| {
                    const eb_al = std.mem.alignForward(usize, @max(@as(usize, 256), ebl[l][e]), 256);
                    const eb_eff = if (use_ssd_store) vpage.alignDiskSize(eb_al) else eb_al;
                    sorted[si] = eb_eff;
                    raw_max_pb = @max(raw_max_pb, eb_eff);
                    si += 1;
                }
            }
            std.mem.sort(usize, sorted, {}, std.sort.asc(usize));

            const slots_before = budget_bytes / raw_max_pb;
            const ds_before = slots_before < total_exps and slots_before > 2 * n_exp and
                n_layers >= 4 and ((slots_before - 2 * n_exp) / (n_layers - 2)) >= min_floor + 4;

            var best_pb: usize = 0;
            var best_out_bytes: usize = 0;
            var best_score: usize = 0;
            var best_unlocks_ds = false;
            const pcts = [_]usize{ 75, 85, 90, 92, 94, 95, 96, 97, 98, 99 };
            for (pcts) |pct| {
                const cand_pb = sorted[(total_exps * pct) / 100];
                if (cand_pb >= raw_max_pb) continue;

                var out_bytes: usize = 0;
                var out_cnt: usize = 0;
                var min_norm_l: usize = n_exp;
                for (0..n_layers) |l| {
                    var norm_l: usize = 0;
                    for (0..n_exp) |e| {
                        const eb_al = std.mem.alignForward(usize, @max(@as(usize, 256), ebl[l][e]), 256);
                        const eb_eff = if (use_ssd_store) vpage.alignDiskSize(eb_al) else eb_al;
                        if (eb_eff > cand_pb) {
                            out_bytes += eb_al;
                            out_cnt += 1;
                        } else {
                            norm_l += 1;
                        }
                    }
                    min_norm_l = @min(min_norm_l, norm_l);
                }
                if (out_cnt == 0 or out_bytes == 0) continue;
                if (out_bytes > (budget_bytes * 45) / 100) continue;
                if (min_norm_l == 0) continue;
                const rem_budget = budget_bytes - out_bytes;
                const total_norm = total_exps - out_cnt;
                const slots_after = rem_budget / cand_pb;
                if (slots_after < n_layers * @min(min_floor, min_norm_l)) continue;

                const ds_after = slots_after < total_norm and slots_after > 2 * n_exp and
                    n_layers >= 4 and ((slots_after - 2 * n_exp) / (n_layers - 2)) >= min_floor + 4;
                const unlocks_ds = ds_after and !ds_before;
                const score = slots_after + out_cnt;
                if (!unlocks_ds and score <= slots_before + n_layers) continue;
                if (best_pb == 0 or (unlocks_ds and !best_unlocks_ds) or (unlocks_ds == best_unlocks_ds and score > best_score)) {
                    best_pb = cand_pb;
                    best_out_bytes = out_bytes;
                    best_score = score;
                    best_unlocks_ds = unlocks_ds;
                }
            }

            if (best_pb == 0) return .{ .offs = null, .total_bytes = 0, .normal_exp = normal_exp };

            const offs = try allocator.alloc(u64, total_exps);
            errdefer allocator.free(offs);
            @memset(offs, std.math.maxInt(u64));
            var cur_off: usize = 0;
            for (0..n_layers) |l| {
                var norm_pb_l: usize = 256;
                var norm_cnt_l: usize = 0;
                for (0..n_exp) |e| {
                    const eb_al = std.mem.alignForward(usize, @max(@as(usize, 256), ebl[l][e]), 256);
                    const eb_eff = if (use_ssd_store) vpage.alignDiskSize(eb_al) else eb_al;
                    if (eb_eff > best_pb) {
                        offs[l * n_exp + e] = @intCast(cur_off);
                        cur_off += eb_al;
                    } else {
                        norm_pb_l = @max(norm_pb_l, eb_eff);
                        norm_cnt_l += 1;
                    }
                }
                normal_exp[l] = norm_cnt_l;
                eff_pb[l] = norm_pb_l;
            }
            return .{ .offs = offs, .total_bytes = cur_off, .normal_exp = normal_exp };
        }

        fn planStagedLayout(
            allocator: std.mem.Allocator,
            n_layers: usize,
            n_exp: usize,
            page_bytes_per_layer: []const usize,
            cfg: MoeOffloadConfig,
        ) !StagedLayoutPlan {
            if (n_layers == 0 or n_exp == 0 or page_bytes_per_layer.len != n_layers) return error.InvalidArgs;
            const use_ssd_store = cfg.resolveSsdOffload();
            const eff_pb = try allocator.alloc(usize, n_layers);
            errdefer allocator.free(eff_pb);
            for (0..n_layers) |l| {
                eff_pb[l] = if (use_ssd_store) vpage.alignDiskSize(page_bytes_per_layer[l]) else page_bytes_per_layer[l];
            }
            const out_plan = try planOutliers(allocator, n_layers, n_exp, eff_pb, cfg);
            const normal_exp = out_plan.normal_exp;
            errdefer allocator.free(normal_exp);
            const outlier_offs = out_plan.offs;
            errdefer if (outlier_offs) |oo| allocator.free(oo);
            const outlier_total_bytes = out_plan.total_bytes;

            // Compute non-uniform VRAM slot allocation via `vpage.allocateLayerSlots`.
            const min_floor = @min(n_exp, @max(@as(usize, 1), cfg.min_slots_per_layer));
            const vram_slots_per_layer = try allocator.alloc(usize, n_layers);
            errdefer allocator.free(vram_slots_per_layer);
            var total_vram_slots: usize = 0;
            const vram_budget_rem_mb: usize = if (outlier_total_bytes > 0)
                (cfg.vram_budget_mb * 1024 * 1024 -| outlier_total_bytes) / (1024 * 1024)
            else
                cfg.vram_budget_mb;
            if (cfg.vram_slots_per_layer > 0) {
                const per = @min(n_exp, @max(min_floor, cfg.vram_slots_per_layer));
                @memset(vram_slots_per_layer, per);
                total_vram_slots = per * n_layers;
            } else {
                var pb_sum: usize = 0;
                for (eff_pb) |pb| pb_sum += pb;
                const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
                const budget_bytes = cfg.vram_budget_mb * 1024 * 1024 -| outlier_total_bytes;
                const raw_total_slots = if (cfg.vram_slots_total > 0)
                    @max(n_layers * min_floor, cfg.vram_slots_total)
                else
                    @max(n_layers * min_floor, budget_bytes / avg_pb);
                const bonus_budget = raw_total_slots -| (n_layers * min_floor);

                const bonus_caps = try allocator.alloc(usize, n_layers);
                defer allocator.free(bonus_caps);
                const bonus_out = try allocator.alloc(usize, n_layers);
                defer allocator.free(bonus_out);
                const default_weights = try allocator.alloc(f32, n_layers);
                defer allocator.free(default_weights);
                for (0..n_layers) |l| {
                    const nl = normal_exp[l];
                    bonus_caps[l] = nl -| @min(nl, min_floor);
                    default_weights[l] = 1.0;
                }
                const weights = if (cfg.layer_weights) |lw| blk: {
                    if (lw.len != n_layers) return error.LengthMismatch;
                    break :blk lw;
                } else default_weights;

                vpage.allocateLayerSlots(bonus_budget, weights, bonus_caps, bonus_out);

                // Cap distributed bonus slots so sum(slots[l] * pb[l]) stays within byte budget
                // (including uneven-layer per-layer fallback) while preserving the min_floor.
                if (cfg.vram_slots_total == 0 and cfg.vram_budget_mb > 0) {
                    var cur_bytes: u64 = 0;
                    for (0..n_layers) |l| {
                        const floor_l = @min(normal_exp[l], min_floor);
                        cur_bytes +|= @as(u64, floor_l + bonus_out[l]) * @as(u64, eff_pb[l]);
                    }
                    const cap_bytes: u64 = @as(u64, budget_bytes);
                    while (cur_bytes > cap_bytes) {
                        var trim_l: ?usize = null;
                        var best_score: f64 = -1.0;
                        for (0..n_layers) |l| {
                            if (bonus_out[l] == 0) continue;
                            const lw: f64 = if (weights[l] > 0.0) @floatCast(weights[l]) else 1.0e-6;
                            const score = @as(f64, @floatFromInt(bonus_out[l])) / lw;
                            if (trim_l == null or score > best_score or
                                (score == best_score and eff_pb[l] > eff_pb[trim_l.?]))
                            {
                                trim_l = l;
                                best_score = score;
                            }
                        }
                        const tl = trim_l orelse break;
                        bonus_out[tl] -= 1;
                        cur_bytes -|= @as(u64, eff_pb[tl]);
                    }
                }

                for (0..n_layers) |l| {
                    const floor_l = @min(normal_exp[l], min_floor);
                    vram_slots_per_layer[l] = floor_l + bonus_out[l];
                    total_vram_slots += vram_slots_per_layer[l];
                }
            }

            // Shared global VRAM slab enables dynamic zero-copy slot migration across layers.
            var min_pb: usize = std.math.maxInt(usize);
            var max_pb: usize = 0;
            for (eff_pb) |pb| {
                min_pb = @min(min_pb, pb);
                max_pb = @max(max_pb, pb);
            }
            const budget_limit = if (cfg.vram_slots_total > 0)
                total_vram_slots * max_pb
            else if (cfg.vram_budget_mb > 0)
                vram_budget_rem_mb * 1024 * 1024
            else
                std.math.maxInt(usize);
            if (cfg.shared_vram_slab and cfg.vram_slots_per_layer == 0 and cfg.vram_slots_total == 0 and cfg.vram_budget_mb > 0 and min_pb != max_pb and total_vram_slots * max_pb > budget_limit) {
                var max_norm_exp: usize = 0;
                for (normal_exp) |nl| max_norm_exp = @max(max_norm_exp, nl);
                const max_shared_slots = budget_limit / max_pb;
                if (max_shared_slots >= 2 * max_norm_exp + n_layers * (min_floor + 4)) {
                    while (total_vram_slots > max_shared_slots) {
                        var trim_l: ?usize = null;
                        var best_excess: usize = 0;
                        for (0..n_layers) |l| {
                            const floor_l = @min(normal_exp[l], min_floor);
                            const excess = vram_slots_per_layer[l] -| floor_l;
                            if (excess > best_excess) {
                                best_excess = excess;
                                trim_l = l;
                            }
                        }
                        const tl = trim_l orelse break;
                        vram_slots_per_layer[tl] -= 1;
                        total_vram_slots -= 1;
                    }
                }
            }
            const use_shared = cfg.shared_vram_slab and cfg.vram_slots_per_layer == 0 and
                (min_pb == max_pb or total_vram_slots * max_pb <= budget_limit);

            // Determine per-layer RAM slots & whether 3-tier Disk backing is needed.
            const non_inclusive = cfg.resolveNonInclusive();
            const ram_slots_per_layer = try allocator.alloc(usize, n_layers);
            errdefer allocator.free(ram_slots_per_layer);
            var need_disk = false;
            if (cfg.ram_slots_per_layer > 0) {
                for (0..n_layers) |l| {
                    const nl = normal_exp[l];
                    ram_slots_per_layer[l] = @min(nl, cfg.ram_slots_per_layer);
                    const total_cap = if (non_inclusive) vram_slots_per_layer[l] + ram_slots_per_layer[l] else ram_slots_per_layer[l];
                    if (total_cap < nl) need_disk = true;
                }
            } else if (cfg.ram_budget_mb > 0) {
                const ram_budget_bytes = cfg.ram_budget_mb * 1024 * 1024;
                if (non_inclusive) {
                    const cold_exp_bytes = computeColdExpBytesForPlan(n_layers, normal_exp, eff_pb, vram_slots_per_layer, use_shared, max_pb, true);
                    var rebal_exp_bytes: usize = 0;
                    var pb_sum: usize = 0;
                    for (0..n_layers) |l| {
                        const slot_pb = if (use_shared) max_pb else eff_pb[l];
                        const min_s = @min(normal_exp[l], @max(min_floor, (vram_slots_per_layer[l] * 92) / 100));
                        pb_sum += slot_pb;
                        rebal_exp_bytes += (normal_exp[l] -| (if (use_shared) min_s else vram_slots_per_layer[l])) * slot_pb;
                    }
                    if (ram_budget_bytes < cold_exp_bytes) {
                        need_disk = true;
                        const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
                        const per_l = @max(@as(usize, 1), (ram_budget_bytes / avg_pb) / n_layers);
                        for (0..n_layers) |l| {
                            const cold_cap = normal_exp[l] -| vram_slots_per_layer[l];
                            ram_slots_per_layer[l] = if (cold_cap == 0) 0 else @min(cold_cap, per_l);
                        }
                    } else {
                        const use_rebal_headroom = use_shared and (ram_budget_bytes >= rebal_exp_bytes);
                        for (0..n_layers) |l| {
                            const min_s = @min(normal_exp[l], @max(min_floor, (vram_slots_per_layer[l] * 92) / 100));
                            const keep_in_vram = if (use_rebal_headroom) min_s else vram_slots_per_layer[l];
                            ram_slots_per_layer[l] = normal_exp[l] -| keep_in_vram;
                        }
                    }
                } else {
                    const total_exp_bytes = computeColdExpBytesForPlan(n_layers, normal_exp, eff_pb, vram_slots_per_layer, use_shared, max_pb, false);
                    if (ram_budget_bytes < total_exp_bytes) {
                        need_disk = true;
                        var pb_sum: usize = 0;
                        for (eff_pb) |pb| pb_sum += pb;
                        const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
                        const per_l = @max(@as(usize, 1), (ram_budget_bytes / avg_pb) / n_layers);
                        for (0..n_layers) |l| {
                            ram_slots_per_layer[l] = @min(normal_exp[l], @max(per_l, @min(normal_exp[l], vram_slots_per_layer[l])));
                        }
                    } else {
                        @memset(ram_slots_per_layer, 0);
                        for (0..n_layers) |l| ram_slots_per_layer[l] = normal_exp[l];
                    }
                }
            } else if (non_inclusive) {
                for (0..n_layers) |l| {
                    const min_s = @min(normal_exp[l], @max(min_floor, (vram_slots_per_layer[l] * 92) / 100));
                    const keep_in_vram = if (use_shared) min_s else vram_slots_per_layer[l];
                    ram_slots_per_layer[l] = normal_exp[l] -| keep_in_vram;
                }
            } else {
                for (0..n_layers) |l| ram_slots_per_layer[l] = normal_exp[l];
            }

            return .{
                .eff_pb = eff_pb,
                .vram_slots_per_layer = vram_slots_per_layer,
                .ram_slots_per_layer = ram_slots_per_layer,
                .normal_exp_per_layer = normal_exp,
                .outlier_offs = outlier_offs,
                .outlier_total_bytes = outlier_total_bytes,
                .total_vram_slots = total_vram_slots,
                .min_floor = min_floor,
                .min_pb = min_pb,
                .max_pb = max_pb,
                .use_shared = use_shared,
                .need_disk = need_disk,
                .use_ssd_store = use_ssd_store,
            };
        }

        /// Returns the host RAM bytes that `initStaged` will allocate for `cfg`.
        fn computeColdExpBytesForPlan(
            n_layers: usize,
            normal_exp_per_layer: []const usize,
            page_bytes_per_layer: []const usize,
            vram_slots_per_layer: []const usize,
            use_shared: bool,
            max_pb: usize,
            non_inclusive: bool,
        ) u64 {
            var total: u64 = 0;
            for (0..n_layers) |l| {
                const slot_pb: u64 = if (non_inclusive and use_shared) max_pb else page_bytes_per_layer[l];
                const cold_slots: u64 = if (non_inclusive) (normal_exp_per_layer[l] -| vram_slots_per_layer[l]) else normal_exp_per_layer[l];
                total +|= cold_slots * slot_pb;
            }
            return total;
        }

        /// Minimum cold-expert host RAM bytes required to avoid disk spill (`need_disk == false`)
        /// under `planStagedLayout`'s actual per-layer page sizes and VRAM slot allocation.
        pub fn computeColdRamNoSpillBytes(
            allocator: std.mem.Allocator,
            n_layers: usize,
            n_exp: usize,
            page_bytes_per_layer: []const usize,
            cfg: MoeOffloadConfig,
        ) !u64 {
            const plan = try planStagedLayout(allocator, n_layers, n_exp, page_bytes_per_layer, cfg);
            defer plan.deinit(allocator);
            return computeColdExpBytesForPlan(
                n_layers,
                plan.normal_exp_per_layer,
                plan.eff_pb,
                plan.vram_slots_per_layer,
                plan.use_shared,
                plan.max_pb,
                cfg.resolveNonInclusive(),
            );
        }

        pub fn computePlannedRamBytes(
            allocator: std.mem.Allocator,
            n_layers: usize,
            n_exp: usize,
            page_bytes_per_layer: []const usize,
            cfg: MoeOffloadConfig,
        ) !u64 {
            const plan = try planStagedLayout(allocator, n_layers, n_exp, page_bytes_per_layer, cfg);
            defer plan.deinit(allocator);
            var total: u64 = 0;
            for (0..n_layers) |l| {
                const pb: u64 = if (plan.use_shared) plan.max_pb else plan.eff_pb[l];
                total +|= @as(u64, plan.ram_slots_per_layer[l]) * pb;
            }
            if (plan.need_disk or cfg.disk_path != null or plan.use_ssd_store) {
                const stage_batch = @min(n_exp, 16);
                total +|= @as(u64, stage_batch) * @as(u64, plan.max_pb);
            }
            return total;
        }

        pub fn initStaged(
            allocator: std.mem.Allocator,
            device: ?hal.DeviceHAL,
            q_copy: ?hal.QueueHandle,
            n_layers: usize,
            n_exp: usize,
            page_bytes_per_layer: []const usize,
            cfg: MoeOffloadConfig,
        ) !Self {
            if (device) |dev| {
                if (q_copy == null and !dev.sdmaSupported(cfg.dev_idx, .prefetch)) return error.InvalidGpu;
            }
            const plan = try planStagedLayout(allocator, n_layers, n_exp, page_bytes_per_layer, cfg);
            defer plan.deinit(allocator);

            const min_floor = plan.min_floor;
            const vram_slots_per_layer = plan.vram_slots_per_layer;
            const total_vram_slots = plan.total_vram_slots;
            const max_pb = plan.max_pb;
            const use_shared = plan.use_shared;
            const ram_slots_per_layer = plan.ram_slots_per_layer;
            const need_disk = plan.need_disk;
            const non_inclusive = cfg.resolveNonInclusive();
            const outlier_slot_sizes: ?[]usize = if (cfg.fixed_resident_prefix_bytes) |prefixes| sizes: {
                const sizes = try allocator.alloc(usize, try std.math.mul(usize, n_layers, n_exp));
                @memset(sizes, 0);
                for (prefixes, 0..) |prefix, l| @memcpy(sizes[l * n_exp ..][0..prefix.len], prefix);
                break :sizes sizes;
            } else null;
            errdefer if (outlier_slot_sizes) |sizes| allocator.free(sizes);

            var ssd_store_opt: ?*ssd_expert_store.SsdExpertStore = null;
            var disk_fd_opt: ?util.common.Fd = null;
            var owns_disk_fd = false;
            var path_z_opt: ?[:0]u8 = null;
            errdefer {
                if (owns_disk_fd) {
                    if (disk_fd_opt) |fd| util.common.closeFd(fd);
                }
                if (path_z_opt) |pz| {
                    util.common.unlinkZ(pz.ptr);
                    allocator.free(pz);
                }
                if (ssd_store_opt) |ss| {
                    ss.deinit();
                    allocator.destroy(ss);
                }
            }
            if (plan.use_ssd_store) {
                const ss_ptr = try allocator.create(ssd_expert_store.SsdExpertStore);
                errdefer allocator.destroy(ss_ptr);
                ss_ptr.* = try ssd_expert_store.SsdExpertStore.create(allocator, .{
                    .dir = cfg.ssd_cache_dir orelse "/tmp",
                    .num_layers = n_layers,
                    .num_experts = n_exp,
                    .slot_stride_bytes = max_pb,
                    .unlink_on_deinit = true,
                    .probe_p2pdma = true,
                });
                ssd_store_opt = ss_ptr;
                disk_fd_opt = ss_ptr.fd;
            } else if (need_disk or cfg.disk_path != null) {
                const pz = if (cfg.disk_path) |dp|
                    try allocator.allocSentinel(u8, dp.len, 0)
                else blk: {
                    const pid = util.common.getPid();
                    const seq = spill_tmp_seq.fetchAdd(1, .monotonic);
                    break :blk try std.fmt.allocPrintSentinel(allocator, Format.tmp_fmt, .{ pid, seq }, 0);
                };
                errdefer if (path_z_opt == null) allocator.free(pz);
                if (cfg.disk_path) |dp| @memcpy(pz, dp);
                disk_fd_opt = try util.common.openFd(pz.ptr, .rdwr_creat_excl_nofollow, 0o600);
                owns_disk_fd = true;
                path_z_opt = pz;
            }

            var dual_stage_cap: usize = 0;
            var perm_total_slots: usize = total_vram_slots;
            var total_norm_exps: usize = 0;
            var max_norm_exp: usize = 0;
            for (plan.normal_exp_per_layer) |nl| {
                total_norm_exps += nl;
                max_norm_exp = @max(max_norm_exp, nl);
            }
            const can_dual_stage = (@hasDecl(Format, "supports_prefill_dual_stage") and Format.supports_prefill_dual_stage) and
                use_shared and device != null and
                cfg.layer_weights == null and cfg.vram_slots_per_layer == 0 and
                !need_disk and disk_fd_opt == null and n_layers >= 4 and
                total_vram_slots < total_norm_exps and total_vram_slots > 2 * max_norm_exp;
            if (can_dual_stage) {
                const perm_s = (total_vram_slots - 2 * max_norm_exp) / (n_layers - 2);
                const rem_s = (total_vram_slots - 2 * max_norm_exp) % (n_layers - 2);
                const cand_perm_total = n_layers * perm_s + rem_s;
                const cold_total = total_norm_exps -| cand_perm_total;
                const ram_ok = !non_inclusive or cfg.ram_budget_mb == 0 or
                    (@as(u64, cfg.ram_budget_mb) * 1024 * 1024 >= @as(u64, cold_total) * max_pb);
                if (perm_s >= min_floor + 4 and perm_s < max_norm_exp and ram_ok) {
                    dual_stage_cap = max_norm_exp - perm_s;
                    perm_total_slots = cand_perm_total;
                    for (0..n_layers) |l| {
                        vram_slots_per_layer[l] = @min(plan.normal_exp_per_layer[l], perm_s + (if (l < rem_s) @as(usize, 1) else 0));
                        if (non_inclusive) {
                            const perm_ram_need = plan.normal_exp_per_layer[l] -| vram_slots_per_layer[l];
                            if (ram_slots_per_layer[l] < perm_ram_need) {
                                ram_slots_per_layer[l] = perm_ram_need;
                            } else if (cfg.ram_budget_mb == 0) {
                                ram_slots_per_layer[l] = @min(plan.normal_exp_per_layer[l], @max(ram_slots_per_layer[l], perm_ram_need + min_floor));
                            }
                        }
                    }
                }
            }

            var outlier_vram_buf: ?hal.GpuBuf = null;
            var outlier_emu_slab: ?[]u8 = null;
            var outlier_base_va: u64 = 0;
            errdefer {
                if (outlier_vram_buf) |ob| device.?.freeMem(ob);
                if (outlier_emu_slab) |oe| allocator.free(oe);
            }
            if (plan.outlier_total_bytes > 0) {
                if (device) |dev| {
                    outlier_vram_buf = try dev.allocMem(cfg.dev_idx, plan.outlier_total_bytes, cfg.vram_kind);
                    outlier_base_va = outlier_vram_buf.?.va;
                } else {
                    outlier_emu_slab = try allocator.alloc(u8, plan.outlier_total_bytes);
                    @memset(outlier_emu_slab.?, 0);
                    outlier_base_va = @intFromPtr(outlier_emu_slab.?.ptr);
                }
            }

            var shared_vram_buf: ?hal.GpuBuf = null;
            var shared_emu_slab: ?[]u8 = null;
            var shared_vas: []u64 = &.{};
            var dual_stage_base_va: [2]u64 = .{ 0, 0 };
            var dual_stage_blit_buf: ?hal.GpuBuf = null;
            defer if (shared_vas.len > 0) allocator.free(shared_vas);
            errdefer {
                if (dual_stage_blit_buf) |db| device.?.freeMem(db);
                if (shared_vram_buf) |vb| device.?.freeMem(vb);
                if (shared_emu_slab) |es| allocator.free(es);
            }
            if (use_shared) {
                const total_bytes = total_vram_slots * max_pb;
                const base_va: u64 = if (device) |dev| blk: {
                    shared_vram_buf = try dev.allocMem(cfg.dev_idx, total_bytes, cfg.vram_kind);
                    break :blk shared_vram_buf.?.va;
                } else blk: {
                    shared_emu_slab = try allocator.alloc(u8, total_bytes);
                    @memset(shared_emu_slab.?, 0);
                    break :blk @intFromPtr(shared_emu_slab.?.ptr);
                };
                shared_vas = try allocator.alloc(u64, total_vram_slots);
                for (0..total_vram_slots) |s| {
                    shared_vas[s] = base_va + @as(u64, s) * max_pb;
                }
                if (dual_stage_cap > 0) {
                    dual_stage_base_va[0] = base_va + @as(u64, perm_total_slots) * max_pb;
                    dual_stage_base_va[1] = dual_stage_base_va[0] + @as(u64, dual_stage_cap) * max_pb;
                    dual_stage_blit_buf = try device.?.allocMem(cfg.dev_idx, try prefillBlitBytes(n_layers, n_exp), .host_pinned);
                }
            }

            var max_slab_stage: usize = if (use_shared) max_pb else 256;
            if (!use_shared) {
                for (plan.eff_pb) |epb| max_slab_stage = @max(max_slab_stage, epb);
            }
            const stage_batch = @min(n_exp, 16);
            const stage_slab_buf: []align(vpage.DISK_ALIGN) u8 = if (disk_fd_opt != null)
                try allocator.alignedAlloc(u8, .fromByteUnits(vpage.DISK_ALIGN), stage_batch * max_slab_stage)
            else
                &.{};
            errdefer if (stage_slab_buf.len > 0) allocator.free(stage_slab_buf);

            const layers = try allocator.alloc(LayerPool, n_layers);
            errdefer allocator.free(layers);

            var inited_layers: usize = 0;
            errdefer {
                for (0..inited_layers) |li| {
                    layers[li].pinned_eids.deinit(allocator);
                    layers[li].prefetched_eids.deinit(allocator);
                    allocator.free(layers[li].cached_slot_va);
                    allocator.free(layers[li].active_slot_va);
                    allocator.free(layers[li].outlier_vas);
                    if (layers[li].metas.len > 0) allocator.free(layers[li].metas);
                    layers[li].pool.deinit();
                }
            }

            var va_cursor: usize = 0;
            for (0..n_layers) |l| {
                const n_v = vram_slots_per_layer[l];
                var pool = try vpage.VirtualPagePool.init(allocator, device, q_copy, .{
                    .dev_idx = cfg.dev_idx,
                    .page_bytes = if (use_shared) max_pb else plan.eff_pb[l],
                    .num_pages = n_exp,
                    .num_vram_slots = @max(@as(usize, 1), n_v),
                    .max_vram_slots = if (use_shared) n_exp else @max(@as(usize, 1), n_v),
                    .num_ram_slots = ram_slots_per_layer[l],
                    .protected_ratio_pct = cfg.protected_ratio_pct,
                    .promote_threshold = cfg.promote_threshold,
                    .disk_fd = disk_fd_opt,
                    .disk_read_verify_ctx = if (ssd_store_opt) |ss| @ptrCast(ss) else null,
                    .disk_read_verify_fn = if (ssd_store_opt != null) ssd_expert_store.SsdExpertStore.verifyDiskReadCallback else null,
                    .vram_kind = cfg.vram_kind,
                    .external_vram = use_shared,
                    .initial_slot_vas = if (use_shared) shared_vas[va_cursor .. va_cursor + n_v] else null,
                    .sdma_lane = .prefetch,
                    .non_inclusive = cfg.resolveNonInclusive(),
                });
                va_cursor += n_v;
                errdefer pool.deinit();

                const cached_va = try allocator.alloc(u64, n_exp);
                errdefer allocator.free(cached_va);
                @memset(cached_va, 0);

                const active_va = try allocator.alloc(u64, n_exp);
                errdefer allocator.free(active_va);
                @memset(active_va, 0);

                const layer_outliers = try allocator.alloc(u64, n_exp);
                errdefer allocator.free(layer_outliers);
                @memset(layer_outliers, 0);
                if (plan.outlier_offs) |oo| {
                    for (0..n_exp) |e| {
                        const off = oo[l * n_exp + e];
                        if (off != std.math.maxInt(u64)) {
                            layer_outliers[e] = outlier_base_va + off;
                        }
                    }
                }

                layers[l] = .{
                    .pool = pool,
                    .metas = &.{},
                    .cached_slot_va = cached_va,
                    .active_slot_va = active_va,
                    .outlier_vas = layer_outliers,
                    .page_bytes = if (use_shared) max_pb else plan.eff_pb[l],
                    .min_slots = @min(plan.normal_exp_per_layer[l], @max(min_floor, (n_v * 92) / 100)),
                };
                inited_layers = l + 1;
            }

            if (device != null and cfg.dev_idx == 0) {
                var n_outliers: usize = 0;
                if (plan.outlier_offs) |oo| {
                    for (oo) |off_val| {
                        if (off_val != std.math.maxInt(u64)) n_outliers += 1;
                    }
                }
                std.log.info(
                    "moe_pager init: layers={d} n_exp={d} max_pb={d} min_pb={d} vram_slots={d} n_outliers={d} outlier_bytes={d} dual_stage_cap={d} need_disk={} use_ssd={} ram_mb={d}",
                    .{ n_layers, n_exp, max_pb, plan.min_pb, total_vram_slots, n_outliers, plan.outlier_total_bytes, dual_stage_cap, need_disk, plan.use_ssd_store, cfg.ram_budget_mb },
                );
            }

            return .{
                .allocator = allocator,
                .device = device,
                .q_copy = q_copy,
                .dev_idx = cfg.dev_idx,
                .num_layers = n_layers,
                .num_experts = n_exp,
                .layers = layers,
                .shared_vram_buf = shared_vram_buf,
                .shared_emu_slab = shared_emu_slab,
                .shared_slot_stride = if (use_shared) max_pb else 0,
                .outlier_vram_buf = outlier_vram_buf,
                .outlier_slot_sizes = outlier_slot_sizes,
                .outlier_emu_slab = outlier_emu_slab,
                .stage_slab_buf = stage_slab_buf,
                .rebalance_interval = cfg.rebalance_interval,
                .lookahead_stage_disk = cfg.lookahead_stage_disk,
                .non_inclusive = cfg.resolveNonInclusive(),
                .ssd_store = ssd_store_opt,
                .disk_fd = disk_fd_opt,
                .owns_disk_fd = owns_disk_fd,
                .owned_disk_path_z = path_z_opt,
                .disk_next_off = 0,
                .dual_stage_cap = dual_stage_cap,
                .dual_stage_base_va = dual_stage_base_va,
                .dual_stage_blit_buf = dual_stage_blit_buf,
            };
        }

        fn stageExpertIntoVramSlot(self: *Self, lp: *LayerPool, eid: u32, src_slab: []const u8) !void {
            const vslot = try lp.pool.allocFreeVramSlot();
            errdefer lp.pool.freeVramSlotRaw(vslot);
            const slot_va = lp.pool.vramSlotVa(vslot);
            if (self.device) |dev| {
                const vb = if (self.shared_vram_buf) |sb| sb else (lp.pool.vram_buf orelse return error.InvalidGpu);
                const off: usize = @intCast(slot_va - vb.va);
                try dev.copyH2D(vb, off, src_slab);
            } else {
                const dst = lp.pool.vramSlotEmuSlice(vslot) orelse return error.Unsupported;
                @memcpy(dst, src_slab);
            }
            lp.pool.bindVramPage(eid, vslot);
        }

        fn expertMetaSlabBytes(meta: anytype, fallback_pb: usize) usize {
            if (@hasDecl(@TypeOf(meta.*), "slabBytes")) {
                return meta.slabBytes(fallback_pb);
            }
            return fallback_pb;
        }

        pub fn stageLayerFromBlobSet(
            self: *Self,
            l: usize,
            blobs: Format.BlobSet,
            blob_layer_idx: usize,
        ) !void {
            std.debug.assert(l < self.num_layers);
            const lp = &self.layers[l];
            if (lp.metas.len > 0) return error.AlreadyStaged;
            const parsed = try Format.parseLayerMetas(self.allocator, blobs, blob_layer_idx, self.num_experts);
            var metas_owned = true;
            errdefer if (metas_owned) self.allocator.free(parsed.metas);
            var max_norm_slab: usize = 256;
            var max_out_slab: usize = 0;
            for (0..self.num_experts) |eid| {
                const sb = expertMetaSlabBytes(&parsed.metas[eid], lp.pool.cfg.page_bytes);
                if (lp.outlier_vas[eid] != 0) {
                    if (self.outlier_slot_sizes) |sizes| {
                        if (sb > sizes[l * self.num_experts + eid]) return error.SlabTooSmall;
                    }
                    max_out_slab = @max(max_out_slab, sb);
                } else {
                    max_norm_slab = @max(max_norm_slab, sb);
                }
            }
            if (max_norm_slab > lp.pool.cfg.page_bytes) return error.SlabTooSmall;

            const disk_start_off = self.disk_next_off;
            errdefer {
                self.disk_next_off = disk_start_off;
                for (0..self.num_experts) |re_idx| {
                    const e_entry = &lp.pool.entries[re_idx];
                    if (e_entry.vram_slot != vpage.NONE) {
                        lp.pool.freeVramSlotRaw(e_entry.vram_slot);
                        e_entry.vram_slot = vpage.NONE;
                    }
                    if (e_entry.ram_slot != vpage.NONE) {
                        lp.pool.freeRamSlot(e_entry.ram_slot);
                        e_entry.ram_slot = vpage.NONE;
                    }
                    e_entry.* = .{};
                }
            }

            const copy_lens = try self.allocator.alloc(usize, self.num_experts);
            defer self.allocator.free(copy_lens);
            @memset(copy_lens, 0);

            const outlier_tmp: []u8 = if (max_out_slab > 0) try self.allocator.alloc(u8, max_out_slab) else &.{};
            defer if (outlier_tmp.len > 0) self.allocator.free(outlier_tmp);
            const outlier_base_va: u64 = if (self.outlier_vram_buf) |ob|
                ob.va
            else if (self.outlier_emu_slab) |oe|
                @intFromPtr(oe.ptr)
            else
                0;

            const stageOutlier = struct {
                fn run(
                    pager: *Self,
                    lp_arg: *LayerPool,
                    blobs_arg: Format.BlobSet,
                    blob_l: usize,
                    eid: usize,
                    meta: *const Format.ExpertMeta,
                    tmp: []u8,
                    out_base_va: u64,
                ) !void {
                    const sb = expertMetaSlabBytes(meta, lp_arg.pool.cfg.page_bytes);
                    const sl_out = tmp[0..sb];
                    @memset(sl_out, 0);
                    try Format.stageExpertSlab(meta, sl_out, blobs_arg, blob_l, eid);
                    const ova = lp_arg.outlier_vas[eid];
                    const off: usize = @intCast(ova - out_base_va);
                    if (pager.device) |dev| {
                        try dev.copyH2D(pager.outlier_vram_buf.?, off, sl_out);
                    } else if (pager.outlier_emu_slab) |oe| {
                        @memcpy(oe[off .. off + sb], sl_out);
                    } else {
                        return error.Unsupported;
                    }
                    lp_arg.pool.entries[eid] = .{};
                }
            }.run;

            const pb = lp.pool.cfg.page_bytes;
            if (self.ssd_store) |ss| {
                const sl = self.stage_slab_buf[0..pb];
                for (0..self.num_experts) |eid| {
                    if (lp.outlier_vas[eid] != 0) {
                        try stageOutlier(self, lp, blobs, blob_layer_idx, eid, &parsed.metas[eid], outlier_tmp, outlier_base_va);
                        continue;
                    }
                    const sb = expertMetaSlabBytes(&parsed.metas[eid], pb);
                    copy_lens[eid] = sb;
                    @memset(sl, 0);
                    try Format.stageExpertSlab(&parsed.metas[eid], sl, blobs, blob_layer_idx, eid);
                    const off = try ss.writeExpert(l, eid, sl[0..sb]);
                    lp.pool.bindDiskPage(@intCast(eid), off);
                    if (self.non_inclusive and lp.pool.vram_free_len > 0) {
                        try self.stageExpertIntoVramSlot(lp, @intCast(eid), sl);
                    } else if (lp.pool.ram_free_len > 0) {
                        const rs = try lp.pool.allocRamSlot();
                        @memcpy(lp.pool.ramSlotSlice(rs).?, sl);
                        lp.pool.bindRamPage(@intCast(eid), rs, false);
                    }
                }
                try ss.flushHeaderAndIndex();
            } else if (self.disk_fd) |dfd| {
                const batch_cap = self.stage_slab_buf.len / pb;
                std.debug.assert(batch_cap >= 1);
                var bi: usize = 0;
                for (0..self.num_experts) |eid| {
                    if (lp.outlier_vas[eid] != 0) {
                        try stageOutlier(self, lp, blobs, blob_layer_idx, eid, &parsed.metas[eid], outlier_tmp, outlier_base_va);
                        continue;
                    }
                    copy_lens[eid] = expertMetaSlabBytes(&parsed.metas[eid], pb);
                    const sl = self.stage_slab_buf[bi * pb ..][0..pb];
                    @memset(sl, 0);
                    try Format.stageExpertSlab(&parsed.metas[eid], sl, blobs, blob_layer_idx, eid);
                    lp.pool.bindDiskPage(@intCast(eid), self.disk_next_off + @as(u64, bi) * pb);
                    if (self.non_inclusive and lp.pool.vram_free_len > 0) {
                        try self.stageExpertIntoVramSlot(lp, @intCast(eid), sl);
                    } else if (lp.pool.ram_free_len > 0) {
                        const rs = try lp.pool.allocRamSlot();
                        @memcpy(lp.pool.ramSlotSlice(rs).?, sl);
                        lp.pool.bindRamPage(@intCast(eid), rs, false);
                    }
                    bi += 1;
                    if (bi == batch_cap) {
                        const chunk = self.stage_slab_buf[0 .. bi * pb];
                        try vpage.pwriteExactFd(dfd, chunk, self.disk_next_off);
                        self.disk_next_off += @as(u64, bi) * pb;
                        bi = 0;
                    }
                }
                if (bi > 0) {
                    const chunk = self.stage_slab_buf[0 .. bi * pb];
                    try vpage.pwriteExactFd(dfd, chunk, self.disk_next_off);
                    self.disk_next_off += @as(u64, bi) * pb;
                }
            } else if (self.non_inclusive) {
                const tmp_vram_stage: ?[]u8 = if (lp.pool.vram_free_len > 0)
                    try self.allocator.alloc(u8, pb)
                else
                    null;
                defer if (tmp_vram_stage) |ts| self.allocator.free(ts);
                for (0..self.num_experts) |e| {
                    if (lp.outlier_vas[e] != 0) {
                        try stageOutlier(self, lp, blobs, blob_layer_idx, e, &parsed.metas[e], outlier_tmp, outlier_base_va);
                        continue;
                    }
                    copy_lens[e] = expertMetaSlabBytes(&parsed.metas[e], pb);
                    if (lp.pool.vram_free_len > 0) {
                        const dst = tmp_vram_stage.?;
                        @memset(dst, 0);
                        try Format.stageExpertSlab(&parsed.metas[e], dst, blobs, blob_layer_idx, e);
                        try self.stageExpertIntoVramSlot(lp, @intCast(e), dst);
                    } else {
                        const rs = try lp.pool.allocRamSlot();
                        const dst = lp.pool.ramSlotSlice(rs).?;
                        @memset(dst, 0);
                        try Format.stageExpertSlab(&parsed.metas[e], dst, blobs, blob_layer_idx, e);
                        lp.pool.bindRamPage(@intCast(e), rs, false);
                    }
                }
            } else {
                for (0..self.num_experts) |e| {
                    if (lp.outlier_vas[e] != 0) {
                        try stageOutlier(self, lp, blobs, blob_layer_idx, e, &parsed.metas[e], outlier_tmp, outlier_base_va);
                        continue;
                    }
                    copy_lens[e] = expertMetaSlabBytes(&parsed.metas[e], pb);
                    const rs = try lp.pool.allocRamSlot();
                    errdefer lp.pool.freeRamSlot(rs);
                    const dst = lp.pool.ramSlotSlice(rs).?;
                    @memset(dst, 0);
                    try Format.stageExpertSlab(&parsed.metas[e], dst, blobs, blob_layer_idx, e);
                    lp.pool.bindRamPage(@intCast(e), rs, false);
                }
            }
            try lp.pool.setPageCopyBytes(copy_lens);
            lp.metas = parsed.metas;
            lp.page_bytes = max_norm_slab;
            metas_owned = false;
        }

        pub fn init(
            allocator: std.mem.Allocator,
            device: ?hal.DeviceHAL,
            q_copy: ?hal.QueueHandle,
            blobs: Format.BlobSet,
            cfg: MoeOffloadConfig,
        ) !Self {
            const dims = try Format.validateAndCount(blobs);
            const n_layers = dims.n_layers;
            const n_exp = dims.n_exp;

            const page_bytes_per_layer = try allocator.alloc(usize, n_layers);
            defer allocator.free(page_bytes_per_layer);
            for (0..n_layers) |l| {
                const parsed = try Format.parseLayerMetas(allocator, blobs, l, n_exp);
                allocator.free(parsed.metas);
                page_bytes_per_layer[l] = parsed.page_bytes;
            }

            var self = try Self.initStaged(allocator, device, q_copy, n_layers, n_exp, page_bytes_per_layer, cfg);
            errdefer self.deinit();
            for (0..n_layers) |l| {
                try self.stageLayerFromBlobSet(l, blobs, l);
            }
            return self;
        }

        pub fn deinit(self: *Self) void {
            for (self.layers) |*lp| {
                lp.pinned_eids.deinit(self.allocator);
                lp.prefetched_eids.deinit(self.allocator);
                self.allocator.free(lp.cached_slot_va);
                if (lp.prefill_desc_ids.len > 0) self.allocator.free(lp.prefill_desc_ids);
                self.allocator.free(lp.active_slot_va);
                self.allocator.free(lp.outlier_vas);
                if (lp.metas.len > 0) self.allocator.free(lp.metas);
                lp.pool.deinit();
            }
            self.allocator.free(self.layers);
            if (self.stage_slab_buf.len > 0) self.allocator.free(self.stage_slab_buf);
            if (self.device) |dev| {
                for (0..2) |b| {
                    if (self.dual_stage_ready_sig[b]) |rs| dev.freeSignal(self.dev_idx, rs);
                    if (self.dual_stage_free_sig[b]) |fs| dev.freeSignal(self.dev_idx, fs);
                }
                for (self.dual_stage_sigs_to_free.items) |sig| {
                    dev.freeSignal(self.dev_idx, sig);
                }
                if (self.dual_stage_blit_buf) |db| dev.freeMem(db);
                if (self.dual_stage_vram_buf) |vb| dev.freeMem(vb);
            }
            self.dual_stage_sdma_segs.deinit(self.allocator);
            self.dual_stage_blit_descs.deinit(self.allocator);
            self.dual_stage_perm_eids.deinit(self.allocator);
            self.dual_stage_sigs_to_free.deinit(self.allocator);
            if (self.outlier_slot_sizes) |sizes| self.allocator.free(sizes);
            if (self.outlier_vram_buf) |ob| {
                if (self.device) |dev| dev.freeMem(ob);
            }
            if (self.outlier_emu_slab) |oe| self.allocator.free(oe);
            if (self.shared_vram_buf) |vb| {
                if (self.device) |dev| dev.freeMem(vb);
            }
            if (self.shared_emu_slab) |es| self.allocator.free(es);
            if (self.owns_disk_fd) {
                if (self.disk_fd) |fd| util.common.closeFd(fd);
            }
            if (self.owned_disk_path_z) |pz| {
                util.common.unlinkZ(pz.ptr);
                self.allocator.free(pz);
            }
            if (self.ssd_store) |ss| {
                ss.deinit();
                self.allocator.destroy(ss);
            }
        }

        pub fn ssdOffloadActive(self: *const Self) bool {
            return self.ssd_store != null;
        }

        pub fn p2pDmaReport(self: *const Self) ?*const ssd_expert_store.P2pDmaReport {
            if (self.ssd_store) |ss| {
                if (ss.p2p_report) |*rep| return rep;
            }
            return null;
        }

        pub fn logP2pDmaDiagnostic(self: *const Self, out: anytype) !void {
            if (self.p2pDmaReport()) |rep| {
                try rep.formatDiagnostic(out);
            }
        }

        pub fn verifySsdExpert(self: *Self, l: usize, eid: usize, dst: []align(vpage.DISK_ALIGN) u8) ![]const u8 {
            const ss = self.ssd_store orelse return error.Unsupported;
            return ss.readExpertVerified(l, eid, dst);
        }

        pub fn ssdSlotOffset(self: *const Self, l: usize, eid: usize) !u64 {
            const ss = self.ssd_store orelse return error.Unsupported;
            return ss.slotOffset(l, eid);
        }

        /// Opt-in helper submitting a cold expert candidate into a caller-owned
        /// `nvme_pager.HysteresisPrefetchQueue` without altering default serving paths.
        pub fn queueColdPrefetchCandidate(
            self: *const Self,
            queue: *nvme_pager.HysteresisPrefetchQueue,
            cold_hits: *nvme_pager.ColdHitTable,
            layer_idx: usize,
            eid: u32,
            is_scan: bool,
        ) !nvme_pager.EnqueueStatus {
            if (layer_idx >= self.num_layers or eid >= self.num_experts) return error.OutOfBounds;
            if (layer_idx > std.math.maxInt(u16) or eid > std.math.maxInt(u16)) return error.OutOfBounds;
            const ss = self.ssd_store orelse return error.Unsupported;
            const offset = try ss.slotOffset(layer_idx, eid);
            const resident = self.isExpertResidentInVram(layer_idx, eid);
            return queue.submitCandidate(
                cold_hits,
                .{ .layer_idx = @intCast(layer_idx), .expert_idx = @intCast(eid) },
                offset,
                is_scan,
                resident,
            );
        }

        pub fn layerVramSlots(self: *const Self, layer_idx: usize) usize {
            return self.layers[layer_idx].pool.activeVramSlots();
        }

        pub fn unpinLayer(self: *Self, layer_idx: usize) void {
            const lp = &self.layers[layer_idx];
            for (lp.pinned_eids.items) |eid| {
                lp.pool.unpin(eid);
            }
            lp.pinned_eids.clearRetainingCapacity();
        }

        pub fn unpinAllLayers(self: *Self) void {
            for (0..self.num_layers) |l| self.unpinLayer(l);
        }

        pub fn pollLayerCompletions(self: *Self, layer_idx: usize) void {
            self.layers[layer_idx].pool.pollCompletions();
        }

        pub fn isExpertResidentInVram(self: *const Self, layer_idx: usize, eid: u32) bool {
            const lp = &self.layers[layer_idx];
            return lp.outlier_vas[eid] != 0 or lp.pool.isResidentInVram(eid);
        }

        pub fn hasExpertHostRamSlab(self: *const Self, layer_idx: usize, eid: u32) bool {
            const lp = &self.layers[layer_idx];
            return lp.outlier_vas[eid] == 0 and lp.pool.hasHostRamSlab(eid);
        }

        pub fn getExpertRamSlabSlice(self: *Self, layer_idx: usize, eid: u32) ?[]u8 {
            return self.layers[layer_idx].pool.ramSlabSliceForPage(eid);
        }

        pub fn getExpertRamSlabGpuVa(self: *const Self, layer_idx: usize, eid: u32) u64 {
            return self.layers[layer_idx].pool.ramSlabVaForPage(eid);
        }

        pub fn getExpertMeta(self: *const Self, layer_idx: usize, eid: u32) *const ExpertRelMeta {
            return &self.layers[layer_idx].metas[eid];
        }

        pub fn prepareLayerExperts(
            self: *Self,
            layer_idx: usize,
            expert_ids: []const u32,
            q_compute: ?hal.QueueHandle,
        ) !void {
            return self.prepareLayerExpertsEx(layer_idx, expert_ids, q_compute, expert_ids.len > 16);
        }

        pub fn beginPrepareLayerExpertsEx(
            self: *Self,
            layer_idx: usize,
            expert_ids: []const u32,
            is_scan: bool,
        ) !PrepareHandle {
            const lp = &self.layers[layer_idx];
            self.unpinLayer(layer_idx);
            errdefer self.unpinLayer(layer_idx);

            const cap_v = lp.pool.activeVramSlots();
            var last_write: ?LastDescWrite = null;
            var has_desc_writes = false;
            for (expert_ids) |eid| {
                if (eid >= self.num_experts) return error.InvalidExpertId;
                const ova = lp.outlier_vas[eid];
                if (ova != 0) {
                    if (lp.cached_slot_va[eid] != ova) {
                        try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid], eid, ova, &last_write);
                        lp.cached_slot_va[eid] = ova;
                        lp.active_slot_va[eid] = ova;
                        has_desc_writes = true;
                    }
                    lp.pool.stats.hits_vram += 1;
                    continue;
                }
                if (containsU32(lp.pinned_eids.items, eid)) continue;
                if (lp.pinned_eids.items.len >= cap_v) return error.TooManyActiveExperts;
                lp.pool.pin(eid);
                try lp.pinned_eids.append(self.allocator, eid);
                if (containsU32(lp.prefetched_eids.items, eid)) {
                    self.lookahead_hits += 1;
                }
            }
            lp.prefetched_eids.clearRetainingCapacity();

            const n_pin = lp.pinned_eids.items.len;
            if (n_pin == 0) return .{
                .layer_idx = layer_idx,
                .n_pin = 0,
                .has_desc_writes = has_desc_writes,
                .last_write = last_write,
            };

            var stack_vas: [128]u64 = undefined;
            const heap_vas: ?[]u64 = if (n_pin > stack_vas.len) try self.allocator.alloc(u64, n_pin) else null;
            defer if (heap_vas) |hv| self.allocator.free(hv);
            const slot_vas = if (heap_vas) |hv| hv else stack_vas[0..n_pin];

            const miss_before = lp.pool.stats.demand_misses;
            const hit_before = lp.pool.stats.hits_vram;
            try lp.pool.ensureManyResidentEx(lp.pinned_eids.items, null, slot_vas, is_scan);
            const d_miss = lp.pool.stats.demand_misses - miss_before;
            const d_hit = lp.pool.stats.hits_vram - hit_before;
            if (!is_scan) {
                lp.miss_ema_q8 = (lp.miss_ema_q8 * 15 + @as(u32, @intCast(@min(d_miss, 255))) * 256) >> 4;
                lp.hit_ema_q8 = (lp.hit_ema_q8 * 15 + @as(u32, @intCast(@min(d_hit, 255))) * 256) >> 4;
            }

            for (lp.pinned_eids.items, 0..) |eid, i| {
                const slot_va = slot_vas[i];
                if (lp.cached_slot_va[eid] == slot_va) continue;
                try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid], eid, slot_va, &last_write);
                lp.cached_slot_va[eid] = slot_va;
                lp.active_slot_va[eid] = slot_va;
                has_desc_writes = true;
            }
            return .{
                .layer_idx = layer_idx,
                .n_pin = n_pin,
                .has_desc_writes = has_desc_writes,
                .last_write = last_write,
            };
        }

        pub fn finishPrepareLayerExperts(
            self: *Self,
            handle: PrepareHandle,
            q_compute: ?hal.QueueHandle,
        ) !void {
            if (!handle.has_desc_writes and handle.n_pin == 0) return;
            try flushDescBar(self.device, handle.last_write);
            if (handle.n_pin > 0) {
                const lp = &self.layers[handle.layer_idx];
                try lp.pool.collectWaitSignals(lp.pinned_eids.items, q_compute);
            }
        }

        pub fn prepareLayerExpertsEx(
            self: *Self,
            layer_idx: usize,
            expert_ids: []const u32,
            q_compute: ?hal.QueueHandle,
            is_scan: bool,
        ) !void {
            const handle = try self.beginPrepareLayerExpertsEx(layer_idx, expert_ids, is_scan);
            try self.finishPrepareLayerExperts(handle, q_compute);
        }

        /// Non-blocking wave-`w+1` SDMA prefetch into unpinned VRAM slots for the ACTIVE layer.
        /// Unlike `prefetchLayerExperts`, this never calls `unpinLayer`, leaving wave-`w` pinned
        /// experts untouched while staging wave-`w+1` behind compute.
        pub fn prefetchWaveExperts(
            self: *Self,
            layer_idx: usize,
            next_wave_ids: []const u32,
        ) !usize {
            const lp = &self.layers[layer_idx];
            const cap_v = lp.pool.activeVramSlots();
            const pinned_n = lp.pinned_eids.items.len;
            const avail = cap_v -| (pinned_n + lp.prefetched_eids.items.len);
            if (avail == 0 or next_wave_ids.len == 0) return 0;

            var stack_ids: [128]u32 = undefined;
            const heap_ids: ?[]u32 = if (avail > stack_ids.len) try self.allocator.alloc(u32, avail) else null;
            defer if (heap_ids) |hi| self.allocator.free(hi);
            const batch_buf = if (heap_ids) |hi| hi else stack_ids[0..avail];
            var batch_len: usize = 0;

            for (next_wave_ids) |eid| {
                if (eid >= self.num_experts) continue;
                if (lp.outlier_vas[eid] != 0) continue;
                if (containsU32(lp.pinned_eids.items, eid)) continue;
                if (containsU32(lp.prefetched_eids.items, eid)) continue;
                const e = lp.pool.entries[eid];
                if (e.tier == .vram or e.transfer == .h2d or (!self.lookahead_stage_disk and e.ram_slot == vpage.NONE)) continue;
                batch_buf[batch_len] = eid;
                batch_len += 1;
                try lp.prefetched_eids.append(self.allocator, eid);
                if (batch_len == avail) break;
            }
            if (batch_len == 0) return 0;

            const to_prefetch = batch_buf[0..batch_len];
            const started_n = try lp.pool.prefetchManyH2DEx(to_prefetch, self.lookahead_stage_disk);
            self.lookahead_prefetches += started_n;

            var last_write: ?LastDescWrite = null;
            for (to_prefetch) |eid| {
                const vslot = lp.pool.entries[eid].vram_slot;
                if (vslot == vpage.NONE) continue;
                const slot_va = lp.pool.vramSlotVa(vslot);
                if (lp.cached_slot_va[eid] == slot_va) continue;
                try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid], eid, slot_va, &last_write);
                lp.cached_slot_va[eid] = slot_va;
                lp.active_slot_va[eid] = slot_va;
            }
            try flushDescBar(self.device, last_write);
            return started_n;
        }

        pub fn prefetchLayerExperts(
            self: *Self,
            layer_idx: usize,
            pred_ids: []const u32,
        ) !void {
            const lp = &self.layers[layer_idx];
            self.unpinLayer(layer_idx);
            lp.prefetched_eids.clearRetainingCapacity();

            const cap_v = lp.pool.activeVramSlots();
            for (pred_ids) |eid| {
                if (eid >= self.num_experts) continue;
                if (lp.outlier_vas[eid] != 0) continue;
                const e = lp.pool.entries[eid];
                if (e.tier == .vram or e.transfer == .h2d or e.disk_loading or (!self.lookahead_stage_disk and e.ram_slot == vpage.NONE)) continue;
                if (containsU32(lp.prefetched_eids.items, eid)) continue;
                if (lp.prefetched_eids.items.len >= cap_v) break;
                try lp.prefetched_eids.append(self.allocator, eid);
            }
            if (lp.prefetched_eids.items.len == 0) return;
            const started_n = try lp.pool.prefetchManyH2DEx(lp.prefetched_eids.items, self.lookahead_stage_disk);
            self.lookahead_prefetches += started_n;

            // Pre-patch descriptors off the critical path while H2D DMA is in flight on q_copy.
            var last_write: ?LastDescWrite = null;
            for (lp.prefetched_eids.items) |eid| {
                const vslot = lp.pool.entries[eid].vram_slot;
                if (vslot == vpage.NONE) continue;
                const slot_va = lp.pool.vramSlotVa(vslot);
                if (lp.cached_slot_va[eid] == slot_va) continue;
                try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid], eid, slot_va, &last_write);
                lp.cached_slot_va[eid] = slot_va;
                lp.active_slot_va[eid] = slot_va;
            }
            try flushDescBar(self.device, last_write);
        }

        /// Rebalances one clean unpinned VRAM slot from the lowest-miss donor layer
        /// to the highest-miss receiver layer when skew exceeds threshold.
        pub fn rebalanceStep(self: *Self, active_layer: ?usize) !usize {
            if (self.dual_stage_cap > 0) return 0;
            if (self.shared_vram_buf == null and self.shared_emu_slab == null) return 0;
            if (self.num_layers < 2) return 0;

            var best_hot: ?usize = null;
            var best_hot_ema: u32 = 0;
            var best_cold: ?usize = null;
            var best_cold_ema: u32 = std.math.maxInt(u32);

            for (0..self.num_layers) |l| {
                const lp = &self.layers[l];
                const act = lp.pool.activeVramSlots();
                if (act < self.num_experts and lp.miss_ema_q8 > best_hot_ema) {
                    best_hot_ema = lp.miss_ema_q8;
                    best_hot = l;
                }
                if (active_layer != null and active_layer.? == l) continue;
                if (act > lp.min_slots and lp.miss_ema_q8 < best_cold_ema) {
                    best_cold_ema = lp.miss_ema_q8;
                    best_cold = l;
                }
            }
            const hot_l = best_hot orelse return 0;
            const cold_l = best_cold orelse return 0;
            if (hot_l == cold_l) return 0;
            if (best_hot_ema < 128 or best_hot_ema < best_cold_ema * 3 + 64) return 0;

            const va = (try self.layers[cold_l].pool.reclaimOneCleanSlot()) orelse return 0;
            self.layers[hot_l].pool.grantSlotVa(va) catch |err| {
                // Restore slot to donor on unexpected limit error so total slots stay invariant.
                try self.layers[cold_l].pool.grantSlotVa(va);
                return err;
            };
            self.rebalances += 1;
            self.layers[hot_l].miss_ema_q8 = (self.layers[hot_l].miss_ema_q8 * 3) >> 2;
            return 1;
        }

        pub fn maybeRebalance(self: *Self) !void {
            if (self.rebalance_interval == 0) return;
            self.rebalance_step_ctr += 1;
            if (self.rebalance_step_ctr < self.rebalance_interval) return;
            self.rebalance_step_ctr = 0;
            _ = try self.rebalanceStep(null);
        }

        pub fn canUsePrefillDualStage(self: *const Self) bool {
            return self.dual_stage_cap > 0 and self.device != null and self.disk_fd == null;
        }

        pub fn drainAllPoolsAndUnpin(self: *Self) !void {
            for (0..self.num_layers) |l| {
                try self.layers[l].pool.drainAll();
                self.unpinLayer(l);
            }
        }

        /// Stages every non-VRAM-resident expert for `layer_idx` into ping-pong bank
        /// `layer_idx & 1` (filling any free permanent VRAM slots on cold start) and
        /// patches layer `layer_idx`'s descriptor table ahead of compute.
        pub fn beginPrefillColdStage(self: *Self, layer_idx: usize) !void {
            std.debug.assert(self.dual_stage_cap > 0 and layer_idx < self.num_layers);
            const dev = self.device orelse return error.InvalidGpu;
            const bank = layer_idx & 1;
            std.debug.assert(self.dual_stage_active_layer[bank] == null);

            const lp = &self.layers[layer_idx];
            const pb = lp.pool.cfg.page_bytes;
            lp.pool.pollCompletions();

            self.dual_stage_blit_descs.clearRetainingCapacity();
            self.dual_stage_perm_eids.clearRetainingCapacity();
            const resident_before = self.dual_stage_resident;
            const staged_before = self.dual_stage_staged;
            const bytes_before = self.dual_stage_bytes_h2d;
            var rolled_back = true;
            errdefer if (rolled_back) {
                for (self.dual_stage_perm_eids.items) |peid| {
                    const pe = &lp.pool.entries[peid];
                    if (pe.vram_slot != vpage.NONE) {
                        lp.pool.freeVramSlotRaw(pe.vram_slot);
                        pe.vram_slot = vpage.NONE;
                        pe.tier = .ram;
                    }
                    lp.cached_slot_va[peid] = 0;
                    lp.active_slot_va[peid] = 0;
                }
                self.dual_stage_resident = resident_before;
                self.dual_stage_staged = staged_before;
                self.dual_stage_bytes_h2d = bytes_before;
            };

            var last_write: ?LastDescWrite = null;
            var cold_idx: usize = 0;
            for (0..self.num_experts) |eid_u| {
                const eid: u32 = @intCast(eid_u);
                const desc_id = if (lp.prefill_desc_ids.len > 0) lp.prefill_desc_ids[eid_u] else eid;
                const outlier_va = lp.outlier_vas[eid_u];
                if (outlier_va != 0) {
                    if (lp.cached_slot_va[eid_u] != outlier_va) {
                        try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid_u], desc_id, outlier_va, &last_write);
                        lp.cached_slot_va[eid_u] = outlier_va;
                        lp.active_slot_va[eid_u] = outlier_va;
                    }
                    self.dual_stage_resident += 1;
                    continue;
                }
                const e = &lp.pool.entries[eid_u];
                if (e.tier == .vram and e.transfer == .idle) {
                    const slot_va = lp.pool.vramSlotVa(e.vram_slot);
                    if (lp.cached_slot_va[eid_u] != slot_va) {
                        try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid_u], desc_id, slot_va, &last_write);
                        lp.cached_slot_va[eid_u] = slot_va;
                        lp.active_slot_va[eid_u] = slot_va;
                    }
                    self.dual_stage_resident += 1;
                    continue;
                }
                if (e.ram_slot == vpage.NONE or e.transfer != .idle) return error.InvalidArgs;
                const copy_nb = expertMetaSlabBytes(&lp.metas[eid_u], pb);
                if (lp.pool.vram_free_len > 0) {
                    const vslot = try lp.pool.allocFreeVramSlot();
                    const slot_va = lp.pool.vramSlotVa(vslot);
                    lp.pool.bindVramPage(eid, vslot);
                    try self.dual_stage_perm_eids.append(self.allocator, eid);
                    try self.dual_stage_blit_descs.append(self.allocator, .{
                        .dst_va = slot_va,
                        .src_va = lp.pool.ramSlotVa(e.ram_slot),
                        .nbytes = @intCast(copy_nb),
                        .flags = 0,
                    });
                    try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid_u], desc_id, slot_va, &last_write);
                    lp.cached_slot_va[eid_u] = slot_va;
                    lp.active_slot_va[eid_u] = slot_va;
                } else {
                    if (cold_idx >= self.dual_stage_cap) return error.OutOfMemory;
                    const stage_va = self.dual_stage_base_va[bank] + @as(u64, cold_idx) * pb;
                    cold_idx += 1;
                    try self.dual_stage_blit_descs.append(self.allocator, .{
                        .dst_va = stage_va,
                        .src_va = lp.pool.ramSlotVa(e.ram_slot),
                        .nbytes = @intCast(copy_nb),
                        .flags = 0,
                    });
                    try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid_u], desc_id, stage_va, &last_write);
                    // Force decode promotions to rewrite descs back to permanent VRAM, while
                    // keeping active_slot_va live for formats that construct mat views per dispatch.
                    lp.cached_slot_va[eid_u] = 0;
                    lp.active_slot_va[eid_u] = stage_va;
                }
                self.dual_stage_staged += 1;
                self.dual_stage_bytes_h2d += copy_nb;
            }

            if (self.dual_stage_blit_descs.items.len > 0) {
                try self.dual_stage_sigs_to_free.ensureUnusedCapacity(self.allocator, 2);
                var ready_sig = try dev.allocSignal(self.dev_idx);
                var ready_owned = true;
                errdefer if (ready_owned) dev.freeSignal(self.dev_idx, ready_sig);

                var wait_arr: [1]hal.Signal = undefined;
                const wait_sigs: []const hal.Signal = if (self.dual_stage_free_sig[bank]) |fs| blk: {
                    wait_arr[0] = fs;
                    break :blk wait_arr[0..1];
                } else &.{};

                var used_sdma = false;
                if (dev.sdmaSupported(self.dev_idx, .prefetch)) {
                    self.dual_stage_sdma_segs.clearRetainingCapacity();
                    for (self.dual_stage_blit_descs.items) |d| {
                        try sdma.appendCoalescedSeg(&self.dual_stage_sdma_segs, self.allocator, d.dst_va, d.src_va, d.nbytes);
                    }
                    if (dev.submitSdmaCopyList(
                        self.dev_idx,
                        self.dual_stage_sdma_segs.items,
                        wait_sigs,
                        &ready_sig,
                        .{ .lane = .prefetch, .yield_on_gate = true },
                    )) {
                        used_sdma = true;
                        self.dual_stage_sdma_transfers += 1;
                    } else |err| {
                        if (err != error.Unsupported) return err;
                    }
                }
                if (!used_sdma) {
                    const q = self.q_copy orelse return error.InvalidGpu;
                    const desc_buf = self.dual_stage_blit_buf orelse return error.OutOfMemory;
                    const hp = desc_buf.host_ptr orelse return error.Unsupported;
                    // Only the weight banks ping-pong. The host can enqueue
                    // layer L+2 before the blit for L has read its descriptors.
                    // The queue barrier orders GPU accesses, not this memcpy.
                    // Give each layer a list until drainPrefillColdStage.
                    const desc_off = layer_idx * self.num_experts;
                    const lists: [*]abi.Hix2BlitDesc = @ptrCast(@alignCast(hp));
                    const cnt = self.dual_stage_blit_descs.items.len;
                    @memcpy(lists[desc_off .. desc_off + cnt], self.dual_stage_blit_descs.items);
                    if (comptime builtin.cpu.arch == .x86_64) {
                        asm volatile ("sfence" ::: .{ .memory = true });
                    }
                    if (wait_sigs.len > 0) {
                        try dev.submitBarrier(q, wait_sigs, null);
                    }
                    const descs_va = desc_buf.va + @as(u64, desc_off) * @sizeOf(abi.Hix2BlitDesc);
                    try dev.submitCopyBatchAsync(q, descs_va, 0, @intCast(cnt), &ready_sig);
                }
                ready_owned = false;
                if (self.dual_stage_ready_sig[bank]) |old_rs| {
                    self.dual_stage_sigs_to_free.appendAssumeCapacity(old_rs);
                }
                if (self.dual_stage_free_sig[bank]) |old_fs| {
                    self.dual_stage_sigs_to_free.appendAssumeCapacity(old_fs);
                    self.dual_stage_free_sig[bank] = null;
                }
                self.dual_stage_ready_sig[bank] = ready_sig;
            }
            self.dual_stage_last_write[bank] = last_write;
            self.dual_stage_active_layer[bank] = layer_idx;
            rolled_back = false;
        }

        pub fn waitPrefillColdStage(self: *Self, layer_idx: usize, q_compute: hal.QueueHandle) !void {
            const bank = layer_idx & 1;
            std.debug.assert(self.dual_stage_active_layer[bank] == layer_idx);
            const dev = self.device orelse return error.InvalidGpu;
            try flushDescBar(self.device, self.dual_stage_last_write[bank]);
            self.dual_stage_last_write[bank] = null;
            if (self.dual_stage_ready_sig[bank]) |rs| {
                try dev.submitBarrier(q_compute, &.{rs}, null);
            }
        }

        pub fn releasePrefillColdStage(self: *Self, layer_idx: usize, q_compute: hal.QueueHandle) !void {
            const bank = layer_idx & 1;
            std.debug.assert(self.dual_stage_active_layer[bank] == layer_idx);
            const dev = self.device orelse return error.InvalidGpu;
            if (layer_idx + 2 < self.num_layers) {
                try self.dual_stage_sigs_to_free.ensureUnusedCapacity(self.allocator, 1);
                var free_sig = try dev.allocSignal(self.dev_idx);
                errdefer dev.freeSignal(self.dev_idx, free_sig);
                try dev.submitBarrier(q_compute, &.{}, &free_sig);
                if (self.dual_stage_free_sig[bank]) |old_fs| {
                    self.dual_stage_sigs_to_free.appendAssumeCapacity(old_fs);
                }
                self.dual_stage_free_sig[bank] = free_sig;
            }
            const lp = &self.layers[layer_idx];
            for (0..self.num_experts) |eid_u| {
                if (lp.cached_slot_va[eid_u] == 0 and lp.outlier_vas[eid_u] == 0) {
                    lp.active_slot_va[eid_u] = 0;
                }
            }
            self.dual_stage_active_layer[bank] = null;
        }

        pub fn drainPrefillColdStage(self: *Self, q_compute: hal.QueueHandle) !void {
            const dev = self.device orelse return;
            var first_err: ?hal.Error = null;
            for (0..2) |b| {
                if (self.dual_stage_ready_sig[b]) |*rs| {
                    dev.waitSignal(q_compute, rs, 30_000_000_000) catch |err| {
                        if (first_err == null) first_err = err;
                    };
                }
                if (self.dual_stage_free_sig[b]) |*fs| {
                    dev.waitSignal(q_compute, fs, 30_000_000_000) catch |err| {
                        if (first_err == null) first_err = err;
                    };
                }
                self.dual_stage_active_layer[b] = null;
                self.dual_stage_last_write[b] = null;
            }
            if (first_err) |err| return err;
            for (0..2) |b| {
                if (self.dual_stage_ready_sig[b]) |rs| {
                    dev.freeSignal(self.dev_idx, rs);
                    self.dual_stage_ready_sig[b] = null;
                }
                if (self.dual_stage_free_sig[b]) |fs| {
                    dev.freeSignal(self.dev_idx, fs);
                    self.dual_stage_free_sig[b] = null;
                }
            }
            for (self.dual_stage_sigs_to_free.items) |sig| {
                dev.freeSignal(self.dev_idx, sig);
            }
            self.dual_stage_sigs_to_free.clearRetainingCapacity();
        }

        pub fn snapshotStats(self: *const Self) MoeOffloadStats {
            var s = MoeOffloadStats{
                .dual_stage_resident = self.dual_stage_resident,
                .dual_stage_staged = self.dual_stage_staged,
                .dual_stage_bytes_h2d = self.dual_stage_bytes_h2d,
                .lookahead_prefetches = self.lookahead_prefetches,
                .lookahead_hits = self.lookahead_hits,
                .cpu_cold_evals = self.cpu_cold_evals,
                .rebalances = self.rebalances,
            };
            for (self.layers) |lp| {
                s.hits_vram += lp.pool.stats.hits_vram;
                s.demand_misses += lp.pool.stats.demand_misses;
                s.misses_h2d += lp.pool.stats.misses_h2d;
                s.prefetches_issued += lp.pool.stats.prefetches_issued;
                s.evictions_clean += lp.pool.stats.evictions_clean;
                s.evictions_dirty_d2h += lp.pool.stats.evictions_dirty_d2h;
                s.evictions_demote_d2h += lp.pool.stats.evictions_demote_d2h;
                s.bytes_h2d += lp.pool.stats.bytes_h2d;
                s.bytes_d2h += lp.pool.stats.bytes_d2h;
                s.bytes_disk_read += lp.pool.stats.bytes_disk_read;
                s.ram_slabs_released += lp.pool.stats.ram_slabs_released;
            }
            return s;
        }
    };
}

pub const SliceRelMeta = struct {
    codes_copy_len: usize,
    block_off_copy_len: usize,
    block_nbits_copy_len: usize,
    row_scale_copy_len: usize,
    inv_col_scale_copy_len: usize,

    codes_rel: u64,
    block_off_rel: u64,
    block_nbits_rel: u64,
    row_scale_rel: u64,
    inv_col_scale_rel: u64,
    has_inv_col_scale: bool,
    total_bytes: usize,

    codes_src_off: usize,
    block_off_src_off: usize,
    block_nbits_src_off: usize,
    row_scale_src_off: usize,
    inv_col_scale_src_off: usize,

    cb2_i8: u32,
    cb3_i8_pos: u32,
    cb3_i8_neg: u32,
    cb4_i8: [4]u32,
    r_total: u32,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    flags: u32,
    col_off: u32,
    row_off: u32,
    is_v6: bool = false,
    uniform_cid: i32 = -1,
    n_words: u32 = 0,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    blk_scale_copy_len: usize = 0,
    blk_scale_rel: u64 = 0,
    blk_scale_src_off: usize = 0,
    blk_k: u32 = 0,
    is_fitq: bool = false,
    fitq_code: u32 = 0,
    fitq_unit_bits: u32 = 0,
    fitq_fixed_sign_in_va: u64 = 0,
    fitq_fixed_out_signs_va: u64 = 0,
    fitq_sign_in_rel: u64 = 0,
    fitq_sign_in_copy_len: usize = 0,
    fitq_out_signs_rel: u64 = 0,
    fitq_out_signs_copy_len: usize = 0,
    is_ggml: bool = false,
    ggml_kind: u32 = 0,
    is_v7: bool = false,
    v7: ?Hi2V7SliceRel = null,

    fn parse(blob_bytes: []const u8, rec: hi2_v5.Hi2V5BlobRecord, base_rel: u64) !SliceRelMeta {
        const g_r: usize = (rec.r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
        const bo_off: usize = @intCast(rec.block_off_off);
        const bo_len: usize = (g_r + 1) * 4;
        if (bo_off + bo_len > blob_bytes.len) return error.InvalidBlob;
        const bo: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + bo_off));

        const codes_len: usize = @as(usize, bo[g_r]) * 4;
        const bnb_len: usize = g_r;
        const rs_len: usize = @as(usize, rec.r_total) * 4;
        const has_ics = (rec.inv_col_scale_off != 0);
        const ics_len: usize = if (has_ics) @as(usize, rec.k_cols) * 2 else 0;

        if (@as(usize, @intCast(rec.codes_off)) + codes_len > blob_bytes.len) return error.InvalidBlob;
        if (@as(usize, @intCast(rec.block_nbits_off)) + bnb_len > blob_bytes.len) return error.InvalidBlob;
        if (@as(usize, @intCast(rec.row_scale_off)) + rs_len > blob_bytes.len) return error.InvalidBlob;
        if (has_ics and @as(usize, @intCast(rec.inv_col_scale_off)) + ics_len > blob_bytes.len) return error.InvalidBlob;

        var cur: u64 = 0;
        const codes_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, codes_len, 64);
        const bo_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, bo_len, 64);
        const bnb_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, bnb_len, 64);
        const rs_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, rs_len, 64);
        var ics_rel: u64 = 0;
        if (has_ics) {
            ics_rel = base_rel + cur;
            cur += std.mem.alignForward(u64, ics_len, 64);
        }

        return .{
            .codes_copy_len = codes_len,
            .block_off_copy_len = bo_len,
            .block_nbits_copy_len = bnb_len,
            .row_scale_copy_len = rs_len,
            .inv_col_scale_copy_len = ics_len,
            .codes_rel = codes_rel,
            .block_off_rel = bo_rel,
            .block_nbits_rel = bnb_rel,
            .row_scale_rel = rs_rel,
            .inv_col_scale_rel = ics_rel,
            .has_inv_col_scale = has_ics,
            .total_bytes = @intCast(cur),
            .codes_src_off = @intCast(rec.codes_off),
            .block_off_src_off = bo_off,
            .block_nbits_src_off = @intCast(rec.block_nbits_off),
            .row_scale_src_off = @intCast(rec.row_scale_off),
            .inv_col_scale_src_off = if (has_ics) @intCast(rec.inv_col_scale_off) else 0,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8_pos = rec.cb3_i8_pos,
            .cb3_i8_neg = rec.cb3_i8_neg,
            .cb4_i8 = rec.cb4_i8,
            .r_total = rec.r_total,
            .k_cols = rec.k_cols,
            .rot_in = rec.rot_in,
            .rot_out = rec.rot_out,
            .flags = rec.flags,
            .col_off = rec.col_off,
            .row_off = rec.row_off,
        };
    }

    fn parseV6(blob_bytes: []const u8, hdr: *const hi2_v6.Hi2V6BlobHeader, s_idx: usize, base_rel: u64) !SliceRelMeta {
        const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
        const has_cb3 = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_CB3) != 0;
        const outer_svh = (hdr.flags & hi2_v6.BLOB_FLAG_OUTER_SVH) != 0;
        const has_blk_scale = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_BLK_SCALE) != 0;
        const apply_rs = (!outer_svh) or (hdr.rot_out <= 1);
        const n_rt: usize = hdr.r_slice / hi2_v6.TILE_H_V6;
        const n_kt: usize = hdr.k_pad / hi2_v6.TILE_W_V6;
        const tiles_per_slice: usize = n_rt * n_kt;

        const to_len: usize = if (is_soa) 0 else (tiles_per_slice + 1) * 4;
        const to_off: usize = if (is_soa) 0 else @as(usize, @intCast(hdr.tile_off_off)) + s_idx * to_len;
        const tc_len: usize = if (is_soa) 0 else tiles_per_slice;
        const tc_off: usize = if (is_soa) 0 else @as(usize, @intCast(hdr.tile_cid_off)) + s_idx * tc_len;
        if (!is_soa and (to_off + to_len > blob_bytes.len or tc_off + tc_len > blob_bytes.len)) return error.InvalidBlob;

        const codes_len: usize = if (is_soa)
            tiles_per_slice * hdr.n_words * 4
        else blk: {
            const s_to: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + to_off));
            break :blk @as(usize, s_to[tiles_per_slice]) * 4;
        };
        const codes_off: usize = if (is_soa)
            @as(usize, @intCast(hdr.codes_off)) + s_idx * codes_len
        else blk: {
            const sco: [*]const u64 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(hdr.slice_codes_off_off))));
            break :blk @as(usize, @intCast(hdr.codes_off + sco[s_idx] * 4));
        };
        const rs_len: usize = @as(usize, hdr.r_slice) * 4;
        const rs_off: usize = @as(usize, @intCast(hdr.row_scale_off)) + s_idx * rs_len;
        if (codes_off + codes_len > blob_bytes.len or rs_off + rs_len > blob_bytes.len) return error.InvalidBlob;

        const bs_len: usize = if (has_blk_scale) @as(usize, hdr.r_slice) * (hdr.k_pad / hdr.blk_k) * 2 else 0;
        const bs_off: usize = if (has_blk_scale) @as(usize, @intCast(hdr.blk_scale_off)) + s_idx * bs_len else 0;
        if (has_blk_scale and bs_off + bs_len > blob_bytes.len) return error.InvalidBlob;

        const cb_pct: u16 = if (hdr.uniform_cid >= 0) hi2_v6.CODES_V6[@intCast(hdr.uniform_cid)].cb_pct else 100;
        const cb4: [4]u32 = if (has_cb3) blk: {
            const cb_ptr: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(hdr.cb3_words_off)) + s_idx * 16));
            break :blk cb_ptr[0..4].*;
        } else hi2_v6.packCb3PairWords(null, null, cb_pct);

        var cur: u64 = 0;
        const codes_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, codes_len, 64);
        const to_rel = if (to_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, to_len, 64);
        const tc_rel = if (tc_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, tc_len, 64);
        const rs_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, rs_len, 64);
        const bs_rel = if (bs_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, bs_len, 64);

        return .{
            .codes_copy_len = codes_len,
            .block_off_copy_len = to_len,
            .block_nbits_copy_len = tc_len,
            .row_scale_copy_len = rs_len,
            .inv_col_scale_copy_len = 0,
            .codes_rel = codes_rel,
            .block_off_rel = to_rel,
            .block_nbits_rel = tc_rel,
            .row_scale_rel = rs_rel,
            .inv_col_scale_rel = 0,
            .has_inv_col_scale = false,
            .total_bytes = @intCast(cur),
            .codes_src_off = codes_off,
            .block_off_src_off = to_off,
            .block_nbits_src_off = tc_off,
            .row_scale_src_off = rs_off,
            .inv_col_scale_src_off = 0,
            .cb2_i8 = 0,
            .cb3_i8_pos = 0,
            .cb3_i8_neg = 0,
            .cb4_i8 = cb4,
            .r_total = hdr.r_slice,
            .k_cols = hdr.k_pad,
            .rot_in = hdr.rot_in,
            .rot_out = hdr.rot_out,
            .flags = hdr.flags | (if (apply_rs) abi.HIX2_HI2V6_FLAG_APPLY_RS else 0),
            .col_off = hdr.col_off,
            .row_off = hdr.row_off,
            .is_v6 = true,
            .uniform_cid = hdr.uniform_cid,
            .n_words = hdr.n_words,
            .col_seed = hdr.col_seed,
            .row_seed = hdr.row_seed,
            .blk_scale_copy_len = bs_len,
            .blk_scale_rel = bs_rel,
            .blk_scale_src_off = bs_off,
            .blk_k = if (has_blk_scale) hdr.blk_k else 0,
        };
    }

    fn parseFitq(layout: FitqSliceLayout, base_rel: u64) !SliceRelMeta {
        if (layout.r_total == 0 or layout.k_cols == 0) return error.InvalidBlob;
        if (layout.code > abi.HIX2_FITQ_CODE_V2_PLAIN8) return error.InvalidBlob;
        if (layout.eff_scale_len != @as(usize, layout.r_total) * 4) return error.InvalidBlob;
        if ((layout.sign_in_len & 3) != 0 or (layout.out_signs_len & 3) != 0) return error.InvalidBlob;

        var cur: u64 = 0;
        const qdata_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, layout.qdata_len, 64);
        const eff_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, layout.eff_scale_len, 64);
        const si_rel = if (layout.sign_in_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, layout.sign_in_len, 64);
        const os_rel = if (layout.out_signs_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, layout.out_signs_len, 64);

        return .{
            .codes_copy_len = layout.qdata_len,
            .block_off_copy_len = 0,
            .block_nbits_copy_len = 0,
            .row_scale_copy_len = layout.eff_scale_len,
            .inv_col_scale_copy_len = 0,
            .codes_rel = qdata_rel,
            .block_off_rel = 0,
            .block_nbits_rel = 0,
            .row_scale_rel = eff_rel,
            .inv_col_scale_rel = 0,
            .has_inv_col_scale = false,
            .total_bytes = @intCast(cur),
            .codes_src_off = 0,
            .block_off_src_off = 0,
            .block_nbits_src_off = 0,
            .row_scale_src_off = 0,
            .inv_col_scale_src_off = 0,
            .cb2_i8 = 0,
            .cb3_i8_pos = 0,
            .cb3_i8_neg = 0,
            .cb4_i8 = .{ 0, 0, 0, 0 },
            .r_total = layout.r_total,
            .k_cols = layout.k_cols,
            .rot_in = @intCast(layout.rot_in),
            .rot_out = @intCast(layout.rot_out),
            .flags = layout.flags,
            .col_off = 0,
            .row_off = 0,
            .is_fitq = true,
            .fitq_code = layout.code,
            .fitq_unit_bits = layout.unit_bits,
            .fitq_fixed_sign_in_va = layout.fixed_sign_in_va,
            .fitq_fixed_out_signs_va = layout.fixed_out_signs_va,
            .fitq_sign_in_rel = si_rel,
            .fitq_sign_in_copy_len = layout.sign_in_len,
            .fitq_out_signs_rel = os_rel,
            .fitq_out_signs_copy_len = layout.out_signs_len,
        };
    }

    fn parseHi2V7(layout: Hi2V7SliceLayout, base_rel: u64) !SliceRelMeta {
        if (layout.rows == 0 or layout.cols == 0) return error.InvalidHi2V7Shape;
        if ((layout.rows % hi2_v7.TILE_H_V7) != 0 or (layout.cols % hi2_v7.TILE_W_V7) != 0) return error.InvalidHi2V7Shape;
        if (layout.codes_len == 0 or (layout.codes_len & 3) != 0) return error.InvalidHi2V7TileWords;
        if (layout.row_scale_len != @as(usize, layout.rows) * @sizeOf(f32)) return error.UnexpectedShape;
        const outer_svh = (layout.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0;
        try hi2V7ValidateRotOut(layout.rot_out, layout.rows, layout.k_out, outer_svh, layout.uniform_cid);
        const outer_svh_post_unrot = (layout.rot_out == 128 and outer_svh);

        var cur: u64 = 0;
        const OptRel = struct { copy_len: usize, rel: u64 };
        const allocOpt = struct {
            inline fn next(cur_ptr: *u64, base: u64, fixed_va: u64, len: usize) OptRel {
                const copy_len: usize = if (fixed_va == 0) len else 0;
                const rel: u64 = if (copy_len > 0) base + cur_ptr.* else 0;
                cur_ptr.* += std.mem.alignForward(u64, copy_len, 64);
                return .{ .copy_len = copy_len, .rel = rel };
            }
        }.next;

        const codes_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, layout.codes_len, 64);
        const rs = allocOpt(&cur, base_rel, layout.fixed_row_scale_va, layout.row_scale_len);
        const sm = allocOpt(&cur, base_rel, layout.fixed_qad_scale_mult_va, layout.qad_scale_mult_len);
        const post_raw_len: usize = if (outer_svh_post_unrot and layout.qad_scale_mult_len > 0) layout.row_scale_len else 0;
        const post = allocOpt(&cur, base_rel, layout.fixed_post_unrot_scale_va, post_raw_len);
        const exp_a = allocOpt(&cur, base_rel, layout.fixed_exp_u4_va, layout.exp_u4_len);
        const oi = allocOpt(&cur, base_rel, layout.fixed_out_idx_va, layout.out_idx_len);
        const ow = allocOpt(&cur, base_rel, layout.fixed_out_w_va, layout.out_w_len);
        const os = allocOpt(&cur, base_rel, layout.fixed_out_scale_va, layout.out_scale_len);
        const ds = allocOpt(&cur, base_rel, layout.fixed_draft_scale_va, layout.draft_scale_len);
        const dz = allocOpt(&cur, base_rel, layout.fixed_draft_zp_va, layout.draft_zp_len);
        const ics = allocOpt(&cur, base_rel, layout.fixed_inv_col_scale_va, layout.inv_col_scale_len);
        const rs_copy_len = rs.copy_len;
        const rs_rel = rs.rel;
        const sm_copy_len = sm.copy_len;
        const sm_rel = sm.rel;
        const post_copy_len = post.copy_len;
        const post_rel = post.rel;
        const exp_copy_len = exp_a.copy_len;
        const exp_rel = exp_a.rel;
        const oi_copy_len = oi.copy_len;
        const oi_rel = oi.rel;
        const ow_copy_len = ow.copy_len;
        const ow_rel = ow.rel;
        const os_copy_len = os.copy_len;
        const os_rel = os.rel;
        const ds_copy_len = ds.copy_len;
        const ds_rel = ds.rel;
        const dz_copy_len = dz.copy_len;
        const dz_rel = dz.rel;
        const ics_copy_len = ics.copy_len;
        const ics_rel = ics.rel;

        return .{
            .codes_copy_len = layout.codes_len,
            .block_off_copy_len = 0,
            .block_nbits_copy_len = 0,
            .row_scale_copy_len = rs_copy_len,
            .inv_col_scale_copy_len = ics_copy_len,
            .codes_rel = codes_rel,
            .block_off_rel = 0,
            .block_nbits_rel = 0,
            .row_scale_rel = rs_rel,
            .inv_col_scale_rel = ics_rel,
            .has_inv_col_scale = ics_copy_len > 0,
            .total_bytes = @intCast(cur),
            .codes_src_off = 0,
            .block_off_src_off = 0,
            .block_nbits_src_off = 0,
            .row_scale_src_off = 0,
            .inv_col_scale_src_off = 0,
            .cb2_i8 = 0,
            .cb3_i8_pos = 0,
            .cb3_i8_neg = 0,
            .cb4_i8 = .{ 0, 0, 0, 0 },
            .r_total = layout.rows,
            .k_cols = layout.cols,
            .rot_in = layout.rot_in,
            .rot_out = layout.rot_out,
            .flags = layout.flags,
            .col_off = layout.col_off,
            .row_off = layout.row_off,
            .is_v7 = true,
            .v7 = .{
                .n_words = layout.n_words,
                .blk_k = layout.blk_k,
                .k_out = layout.k_out,
                .uniform_cid = layout.uniform_cid,
                .tile_order = layout.tile_order,
                .col_seed = layout.col_seed,
                .row_seed = layout.row_seed,
                .w4nl_lut_words = layout.w4nl_lut_words,
                .outer_svh_post_unrot = outer_svh_post_unrot,
                .codes_rel = codes_rel,
                .codes_len = layout.codes_len,
                .row_scale_rel = rs_rel,
                .row_scale_len = rs_copy_len,
                .qad_scale_mult_rel = sm_rel,
                .qad_scale_mult_len = sm_copy_len,
                .post_unrot_scale_rel = post_rel,
                .post_unrot_scale_len = post_copy_len,
                .exp_u4_rel = exp_rel,
                .exp_u4_len = exp_copy_len,
                .out_idx_rel = oi_rel,
                .out_idx_len = oi_copy_len,
                .out_w_rel = ow_rel,
                .out_w_len = ow_copy_len,
                .out_scale_rel = os_rel,
                .out_scale_len = os_copy_len,
                .draft_scale_rel = ds_rel,
                .draft_scale_len = ds_copy_len,
                .draft_zp_rel = dz_rel,
                .draft_zp_len = dz_copy_len,
                .inv_col_scale_rel = ics_rel,
                .inv_col_scale_len = ics_copy_len,
                .fixed_row_scale_va = layout.fixed_row_scale_va,
                .fixed_qad_scale_mult_va = layout.fixed_qad_scale_mult_va,
                .fixed_post_unrot_scale_va = layout.fixed_post_unrot_scale_va,
                .fixed_exp_u4_va = layout.fixed_exp_u4_va,
                .fixed_out_idx_va = layout.fixed_out_idx_va,
                .fixed_out_w_va = layout.fixed_out_w_va,
                .fixed_out_scale_va = layout.fixed_out_scale_va,
                .fixed_draft_scale_va = layout.fixed_draft_scale_va,
                .fixed_draft_zp_va = layout.fixed_draft_zp_va,
                .fixed_inv_col_scale_va = layout.fixed_inv_col_scale_va,
            },
        };
    }

    fn copyIntoSlabHi2V7(
        self: *const SliceRelMeta,
        dst_slab: []u8,
        copy_ctx: *const anyopaque,
        copy_fn: Hi2V7CopySliceFn,
        eid: usize,
        is_w13: bool,
    ) !void {
        const v7 = self.v7 orelse return error.InvalidBlob;
        const dst = Hi2V7SliceDst{
            .codes = dst_slab[@intCast(v7.codes_rel)..][0..v7.codes_len],
            .row_scale = if (v7.row_scale_len > 0) dst_slab[@intCast(v7.row_scale_rel)..][0..v7.row_scale_len] else &.{},
            .qad_scale_mult = if (v7.qad_scale_mult_len > 0) dst_slab[@intCast(v7.qad_scale_mult_rel)..][0..v7.qad_scale_mult_len] else &.{},
            .post_unrot_scale = if (v7.post_unrot_scale_len > 0) dst_slab[@intCast(v7.post_unrot_scale_rel)..][0..v7.post_unrot_scale_len] else &.{},
            .exp_u4 = if (v7.exp_u4_len > 0) dst_slab[@intCast(v7.exp_u4_rel)..][0..v7.exp_u4_len] else &.{},
            .out_idx = if (v7.out_idx_len > 0) dst_slab[@intCast(v7.out_idx_rel)..][0..v7.out_idx_len] else &.{},
            .out_w = if (v7.out_w_len > 0) dst_slab[@intCast(v7.out_w_rel)..][0..v7.out_w_len] else &.{},
            .out_scale = if (v7.out_scale_len > 0) dst_slab[@intCast(v7.out_scale_rel)..][0..v7.out_scale_len] else &.{},
            .draft_scale = if (v7.draft_scale_len > 0) dst_slab[@intCast(v7.draft_scale_rel)..][0..v7.draft_scale_len] else &.{},
            .draft_zp = if (v7.draft_zp_len > 0) dst_slab[@intCast(v7.draft_zp_rel)..][0..v7.draft_zp_len] else &.{},
            .inv_col_scale = if (v7.inv_col_scale_len > 0) dst_slab[@intCast(v7.inv_col_scale_rel)..][0..v7.inv_col_scale_len] else &.{},
        };
        try copy_fn(copy_ctx, eid, is_w13, dst);
    }

    fn toDescV7(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2V7Desc {
        const v7 = self.v7.?;
        const rs_va = hi2V7ResolveVa(v7.fixed_row_scale_va, v7.row_scale_rel, v7.row_scale_len, slot_va);
        const sm_va = hi2V7ResolveVa(v7.fixed_qad_scale_mult_va, v7.qad_scale_mult_rel, v7.qad_scale_mult_len, slot_va);
        var flags = self.flags;
        if (sm_va != 0) {
            flags |= abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
        } else {
            flags &= ~abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
        }
        const desc_rs_va: u64 = if (v7.outer_svh_post_unrot) 0 else rs_va;
        const desc_sm_va: u64 = if (v7.outer_svh_post_unrot) 0 else sm_va;
        const desc_flags: u32 = if (v7.outer_svh_post_unrot)
            (flags & ~abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT)
        else
            flags;
        return .{
            .codes_va = slot_va + v7.codes_rel,
            .row_scale_va = desc_rs_va,
            .qad_scale_mult_va = desc_sm_va,
            .exp_u4_va = hi2V7ResolveVa(v7.fixed_exp_u4_va, v7.exp_u4_rel, v7.exp_u4_len, slot_va),
            .out_idx_va = hi2V7ResolveVa(v7.fixed_out_idx_va, v7.out_idx_rel, v7.out_idx_len, slot_va),
            .out_w_va = hi2V7ResolveVa(v7.fixed_out_w_va, v7.out_w_rel, v7.out_w_len, slot_va),
            .out_scale_va = hi2V7ResolveVa(v7.fixed_out_scale_va, v7.out_scale_rel, v7.out_scale_len, slot_va),
            .draft_scale_va = hi2V7ResolveVa(v7.fixed_draft_scale_va, v7.draft_scale_rel, v7.draft_scale_len, slot_va),
            .draft_zp_va = hi2V7ResolveVa(v7.fixed_draft_zp_va, v7.draft_zp_rel, v7.draft_zp_len, slot_va),
            .w4nl_lut_words = v7.w4nl_lut_words,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .n_words = v7.n_words,
            .flags = desc_flags,
            .blk_k = v7.blk_k,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .k_out = v7.k_out,
            .uniform_cid = v7.uniform_cid,
            .tile_order = v7.tile_order,
            .col_seed = v7.col_seed,
            .row_seed = v7.row_seed,
            ._pad0 = 0,
        };
    }

    fn hi2V7PostUnrotScaleVa(v7: Hi2V7SliceRel, slot_va: u64) u64 {
        if (!v7.outer_svh_post_unrot) return 0;
        if (v7.fixed_post_unrot_scale_va != 0) return v7.fixed_post_unrot_scale_va;
        if (v7.post_unrot_scale_len > 0) return slot_va + v7.post_unrot_scale_rel;
        return hi2V7ResolveVa(v7.fixed_row_scale_va, v7.row_scale_rel, v7.row_scale_len, slot_va);
    }

    fn toHi2V7Mat(self: *const SliceRelMeta, slot_va: u64, desc_va: u64) hi2_v7_loader.Hi2V7Mat {
        const v7 = self.v7.?;
        const rs_va = hi2V7ResolveVa(v7.fixed_row_scale_va, v7.row_scale_rel, v7.row_scale_len, slot_va);
        const sm_va = hi2V7ResolveVa(v7.fixed_qad_scale_mult_va, v7.qad_scale_mult_rel, v7.qad_scale_mult_len, slot_va);
        var flags = self.flags;
        if (sm_va != 0) {
            flags |= abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
        } else {
            flags &= ~abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
        }
        const post_unrot_scale_va = hi2V7PostUnrotScaleVa(v7, slot_va);
        return .{
            .desc_va = desc_va,
            .codes_va = slot_va + v7.codes_rel,
            .row_scale_va = rs_va,
            .qad_scale_mult_va = sm_va,
            .post_unrot_scale_va = post_unrot_scale_va,
            .exp_u4_va = hi2V7ResolveVa(v7.fixed_exp_u4_va, v7.exp_u4_rel, v7.exp_u4_len, slot_va),
            .out_idx_va = hi2V7ResolveVa(v7.fixed_out_idx_va, v7.out_idx_rel, v7.out_idx_len, slot_va),
            .out_w_va = hi2V7ResolveVa(v7.fixed_out_w_va, v7.out_w_rel, v7.out_w_len, slot_va),
            .out_scale_va = hi2V7ResolveVa(v7.fixed_out_scale_va, v7.out_scale_rel, v7.out_scale_len, slot_va),
            .draft_scale_va = hi2V7ResolveVa(v7.fixed_draft_scale_va, v7.draft_scale_rel, v7.draft_scale_len, slot_va),
            .draft_zp_va = hi2V7ResolveVa(v7.fixed_draft_zp_va, v7.draft_zp_rel, v7.draft_zp_len, slot_va),
            .inv_col_scale_va = hi2V7ResolveVa(v7.fixed_inv_col_scale_va, v7.inv_col_scale_rel, v7.inv_col_scale_len, slot_va),
            .rows = self.r_total,
            .cols = self.k_cols,
            .n_words = v7.n_words,
            .flags = flags,
            .blk_k = v7.blk_k,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .k_out = v7.k_out,
            .uniform_cid = v7.uniform_cid,
            .col_seed = v7.col_seed,
            .row_seed = v7.row_seed,
            .col_off = self.col_off,
            .row_off = self.row_off,
        };
    }

    fn parseGgml(raw: []const u8, eid: usize, base_rel: u64) !SliceRelMeta {
        const n = try ggml_quant.parseGgmlBlobNumDescs(raw);
        if (eid >= n) return error.LengthMismatch;
        const eo: usize = 16 + eid * 80;
        const kind = std.mem.readInt(u32, raw[eo + 0 ..][0..4], .little);
        const flags = std.mem.readInt(u32, raw[eo + 4 ..][0..4], .little);
        const r_total = std.mem.readInt(u32, raw[eo + 8 ..][0..4], .little);
        const k_cols = std.mem.readInt(u32, raw[eo + 12 ..][0..4], .little);
        const qs_off: usize = @intCast(std.mem.readInt(u64, raw[eo + 16 ..][0..8], .little));
        const qs_len: usize = @intCast(std.mem.readInt(u64, raw[eo + 24 ..][0..8], .little));
        const d_off: usize = @intCast(std.mem.readInt(u64, raw[eo + 32 ..][0..8], .little));
        const d_len: usize = @intCast(std.mem.readInt(u64, raw[eo + 40 ..][0..8], .little));
        const sc_off: usize = @intCast(std.mem.readInt(u64, raw[eo + 48 ..][0..8], .little));
        const sc_len: usize = @intCast(std.mem.readInt(u64, raw[eo + 56 ..][0..8], .little));
        const aux_off: usize = @intCast(std.mem.readInt(u64, raw[eo + 64 ..][0..8], .little));
        const aux_len: usize = @intCast(std.mem.readInt(u64, raw[eo + 72 ..][0..8], .little));
        if (qs_off + qs_len > raw.len or d_off + d_len > raw.len or
            sc_off + sc_len > raw.len or aux_off + aux_len > raw.len)
        {
            return error.TruncatedGgmlBlob;
        }

        var cur: u64 = 0;
        const qs_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, qs_len, 64);
        const d_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, d_len, 64);
        const sc_rel = if (sc_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, sc_len, 64);
        const aux_rel = if (aux_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, aux_len, 64);

        return .{
            .codes_copy_len = qs_len,
            .block_off_copy_len = sc_len,
            .block_nbits_copy_len = aux_len,
            .row_scale_copy_len = d_len,
            .inv_col_scale_copy_len = 0,
            .codes_rel = qs_rel,
            .block_off_rel = sc_rel,
            .block_nbits_rel = aux_rel,
            .row_scale_rel = d_rel,
            .inv_col_scale_rel = 0,
            .has_inv_col_scale = false,
            .total_bytes = @intCast(cur),
            .codes_src_off = qs_off,
            .block_off_src_off = sc_off,
            .block_nbits_src_off = aux_off,
            .row_scale_src_off = d_off,
            .inv_col_scale_src_off = 0,
            .cb2_i8 = 0,
            .cb3_i8_pos = 0,
            .cb3_i8_neg = 0,
            .cb4_i8 = .{ 0, 0, 0, 0 },
            .r_total = r_total,
            .k_cols = k_cols,
            .rot_in = 0,
            .rot_out = 0,
            .flags = flags,
            .col_off = 0,
            .row_off = 0,
            .is_ggml = true,
            .ggml_kind = kind,
        };
    }

    fn copyIntoSlab(self: *const SliceRelMeta, dst_slab: []u8, blob_bytes: []const u8) void {
        @memcpy(dst_slab[@intCast(self.codes_rel)..][0..self.codes_copy_len], blob_bytes[self.codes_src_off..][0..self.codes_copy_len]);
        if (self.block_off_copy_len > 0) {
            @memcpy(dst_slab[@intCast(self.block_off_rel)..][0..self.block_off_copy_len], blob_bytes[self.block_off_src_off..][0..self.block_off_copy_len]);
        }
        if (self.block_nbits_copy_len > 0) {
            @memcpy(dst_slab[@intCast(self.block_nbits_rel)..][0..self.block_nbits_copy_len], blob_bytes[self.block_nbits_src_off..][0..self.block_nbits_copy_len]);
        }
        @memcpy(dst_slab[@intCast(self.row_scale_rel)..][0..self.row_scale_copy_len], blob_bytes[self.row_scale_src_off..][0..self.row_scale_copy_len]);
        if (self.has_inv_col_scale) {
            @memcpy(dst_slab[@intCast(self.inv_col_scale_rel)..][0..self.inv_col_scale_copy_len], blob_bytes[self.inv_col_scale_src_off..][0..self.inv_col_scale_copy_len]);
        }
        if (self.blk_scale_copy_len > 0) {
            @memcpy(dst_slab[@intCast(self.blk_scale_rel)..][0..self.blk_scale_copy_len], blob_bytes[self.blk_scale_src_off..][0..self.blk_scale_copy_len]);
        }
    }

    fn copyIntoSlabFitq(
        self: *const SliceRelMeta,
        dst_slab: []u8,
        copy_ctx: *const anyopaque,
        copy_fn: FitqCopySliceFn,
        eid: usize,
        is_w13: bool,
    ) !void {
        const qdata_dst = dst_slab[@intCast(self.codes_rel)..][0..self.codes_copy_len];
        const eff_dst = dst_slab[@intCast(self.row_scale_rel)..][0..self.row_scale_copy_len];
        const si_dst: []u8 = if (self.fitq_sign_in_copy_len > 0)
            dst_slab[@intCast(self.fitq_sign_in_rel)..][0..self.fitq_sign_in_copy_len]
        else
            &.{};
        const os_dst: []u8 = if (self.fitq_out_signs_copy_len > 0)
            dst_slab[@intCast(self.fitq_out_signs_rel)..][0..self.fitq_out_signs_copy_len]
        else
            &.{};
        try copy_fn(copy_ctx, eid, is_w13, qdata_dst, eff_dst, si_dst, os_dst);
    }

    fn toDescGgml(self: *const SliceRelMeta, slot_va: u64) abi.Hix2GgmlDesc {
        return .{
            .qs_va = slot_va + self.codes_rel,
            .d_va = slot_va + self.row_scale_rel,
            .scales_va = if (self.block_off_copy_len > 0) slot_va + self.block_off_rel else 0,
            .aux_va = if (self.block_nbits_copy_len > 0) slot_va + self.block_nbits_rel else 0,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .kind = self.ggml_kind,
            .flags = self.flags,
            .pad = .{ 0, 0, 0, 0 },
        };
    }

    fn toDescFitq(self: *const SliceRelMeta, slot_va: u64) abi.Hix2FitqDesc {
        const sign_in_va: u64 = if (self.fitq_fixed_sign_in_va != 0)
            self.fitq_fixed_sign_in_va
        else if (self.fitq_sign_in_copy_len > 0)
            slot_va + self.fitq_sign_in_rel
        else
            0;
        const out_signs_va: u64 = if (self.fitq_fixed_out_signs_va != 0)
            self.fitq_fixed_out_signs_va
        else if (self.fitq_out_signs_copy_len > 0)
            slot_va + self.fitq_out_signs_rel
        else
            0;
        return .{
            .qdata_va = slot_va + self.codes_rel,
            .eff_scale_va = slot_va + self.row_scale_rel,
            .sign_in_va = sign_in_va,
            .out_signs_va = out_signs_va,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .code = self.fitq_code,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .pad = .{ self.fitq_unit_bits, 0 },
        };
    }

    fn toDescV6(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2V6Desc {
        return .{
            .codes_va = slot_va + self.codes_rel,
            .tile_off_va = if (self.block_off_copy_len > 0) slot_va + self.block_off_rel else 0,
            .tile_cid_va = if (self.block_nbits_copy_len > 0) slot_va + self.block_nbits_rel else 0,
            .row_scale_va = slot_va + self.row_scale_rel,
            .cb3_a_words = .{ self.cb4_i8[0], self.cb4_i8[1] },
            .cb3_b_words = .{ self.cb4_i8[2], self.cb4_i8[3] },
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .uniform_cid = self.uniform_cid,
            .n_words = self.n_words,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .col_seed = self.col_seed,
            .row_seed = self.row_seed,
            .blk_scale_va = if (self.blk_scale_copy_len > 0) slot_va + self.blk_scale_rel else 0,
            .blk_k = self.blk_k,
            ._pad = 0,
        };
    }

    fn toDesc(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return .{
            .codes_va = slot_va + self.codes_rel,
            .block_off_va = slot_va + self.block_off_rel,
            .block_nbits_va = slot_va + self.block_nbits_rel,
            .row_scale_va = slot_va + self.row_scale_rel,
            .inv_col_scale_va = if (self.has_inv_col_scale) slot_va + self.inv_col_scale_rel else 0,
            .cb2_i8 = self.cb2_i8,
            .cb3_i8_pos = self.cb3_i8_pos,
            .cb3_i8_neg = self.cb3_i8_neg,
            .cb4_i8 = self.cb4_i8,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .pad = 0,
        };
    }
};

pub const ExpertRelMeta = struct {
    w13: SliceRelMeta,
    w2: SliceRelMeta,
    slab_bytes: usize = 0,

    pub inline fn slabBytes(self: *const ExpertRelMeta, fallback_pb: usize) usize {
        return if (self.slab_bytes > 0) self.slab_bytes else fallback_pb;
    }

    pub fn makeDescW13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return self.w13.toDesc(slot_va);
    }

    pub fn makeDescW2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return self.w2.toDesc(slot_va);
    }

    /// Returns true iff `computeColdExpertsHi2V5KFirst` supports this expert's quant/rotation layout.
    pub fn supportsCpuColdEval(self: *const ExpertRelMeta) bool {
        return !self.w13.is_v6 and !self.w2.is_v6 and
            !self.w13.is_v7 and !self.w2.is_v7 and
            !self.w13.is_fitq and !self.w2.is_fitq and
            !self.w13.is_ggml and !self.w2.is_ggml and
            self.w13.rot_out <= 1 and self.w2.rot_out <= 1 and
            (self.w13.rot_in == 128 or self.w13.rot_in == 256 or self.w13.rot_in == 512) and
            (self.w2.rot_in == 128 or self.w2.rot_in == 256 or self.w2.rot_in == 512);
    }

    pub fn makeDescV7W13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V7Desc {
        return self.w13.toDescV7(slot_va);
    }

    pub fn makeDescV7W2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V7Desc {
        return self.w2.toDescV7(slot_va);
    }

    pub fn makeHi2V7MatW13(self: *const ExpertRelMeta, slot_va: u64, desc_va: u64) hi2_v7_loader.Hi2V7Mat {
        return self.w13.toHi2V7Mat(slot_va, desc_va);
    }

    pub fn makeHi2V7MatW2(self: *const ExpertRelMeta, slot_va: u64, desc_va: u64) hi2_v7_loader.Hi2V7Mat {
        return self.w2.toHi2V7Mat(slot_va, desc_va);
    }

    pub fn isV7(self: *const ExpertRelMeta) bool {
        return self.w13.is_v7 or self.w2.is_v7;
    }

    pub fn makeDescGgmlW13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2GgmlDesc {
        return self.w13.toDescGgml(slot_va);
    }

    pub fn makeDescGgmlW2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2GgmlDesc {
        return self.w2.toDescGgml(slot_va);
    }

    pub fn isGgml(self: *const ExpertRelMeta) bool {
        return self.w13.is_ggml or self.w2.is_ggml;
    }

    pub fn makeDescV6W13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V6Desc {
        return self.w13.toDescV6(slot_va);
    }

    pub fn makeDescV6W2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V6Desc {
        return self.w2.toDescV6(slot_va);
    }

    pub fn makeDescFitqW13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2FitqDesc {
        return self.w13.toDescFitq(slot_va);
    }

    pub fn makeDescFitqW2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2FitqDesc {
        return self.w2.toDescFitq(slot_va);
    }

    pub fn isV6(self: *const ExpertRelMeta) bool {
        return self.w13.is_v6 or self.w2.is_v6;
    }

    pub fn isFitq(self: *const ExpertRelMeta) bool {
        return self.w13.is_fitq or self.w2.is_fitq;
    }
};

pub const HybridRoutePartition = struct {
    gpu_eids: [16]u32 = undefined,
    gpu_orig_k: [16]usize = undefined,
    n_gpu: usize = 0,
    cold_eids: [16]u32 = undefined,
    cold_orig_k: [16]usize = undefined,
    cold_slabs: [16][]const u8 = undefined,
    n_cold: usize = 0,
    has_disk_miss: bool = false,
};

const Qwen4Format = struct {
    pub const supports_prefill_dual_stage: bool = true;
    const tmp_fmt = "/tmp/hix2_moe_spill_{d}_{d}.bin";
    const ExpertMeta = ExpertRelMeta;
    const DescTables = struct {
        descs_w13_buf: ?hal.GpuBuf = null,
        descs_w13_offset: usize = 0,
        descs_w2_buf: ?hal.GpuBuf = null,
        descs_w2_offset: usize = 0,
        v7_w2_tbl_buf: ?hal.GpuBuf = null,
        v7_w2_tbl_offset: usize = 0,
        v7_w2_tbl_stride: usize = 0,
        v7_w2_tbl_post_off: usize = 0,
        emu_descs_w13: ?[]abi.Hix2Hi2V5Desc = null,
        emu_descs_w2: ?[]abi.Hix2Hi2V5Desc = null,
        emu_fitq_descs_w13: ?[]abi.Hix2FitqDesc = null,
        emu_fitq_descs_w2: ?[]abi.Hix2FitqDesc = null,
        emu_ggml_descs_w13: ?[]abi.Hix2GgmlDesc = null,
        emu_ggml_descs_w2: ?[]abi.Hix2GgmlDesc = null,
        emu_v7_descs_w13: ?[]abi.Hix2Hi2V7Desc = null,
        emu_v7_descs_w2: ?[]abi.Hix2Hi2V7Desc = null,
    };
    const BlobSet = union(enum) {
        pack: struct {
            w13_blobs: []const []const u8,
            w2_blobs: []const []const u8,
        },
        fitq: []const FitqLayerSource,
        hi2v7: []const Hi2V7LayerSource,
    };

    fn validateAndCount(blobs: BlobSet) !struct { n_layers: usize, n_exp: usize } {
        switch (blobs) {
            .fitq => |layers_src| {
                if (layers_src.len == 0 or layers_src[0].experts.len == 0) return error.InvalidArgs;
                return .{ .n_layers = layers_src.len, .n_exp = layers_src[0].experts.len };
            },
            .hi2v7 => |layers_src| {
                if (layers_src.len == 0 or layers_src[0].experts.len == 0) return error.InvalidArgs;
                return .{ .n_layers = layers_src.len, .n_exp = layers_src[0].experts.len };
            },
            .pack => |pb| {
                if (pb.w13_blobs.len == 0 or pb.w13_blobs.len != pb.w2_blobs.len) return error.InvalidArgs;
                const b0 = pb.w13_blobs[0];
                if (b0.len >= ggml_quant.GGML_BLOB_MAGIC.len and std.mem.eql(u8, b0[0..ggml_quant.GGML_BLOB_MAGIC.len], &ggml_quant.GGML_BLOB_MAGIC)) {
                    const n_descs = try ggml_quant.parseGgmlBlobNumDescs(b0);
                    return .{ .n_layers = pb.w13_blobs.len, .n_exp = n_descs };
                }
                if (b0.len >= @sizeOf(hi2_v6.Hi2V6BlobHeader) and std.mem.eql(u8, b0[0..8], &hi2_v6.HI2_V6_BLOB_MAGIC)) {
                    const h6: *const hi2_v6.Hi2V6BlobHeader = @ptrCast(@alignCast(b0.ptr));
                    return .{ .n_layers = pb.w13_blobs.len, .n_exp = h6.num_slices };
                }
                const first: *const hi2_v5.Hi2V5BlobHeader = if (b0.len >= @sizeOf(hi2_v5.Hi2V5BlobHeader))
                    @ptrCast(@alignCast(b0.ptr))
                else
                    return error.InvalidBlob;
                return .{ .n_layers = pb.w13_blobs.len, .n_exp = first.num_experts };
            },
        }
    }

    const ParsedLayerMetas = struct { metas: []ExpertRelMeta, page_bytes: usize };

    fn parseLayoutLayerMetas(
        comptime ExpertLayoutT: type,
        comptime parseFn: anytype,
        allocator: std.mem.Allocator,
        experts: []const ExpertLayoutT,
        n_exp: usize,
    ) !ParsedLayerMetas {
        if (experts.len != n_exp) return error.LengthMismatch;
        const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
        errdefer allocator.free(metas_l);
        var max_slab_l: usize = 256;
        for (0..n_exp) |e| {
            const m13 = try parseFn(experts[e].w13, 0);
            const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
            const m2 = try parseFn(experts[e].w2, w2_base);
            const raw_end = @as(usize, @intCast(w2_base)) + m2.total_bytes;
            const slab_b = std.mem.alignForward(usize, @max(@as(usize, 256), raw_end), 256);
            metas_l[e] = .{ .w13 = m13, .w2 = m2, .slab_bytes = slab_b };
            max_slab_l = @max(max_slab_l, raw_end);
        }
        return .{ .metas = metas_l, .page_bytes = std.mem.alignForward(usize, max_slab_l, 256) };
    }

    fn parseLayerMetas(allocator: std.mem.Allocator, blobs: BlobSet, l: usize, n_exp: usize) !ParsedLayerMetas {
        switch (blobs) {
            .hi2v7 => |layers_src| return parseLayoutLayerMetas(Hi2V7ExpertLayout, SliceRelMeta.parseHi2V7, allocator, layers_src[l].experts, n_exp),
            .fitq => |layers_src| return parseLayoutLayerMetas(FitqExpertLayout, SliceRelMeta.parseFitq, allocator, layers_src[l].experts, n_exp),
            .pack => |pb| {
                const b13 = pb.w13_blobs[l];
                const b2 = pb.w2_blobs[l];
                if (b13.len >= ggml_quant.GGML_BLOB_MAGIC.len and std.mem.eql(u8, b13[0..ggml_quant.GGML_BLOB_MAGIC.len], &ggml_quant.GGML_BLOB_MAGIC)) {
                    const n13 = try ggml_quant.parseGgmlBlobNumDescs(b13);
                    const n2 = try ggml_quant.parseGgmlBlobNumDescs(b2);
                    if (n13 == 0 or n13 != n2) return error.InvalidBlobMagic;
                    if (n13 != n_exp) return error.LengthMismatch;
                    const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
                    errdefer allocator.free(metas_l);
                    var max_slab_l: usize = 256;
                    for (0..n_exp) |e| {
                        const m13 = try SliceRelMeta.parseGgml(b13, e, 0);
                        const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
                        const m2 = try SliceRelMeta.parseGgml(b2, e, w2_base);
                        const raw_end = @as(usize, @intCast(w2_base)) + m2.total_bytes;
                        const slab_b = std.mem.alignForward(usize, @max(@as(usize, 256), raw_end), 256);
                        metas_l[e] = .{ .w13 = m13, .w2 = m2, .slab_bytes = slab_b };
                        max_slab_l = @max(max_slab_l, raw_end);
                    }
                    return .{ .metas = metas_l, .page_bytes = std.mem.alignForward(usize, max_slab_l, 256) };
                }
                if (b13.len >= @sizeOf(hi2_v6.Hi2V6BlobHeader) and std.mem.eql(u8, b13[0..8], &hi2_v6.HI2_V6_BLOB_MAGIC)) {
                    const h13 = try hi2_v6.parseBlobHeader(b13);
                    const h2 = try hi2_v6.parseBlobHeader(b2);
                    if (h13.num_slices == 0 or h13.num_slices != h2.num_slices) return error.InvalidBlobMagic;
                    if (h13.num_slices != n_exp) return error.LengthMismatch;
                    const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
                    errdefer allocator.free(metas_l);
                    var max_slab_l: usize = 256;
                    for (0..n_exp) |e| {
                        const m13 = try SliceRelMeta.parseV6(b13, h13, e, 0);
                        const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
                        const m2 = try SliceRelMeta.parseV6(b2, h2, e, w2_base);
                        const raw_end = @as(usize, @intCast(w2_base)) + m2.total_bytes;
                        const slab_b = std.mem.alignForward(usize, @max(@as(usize, 256), raw_end), 256);
                        metas_l[e] = .{ .w13 = m13, .w2 = m2, .slab_bytes = slab_b };
                        max_slab_l = @max(max_slab_l, raw_end);
                    }
                    return .{ .metas = metas_l, .page_bytes = std.mem.alignForward(usize, max_slab_l, 256) };
                }
                if (b13.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) or b2.len < @sizeOf(hi2_v5.Hi2V5BlobHeader)) return error.InvalidBlob;
                const h13: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(b13.ptr));
                const h2: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(b2.ptr));
                if (!std.mem.eql(u8, &h13.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or
                    !std.mem.eql(u8, &h2.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or
                    h13.num_experts == 0 or h13.num_experts != h2.num_experts)
                {
                    return error.InvalidBlobMagic;
                }
                if (h13.num_experts != n_exp) return error.LengthMismatch;
                if (b13.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + n_exp * @sizeOf(hi2_v5.Hi2V5BlobRecord) or
                    b2.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + n_exp * @sizeOf(hi2_v5.Hi2V5BlobRecord))
                {
                    return error.InvalidBlob;
                }

                const recs13: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(b13.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
                const recs2: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(b2.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
                const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
                errdefer allocator.free(metas_l);

                var max_slab_l: usize = 256;
                for (0..n_exp) |e| {
                    const m13 = try SliceRelMeta.parse(b13, recs13[e], 0);
                    const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
                    const m2 = try SliceRelMeta.parse(b2, recs2[e], w2_base);
                    const raw_end = @as(usize, @intCast(w2_base)) + m2.total_bytes;
                    const slab_b = std.mem.alignForward(usize, @max(@as(usize, 256), raw_end), 256);
                    metas_l[e] = .{ .w13 = m13, .w2 = m2, .slab_bytes = slab_b };
                    max_slab_l = @max(max_slab_l, raw_end);
                }
                return .{ .metas = metas_l, .page_bytes = std.mem.alignForward(usize, max_slab_l, 256) };
            },
        }
    }

    fn stageExpertSlab(em: *const ExpertRelMeta, dst: []u8, blobs: BlobSet, l: usize, eid: usize) !void {
        switch (blobs) {
            .pack => |pb| {
                em.w13.copyIntoSlab(dst, pb.w13_blobs[l]);
                em.w2.copyIntoSlab(dst, pb.w2_blobs[l]);
            },
            .fitq => |layers_src| {
                const src = layers_src[l];
                try em.w13.copyIntoSlabFitq(dst, src.copy_ctx, src.copy_fn, eid, true);
                try em.w2.copyIntoSlabFitq(dst, src.copy_ctx, src.copy_fn, eid, false);
            },
            .hi2v7 => |layers_src| {
                const src = layers_src[l];
                try em.w13.copyIntoSlabHi2V7(dst, src.copy_ctx, src.copy_fn, eid, true);
                try em.w2.copyIntoSlabHi2V7(dst, src.copy_ctx, src.copy_fn, eid, false);
            },
        }
    }

    fn writeExpertDescs(
        dev_opt: ?hal.DeviceHAL,
        t: *const DescTables,
        em: *const ExpertRelMeta,
        eid: u32,
        slot_va: u64,
        last_write: *?LastDescWrite,
    ) !void {
        if (em.w13.is_v7) {
            const d13 = em.makeDescV7W13(slot_va);
            const d2 = em.makeDescV7W2(slot_va);
            if (dev_opt) |dev| {
                if (t.descs_w13_buf) |b13| {
                    const off = t.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V7Desc);
                    try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
                }
                if (t.descs_w2_buf) |b2| {
                    const off = t.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V7Desc);
                    try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
                }
                if (t.v7_w2_tbl_buf) |tb2| {
                    const post_va: u64 = if (em.w2.v7) |v7| SliceRelMeta.hi2V7PostUnrotScaleVa(v7, slot_va) else 0;
                    const off = t.v7_w2_tbl_offset + @as(usize, eid) * t.v7_w2_tbl_stride + t.v7_w2_tbl_post_off;
                    try writeDescTable(dev, tb2, off, std.mem.asBytes(&post_va), last_write);
                }
            } else {
                if (t.emu_v7_descs_w13) |e13| e13[eid] = d13;
                if (t.emu_v7_descs_w2) |e2| e2[eid] = d2;
            }
            return;
        }
        if (em.w13.is_ggml) {
            const d13 = em.makeDescGgmlW13(slot_va);
            const d2 = em.makeDescGgmlW2(slot_va);
            if (dev_opt) |dev| {
                if (t.descs_w13_buf) |b13| {
                    const off = t.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2GgmlDesc);
                    try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
                }
                if (t.descs_w2_buf) |b2| {
                    const off = t.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2GgmlDesc);
                    try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
                }
            } else {
                if (t.emu_ggml_descs_w13) |e13| e13[eid] = d13;
                if (t.emu_ggml_descs_w2) |e2| e2[eid] = d2;
            }
            return;
        }
        if (em.w13.is_fitq) {
            const d13 = em.makeDescFitqW13(slot_va);
            const d2 = em.makeDescFitqW2(slot_va);
            if (dev_opt) |dev| {
                if (t.descs_w13_buf) |b13| {
                    const off = t.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2FitqDesc);
                    try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
                }
                if (t.descs_w2_buf) |b2| {
                    const off = t.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2FitqDesc);
                    try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
                }
            } else {
                if (t.emu_fitq_descs_w13) |e13| e13[eid] = d13;
                if (t.emu_fitq_descs_w2) |e2| e2[eid] = d2;
            }
            return;
        }
        if (em.w13.is_v6) {
            const d13 = em.w13.toDescV6(slot_va);
            const d2 = em.w2.toDescV6(slot_va);
            if (dev_opt) |dev| {
                if (t.descs_w13_buf) |b13| {
                    const off = t.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V6Desc);
                    try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
                }
                if (t.descs_w2_buf) |b2| {
                    const off = t.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V6Desc);
                    try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
                }
            }
            return;
        }
        const d13 = em.makeDescW13(slot_va);
        const d2 = em.makeDescW2(slot_va);
        if (dev_opt) |dev| {
            if (t.descs_w13_buf) |b13| {
                const off = t.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V5Desc);
                try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
            }
            if (t.descs_w2_buf) |b2| {
                const off = t.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V5Desc);
                try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
            }
        } else {
            if (t.emu_descs_w13) |e13| e13[eid] = d13;
            if (t.emu_descs_w2) |e2| e2[eid] = d2;
        }
    }
};

inline fn copyExactChecked(dst: []u8, src: []const u8) !void {
    if (src.len != dst.len) return error.LengthMismatch;
    @memcpy(dst, src);
}

const FitqSpecCopyCtx = struct {
    specs: []const FitqExpertSpec,
    const ExpertSpec = FitqExpertSpec;
    const ExpertLayout = FitqExpertLayout;
    const LayerSource = FitqLayerSource;

    fn sliceToLayout(sp: FitqSliceSpec) FitqSliceLayout {
        return .{
            .r_total = sp.r_total,
            .k_cols = sp.k_cols,
            .code = sp.code,
            .rot_in = sp.rot_in,
            .rot_out = sp.rot_out,
            .flags = sp.flags,
            .unit_bits = sp.unit_bits,
            .fixed_sign_in_va = sp.fixed_sign_in_va,
            .fixed_out_signs_va = sp.fixed_out_signs_va,
            .qdata_len = sp.qdata.len,
            .eff_scale_len = std.mem.sliceAsBytes(sp.eff_scale).len,
            .sign_in_len = if (sp.fixed_sign_in_va == 0) std.mem.sliceAsBytes(sp.sign_in).len else 0,
            .out_signs_len = if (sp.fixed_out_signs_va == 0) std.mem.sliceAsBytes(sp.out_signs).len else 0,
        };
    }

    fn expertToLayout(sp: FitqExpertSpec) !FitqExpertLayout {
        return .{ .w13 = sliceToLayout(sp.w13), .w2 = sliceToLayout(sp.w2) };
    }

    fn layerPageBytes(layouts: []const FitqExpertLayout) !usize {
        return computeFitqLayerPageBytes(layouts);
    }

    fn stage(self: *MoeExpertPager, l: usize, src: FitqLayerSource) !void {
        return self.stageLayerFitq(l, src);
    }

    fn copy(
        ctx_ptr: *const anyopaque,
        eid: usize,
        is_w13: bool,
        qdata_dst: []u8,
        eff_scale_dst: []u8,
        sign_in_dst: []u8,
        out_signs_dst: []u8,
    ) anyerror!void {
        const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
        const sp = if (is_w13) self.specs[eid].w13 else self.specs[eid].w2;
        try copyExactChecked(qdata_dst, sp.qdata);
        try copyExactChecked(eff_scale_dst, std.mem.sliceAsBytes(sp.eff_scale));
        if (sign_in_dst.len > 0) try copyExactChecked(sign_in_dst, std.mem.sliceAsBytes(sp.sign_in));
        if (out_signs_dst.len > 0) try copyExactChecked(out_signs_dst, std.mem.sliceAsBytes(sp.out_signs));
    }
};

const Hi2V7SpecCopyCtx = struct {
    specs: []const Hi2V7ExpertSpec,
    const ExpertSpec = Hi2V7ExpertSpec;
    const ExpertLayout = Hi2V7ExpertLayout;
    const LayerSource = Hi2V7LayerSource;

    fn sliceToLayout(sp: Hi2V7SliceSpec) !Hi2V7SliceLayout {
        const view = try hi2_v7.parseBlob(sp.blob);
        var layout = try hi2V7LayoutFromHeader(
            &view.hdr,
            view.w4nl_lut,
            if (sp.qad_scale_mult) |qm| std.mem.sliceAsBytes(qm).len else 0,
            if (sp.draft_scale) |ds| std.mem.sliceAsBytes(ds).len else 0,
            if (sp.draft_zp) |dz| std.mem.sliceAsBytes(dz).len else 0,
            if (sp.inv_col_scale) |ics| std.mem.sliceAsBytes(ics).len else 0,
        );
        layout.fixed_row_scale_va = sp.fixed_row_scale_va;
        layout.fixed_qad_scale_mult_va = sp.fixed_qad_scale_mult_va;
        layout.fixed_post_unrot_scale_va = sp.fixed_post_unrot_scale_va;
        layout.fixed_exp_u4_va = sp.fixed_exp_u4_va;
        layout.fixed_out_idx_va = sp.fixed_out_idx_va;
        layout.fixed_out_w_va = sp.fixed_out_w_va;
        layout.fixed_out_scale_va = sp.fixed_out_scale_va;
        layout.fixed_draft_scale_va = sp.fixed_draft_scale_va;
        layout.fixed_draft_zp_va = sp.fixed_draft_zp_va;
        layout.fixed_inv_col_scale_va = sp.fixed_inv_col_scale_va;
        return layout;
    }

    fn expertToLayout(sp: Hi2V7ExpertSpec) !Hi2V7ExpertLayout {
        return .{ .w13 = try sliceToLayout(sp.w13), .w2 = try sliceToLayout(sp.w2) };
    }

    fn layerPageBytes(layouts: []const Hi2V7ExpertLayout) !usize {
        return computeHi2V7LayerPageBytes(layouts);
    }

    fn stage(self: *MoeExpertPager, l: usize, src: Hi2V7LayerSource) !void {
        return self.stageLayerHi2V7(l, src);
    }

    fn copy(
        ctx_ptr: *const anyopaque,
        eid: usize,
        is_w13: bool,
        dst: Hi2V7SliceDst,
    ) anyerror!void {
        const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
        const sp = if (is_w13) self.specs[eid].w13 else self.specs[eid].w2;
        const view = try hi2_v7.parseBlob(sp.blob);
        for (view.row_scale) |v| if (!std.math.isFinite(v)) return error.NonFiniteHi2V7Scale;

        try copyExactChecked(dst.codes, std.mem.sliceAsBytes(view.codes));
        if (dst.row_scale.len > 0) try copyExactChecked(dst.row_scale, std.mem.sliceAsBytes(view.row_scale));
        if (sp.qad_scale_mult) |qm| {
            for (qm) |v| if (!std.math.isFinite(v)) return error.NonFiniteHi2V7Scale;
            if (dst.qad_scale_mult.len > 0) try copyExactChecked(dst.qad_scale_mult, std.mem.sliceAsBytes(qm));
            if (dst.post_unrot_scale.len > 0) {
                if (dst.post_unrot_scale.len != view.row_scale.len * @sizeOf(f32)) return error.LengthMismatch;
                for (view.row_scale, qm, 0..) |rs, mult, i| {
                    const prod = rs * mult;
                    if (!std.math.isFinite(prod)) return error.NonFiniteHi2V7Scale;
                    std.mem.writeInt(u32, dst.post_unrot_scale[i * 4 ..][0..4], @bitCast(prod), .little);
                }
            }
        }
        if (dst.exp_u4.len > 0) try copyExactChecked(dst.exp_u4, view.exp_u4);
        if (dst.out_idx.len > 0) try copyExactChecked(dst.out_idx, std.mem.sliceAsBytes(view.out_idx));
        if (dst.out_w.len > 0) try copyExactChecked(dst.out_w, std.mem.sliceAsBytes(view.out_w));
        if (dst.out_scale.len > 0) try copyExactChecked(dst.out_scale, std.mem.sliceAsBytes(view.out_scale));
        if (dst.draft_scale.len > 0) {
            const ds = sp.draft_scale orelse return error.MissingDraftU2Params;
            const dz = sp.draft_zp orelse return error.MissingDraftU2Params;
            for (ds, dz) |s_bits, z_bits| {
                const p = hi2_v7.DraftU2GroupParams{ .scale = s_bits, .zp = z_bits };
                try p.validate();
            }
            try copyExactChecked(dst.draft_scale, std.mem.sliceAsBytes(ds));
        }
        if (dst.draft_zp.len > 0) {
            const dz = sp.draft_zp orelse return error.MissingDraftU2Params;
            try copyExactChecked(dst.draft_zp, std.mem.sliceAsBytes(dz));
        }
        if (dst.inv_col_scale.len > 0) {
            const ics = sp.inv_col_scale orelse return error.LengthMismatch;
            for (ics) |bits| {
                const h: f16 = @bitCast(bits);
                if (!std.math.isFinite(h)) return error.NonFiniteHi2V7Scale;
            }
            try copyExactChecked(dst.inv_col_scale, std.mem.sliceAsBytes(ics));
        }
    }
};

/// 3-tier MoE Expert Weight Pager for Qwen4 (`HI2BLOB2`, `HI2V6`, `HI2BLOB7`, and `FITQ`), patching device
/// descriptor pointers on slot moves.
pub const MoeExpertPager = struct {
    core: ExpertPager(Qwen4Format),
    prefill_bank_generation: u64 = 1,

    pub fn initFromBlobs(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        w13_blobs: []const []const u8,
        w2_blobs: []const []const u8,
        cfg: MoeOffloadConfig,
    ) !MoeExpertPager {
        return .{ .core = try ExpertPager(Qwen4Format).init(allocator, device, q_copy, .{
            .pack = .{
                .w13_blobs = w13_blobs,
                .w2_blobs = w2_blobs,
            },
        }, cfg) };
    }

    fn initFromQuantSpecs(
        comptime CtxT: type,
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        layers_specs: []const []const CtxT.ExpertSpec,
        cfg: MoeOffloadConfig,
    ) !MoeExpertPager {
        if (layers_specs.len == 0 or layers_specs[0].len == 0) return error.InvalidArgs;
        const n_layers = layers_specs.len;
        const n_exp = layers_specs[0].len;

        const page_bytes_per_layer = try allocator.alloc(usize, n_layers);
        defer allocator.free(page_bytes_per_layer);
        const layouts_buf = try allocator.alloc(CtxT.ExpertLayout, n_exp);
        defer allocator.free(layouts_buf);

        for (0..n_layers) |l| {
            if (layers_specs[l].len != n_exp) return error.LengthMismatch;
            for (0..n_exp) |e| layouts_buf[e] = try CtxT.expertToLayout(layers_specs[l][e]);
            page_bytes_per_layer[l] = try CtxT.layerPageBytes(layouts_buf);
        }

        var pager = try MoeExpertPager.initStaged(allocator, device, q_copy, n_layers, n_exp, page_bytes_per_layer, cfg);
        errdefer pager.deinit();
        for (0..n_layers) |l| try pager.stageLayerQuantSpecs(CtxT, l, layers_specs[l]);
        return pager;
    }

    fn stageLayerQuantSpecs(
        self: *MoeExpertPager,
        comptime CtxT: type,
        l: usize,
        specs: []const CtxT.ExpertSpec,
    ) !void {
        if (specs.len != self.core.num_experts) return error.LengthMismatch;
        const layouts = try self.core.allocator.alloc(CtxT.ExpertLayout, specs.len);
        defer self.core.allocator.free(layouts);
        for (specs, 0..) |sp, i| layouts[i] = try CtxT.expertToLayout(sp);
        const ctx = CtxT{ .specs = specs };
        return CtxT.stage(self, l, .{
            .experts = layouts,
            .copy_ctx = &ctx,
            .copy_fn = CtxT.copy,
        });
    }

    pub fn initFromFitqSpecs(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        layers_specs: []const []const FitqExpertSpec,
        cfg: MoeOffloadConfig,
    ) !MoeExpertPager {
        return initFromQuantSpecs(FitqSpecCopyCtx, allocator, device, q_copy, layers_specs, cfg);
    }

    pub fn initFromHi2V7Specs(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        layers_specs: []const []const Hi2V7ExpertSpec,
        cfg: MoeOffloadConfig,
    ) !MoeExpertPager {
        return initFromQuantSpecs(Hi2V7SpecCopyCtx, allocator, device, q_copy, layers_specs, cfg);
    }

    pub fn computeColdRamNoSpillBytes(
        allocator: std.mem.Allocator,
        n_layers: usize,
        n_exp: usize,
        page_bytes_per_layer: []const usize,
        cfg: MoeOffloadConfig,
    ) !u64 {
        return ExpertPager(Qwen4Format).computeColdRamNoSpillBytes(allocator, n_layers, n_exp, page_bytes_per_layer, cfg);
    }

    pub fn computePlannedRamBytes(
        allocator: std.mem.Allocator,
        n_layers: usize,
        n_exp: usize,
        page_bytes_per_layer: []const usize,
        cfg: MoeOffloadConfig,
    ) !u64 {
        return ExpertPager(Qwen4Format).computePlannedRamBytes(allocator, n_layers, n_exp, page_bytes_per_layer, cfg);
    }

    pub fn measurePackLayerPageBytes(
        allocator: std.mem.Allocator,
        w13_blob: []const u8,
        w2_blob: []const u8,
        n_exp: usize,
    ) !usize {
        const parsed = try Qwen4Format.parseLayerMetas(allocator, .{
            .pack = .{
                .w13_blobs = &.{w13_blob},
                .w2_blobs = &.{w2_blob},
            },
        }, 0, n_exp);
        allocator.free(parsed.metas);
        return parsed.page_bytes;
    }

    pub fn initStaged(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        n_layers: usize,
        n_exp: usize,
        page_bytes_per_layer: []const usize,
        cfg: MoeOffloadConfig,
    ) !MoeExpertPager {
        return .{ .core = try ExpertPager(Qwen4Format).initStaged(allocator, device, q_copy, n_layers, n_exp, page_bytes_per_layer, cfg) };
    }

    pub fn stageLayer(self: *MoeExpertPager, l: usize, w13_blob: []const u8, w2_blob: []const u8) !void {
        return self.core.stageLayerFromBlobSet(l, .{
            .pack = .{
                .w13_blobs = &.{w13_blob},
                .w2_blobs = &.{w2_blob},
            },
        }, 0);
    }

    pub fn stageLayerFitq(self: *MoeExpertPager, l: usize, src: FitqLayerSource) !void {
        return self.core.stageLayerFromBlobSet(l, .{ .fitq = &.{src} }, 0);
    }

    pub fn stageLayerHi2V7(self: *MoeExpertPager, l: usize, src: Hi2V7LayerSource) !void {
        return self.core.stageLayerFromBlobSet(l, .{ .hi2v7 = &.{src} }, 0);
    }

    pub fn stageLayerHi2V7Specs(self: *MoeExpertPager, l: usize, specs: []const Hi2V7ExpertSpec) !void {
        return self.stageLayerQuantSpecs(Hi2V7SpecCopyCtx, l, specs);
    }

    pub fn stageLayerFitqSpecs(self: *MoeExpertPager, l: usize, specs: []const FitqExpertSpec) !void {
        return self.stageLayerQuantSpecs(FitqSpecCopyCtx, l, specs);
    }

    pub fn deinit(self: *MoeExpertPager) void {
        self.core.deinit();
    }

    pub fn attachLayerDescTables(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_buf: hal.GpuBuf,
        w13_off: usize,
        w2_buf: hal.GpuBuf,
        w2_off: usize,
    ) void {
        self.core.layers[layer_idx].tables.descs_w13_buf = w13_buf;
        self.core.layers[layer_idx].tables.descs_w13_offset = w13_off;
        self.core.layers[layer_idx].tables.descs_w2_buf = w2_buf;
        self.core.layers[layer_idx].tables.descs_w2_offset = w2_off;
    }

    pub fn attachLayerV7W2PostUnrotTable(
        self: *MoeExpertPager,
        layer_idx: usize,
        buf: hal.GpuBuf,
        off: usize,
        entry_stride: usize,
        post_unrot_off: usize,
    ) void {
        self.core.layers[layer_idx].tables.v7_w2_tbl_buf = buf;
        self.core.layers[layer_idx].tables.v7_w2_tbl_offset = off;
        self.core.layers[layer_idx].tables.v7_w2_tbl_stride = entry_stride;
        self.core.layers[layer_idx].tables.v7_w2_tbl_post_off = post_unrot_off;
    }

    pub fn attachHostEmuDescs(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2Hi2V5Desc,
        w2_descs: []abi.Hix2Hi2V5Desc,
    ) void {
        self.core.layers[layer_idx].tables.emu_descs_w13 = w13_descs;
        self.core.layers[layer_idx].tables.emu_descs_w2 = w2_descs;
    }

    pub fn attachHostEmuFitqDescs(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2FitqDesc,
        w2_descs: []abi.Hix2FitqDesc,
    ) void {
        self.core.layers[layer_idx].tables.emu_fitq_descs_w13 = w13_descs;
        self.core.layers[layer_idx].tables.emu_fitq_descs_w2 = w2_descs;
    }

    pub fn attachHostEmuGgmlDescs(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2GgmlDesc,
        w2_descs: []abi.Hix2GgmlDesc,
    ) void {
        self.core.layers[layer_idx].tables.emu_ggml_descs_w13 = w13_descs;
        self.core.layers[layer_idx].tables.emu_ggml_descs_w2 = w2_descs;
    }

    pub fn attachHostEmuHi2V7Descs(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2Hi2V7Desc,
        w2_descs: []abi.Hix2Hi2V7Desc,
    ) void {
        self.core.layers[layer_idx].tables.emu_v7_descs_w13 = w13_descs;
        self.core.layers[layer_idx].tables.emu_v7_descs_w2 = w2_descs;
    }

    pub fn getExpertActiveSlotVa(self: *const MoeExpertPager, layer_idx: usize, eid: u32) ?u64 {
        if (layer_idx >= self.core.num_layers or eid >= self.core.num_experts) return null;
        const lp = &self.core.layers[layer_idx];
        const ova = lp.outlier_vas[eid];
        if (ova != 0) return ova;
        const ava = lp.active_slot_va[eid];
        if (ava != 0) return ava;
        const e = lp.pool.entries[eid];
        if (e.tier == .vram and e.vram_slot != vpage.NONE) {
            return lp.pool.vramSlotVa(e.vram_slot);
        }
        return null;
    }

    pub fn layerVramSlots(self: *const MoeExpertPager, layer_idx: usize) usize {
        return self.core.layerVramSlots(layer_idx);
    }

    pub fn unpinLayer(self: *MoeExpertPager, layer_idx: usize) void {
        self.core.unpinLayer(layer_idx);
    }

    pub fn unpinAllLayers(self: *MoeExpertPager) void {
        self.core.unpinAllLayers();
    }

    pub fn pollLayerCompletions(self: *MoeExpertPager, layer_idx: usize) void {
        self.core.pollLayerCompletions(layer_idx);
    }

    pub fn isExpertResidentInVram(self: *const MoeExpertPager, layer_idx: usize, eid: u32) bool {
        return self.core.isExpertResidentInVram(layer_idx, eid);
    }

    pub fn hasExpertHostRamSlab(self: *const MoeExpertPager, layer_idx: usize, eid: u32) bool {
        return self.core.hasExpertHostRamSlab(layer_idx, eid);
    }

    /// Publish an initialized FITQ2 cold layer in GPU-cacheable host memory.
    /// The caller uses this only for static placement, before creating any
    /// descriptors for the RAM pages. Prefill and decode only read this slab.
    pub fn publishImmutableFitqRam(self: *MoeExpertPager, layer_idx: usize) !void {
        const pool = &self.core.layers[layer_idx].pool;
        const pinned = pool.ram_buf orelse return;
        const dev = self.core.device orelse return error.Unsupported;
        if (pool.cfg.disk_fd != null) return error.Unsupported;
        const src = pinned.host_ptr orelse return error.Unsupported;
        const cached = try dev.allocMem(pinned.dev_idx, pinned.size, .host_gpu_cached);
        errdefer dev.freeMem(cached);
        try dev.copyH2D(cached, 0, src[0..pinned.size]);
        pool.ram_buf = cached;
        dev.freeMem(pinned);
    }

    pub fn getExpertRamSlabSlice(self: *MoeExpertPager, layer_idx: usize, eid: u32) ?[]u8 {
        return self.core.getExpertRamSlabSlice(layer_idx, eid);
    }

    pub fn getExpertRamSlabGpuVa(self: *const MoeExpertPager, layer_idx: usize, eid: u32) u64 {
        return self.core.getExpertRamSlabGpuVa(layer_idx, eid);
    }

    pub fn getExpertMeta(self: *const MoeExpertPager, layer_idx: usize, eid: u32) *const ExpertRelMeta {
        return self.core.getExpertMeta(layer_idx, eid);
    }

    pub fn prepareLayerExperts(self: *MoeExpertPager, layer_idx: usize, expert_ids: []const u32, q_compute: ?hal.QueueHandle) !void {
        return self.core.prepareLayerExperts(layer_idx, expert_ids, q_compute);
    }

    pub fn beginPrepareLayerExpertsEx(self: *MoeExpertPager, layer_idx: usize, expert_ids: []const u32, is_scan: bool) !PrepareHandle {
        return self.core.beginPrepareLayerExpertsEx(layer_idx, expert_ids, is_scan);
    }

    pub fn finishPrepareLayerExperts(self: *MoeExpertPager, handle: PrepareHandle, q_compute: ?hal.QueueHandle) !void {
        return self.core.finishPrepareLayerExperts(handle, q_compute);
    }

    pub fn prepareLayerExpertsEx(self: *MoeExpertPager, layer_idx: usize, expert_ids: []const u32, q_compute: ?hal.QueueHandle, is_scan: bool) !void {
        return self.core.prepareLayerExpertsEx(layer_idx, expert_ids, q_compute, is_scan);
    }

    pub fn prefetchWaveExperts(self: *MoeExpertPager, layer_idx: usize, next_wave_ids: []const u32) !usize {
        return self.core.prefetchWaveExperts(layer_idx, next_wave_ids);
    }

    pub fn prefetchLayerExperts(self: *MoeExpertPager, layer_idx: usize, pred_ids: []const u32) !void {
        return self.core.prefetchLayerExperts(layer_idx, pred_ids);
    }

    pub fn rebalanceStep(self: *MoeExpertPager, active_layer: ?usize) !usize {
        return self.core.rebalanceStep(active_layer);
    }

    pub fn maybeRebalance(self: *MoeExpertPager) !void {
        return self.core.maybeRebalance();
    }

    pub fn canUsePrefillDualStage(self: *const MoeExpertPager) bool {
        return self.core.canUsePrefillDualStage();
    }

    pub const PrefillBankLoan = struct {
        va: u64,
        slots: usize,
        slot_bytes: usize,
        generation: u64,
    };

    pub fn idlePrefillBank(self: *const MoeExpertPager) ?PrefillBankLoan {
        const core = &self.core;
        if (!core.canUsePrefillDualStage() or core.dual_stage_active_layer[0] != null or
            core.dual_stage_active_layer[1] != null or core.dual_stage_ready_sig[0] != null or
            core.dual_stage_ready_sig[1] != null or core.dual_stage_free_sig[0] != null or
            core.dual_stage_free_sig[1] != null) return null;
        const bytes = core.dual_stage_base_va[1] - core.dual_stage_base_va[0];
        return .{
            .va = core.dual_stage_base_va[0],
            .slots = core.dual_stage_cap,
            .slot_bytes = @intCast(bytes / core.dual_stage_cap),
            .generation = self.prefill_bank_generation,
        };
    }

    /// Give a fixed, per-layer RAM pager its own two cold-expert staging banks.
    pub fn reserveFixedPrefillStage(self: *MoeExpertPager, cold_slots: usize, bank_bytes: usize, kind: hal.MemKind) !void {
        if (cold_slots == 0) return;
        const core = &self.core;
        if (core.dual_stage_cap != 0 or core.disk_fd != null or core.q_copy == null or bank_bytes == 0) return error.InvalidArgs;
        const dev = core.device orelse return error.InvalidGpu;
        const vram = try dev.allocMem(core.dev_idx, try std.math.mul(usize, 2, bank_bytes), kind);
        errdefer dev.freeMem(vram);
        const blit = try dev.allocMem(core.dev_idx, try prefillBlitBytes(core.num_layers, core.num_experts), .host_pinned);
        core.dual_stage_cap = cold_slots;
        core.dual_stage_base_va = .{ vram.va, vram.va + bank_bytes };
        core.dual_stage_vram_buf = vram;
        core.dual_stage_blit_buf = blit;
    }

    /// Descriptor indices follow routing IDs even when the fixed pages are placed by heat.
    pub fn attachPrefillDescIds(self: *MoeExpertPager, layer_idx: usize, ids: []const u32) !void {
        const core = &self.core;
        if (layer_idx >= core.num_layers or ids.len != core.num_experts) return error.InvalidArgs;
        const lp = &core.layers[layer_idx];
        if (lp.prefill_desc_ids.len > 0) return error.AlreadyStaged;
        var seen = try std.DynamicBitSet.initEmpty(core.allocator, ids.len);
        defer seen.deinit();
        var identity = true;
        for (ids, 0..) |id, pos| {
            if (id >= ids.len or seen.isSet(id)) return error.InvalidArgs;
            seen.set(id);
            identity = identity and id == pos;
        }
        if (!identity) lp.prefill_desc_ids = try core.allocator.dupe(u32, ids);
    }

    pub fn drainAllPoolsAndUnpin(self: *MoeExpertPager) !void {
        return self.core.drainAllPoolsAndUnpin();
    }

    pub fn beginPrefillColdStage(self: *MoeExpertPager, layer_idx: usize) !void {
        self.prefill_bank_generation +%= 1;
        return self.core.beginPrefillColdStage(layer_idx);
    }

    pub fn invalidatePrefillBankLoanCache(self: *MoeExpertPager) void {
        self.prefill_bank_generation +%= 1;
    }

    pub fn waitPrefillColdStage(self: *MoeExpertPager, layer_idx: usize, q_compute: hal.QueueHandle) !void {
        return self.core.waitPrefillColdStage(layer_idx, q_compute);
    }

    pub fn releasePrefillColdStage(self: *MoeExpertPager, layer_idx: usize, q_compute: hal.QueueHandle) !void {
        return self.core.releasePrefillColdStage(layer_idx, q_compute);
    }

    pub fn drainPrefillColdStage(self: *MoeExpertPager, q_compute: hal.QueueHandle) !void {
        return self.core.drainPrefillColdStage(q_compute);
    }

    pub fn getExpertRamSlab(self: *MoeExpertPager, layer_idx: usize, eid: u32) ?[]const u8 {
        if (layer_idx >= self.core.num_layers or eid >= self.core.num_experts) return null;
        const lp = &self.core.layers[layer_idx];
        const e = lp.pool.entries[eid];
        if (e.ram_slot == vpage.NONE or e.disk_loading) return null;
        return lp.pool.ramSlotSlice(e.ram_slot);
    }

    pub fn partitionHybridRoute(self: *MoeExpertPager, layer_idx: usize, rids: []const u32) HybridRoutePartition {
        std.debug.assert(rids.len <= 16);
        var out = HybridRoutePartition{};
        for (rids, 0..) |eid, ki| {
            if (self.isExpertResidentInVram(layer_idx, eid)) {
                out.gpu_eids[out.n_gpu] = eid;
                out.gpu_orig_k[out.n_gpu] = ki;
                out.n_gpu += 1;
            } else if (self.getExpertRamSlab(layer_idx, eid)) |slab| {
                if (self.getExpertMeta(layer_idx, eid).supportsCpuColdEval()) {
                    out.cold_eids[out.n_cold] = eid;
                    out.cold_orig_k[out.n_cold] = ki;
                    out.cold_slabs[out.n_cold] = slab;
                    out.n_cold += 1;
                } else {
                    // Unsupported cold expert (e.g. rot_out == 128) stays on GPU path; RAM copy avoids disk miss.
                    out.gpu_eids[out.n_gpu] = eid;
                    out.gpu_orig_k[out.n_gpu] = ki;
                    out.n_gpu += 1;
                }
            } else {
                out.has_disk_miss = true;
                out.gpu_eids[out.n_gpu] = eid;
                out.gpu_orig_k[out.n_gpu] = ki;
                out.n_gpu += 1;
            }
        }
        return out;
    }

    /// Records a CPU-evaluated cold hit; returns true and launches non-blocking H2D promotion
    /// when `cold_hits >= promote_hits` and the page is idle in RAM.
    pub fn recordColdMissAndMaybePromote(self: *MoeExpertPager, layer_idx: usize, eid: u32, promote_hits: u8) !bool {
        const lp = &self.core.layers[layer_idx];
        const e = &lp.pool.entries[eid];
        e.cold_hits +|= 1;
        self.core.cpu_cold_evals += 1;
        lp.miss_ema_q8 = (lp.miss_ema_q8 * 15 + 256) >> 4;
        if (e.cold_hits >= promote_hits and e.tier == .ram and e.transfer == .idle and e.ram_slot != vpage.NONE) {
            e.cold_hits = 0;
            _ = try lp.pool.prefetchManyH2D(&.{eid});
            if (e.vram_slot != vpage.NONE) {
                const slot_va = lp.pool.vramSlotVa(e.vram_slot);
                if (lp.cached_slot_va[eid] != slot_va) {
                    var last_write: ?LastDescWrite = null;
                    try Qwen4Format.writeExpertDescs(self.core.device, &lp.tables, &lp.metas[eid], eid, slot_va, &last_write);
                    try flushDescBar(self.core.device, last_write);
                    lp.cached_slot_va[eid] = slot_va;
                    lp.active_slot_va[eid] = slot_va;
                }
            }
            return true;
        }
        return false;
    }

    pub fn snapshotStats(self: *const MoeExpertPager) MoeOffloadStats {
        return self.core.snapshotStats();
    }

    pub fn ssdOffloadActive(self: *const MoeExpertPager) bool {
        return self.core.ssdOffloadActive();
    }

    pub fn p2pDmaReport(self: *const MoeExpertPager) ?*const ssd_expert_store.P2pDmaReport {
        return self.core.p2pDmaReport();
    }

    pub fn logP2pDmaDiagnostic(self: *const MoeExpertPager, out: anytype) !void {
        return self.core.logP2pDmaDiagnostic(out);
    }

    pub fn verifySsdExpert(self: *MoeExpertPager, l: usize, eid: usize, dst: []align(vpage.DISK_ALIGN) u8) ![]const u8 {
        return self.core.verifySsdExpert(l, eid, dst);
    }

    pub fn ssdSlotOffset(self: *const MoeExpertPager, l: usize, eid: usize) !u64 {
        return self.core.ssdSlotOffset(l, eid);
    }

    pub fn queueColdPrefetchCandidate(
        self: *const MoeExpertPager,
        queue: *nvme_pager.HysteresisPrefetchQueue,
        cold_hits: *nvme_pager.ColdHitTable,
        layer_idx: usize,
        eid: u32,
        is_scan: bool,
    ) !nvme_pager.EnqueueStatus {
        return self.core.queueColdPrefetchCandidate(queue, cold_hits, layer_idx, eid, is_scan);
    }

    /// Full-pager residency check (O(num_layers * num_experts)); intended for
    /// initialization/diagnostics. Hot per-step paths use `areRoutedExpertsResident()`.
    pub fn isResidentFastPath(self: *const MoeExpertPager) bool {
        if (self.core.disk_fd != null or self.core.ssd_store != null) return false;
        for (0..self.core.num_layers) |l| {
            for (0..self.core.num_experts) |eid| {
                if (!self.isExpertResidentInVram(l, @intCast(eid))) return false;
            }
        }
        return true;
    }

    /// Bounded O(routed_experts.len) check verifying that every routed expert
    /// for `layer_idx` is currently resident and idle in VRAM (no disk/SSD backing).
    pub fn areRoutedExpertsResident(
        self: *const MoeExpertPager,
        layer_idx: usize,
        routed_experts: []const u32,
    ) bool {
        if (self.core.disk_fd != null or self.core.ssd_store != null) return false;
        if (layer_idx >= self.core.num_layers) return false;
        for (routed_experts) |eid| {
            if (eid >= self.core.num_experts) return false;
            if (!self.isExpertResidentInVram(layer_idx, eid)) return false;
        }
        return true;
    }

    /// Opt-in Wave F1+F3 bridge: partitions routed experts into GPU-resident vs
    /// RAM-backed CPU-cold sets and populates a `DefaultHybridDeque` with hot/resident
    /// experts at `head` (GPU) and CPU-eligible cold/RAM experts at `tail` (CPU).
    pub fn partitionHybridRouteWithDeque(
        self: *MoeExpertPager,
        layer_idx: usize,
        rids: []const u32,
        gate_weights: []const f32,
        deque: *hybrid_deque.DefaultHybridDeque,
    ) !HybridRoutePartition {
        const part = self.partitionHybridRoute(layer_idx, rids);
        var items: [16]hybrid_deque.ExpertWorkItem = undefined;
        var n: usize = 0;

        for (0..part.n_gpu) |i| {
            const orig_k = part.gpu_orig_k[i];
            const eid = part.gpu_eids[i];
            items[n] = .{
                .pair_idx = @intCast(orig_k),
                .orig_pid = @intCast(orig_k),
                .eid = eid,
                .gate_weight = if (orig_k < gate_weights.len) gate_weights[orig_k] else 1.0,
                .vram_resident = self.isExpertResidentInVram(layer_idx, eid),
                .host_resident = self.hasExpertHostRamSlab(layer_idx, eid),
                .cpu_eligible = false,
            };
            n += 1;
        }
        for (0..part.n_cold) |i| {
            const orig_k = part.cold_orig_k[i];
            items[n] = .{
                .pair_idx = @intCast(orig_k),
                .orig_pid = @intCast(orig_k),
                .eid = part.cold_eids[i],
                .gate_weight = if (orig_k < gate_weights.len) gate_weights[orig_k] else 1.0,
                .vram_resident = false,
                .host_resident = true,
                .cpu_eligible = true,
            };
            n += 1;
        }

        if (n > 0) {
            _ = try deque.submitBatchIfIdle(items[0..n]);
        } else {
            _ = deque.resetIfIdle();
        }
        return part;
    }

    /// Opt-in Wave F-INT step hook tying `SelfTuningOffloadController`, Wave F2
    /// `PrecisionDowngradePolicy`, Wave F1 `HybridExpertDeque`, and Wave F3
    /// `WorkloadPhase` alignment across `pcie_pacer` and `vram_arbiter`.
    /// Fully resident pagers short-circuit immediately with zero mutation/overhead.
    pub fn evaluateWaveFStep(
        self: *const MoeExpertPager,
        coord: anytype,
        input: moe_prefetch_policy.WaveFStepInput,
        pacer_opt: anytype,
        arbiter_opt: ?*vram_arbiter.SdmaPriorityArbiter,
        out_promotions: []moe_prefetch_policy.PromotionDecision,
        out_cold: []moe_prefetch_policy.WaveFColdDispatch,
    ) moe_prefetch_policy.WaveFStepSummary {
        if (input.kfd_evicted_ms_delta == 0 and self.areRoutedExpertsResident(input.layer, input.routed_experts)) {
            const cur_phase = coord.ctrl.phase;
            const cacheless = (input.usable_vram_bytes > 0) and
                cache_aware_router.shouldEnableCachelessMode(input.kv_used_bytes, input.usable_vram_bytes);
            const phase_tag = moe_prefetch_policy.resolveTransportPhaseTag(cur_phase, cacheless, false);
            syncTransportPhase(pacer_opt, arbiter_opt, phase_tag);
            var unique_hits: usize = 0;
            for (input.routed_experts, 0..) |eid, i| {
                if (std.mem.indexOfScalar(u32, input.routed_experts[0..i], eid) == null) {
                    unique_hits += 1;
                }
            }
            if (!coord.ctrl.budget.fully_resident) {
                for (0..unique_hits) |_| coord.budget_ctrl.recordAccess(true);
            }
            const eff_max_depth = if (cacheless)
                coord.budget_ctrl.cfg.min_depth
            else
                coord.budget_ctrl.current_max_depth;
            return .{
                .offload_phase = cur_phase,
                .transport_phase_tag = phase_tag,
                .cacheless_kv_mode = cacheless,
                .budget_max_depth = eff_max_depth,
                .promotions_planned = 0,
                .cold_dispatches = 0,
                .resident_hits = unique_hits,
                .bytes_saved = 0,
            };
        }

        var eff_input = input;
        var host_res_buf: [hybrid_deque.DefaultHybridDeque.capacity]bool = undefined;
        var cpu_elig_buf: [hybrid_deque.DefaultHybridDeque.capacity]bool = undefined;
        const need_host = (input.host_resident_mask == null);
        const need_cpu = (input.cpu_eligible_mask == null);
        if ((need_host or need_cpu) and input.layer < self.core.num_layers) {
            const n = @min(input.routed_experts.len, host_res_buf.len);
            for (0..n) |i| {
                const eid = input.routed_experts[i];
                if (eid >= self.core.num_experts) {
                    if (need_host) host_res_buf[i] = false;
                    if (need_cpu) cpu_elig_buf[i] = false;
                    continue;
                }
                const has_ram = if (input.host_resident_mask) |hm|
                    (if (i < hm.len) hm[i] else false)
                else
                    self.hasExpertHostRamSlab(input.layer, eid);
                if (need_host) host_res_buf[i] = has_ram;
                if (need_cpu) cpu_elig_buf[i] = has_ram and self.getExpertMeta(input.layer, eid).supportsCpuColdEval();
            }
            if (need_host) eff_input.host_resident_mask = host_res_buf[0..n];
            if (need_cpu) eff_input.cpu_eligible_mask = cpu_elig_buf[0..n];
        }

        const summary = coord.evaluateStep(eff_input, out_promotions, out_cold);
        syncTransportPhase(pacer_opt, arbiter_opt, summary.transport_phase_tag);
        return summary;
    }
};

/// Maps a unified Wave F3 phase tag (`0/1/2`) to `pcie_pacer.WorkloadPhase`.
pub inline fn workloadPhaseForTransport(phase_tag: u8) pcie_pacer.WorkloadPhase {
    return switch (phase_tag) {
        moe_prefetch_policy.TRANSPORT_PHASE_DECODE_KV_URGENT => .decode_kv_urgent,
        moe_prefetch_policy.TRANSPORT_PHASE_DECODE_MOE_URGENT => .decode_moe_urgent,
        else => .prefill_balanced,
    };
}

/// Maps a unified Wave F3 phase tag (`0/1/2`) to `vram_arbiter.WorkloadPhase`.
pub inline fn workloadPhaseForArbiter(phase_tag: u8) vram_arbiter.WorkloadPhase {
    return switch (phase_tag) {
        moe_prefetch_policy.TRANSPORT_PHASE_DECODE_KV_URGENT => .decode_kv_urgent,
        moe_prefetch_policy.TRANSPORT_PHASE_DECODE_MOE_URGENT => .decode_moe_urgent,
        else => .prefill_balanced,
    };
}

/// Synchronizes Wave F3 `PciePacer` and `SdmaPriorityArbiter` onto one shared
/// `WorkloadPhase` so `.bulk` (SDMA0 KV) and `.prefetch` (SDMA1 MoE) never invert.
pub fn syncTransportPhase(
    pacer_opt: anytype,
    arbiter_opt: ?*vram_arbiter.SdmaPriorityArbiter,
    phase_tag: u8,
) void {
    const pacer_phase = workloadPhaseForTransport(phase_tag);
    const arb_phase = workloadPhaseForArbiter(phase_tag);
    if (@TypeOf(pacer_opt) != @TypeOf(null)) {
        switch (@typeInfo(@TypeOf(pacer_opt))) {
            .optional => if (pacer_opt) |p| p.setWorkloadPhase(pacer_phase),
            else => pacer_opt.setWorkloadPhase(pacer_phase),
        }
    }
    if (arbiter_opt) |arb| arb.setWorkloadPhase(arb_phase);
}

pub const WaveFRamPoolAlloc = struct {
    hint: moe_prefetch_policy.RamPoolPlacementHint,
    slab: numa_pool.NumaSlab,
};

/// Computes a `#510` NUMA/PCIe-switch locality hint and allocates the backing
/// host-RAM slab via Wave F3's `numa_pool` (portable fallback on non-NUMA/macOS).
pub fn planAndAllocWaveFRamPool(
    allocator: std.mem.Allocator,
    ranks: []const moe_prefetch_policy.RankTopoInput,
    rank_idx: usize,
    bytes: usize,
    opts: numa_pool.AllocOpts,
) !WaveFRamPoolAlloc {
    if (rank_idx >= ranks.len) return error.OutOfBounds;
    var hints: [moe_prefetch_policy.DEFAULT_MAX_TOPOLOGY_RANKS]moe_prefetch_policy.RamPoolPlacementHint = undefined;
    _ = try moe_prefetch_policy.planRamPoolLocality(ranks, &hints);
    const hint = hints[rank_idx];
    const slab = try moe_prefetch_policy.allocRamPoolForHint(allocator, hint, bytes, opts);
    return .{ .hint = hint, .slab = slab };
}

pub const ExpertWavePlan = struct {
    uniq_n: usize = 0,
    resident_n: usize = 0,
};

fn sortWaveSliceByFreqDesc(eids: []u32, counts: []const u32) void {
    var i: usize = 1;
    while (i < eids.len) : (i += 1) {
        const key = eids[i];
        const kc: u32 = if (key < counts.len) counts[key] else 1;
        var j: usize = i;
        while (j > 0) {
            const prev = eids[j - 1];
            const pc: u32 = if (prev < counts.len) counts[prev] else 1;
            if (pc > kc or (pc == kc and prev <= key)) break;
            eids[j] = prev;
            j -= 1;
        }
        eids[j] = key;
    }
}

/// Deduplicates active IDs from `src` into `dst`, skipping `abi.HIX2_MOE_SKIP_EID`
/// and preserving first-seen order.
pub fn dedupU32Into(src: []const u32, dst: []u32) usize {
    var bits: [16]u64 = @splat(0);
    var n: usize = 0;
    for (src) |v| {
        if (v == abi.HIX2_MOE_SKIP_EID) continue;
        if (n >= dst.len) break;
        if (v < 1024) {
            const w = v >> 6;
            const mask = @as(u64, 1) << @as(u6, @intCast(v & 63));
            if ((bits[w] & mask) != 0) continue;
            bits[w] |= mask;
        } else {
            if (std.mem.indexOfScalar(u32, dst[0..n], v) != null) continue;
        }
        dst[n] = v;
        n += 1;
    }
    return n;
}

/// Deduplicates active experts from `raw_rids` into `out_uniq_eids`, partitioning
/// VRAM-resident experts first (`[0..resident_n)`) and ordering cold experts
/// (`[resident_n..uniq_n)`) by descending pair frequency so repeated experts fill
/// earlier waves without evicting hot resident slots.
pub fn planResidentFirstWaves(
    pager: anytype,
    layer_idx: usize,
    raw_rids: []const u32,
    n_exp: u32,
    ep_w: u32,
    ep_r: u32,
    out_uniq_eids: []u32,
) ExpertWavePlan {
    if (n_exp == 0 or out_uniq_eids.len == 0) return .{};
    var seen_bits: [16]u64 = @splat(0);
    var counts: [1024]u32 = @splat(0);
    var uniq_n: usize = 0;

    for (raw_rids) |raw| {
        if (raw == abi.HIX2_MOE_SKIP_EID) continue;
        const geid = raw % n_exp;
        const eid: u32 = if (ep_w > 1) blk_ep: {
            if ((geid % ep_w) != ep_r) continue;
            break :blk_ep geid / ep_w;
        } else geid;

        if (eid < 1024) {
            const w = eid >> 6;
            const mask = @as(u64, 1) << @intCast(eid & 63);
            counts[eid] += 1;
            if ((seen_bits[w] & mask) != 0) continue;
            if (uniq_n >= out_uniq_eids.len) continue;
            seen_bits[w] |= mask;
        } else {
            if (std.mem.indexOfScalar(u32, out_uniq_eids[0..uniq_n], eid) != null) continue;
            if (uniq_n >= out_uniq_eids.len) continue;
        }
        out_uniq_eids[uniq_n] = eid;
        uniq_n += 1;
    }

    var res_end: usize = 0;
    for (0..uniq_n) |ui| {
        const eid = out_uniq_eids[ui];
        if (pager.isExpertResidentInVram(layer_idx, eid)) {
            const tmp = out_uniq_eids[res_end];
            out_uniq_eids[res_end] = eid;
            out_uniq_eids[ui] = tmp;
            res_end += 1;
        }
    }

    sortWaveSliceByFreqDesc(out_uniq_eids[0..res_end], &counts);
    sortWaveSliceByFreqDesc(out_uniq_eids[res_end..uniq_n], &counts);
    return .{ .uniq_n = uniq_n, .resident_n = res_end };
}

/// Builds a wave-masked copy of `raw_rids` into `out_wave_rids` where pairs not
/// belonging to `wave_eids` (or to another EP rank) are rewritten to
/// `abi.HIX2_MOE_SKIP_EID`. Returns the number of active pairs in this wave.
pub fn buildWaveRids(
    raw_rids: []const u32,
    out_wave_rids: []u32,
    wave_eids: []const u32,
    n_exp: u32,
    ep_w: u32,
    ep_r: u32,
) usize {
    std.debug.assert(out_wave_rids.len >= raw_rids.len);
    if (n_exp == 0 or wave_eids.len == 0) {
        @memset(out_wave_rids[0..raw_rids.len], abi.HIX2_MOE_SKIP_EID);
        return 0;
    }
    var seen_bits: [16]u64 = @splat(0);
    var has_high = false;
    for (wave_eids) |eid| {
        if (eid < 1024) {
            seen_bits[eid >> 6] |= (@as(u64, 1) << @intCast(eid & 63));
        } else {
            has_high = true;
        }
    }

    var active_pairs: usize = 0;
    for (raw_rids, 0..) |raw, pi| {
        var keep = false;
        if (raw != abi.HIX2_MOE_SKIP_EID) {
            const geid = raw % n_exp;
            const on_rank = (ep_w <= 1) or ((geid % ep_w) == ep_r);
            if (on_rank) {
                const eid = if (ep_w > 1) (geid / ep_w) else geid;
                keep = if (eid < 1024)
                    ((seen_bits[eid >> 6] & (@as(u64, 1) << @intCast(eid & 63))) != 0)
                else if (has_high)
                    (std.mem.indexOfScalar(u32, wave_eids, eid) != null)
                else
                    false;
            }
        }
        if (keep) {
            out_wave_rids[pi] = raw;
            active_pairs += 1;
        } else {
            out_wave_rids[pi] = abi.HIX2_MOE_SKIP_EID;
        }
    }
    return active_pairs;
}

pub const Ds41ExpertFormat = enum {
    hi2v6,
    mxfp4,
    mxfp8,
};

pub const Ds41LayerGeom = struct {
    slot_stride_bytes: usize,
    total_expert_bytes: usize = 0,
    // For MXFP4/MXFP8 fixed-stride layouts (0 for variable-size HI2 v6 blobs):
    w1_q_bytes: usize = 0,
    w1_sc_bytes: usize = 0,
    w3_q_bytes: usize = 0,
    w3_sc_bytes: usize = 0,
    w2_q_bytes: usize = 0,
    w2_sc_bytes: usize = 0,
};

fn ds41Align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn relocateDs41Hi2V6Desc(rel: abi.Hix2Hi2V6Desc, base_va: u64) abi.Hix2Hi2V6Desc {
    var d = rel;
    if (d.codes_va != 0) d.codes_va += base_va;
    if (d.tile_off_va != 0) d.tile_off_va += base_va;
    if (d.tile_cid_va != 0) d.tile_cid_va += base_va;
    if (d.row_scale_va != 0) d.row_scale_va += base_va;
    if (d.blk_scale_va != 0) d.blk_scale_va += base_va;
    return d;
}

/// 3-tier MoE Expert Pager for DeepSeek-V4.1 (`HI2 v6.x`, `MXFP4`, `MXFP8`).
/// All routed weights are read-only, so evictions are zero-D2H clean overwrites.
/// Host slabs reside in RAM up to `ram_budget_mb` and transparently spill overflow
/// experts to an unlinked/exclusive scratch file when provided.
pub const Ds41MoePager = struct {
    pub const NONE: u32 = vpage.NONE;

    pub const ExpertRec = struct {
        tier: vpage.Tier = .none,
        ram_buf: ?[]align(4096) u8 = null,
        disk_off: u64 = 0,
        bytes_len: usize = 0,
        // HI2 v6 relative descriptors (base_va = 0) and sub-slot offsets:
        rel_w1: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc),
        rel_w3: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc),
        rel_w2: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc),
        off_w1: usize = 0,
        off_w3: usize = 0,
        off_w2: usize = 0,
        len_w1: usize = 0,
        len_w3: usize = 0,
        len_w2: usize = 0,
    };

    pub const MxfpVramLayout = struct {
        w1_q_off: usize,
        w1_q_stride: usize,
        w1_sc_off: usize,
        w1_sc_stride: usize,
        w3_q_off: usize,
        w3_q_stride: usize,
        w3_sc_off: usize,
        w3_sc_stride: usize,
        w2_q_off: usize,
        w2_q_stride: usize,
        w2_sc_off: usize,
        w2_sc_stride: usize,
        total_bytes: usize,
    };

    pub const LayerState = struct {
        geom: Ds41LayerGeom,
        slots: usize,
        pinned_slots: usize = 0,
        vram_buf: ?hal.GpuBuf = null,
        emu_vram: ?[]u8 = null,
        vram_va: u64 = 0,
        mxfp: ?MxfpVramLayout = null,
        descs_buf: ?hal.GpuBuf = null,
        emu_w1_descs: ?[]abi.Hix2Hi2V6Desc = null,
        emu_w3_descs: ?[]abi.Hix2Hi2V6Desc = null,
        emu_w2_descs: ?[]abi.Hix2Hi2V6Desc = null,
        w1_descs_va: u64 = 0,
        w3_descs_va: u64 = 0,
        w2_descs_va: u64 = 0,
        eid_to_slot: []u32,
        slot_to_eid: []u32,
        slot_last_used: []u64,
        experts: []ExpertRec,
    };

    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    dev_idx: u32 = 0,
    format: Ds41ExpertFormat,
    n_experts: usize,
    layers: []LayerState,
    ram_budget_bytes: usize,
    ram_used_bytes: usize = 0,
    disk_fd: ?util.common.Fd = null,
    disk_path_z: ?[:0]u8 = null,
    disk_cursor: u64 = 0,
    clock: u64 = 0,
    stage_tmp: ?[]align(4096) u8 = null,
    sdma_stage_buf: ?hal.GpuBuf = null,
    sdma_sig: ?hal.Signal = null,
    sdma_segs: []hal.SdmaCopySeg = &.{},
    sdma_cursor: usize = 0,
    sdma_seg_len: usize = 0,
    stats: MoeOffloadStats = .{},

    pub fn computeMxfpLayout(geom: Ds41LayerGeom, slots: usize) MxfpVramLayout {
        const s1q = ds41Align256(geom.w1_q_bytes);
        const s1s = ds41Align256(geom.w1_sc_bytes);
        const s3q = ds41Align256(geom.w3_q_bytes);
        const s3s = ds41Align256(geom.w3_sc_bytes);
        const s2q = ds41Align256(geom.w2_q_bytes);
        const s2s = ds41Align256(geom.w2_sc_bytes);
        var cur: usize = 0;
        const w1_q_off = cur;
        cur += slots * s1q;
        const w1_sc_off = cur;
        cur += slots * s1s;
        const w3_q_off = cur;
        cur += slots * s3q;
        const w3_sc_off = cur;
        cur += slots * s3s;
        const w2_q_off = cur;
        cur += slots * s2q;
        const w2_sc_off = cur;
        cur += slots * s2s;
        return .{
            .w1_q_off = w1_q_off,
            .w1_q_stride = s1q,
            .w1_sc_off = w1_sc_off,
            .w1_sc_stride = s1s,
            .w3_q_off = w3_q_off,
            .w3_q_stride = s3q,
            .w3_sc_off = w3_sc_off,
            .w3_sc_stride = s3s,
            .w2_q_off = w2_q_off,
            .w2_q_stride = s2q,
            .w2_sc_off = w2_sc_off,
            .w2_sc_stride = s2s,
            .total_bytes = ds41Align256(cur + 256),
        };
    }

    pub fn layerPinnedCount(slots: usize, n_experts: usize, min_slots_per_layer: usize) usize {
        if (slots >= n_experts) return slots;
        const min_floor = @min(n_experts, @max(@as(usize, 1), min_slots_per_layer));
        const dynamic_slots = @min(slots, @max(@as(usize, 16), min_floor * 2));
        return slots -| dynamic_slots;
    }

    pub fn planLayerSlots(
        allocator: std.mem.Allocator,
        layer_geoms: []const Ds41LayerGeom,
        n_experts: usize,
        cfg: MoeOffloadConfig,
    ) ![]usize {
        if (layer_geoms.len == 0 or n_experts == 0) return error.InvalidArgs;
        const n_layers = layer_geoms.len;

        const min_floor = @min(n_experts, @max(@as(usize, 1), cfg.min_slots_per_layer));
        const slots_per_layer = try allocator.alloc(usize, n_layers);
        errdefer allocator.free(slots_per_layer);

        if (cfg.vram_slots_per_layer > 0) {
            const per = @min(n_experts, @max(min_floor, cfg.vram_slots_per_layer));
            @memset(slots_per_layer, per);
            return slots_per_layer;
        }

        var sum_pb: usize = 0;
        for (layer_geoms) |g| sum_pb += @max(@as(usize, 256), ds41Align256(g.slot_stride_bytes));
        const avg_pb = @max(@as(usize, 256), sum_pb / n_layers);
        const raw_total_slots = if (cfg.vram_slots_total > 0)
            @max(n_layers * min_floor, cfg.vram_slots_total)
        else if (cfg.vram_budget_mb > 0) blk: {
            const budget_b = cfg.vram_budget_mb * 1024 * 1024;
            break :blk @max(n_layers * min_floor, budget_b / avg_pb);
        } else n_layers * n_experts;

        const bonus_budget = raw_total_slots -| (n_layers * min_floor);
        const bonus_caps = try allocator.alloc(usize, n_layers);
        defer allocator.free(bonus_caps);
        const bonus_out = try allocator.alloc(usize, n_layers);
        defer allocator.free(bonus_out);
        const default_weights = try allocator.alloc(f32, n_layers);
        defer allocator.free(default_weights);
        for (0..n_layers) |l| {
            bonus_caps[l] = n_experts - min_floor;
            default_weights[l] = 1.0;
        }
        const weights = if (cfg.layer_weights) |lw| blk: {
            if (lw.len != n_layers) return error.LengthMismatch;
            break :blk lw;
        } else default_weights;
        vpage.allocateLayerSlots(bonus_budget, weights, bonus_caps, bonus_out);

        if (cfg.vram_slots_total == 0 and cfg.vram_budget_mb > 0) {
            var cur_bytes: u64 = 0;
            for (0..n_layers) |l| {
                cur_bytes +|= @as(u64, min_floor + bonus_out[l]) * @as(u64, ds41Align256(layer_geoms[l].slot_stride_bytes));
            }
            const cap_bytes: u64 = @as(u64, cfg.vram_budget_mb) * 1024 * 1024;
            while (cur_bytes > cap_bytes) {
                var trim_l: ?usize = null;
                var best_score: f64 = -1.0;
                for (0..n_layers) |l| {
                    if (bonus_out[l] == 0) continue;
                    const lw: f64 = if (weights[l] > 0.0) @floatCast(weights[l]) else 1.0e-6;
                    const score = @as(f64, @floatFromInt(bonus_out[l])) / lw;
                    if (trim_l == null or score > best_score) {
                        trim_l = l;
                        best_score = score;
                    }
                }
                const tl = trim_l orelse break;
                bonus_out[tl] -= 1;
                cur_bytes -|= @as(u64, ds41Align256(layer_geoms[tl].slot_stride_bytes));
            }
        }
        for (0..n_layers) |l| {
            slots_per_layer[l] = @min(n_experts, min_floor + bonus_out[l]);
        }
        return slots_per_layer;
    }

    pub fn computeColdBackingBytes(
        allocator: std.mem.Allocator,
        layer_geoms: []const Ds41LayerGeom,
        n_experts: usize,
        cfg: MoeOffloadConfig,
    ) !u64 {
        const slots_per_layer = try planLayerSlots(allocator, layer_geoms, n_experts, cfg);
        defer allocator.free(slots_per_layer);
        var total: u64 = 0;
        for (layer_geoms, 0..) |g, l| {
            const slots = slots_per_layer[l];
            if (slots >= n_experts) continue;
            const pinned = layerPinnedCount(slots, n_experts, cfg.min_slots_per_layer);
            const cold_count: u64 = @intCast(n_experts - pinned);
            const stride: u64 = @max(@as(u64, 256), ds41Align256(g.slot_stride_bytes));
            const layer_total: u64 = if (g.total_expert_bytes > 0)
                @intCast(g.total_expert_bytes)
            else
                stride * @as(u64, n_experts);
            const est = @min(cold_count * stride, layer_total);
            total +|= est;
        }
        return total;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        format: Ds41ExpertFormat,
        layer_geoms: []const Ds41LayerGeom,
        n_experts: usize,
        cfg: MoeOffloadConfig,
    ) !Ds41MoePager {
        const slots_per_layer = try planLayerSlots(allocator, layer_geoms, n_experts, cfg);
        defer allocator.free(slots_per_layer);
        const n_layers = layer_geoms.len;

        const layers = try allocator.alloc(LayerState, n_layers);
        errdefer allocator.free(layers);
        var inited: usize = 0;
        var max_slot_stride: usize = 4096;
        errdefer {
            for (layers[0..inited]) |*ls| {
                freeLayerState(allocator, device, ls);
            }
        }

        const desc_sz = @sizeOf(abi.Hix2Hi2V6Desc);
        for (layer_geoms, 0..) |g, l| {
            const slots = slots_per_layer[l];
            const stride = ds41Align256(@max(@as(usize, 256), g.slot_stride_bytes));
            max_slot_stride = @max(max_slot_stride, stride);

            var mxfp_opt: ?MxfpVramLayout = null;
            const vram_bytes: usize = if (format == .hi2v6)
                slots * stride
            else blk: {
                const ml = computeMxfpLayout(g, slots);
                mxfp_opt = ml;
                break :blk ml.total_bytes;
            };

            var vram_buf_opt: ?hal.GpuBuf = null;
            var emu_vram_opt: ?[]u8 = null;
            var vram_va: u64 = 0;
            if (device) |dev| {
                const vb = try dev.allocMem(cfg.dev_idx, vram_bytes, cfg.vram_kind);
                vram_buf_opt = vb;
                vram_va = vb.va;
            } else {
                const eb = try allocator.alloc(u8, vram_bytes);
                @memset(eb, 0);
                emu_vram_opt = eb;
                vram_va = @intFromPtr(eb.ptr);
            }
            errdefer {
                if (vram_buf_opt) |vb| device.?.freeMem(vb);
                if (emu_vram_opt) |eb| allocator.free(eb);
            }

            var descs_buf_opt: ?hal.GpuBuf = null;
            var emu_w1_d: ?[]abi.Hix2Hi2V6Desc = null;
            var emu_w3_d: ?[]abi.Hix2Hi2V6Desc = null;
            var emu_w2_d: ?[]abi.Hix2Hi2V6Desc = null;
            var w1_dva: u64 = 0;
            var w3_dva: u64 = 0;
            var w2_dva: u64 = 0;
            if (format == .hi2v6) {
                const one_tbl = ds41Align256(n_experts * desc_sz);
                if (device) |dev| {
                    const db = try dev.allocMem(cfg.dev_idx, 3 * one_tbl, .host_pinned);
                    descs_buf_opt = db;
                    w1_dva = db.va;
                    w3_dva = db.va + one_tbl;
                    w2_dva = db.va + 2 * one_tbl;
                } else {
                    emu_w1_d = try allocator.alloc(abi.Hix2Hi2V6Desc, n_experts);
                    errdefer allocator.free(emu_w1_d.?);
                    emu_w3_d = try allocator.alloc(abi.Hix2Hi2V6Desc, n_experts);
                    errdefer allocator.free(emu_w3_d.?);
                    emu_w2_d = try allocator.alloc(abi.Hix2Hi2V6Desc, n_experts);
                    w1_dva = @intFromPtr(emu_w1_d.?.ptr);
                    w3_dva = @intFromPtr(emu_w3_d.?.ptr);
                    w2_dva = @intFromPtr(emu_w2_d.?.ptr);
                }
            }
            errdefer {
                if (descs_buf_opt) |db| device.?.freeMem(db);
                if (emu_w1_d) |d| allocator.free(d);
                if (emu_w3_d) |d| allocator.free(d);
                if (emu_w2_d) |d| allocator.free(d);
            }

            const e2s = try allocator.alloc(u32, n_experts);
            errdefer allocator.free(e2s);
            @memset(e2s, NONE);
            const s2e = try allocator.alloc(u32, slots);
            errdefer allocator.free(s2e);
            @memset(s2e, NONE);
            const slu = try allocator.alloc(u64, slots);
            errdefer allocator.free(slu);
            @memset(slu, 0);
            const exps = try allocator.alloc(ExpertRec, n_experts);
            @memset(exps, .{});

            const pinned_slots = layerPinnedCount(slots, n_experts, cfg.min_slots_per_layer);
            layers[l] = .{
                .geom = .{
                    .slot_stride_bytes = stride,
                    .total_expert_bytes = if (g.total_expert_bytes > 0) g.total_expert_bytes else n_experts * stride,
                    .w1_q_bytes = g.w1_q_bytes,
                    .w1_sc_bytes = g.w1_sc_bytes,
                    .w3_q_bytes = g.w3_q_bytes,
                    .w3_sc_bytes = g.w3_sc_bytes,
                    .w2_q_bytes = g.w2_q_bytes,
                    .w2_sc_bytes = g.w2_sc_bytes,
                },
                .slots = slots,
                .pinned_slots = pinned_slots,
                .vram_buf = vram_buf_opt,
                .emu_vram = emu_vram_opt,
                .vram_va = vram_va,
                .mxfp = mxfp_opt,
                .descs_buf = descs_buf_opt,
                .emu_w1_descs = emu_w1_d,
                .emu_w3_descs = emu_w3_d,
                .emu_w2_descs = emu_w2_d,
                .w1_descs_va = w1_dva,
                .w3_descs_va = w3_dva,
                .w2_descs_va = w2_dva,
                .eid_to_slot = e2s,
                .slot_to_eid = s2e,
                .slot_last_used = slu,
                .experts = exps,
            };
            inited += 1;
        }

        const stage_tmp = try allocator.alignedAlloc(u8, .fromByteUnits(4096), std.mem.alignForward(usize, max_slot_stride, 4096));
        errdefer allocator.free(stage_tmp);

        const sdma_batch_bytes: usize = 32 * 1024 * 1024;
        const sdma_max_segs: usize = 2048;
        var sdma_stage_buf: ?hal.GpuBuf = null;
        var sdma_sig: ?hal.Signal = null;
        var sdma_segs: []hal.SdmaCopySeg = &.{};
        errdefer {
            if (sdma_segs.len > 0) allocator.free(sdma_segs);
            if (sdma_sig) |sig| device.?.freeSignal(cfg.dev_idx, sig);
            if (sdma_stage_buf) |sb| device.?.freeMem(sb);
        }
        if (device) |dev| {
            if (dev.sdmaSupported(cfg.dev_idx, .bulk)) {
                if (dev.allocMem(cfg.dev_idx, sdma_batch_bytes, .host_pinned)) |sb| {
                    if (sb.host_ptr != null) {
                        if (dev.allocSignal(cfg.dev_idx)) |sig| {
                            sdma_stage_buf = sb;
                            sdma_sig = sig;
                            sdma_segs = try allocator.alloc(hal.SdmaCopySeg, sdma_max_segs);
                        } else |_| {
                            dev.freeMem(sb);
                        }
                    } else {
                        dev.freeMem(sb);
                    }
                } else |_| {}
            }
        }

        const ram_budget_bytes: usize = if (cfg.ram_budget_mb > 0)
            cfg.ram_budget_mb * 1024 * 1024
        else
            std.math.maxInt(usize);

        var disk_fd: ?util.common.Fd = null;
        var disk_path_z: ?[:0]u8 = null;
        if (cfg.disk_path) |dp| {
            const p_z = try allocator.allocSentinel(u8, dp.len, 0);
            errdefer allocator.free(p_z);
            @memcpy(p_z, dp);
            const opened = try vpage.openDirectOrBuffered(p_z.ptr);
            disk_fd = opened.fd;
            disk_path_z = p_z;
        }

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = cfg.dev_idx,
            .format = format,
            .n_experts = n_experts,
            .layers = layers,
            .ram_budget_bytes = ram_budget_bytes,
            .disk_fd = disk_fd,
            .disk_path_z = disk_path_z,
            .stage_tmp = stage_tmp,
            .sdma_stage_buf = sdma_stage_buf,
            .sdma_sig = sdma_sig,
            .sdma_segs = sdma_segs,
        };
    }

    fn freeLayerState(allocator: std.mem.Allocator, device: ?hal.DeviceHAL, ls: *LayerState) void {
        for (ls.experts) |ex| {
            if (ex.ram_buf) |rb| allocator.free(rb);
        }
        allocator.free(ls.experts);
        allocator.free(ls.slot_last_used);
        allocator.free(ls.slot_to_eid);
        allocator.free(ls.eid_to_slot);
        if (ls.descs_buf) |db| {
            if (device) |dev| dev.freeMem(db);
        }
        if (ls.emu_w1_descs) |d| allocator.free(d);
        if (ls.emu_w3_descs) |d| allocator.free(d);
        if (ls.emu_w2_descs) |d| allocator.free(d);
        if (ls.vram_buf) |vb| {
            if (device) |dev| dev.freeMem(vb);
        }
        if (ls.emu_vram) |eb| allocator.free(eb);
    }

    pub fn deinit(self: *Ds41MoePager) void {
        if (self.sdma_segs.len > 0) self.allocator.free(self.sdma_segs);
        if (self.sdma_sig) |sig| self.device.?.freeSignal(self.dev_idx, sig);
        if (self.sdma_stage_buf) |sb| self.device.?.freeMem(sb);
        if (self.stage_tmp) |tmp| self.allocator.free(tmp);
        for (self.layers) |*ls| freeLayerState(self.allocator, self.device, ls);
        self.allocator.free(self.layers);
        if (self.disk_fd) |fd| util.common.closeFd(fd);
        if (self.disk_path_z) |pz| {
            util.common.unlinkZ(pz.ptr);
            self.allocator.free(pz);
        }
    }

    pub fn layerVramSlots(self: *const Ds41MoePager, l: usize) usize {
        return self.layers[l].slots;
    }

    pub fn layerDynamicSlots(self: *const Ds41MoePager, l: usize) usize {
        const ls = &self.layers[l];
        return if (ls.slots >= self.n_experts) ls.slots else (ls.slots - ls.pinned_slots);
    }

    pub fn isExpertPinned(self: *const Ds41MoePager, l: usize, eid: u32) bool {
        return @as(usize, eid) < self.layers[l].pinned_slots;
    }

    pub fn expertVramSlot(self: *const Ds41MoePager, l: usize, eid: u32) ?u32 {
        if (eid >= self.n_experts) return null;
        const s = self.layers[l].eid_to_slot[eid];
        return if (s == NONE) null else s;
    }

    pub fn totalVramBytes(self: *const Ds41MoePager) u64 {
        var tot: u64 = 0;
        for (self.layers) |*ls| {
            if (ls.vram_buf) |vb| tot += vb.size;
            if (ls.emu_vram) |eb| tot += eb.len;
            if (ls.descs_buf) |db| tot += db.size;
        }
        return tot;
    }

    fn flushSdmaBatch(self: *Ds41MoePager) !void {
        if (self.sdma_seg_len == 0) return;
        const dev = self.device.?;
        const sig = &(self.sdma_sig.?);
        if (comptime @import("builtin").cpu.arch == .x86_64) {
            asm volatile ("mfence" ::: .{ .memory = true });
        } else if (comptime @import("builtin").cpu.arch == .aarch64) {
            asm volatile ("dmb sy" ::: .{ .memory = true });
        }
        try dev.submitSdmaCopyList(
            self.dev_idx,
            self.sdma_segs[0..self.sdma_seg_len],
            &.{},
            sig,
            .{ .lane = .bulk, .yield_on_gate = true },
        );
        dev.waitSignal(.{ .dev_idx = self.dev_idx, .idx = std.math.maxInt(usize) }, sig, 10_000_000_000) catch |err| {
            self.sdma_cursor = 0;
            self.sdma_seg_len = 0;
            return err;
        };
        self.sdma_cursor = 0;
        self.sdma_seg_len = 0;
    }

    fn queueSdmaSeg(self: *Ds41MoePager, dst_va: u64, src: []const u8) !void {
        if (src.len == 0) return;
        const sb = self.sdma_stage_buf.?;
        const hp = sb.host_ptr.?;
        if (self.sdma_cursor + src.len > sb.size or self.sdma_seg_len >= self.sdma_segs.len) {
            try self.flushSdmaBatch();
        }
        const off = self.sdma_cursor;
        @memcpy(hp[off .. off + src.len], src);
        self.sdma_segs[self.sdma_seg_len] = .{
            .dst_va = dst_va,
            .src_va = sb.va + off,
            .nbytes = @intCast(src.len),
        };
        self.sdma_seg_len += 1;
        self.sdma_cursor = off + src.len;
    }

    fn copyToVram(self: *Ds41MoePager, ls: *LayerState, dst_off: usize, src: []const u8) !void {
        if (src.len == 0) return;
        if (self.device) |dev| {
            try dev.copyH2D(ls.vram_buf.?, dst_off, src);
        } else {
            @memcpy(ls.emu_vram.?[dst_off .. dst_off + src.len], src);
        }
    }

    fn writeHi2DescsForExpert(
        self: *Ds41MoePager,
        ls: *LayerState,
        eid: usize,
        slot_va: u64,
        last_write: *?LastDescWrite,
    ) !void {
        const ex = &ls.experts[eid];
        const d1 = relocateDs41Hi2V6Desc(ex.rel_w1, slot_va + ex.off_w1);
        const d3 = relocateDs41Hi2V6Desc(ex.rel_w3, slot_va + ex.off_w3);
        const d2 = relocateDs41Hi2V6Desc(ex.rel_w2, slot_va + ex.off_w2);
        const one_tbl = ds41Align256(self.n_experts * @sizeOf(abi.Hix2Hi2V6Desc));
        const off_in_tbl = eid * @sizeOf(abi.Hix2Hi2V6Desc);
        if (self.device) |dev| {
            const db = ls.descs_buf.?;
            try writeDescTable(dev, db, off_in_tbl, std.mem.asBytes(&d1), last_write);
            try writeDescTable(dev, db, one_tbl + off_in_tbl, std.mem.asBytes(&d3), last_write);
            try writeDescTable(dev, db, 2 * one_tbl + off_in_tbl, std.mem.asBytes(&d2), last_write);
        } else {
            ls.emu_w1_descs.?[eid] = d1;
            ls.emu_w3_descs.?[eid] = d3;
            ls.emu_w2_descs.?[eid] = d2;
        }
    }

    fn storeBacking(self: *Ds41MoePager, ls: *LayerState, eid: usize, packed_bytes: []const u8) !void {
        var ex = &ls.experts[eid];
        ex.bytes_len = packed_bytes.len;
        const can_ram = (self.ram_used_bytes + packed_bytes.len <= self.ram_budget_bytes);
        if (can_ram or self.disk_fd == null) {
            if (!can_ram and self.disk_fd == null) return error.OutOfHostRam;
            const rb = try self.allocator.alignedAlloc(u8, .fromByteUnits(4096), std.mem.alignForward(usize, packed_bytes.len, 4096));
            @memcpy(rb[0..packed_bytes.len], packed_bytes);
            if (rb.len > packed_bytes.len) @memset(rb[packed_bytes.len..], 0);
            ex.tier = .ram;
            ex.ram_buf = rb;
            self.ram_used_bytes += packed_bytes.len;
        } else {
            const fd = self.disk_fd.?;
            const off = self.disk_cursor;
            const aligned_len = vpage.alignDiskSize(packed_bytes.len);
            const tmp = self.stage_tmp.?;
            if (aligned_len > tmp.len) return error.LengthMismatch;
            if (@intFromPtr(packed_bytes.ptr) != @intFromPtr(tmp.ptr)) {
                @memcpy(tmp[0..packed_bytes.len], packed_bytes);
            }
            if (aligned_len > packed_bytes.len) @memset(tmp[packed_bytes.len..aligned_len], 0);
            try vpage.pwriteExactFd(fd, tmp[0..aligned_len], off);
            self.disk_cursor += aligned_len;
            ex.tier = .disk;
            ex.disk_off = off;
        }
    }

    pub fn stageHi2Expert(
        self: *Ds41MoePager,
        l: usize,
        eid: usize,
        w1_blob: []const u8,
        w3_blob: []const u8,
        w2_blob: []const u8,
        rel_w1: abi.Hix2Hi2V6Desc,
        rel_w3: abi.Hix2Hi2V6Desc,
        rel_w2: abi.Hix2Hi2V6Desc,
    ) !void {
        if (self.format != .hi2v6) return error.UnsupportedQuantMethod;
        const ls = &self.layers[l];
        const off1: usize = 0;
        const off3: usize = ds41Align256(w1_blob.len);
        const off2: usize = off3 + ds41Align256(w3_blob.len);
        const total = off2 + ds41Align256(w2_blob.len);
        if (total > ls.geom.slot_stride_bytes) return error.LengthMismatch;

        const tmp = self.stage_tmp.?[0..total];
        @memset(tmp, 0);
        @memcpy(tmp[off1 .. off1 + w1_blob.len], w1_blob);
        @memcpy(tmp[off3 .. off3 + w3_blob.len], w3_blob);
        @memcpy(tmp[off2 .. off2 + w2_blob.len], w2_blob);

        ls.experts[eid].rel_w1 = rel_w1;
        ls.experts[eid].rel_w3 = rel_w3;
        ls.experts[eid].rel_w2 = rel_w2;
        ls.experts[eid].off_w1 = off1;
        ls.experts[eid].off_w3 = off3;
        ls.experts[eid].off_w2 = off2;
        ls.experts[eid].len_w1 = w1_blob.len;
        ls.experts[eid].len_w3 = w3_blob.len;
        ls.experts[eid].len_w2 = w2_blob.len;

        const need_backing = (ls.slots < self.n_experts) and (eid >= ls.pinned_slots);
        if (need_backing) {
            try self.storeBacking(ls, eid, tmp);
        }
        if (eid < ls.slots) {
            const slot: u32 = @intCast(eid);
            const slot_off = eid * ls.geom.slot_stride_bytes;
            try self.copyToVram(ls, slot_off, tmp);
            ls.eid_to_slot[eid] = slot;
            ls.slot_to_eid[eid] = slot;
            ls.slot_last_used[eid] = 1;
            var lw: ?LastDescWrite = null;
            try self.writeHi2DescsForExpert(ls, eid, ls.vram_va + slot_off, &lw);
            try flushDescBar(self.device, lw);
        }
    }

    pub fn stageMxfpExpert(
        self: *Ds41MoePager,
        l: usize,
        eid: usize,
        w1_q: []const u8,
        w1_sc: []const u8,
        w3_q: []const u8,
        w3_sc: []const u8,
        w2_q: []const u8,
        w2_sc: []const u8,
    ) !void {
        if (self.format == .hi2v6) return error.UnsupportedQuantMethod;
        const ls = &self.layers[l];
        const ml = ls.mxfp.?;
        if (w1_q.len != ls.geom.w1_q_bytes or w1_sc.len != ls.geom.w1_sc_bytes or
            w3_q.len != ls.geom.w3_q_bytes or w3_sc.len != ls.geom.w3_sc_bytes or
            w2_q.len != ls.geom.w2_q_bytes or w2_sc.len != ls.geom.w2_sc_bytes)
        {
            return error.LengthMismatch;
        }
        const total = w1_q.len + w1_sc.len + w3_q.len + w3_sc.len + w2_q.len + w2_sc.len;
        const need_backing = (ls.slots < self.n_experts) and (eid >= ls.pinned_slots);
        if (need_backing) {
            const tmp = self.stage_tmp.?[0..total];
            var cur: usize = 0;
            for ([_][]const u8{ w1_q, w1_sc, w3_q, w3_sc, w2_q, w2_sc }) |part| {
                @memcpy(tmp[cur .. cur + part.len], part);
                cur += part.len;
            }
            try self.storeBacking(ls, eid, tmp);
        }
        if (eid < ls.slots) {
            const slot: u32 = @intCast(eid);
            try self.copyToVram(ls, ml.w1_q_off + eid * ml.w1_q_stride, w1_q);
            try self.copyToVram(ls, ml.w1_sc_off + eid * ml.w1_sc_stride, w1_sc);
            try self.copyToVram(ls, ml.w3_q_off + eid * ml.w3_q_stride, w3_q);
            try self.copyToVram(ls, ml.w3_sc_off + eid * ml.w3_sc_stride, w3_sc);
            try self.copyToVram(ls, ml.w2_q_off + eid * ml.w2_q_stride, w2_q);
            try self.copyToVram(ls, ml.w2_sc_off + eid * ml.w2_sc_stride, w2_sc);
            ls.eid_to_slot[eid] = slot;
            ls.slot_to_eid[eid] = slot;
            ls.slot_last_used[eid] = 1;
        }
    }

    pub fn prepareLayerExperts(self: *Ds41MoePager, l: usize, wave_eids: []const u32) !void {
        const ls = &self.layers[l];
        if (wave_eids.len > ls.slots) return error.TooManyExpertsInWave;
        self.clock +%= 1;
        const clk = self.clock;

        for (wave_eids) |eid| {
            if (eid >= self.n_experts) return error.InvalidExpertId;
            const s = ls.eid_to_slot[eid];
            if (s != NONE) {
                ls.slot_last_used[s] = clk;
                self.stats.hits_vram += 1;
            }
        }

        self.sdma_cursor = 0;
        self.sdma_seg_len = 0;
        const can_sdma_batch = (self.device != null and self.sdma_stage_buf != null and self.sdma_sig != null);
        const RollbackRec = struct {
            eid: u32,
            slot: usize,
        };
        var rollbacks: std.ArrayListUnmanaged(RollbackRec) = .empty;
        defer rollbacks.deinit(self.allocator);
        try rollbacks.ensureTotalCapacity(self.allocator, wave_eids.len);
        var committed = false;
        errdefer {
            self.sdma_cursor = 0;
            self.sdma_seg_len = 0;
            if (!committed) {
                var ri = rollbacks.items.len;
                while (ri > 0) {
                    ri -= 1;
                    const rb = rollbacks.items[ri];
                    ls.eid_to_slot[rb.eid] = NONE;
                    ls.slot_to_eid[rb.slot] = NONE;
                    ls.slot_last_used[rb.slot] = 0;
                }
            }
        }

        var last_write: ?LastDescWrite = null;
        for (wave_eids) |eid| {
            if (ls.eid_to_slot[eid] != NONE) continue;
            self.stats.demand_misses += 1;

            // Find victim slot not holding any expert in wave_eids with smallest LRU clock.
            // Permanently pinned slots [0..pinned_slots) are never evicted.
            var victim_slot: ?usize = null;
            var best_lru: u64 = std.math.maxInt(u64);
            for (ls.pinned_slots..ls.slots) |si| {
                const occ = ls.slot_to_eid[si];
                if (occ != NONE and containsU32(wave_eids, occ)) continue;
                if (occ == NONE) {
                    victim_slot = si;
                    break;
                }
                if (ls.slot_last_used[si] < best_lru) {
                    best_lru = ls.slot_last_used[si];
                    victim_slot = si;
                }
            }
            const vs = victim_slot orelse return error.NoAvailableVramSlot;
            const prev_eid = ls.slot_to_eid[vs];
            const evicted_prev = (prev_eid != NONE);

            const ex = &ls.experts[eid];
            const src_slice: []const u8 = switch (ex.tier) {
                .ram => ex.ram_buf.?[0..ex.bytes_len],
                .disk => blk: {
                    const aligned_len = vpage.alignDiskSize(ex.bytes_len);
                    const dst = self.stage_tmp.?[0..aligned_len];
                    try vpage.preadExactFd(self.disk_fd.?, dst, ex.disk_off);
                    self.stats.bytes_disk_read += aligned_len;
                    break :blk dst[0..ex.bytes_len];
                },
                else => return error.MissingHostExpertBacking,
            };

            if (evicted_prev) {
                ls.eid_to_slot[prev_eid] = NONE;
                self.stats.evictions_clean += 1;
            }
            ls.slot_to_eid[vs] = NONE;
            rollbacks.appendAssumeCapacity(.{
                .eid = eid,
                .slot = vs,
            });

            const batch_expert = can_sdma_batch and src_slice.len <= self.sdma_stage_buf.?.size;
            if (self.format == .hi2v6) {
                const slot_off = vs * ls.geom.slot_stride_bytes;
                if (batch_expert) {
                    try self.queueSdmaSeg(ls.vram_va + slot_off, src_slice);
                } else {
                    try self.flushSdmaBatch();
                    try self.copyToVram(ls, slot_off, src_slice);
                }
                self.stats.misses_h2d += 1;
                self.stats.bytes_h2d += src_slice.len;
                try self.writeHi2DescsForExpert(ls, eid, ls.vram_va + slot_off, &last_write);
            } else {
                const ml = ls.mxfp.?;
                var cur: usize = 0;
                const w1q = src_slice[cur .. cur + ls.geom.w1_q_bytes];
                cur += ls.geom.w1_q_bytes;
                const w1s = src_slice[cur .. cur + ls.geom.w1_sc_bytes];
                cur += ls.geom.w1_sc_bytes;
                const w3q = src_slice[cur .. cur + ls.geom.w3_q_bytes];
                cur += ls.geom.w3_q_bytes;
                const w3s = src_slice[cur .. cur + ls.geom.w3_sc_bytes];
                cur += ls.geom.w3_sc_bytes;
                const w2q = src_slice[cur .. cur + ls.geom.w2_q_bytes];
                cur += ls.geom.w2_q_bytes;
                const w2s = src_slice[cur .. cur + ls.geom.w2_sc_bytes];

                if (batch_expert) {
                    if (self.sdma_cursor + src_slice.len > self.sdma_stage_buf.?.size or self.sdma_seg_len + 6 > self.sdma_segs.len) {
                        try self.flushSdmaBatch();
                    }
                    try self.queueSdmaSeg(ls.vram_va + ml.w1_q_off + vs * ml.w1_q_stride, w1q);
                    try self.queueSdmaSeg(ls.vram_va + ml.w1_sc_off + vs * ml.w1_sc_stride, w1s);
                    try self.queueSdmaSeg(ls.vram_va + ml.w3_q_off + vs * ml.w3_q_stride, w3q);
                    try self.queueSdmaSeg(ls.vram_va + ml.w3_sc_off + vs * ml.w3_sc_stride, w3s);
                    try self.queueSdmaSeg(ls.vram_va + ml.w2_q_off + vs * ml.w2_q_stride, w2q);
                    try self.queueSdmaSeg(ls.vram_va + ml.w2_sc_off + vs * ml.w2_sc_stride, w2s);
                } else {
                    try self.flushSdmaBatch();
                    try self.copyToVram(ls, ml.w1_q_off + vs * ml.w1_q_stride, w1q);
                    try self.copyToVram(ls, ml.w1_sc_off + vs * ml.w1_sc_stride, w1s);
                    try self.copyToVram(ls, ml.w3_q_off + vs * ml.w3_q_stride, w3q);
                    try self.copyToVram(ls, ml.w3_sc_off + vs * ml.w3_sc_stride, w3s);
                    try self.copyToVram(ls, ml.w2_q_off + vs * ml.w2_q_stride, w2q);
                    try self.copyToVram(ls, ml.w2_sc_off + vs * ml.w2_sc_stride, w2s);
                }
                self.stats.misses_h2d += 1;
                self.stats.bytes_h2d += src_slice.len;
            }

            ls.eid_to_slot[eid] = @intCast(vs);
            ls.slot_to_eid[vs] = eid;
            ls.slot_last_used[vs] = clk;
        }
        try self.flushSdmaBatch();
        try flushDescBar(self.device, last_write);
        committed = true;
    }
};

fn buildTestBlob(
    allocator: std.mem.Allocator,
    n_exp: usize,
    r_total: u32,
    k_cols: u32,
    tag: u32,
) ![]u8 {
    const slices = try allocator.alloc(hi2_v5.RepackedV5Slice, n_exp);
    defer {
        for (slices) |*sl| sl.deinit();
        allocator.free(slices);
    }
    const g_r: usize = (r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    const raw_off = try allocator.alloc(u32, g_r + 1);
    defer allocator.free(raw_off);
    const nbits = try allocator.alloc(u8, g_r);
    defer allocator.free(nbits);
    @memset(nbits, 4);

    const wr = try hi2_v5.rowWordsV5(k_cols, 4);
    var cur_w: u32 = 0;
    raw_off[0] = 0;
    for (0..g_r) |g| {
        const br: u32 = @min(hi2_v5.ROW_GROUP, r_total - @as(u32, @intCast(g)) * hi2_v5.ROW_GROUP);
        cur_w += br * wr;
        raw_off[g + 1] = cur_w;
    }
    const codes = try allocator.alloc(u32, cur_w);
    defer allocator.free(codes);
    const rs = try allocator.alloc(f32, r_total);
    defer allocator.free(rs);

    for (0..n_exp) |e| {
        for (codes, 0..) |*cw, i| {
            const x = (@as(u32, @intCast(i)) +% @as(u32, @intCast(e * 37)) +% tag) *% 0x9E37_79B9;
            cw.* = x & 0x7777_7777;
        }
        for (rs, 0..) |*rv, r| {
            rv.* = @as(f32, @floatFromInt(r + e * 3 + 1)) * 0.01;
        }
        slices[e] = try hi2_v5.repackHi2V5Slice(allocator, .{
            .r_total = r_total,
            .k_cols = k_cols,
            .rot_in = 128,
            .rot_out = 1,
            .codes = codes,
            .block_off = raw_off,
            .block_nbits = nbits,
            .row_scale = rs,
        });
    }
    return hi2_v5.packHi2V5BlobFromSlices(allocator, slices);
}

test "MoeExpertPager 4-layer HI2BLOB2 knapsack slots + descriptor patching" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x100 + l * 31));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x500 + l * 31));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    const layer_wts = [_]f32{ 4.0, 2.0, 1.0, 1.0 };
    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 0,
        .vram_budget_mb = 0,
        .min_slots_per_layer = 4,
        .layer_weights = &layer_wts,
        .non_inclusive = false,
    });
    defer pager.deinit();

    // Verify floor >= 4 slots per layer
    for (0..n_layers) |l| {
        try std.testing.expectEqual(@as(usize, 4), pager.layerVramSlots(l));
    }

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    for (0..n_layers) |l| {
        pager.attachHostEmuDescs(l, &d13_emu[l], &d2_emu[l]);
    }

    // Demand active sets and verify descriptor VAs match resident slab contents
    const active0 = [_]u32{ 0, 3, 7, 15 };
    try pager.prepareLayerExperts(0, &active0, null);
    for (active0) |eid| {
        const exp_va = pager.core.layers[0].pool.vramSlotVa(pager.core.layers[0].pool.entries[eid].vram_slot);
        try std.testing.expectEqual(exp_va, d13_emu[0][eid].codes_va);
        try std.testing.expect(d2_emu[0][eid].codes_va > d13_emu[0][eid].codes_va);
    }

    // Rotate through all remaining experts -> triggers clean evictions only
    const active1 = [_]u32{ 1, 2, 4, 5 };
    try pager.prepareLayerExperts(0, &active1, null);
    const st = pager.snapshotStats();
    try std.testing.expect(st.misses_h2d >= 8);
    try std.testing.expect(st.evictions_clean >= 4);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
}

test "MoeExpertPager 3-tier oversubscribed RAM + disk reload + lookahead hit tracking" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x900 + l * 19));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0xC00 + l * 19));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
    });
    defer pager.deinit();

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    for (0..n_layers) |l| pager.attachHostEmuDescs(l, &d13_emu[l], &d2_emu[l]);

    // Walk all 16 experts across layer 0 (ram=6 < 16 forces disk reload) + test lookahead hit on layer 1
    try pager.prefetchLayerExperts(1, &.{ 12, 13, 14, 15 });
    try pager.prepareLayerExperts(1, &.{ 12, 13, 14, 15 }, null);
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, null);
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, null);
    try pager.prepareLayerExperts(0, &.{ 12, 13, 14, 15 }, null);

    // Check layer 0 expert 15 row_scale matches expected packed value via patched desc pointer!
    const rs_ptr: [*]const f32 = @ptrFromInt(d13_emu[0][15].row_scale_va);
    try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(15 * 3 + 1)) * 0.01, rs_ptr[0], 1e-6);

    const st = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st.lookahead_hits);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    try std.testing.expect(st.bytes_disk_read > 0);
}

test "MoeExpertPager dynamic per-layer rebalancing shifts slots to skewed hot layer" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 3;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x300 + l * 17));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x700 + l * 17));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 0,
        .vram_slots_total = 12,
        .min_slots_per_layer = 2,
        .rebalance_interval = 4,
        .shared_vram_slab = true,
    });
    defer pager.deinit();

    const init_l0 = pager.layerVramSlots(0);
    const init_l1 = pager.layerVramSlots(1);
    const init_l2 = pager.layerVramSlots(2);
    try std.testing.expectEqual(@as(usize, 12), init_l0 + init_l1 + init_l2);

    // Layer 0 & 2 use narrow working sets (zero misses after warmup); Layer 1 rotates across 12 distinct experts.
    for (0..8) |step| {
        try pager.prepareLayerExpertsEx(0, &.{ 0, 1 }, null, false);
        try pager.prepareLayerExpertsEx(2, &.{ 0, 1 }, null, false);
        const base_e: u32 = @intCast((step * 4) % 12);
        try pager.prepareLayerExpertsEx(1, &.{ base_e, base_e + 1, base_e + 2, base_e + 3 }, null, false);
        _ = try pager.rebalanceStep(null);
    }

    const st = pager.snapshotStats();
    try std.testing.expect(st.rebalances > 0);
    try std.testing.expect(pager.layerVramSlots(1) > init_l1);
    try std.testing.expectEqual(init_l0 + init_l1 + init_l2, pager.layerVramSlots(0) + pager.layerVramSlots(1) + pager.layerVramSlots(2));
}

test "MoeExpertPager staging rollback, demand miss accounting, and planned RAM sizing" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 16;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x511);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x622);
    defer allocator.free(w2);

    const parsed = try Qwen4Format.parseLayerMetas(allocator, .{ .pack = .{ .w13_blobs = &.{w13}, .w2_blobs = &.{w2} } }, 0, n_exp);
    defer allocator.free(parsed.metas);

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_ep_rollback_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const ro_path = try std.fmt.allocPrintSentinel(allocator, "{s}/ro_dummy", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(ro_path.ptr);
        allocator.free(ro_path);
    }
    const ro_fd = try util.common.openFd(ro_path.ptr, .rdonly_creat_excl, 0o600);
    defer util.common.closeFd(ro_fd);

    const cfg = MoeOffloadConfig{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    };
    const planned_ram = try MoeExpertPager.computePlannedRamBytes(allocator, 1, n_exp, &.{parsed.page_bytes}, cfg);
    try std.testing.expectEqual(@as(u64, 6 * parsed.page_bytes + 16 * parsed.page_bytes), planned_ram);
    const full_ram = try MoeExpertPager.computePlannedRamBytes(allocator, 1, n_exp, &.{parsed.page_bytes}, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    });
    try std.testing.expectEqual(@as(u64, n_exp * parsed.page_bytes), full_ram);

    var pager = try MoeExpertPager.initStaged(allocator, null, null, 1, n_exp, &.{parsed.page_bytes}, cfg);
    defer pager.deinit();

    // Force pwriteExactFd failure on layer 0 -> verify rollback keeps metas empty, frees RAM slots, and avoids double-free.
    const real_fd = pager.core.disk_fd.?;
    pager.core.disk_fd = ro_fd;
    if (pager.stageLayer(0, w13, w2)) |_| {
        pager.core.disk_fd = real_fd;
        return error.TestExpectedError;
    } else |_| {
        pager.core.disk_fd = real_fd;
    }
    try std.testing.expectEqual(@as(usize, 0), pager.core.layers[0].metas.len);
    try std.testing.expectEqual(@as(usize, 6), pager.core.layers[0].pool.ram_free_len);
    try std.testing.expectEqual(@as(u64, 0), pager.core.disk_next_off);

    // Retry succeeds cleanly and separates demand_misses from speculative lookahead H2D starts.
    try pager.stageLayer(0, w13, w2);
    try pager.prefetchLayerExperts(0, &.{ 0, 1, 2, 3 });
    const st_after_pref = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 0), st_after_pref.demand_misses);
    try std.testing.expectEqual(@as(u64, 4), st_after_pref.misses_h2d);

    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    const st_after_hit = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st_after_hit.hits_vram);
    try std.testing.expectEqual(@as(u64, 0), st_after_hit.demand_misses);
}

test "MoeExpertPager bonus-slot distribution stays within byte budget on uneven 40-layer pack" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 40;
    const n_exp: usize = 64;
    const mib: usize = 1024 * 1024;

    var pbs: [n_layers]usize = undefined;
    var weights: [n_layers]f32 = undefined;
    pbs[0] = 4 * mib;
    weights[0] = 10.0; // Skew weight onto larger layer 0 so naive trimming/overrun would overshoot 1280 MiB.
    for (1..n_layers) |l| {
        pbs[l] = 3 * mib;
        weights[l] = 1.0;
    }

    const plan = try ExpertPager(Qwen4Format).planStagedLayout(allocator, n_layers, n_exp, &pbs, .{
        .vram_budget_mb = 1280,
        .min_slots_per_layer = 8,
        .layer_weights = &weights,
    });
    defer plan.deinit(allocator);

    var alloc_bytes: u64 = 0;
    for (0..n_layers) |l| {
        try std.testing.expect(plan.vram_slots_per_layer[l] >= 8);
        alloc_bytes += @as(u64, plan.vram_slots_per_layer[l]) * @as(u64, pbs[l]);
    }
    const effective_bytes: u64 = if (plan.use_shared)
        @as(u64, plan.total_vram_slots) * @as(u64, plan.max_pb)
    else
        alloc_bytes;
    try std.testing.expect(effective_bytes <= 1280 * mib);
    try std.testing.expect(!plan.use_shared);
}

test "MoeExpertPager partitionHybridRoute routes unsupported rot_out=128 cold experts to GPU" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 8;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x711);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x822);
    defer allocator.free(w2);

    // Keep expert 0 at rot_out=1 while setting per-expert rot_out=128 on cold experts 2 (w13) and 3 (w2).
    const hdr_len = @sizeOf(hi2_v5.Hi2V5BlobHeader);
    const recs13: [*]hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(w13.ptr + hdr_len));
    const recs2: [*]hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(w2.ptr + hdr_len));
    recs13[2].rot_out = 128;
    recs2[3].rot_out = 128;

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &.{w13}, &.{w2}, .{
        .vram_slots_per_layer = 2,
        .min_slots_per_layer = 2,
    });
    defer pager.deinit();

    try pager.prepareLayerExperts(0, &.{ 0, 7 }, null);
    pager.unpinLayer(0);

    const route = pager.partitionHybridRoute(0, &.{ 0, 1, 2, 3 });
    try std.testing.expect(!route.has_disk_miss);
    try std.testing.expectEqual(@as(usize, 1), route.n_cold);
    try std.testing.expectEqual(@as(u32, 1), route.cold_eids[0]);
    try std.testing.expectEqual(@as(usize, 3), route.n_gpu);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3 }, route.gpu_eids[0..3]);

    const only_rot = pager.partitionHybridRoute(0, &.{ 2, 3 });
    try std.testing.expect(!only_rot.has_disk_miss);
    try std.testing.expectEqual(@as(usize, 0), only_rot.n_cold);
    try std.testing.expectEqual(@as(usize, 2), only_rot.n_gpu);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, only_rot.gpu_eids[0..2]);
}

const TestMockEpHal = struct {
    allocator: std.mem.Allocator,
    sdma_ok: bool = true,
    sdma_calls: usize = 0,
    blit_batch_calls: usize = 0,
    last_blit_va: u64 = 0,
    last_blit_count: u32 = 0,
    barrier_calls: usize = 0,
    last_lane: hal.SdmaLane = .bulk,
    sig_vals: [128]i64 = @splat(0),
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
    fn submitCopyBatchAsync(ctx: *anyopaque, _: hal.QueueHandle, descs_va: u64, _: u64, count: u32, sig: ?*hal.Signal) hal.Error!void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        self.blit_batch_calls += 1;
        self.last_blit_va = descs_va;
        self.last_blit_count = count;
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
        return self.sdma_ok and (lane == .prefetch or lane == .bulk);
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

fn expectNonInclusiveSlotInvariants(pager: *const MoeExpertPager, layer_idx: usize) !void {
    const lp = &pager.core.layers[layer_idx];
    const pool = &lp.pool;
    var n_vram: usize = 0;
    var n_ram: usize = 0;
    for (pool.entries) |e| {
        if (e.vram_slot != vpage.NONE) n_vram += 1;
        if (e.ram_slot != vpage.NONE) n_ram += 1;
        if (e.transfer == .idle) {
            try std.testing.expect(!(e.vram_slot != vpage.NONE and e.ram_slot != vpage.NONE));
        }
    }
    try std.testing.expectEqual(pool.activeVramSlots(), n_vram + pool.vram_free_len);
    try std.testing.expectEqual(pool.cfg.num_ram_slots, n_ram + pool.ram_free_len);
}

test "MoeExpertPager routes expert prefetch & staging via SDMA lane 1 and falls back cleanly" {
    const allocator = std.testing.allocator;

    var w13_blobs: [1][]u8 = .{try buildTestBlob(allocator, 8, 128, 128, 0x222)};
    var w2_blobs: [1][]u8 = .{try buildTestBlob(allocator, 8, 128, 128, 0x444)};
    defer {
        allocator.free(w13_blobs[0]);
        allocator.free(w2_blobs[0]);
    }

    var mock = TestMockEpHal{ .allocator = allocator };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const q_compute = hal.QueueHandle{ .dev_idx = 0, .idx = 9 };

    // SDMA enabled: q_copy=null allowed, uses SdmaLane.prefetch
    var pager = try MoeExpertPager.initFromBlobs(allocator, dev, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    });
    defer pager.deinit();

    try pager.prefetchLayerExperts(0, &.{ 0, 1 });
    try std.testing.expectEqual(@as(usize, 1), mock.sdma_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.blit_batch_calls);
    try std.testing.expectEqual(hal.SdmaLane.prefetch, mock.last_lane);
    try std.testing.expectEqual(@as(u64, 1), pager.core.layers[0].pool.stats.sdma_transfers);

    try pager.prepareLayerExperts(0, &.{ 0, 1, 2 }, q_compute);
    try std.testing.expectEqual(@as(usize, 2), mock.sdma_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.blit_batch_calls);

    // Fallback when SDMA is disabled
    mock.sdma_ok = false;
    var fb_pager = try MoeExpertPager.initFromBlobs(allocator, dev, .{ .dev_idx = 0, .idx = 1 }, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    });
    defer fb_pager.deinit();
    try fb_pager.prefetchLayerExperts(0, &.{ 3, 4 });
    try std.testing.expectEqual(@as(usize, 1), mock.blit_batch_calls);
}

test "MoeExpertPager non-inclusive resident-only VRAM load avoids duplicate host RAM slabs" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0xA10 + l * 13));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0xB20 + l * 13));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    const parsed = try Qwen4Format.parseLayerMetas(allocator, .{ .pack = .{ .w13_blobs = &w13_blobs, .w2_blobs = &w2_blobs } }, 0, n_exp);
    defer allocator.free(parsed.metas);
    const pb = parsed.page_bytes;

    const pbs = [_]usize{ pb, pb };
    const cfg_ni = MoeOffloadConfig{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 12,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
    };
    const cfg_inc = MoeOffloadConfig{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 12,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    };

    // Non-inclusive fits 4 VRAM + 12 RAM = 16 experts without disk spill; inclusive requires disk spill.
    const planned_ni = try MoeExpertPager.computePlannedRamBytes(allocator, n_layers, n_exp, &pbs, cfg_ni);
    const planned_inc = try MoeExpertPager.computePlannedRamBytes(allocator, n_layers, n_exp, &pbs, cfg_inc);
    try std.testing.expectEqual(@as(u64, n_layers * 12 * pb), planned_ni);
    try std.testing.expect(planned_inc > planned_ni);

    // Also under default unlimited RAM (ram_slots=0, ram_budget=0), non-inclusive skips duplicate slabs for VRAM residents.
    const auto_ni = try MoeExpertPager.computePlannedRamBytes(allocator, n_layers, n_exp, &pbs, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
    });
    const auto_inc = try MoeExpertPager.computePlannedRamBytes(allocator, n_layers, n_exp, &pbs, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    });
    try std.testing.expectEqual(@as(u64, n_layers * 12 * pb), auto_ni);
    try std.testing.expectEqual(@as(u64, n_layers * 16 * pb), auto_inc);

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, cfg_ni);
    defer pager.deinit();

    try std.testing.expect(pager.core.disk_fd == null);
    for (0..n_layers) |l| {
        try std.testing.expectEqual(@as(usize, 0), pager.core.layers[l].pool.ram_free_len);
        try std.testing.expectEqual(@as(usize, 0), pager.core.layers[l].pool.vram_free_len);
        try expectNonInclusiveSlotInvariants(&pager, l);
        for (0..4) |e| {
            try std.testing.expect(pager.isExpertResidentInVram(l, @intCast(e)));
            try std.testing.expect(!pager.hasExpertHostRamSlab(l, @intCast(e)));
        }
        for (4..n_exp) |e| {
            try std.testing.expect(!pager.isExpertResidentInVram(l, @intCast(e)));
            try std.testing.expect(pager.hasExpertHostRamSlab(l, @intCast(e)));
        }
    }
}

test "MoeExpertPager non-inclusive demand-evict and promote tracks host RAM slabs without leaks" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 16;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0xC11);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0xD22);
    defer allocator.free(w2);

    // 1. Exact-fit 2-tier non-inclusive (4 VRAM + 12 RAM, no disk) via async MockHAL SDMA.
    var mock = TestMockEpHal{ .allocator = allocator };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const q_compute = hal.QueueHandle{ .dev_idx = 0, .idx = 9 };

    var pager_2t = try MoeExpertPager.initFromBlobs(allocator, dev, null, &.{w13}, &.{w2}, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 12,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
    });
    defer pager_2t.deinit();
    try std.testing.expect(pager_2t.core.disk_fd == null);

    var d13_2t: [n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_2t: [n_exp]abi.Hix2Hi2V5Desc = undefined;
    const d13_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V5Desc), .host_pinned);
    const d2_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V5Desc), .host_pinned);
    pager_2t.attachLayerDescTables(0, d13_buf, 0, d2_buf, 0);

    const waves = [_][4]u32{
        .{ 4, 5, 6, 7 },
        .{ 8, 9, 10, 11 },
        .{ 12, 13, 14, 15 },
        .{ 0, 1, 2, 3 },
        .{ 2, 6, 10, 14 },
    };
    for (waves) |w| {
        try pager_2t.prepareLayerExperts(0, &w, q_compute);
        pager_2t.pollLayerCompletions(0);
        pager_2t.unpinLayer(0);
        try expectNonInclusiveSlotInvariants(&pager_2t, 0);

        const d13_slice: [*]const abi.Hix2Hi2V5Desc = @ptrCast(@alignCast(d13_buf.host_ptr.?));
        const d2_slice: [*]const abi.Hix2Hi2V5Desc = @ptrCast(@alignCast(d2_buf.host_ptr.?));
        @memcpy(&d13_2t, d13_slice[0..n_exp]);
        @memcpy(&d2_2t, d2_slice[0..n_exp]);
        for (w) |eid| {
            try std.testing.expect(pager_2t.isExpertResidentInVram(0, eid));
            try std.testing.expect(!pager_2t.hasExpertHostRamSlab(0, eid));
            const rs_ptr: [*]const f32 = @ptrFromInt(d13_2t[eid].row_scale_va);
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(eid * 3 + 1)) * 0.01, rs_ptr[0], 1e-6);
            try std.testing.expect(d2_2t[eid].codes_va > d13_2t[eid].codes_va);
        }
    }
    const st_2t = pager_2t.snapshotStats();
    try std.testing.expectEqual(@as(u64, 0), st_2t.evictions_dirty_d2h);
    try std.testing.expect(st_2t.evictions_demote_d2h > 0);
    try std.testing.expect(st_2t.ram_slabs_released > 0);
    try std.testing.expectEqual(@as(u64, 0), st_2t.bytes_disk_read);

    // 2. 3-tier non-inclusive (4 VRAM + 6 RAM + disk spill when RAM full) on host-emu.
    var pager_3t = try MoeExpertPager.initFromBlobs(allocator, null, null, &.{w13}, &.{w2}, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
    });
    defer pager_3t.deinit();
    try std.testing.expect(pager_3t.core.disk_fd != null);

    var d13_3t: [n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_3t: [n_exp]abi.Hix2Hi2V5Desc = undefined;
    pager_3t.attachHostEmuDescs(0, &d13_3t, &d2_3t);

    for (waves) |w| {
        try pager_3t.prepareLayerExperts(0, &w, null);
        pager_3t.unpinLayer(0);
        try expectNonInclusiveSlotInvariants(&pager_3t, 0);
        for (w) |eid| {
            const rs_ptr: [*]const f32 = @ptrFromInt(d13_3t[eid].row_scale_va);
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(eid * 3 + 1)) * 0.01, rs_ptr[0], 1e-6);
        }
    }
    const st_3t = pager_3t.snapshotStats();
    try std.testing.expectEqual(@as(u64, 0), st_3t.evictions_dirty_d2h);
    try std.testing.expect(st_3t.evictions_demote_d2h > 0);
    try std.testing.expect(st_3t.ram_slabs_released > 0);
    try std.testing.expect(st_3t.bytes_disk_read > 0);
}

test "MoeExpertPager non-inclusive HIX2_CPU_TAIL host read invariance across .ram and .vram states" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 12;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0xE11);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0xF22);
    defer allocator.free(w2);

    var mock = TestMockEpHal{ .allocator = allocator };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const q_compute = hal.QueueHandle{ .dev_idx = 0, .idx = 9 };

    var pager = try MoeExpertPager.initFromBlobs(allocator, dev, null, &.{w13}, &.{w2}, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 8,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
    });
    defer pager.deinit();

    // Expert 7 starts in .ram -> read directly via HIX2_CPU_TAIL host slab accessors.
    const target_eid: u32 = 7;
    try std.testing.expect(!pager.isExpertResidentInVram(0, target_eid));
    try std.testing.expect(pager.hasExpertHostRamSlab(0, target_eid));
    const slab_before = pager.getExpertRamSlabSlice(0, target_eid).?;
    const ram_va_before = pager.getExpertRamSlabGpuVa(0, target_eid);
    try std.testing.expectEqual(@intFromPtr(slab_before.ptr), ram_va_before);
    const meta = pager.getExpertMeta(0, target_eid);
    const d13_before = meta.makeDescW13(ram_va_before);
    const codes_before = try allocator.dupe(u8, slab_before[@intCast(meta.w13.codes_rel)..][0..meta.w13.codes_copy_len]);
    defer allocator.free(codes_before);
    const rs_before: f32 = @as([*]const f32, @ptrFromInt(d13_before.row_scale_va))[0];

    // Promote expert 7 to .vram -> host RAM slab must be released (non-inclusive).
    _ = try pager.recordColdMissAndMaybePromote(0, target_eid, 1);
    pager.pollLayerCompletions(0);
    try std.testing.expect(pager.isExpertResidentInVram(0, target_eid));
    try std.testing.expect(!pager.hasExpertHostRamSlab(0, target_eid));
    try std.testing.expectEqual(@as(?[]u8, null), pager.getExpertRamSlabSlice(0, target_eid));
    try std.testing.expectEqual(@as(u64, 0), pager.getExpertRamSlabGpuVa(0, target_eid));

    // Demand-evict expert 7 back to .ram -> HIX2_CPU_TAIL host read must remain byte-exact with zero disk reads.
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, q_compute);
    pager.pollLayerCompletions(0);
    pager.unpinLayer(0);

    try std.testing.expect(!pager.isExpertResidentInVram(0, target_eid));
    try std.testing.expect(pager.hasExpertHostRamSlab(0, target_eid));
    const slab_after = pager.getExpertRamSlabSlice(0, target_eid).?;
    const ram_va_after = pager.getExpertRamSlabGpuVa(0, target_eid);
    const d13_after = meta.makeDescW13(ram_va_after);
    const rs_after: f32 = @as([*]const f32, @ptrFromInt(d13_after.row_scale_va))[0];

    try std.testing.expectApproxEqAbs(rs_before, rs_after, 1e-7);
    try std.testing.expectEqualSlices(u8, codes_before, slab_after[@intCast(meta.w13.codes_rel)..][0..meta.w13.codes_copy_len]);
    try std.testing.expectEqual(@as(u64, 0), pager.snapshotStats().bytes_disk_read);
}

test "MoeExpertPager non-inclusive invariant capacity expansion under equal VRAM and RAM budget" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;
    const mib: usize = 1024 * 1024;
    const pb: usize = 1 * mib;

    var pbs: [n_layers]usize = @splat(pb);
    // Equal budget: 6 MiB/layer VRAM (24 MiB total) + 10 MiB/layer RAM (40 MiB total) for a 64 MiB model.
    const cfg_inc = MoeOffloadConfig{
        .vram_budget_mb = 24,
        .ram_budget_mb = 40,
        .min_slots_per_layer = 6,
        .shared_vram_slab = false,
        .non_inclusive = false,
    };
    const cfg_ni = MoeOffloadConfig{
        .vram_budget_mb = 24,
        .ram_budget_mb = 40,
        .min_slots_per_layer = 6,
        .shared_vram_slab = false,
        .non_inclusive = true,
    };

    const plan_inc = try ExpertPager(Qwen4Format).planStagedLayout(allocator, n_layers, n_exp, &pbs, cfg_inc);
    defer plan_inc.deinit(allocator);
    const plan_ni = try ExpertPager(Qwen4Format).planStagedLayout(allocator, n_layers, n_exp, &pbs, cfg_ni);
    defer plan_ni.deinit(allocator);

    // Under identical 24 MiB VRAM + 40 MiB RAM budget:
    // - Inclusive holds <= 10 unique experts/layer in VRAM+RAM and spills to disk.
    // - Non-inclusive holds all 16 unique experts/layer (6 VRAM + 10 RAM = 64 MiB) with zero disk spill.
    try std.testing.expect(plan_inc.need_disk);
    try std.testing.expect(!plan_ni.need_disk);

    var unique_cap_inc: usize = 0;
    var unique_cap_ni: usize = 0;
    for (0..n_layers) |l| {
        try std.testing.expectEqual(@as(usize, 6), plan_inc.vram_slots_per_layer[l]);
        try std.testing.expectEqual(@as(usize, 6), plan_ni.vram_slots_per_layer[l]);
        try std.testing.expectEqual(@as(usize, 10), plan_ni.ram_slots_per_layer[l]);
        unique_cap_inc += @max(plan_inc.vram_slots_per_layer[l], plan_inc.ram_slots_per_layer[l]);
        unique_cap_ni += plan_ni.vram_slots_per_layer[l] + plan_ni.ram_slots_per_layer[l];
    }
    try std.testing.expectEqual(@as(usize, 40), unique_cap_inc);
    try std.testing.expectEqual(@as(usize, 64), unique_cap_ni);
    try std.testing.expect(unique_cap_ni > unique_cap_inc);
}

const TestFitqBacking = struct {
    allocator: std.mem.Allocator,
    layers: [][]FitqExpertSpec,
    owned_u8: std.ArrayList([]u8) = .empty,
    owned_f32: std.ArrayList([]f32) = .empty,
    owned_u32: std.ArrayList([]u32) = .empty,

    fn deinit(self: *@This()) void {
        for (self.owned_u8.items) |b| self.allocator.free(b);
        for (self.owned_f32.items) |b| self.allocator.free(b);
        for (self.owned_u32.items) |b| self.allocator.free(b);
        self.owned_u8.deinit(self.allocator);
        self.owned_f32.deinit(self.allocator);
        self.owned_u32.deinit(self.allocator);
        for (self.layers) |ls| self.allocator.free(ls);
        self.allocator.free(self.layers);
    }

    fn fitqCodeWordCount(code: u32) usize {
        return switch (code) {
            abi.HIX2_FITQ_CODE_T2 => 16,
            abi.HIX2_FITQ_CODE_T2P5 => 20,
            abi.HIX2_FITQ_CODE_T3 => 24,
            abi.HIX2_FITQ_CODE_T3P5 => 28,
            abi.HIX2_FITQ_CODE_T4 => 32,
            abi.HIX2_FITQ_CODE_T5 => 40,
            abi.HIX2_FITQ_CODE_T6 => 48,
            else => 0,
        };
    }

    fn makeSlice(
        self: *@This(),
        r_total: u32,
        k_cols: u32,
        code: u32,
        rot_in: u32,
        rot_out: u32,
        fixed_sign_in_va: u64,
        tag: u32,
    ) !FitqSliceSpec {
        const q_len: usize = if (code == abi.HIX2_FITQ_CODE_PLAIN8)
            @as(usize, r_total) * k_cols
        else
            (@as(usize, r_total) / 16) * (@as(usize, k_cols) / 16) * fitqCodeWordCount(code) * 4;
        const q_buf = try self.allocator.alloc(u8, q_len);
        try self.owned_u8.append(self.allocator, q_buf);
        for (q_buf, 0..) |*b, idx| {
            b.* = @truncate((idx +% tag *% 17) *% 0x9E37_79B9 >> 24);
        }

        const eff = try self.allocator.alloc(f32, r_total);
        try self.owned_f32.append(self.allocator, eff);
        for (eff, 0..) |*v, r| {
            v.* = @as(f32, @floatFromInt((tag % 100) + r + 1)) * 0.01;
        }

        var si_sl: []u32 = &.{};
        if (rot_in > 1 and fixed_sign_in_va == 0) {
            const nw = (k_cols + 31) / 32;
            const si = try self.allocator.alloc(u32, nw);
            try self.owned_u32.append(self.allocator, si);
            for (si, 0..) |*w, wi| w.* = 0xA5A5_0000 ^ (tag +% @as(u32, @intCast(wi)));
            si_sl = si;
        }

        var os_sl: []u32 = &.{};
        if (rot_out > 1) {
            const nw = (r_total + 31) / 32;
            const os = try self.allocator.alloc(u32, nw);
            try self.owned_u32.append(self.allocator, os);
            for (os, 0..) |*w, wi| w.* = 0x5A5A_0000 ^ (tag +% @as(u32, @intCast(wi)) *% 7);
            os_sl = os;
        }

        return .{
            .r_total = r_total,
            .k_cols = k_cols,
            .code = code,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .flags = if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
            .unit_bits = 0x3F80_0000 +% (tag & 0xFFFF),
            .fixed_sign_in_va = fixed_sign_in_va,
            .qdata = q_buf,
            .eff_scale = eff,
            .sign_in = si_sl,
            .out_signs = os_sl,
        };
    }

    fn init(
        allocator: std.mem.Allocator,
        n_layers: usize,
        n_exp: usize,
        hidden: u32,
        inter: u32,
        fixed_w13_sign_in_va: u64,
    ) !@This() {
        const layers = try allocator.alloc([]FitqExpertSpec, n_layers);
        errdefer allocator.free(layers);
        var self = @This(){
            .allocator = allocator,
            .layers = layers,
        };
        errdefer self.deinit();

        const mixed_codes = [_]u32{
            abi.HIX2_FITQ_CODE_T2,
            abi.HIX2_FITQ_CODE_T2P5,
            abi.HIX2_FITQ_CODE_T3,
            abi.HIX2_FITQ_CODE_PLAIN8,
        };
        for (0..n_layers) |l| {
            layers[l] = try allocator.alloc(FitqExpertSpec, n_exp);
            for (0..n_exp) |e| {
                const c13 = mixed_codes[e % mixed_codes.len];
                const c2 = mixed_codes[(e + 1) % mixed_codes.len];
                const w13_rot_out: u32 = if ((e & 1) == 0) 128 else 1;
                const w2_rot_in: u32 = if (c2 == abi.HIX2_FITQ_CODE_PLAIN8) 1 else 128;
                const w2_rot_out: u32 = if ((e % 3) == 0) 128 else 1;
                const tag13: u32 = @intCast(0x1000 + l * 100 + e);
                const tag2: u32 = @intCast(0x2000 + l * 100 + e);
                layers[l][e] = .{
                    .w13 = try self.makeSlice(2 * inter, hidden, c13, 128, w13_rot_out, fixed_w13_sign_in_va, tag13),
                    .w2 = try self.makeSlice(hidden, inter, c2, w2_rot_in, w2_rot_out, 0, tag2),
                };
            }
        }
        return self;
    }
};

fn readF32At(va: u64, idx: usize) f32 {
    const base: [*]const u8 = @ptrFromInt(va);
    const bits = std.mem.readInt(u32, base[idx * 4 ..][0..4], .little);
    return @bitCast(bits);
}

fn readU32At(va: u64, idx: usize) u32 {
    const base: [*]const u8 = @ptrFromInt(va);
    return std.mem.readInt(u32, base[idx * 4 ..][0..4], .little);
}

test "MoeExpertPager FITQ mixed-code (t2/t2p5/t3/plain8) staging, eviction/promotion, and VA relocalization" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;
    const fixed_w13_sign_va: u64 = 0xDEAD_BEEF_0000_1000;

    var backing = try TestFitqBacking.init(allocator, n_layers, n_exp, 128, 128, fixed_w13_sign_va);
    defer backing.deinit();

    var pager = try MoeExpertPager.initFromFitqSpecs(allocator, null, null, backing.layers, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
    });
    defer pager.deinit();

    var d13_emu: [n_layers][n_exp]abi.Hix2FitqDesc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2FitqDesc = undefined;
    for (0..n_layers) |l| {
        pager.attachHostEmuFitqDescs(l, &d13_emu[l], &d2_emu[l]);
    }

    const active0 = [_]u32{ 0, 1, 2, 3 };
    try pager.prepareLayerExperts(0, &active0, null);
    for (active0) |eid| {
        const exp_va = pager.core.layers[0].pool.vramSlotVa(pager.core.layers[0].pool.entries[eid].vram_slot);
        const sp13 = backing.layers[0][eid].w13;
        const sp2 = backing.layers[0][eid].w2;
        const d13 = d13_emu[0][eid];
        const d2 = d2_emu[0][eid];

        try std.testing.expectEqual(exp_va, d13.qdata_va);
        try std.testing.expect(d13.eff_scale_va > d13.qdata_va);
        try std.testing.expectEqual(fixed_w13_sign_va, d13.sign_in_va);
        try std.testing.expectEqual(sp13.code, d13.code);
        try std.testing.expectEqual(sp13.rot_in, d13.rot_in);
        try std.testing.expectEqual(sp13.rot_out, d13.rot_out);
        try std.testing.expectEqual(sp13.flags, d13.flags);
        try std.testing.expectEqual(sp13.unit_bits, d13.pad[0]);
        if (sp13.rot_out > 1) {
            try std.testing.expect(d13.out_signs_va > d13.eff_scale_va);
            try std.testing.expectEqual(sp13.out_signs[0], readU32At(d13.out_signs_va, 0));
        } else {
            try std.testing.expectEqual(@as(u64, 0), d13.out_signs_va);
        }

        try std.testing.expect(d2.qdata_va > d13.eff_scale_va);
        try std.testing.expect(d2.eff_scale_va > d2.qdata_va);
        try std.testing.expectEqual(sp2.code, d2.code);
        try std.testing.expectEqual(sp2.unit_bits, d2.pad[0]);
        if (sp2.rot_in > 1) {
            try std.testing.expect(d2.sign_in_va > d2.eff_scale_va);
            try std.testing.expectEqual(sp2.sign_in[0], readU32At(d2.sign_in_va, 0));
        } else {
            try std.testing.expectEqual(@as(u64, 0), d2.sign_in_va);
        }
        if (sp2.rot_out > 1) {
            try std.testing.expect(d2.out_signs_va > d2.eff_scale_va);
            try std.testing.expectEqual(sp2.out_signs[0], readU32At(d2.out_signs_va, 0));
        } else {
            try std.testing.expectEqual(@as(u64, 0), d2.out_signs_va);
        }

        const q13_ptr: [*]const u8 = @ptrFromInt(d13.qdata_va);
        try std.testing.expectEqualSlices(u8, sp13.qdata, q13_ptr[0..sp13.qdata.len]);
        try std.testing.expectApproxEqAbs(sp13.eff_scale[0], readF32At(d13.eff_scale_va, 0), 1e-6);

        const q2_ptr: [*]const u8 = @ptrFromInt(d2.qdata_va);
        try std.testing.expectEqualSlices(u8, sp2.qdata, q2_ptr[0..sp2.qdata.len]);
        try std.testing.expectApproxEqAbs(sp2.eff_scale[0], readF32At(d2.eff_scale_va, 0), 1e-6);
    }

    // Evict active0 back to RAM, load other waves, then re-promote expert 0 & 2 -> VAs relocalize cleanly.
    const old_va0 = d13_emu[0][0].qdata_va;
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, null);
    try expectNonInclusiveSlotInvariants(&pager, 0);
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, null);
    try expectNonInclusiveSlotInvariants(&pager, 0);
    try pager.prepareLayerExperts(0, &.{ 0, 2, 12, 13 }, null);
    pager.unpinLayer(0);
    try expectNonInclusiveSlotInvariants(&pager, 0);
    const new_va0 = d13_emu[0][0].qdata_va;
    try std.testing.expect(new_va0 != 0);
    _ = old_va0;
    try std.testing.expectApproxEqAbs(backing.layers[0][0].w13.eff_scale[5], readF32At(d13_emu[0][0].eff_scale_va, 5), 1e-6);
    try std.testing.expectEqual(fixed_w13_sign_va, d13_emu[0][0].sign_in_va);

    const st = pager.snapshotStats();
    try std.testing.expect(st.misses_h2d >= 12);
    try std.testing.expect(st.evictions_demote_d2h >= 8);
    try std.testing.expect(st.ram_slabs_released >= 8);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    try std.testing.expectEqual(@as(u64, 0), st.bytes_disk_read);
}

test "MoeExpertPager FITQ 3-tier non-inclusive oversubscribed RAM + disk reload + lookahead + CPU-tail guard" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;
    const fixed_w13_sign_va: u64 = 0xCAFE_0000_0000_2000;

    var backing = try TestFitqBacking.init(allocator, n_layers, n_exp, 128, 128, fixed_w13_sign_va);
    defer backing.deinit();

    var pager = try MoeExpertPager.initFromFitqSpecs(allocator, null, null, backing.layers, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
    });
    defer pager.deinit();

    var d13_emu: [n_layers][n_exp]abi.Hix2FitqDesc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2FitqDesc = undefined;
    for (0..n_layers) |l| {
        pager.attachHostEmuFitqDescs(l, &d13_emu[l], &d2_emu[l]);
    }

    // Verify FITQ never claims CPU cold eval support; 0..3 start in VRAM, 4..9 in RAM, 10..15 disk-only.
    for (0..n_exp) |e| {
        try std.testing.expect(!pager.getExpertMeta(0, @intCast(e)).supportsCpuColdEval());
    }
    const route = pager.partitionHybridRoute(0, &.{ 0, 1, 14, 15 });
    try std.testing.expectEqual(@as(usize, 0), route.n_cold);
    try std.testing.expectEqual(@as(usize, 4), route.n_gpu);
    try std.testing.expect(route.has_disk_miss);

    // Prefetch layer 1 and walk all 16 experts on layer 0 (forcing non-inclusive D2H demotes, RAM spill eviction, and disk reload).
    try pager.prefetchLayerExperts(1, &.{ 12, 13, 14, 15 });
    try pager.prepareLayerExperts(1, &.{ 12, 13, 14, 15 }, null);
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, null);
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, null);
    try pager.prepareLayerExperts(0, &.{ 12, 13, 14, 15 }, null);
    pager.unpinLayer(0);
    try expectNonInclusiveSlotInvariants(&pager, 0);

    // Reloaded expert 15 must match bit-for-bit via patched FITQ descriptors.
    const sp13 = backing.layers[0][15].w13;
    const sp2 = backing.layers[0][15].w2;
    const q13_ptr: [*]const u8 = @ptrFromInt(d13_emu[0][15].qdata_va);
    try std.testing.expectEqualSlices(u8, sp13.qdata, q13_ptr[0..sp13.qdata.len]);
    try std.testing.expectApproxEqAbs(sp13.eff_scale[3], readF32At(d13_emu[0][15].eff_scale_va, 3), 1e-6);
    try std.testing.expectEqual(sp2.sign_in[0], readU32At(d2_emu[0][15].sign_in_va, 0));
    try std.testing.expectEqual(sp2.out_signs[0], readU32At(d2_emu[0][15].out_signs_va, 0));

    // Check RAM-resident route (demoted 8,9,10,11) has has_disk_miss == false and routes to GPU.
    const ram_route = pager.partitionHybridRoute(0, &.{ 8, 9, 10, 11 });
    try std.testing.expect(!ram_route.has_disk_miss);
    try std.testing.expectEqual(@as(usize, 0), ram_route.n_cold);
    try std.testing.expectEqual(@as(usize, 4), ram_route.n_gpu);

    const st = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st.lookahead_hits);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    try std.testing.expect(st.evictions_demote_d2h > 0);
    try std.testing.expect(st.ram_slabs_released > 0);
    try std.testing.expect(st.bytes_disk_read > 0);
}

test "MoeExpertPager FITQ patches device descriptor tables via MockEpHal SDMA lane 1" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 8;
    const fixed_w13_sign_va: u64 = 0x1234_5678_9ABC_0000;

    var backing = try TestFitqBacking.init(allocator, 1, n_exp, 128, 128, fixed_w13_sign_va);
    defer backing.deinit();

    var mock = TestMockEpHal{ .allocator = allocator };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const q_compute = hal.QueueHandle{ .dev_idx = 0, .idx = 9 };

    var pager = try MoeExpertPager.initFromFitqSpecs(allocator, dev, null, backing.layers, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
    });
    defer pager.deinit();

    const w13_desc_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2FitqDesc), .device_cached);
    const w2_desc_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2FitqDesc), .device_cached);
    pager.attachLayerDescTables(0, w13_desc_buf, 0, w2_desc_buf, 0);

    // Non-inclusive stages 0..3 into VRAM initially; preparing 4..7 swaps via SDMA lane 1 and patches descriptors.
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, q_compute);
    pager.pollLayerCompletions(0);
    pager.unpinLayer(0);
    try expectNonInclusiveSlotInvariants(&pager, 0);
    try std.testing.expect(mock.sdma_calls >= 1);
    try std.testing.expectEqual(hal.SdmaLane.prefetch, mock.last_lane);

    var d13_read: [n_exp]abi.Hix2FitqDesc = undefined;
    var d2_read: [n_exp]abi.Hix2FitqDesc = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&d13_read), w13_desc_buf, 0);
    try dev.copyD2H(std.mem.sliceAsBytes(&d2_read), w2_desc_buf, 0);
    for (4..8) |e| {
        const exp_va = pager.core.layers[0].pool.vramSlotVa(pager.core.layers[0].pool.entries[e].vram_slot);
        try std.testing.expectEqual(exp_va, d13_read[e].qdata_va);
        try std.testing.expectEqual(fixed_w13_sign_va, d13_read[e].sign_in_va);
        try std.testing.expectEqual(backing.layers[0][e].w13.code, d13_read[e].code);
        try std.testing.expect(d2_read[e].qdata_va > d13_read[e].qdata_va);
        try std.testing.expectEqual(backing.layers[0][e].w2.code, d2_read[e].code);
    }
}

test "planResidentFirstWaves orders resident first then cold by frequency and masks waves disjointly" {
    const FakePager = struct {
        resident: [8]bool,
        pub fn isExpertResidentInVram(self: *const @This(), _: usize, eid: u32) bool {
            return eid < self.resident.len and self.resident[eid];
        }
    };
    const pager = FakePager{ .resident = .{ false, true, false, false, true, false, false, false } };
    const raw = [_]u32{ 5, 1, 6, 5, 4, 3, abi.HIX2_MOE_SKIP_EID, 4, 3, 5 };
    var uniq: [8]u32 = undefined;
    const plan = planResidentFirstWaves(&pager, 0, &raw, 8, 1, 0, &uniq);
    try std.testing.expectEqual(@as(usize, 5), plan.uniq_n);
    try std.testing.expectEqual(@as(usize, 2), plan.resident_n);
    try std.testing.expectEqualSlices(u32, &.{ 4, 1 }, uniq[0..plan.resident_n]);
    try std.testing.expectEqualSlices(u32, &.{ 5, 3, 6 }, uniq[plan.resident_n..plan.uniq_n]);

    var wave0: [raw.len]u32 = undefined;
    var wave1: [raw.len]u32 = undefined;
    const a0 = buildWaveRids(&raw, &wave0, uniq[0..3], 8, 1, 0);
    const a1 = buildWaveRids(&raw, &wave1, uniq[3..5], 8, 1, 0);
    try std.testing.expectEqual(@as(usize, 6), a0);
    try std.testing.expectEqual(@as(usize, 3), a1);
    for (raw, 0..) |r, pi| {
        if (r == abi.HIX2_MOE_SKIP_EID) {
            try std.testing.expectEqual(abi.HIX2_MOE_SKIP_EID, wave0[pi]);
            try std.testing.expectEqual(abi.HIX2_MOE_SKIP_EID, wave1[pi]);
        } else {
            const in0 = (wave0[pi] != abi.HIX2_MOE_SKIP_EID);
            const in1 = (wave1[pi] != abi.HIX2_MOE_SKIP_EID);
            try std.testing.expect(in0 != in1);
            try std.testing.expectEqual(r, if (in0) wave0[pi] else wave1[pi]);
        }
    }
}

test "planResidentFirstWaves filters EP rank local expert IDs" {
    const FakePager = struct {
        pub fn isExpertResidentInVram(_: *const @This(), _: usize, eid: u32) bool {
            return eid == 1;
        }
    };
    const pager = FakePager{};
    const raw = [_]u32{ 0, 1, 2, 3, 5, 3, 4 };
    var uniq: [8]u32 = undefined;
    const plan = planResidentFirstWaves(&pager, 0, &raw, 8, 2, 1, &uniq);
    try std.testing.expectEqual(@as(usize, 3), plan.uniq_n);
    try std.testing.expectEqual(@as(usize, 1), plan.resident_n);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 2 }, uniq[0..plan.uniq_n]);

    var wave: [raw.len]u32 = undefined;
    const act = buildWaveRids(&raw, &wave, &.{ 1, 0 }, 8, 2, 1);
    try std.testing.expectEqual(@as(usize, 3), act);
    try std.testing.expectEqualSlices(u32, &.{
        abi.HIX2_MOE_SKIP_EID, 1, abi.HIX2_MOE_SKIP_EID, 3, abi.HIX2_MOE_SKIP_EID, 3, abi.HIX2_MOE_SKIP_EID,
    }, &wave);
}

test "Ds41MoePager stages HI2v6 + MXFP4 experts, relocalizes descs, and spills to disk" {
    const allocator = std.testing.allocator;

    // 1. HI2 v6 descriptor relocation + RAM -> VRAM LRU eviction
    {
        const geoms = [_]Ds41LayerGeom{.{ .slot_stride_bytes = 2048 }};
        var pager = try Ds41MoePager.init(allocator, null, .hi2v6, &geoms, 4, .{
            .vram_slots_per_layer = 2,
            .min_slots_per_layer = 2,
        });
        defer pager.deinit();

        const b1: [256]u8 = @splat(0x11);
        const b3: [256]u8 = @splat(0x33);
        const b2: [256]u8 = @splat(0x22);
        for (0..4) |e| {
            var d = std.mem.zeroes(abi.Hix2Hi2V6Desc);
            d.r_total = @intCast(32 + e);
            d.k_cols = 64;
            d.codes_va = 64;
            d.blk_scale_va = 128;
            try pager.stageHi2Expert(0, e, &b1, &b3, &b2, d, d, d);
        }
        try std.testing.expectEqual(@as(?u32, 0), pager.expertVramSlot(0, 0));
        try std.testing.expectEqual(@as(?u32, 1), pager.expertVramSlot(0, 1));
        try std.testing.expectEqual(@as(?u32, null), pager.expertVramSlot(0, 2));

        try pager.prepareLayerExperts(0, &.{ 2, 3 });
        const slot2 = pager.expertVramSlot(0, 2).?;
        const slot3 = pager.expertVramSlot(0, 3).?;
        try std.testing.expect(slot2 != slot3);
        try std.testing.expectEqual(@as(?u32, null), pager.expertVramSlot(0, 0));
        const ls = &pager.layers[0];
        const expected_va2 = ls.vram_va + @as(u64, slot2) * ls.geom.slot_stride_bytes;
        try std.testing.expectEqual(expected_va2 + 64, ls.emu_w1_descs.?[2].codes_va);
        try std.testing.expectEqual(expected_va2 + 128, ls.emu_w1_descs.?[2].blk_scale_va);
        try std.testing.expectEqual(@as(u32, 34), ls.emu_w1_descs.?[2].r_total);
    }

    // 2. MXFP4 6-region staging + tight RAM budget -> temp disk spill + reload
    {
        const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_ds41_pager_ut");
        defer {
            const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
            if (dz) |d| {
                @memcpy(d, tmp_dir);
                util.common.rmdirZ(d.ptr);
                allocator.free(d);
            }
            allocator.free(tmp_dir);
        }
        const disk_path = try std.fmt.allocPrint(allocator, "{s}/ds41_spill.bin", .{tmp_dir});
        defer allocator.free(disk_path);

        const geoms = [_]Ds41LayerGeom{.{
            .slot_stride_bytes = 4096,
            .w1_q_bytes = 512,
            .w1_sc_bytes = 32,
            .w3_q_bytes = 512,
            .w3_sc_bytes = 32,
            .w2_q_bytes = 512,
            .w2_sc_bytes = 32,
        }};
        var pager = try Ds41MoePager.init(allocator, null, .mxfp4, &geoms, 4, .{
            .vram_slots_per_layer = 2,
            .min_slots_per_layer = 2,
            .ram_budget_mb = 1,
            .disk_path = disk_path,
        });
        defer pager.deinit();
        // Tighten RAM budget below 2 experts so experts 1..3 spill to disk_fd.
        pager.ram_budget_bytes = 3072;

        for (0..4) |e| {
            const q1: [512]u8 = @splat(@intCast(0xA0 + e));
            const s1: [32]u8 = @splat(@intCast(0x10 + e));
            const q3: [512]u8 = @splat(@intCast(0xB0 + e));
            const s3: [32]u8 = @splat(@intCast(0x20 + e));
            const q2: [512]u8 = @splat(@intCast(0xC0 + e));
            const s2: [32]u8 = @splat(@intCast(0x30 + e));
            try pager.stageMxfpExpert(0, e, &q1, &s1, &q3, &s3, &q2, &s2);
        }
        try std.testing.expectEqual(vpage.Tier.ram, pager.layers[0].experts[0].tier);
        try std.testing.expectEqual(vpage.Tier.disk, pager.layers[0].experts[3].tier);

        try pager.prepareLayerExperts(0, &.{ 2, 3 });
        const slot3 = pager.expertVramSlot(0, 3).?;
        const mxfp = pager.layers[0].mxfp.?;
        const emu = pager.layers[0].emu_vram.?;
        const q1_off = mxfp.w1_q_off + @as(usize, slot3) * mxfp.w1_q_stride;
        const s2_off = mxfp.w2_sc_off + @as(usize, slot3) * mxfp.w2_sc_stride;
        try std.testing.expectEqual(@as(u8, 0xA3), emu[q1_off]);
        try std.testing.expectEqual(@as(u8, 0x33), emu[s2_off]);
        const st = pager.stats;
        try std.testing.expect(st.misses_h2d >= 2);
        try std.testing.expect(st.bytes_disk_read > 0);
    }
}

test "Ds41MoePager non-inclusive pinned VRAM keeps pinned slots unbacked and un-evictable" {
    const allocator = std.testing.allocator;
    const geoms = [_]Ds41LayerGeom{.{
        .slot_stride_bytes = 2048,
        .total_expert_bytes = 32 * 768,
    }};
    var pager = try Ds41MoePager.init(allocator, null, .hi2v6, &geoms, 32, .{
        .vram_slots_per_layer = 24,
        .min_slots_per_layer = 2,
    });
    defer pager.deinit();

    // dynamic_slots = max(16, 2*2) = 16 -> pinned_slots = 24 - 16 = 8.
    try std.testing.expectEqual(@as(usize, 8), pager.layers[0].pinned_slots);
    try std.testing.expectEqual(@as(usize, 16), pager.layerDynamicSlots(0));

    const b1: [256]u8 = @splat(0x11);
    const b3: [256]u8 = @splat(0x33);
    const b2: [256]u8 = @splat(0x22);
    for (0..32) |e| {
        const d = std.mem.zeroes(abi.Hix2Hi2V6Desc);
        try pager.stageHi2Expert(0, e, &b1, &b3, &b2, d, d, d);
    }

    // Only unpinned experts [8..32) (24 of 32) consume host RAM backing!
    try std.testing.expectEqual(@as(usize, 24 * 768), pager.ram_used_bytes);
    for (0..8) |pe| {
        try std.testing.expectEqual(vpage.Tier.none, pager.layers[0].experts[pe].tier);
        try std.testing.expectEqual(@as(?u32, @intCast(pe)), pager.expertVramSlot(0, @intCast(pe)));
    }
    for (8..32) |ue| {
        try std.testing.expectEqual(vpage.Tier.ram, pager.layers[0].experts[ue].tier);
    }

    // Cycling through unpinned experts must never evict any pinned slot 0..7.
    try pager.prepareLayerExperts(0, &.{ 24, 25, 26, 27, 28, 29, 30, 31 });
    for (0..8) |pe| {
        try std.testing.expectEqual(@as(?u32, @intCast(pe)), pager.expertVramSlot(0, @intCast(pe)));
    }
    for (24..32) |ue| {
        const sl = pager.expertVramSlot(0, @intCast(ue)).?;
        try std.testing.expect(sl >= 8 and sl < 24);
    }

    // Cold backing estimator matches pinned partition savings.
    const cold_est = try Ds41MoePager.computeColdBackingBytes(allocator, &geoms, 32, .{
        .vram_slots_per_layer = 24,
        .min_slots_per_layer = 2,
    });
    try std.testing.expect(cold_est < 32 * 2048);
    try std.testing.expect(cold_est >= 24 * 768);
}

test "Ds41MoePager batches missing MXFP experts into single SDMA copy list" {
    const allocator = std.testing.allocator;
    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = true };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = @ptrCast(&mock), .vtable = &TestMockEpHal.vtable };

    const geoms = [_]Ds41LayerGeom{.{
        .slot_stride_bytes = 256,
        .w1_q_bytes = 64,
        .w1_sc_bytes = 16,
        .w3_q_bytes = 64,
        .w3_sc_bytes = 16,
        .w2_q_bytes = 64,
        .w2_sc_bytes = 16,
    }};
    var pager = try Ds41MoePager.init(allocator, dev, .mxfp4, &geoms, 6, .{
        .vram_slots_per_layer = 3,
        .min_slots_per_layer = 1,
    });
    defer pager.deinit();

    var exp_bufs: [6][64]u8 = undefined;
    var sc_bufs: [6][16]u8 = undefined;
    for (0..6) |e| {
        @memset(&exp_bufs[e], @intCast(0x20 + e));
        @memset(&sc_bufs[e], @intCast(0x80 + e));
        try pager.stageMxfpExpert(0, e, &exp_bufs[e], &sc_bufs[e], &exp_bufs[e], &sc_bufs[e], &exp_bufs[e], &sc_bufs[e]);
    }
    try std.testing.expectEqual(@as(usize, 0), mock.sdma_calls);

    // Prepare 3 cold experts in one wave -> should emit 1 batched SDMA submission for all 18 segments.
    try pager.prepareLayerExperts(0, &.{ 3, 4, 5 });
    try std.testing.expectEqual(@as(usize, 1), mock.sdma_calls);
    try std.testing.expectEqual(hal.SdmaLane.bulk, mock.last_lane);
    try std.testing.expectEqual(@as(u64, 3), pager.stats.misses_h2d);

    const ls = &pager.layers[0];
    const ml = ls.mxfp.?;
    for ([_]u32{ 3, 4, 5 }) |eid| {
        const sl = pager.expertVramSlot(0, eid).?;
        const base: [*]const u8 = @ptrFromInt(ls.vram_va);
        try std.testing.expectEqual(@as(u8, @intCast(0x20 + eid)), base[ml.w1_q_off + sl * ml.w1_q_stride]);
        try std.testing.expectEqual(@as(u8, @intCast(0x80 + eid)), base[ml.w2_sc_off + sl * ml.w2_sc_stride]);
    }
}

test "MoeExpertPager supports GGMLBLB1 blobs and hydrates Hix2GgmlDesc" {
    const a = std.testing.allocator;
    const n_exp: usize = 4;
    const r13: u32 = 128;
    const k13: u32 = 256;
    const r2: u32 = 256;
    const k2: u32 = 64;

    var w13_slices: [n_exp]ggml_quant.RepackedGgmlSlice = undefined;
    var w2_slices: [n_exp]ggml_quant.RepackedGgmlSlice = undefined;
    var n13_built: usize = 0;
    var n2_built: usize = 0;
    defer {
        for (0..n13_built) |i| w13_slices[i].deinit(a);
        for (0..n2_built) |i| w2_slices[i].deinit(a);
    }

    const raw13 = try a.alloc(u8, @as(usize, r13) * try ggml_quant.GgmlKind.q4_k.rowRawBytes(k13));
    defer a.free(raw13);
    @memset(raw13, 0x33);
    const raw2 = try a.alloc(u8, @as(usize, r2) * try ggml_quant.GgmlKind.iq4_nl.rowRawBytes(k2));
    defer a.free(raw2);
    @memset(raw2, 0x55);

    for (0..n_exp) |e| {
        w13_slices[e] = try ggml_quant.repack(a, .q4_k, raw13, r13, k13);
        n13_built += 1;
        w2_slices[e] = try ggml_quant.repack(a, .iq4_nl, raw2, r2, k2);
        n2_built += 1;
    }

    const b13 = try ggml_quant.buildGgmlBlob(a, &w13_slices);
    defer a.free(b13);
    const b2 = try ggml_quant.buildGgmlBlob(a, &w2_slices);
    defer a.free(b2);

    const pb = try MoeExpertPager.measurePackLayerPageBytes(a, b13, b2, n_exp);
    const pb_arr = [_]usize{pb};
    var pager = try MoeExpertPager.initStaged(a, null, null, 1, n_exp, &pb_arr, .{
        .vram_slots_per_layer = 2,
        .ram_slots_per_layer = n_exp,
        .min_slots_per_layer = 2,
    });
    defer pager.deinit();

    var d13: [n_exp]abi.Hix2GgmlDesc = undefined;
    var d2: [n_exp]abi.Hix2GgmlDesc = undefined;
    pager.attachHostEmuGgmlDescs(0, &d13, &d2);
    try pager.stageLayer(0, b13, b2);
    try pager.prepareLayerExperts(0, &.{ 1, 3 }, null);

    try std.testing.expectEqual(@as(u32, @backingInt(ggml_quant.GgmlKind.q4_k)), d13[1].kind);
    try std.testing.expectEqual(r13, d13[1].r_total);
    try std.testing.expectEqual(k13, d13[1].k_cols);
    try std.testing.expect(d13[1].scales_va != 0);
    try std.testing.expectEqual(@as(u64, 0), d13[1].aux_va);
    try std.testing.expectEqual(@as(u32, @backingInt(ggml_quant.GgmlKind.iq4_nl)), d2[3].kind);
    try std.testing.expectEqual(r2, d2[3].r_total);
    try std.testing.expectEqual(k2, d2[3].k_cols);
    try std.testing.expectEqual(@as(u64, 0), d2[3].scales_va);
}

test "MoeExpertPager 3-tier SSD offload VRAM->RAM->SSD->VRAM round-trip and CRC verification" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const n_exp: usize = 8;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x711);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x822);
    defer allocator.free(w2);

    const parsed = try Qwen4Format.parseLayerMetas(allocator, .{ .pack = .{ .w13_blobs = &.{w13}, .w2_blobs = &.{w2} } }, 0, n_exp);
    defer allocator.free(parsed.metas);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const ssd_dir = path_buf[0..dir_len];

    // Tiny 2 VRAM + 2 RAM slots over 8 experts forces SSD spill & eviction on every tier transition.
    var pager = try MoeExpertPager.initStaged(allocator, null, null, 1, n_exp, &.{parsed.page_bytes}, .{
        .vram_slots_per_layer = 2,
        .ram_slots_per_layer = 2,
        .min_slots_per_layer = 2,
        .ssd_cache_dir = ssd_dir,
        .non_inclusive = true,
    });
    defer pager.deinit();

    try std.testing.expect(pager.ssdOffloadActive());
    try std.testing.expect(pager.p2pDmaReport() != null);
    try std.testing.expectEqual(@as(usize, 0), pager.core.layers[0].pool.cfg.page_bytes & (vpage.DISK_ALIGN - 1));

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try pager.logP2pDmaDiagnostic(&aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "[ssd-moe-p2pdma]") != null);

    try pager.stageLayer(0, w13, w2);

    // Reference slab bytes verified directly from the CRC-protected SSD store.
    const ref_buf = try ssd_expert_store.allocAlignedSlab(allocator, parsed.page_bytes);
    defer allocator.free(ref_buf);
    const ref_slabs = try allocator.alloc([]u8, n_exp);
    defer {
        for (ref_slabs) |s| allocator.free(s);
        allocator.free(ref_slabs);
    }
    for (0..n_exp) |eid| {
        const verified = try pager.verifySsdExpert(0, eid, ref_buf);
        ref_slabs[eid] = try allocator.dupe(u8, verified);
    }

    // Cycle through all experts so SLRU evicts VRAM->RAM->SSD and reloads SSD->RAM->VRAM.
    for ([_][]const u32{ &.{ 0, 1 }, &.{ 2, 3 }, &.{ 4, 5 }, &.{ 6, 7 }, &.{ 0, 7 } }) |wave| {
        try pager.prepareLayerExperts(0, wave, null);
        for (wave) |eid| {
            const e = &pager.core.layers[0].pool.entries[eid];
            try std.testing.expectEqual(vpage.Tier.vram, e.tier);
            try std.testing.expect(e.vram_slot != vpage.NONE);
            const live_bytes = pager.core.layers[0].pool.vramSlotEmuSlice(e.vram_slot).?;
            try std.testing.expectEqualSlices(u8, ref_slabs[eid], live_bytes[0..parsed.page_bytes]);
        }
        pager.unpinLayer(0);
    }

    const st = pager.snapshotStats();
    try std.testing.expect(st.bytes_disk_read > 0);
    try std.testing.expect(pager.core.ssd_store.?.stats.crc_checks > 0);
    try std.testing.expectEqual(@as(u64, 0), pager.core.ssd_store.?.stats.crc_failures);

    // Corrupt an expert currently evicted to .disk using a 4KiB-aligned O_DIRECT-safe write
    // directly on the anonymous (already-unlinked) slab fd and confirm promotion rejects it via CRC.
    const victim_eid: u32 = 3;
    try std.testing.expectEqual(vpage.Tier.disk, pager.core.layers[0].pool.entries[victim_eid].tier);
    const victim_off = pager.core.layers[0].pool.entries[victim_eid].disk_offset;
    const ram_free_before = pager.core.layers[0].pool.ram_free_len;
    {
        const sector_buf = try ssd_expert_store.allocAlignedSlab(allocator, vpage.DISK_ALIGN);
        defer allocator.free(sector_buf);
        try util.common.preadExactFd(pager.core.disk_fd.?, sector_buf, victim_off);
        sector_buf[7] ^= 0xFF;
        try util.common.pwriteExactFd(pager.core.disk_fd.?, sector_buf, victim_off);
    }
    try std.testing.expectError(error.SlabCrcMismatch, pager.prepareLayerExperts(0, &.{victim_eid}, null));
    try std.testing.expectEqual(@as(u64, 1), pager.core.ssd_store.?.stats.crc_failures);
    var used_ram_after: usize = 0;
    for (pager.core.layers[0].pool.entries) |ent| {
        if (ent.ram_slot != vpage.NONE) used_ram_after += 1;
    }
    try std.testing.expectEqual(pager.core.layers[0].pool.cfg.num_ram_slots, used_ram_after + pager.core.layers[0].pool.ram_free_len);
    try std.testing.expectEqual(vpage.NONE, pager.core.layers[0].pool.entries[victim_eid].ram_slot);
    try std.testing.expect(pager.core.layers[0].pool.ram_free_len >= ram_free_before);
    try std.testing.expectEqual(vpage.Tier.disk, pager.core.layers[0].pool.entries[victim_eid].tier);
}

test "MoeExpertPager queueColdPrefetchCandidate rejects pagers without an SSD store" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 4;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x311);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x422);
    defer allocator.free(w2);

    const parsed = try Qwen4Format.parseLayerMetas(allocator, .{ .pack = .{ .w13_blobs = &.{w13}, .w2_blobs = &.{w2} } }, 0, n_exp);
    defer allocator.free(parsed.metas);

    // RAM-only pager (no SSD store): must return error.Unsupported without queueing offset 0.
    var pager = try MoeExpertPager.initStaged(allocator, null, null, 1, n_exp, &.{parsed.page_bytes}, .{
        .vram_slots_per_layer = 2,
        .ram_slots_per_layer = 2,
        .min_slots_per_layer = 2,
    });
    defer pager.deinit();
    try pager.stageLayer(0, w13, w2);
    try std.testing.expect(!pager.ssdOffloadActive());

    var hits = try nvme_pager.ColdHitTable.init(allocator, 1, n_exp, 2);
    defer hits.deinit();
    var pf_q = try nvme_pager.HysteresisPrefetchQueue.init(4, 2, 0);

    try std.testing.expectError(error.Unsupported, pager.queueColdPrefetchCandidate(&pf_q, &hits, 0, 1, false));
    try std.testing.expectError(error.Unsupported, pager.queueColdPrefetchCandidate(&pf_q, &hits, 0, 1, false));
    try std.testing.expect(pf_q.isEmpty());
    try std.testing.expectEqual(@as(u4, 0), hits.get(.{ .layer_idx = 0, .expert_idx = 1 }));
}

test "MoeExpertPager SSD offload preserves zero-eager split-graph residency contract" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const n_exp: usize = 8;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x911);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0xA22);
    defer allocator.free(w2);

    const parsed = try Qwen4Format.parseLayerMetas(allocator, .{ .pack = .{ .w13_blobs = &.{w13}, .w2_blobs = &.{w2} } }, 0, n_exp);
    defer allocator.free(parsed.metas);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const ssd_dir = path_buf[0..dir_len];

    var pager = try MoeExpertPager.initStaged(allocator, null, null, 1, n_exp, &.{parsed.page_bytes}, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 2,
        .min_slots_per_layer = 4,
        .ssd_cache_dir = ssd_dir,
        .non_inclusive = true,
    });
    defer pager.deinit();
    try pager.stageLayer(0, w13, w2);

    // Mock the split-graph seg_pre -> host preparePagedLayerExperts -> seg_post decision
    // under strict zero-eager mode (enforce_zero_eager_decode = true).
    const SplitGraphDecision = enum { all_resident, eager_fallback };
    const enforce_zero_eager = true;
    const waves = [_][]const u32{ &.{ 4, 5, 6, 7 }, &.{ 0, 1, 6, 7 }, &.{ 2, 3, 4, 5 } };
    for (waves) |wave| {
        try pager.prepareLayerExperts(0, wave, null);
        var all_res = true;
        for (wave) |eid| {
            const e = &pager.core.layers[0].pool.entries[eid];
            if (e.tier != .vram or e.vram_slot == vpage.NONE or pager.core.layers[0].cached_slot_va[eid] == 0) {
                all_res = false;
                break;
            }
        }
        const decision: SplitGraphDecision = if (all_res) .all_resident else .eager_fallback;
        if (enforce_zero_eager and decision != .all_resident) return error.EagerDecodeForbidden;
        try std.testing.expectEqual(SplitGraphDecision.all_resident, decision);
        pager.unpinLayer(0);
    }
}

test "dedupU32Into skips HIX2_MOE_SKIP_EID sentinels while preserving active IDs" {
    const src = [_]u32{ abi.HIX2_MOE_SKIP_EID, 7, 3, abi.HIX2_MOE_SKIP_EID, 7, 1029, 3, 1029 };
    var dst: [8]u32 = undefined;
    const n = dedupU32Into(&src, &dst);
    try std.testing.expectEqualSlices(u32, &.{ 7, 3, 1029 }, dst[0..n]);

    const all_skip = [_]u32{ abi.HIX2_MOE_SKIP_EID, abi.HIX2_MOE_SKIP_EID };
    try std.testing.expectEqual(@as(usize, 0), dedupU32Into(&all_skip, &dst));
}

test "MoeExpertPager two-phase parallel TP=2 prepare and spare-slot prefetchWaveExperts" {
    const a = std.testing.allocator;
    var w13_blobs: [1][]u8 = .{try buildTestBlob(a, 8, 128, 128, 0x111)};
    var w2_blobs: [1][]u8 = .{try buildTestBlob(a, 8, 128, 128, 0x333)};
    defer {
        a.free(w13_blobs[0]);
        a.free(w2_blobs[0]);
    }

    var mock0 = TestMockEpHal{ .allocator = a };
    defer mock0.deinit();
    var mock1 = TestMockEpHal{ .allocator = a };
    defer mock1.deinit();
    const dev0 = hal.DeviceHAL{ .ctx = &mock0, .vtable = &TestMockEpHal.vtable };
    const dev1 = hal.DeviceHAL{ .ctx = &mock1, .vtable = &TestMockEpHal.vtable };
    const q0 = hal.QueueHandle{ .dev_idx = 0, .idx = 9 };
    const q1 = hal.QueueHandle{ .dev_idx = 1, .idx = 9 };

    var p0 = try MoeExpertPager.initFromBlobs(a, dev0, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    });
    defer p0.deinit();
    var p1 = try MoeExpertPager.initFromBlobs(a, dev1, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
    });
    defer p1.deinit();

    // Two-phase TP=2 prepare: both ranks launch SDMA before either waits/flushes on q_compute.
    const h0 = try p0.beginPrepareLayerExpertsEx(0, &.{ 0, 1 }, true);
    const h1 = try p1.beginPrepareLayerExpertsEx(0, &.{ 0, 1 }, true);
    try std.testing.expectEqual(@as(usize, 1), mock0.sdma_calls);
    try std.testing.expectEqual(@as(usize, 1), mock1.sdma_calls);
    try p0.finishPrepareLayerExperts(h0, q0);
    try p1.finishPrepareLayerExperts(h1, q1);
    // Complete mock SDMA signals so entries transition from `.h2d` to `.vram`.
    p0.pollLayerCompletions(0);
    p1.pollLayerCompletions(0);
    try std.testing.expect(p0.isExpertResidentInVram(0, 0));
    try std.testing.expect(p0.isExpertResidentInVram(0, 1));
    try std.testing.expect(p1.isExpertResidentInVram(0, 0));
    try std.testing.expect(p1.isExpertResidentInVram(0, 1));

    // Ping-pong wave prefetch stages wave 1 (2, 3) into bank B without unpinning wave 0 (0, 1).
    const started0 = try p0.prefetchWaveExperts(0, &.{ 0, 2, 3, 4 });
    const started1 = try p1.prefetchWaveExperts(0, &.{ 1, 2, 3, 4 });
    try std.testing.expectEqual(@as(usize, 2), started0);
    try std.testing.expectEqual(@as(usize, 2), started1);
    try std.testing.expect(p0.isExpertResidentInVram(0, 0));
    try std.testing.expect(p0.isExpertResidentInVram(0, 1));
    try std.testing.expectEqual(@as(usize, 2), p0.core.layers[0].pinned_eids.items.len);
    try std.testing.expectEqual(@as(u16, 1), p0.core.layers[0].pool.entries[0].pin_count);
    try std.testing.expectEqual(@as(u16, 1), p0.core.layers[0].pool.entries[1].pin_count);
    try std.testing.expect(!p0.isExpertResidentInVram(0, 4));

    // Transitioning to wave 1 registers both prefetched experts as lookahead hits.
    const h0_w1 = try p0.beginPrepareLayerExpertsEx(0, &.{ 2, 3 }, true);
    const h1_w1 = try p1.beginPrepareLayerExpertsEx(0, &.{ 2, 3 }, true);
    try p0.finishPrepareLayerExperts(h0_w1, q0);
    try p1.finishPrepareLayerExperts(h1_w1, q1);
    p0.pollLayerCompletions(0);
    p1.pollLayerCompletions(0);
    try std.testing.expect(p0.isExpertResidentInVram(0, 2));
    try std.testing.expect(p0.isExpertResidentInVram(0, 3));
    try std.testing.expectEqual(@as(u64, 2), p0.core.lookahead_hits);
    try std.testing.expectEqual(@as(u64, 2), p1.core.lookahead_hits);
    try std.testing.expectEqual(@as(usize, 2), mock0.sdma_calls);
    try std.testing.expectEqual(@as(usize, 2), mock1.sdma_calls);
}

test "MoeExpertPager defaults to 75% SLRU protection to shield hot decode experts from prefill scans" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 16;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x911);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x922);
    defer allocator.free(w2);

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &.{w13}, &.{w2}, .{
        .vram_slots_per_layer = 8,
        .min_slots_per_layer = 8,
        .shared_vram_slab = false,
    });
    defer pager.deinit();

    // 8 slots * 75% = 6 protected slots (old vpage default 25% gave only 2).
    const pool = &pager.core.layers[0].pool;
    try std.testing.expectEqual(@as(usize, 6), pool.prot_cap);

    // Promote 5 decode experts {0..4} via two non-scan touches each.
    try pager.prepareLayerExpertsEx(0, &.{ 0, 1, 2, 3, 4 }, null, false);
    pager.unpinLayer(0);
    try pager.prepareLayerExpertsEx(0, &.{ 0, 1, 2, 3, 4 }, null, false);
    pager.unpinLayer(0);
    for (0..5) |e| {
        try std.testing.expectEqual(vpage.SlruSeg.protected, pool.vram_slots[pool.entries[e].vram_slot].seg);
    }

    // Stream cold prefill scan experts {5..15} with is_scan=true -> all 5 hot experts remain resident.
    var s: usize = 5;
    while (s < n_exp) : (s += 1) {
        try pager.prepareLayerExpertsEx(0, &.{@intCast(s)}, null, true);
        pager.unpinLayer(0);
    }
    for (0..5) |e| {
        try std.testing.expect(pager.isExpertResidentInVram(0, @intCast(e)));
    }
}

test "MoeExpertPager dual-bank prefill cold stage reuses VRAM with zero extra bytes and safe signal drain" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x511);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x522);
    defer allocator.free(w2);
    const w13s = [_][]const u8{ w13, w13, w13, w13 };
    const w2s = [_][]const u8{ w2, w2, w2, w2 };

    const parsed = try Qwen4Format.parseLayerMetas(allocator, .{ .pack = .{ .w13_blobs = &.{w13}, .w2_blobs = &.{w2} } }, 0, n_exp);
    defer allocator.free(parsed.metas);

    // 4 layers * 16 experts = 64 total experts; give budget for ~56 slots (must trigger dual stage).
    const total_slots_target: usize = 56;
    const vram_mb = (total_slots_target * parsed.page_bytes + 1024 * 1024 - 1) / (1024 * 1024);

    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = true };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const qc = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    var pager = try MoeExpertPager.initFromBlobs(allocator, dev, null, &w13s, &w2s, .{
        .vram_budget_mb = vram_mb,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
        .shared_vram_slab = true,
    });
    defer pager.deinit();

    try std.testing.expect(pager.canUsePrefillDualStage());
    const perm_sum = pager.layerVramSlots(0) + pager.layerVramSlots(1) + pager.layerVramSlots(2) + pager.layerVramSlots(3);
    const expected_total = pager.core.shared_vram_buf.?.size / parsed.page_bytes;
    try std.testing.expect(perm_sum + 2 * pager.core.dual_stage_cap <= expected_total);
    try std.testing.expectEqual(@as(usize, 0), try pager.rebalanceStep(null));

    var emu_w13: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var emu_w2: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    const d13_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V5Desc), .host_pinned);
    const d2_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V5Desc), .host_pinned);
    for (0..n_layers) |l| {
        pager.attachLayerDescTables(l, d13_buf, 0, d2_buf, 0);
        pager.attachHostEmuDescs(l, &emu_w13[l], &emu_w2[l]);
    }

    // Ping-pong layers 0..3: cold-start fills permanent VRAM slots, stages remaining into bank l&1.
    try pager.drainAllPoolsAndUnpin();
    try pager.beginPrefillColdStage(0);
    for (0..n_layers) |l| {
        if (l + 1 < n_layers) try pager.beginPrefillColdStage(l + 1);
        try pager.waitPrefillColdStage(l, qc);
        try pager.releasePrefillColdStage(l, qc);
    }
    try std.testing.expect(pager.core.dual_stage_sigs_to_free.items.len > 0);
    try pager.drainPrefillColdStage(qc);
    try std.testing.expectEqual(@as(usize, 0), pager.core.dual_stage_sigs_to_free.items.len);
    try std.testing.expectEqual(@as(usize, 4), mock.sdma_calls);

    // Every cold expert must have cached_slot_va == 0 so decode rewrites descriptors to permanent VRAM.
    var cold_cnt: usize = 0;
    for (0..n_exp) |e| {
        if (!pager.isExpertResidentInVram(0, @intCast(e))) {
            try std.testing.expectEqual(@as(u64, 0), pager.core.layers[0].cached_slot_va[e]);
            cold_cnt += 1;
        }
    }
    try std.testing.expect(cold_cnt > 0);
    const st = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 0), st.hits_vram);
    try std.testing.expectEqual(@as(u64, 0), st.demand_misses);
    try std.testing.expectEqual(@as(u64, 0), st.misses_h2d);
    try std.testing.expectEqual(@as(u64, 0), st.bytes_h2d);
    try std.testing.expect(st.dual_stage_staged >= n_layers * cold_cnt);
    try std.testing.expectEqual(st.dual_stage_staged * parsed.page_bytes, st.dual_stage_bytes_h2d);

    // Second pass hits permanent VRAM slots without inflating demand hits_vram.
    try pager.beginPrefillColdStage(0);
    try pager.waitPrefillColdStage(0, qc);
    try pager.releasePrefillColdStage(0, qc);
    try pager.drainPrefillColdStage(qc);
    const st2 = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 0), st2.hits_vram);
    try std.testing.expectEqual(@as(u64, 0), st2.demand_misses);
    try std.testing.expectEqual(@as(u64, 0), st2.misses_h2d);
    try std.testing.expect(st2.dual_stage_resident >= pager.layerVramSlots(0));
}

test "MoeExpertPager dual-bank prefill preserves queued blit lists through bank reuse" {
    const allocator = std.testing.allocator;
    const n_layers = 4;
    const n_exp = 16;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x511);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x522);
    defer allocator.free(w2);
    const w13s: [n_layers][]const u8 = @splat(w13);
    const w2s: [n_layers][]const u8 = @splat(w2);
    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = false };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const compute = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };
    const copy = hal.QueueHandle{ .dev_idx = 0, .idx = 2 };
    var pager = try MoeExpertPager.initFromBlobs(allocator, dev, copy, &w13s, &w2s, .{
        .vram_slots_per_layer = 4,
        .min_slots_per_layer = 4,
        .non_inclusive = false,
        .shared_vram_slab = false,
    });
    defer pager.deinit();
    const page_bytes = pager.core.layers[0].pool.cfg.page_bytes;
    try pager.reserveFixedPrefillStage(n_exp, n_exp * page_bytes, .device_cached);
    try pager.drainAllPoolsAndUnpin();

    // A queued blit may read its list only after the host has submitted
    // later layers. Model that delay across two uses of each VRAM bank.
    var pending: [n_layers][]const abi.Hix2BlitDesc = undefined;
    var snapshots: [n_layers][n_exp]abi.Hix2BlitDesc = undefined;
    for (0..n_layers) |l| {
        mock.last_blit_count = 0;
        try pager.beginPrefillColdStage(l);
        try std.testing.expect(mock.last_blit_count > 0 and mock.last_blit_count <= n_exp);
        const addr: [*]const abi.Hix2BlitDesc = @ptrFromInt(mock.last_blit_va);
        pending[l] = addr[0..mock.last_blit_count];
        @memcpy(snapshots[l][0..pending[l].len], pending[l]);
        try pager.waitPrefillColdStage(l, compute);
        try pager.releasePrefillColdStage(l, compute);
    }
    for (pending, 0..) |list, l| {
        try std.testing.expectEqualSlices(abi.Hix2BlitDesc, snapshots[l][0..list.len], list);
    }
    try pager.drainPrefillColdStage(compute);
}

test "MoeExpertPager dual-bank prefill cold stage works in non_inclusive mode with exact RAM split" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x611);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x622);
    defer allocator.free(w2);
    const w13s = [_][]const u8{ w13, w13, w13, w13 };
    const w2s = [_][]const u8{ w2, w2, w2, w2 };

    const parsed = try Qwen4Format.parseLayerMetas(allocator, .{ .pack = .{ .w13_blobs = &.{w13}, .w2_blobs = &.{w2} } }, 0, n_exp);
    defer allocator.free(parsed.metas);

    const total_slots_target: usize = 56;
    const vram_mb = (total_slots_target * parsed.page_bytes + 1024 * 1024 - 1) / (1024 * 1024);

    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = true };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const qc = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    var pager = try MoeExpertPager.initFromBlobs(allocator, dev, null, &w13s, &w2s, .{
        .vram_budget_mb = vram_mb,
        .min_slots_per_layer = 4,
        .non_inclusive = true,
        .shared_vram_slab = true,
    });
    defer pager.deinit();

    try std.testing.expect(pager.canUsePrefillDualStage());
    for (0..n_layers) |l| {
        try std.testing.expect(pager.layerVramSlots(l) + pager.core.layers[l].pool.cfg.num_ram_slots >= n_exp);
        try std.testing.expect(pager.core.layers[l].pool.ram_free_len >= 4);
        try std.testing.expectEqual(@as(usize, 0), pager.core.layers[l].pool.vram_free_len);
    }

    var emu_w13: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var emu_w2: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    const d13_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V5Desc), .host_pinned);
    const d2_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V5Desc), .host_pinned);
    for (0..n_layers) |l| {
        pager.attachLayerDescTables(l, d13_buf, 0, d2_buf, 0);
        pager.attachHostEmuDescs(l, &emu_w13[l], &emu_w2[l]);
    }

    try pager.drainAllPoolsAndUnpin();
    try pager.beginPrefillColdStage(0);
    for (0..n_layers) |l| {
        if (l + 1 < n_layers) try pager.beginPrefillColdStage(l + 1);
        try pager.waitPrefillColdStage(l, qc);
        try pager.releasePrefillColdStage(l, qc);
    }
    try pager.drainPrefillColdStage(qc);
    try std.testing.expectEqual(@as(usize, 0), pager.core.dual_stage_sigs_to_free.items.len);
    try std.testing.expectEqual(@as(usize, 4), mock.sdma_calls);
    const st_ni = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 0), st_ni.hits_vram);
    try std.testing.expectEqual(@as(u64, 0), st_ni.demand_misses);
    try std.testing.expectEqual(@as(u64, 0), st_ni.misses_h2d);
    try std.testing.expectEqual(@as(u64, 0), st_ni.bytes_h2d);
    try std.testing.expect(st_ni.dual_stage_staged > 0);
    try std.testing.expectEqual(st_ni.dual_stage_staged * parsed.page_bytes, st_ni.dual_stage_bytes_h2d);
}

test "MoeExpertPager copies exact slab_bytes per expert and isolates outlier experts with fixed_out_signs_va" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;

    const normal_qd_len: usize = 16 * 1024;
    const med_qd_len: usize = 20 * 1024;
    const outlier_qd_len: usize = 160 * 1024;
    const r_total: u32 = 16;
    const k_cols: u32 = 128;

    const qd_norm = try allocator.alloc(u8, normal_qd_len);
    defer allocator.free(qd_norm);
    @memset(qd_norm, 0x11);
    const qd_med = try allocator.alloc(u8, med_qd_len);
    defer allocator.free(qd_med);
    @memset(qd_med, 0x22);
    const qd_out = try allocator.alloc(u8, outlier_qd_len);
    defer allocator.free(qd_out);
    @memset(qd_out, 0x77);
    const eff_sc: [r_total]f32 = @splat(1.0);
    const fixed_out_base: u64 = 0xDEADBEEF_00001000;

    var specs: [n_layers][n_exp]FitqExpertSpec = undefined;
    const sl_bytes = try allocator.alloc([]usize, n_layers);
    defer {
        for (sl_bytes) |row| allocator.free(row);
        allocator.free(sl_bytes);
    }
    for (0..n_layers) |l| {
        sl_bytes[l] = try allocator.alloc(usize, n_exp);
        for (0..n_exp) |e| {
            const qd: []const u8 = if (e == 0) qd_out else if (e < 8) qd_norm else qd_med;
            specs[l][e] = .{
                .w13 = .{
                    .r_total = r_total,
                    .k_cols = k_cols,
                    .code = 4,
                    .rot_in = 128,
                    .rot_out = 1,
                    .flags = 0,
                    .unit_bits = 4,
                    .fixed_sign_in_va = 0xAAA0,
                    .qdata = qd,
                    .eff_scale = &eff_sc,
                },
                .w2 = .{
                    .r_total = r_total,
                    .k_cols = k_cols,
                    .code = 4,
                    .rot_in = 128,
                    .rot_out = 128,
                    .flags = 0,
                    .unit_bits = 4,
                    .fixed_out_signs_va = fixed_out_base + @as(u64, l * n_exp + e) * 64,
                    .qdata = qd,
                    .eff_scale = &eff_sc,
                },
            };
            const l13 = FitqSpecCopyCtx.sliceToLayout(specs[l][e].w13);
            const l2 = FitqSpecCopyCtx.sliceToLayout(specs[l][e].w2);
            const m13 = try SliceRelMeta.parseFitq(l13, 0);
            const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
            const m2 = try SliceRelMeta.parseFitq(l2, w2_base);
            sl_bytes[l][e] = std.mem.alignForward(usize, @max(@as(usize, 256), @as(usize, @intCast(w2_base)) + m2.total_bytes), 256);
        }
    }

    var spec_slices: [n_layers][]const FitqExpertSpec = undefined;
    for (0..n_layers) |l| spec_slices[l] = &specs[l];

    // Budget sized so outlier-excluded normal pool fits dual-stage (>= 4*2=8 per layer + 2*16 cold),
    // while unsplit raw_max_pb (~320 KiB) would only fit ~32 total slots (< 2*16 + 4*4 -> no dual-stage).
    const cfg = MoeOffloadConfig{
        .vram_budget_mb = 3,
        .min_slots_per_layer = 2,
        .shared_vram_slab = true,
        .non_inclusive = false,
        .expert_bytes_per_layer = sl_bytes,
    };

    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = true };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const qc = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    var pager = try MoeExpertPager.initFromFitqSpecs(allocator, dev, qc, &spec_slices, cfg);
    defer pager.deinit();

    // Outlier expert 0 must be permanently resident in outlier_vram_buf and excluded from pool.
    try std.testing.expect(pager.core.outlier_vram_buf != null);
    for (0..n_layers) |l| {
        try std.testing.expect(pager.isExpertResidentInVram(l, 0));
        try std.testing.expect(!pager.hasExpertHostRamSlab(l, 0));
        try std.testing.expectEqual(@as(usize, n_exp - 1), pager.core.layers[l].pool.cfg.num_ram_slots);
    }
    try std.testing.expect(pager.canUsePrefillDualStage());

    const d13_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2FitqDesc), .host_pinned);
    const d2_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2FitqDesc), .host_pinned);
    for (0..n_layers) |l| {
        pager.attachLayerDescTables(l, d13_buf, 0, d2_buf, 0);
    }
    const dev_w2_descs: [*]const abi.Hix2FitqDesc = @ptrCast(@alignCast(d2_buf.host_ptr.?));

    // Prepare outlier-only and mixed active sets.
    const h0 = try pager.core.beginPrepareLayerExpertsEx(0, &.{0}, false);
    try std.testing.expect(h0.has_desc_writes);
    try std.testing.expectEqual(@as(usize, 0), h0.n_pin);
    try pager.core.finishPrepareLayerExperts(h0, qc);
    try std.testing.expectEqual(fixed_out_base, dev_w2_descs[0].out_signs_va);

    try pager.prepareLayerExperts(0, &.{ 0, 1, 8 }, qc);
    try std.testing.expectEqual(fixed_out_base, dev_w2_descs[0].out_signs_va);
    try std.testing.expectEqual(fixed_out_base + 1 * 64, dev_w2_descs[1].out_signs_va);
    try std.testing.expectEqual(fixed_out_base + 8 * 64, dev_w2_descs[8].out_signs_va);
    pager.unpinLayer(0);

    // Cold stage should copy exact slab_bytes per non-resident normal expert (< page_bytes for e < 8).
    try pager.drainAllPoolsAndUnpin();
    try pager.beginPrefillColdStage(0);
    try pager.waitPrefillColdStage(0, qc);
    try pager.releasePrefillColdStage(0, qc);
    try pager.drainPrefillColdStage(qc);
    const st = pager.snapshotStats();
    try std.testing.expect(st.dual_stage_staged > 0);
    try std.testing.expect(st.dual_stage_bytes_h2d < st.dual_stage_staged * pager.core.layers[0].pool.cfg.page_bytes);
}

test "planStagedLayout trims heterogeneous normal pool to enable shared slab and dual_stage" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 40;
    const n_exp: usize = 256;
    const eff_pb = try allocator.alloc(usize, n_layers);
    defer allocator.free(eff_pb);
    for (0..n_layers) |l| {
        eff_pb[l] = if (l == 0) 698_624 else 796_928;
    }
    // 3680 MiB budget leaves avg_pb slots (4914) * max_pb (796928) > budget_limit (3,858,759,680 B),
    // but trimming ~70 slots to budget_limit / max_pb (4842) keeps well above 2*256 + 40*20 = 1312.
    const cfg = MoeOffloadConfig{
        .vram_budget_mb = 3680,
        .min_slots_per_layer = 16,
        .shared_vram_slab = true,
        .non_inclusive = false,
    };
    const plan = try ExpertPager(Qwen4Format).planStagedLayout(allocator, n_layers, n_exp, eff_pb, cfg);
    defer plan.deinit(allocator);
    try std.testing.expect(plan.use_shared);
    try std.testing.expect(plan.total_vram_slots * plan.max_pb <= cfg.vram_budget_mb * 1024 * 1024);
    var sum_slots: usize = 0;
    for (plan.vram_slots_per_layer) |s| sum_slots += s;
    try std.testing.expectEqual(plan.total_vram_slots, sum_slots);
}

test "HI2BLOB7 MoeExpertPager sizing, sidecar copy, eviction/reload, and descriptor rebasing" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 8;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const w13_cid: u8 = 38; // u24_p3sum_k3p5 (28 words / tile)
    const w2_cid: u8 = 10; // u24_tri_f2_k4p25_d2 (34 words / tile)
    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    const w13_nw: usize = 28;
    const w2_nw: usize = 34;

    const out_idx = [_]u16{ 1, 7, 33, 95 };
    const out_w = try allocator.alloc(i8, rows * out_idx.len);
    defer allocator.free(out_w);
    for (out_w, 0..) |*v, i| v.* = @intCast((@as(i32, @intCast(i % 13)) - 6));
    const out_sc = try allocator.alloc(u16, rows);
    defer allocator.free(out_sc);
    @memset(out_sc, @bitCast(@as(f16, 0.25)));
    const exp_u4_len: usize = rows * (cols / 64) / 2;
    const exp_u4 = try allocator.alloc(u8, exp_u4_len);
    defer allocator.free(exp_u4);
    for (exp_u4, 0..) |*v, i| v.* = @truncate((i *% 3) +% 1);

    const w13_rs = try allocator.alloc(f32, rows);
    defer allocator.free(w13_rs);
    const w13_sm = try allocator.alloc(f32, rows);
    defer allocator.free(w13_sm);
    const w2_rs = try allocator.alloc(f32, rows);
    defer allocator.free(w2_rs);
    const w2_sm = try allocator.alloc(f32, rows);
    defer allocator.free(w2_sm);
    const ics = try allocator.alloc(u16, cols);
    defer allocator.free(ics);
    for (0..rows) |r| {
        w13_rs[r] = 0.01 + @as(f32, @floatFromInt(r)) * 0.001;
        w13_sm[r] = 1.5 + @as(f32, @floatFromInt(r % 5)) * 0.1;
        w2_rs[r] = 0.02 + @as(f32, @floatFromInt(r)) * 0.002;
        w2_sm[r] = 2.0 + @as(f32, @floatFromInt(r % 4)) * 0.25;
    }
    for (0..cols) |c| ics[c] = @bitCast(@as(f16, @floatCast(0.5 + @as(f32, @floatFromInt(c % 8)) * 0.0625)));

    var w13_blobs: [n_exp][]align(64) u8 = undefined;
    var w2_blobs: [n_exp][]align(64) u8 = undefined;
    var init_e: usize = 0;
    defer for (0..init_e) |e| {
        allocator.free(w13_blobs[e]);
        allocator.free(w2_blobs[e]);
    };
    const w13_codes = try allocator.alloc(u32, n_rt * n_kt * w13_nw);
    defer allocator.free(w13_codes);
    const w2_codes = try allocator.alloc(u32, n_rt * n_kt * w2_nw);
    defer allocator.free(w2_codes);

    for (0..n_exp) |e| {
        for (w13_codes, 0..) |*w, i| w.* = @truncate((e + 1) *% 2654435761 +% i);
        for (w2_codes, 0..) |*w, i| w.* = @truncate((e + 9) *% 2246822519 +% i);
        w13_blobs[e] = try hi2_v7_loader.buildBlobBytes(allocator, .{
            .rows = rows,
            .cols = cols,
            .uniform_cid = w13_cid,
            .is_soa = false,
            .outer_svh = false,
            .blk_k = 64,
            .rot_in = 128,
            .rot_out = 1,
            .codes = w13_codes,
            .row_scale = w13_rs,
            .exp_u4 = exp_u4,
            .out_idx = &out_idx,
            .out_w = out_w,
            .out_scale = out_sc,
        });
        w2_blobs[e] = try hi2_v7_loader.buildBlobBytes(allocator, .{
            .rows = rows,
            .cols = cols,
            .uniform_cid = w2_cid,
            .is_soa = false,
            .outer_svh = true,
            .blk_k = 0,
            .rot_in = 128,
            .rot_out = 128,
            .codes = w2_codes,
            .row_scale = w2_rs,
        });
        init_e += 1;
    }

    var specs: [n_exp]Hi2V7ExpertSpec = undefined;
    for (0..n_exp) |e| {
        specs[e] = .{
            .w13 = .{
                .blob = w13_blobs[e],
                .qad_scale_mult = w13_sm,
                .inv_col_scale = ics,
            },
            .w2 = .{
                .blob = w2_blobs[e],
                .qad_scale_mult = w2_sm,
                .inv_col_scale = ics,
            },
        };
    }

    var pager = try MoeExpertPager.initFromHi2V7Specs(allocator, null, null, &.{&specs}, .{
        .vram_slots_per_layer = 2,
        .min_slots_per_layer = 2,
        .shared_vram_slab = false,
        .non_inclusive = false,
    });
    defer pager.deinit();

    var emu_w13: [n_exp]abi.Hix2Hi2V7Desc = @splat(std.mem.zeroes(abi.Hix2Hi2V7Desc));
    var emu_w2: [n_exp]abi.Hix2Hi2V7Desc = @splat(std.mem.zeroes(abi.Hix2Hi2V7Desc));
    pager.attachHostEmuHi2V7Descs(0, &emu_w13, &emu_w2);

    const meta0 = pager.getExpertMeta(0, 0);
    try std.testing.expect(meta0.isV7());
    try std.testing.expect(!meta0.supportsCpuColdEval());
    try std.testing.expect((meta0.w13.codes_rel & 63) == 0);
    try std.testing.expect((meta0.w13.row_scale_rel & 63) == 0);
    try std.testing.expect((meta0.w13.v7.?.qad_scale_mult_rel & 63) == 0);
    try std.testing.expect((meta0.w13.v7.?.exp_u4_rel & 63) == 0);
    try std.testing.expect((meta0.w13.v7.?.out_idx_rel & 63) == 0);
    try std.testing.expect((meta0.w13.v7.?.out_w_rel & 63) == 0);
    try std.testing.expect((meta0.w13.v7.?.out_scale_rel & 63) == 0);
    try std.testing.expect((meta0.w13.v7.?.inv_col_scale_rel & 63) == 0);
    try std.testing.expect((meta0.w2.codes_rel & 63) == 0);
    try std.testing.expect(meta0.w2.v7.?.outer_svh_post_unrot);
    try std.testing.expectEqual(@as(usize, rows * @sizeOf(f32)), meta0.w2.v7.?.post_unrot_scale_len);
    try std.testing.expect((meta0.w2.v7.?.post_unrot_scale_rel & 63) == 0);
    try std.testing.expectEqual(@as(usize, 0), pager.core.layers[0].pool.cfg.page_bytes & 255);

    // Load experts {0, 1}, then force eviction through {2, 3}, {4, 5}, {6, 7}, and reload {0, 1}.
    try pager.prepareLayerExperts(0, &.{ 0, 1 }, null);
    const va0_first = pager.getExpertActiveSlotVa(0, 0).?;
    try std.testing.expectEqual(va0_first + meta0.w13.codes_rel, emu_w13[0].codes_va);
    try std.testing.expectEqual(va0_first + meta0.w13.row_scale_rel, emu_w13[0].row_scale_va);
    try std.testing.expectEqual(va0_first + meta0.w13.v7.?.qad_scale_mult_rel, emu_w13[0].qad_scale_mult_va);
    try std.testing.expect((emu_w13[0].flags & abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT) != 0);
    try std.testing.expectEqual(va0_first + meta0.w13.v7.?.exp_u4_rel, emu_w13[0].exp_u4_va);
    try std.testing.expectEqual(va0_first + meta0.w13.v7.?.out_idx_rel, emu_w13[0].out_idx_va);
    try std.testing.expectEqual(va0_first + meta0.w13.v7.?.out_w_rel, emu_w13[0].out_w_va);
    try std.testing.expectEqual(va0_first + meta0.w13.v7.?.out_scale_rel, emu_w13[0].out_scale_va);

    // OUTER_SVH + rot_out == 128 zeroes row_scale_va/qad_scale_mult_va in the descriptor
    // and exposes pre-multiplied row_scale * qad_scale_mult via Hi2V7Mat.post_unrot_scale_va.
    try std.testing.expectEqual(@as(u64, 0), emu_w2[0].row_scale_va);
    try std.testing.expectEqual(@as(u64, 0), emu_w2[0].qad_scale_mult_va);
    try std.testing.expectEqual(@as(u32, 0), emu_w2[0].flags & abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT);
    const mat2_0 = meta0.makeHi2V7MatW2(va0_first, 0xCAFE_0000);
    try std.testing.expectEqual(va0_first + meta0.w2.v7.?.post_unrot_scale_rel, mat2_0.post_unrot_scale_va);
    try std.testing.expectEqual(va0_first + meta0.w2.v7.?.inv_col_scale_rel, mat2_0.inv_col_scale_va);

    // Verify pre-multiplied post_unrot_scale bytes inside the VRAM slot.
    const slot0_ptr: [*]const u8 = @ptrFromInt(va0_first);
    const post_off: usize = @intCast(meta0.w2.v7.?.post_unrot_scale_rel);
    for (0..rows) |r| {
        const got: f32 = @bitCast(std.mem.readInt(u32, slot0_ptr[post_off + r * 4 ..][0..4], .little));
        try std.testing.expectApproxEqAbs(w2_rs[r] * w2_sm[r], got, 1e-6);
    }

    // Evict experts {0, 1} by paging through all remaining experts; reload {1, 0} swapped into slots.
    try pager.prepareLayerExperts(0, &.{ 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 4, 5 }, null);
    try pager.prepareLayerExperts(0, &.{ 6, 7 }, null);
    try pager.prepareLayerExperts(0, &.{ 1, 0 }, null);

    const va0_second = pager.getExpertActiveSlotVa(0, 0).?;
    const va1_second = pager.getExpertActiveSlotVa(0, 1).?;
    try std.testing.expect(va0_second != va1_second);
    try std.testing.expectEqual(va0_second + meta0.w13.codes_rel, emu_w13[0].codes_va);
    try std.testing.expectEqual(va0_second + meta0.w13.v7.?.out_w_rel, emu_w13[0].out_w_va);
    try std.testing.expectEqual(va0_second + meta0.w2.codes_rel, emu_w2[0].codes_va);
    const meta1 = pager.getExpertMeta(0, 1);
    const mat1_13 = meta1.makeHi2V7MatW13(va1_second, 0xBEEF_0000);
    try std.testing.expectEqual(va1_second + meta1.w13.v7.?.inv_col_scale_rel, mat1_13.inv_col_scale_va);
    try std.testing.expectEqual(va1_second + meta1.w13.v7.?.qad_scale_mult_rel, mat1_13.qad_scale_mult_va);
    // Verify reloaded expert 0 codes match original bit-for-bit.
    const slot0_reloaded: [*]const u8 = @ptrFromInt(va0_second);
    const v0_parsed = try hi2_v7.parseBlob(w13_blobs[0]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(v0_parsed.codes), slot0_reloaded[0..meta0.w13.v7.?.codes_len]);
    try std.testing.expect(pager.snapshotStats().evictions_clean >= 4);
}

test "HI2BLOB7 MoeExpertPager preserves fixed resident sidecars across eviction/reload" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 4;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    const nw: usize = 28; // cid=38

    const codes = try allocator.alloc(u32, n_rt * n_kt * nw);
    defer allocator.free(codes);
    @memset(codes, 0x12345678);
    const rs: [rows]f32 = @splat(0.125);
    const sm: [rows]f32 = @splat(1.25);
    const ics: [cols]u16 = @splat(@bitCast(@as(f16, 1.0)));
    const out_idx = [_]u16{ 0, 4, 8, 12 };
    const out_w: [rows * 4]i8 = @splat(3);
    const out_sc: [rows]u16 = @splat(@bitCast(@as(f16, 0.5)));
    const exp_u4: [rows * (cols / 64) / 2]u8 = @splat(0x22);

    const b13 = try hi2_v7_loader.buildBlobBytes(allocator, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 38,
        .blk_k = 64,
        .rot_in = 128,
        .rot_out = 1,
        .codes = codes,
        .row_scale = &rs,
        .exp_u4 = &exp_u4,
        .out_idx = &out_idx,
        .out_w = &out_w,
        .out_scale = &out_sc,
    });
    defer allocator.free(b13);
    const b2 = try hi2_v7_loader.buildBlobBytes(allocator, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 38,
        .outer_svh = true,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 128,
        .codes = codes,
        .row_scale = &rs,
    });
    defer allocator.free(b2);

    const fixed_rs: u64 = 0x1111_0000;
    const fixed_sm: u64 = 0x2222_0000;
    const fixed_post: u64 = 0x3333_0000;
    const fixed_exp: u64 = 0x4444_0000;
    const fixed_oi: u64 = 0x5555_0000;
    const fixed_ow: u64 = 0x6666_0000;
    const fixed_os: u64 = 0x7777_0000;
    const fixed_ics: u64 = 0x8888_0000;

    var specs_pinned: [n_exp]Hi2V7ExpertSpec = undefined;
    var specs_paged: [n_exp]Hi2V7ExpertSpec = undefined;
    for (0..n_exp) |e| {
        const off = @as(u64, e) * 0x100;
        specs_pinned[e] = .{
            .w13 = .{
                .blob = b13,
                .qad_scale_mult = &sm,
                .inv_col_scale = &ics,
                .fixed_row_scale_va = fixed_rs + off,
                .fixed_qad_scale_mult_va = fixed_sm + off,
                .fixed_exp_u4_va = fixed_exp + off,
                .fixed_out_idx_va = fixed_oi + off,
                .fixed_out_w_va = fixed_ow + off,
                .fixed_out_scale_va = fixed_os + off,
                .fixed_inv_col_scale_va = fixed_ics + off,
            },
            .w2 = .{
                .blob = b2,
                .qad_scale_mult = &sm,
                .inv_col_scale = &ics,
                .fixed_row_scale_va = fixed_rs + 0x1000 + off,
                .fixed_qad_scale_mult_va = fixed_sm + 0x1000 + off,
                .fixed_post_unrot_scale_va = fixed_post + off,
                .fixed_inv_col_scale_va = fixed_ics + 0x1000 + off,
            },
        };
        specs_paged[e] = .{
            .w13 = .{ .blob = b13, .qad_scale_mult = &sm, .inv_col_scale = &ics },
            .w2 = .{ .blob = b2, .qad_scale_mult = &sm, .inv_col_scale = &ics },
        };
    }

    const l_pinned = try Hi2V7SpecCopyCtx.sliceToLayout(specs_pinned[0].w13);
    const l_paged = try Hi2V7SpecCopyCtx.sliceToLayout(specs_paged[0].w13);
    const m_pinned = try SliceRelMeta.parseHi2V7(l_pinned, 0);
    const m_paged = try SliceRelMeta.parseHi2V7(l_paged, 0);
    try std.testing.expect(m_pinned.total_bytes < m_paged.total_bytes);

    var pager = try MoeExpertPager.initFromHi2V7Specs(allocator, null, null, &.{&specs_pinned}, .{
        .vram_slots_per_layer = 2,
        .min_slots_per_layer = 2,
        .shared_vram_slab = false,
        .non_inclusive = false,
    });
    defer pager.deinit();

    var emu_w13: [n_exp]abi.Hix2Hi2V7Desc = @splat(std.mem.zeroes(abi.Hix2Hi2V7Desc));
    var emu_w2: [n_exp]abi.Hix2Hi2V7Desc = @splat(std.mem.zeroes(abi.Hix2Hi2V7Desc));
    pager.attachHostEmuHi2V7Descs(0, &emu_w13, &emu_w2);

    try pager.prepareLayerExperts(0, &.{ 0, 1 }, null);
    try pager.prepareLayerExperts(0, &.{ 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 0, 1 }, null);

    try std.testing.expectEqual(fixed_rs, emu_w13[0].row_scale_va);
    try std.testing.expectEqual(fixed_sm, emu_w13[0].qad_scale_mult_va);
    try std.testing.expectEqual(fixed_exp, emu_w13[0].exp_u4_va);
    try std.testing.expectEqual(fixed_oi, emu_w13[0].out_idx_va);
    try std.testing.expectEqual(fixed_ow, emu_w13[0].out_w_va);
    try std.testing.expectEqual(fixed_os, emu_w13[0].out_scale_va);

    const va0 = pager.getExpertActiveSlotVa(0, 0).?;
    const mat13 = pager.getExpertMeta(0, 0).makeHi2V7MatW13(va0, 0xAAAA);
    const mat2 = pager.getExpertMeta(0, 0).makeHi2V7MatW2(va0, 0xBBBB);
    try std.testing.expectEqual(fixed_ics, mat13.inv_col_scale_va);
    try std.testing.expectEqual(fixed_post, mat2.post_unrot_scale_va);
    try std.testing.expectEqual(fixed_ics + 0x1000, mat2.inv_col_scale_va);
    try std.testing.expectEqual(@as(u64, 0), emu_w2[0].row_scale_va);
    try std.testing.expectEqual(@as(u64, 0), emu_w2[0].qad_scale_mult_va);
}

test "HI2BLOB7 layout validation rejects invalid draft_u2 and multi-slice headers" {
    const allocator = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const codes = try allocator.alloc(u32, (rows / 16) * (cols / 16) * 16);
    defer allocator.free(codes);
    @memset(codes, 0);
    const rs: [rows]f32 = @splat(1.0);
    const draft_blob = try hi2_v7_loader.buildBlobBytes(allocator, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_DRAFT_U2_CODE_ID,
        .outer_svh = false,
        .rot_in = 128,
        .rot_out = 1,
        .codes = codes,
        .row_scale = &rs,
    });
    defer allocator.free(draft_blob);
    const view = try hi2_v7.parseBlob(draft_blob);

    // Missing draft_scale / draft_zp must fail.
    try std.testing.expectError(error.InvalidDraftU2Params, hi2V7LayoutFromHeader(&view.hdr, null, 0, 0, 0, 0));

    // OUTER_SVH + rot_out == 128 on draft_u2 must fail.
    var bad_hdr = view.hdr;
    bad_hdr.flags |= hi2_v7.BLOB_FLAG_OUTER_SVH;
    bad_hdr.rot_out = 128;
    try std.testing.expectError(error.UnsupportedHi2V7Rotation, hi2V7LayoutFromHeader(&bad_hdr, null, 0, rows * 2, rows * 2, 0));

    // num_slices != 1 must fail.
    var multi_hdr = view.hdr;
    multi_hdr.num_slices = 2;
    try std.testing.expectError(error.UnsupportedHi2V7Slices, hi2V7LayoutFromHeader(&multi_hdr, null, 0, rows * 2, rows * 2, 0));
}

test "HI2BLOB7 dual-stage prefill tracks active_slot_va and clears non-cached entries on release" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 8;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const codes = try allocator.alloc(u32, (rows / 16) * (cols / 16) * 28);
    defer allocator.free(codes);
    @memset(codes, 0x5A5A5A5A);
    const rs: [rows]f32 = @splat(0.5);
    const sm: [rows]f32 = @splat(2.0);
    const blob = try hi2_v7_loader.buildBlobBytes(allocator, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 38,
        .outer_svh = true,
        .rot_in = 128,
        .rot_out = 128,
        .codes = codes,
        .row_scale = &rs,
    });
    defer allocator.free(blob);

    var specs: [n_layers][n_exp]Hi2V7ExpertSpec = undefined;
    var spec_slices: [n_layers][]const Hi2V7ExpertSpec = undefined;
    for (0..n_layers) |l| {
        for (0..n_exp) |e| {
            specs[l][e] = .{
                .w13 = .{ .blob = blob, .qad_scale_mult = &sm },
                .w2 = .{ .blob = blob, .qad_scale_mult = &sm },
            };
        }
        spec_slices[l] = &specs[l];
    }

    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = true };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const qc = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    var pager = try MoeExpertPager.initFromHi2V7Specs(allocator, dev, qc, &spec_slices, .{
        .vram_slots_total = 28,
        .min_slots_per_layer = 2,
        .shared_vram_slab = true,
        .non_inclusive = false,
    });
    defer pager.deinit();
    try std.testing.expect(pager.canUsePrefillDualStage());

    const d13_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V7Desc), .host_pinned);
    const d2_buf = try dev.allocMem(0, n_exp * @sizeOf(abi.Hix2Hi2V7Desc), .host_pinned);
    for (0..n_layers) |l| pager.attachLayerDescTables(l, d13_buf, 0, d2_buf, 0);

    try pager.drainAllPoolsAndUnpin();
    try pager.beginPrefillColdStage(0);
    // Every expert in layer 0 must have a live active_slot_va during prefill stage.
    const dev_w2_descs: [*]const abi.Hix2Hi2V7Desc = @ptrCast(@alignCast(d2_buf.host_ptr.?));
    for (0..n_exp) |e| {
        const va = pager.getExpertActiveSlotVa(0, @intCast(e)).?;
        try std.testing.expectEqual(va + pager.getExpertMeta(0, @intCast(e)).w2.codes_rel, dev_w2_descs[e].codes_va);
        try std.testing.expectEqual(@as(u64, 0), dev_w2_descs[e].row_scale_va);
    }
    try pager.waitPrefillColdStage(0, qc);
    try pager.releasePrefillColdStage(0, qc);
    try pager.drainPrefillColdStage(qc);

    // Non-permanent-resident experts (cached_slot_va == 0) must clear active_slot_va after release.
    for (0..n_exp) |e| {
        if (pager.core.layers[0].cached_slot_va[e] == 0) {
            try std.testing.expectEqual(@as(?u64, null), pager.getExpertActiveSlotVa(0, @intCast(e)));
        }
    }
}

test "Wave F-INT resident fast path performs zero allocations and zero drift" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 4;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x901);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x902);
    defer allocator.free(w2);
    const w13s: [n_layers][]const u8 = @splat(w13);
    const w2s: [n_layers][]const u8 = @splat(w2);

    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = false };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const qc = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    var pager = try MoeExpertPager.initFromBlobs(allocator, dev, qc, &w13s, &w2s, .{
        .vram_slots_per_layer = n_exp,
        .min_slots_per_layer = n_exp,
        .shared_vram_slab = false,
        .non_inclusive = false,
    });
    defer pager.deinit();
    // Enough VRAM slots exist, but pages are not yet populated in VRAM -> must NOT fast-path.
    try std.testing.expect(!pager.isResidentFastPath());

    for (0..n_layers) |l| {
        try pager.prepareLayerExperts(l, &.{ 0, 1, 2, 3 }, null);
        pager.pollLayerCompletions(l);
        pager.unpinLayer(l);
    }
    try std.testing.expect(pager.isResidentFastPath());

    const Coord = moe_prefetch_policy.WaveFOffloadCoordinatorType(n_layers, n_exp, 2, 2);
    const budget = try moe_prefetch_policy.computeRankExpertBudget(.{
        .num_layers = n_layers,
        .total_experts = n_exp,
        .tp_world = 1,
        .expert_page_bytes = 64 * 1024,
        .total_vram_bytes = 64 * 1024 * 1024,
        .kfd_safety_reserve_bytes = 4 * 1024 * 1024,
        .globals_bytes = 1024 * 1024,
        .prefill_scratch_bytes = 2 * 1024 * 1024,
        .decode_scratch_bytes = 512 * 1024,
        .decode_stage_reserve_slots = 2,
        .max_dynamic_slots_per_layer = 2,
    });
    var coord: Coord = undefined;
    try coord.initInPlace(.{}, budget, .{}, .{
        .total_vram_bytes = 64 * 1024 * 1024,
        .safety_reserve_bytes = 4 * 1024 * 1024,
    });
    const before_calls = coord.ctrl.snapshotTelemetry().decode_calls;

    var promos: [4]moe_prefetch_policy.PromotionDecision = undefined;
    var colds: [4]moe_prefetch_policy.WaveFColdDispatch = undefined;
    const summary = pager.evaluateWaveFStep(&coord, .{
        .layer = 0,
        .step_id = 1,
        .routed_experts = &.{ 0, 1, 0, 2, 3, 2 },
    }, null, null, &promos, &colds);

    try std.testing.expectEqual(@as(usize, 4), summary.resident_hits);
    try std.testing.expectEqual(@as(usize, 0), summary.promotions_planned);
    try std.testing.expectEqual(@as(usize, 0), summary.cold_dispatches);
    try std.testing.expectEqual(before_calls, coord.ctrl.snapshotTelemetry().decode_calls);

    // Resident fast path respects coordinator phase: .prefill stays balanced even under KV >= 85%,
    // while .decode propagates decode_kv_urgent to pacer and arbiter.
    var pacer = try pcie_pacer.PciePacerType(2, 4).init(.{}, &.{});
    var arbiter = vram_arbiter.SdmaPriorityArbiter{};
    const kv_pf_summary = pager.evaluateWaveFStep(&coord, .{
        .layer = 0,
        .step_id = 2,
        .routed_experts = &.{ 0, 1, 2, 3 },
        .kv_used_bytes = 54 * 1024 * 1024,
        .usable_vram_bytes = 60 * 1024 * 1024,
    }, &pacer, &arbiter, &promos, &colds);
    try std.testing.expectEqual(moe_prefetch_policy.OffloadPhase.prefill, kv_pf_summary.offload_phase);
    try std.testing.expectEqual(moe_prefetch_policy.TRANSPORT_PHASE_PREFILL_BALANCED, kv_pf_summary.transport_phase_tag);
    try std.testing.expectEqual(pcie_pacer.WorkloadPhase.prefill_balanced, pacer.workloadPhase());
    try std.testing.expectEqual(vram_arbiter.WorkloadPhase.prefill_balanced, arbiter.workload_phase);

    _ = coord.handoffPhase(false, 0, 1, true, true, 54 * 1024 * 1024, 60 * 1024 * 1024);
    coord.budget_ctrl.current_max_depth = .base_r4;
    const kv_summary = pager.evaluateWaveFStep(&coord, .{
        .layer = 0,
        .step_id = 3,
        .routed_experts = &.{ 0, 1, 2, 3 },
        .kv_used_bytes = 54 * 1024 * 1024,
        .usable_vram_bytes = 60 * 1024 * 1024,
    }, &pacer, &arbiter, &promos, &colds);
    try std.testing.expectEqual(moe_prefetch_policy.OffloadPhase.decode, kv_summary.offload_phase);
    try std.testing.expect(kv_summary.cacheless_kv_mode);
    try std.testing.expectEqual(coord.budget_ctrl.cfg.min_depth, kv_summary.budget_max_depth);
    try std.testing.expectEqual(moe_prefetch_policy.TRANSPORT_PHASE_DECODE_KV_URGENT, kv_summary.transport_phase_tag);
    try std.testing.expectEqual(pcie_pacer.WorkloadPhase.decode_kv_urgent, pacer.workloadPhase());
    try std.testing.expectEqual(vram_arbiter.WorkloadPhase.decode_kv_urgent, arbiter.workload_phase);
    try std.testing.expectEqual(before_calls, coord.ctrl.snapshotTelemetry().decode_calls);

    // One-shot KFD eviction signal must bypass the resident fast path so emergency shed runs.
    coord.budget_ctrl.current_max_depth = .base_r4;
    const shed_summary = pager.evaluateWaveFStep(&coord, .{
        .layer = 0,
        .step_id = 4,
        .routed_experts = &.{ 0, 1, 2, 3 },
        .kfd_evicted_ms_delta = 2,
    }, &pacer, &arbiter, &promos, &colds);
    try std.testing.expect(shed_summary.emergency_shed);
    try std.testing.expectEqual(coord.budget_ctrl.cfg.min_depth, shed_summary.budget_max_depth);
}

test "Wave F-INT wires SelfTuningOffloadController, WorkloadPhase, PrecisionDowngradePolicy, and HybridDeque" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 8;
    const w13 = try buildTestBlob(allocator, n_exp, 128, 128, 0x911);
    defer allocator.free(w13);
    const w2 = try buildTestBlob(allocator, n_exp, 128, 128, 0x912);
    defer allocator.free(w2);
    const w13s: [n_layers][]const u8 = @splat(w13);
    const w2s: [n_layers][]const u8 = @splat(w2);

    // Mark cold expert 6 as CPU-unsupported (rot_out=128) to confirm deque keeps it on GPU head.
    const hdr_len = @sizeOf(hi2_v5.Hi2V5BlobHeader);
    const recs13: [*]hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(w13.ptr + hdr_len));
    recs13[6].rot_out = 128;

    var mock = TestMockEpHal{ .allocator = allocator, .sdma_ok = false };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &TestMockEpHal.vtable };
    const qc = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };

    var pager = try MoeExpertPager.initFromBlobs(allocator, dev, qc, &w13s, &w2s, .{
        .vram_slots_per_layer = 2,
        .min_slots_per_layer = 2,
        .shared_vram_slab = false,
        .non_inclusive = false,
    });
    defer pager.deinit();
    try std.testing.expect(!pager.isResidentFastPath());

    // Load experts 0 and 1 into VRAM (host-synced) so the route mixes GPU-resident and RAM-cold items.
    try pager.prepareLayerExperts(0, &.{ 0, 1 }, null);
    pager.pollLayerCompletions(0);
    pager.unpinLayer(0);

    // Verify HybridDeque places VRAM-resident and CPU-unsupported experts at head (GPU)
    // and CPU-eligible RAM-cold experts at tail (CPU).
    var dq = hybrid_deque.DefaultHybridDeque.init(true);
    const part = try pager.partitionHybridRouteWithDeque(0, &.{ 0, 1, 6, 7 }, &.{ 0.4, 0.3, 0.2, 0.1 }, &dq);
    try std.testing.expectEqual(@as(usize, 4), dq.count());
    try std.testing.expectEqual(@as(usize, 3), part.n_gpu); // 0, 1 (VRAM) + 6 (rot_out=128)
    try std.testing.expectEqual(@as(usize, 1), part.n_cold); // 7 only
    const tail_claim = dq.tryClaimTail().?;
    try std.testing.expectEqual(@as(u32, 7), tail_claim.item.eid);
    try std.testing.expect(!tail_claim.item.vram_resident and tail_claim.item.host_resident and tail_claim.item.cpu_eligible);
    // Tail frontier stops before CPU-unsupported expert 6 and VRAM-resident experts.
    try std.testing.expect(dq.tryClaimTail() == null);
    const head_claim = dq.tryClaimHead().?;
    try std.testing.expect(head_claim.item.vram_resident or !head_claim.item.cpu_eligible);
    // Re-partitioning while slots are claimed must preserve in-flight deque contents.
    _ = try pager.partitionHybridRouteWithDeque(0, &.{ 0, 1 }, &.{ 0.5, 0.5 }, &dq);
    try std.testing.expectEqual(@as(usize, 4), dq.count());
    try std.testing.expect(dq.hasInFlight());

    // Wire coordinator with PciePacer + SdmaPriorityArbiter phase alignment.
    const Coord = moe_prefetch_policy.WaveFOffloadCoordinatorType(n_layers, n_exp, 4, 4);
    const budget = try moe_prefetch_policy.computeRankExpertBudget(.{
        .num_layers = n_layers,
        .total_experts = n_exp,
        .tp_world = 1,
        .expert_page_bytes = 256 * 1024,
        .total_vram_bytes = 12 * 1024 * 1024,
        .kfd_safety_reserve_bytes = 1024 * 1024,
        .globals_bytes = 3 * 1024 * 1024,
        .prefill_scratch_bytes = 6 * 1024 * 1024,
        .decode_scratch_bytes = 1024 * 1024,
        .decode_stage_reserve_slots = 2,
        .max_dynamic_slots_per_layer = 4,
    });
    try std.testing.expect(budget.dynamic_slots_per_layer > 0);
    var coord: Coord = undefined;
    try coord.initInPlace(
        .{ .min_cold_hits = 1, .min_residency_steps = 1 },
        budget,
        .{},
        .{
            .total_vram_bytes = 12 * 1024 * 1024,
            .safety_reserve_bytes = 1024 * 1024,
        },
    );
    coord.ctrl.setStaticExpert(0, 0, true);
    coord.ctrl.setStaticExpert(0, 1, true);

    var pacer = try pcie_pacer.PciePacerType(2, 4).init(.{}, &.{});
    var arbiter = vram_arbiter.SdmaPriorityArbiter{};
    var promos: [4]moe_prefetch_policy.PromotionDecision = undefined;
    var colds: [4]moe_prefetch_policy.WaveFColdDispatch = undefined;

    // Prefill -> balanced across both pacer and arbiter.
    _ = coord.handoffPhase(true, 512, 0, true, true, 0, 60 * 1024 * 1024);
    const pf_sum = pager.evaluateWaveFStep(&coord, .{
        .layer = 0,
        .step_id = 1,
        .routed_experts = &.{ 0, 5 },
    }, &pacer, &arbiter, &promos, &colds);
    try std.testing.expectEqual(pcie_pacer.WorkloadPhase.prefill_balanced, pacer.workloadPhase());
    try std.testing.expectEqual(vram_arbiter.WorkloadPhase.prefill_balanced, arbiter.workload_phase);
    try std.testing.expect(arbiter.phasesAgree(workloadPhaseForArbiter(pf_sum.transport_phase_tag)));
    try std.testing.expectEqual(@as(usize, 0), pf_sum.promotions_planned);

    // Decode with >=85% KV -> decode_kv_urgent on both pacer and arbiter.
    // Supply host_resident_mask without cpu_eligible_mask; rot_out=128 expert 6 must stay off CPU tail.
    _ = coord.handoffPhase(false, 0, 1, true, true, 54 * 1024 * 1024, 60 * 1024 * 1024);
    const kv_sum = pager.evaluateWaveFStep(&coord, .{
        .layer = 0,
        .step_id = 2,
        .routed_experts = &.{ 0, 6 },
        .host_resident_mask = &.{ true, true },
        .kv_used_bytes = 54 * 1024 * 1024,
        .usable_vram_bytes = 60 * 1024 * 1024,
    }, &pacer, &arbiter, &promos, &colds);
    try std.testing.expect(kv_sum.cacheless_kv_mode);
    try std.testing.expectEqual(pcie_pacer.WorkloadPhase.decode_kv_urgent, pacer.workloadPhase());
    try std.testing.expectEqual(vram_arbiter.WorkloadPhase.decode_kv_urgent, arbiter.workload_phase);
    try std.testing.expectEqual(@as(usize, 0), kv_sum.promotions_planned);
    try std.testing.expectEqual(@as(usize, 1), coord.cold_deque.count());
    try std.testing.expect(coord.cold_deque.tryClaimTail() == null);

    // Decode under normal KV with unpromoted cold expert -> decode_moe_urgent on both.
    const moe_sum = pager.evaluateWaveFStep(&coord, .{
        .layer = 0,
        .step_id = 3,
        .routed_experts = &.{ 0, 7 },
        .pacing = .{ .max_promotions = 0 },
        .kv_used_bytes = 8 * 1024 * 1024,
        .usable_vram_bytes = 60 * 1024 * 1024,
    }, &pacer, &arbiter, &promos, &colds);
    try std.testing.expect(!moe_sum.cacheless_kv_mode);
    try std.testing.expectEqual(pcie_pacer.WorkloadPhase.decode_moe_urgent, pacer.workloadPhase());
    try std.testing.expectEqual(vram_arbiter.WorkloadPhase.decode_moe_urgent, arbiter.workload_phase);
}

test "Wave F-INT planAndAllocWaveFRamPool degrades gracefully via numa_pool" {
    var alloc = try planAndAllocWaveFRamPool(std.testing.allocator, &.{
        .{ .tp_rank = 0, .numa_node = 0, .pcie_switch_id = 1, .ram_pool_bytes = 4096 },
        .{ .tp_rank = 1, .numa_node = 1, .pcie_switch_id = 2, .ram_pool_bytes = 4096 },
    }, 0, 4096, .{ .try_hugetlb = false });
    defer alloc.slab.deinit();

    try std.testing.expectEqual(@as(i32, 0), alloc.hint.preferred_numa_node);
    try std.testing.expectEqual(@as(usize, 4096), alloc.slab.slice().len);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(alloc.slab.ptr) % numa_pool.PAGE_4K_BYTES);
}

test "Wave B2 SymmetricMoEPayloadMask elides immutable zero-point payloads (6 -> 4)" {
    var all: [6]abi.Hix2BlitDesc = undefined;
    for (&all, 0..) |*d, i| {
        d.* = .{ .dst_va = 0x1000 + i * 0x100, .src_va = 0x2000 + i * 0x100, .nbytes = 64 + i, .flags = 0 };
    }
    var out: [6]abi.Hix2BlitDesc = undefined;

    const asym = SymmetricMoEPayloadMask.forSymmetric(false);
    try std.testing.expectEqual(@as(usize, 6), asym.activeCount());
    try std.testing.expectEqual(@as(usize, 6), asym.filterDescs(&all, &out).len);

    const sym = SymmetricMoEPayloadMask.forSymmetric(true);
    try std.testing.expectEqual(@as(usize, 4), sym.activeCount());
    const kept = sym.filterDescs(&all, &out);
    try std.testing.expectEqual(@as(usize, 4), kept.len);
    for (0..4) |i| try std.testing.expectEqual(all[i].dst_va, kept[i].dst_va);

    var sl: Hi2V7SliceLayout = std.mem.zeroes(Hi2V7SliceLayout);
    try std.testing.expect(sl.isDraftZpElided());
    sl.draft_zp_len = 256;
    try std.testing.expect(!sl.isDraftZpElided());
    sl.fixed_draft_zp_va = 0xABCD0000;
    try std.testing.expect(sl.isDraftZpElided());
}

test "fsm_check: SymmetricMoEPayloadMask property and VramBudgetArbiter bounded FSM" {
    const fc = util.fsm_check;

    // 1. Property test over all SymmetricMoEPayloadMask bit combinations & zero/nonzero lengths.
    const MaskCase = struct { bits: u8, zero_mask: u8 };
    const gen_m = struct {
        fn f(rng: *fc.Rng) MaskCase {
            return .{ .bits = @truncate(rng.nextU32() & 0x3F), .zero_mask = @truncate(rng.nextU32() & 0x3F) };
        }
    }.f;
    const shrink_m = struct {
        fn f(c: MaskCase, attempt: usize) ?MaskCase {
            return switch (attempt) {
                0 => if (c.bits > 0) .{ .bits = c.bits & (c.bits - 1), .zero_mask = c.zero_mask } else null,
                1 => if (c.zero_mask > 0) .{ .bits = c.bits, .zero_mask = c.zero_mask & (c.zero_mask - 1) } else null,
                else => null,
            };
        }
    }.f;
    const prop_m = struct {
        fn f(c: MaskCase) bool {
            const mask: SymmetricMoEPayloadMask = @bitCast(c.bits);
            var src: [6]abi.Hix2BlitDesc = undefined;
            for (&src, 0..) |*d, i| {
                const is_zero = ((c.zero_mask >> @intCast(i)) & 1) != 0;
                d.* = .{
                    .dst_va = 0x1000 + i * 0x100,
                    .src_va = 0x2000 + i * 0x100,
                    .nbytes = if (is_zero) 0 else 64 + i,
                    .flags = 0,
                };
            }
            var out: [6]abi.Hix2BlitDesc = undefined;
            const kept = mask.filterDescs(&src, &out);
            if (kept.len > mask.activeCount()) return false;
            var expected_len: usize = 0;
            for (0..6) |i| {
                const keep_bit = ((c.bits >> @intCast(i)) & 1) != 0;
                if (keep_bit and src[i].nbytes > 0) {
                    if (kept[expected_len].dst_va != src[i].dst_va) return false;
                    if (kept[expected_len].nbytes == 0) return false;
                    expected_len += 1;
                }
            }
            return kept.len == expected_len;
        }
    }.f;
    const mask_res = fc.forAllShrink(MaskCase, 0xE591_0001, 512, 32, gen_m, shrink_m, prop_m);
    try std.testing.expect(mask_res == .passed);

    // 2. Exhaustive bounded-BFS model check of VramBudgetArbiter (total=4, reserve=1 => usable=3).
    const State = struct {
        kv: u8,
        exp: u8,
        phase: vram_arbiter.WorkloadPhase,
    };
    const Action = enum {
        grant_kv,
        grant_exp,
        rel_kv,
        rel_exp,
        reclaim_kv,
        handoff_to_kv,
        handoff_to_exp,
    };
    const acts = [_]Action{
        .grant_kv,
        .grant_exp,
        .rel_kv,
        .rel_exp,
        .reclaim_kv,
        .handoff_to_kv,
        .handoff_to_exp,
    };
    const step = struct {
        fn f(s: State, a: Action) ?State {
            var arb = vram_arbiter.VramBudgetArbiter.init(4, 1) catch return null;
            arb.active_phase = s.phase;
            arb.grant(.kv_tier0, s.kv) catch return null;
            arb.grant(.expert_pager, s.exp) catch return null;
            switch (a) {
                .grant_kv => arb.grant(.kv_tier0, 1) catch return null,
                .grant_exp => arb.grant(.expert_pager, 1) catch return null,
                .rel_kv => arb.releaseChecked(.kv_tier0, 1) catch return null,
                .rel_exp => arb.releaseChecked(.expert_pager, 1) catch return null,
                .reclaim_kv => _ = arb.grantWithReclaim(.kv_tier0, 1, 1) catch return null,
                .handoff_to_kv => _ = arb.handoffPhase(.expert_pager, .kv_tier0, 1, .decode_kv_urgent) catch return null,
                .handoff_to_exp => _ = arb.handoffPhase(.kv_tier0, .expert_pager, 1, .decode_moe_urgent) catch return null,
            }
            return .{
                .kv = @intCast(arb.classBytes(.kv_tier0)),
                .exp = @intCast(arb.classBytes(.expert_pager)),
                .phase = arb.active_phase,
            };
        }
    }.f;
    const inv = struct {
        fn f(s: State) bool {
            var arb = vram_arbiter.VramBudgetArbiter.init(4, 1) catch return false;
            arb.active_phase = s.phase;
            arb.grant(.kv_tier0, s.kv) catch return false;
            arb.grant(.expert_pager, s.exp) catch return false;
            return arb.invariantHolds() and
                arb.assertPhaseHandoffInvariant() and
                arb.freeBytes() + arb.totalAllocated() == arb.usableBytes();
        }
    }.f;

    var bfs = try fc.exploreBfs(
        State,
        Action,
        std.testing.allocator,
        .{ .kv = 0, .exp = 0, .phase = .decode_kv_urgent },
        &acts,
        step,
        inv,
        .{ .max_states = 256, .max_depth = 16 },
    );
    defer bfs.deinit(std.testing.allocator);
    try std.testing.expect(bfs == .ok);
    try std.testing.expectEqual(@as(usize, 20), bfs.ok.visited_states); // 10 (kv+exp<=3) pairs x 2 phases
}
