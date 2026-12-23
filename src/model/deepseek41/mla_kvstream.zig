//! Host-RAM MLA compressed KV mirror + per-owner VRAM CLOCK ring ("mla_kvstream")
//! for discrete RDNA GPUs, parameterized dynamically from `ModelConfig`,
//! `HIX2-KIR` (`arch_spec.zig`), and ABI descriptors (`hix2_dsv41_kvstream_abi.h`).
//!
//! Zero model-specific constants are hardcoded here:
//!   - Owner count and per-owner compression ratios (`[2, 2, 2, 1]`, `[1, 4, 16, 64]`,
//!     etc.) are derived directly from `ModelConfig.kv_source_layer_ids` and
//!     `ModelConfig.compress_ratios`.
//!   - Row byte widths are derived from `ModelConfig.head_dim * elem_bytes`.
//!   - `index_topk`, `n_ring_slots`, `indexer_sub_chunk`, `max_batch_slots`, and
//!     copy-miss CTA counts are derived from `ModelConfig` + `arch_spec.ArchSpec`.
//!
//! Disabled on Metal unified memory (`BackendKind.metal` / `METAL_GFX_TARGET`),
//! where DRAM and GPU share a single physical pool and ring mirroring adds pure
//! copy overhead.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const model_config = @import("../../loader/model_config.zig");
const sparse_kv_ring = @import("../../mem/sparse_kv_ring.zig");

pub const BLOCK_SIZE: u32 = 1;
pub const CTL_LEN: usize = sparse_kv_ring.CTL_LEN;
pub const MAX_OWNERS: usize = @typeInfo(@FieldType(model_config.ModelConfig, "kv_source_layer_ids")).array.len;
pub const INVALID_ROW: i32 = -1;

pub const Stats = sparse_kv_ring.Stats;
pub const OwnerSpec = sparse_kv_ring.OwnerSpec;
pub const OwnerLayout = sparse_kv_ring.OwnerLayout;
pub const resolveSerialRef = sparse_kv_ring.resolveSerialRef;
pub const readLinuxMemAvailableBytes = sparse_kv_ring.readLinuxMemAvailableBytes;

// ABI mirror structs matching `abi/deepseek41/hix2_dsv41_kvstream_abi.h` bit-for-bit.
// Once `hix2_dsv41_kvstream_abi.h` is included from `abi/hix2_abi.h`, these can
// be switched directly to `abi.Hix2Ds41MlaKv*`.
pub const ResolveItem = extern struct {
    selected_va: u64 = 0,
    row_map_va: u64 = 0,
    pos_ptr_va: u64 = 0,
    pos_start: u32 = 0,
    m_tokens: u32 = 0,
    ratio: u32 = 1,
    selected_k: u32 = 0,
    selected_stride: u32 = 0,
    base_row: u32 = 0,
    use_sparse: u32 = 1,
    pad0: u32 = 0,
};

pub const ResolveArgs = extern struct {
    items_va: u64,
    res_va: u64,
    slot_block_va: u64,
    slot_state_va: u64,
    ctl_va: u64,
    miss_row_va: u64,
    miss_slot_va: u64,
    n_items: u32,
    n_rows: u32,
    n_slots: u32,
    pad0: u32 = 0,
};

pub const CopyMissesArgs = extern struct {
    ctl_va: u64,
    miss_row_va: u64,
    miss_slot_va: u64,
    host_mirror_va: u64,
    vram_ring_va: u64,
    row_bytes: u32,
    n_rows: u32,
    n_slots: u32,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ResolveItem) != 56) @compileError("ResolveItem must match Hix2Ds41MlaKvResolveItem (56 bytes)");
    if (@sizeOf(ResolveArgs) != 72) @compileError("ResolveArgs must match Hix2Ds41MlaKvResolveArgs (72 bytes)");
    if (@sizeOf(CopyMissesArgs) != 56) @compileError("CopyMissesArgs must match Hix2Ds41MlaKvCopyMissesArgs (56 bytes)");
    if (@sizeOf(ResolveItem) != @sizeOf(abi.Hix2Ds41MlaKvResolveItem)) @compileError("ResolveItem ABI size drift");
    if (@sizeOf(ResolveArgs) != @sizeOf(abi.Hix2Ds41MlaKvResolveArgs)) @compileError("ResolveArgs ABI size drift");
    if (@sizeOf(CopyMissesArgs) != @sizeOf(abi.Hix2Ds41MlaKvCopyMissesArgs)) @compileError("CopyMissesArgs ABI size drift");
}

pub const Config = struct {
    dev_idx: u32 = 0,
    head_dim: u32,
    elem_bytes: u32,
    max_items: usize,
    arch: arch_spec.ArchSpec = arch_spec.specFor(.gfx1030),
    live_num_cus: u32 = 0,
    vram_kind: hal.MemKind = .device_cached,
    host_headroom_bytes: u64 = 8 * 1024 * 1024 * 1024,
    skip_mem_available_check: bool = false,
};

pub const StreamPlan = struct {
    enabled: bool = false,
    n_owners: usize = 0,
    row_bytes: usize = 0,
    index_topk: u32 = 0,
    owner_ratios: [MAX_OWNERS]u32 = @splat(1),
    owner_host_rows: [MAX_OWNERS]usize = @splat(0),
    owner_ring_slots: [MAX_OWNERS]usize = @splat(0),
    host_total_bytes: u64 = 0,
    vram_ring_bytes: u64 = 0,
    vram_maps_bytes: u64 = 0,
    vram_total_bytes: u64 = 0,
    full_resident_kv_bytes: u64 = 0,
};

pub inline fn isEnabledForBackend(backend_kind: hal.BackendKind) bool {
    return backend_kind != .metal;
}

pub inline fn isUnifiedMemoryTarget(gfx_target: u32) bool {
    return gfx_target == hal.METAL_GFX_TARGET;
}

pub inline fn elemBytesForFormat(fmt: model_config.KvLatentFormat) u32 {
    return switch (fmt) {
        .bf16 => 2,
        .e4m3_e4m3_16, .e4m3_ue8m0_32 => 1,
    };
}

pub inline fn kvRowBytes(head_dim: u32, elem_bytes: u32) usize {
    return @as(usize, head_dim) * @as(usize, @max(elem_bytes, 1));
}

/// Derive runtime compressed KV row byte width from `ModelConfig`.
/// Pass `active_elem_bytes` explicitly when runtime cache dtype differs from the
/// checkpoint storage format (e.g. `2` for decoded FP16 `main_kv` buffers).
pub inline fn kvRowBytesFromConfig(mc: *const model_config.ModelConfig, active_elem_bytes: ?u32) usize {
    const eb = active_elem_bytes orelse elemBytesForFormat(mc.kv_latent_format);
    return kvRowBytes(mc.head_dim, eb);
}

/// Derive per-owner compression ratios straight from `ModelConfig`:
///   - When `kv_source_layer_ids_len > 0`, reads `compress_ratios[kv_source_layer_ids[oi]]`.
///   - Otherwise falls back to `compress_ratios[0..compress_ratios_len]`, or `&.{1}`.
pub fn collectOwnerRatios(mc: *const model_config.ModelConfig, out: *[MAX_OWNERS]u32) []const u32 {
    if (mc.kv_source_layer_ids_len > 0) {
        const n = @min(@as(usize, mc.kv_source_layer_ids_len), MAX_OWNERS);
        for (0..n) |oi| {
            const raw_lid = mc.kv_source_layer_ids[oi];
            const lid: usize = @intCast(@max(raw_lid, 0));
            const r: u32 = if (lid < mc.compress_ratios_len and mc.compress_ratios[lid] > 0)
                mc.compress_ratios[lid]
            else
                1;
            out[oi] = r;
        }
        return out[0..n];
    }
    if (mc.compress_ratios_len > 0) {
        const n = @min(@as(usize, mc.compress_ratios_len), MAX_OWNERS);
        for (0..n) |oi| {
            out[oi] = @max(mc.compress_ratios[oi], 1);
        }
        return out[0..n];
    }
    out[0] = 1;
    return out[0..1];
}

/// Host row capacity for one owner: `ceil(max_seq_len / ratio) + tail_pad`.
pub fn computeOwnerHostCap(max_seq_len: u32, ratio: u32, tail_pad: usize) usize {
    const r: usize = @max(@as(usize, ratio), 1);
    return (@as(usize, max_seq_len) + r - 1) / r + tail_pad;
}

/// Minimum safe VRAM ring slots per owner for `B=1` compressed rows so a single
/// decode step across `max_active_seqs` cannot overflow the ring.
/// Floor scales from HIX2-KIR `ArchSpec.wave_size * 8` rather than a magic literal.
pub fn computeMinSafeRingSlots(
    spec: arch_spec.ArchSpec,
    max_active_seqs: usize,
    index_topk: u32,
    n_host_rows: usize,
) usize {
    const eff_seqs: usize = @max(max_active_seqs, 1);
    const wave_cta_floor: usize = @as(usize, @max(spec.wave_size, 1)) * 8;
    const want = @max(wave_cta_floor, eff_seqs *| @as(usize, index_topk));
    return @min(n_host_rows, want);
}

pub fn computeEffectiveRingSlots(
    kv_resident_tokens: u32,
    ratio: u32,
    n_host_rows: usize,
    min_safe_slots: usize,
    enforce_min_safe: bool,
) usize {
    const r: usize = @max(@as(usize, ratio), 1);
    const req = if (kv_resident_tokens > 0)
        std.math.divCeil(usize, kv_resident_tokens, r) catch unreachable
    else
        min_safe_slots;
    const floored = if (enforce_min_safe) @max(req, min_safe_slots) else @max(req, @as(usize, 1));
    return @min(n_host_rows, floored);
}

/// Dynamically derive `indexer_sub_chunk` from HIX2-KIR `ArchSpec` LLC threshold
/// (or an explicit scratch byte cap) so `sub_m * max_comp_len * (f32 + u8)` fits
/// cleanly in cache/scratch and stays aligned to `spec.wave_size`.
pub fn deriveIndexerSubChunk(
    spec: arch_spec.ArchSpec,
    max_comp_len: usize,
    max_chunk: u32,
    scratch_budget_bytes: u64,
) u32 {
    if (max_chunk <= 1 or max_comp_len == 0) return @max(max_chunk, 1);
    const wave_sz: u32 = @max(spec.wave_size, 1);
    const per_tok_bytes: u64 = @as(u64, max_comp_len) * (@sizeOf(f32) + @sizeOf(u8));
    const budget: u64 = if (scratch_budget_bytes > 0) scratch_budget_bytes else spec.llcThresholdBytes();
    const fit_u64: u64 = budget / @max(per_tok_bytes, 1);
    const fit: u32 = @intCast(@min(fit_u64, @as(u64, max_chunk)));
    if (fit >= wave_sz) {
        return @max(wave_sz, (fit / wave_sz) * wave_sz);
    }
    return @max(@as(u32, 1), fit);
}

/// Dynamically derive `max_batch_slots` from `ModelConfig`, `HIX2-KIR` `ArchSpec`,
/// and the VRAM ring budget across all heterogeneous KV owners.
pub fn deriveMaxBatchSlots(
    spec: arch_spec.ArchSpec,
    mc: *const model_config.ModelConfig,
    active_elem_bytes: ?u32,
    vram_ring_budget_bytes: u64,
) usize {
    var ratios_buf: [MAX_OWNERS]u32 = undefined;
    const ratios = collectOwnerRatios(mc, &ratios_buf);
    const rb: u64 = @intCast(kvRowBytesFromConfig(mc, active_elem_bytes));
    const topk: u64 = @max(@as(u64, mc.indexer_budget), 1);
    const per_slot_bytes: u64 = @max(rb *| topk *| @as(u64, ratios.len), 1);
    const budget: u64 = if (vram_ring_budget_bytes > 0) vram_ring_budget_bytes else spec.llcThresholdBytes();
    return @max(@as(usize, 1), @as(usize, @intCast(budget / per_slot_bytes)));
}

/// Compute heterogeneous per-owner streaming plan from explicit owner ratios and
/// target `arch_spec.ArchSpec`. Returns `enabled = false` with zero streaming
/// footprint on Metal unified memory.
pub fn planFromParams(
    spec: arch_spec.ArchSpec,
    head_dim: u32,
    elem_bytes: u32,
    owner_ratios: []const u32,
    max_seq_len: u32,
    tail_pad: usize,
    kv_resident_tokens: u32,
    max_active_seqs: usize,
    index_topk: u32,
    enforce_min_safe: bool,
    backend_kind: hal.BackendKind,
) !StreamPlan {
    if (owner_ratios.len == 0 or owner_ratios.len > MAX_OWNERS or elem_bytes == 0) {
        return error.InvalidMlaKvStreamConfig;
    }
    const rb = kvRowBytes(head_dim, elem_bytes);
    if (rb == 0 or (rb & (sparse_kv_ring.VEC_ALIGN_BYTES - 1)) != 0) {
        return error.InvalidMlaKvStreamConfig;
    }

    var plan = StreamPlan{
        .enabled = false,
        .n_owners = owner_ratios.len,
        .row_bytes = rb,
        .index_topk = index_topk,
    };

    var full_kv: u64 = 0;
    var specs: [MAX_OWNERS]OwnerSpec = undefined;
    for (owner_ratios, 0..) |raw_r, oi| {
        const r = @max(raw_r, 1);
        const host_rows = computeOwnerHostCap(max_seq_len, r, tail_pad);
        const min_safe = computeMinSafeRingSlots(spec, max_active_seqs, index_topk, host_rows);
        const ring_slots = computeEffectiveRingSlots(
            kv_resident_tokens,
            r,
            host_rows,
            min_safe,
            enforce_min_safe,
        );
        plan.owner_ratios[oi] = r;
        plan.owner_host_rows[oi] = host_rows;
        plan.owner_ring_slots[oi] = ring_slots;
        full_kv +|= @as(u64, host_rows) * @as(u64, rb);
        specs[oi] = .{
            .n_host_blocks = host_rows,
            .n_ring_slots = ring_slots,
            .block_bytes = rb,
            .ratio = r,
        };
    }
    plan.full_resident_kv_bytes = full_kv;

    if (!isEnabledForBackend(backend_kind)) {
        return plan;
    }

    const sizes = try sparse_kv_ring.computePoolSizesForArch(specs[0..owner_ratios.len], spec);
    plan.enabled = true;
    plan.host_total_bytes = sizes.host_total_bytes;
    plan.vram_ring_bytes = sizes.vram_ring_bytes;
    plan.vram_maps_bytes = sizes.vram_maps_bytes;
    plan.vram_total_bytes = sizes.vram_total_bytes;
    return plan;
}

/// Derive full streaming plan directly from `ModelConfig` and `HIX2-KIR` `ArchSpec`.
pub fn planFromModelConfig(
    mc: *const model_config.ModelConfig,
    spec: arch_spec.ArchSpec,
    active_elem_bytes: ?u32,
    max_seq_len_override: ?u32,
    tail_pad: usize,
    kv_resident_tokens: u32,
    max_active_seqs: usize,
    enforce_min_safe: bool,
    backend_kind: hal.BackendKind,
) !StreamPlan {
    var ratios_buf: [MAX_OWNERS]u32 = undefined;
    const ratios = collectOwnerRatios(mc, &ratios_buf);
    const eb = active_elem_bytes orelse elemBytesForFormat(mc.kv_latent_format);
    const max_seq: u32 = max_seq_len_override orelse @intCast(@min(mc.max_position_embeddings, std.math.maxInt(u32)));
    return planFromParams(
        spec,
        mc.head_dim,
        eb,
        ratios,
        max_seq,
        tail_pad,
        kv_resident_tokens,
        max_active_seqs,
        mc.indexer_budget,
        enforce_min_safe,
        backend_kind,
    );
}

pub const MlaKvStream = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    cfg: Config,
    arch: arch_spec.ArchSpec,
    row_bytes: usize,
    resolve_items_bytes: usize,
    ring: sparse_kv_ring.SparseKvRing,
    resolve_items_buf: ?hal.GpuBuf = null,
    host_resolve_items: []ResolveItem,
    last_n_items: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        owners: []const OwnerSpec,
        cfg: Config,
    ) !MlaKvStream {
        const rb = kvRowBytes(cfg.head_dim, cfg.elem_bytes);
        if (owners.len == 0 or owners.len > MAX_OWNERS or cfg.max_items == 0 or rb == 0 or (rb & (sparse_kv_ring.VEC_ALIGN_BYTES - 1)) != 0) {
            return error.InvalidMlaKvStreamConfig;
        }
        for (owners) |os| {
            if (os.block_bytes != rb) return error.InvalidMlaKvStreamConfig;
        }
        var eff_arch = cfg.arch;
        if (device) |dev| {
            const gfx = dev.gfxTarget(cfg.dev_idx);
            if (isUnifiedMemoryTarget(gfx)) {
                return error.UnsupportedOnUnifiedMemory;
            }
            if (gfx != hal.CPU_GFX_TARGET) {
                eff_arch = arch_spec.specForGfxTarget(gfx);
            }
        }

        const map_align = sparse_kv_ring.mapAlignForArch(eff_arch);
        const resolve_items_bytes = std.mem.alignForward(usize, cfg.max_items * @sizeOf(ResolveItem), map_align);
        const host_resolve_items = try allocator.alloc(ResolveItem, cfg.max_items);
        errdefer allocator.free(host_resolve_items);
        @memset(host_resolve_items, .{});

        var ring = try sparse_kv_ring.SparseKvRing.init(allocator, device, owners, .{
            .dev_idx = cfg.dev_idx,
            .vram_kind = cfg.vram_kind,
            .arch = eff_arch,
            .host_headroom_bytes = cfg.host_headroom_bytes,
            .skip_mem_available_check = cfg.skip_mem_available_check,
            .reject_unified_memory = true,
        });
        errdefer ring.deinit();

        var resolve_items_buf: ?hal.GpuBuf = null;
        if (device) |dev| {
            resolve_items_buf = try dev.allocMem(cfg.dev_idx, resolve_items_bytes, .host_pinned);
        }

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .arch = eff_arch,
            .row_bytes = rb,
            .resolve_items_bytes = resolve_items_bytes,
            .ring = ring,
            .resolve_items_buf = resolve_items_buf,
            .host_resolve_items = host_resolve_items,
        };
    }

    pub fn initFromPlan(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        plan: StreamPlan,
        cfg: Config,
    ) !MlaKvStream {
        if (!plan.enabled or plan.n_owners == 0) return error.UnsupportedOnUnifiedMemory;
        if (plan.row_bytes != kvRowBytes(cfg.head_dim, cfg.elem_bytes)) return error.InvalidMlaKvStreamConfig;

        var specs: [MAX_OWNERS]OwnerSpec = undefined;
        for (0..plan.n_owners) |oi| {
            specs[oi] = .{
                .n_host_blocks = plan.owner_host_rows[oi],
                .n_ring_slots = plan.owner_ring_slots[oi],
                .block_bytes = plan.row_bytes,
                .ratio = plan.owner_ratios[oi],
            };
        }
        return init(allocator, device, specs[0..plan.n_owners], cfg);
    }

    pub fn initFromModelConfig(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        mc: *const model_config.ModelConfig,
        dev_idx: u32,
        live_num_cus: u32,
        active_elem_bytes: ?u32,
        max_seq_len_override: ?u32,
        tail_pad: usize,
        kv_resident_tokens: u32,
        max_active_seqs: usize,
        enforce_min_safe: bool,
        backend_kind: hal.BackendKind,
    ) !MlaKvStream {
        const spec = if (device) |dev| blk: {
            const gfx = dev.gfxTarget(dev_idx);
            if (isUnifiedMemoryTarget(gfx)) return error.UnsupportedOnUnifiedMemory;
            break :blk if (gfx == hal.CPU_GFX_TARGET) arch_spec.specFor(.gfx1030) else arch_spec.specForGfxTarget(gfx);
        } else arch_spec.specFor(.gfx1030);
        const eb = active_elem_bytes orelse elemBytesForFormat(mc.kv_latent_format);
        const plan = try planFromModelConfig(
            mc,
            spec,
            eb,
            max_seq_len_override,
            tail_pad,
            kv_resident_tokens,
            max_active_seqs,
            enforce_min_safe,
            backend_kind,
        );
        return initFromPlan(allocator, device, plan, .{
            .dev_idx = dev_idx,
            .head_dim = mc.head_dim,
            .elem_bytes = eb,
            .max_items = @max(max_active_seqs, plan.n_owners),
            .arch = spec,
            .live_num_cus = live_num_cus,
        });
    }

    pub fn deinit(self: *MlaKvStream) void {
        if (self.device) |dev| {
            if (self.resolve_items_buf) |b| dev.freeMem(b);
        }
        self.ring.deinit();
        self.allocator.free(self.host_resolve_items);
    }

    pub inline fn ownerCount(self: *const MlaKvStream) usize {
        return self.ring.ownerCount();
    }

    pub inline fn ownerLayout(self: *const MlaKvStream, owner_idx: usize) OwnerLayout {
        return self.ring.ownerLayout(owner_idx);
    }

    pub fn resetOwner(self: *MlaKvStream, owner_idx: usize) !void {
        try self.ring.resetOwner(owner_idx);
    }

    pub fn resetAll(self: *MlaKvStream) !void {
        try self.ring.resetAll();
    }

    pub fn seedOwnerIdentity(self: *MlaKvStream, owner_idx: usize, prefix_rows: usize) !void {
        try self.ring.seedOwnerIdentity(owner_idx, prefix_rows);
    }

    pub fn writeResolveItems(self: *MlaKvStream, items: []const ResolveItem) !void {
        if (items.len > self.cfg.max_items) return error.TooManyResolveItems;
        if (items.len == 0) {
            self.last_n_items = 0;
            return;
        }
        @memcpy(self.host_resolve_items[0..items.len], items);
        if (self.device) |dev| {
            try dev.copyH2D(
                self.resolve_items_buf.?,
                0,
                std.mem.sliceAsBytes(self.host_resolve_items[0..items.len]),
            );
        }
        self.last_n_items = @intCast(items.len);
    }

    pub fn writeResolveItemAt(self: *MlaKvStream, item_idx: u32, item: ResolveItem) !void {
        if (item_idx >= self.cfg.max_items) return error.TooManyResolveItems;
        self.host_resolve_items[item_idx] = item;
        if (self.device) |dev| {
            try dev.copyH2D(
                self.resolve_items_buf.?,
                @as(usize, item_idx) * @sizeOf(ResolveItem),
                std.mem.asBytes(&self.host_resolve_items[item_idx]),
            );
        }
        if (item_idx + 1 > self.last_n_items) self.last_n_items = item_idx + 1;
    }

    pub fn makeResolveArgsAt(self: *const MlaKvStream, owner_idx: usize, item_idx: u32, n_items: u32) ResolveArgs {
        const lo = self.ring.ownerLayout(owner_idx);
        return .{
            .items_va = self.resolveItemsVa() + @as(u64, item_idx) * @sizeOf(ResolveItem),
            .res_va = self.ring.resVa(owner_idx),
            .slot_block_va = self.ring.slotBlockVa(owner_idx),
            .slot_state_va = self.ring.slotStateVa(owner_idx),
            .ctl_va = self.ring.ctlVa(owner_idx),
            .miss_row_va = self.ring.missBlockVa(owner_idx),
            .miss_slot_va = self.ring.missSlotVa(owner_idx),
            .n_items = n_items,
            .n_rows = @intCast(lo.n_host_blocks),
            .n_slots = @intCast(lo.n_ring_slots),
        };
    }

    pub fn makeResolveArgs(self: *const MlaKvStream, owner_idx: usize, n_items: u32) ResolveArgs {
        return self.makeResolveArgsAt(owner_idx, 0, n_items);
    }

    pub fn makeCopyMissesArgs(self: *const MlaKvStream, owner_idx: usize) CopyMissesArgs {
        const lo = self.ring.ownerLayout(owner_idx);
        return .{
            .ctl_va = self.ring.ctlVa(owner_idx),
            .miss_row_va = self.ring.missBlockVa(owner_idx),
            .miss_slot_va = self.ring.missSlotVa(owner_idx),
            .host_mirror_va = self.ring.hostOwnerVa(owner_idx),
            .vram_ring_va = self.ring.ringOwnerVa(owner_idx),
            .row_bytes = @intCast(self.row_bytes),
            .n_rows = @intCast(lo.n_host_blocks),
            .n_slots = @intCast(lo.n_ring_slots),
        };
    }

    pub fn resolveGrid() [3]u32 {
        return .{ 1, 1, 1 };
    }

    pub fn resolveBlock(self: *const MlaKvStream) [3]u32 {
        return .{ sparse_kv_ring.defaultResolveThreads(self.arch), 1, 1 };
    }

    pub fn copyMissesGrid(self: *const MlaKvStream, owner_idx: usize) [3]u32 {
        const n_slots = self.ring.ownerLayout(owner_idx).n_ring_slots;
        return .{ sparse_kv_ring.defaultCopyCtas(self.arch, self.cfg.live_num_cus, n_slots), 1, 1 };
    }

    pub fn copyMissesBlock(self: *const MlaKvStream) [3]u32 {
        const wave_sz: u32 = @max(self.arch.wave_size, 1);
        return .{ wave_sz * 8, 1, 1 };
    }

    pub fn snapshotOwnerStats(self: *const MlaKvStream, owner_idx: usize) !Stats {
        return self.ring.snapshotOwnerStats(owner_idx);
    }

    pub fn snapshotStats(self: *const MlaKvStream) !Stats {
        return self.ring.snapshotStats();
    }

    pub fn hostMirrorBytes(self: *const MlaKvStream) u64 {
        return self.ring.hostMirrorBytes();
    }

    pub fn vramTotalBytes(self: *const MlaKvStream) u64 {
        return self.ring.vramTotalBytes();
    }

    pub fn hostOwnerVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.hostOwnerVa(owner_idx);
    }

    pub fn ringOwnerVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.ringOwnerVa(owner_idx);
    }

    pub fn resVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.resVa(owner_idx);
    }

    pub fn slotBlockVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.slotBlockVa(owner_idx);
    }

    pub fn slotStateVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.slotStateVa(owner_idx);
    }

    pub fn ctlVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.ctlVa(owner_idx);
    }

    pub fn missRowVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.missBlockVa(owner_idx);
    }

    pub fn missSlotVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.missSlotVa(owner_idx);
    }

    pub fn resolveItemsVa(self: *const MlaKvStream) u64 {
        return if (self.resolve_items_buf) |b| b.va else @intFromPtr(self.host_resolve_items.ptr);
    }
};

// ===========================================================================
// Unit Tests
// ===========================================================================

test "mla_kvstream derives geometry dynamically from ModelConfig and HIX2-KIR ArchSpec" {
    const v620 = arch_spec.specFor(.gfx1030);
    const xtx = arch_spec.specFor(.gfx1100);
    const g1 = arch_spec.specFor(.gfx1011);

    // Schedule A: [2, 2, 2, 1] with head_dim=512, fp16 (1024 B rows)
    var mc_a = model_config.defaultsForArch(.deepseek41);
    mc_a.head_dim = 512;
    mc_a.max_position_embeddings = 262_144;
    mc_a.indexer_budget = 2048;
    mc_a.compress_ratios_len = 4;
    mc_a.compress_ratios = @splat(0);
    mc_a.compress_ratios[0] = 2;
    mc_a.compress_ratios[1] = 2;
    mc_a.compress_ratios[2] = 2;
    mc_a.compress_ratios[3] = 1;
    mc_a.kv_source_layer_ids_len = 4;
    mc_a.kv_source_layer_ids[0] = 0;
    mc_a.kv_source_layer_ids[1] = 1;
    mc_a.kv_source_layer_ids[2] = 2;
    mc_a.kv_source_layer_ids[3] = 3;

    const plan_a = try planFromModelConfig(&mc_a, v620, 2, null, 8, 16_384, 4, true, .kfd_aql);
    try std.testing.expect(plan_a.enabled);
    try std.testing.expectEqual(@as(usize, 4), plan_a.n_owners);
    try std.testing.expectEqual(@as(usize, 1024), plan_a.row_bytes);
    try std.testing.expectEqual(@as(usize, 131_080), plan_a.owner_host_rows[0]);
    try std.testing.expectEqual(@as(usize, 262_152), plan_a.owner_host_rows[3]);
    try std.testing.expectEqual(@as(usize, 8192), plan_a.owner_ring_slots[0]);
    try std.testing.expectEqual(@as(usize, 16_384), plan_a.owner_ring_slots[3]);
    try std.testing.expect(plan_a.vram_total_bytes < plan_a.full_resident_kv_bytes / 10);

    // Schedule B: [1, 4, 16, 64] with fp8/e4m3 (512 B rows = 1x uint4/lane Wave32 burst)
    var mc_b = mc_a;
    mc_b.kv_latent_format = .e4m3_ue8m0_32;
    mc_b.compress_ratios[0] = 1;
    mc_b.compress_ratios[1] = 4;
    mc_b.compress_ratios[2] = 16;
    mc_b.compress_ratios[3] = 64;
    const plan_b = try planFromModelConfig(&mc_b, xtx, null, 131_072, 4, 16_384, 2, true, .kfd_aql);
    try std.testing.expectEqual(@as(usize, 512), plan_b.row_bytes);
    try std.testing.expectEqual(@as(u32, 1), plan_b.owner_ratios[0]);
    try std.testing.expectEqual(@as(u32, 4), plan_b.owner_ratios[1]);
    try std.testing.expectEqual(@as(u32, 16), plan_b.owner_ratios[2]);
    try std.testing.expectEqual(@as(u32, 64), plan_b.owner_ratios[3]);
    try std.testing.expectEqual(@as(usize, 131_076), plan_b.owner_host_rows[0]);
    try std.testing.expectEqual(@as(usize, 2052), plan_b.owner_host_rows[3]);

    // Copy CTAs scale from ArchSpec CU counts (36 vs 72 vs 96).
    try std.testing.expectEqual(@as(u32, 36), sparse_kv_ring.defaultCopyCtas(g1, 0, 2048));
    try std.testing.expectEqual(@as(u32, 72), sparse_kv_ring.defaultCopyCtas(v620, 0, 2048));
    try std.testing.expectEqual(@as(u32, 96), sparse_kv_ring.defaultCopyCtas(xtx, 0, 2048));
    try std.testing.expectEqual(@as(u32, 2), sparse_kv_ring.defaultCopyCtas(v620, 0, 12));

    // Sub-chunk and max_batch_slots scale dynamically from ArchSpec LLC / VRAM budget.
    const sc_v620 = deriveIndexerSubChunk(v620, 131_072, 2048, 0);
    const sc_g1 = deriveIndexerSubChunk(g1, 131_072, 2048, 0);
    try std.testing.expect(sc_v620 >= sc_g1);
    try std.testing.expect(sc_v620 <= 2048);
    try std.testing.expect(deriveMaxBatchSlots(v620, &mc_a, 2, 0) > 0);
    try std.testing.expect(deriveMaxBatchSlots(v620, &mc_a, 2, 64 * 1024 * 1024) == 8);

    // Metal unified memory: cleanly gated off with zero streaming footprint.
    const plan_mtl = try planFromModelConfig(&mc_a, v620, 2, null, 8, 16_384, 4, true, .metal);
    try std.testing.expect(!plan_mtl.enabled);
    try std.testing.expectEqual(@as(u64, 0), plan_mtl.host_total_bytes);
    try std.testing.expectEqual(@as(u64, 0), plan_mtl.vram_total_bytes);
    try std.testing.expectEqual(plan_a.full_resident_kv_bytes, plan_mtl.full_resident_kv_bytes);

    // Invalid configs fail cleanly.
    try std.testing.expectError(
        error.InvalidMlaKvStreamConfig,
        planFromParams(v620, 512, 2, &.{}, 4096, 8, 1024, 1, 512, true, .kfd_aql),
    );
    try std.testing.expectError(
        error.InvalidMlaKvStreamConfig,
        planFromParams(v620, 515, 2, &.{ 2, 1 }, 4096, 8, 1024, 1, 512, true, .kfd_aql),
    );
}

test "mla_kvstream rejects Metal DeviceHAL on init" {
    const MockMetal = struct {
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, b: hal.GpuBuf) hal.Error!u64 {
            return b.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.Unsupported;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.Unsupported;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 32;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return hal.METAL_GFX_TARGET;
        }
        fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}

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
        };
    };

    var dummy: u8 = 0;
    const dev = hal.DeviceHAL{ .ctx = &dummy, .vtable = &MockMetal.vtable };
    const res = MlaKvStream.init(std.testing.allocator, dev, &.{
        .{ .n_host_blocks = 32, .n_ring_slots = 8, .block_bytes = 1024, .ratio = 2 },
    }, .{ .head_dim = 512, .elem_bytes = 2, .max_items = 8, .skip_mem_available_check = true });
    try std.testing.expectError(error.UnsupportedOnUnifiedMemory, res);
}

test "mla_kvstream host-emulated 4-owner [cap/2,cap/2,cap/2,cap/1] CLOCK oracle & row copies" {
    const alloc = std.testing.allocator;
    const v620 = arch_spec.specFor(.gfx1030);
    const owners = [_]OwnerSpec{
        .{ .n_host_blocks = 32, .n_ring_slots = 6, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 32, .n_ring_slots = 6, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 32, .n_ring_slots = 6, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 64, .n_ring_slots = 12, .block_bytes = 1024, .ratio = 1 },
    };

    var stream = try MlaKvStream.init(alloc, null, &owners, .{
        .head_dim = 512,
        .elem_bytes = 2,
        .max_items = 16,
        .arch = v620,
    });
    defer stream.deinit();

    // Launch dimensions derive from ArchSpec and per-owner n_ring_slots.
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, MlaKvStream.resolveGrid());
    try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, stream.resolveBlock());
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, stream.copyMissesGrid(0)); // 6 slots -> 1 CTA (8 waves/CTA)
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, stream.copyMissesGrid(3)); // 12 slots -> 2 CTAs
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, stream.copyMissesBlock());

    // Populate distinct 1 KiB rows in each owner's host mirror and check ABI args.
    for (0..4) |oi| {
        const host = stream.ring.hostOwnerSlice(oi).?;
        const n_rows = stream.ownerLayout(oi).n_host_blocks;
        for (0..n_rows) |r| {
            @memset(host[r * 1024 ..][0..1024], @intCast((oi * 64 + r) & 0xFF));
        }
        const ra = stream.makeResolveArgs(oi, 1);
        const ca = stream.makeCopyMissesArgs(oi);
        try std.testing.expectEqual(@as(u32, @intCast(n_rows)), ra.n_rows);
        try std.testing.expectEqual(@as(u32, 1024), ca.row_bytes);
        try std.testing.expectEqual(ra.ctl_va, ca.ctl_va);
        try std.testing.expectEqual(stream.missRowVa(oi), ca.miss_row_va);
        try std.testing.expectEqual(stream.missSlotVa(oi), ca.miss_slot_va);
    }

    try stream.writeResolveItems(&.{.{
        .pos_start = 64,
        .m_tokens = 1,
        .ratio = 2,
        .selected_k = 4,
        .selected_stride = 4,
        .use_sparse = 1,
    }});
    try std.testing.expectEqual(@as(u32, 1), stream.last_n_items);

    const runStep = struct {
        fn exec(a: std.mem.Allocator, s: *MlaKvStream, oi: usize, sel_rows: []const i32) !void {
            const m = s.ring.emuOwnerMaps(oi).?;
            try resolveSerialRef(a, sel_rows, m.res, m.slot_block, m.slot_state, m.ctl, m.miss_block, m.miss_slot);
            const placed: usize = @intCast(@max(0, m.ctl[2]));
            const host = s.ring.hostOwnerSlice(oi).?;
            const vram = s.ring.emuOwnerRingSlice(oi).?;
            for (0..placed) |k| {
                const src_r: usize = @intCast(m.miss_block[k]);
                const dst_s: usize = @intCast(m.miss_slot[k]);
                @memcpy(vram[dst_s * 1024 ..][0..1024], host[src_r * 1024 ..][0..1024]);
            }
        }
    }.exec;

    // Owner 0 (ratio=2, 6 slots): warm identity, hit dedup, CLOCK eviction, verify 1 KiB payload.
    try runStep(alloc, &stream, 0, &.{ 5, 0, 2, -1, 5 });
    const m0 = stream.ring.emuOwnerMaps(0).?;
    const v0 = stream.ring.emuOwnerRingSlice(0).?;
    const h0 = stream.ring.hostOwnerSlice(0).?;
    try std.testing.expectEqual(@as(i32, 3), m0.ctl[2]);
    try std.testing.expectEqualSlices(u8, h0[5 * 1024 ..][0..1024], v0[@as(usize, @intCast(m0.res[5])) * 1024 ..][0..1024]);

    // Owner 0 Epoch 2: fill ring + keep row 0 hot (heat=2).
    try runStep(alloc, &stream, 0, &.{ 0, 10, 11, 12 });
    try std.testing.expectEqual(@as(i32, 0), m0.ctl[3]);
    try std.testing.expectEqual(@as(i32, 0), m0.res[0]);
    try std.testing.expectEqual(@as(i32, 2), m0.slot_state[0 * 2 + 1]);

    // Owner 0 Epoch 3: evict cold slots while keeping row 0 protected.
    try runStep(alloc, &stream, 0, &.{ 0, 20, 21 });
    try std.testing.expectEqual(@as(i32, 0), m0.res[0]);
    try std.testing.expectEqualSlices(u8, h0[20 * 1024 ..][0..1024], v0[@as(usize, @intCast(m0.res[20])) * 1024 ..][0..1024]);
    try std.testing.expectEqualSlices(u8, h0[21 * 1024 ..][0..1024], v0[@as(usize, @intCast(m0.res[21])) * 1024 ..][0..1024]);

    // Owner 3 (ratio=1, 12 slots): handles 10 distinct misses without overflow.
    try runStep(alloc, &stream, 3, &.{ 40, 41, 42, 43, 44, 45, 46, 47, 48, 49 });
    const m3 = stream.ring.emuOwnerMaps(3).?;
    const v3 = stream.ring.emuOwnerRingSlice(3).?;
    const h3 = stream.ring.hostOwnerSlice(3).?;
    try std.testing.expectEqual(@as(i32, 0), m3.ctl[3]);
    try std.testing.expectEqual(@as(i32, 10), m3.ctl[2]);
    for (40..50) |r| {
        const s: usize = @intCast(m3.res[r]);
        try std.testing.expectEqualSlices(u8, h3[r * 1024 ..][0..1024], v3[s * 1024 ..][0..1024]);
    }

    // Aggregate stats across heterogeneous owners.
    const st = try stream.snapshotStats();
    try std.testing.expectEqual(@as(u64, 2), st.total_hits);
    try std.testing.expectEqual(@as(u64, 18), st.total_misses);
    try std.testing.expectEqual(@as(u64, 18), st.total_placed);
    try std.testing.expect(!st.any_overflow);

    // Owner 1 overflow latch (> 6 distinct misses) does not contaminate owner 0 or 3.
    try runStep(alloc, &stream, 1, &.{ 1, 2, 3, 4, 5, 6, 7 });
    try std.testing.expect((try stream.snapshotOwnerStats(1)).any_overflow);
    try std.testing.expect(!(try stream.snapshotOwnerStats(0)).any_overflow);
    try std.testing.expect(!(try stream.snapshotOwnerStats(3)).any_overflow);
}
